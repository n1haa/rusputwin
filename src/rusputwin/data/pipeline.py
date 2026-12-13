"""Запуск этапов сбора с фиксацией результата каждого парка."""

import hashlib
import json
import logging
import re
from collections import Counter
from contextlib import suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic
from typing import Any, Literal

from filelock import FileLock, Timeout
from pyproj.exceptions import ProjError
from rasterio.errors import RasterioError
from shapely.errors import GEOSException
from shapely.geometry import shape

from rusputwin.data.boundaries import get_city_boundary, save_boundaries
from rusputwin.data.download import (
    DownloadError,
    DownloadResult,
    download_spectral_bands,
    public_href,
)
from rusputwin.data.geometry import AreaGeometry, validate_geometry
from rusputwin.data.metadata import (
    PARK_FIELDS,
    REPORT_FIELDS,
    SCENE_FIELDS,
    generate_download_report,
    save_metadata,
    update_index,
    utc_now,
)
from rusputwin.data.parks import Park, filter_parks, get_city_parks
from rusputwin.data.raster import raster_access
from rusputwin.data.registry import assign_park_ids
from rusputwin.data.satellite import (
    Scene,
    SceneQuality,
    evaluate_scene_quality,
    search_satellite_scenes,
    select_best_scene,
)
from rusputwin.data.storage import read_rows, save_json, write_rows
from rusputwin.utils.config import CityLocation, ProjectConfig
from rusputwin.utils.paths import ProjectPaths, project_root, relative_project_path

LOGGER = logging.getLogger(__name__)
Stage = Literal["parks", "search", "download", "collect"]
EXCLUDED_FIELDS = (
    "park_id",
    "city_code",
    "osm_type",
    "osm_id",
    "park_name",
    "reasons",
    "checked_at",
)
PARK_ID = re.compile(r"[A-Z]{3}_(?!000)[0-9]{3}")


@dataclass(frozen=True)
class _Workspace:
    root: Path
    raw: Path
    boundaries: Path
    metadata: Path

    @property
    def cache(self) -> Path:
        return self.metadata / ".cache"

    def relative(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()


def _workspace(config: ProjectConfig, root: Path, output_dir: Path | None) -> _Workspace:
    if output_dir is None:
        directories = {
            "raw": config.paths["raw"],
            "boundaries": config.paths["boundaries"],
            "metadata": config.collection.metadata_dir,
        }
    else:
        directory = output_dir if output_dir.is_absolute() else root / output_dir
        relative = relative_project_path(directory.resolve().relative_to(root).as_posix())
        directories = {key: relative / key for key in ("raw", "boundaries", "metadata")}
    paths = ProjectPaths.from_config(directories, root=root).directories
    if len(set(paths.values())) != 3:
        raise ValueError("Каталоги raw, boundaries и metadata должны различаться")
    return _Workspace(root, paths["raw"], paths["boundaries"], paths["metadata"])


def _city_settings(
    config: ProjectConfig,
    city: str,
    city_code: str,
    region: str,
    country: str,
    osm_id: str,
) -> tuple[str, str, CityLocation]:
    parts = [part.strip() for part in city.split(",")]
    if len(parts) > 3 or not parts[0]:
        raise ValueError("Укажите город в формате «город, регион, страна».")
    name = parts[0]
    region = region or (parts[1] if len(parts) > 1 else "")
    country = country or (parts[2] if len(parts) > 2 else "")
    matched = [code for code, label in config.cities.items() if label.casefold() == name.casefold()]
    if not city_code and len(matched) > 1:
        raise ValueError(f"В конфигурации есть несколько городов «{name}». Укажите --city-code.")
    city_code = city_code or (matched[0] if matched else "")
    if not re.fullmatch(r"[A-Z]{3}", city_code):
        raise ValueError(
            "Добавьте город в cities файла YAML или задайте --city-code из трёх букв A–Z."
        )
    if city_code in config.cities and city_code not in matched:
        raise ValueError(f"Код {city_code} уже назначен городу «{config.cities[city_code]}».")
    defaults = config.collection.city_locations.get(city_code, CityLocation())
    return (
        config.cities.get(city_code, name),
        city_code,
        CityLocation(
            region or defaults.region, country or defaults.country, osm_id or defaults.osm_id
        ),
    )


def _park_properties(park: Park, city: str, code: str, country: str, now: str) -> dict[str, Any]:
    geometry = park.geometry
    point = geometry.representative_point() if geometry is not None else None
    return {
        "park_id": park.park_id,
        "osm_id": park.source.osm_id,
        "osm_type": park.source.osm_type,
        "park_name": park.name,
        "city": city,
        "city_code": code,
        "country": country,
        "latitude": point.y if point is not None else None,
        "longitude": point.x if point is not None else None,
        "area_m2": park.area_m2,
        "area_ha": park.area_ha,
        "estimated_pixels": park.estimated_pixels,
        "bbox": list(geometry.bounds) if geometry is not None else None,
        "retrieved_at": now,
        "osm_name": park.source.name,
        "exclusion_reasons": park.reasons,
    }


def _collect_parks(
    work: _Workspace,
    config: ProjectConfig,
    city: str,
    code: str,
    location: CityLocation,
    force: bool,
) -> list[dict[str, Any]]:
    settings = config.collection
    LOGGER.info("Поиск границ города %s", city)
    boundary = get_city_boundary(
        city,
        region=location.region,
        country=location.country,
        osm_id=location.osm_id,
        settings=settings,
        cache_dir=work.cache,
        refresh=force,
    )
    now = utc_now()
    directory = work.boundaries / code
    save_boundaries(
        directory / "city.geojson",
        [
            (
                boundary.geometry,
                {
                    "city": city,
                    "city_code": code,
                    "region": boundary.region,
                    "country": boundary.country,
                    "osm_type": boundary.osm_type,
                    "osm_id": boundary.osm_id,
                    "retrieved_at": now,
                },
            )
        ],
    )
    objects = get_city_parks(boundary, settings, cache_dir=work.cache, refresh=force)
    LOGGER.info("Найдено объектов OSM: %d", len(objects))
    ids = assign_park_ids(
        work.metadata / "park_registry.csv", code, (item.key for item in objects), now
    )
    parks = filter_parks(objects, boundary, ids, settings)
    previous = read_rows(work.metadata / "parks.csv")
    old = {row["park_id"]: row for row in previous if row["city_code"] == code}
    inventory = []
    excluded = []
    all_features = []
    selected_features = []
    for park in parks:
        properties = _park_properties(park, city, code, boundary.country, now)
        original = park.source.geometry
        geometry = park.geometry
        display_geometry = geometry if geometry is not None else original
        if display_geometry is not None and (
            display_geometry.is_empty or not display_geometry.is_valid
        ):
            display_geometry = None
        all_features.append((display_geometry, properties))
        earlier = old.get(park.park_id, {})
        row = {key: properties[key] for key in PARK_FIELDS if key in properties}
        row.update(
            geometry_path="",
            download_status="excluded",
            created_at=earlier.get("created_at", now),
            updated_at=now,
        )
        if park.reasons:
            excluded.append(
                {
                    "park_id": park.park_id,
                    "city_code": code,
                    "osm_type": park.source.osm_type,
                    "osm_id": park.source.osm_id,
                    "park_name": park.name,
                    "reasons": "|".join(park.reasons),
                    "checked_at": now,
                }
            )
        else:
            path = directory / "parks" / f"{park.park_id}.geojson"
            status = "pending"
            if earlier.get("geometry_path") == work.relative(path) and path.is_file():
                with suppress(OSError, ValueError, KeyError, TypeError, GEOSException):
                    if _read_park_geometry(work, earlier).equals(geometry):
                        status = earlier.get("download_status", "pending")
            row.update(geometry_path=work.relative(path), download_status=status)
            selected_features.append((geometry, properties))
            save_boundaries(path, [(geometry, properties)])
        inventory.append(row)
    save_boundaries(directory / "all_parks.geojson", all_features)
    save_boundaries(directory / "selected_parks.geojson", selected_features)
    write_rows(
        work.metadata / "parks.csv",
        PARK_FIELDS,
        [
            *[row for row in previous if row["city_code"] != code],
            *inventory,
        ],
    )
    old_excluded = read_rows(work.metadata / "excluded_parks.csv")
    write_rows(
        work.metadata / "excluded_parks.csv",
        EXCLUDED_FIELDS,
        [
            *[row for row in old_excluded if row["city_code"] != code],
            *excluded,
        ],
    )
    LOGGER.info("После фильтрации осталось парков: %d", len(selected_features))
    return inventory


def _read_park_geometry(work: _Workspace, park: dict[str, Any]) -> AreaGeometry:
    relative = relative_project_path(park["geometry_path"])
    path = (work.root / relative).resolve()
    if not path.is_relative_to(work.root):
        raise ValueError("Файл границы должен находиться в проекте")
    features = json.loads(path.read_text(encoding="utf-8"))["features"]
    if len(features) != 1 or features[0]["properties"]["park_id"] != park["park_id"]:
        raise ValueError("Контур парка не соответствует идентификатору")
    return validate_geometry(shape(features[0]["geometry"]))


def _quality(
    work: _Workspace, config: ProjectConfig, scene: Scene, geometry: AreaGeometry, force: bool
) -> SceneQuality:
    settings = config.collection
    key = hashlib.sha256(
        repr(
            (
                1,
                scene.scene_id,
                scene.collection,
                sorted(
                    (band, public_href(asset.href), asset.nodata, asset.resolution)
                    for band, asset in scene.assets.items()
                ),
                scene.geometry.wkb_hex,
                geometry.wkb_hex,
                config.imagery.scl_resolution,
                config.imagery.invalid_scl_classes,
                settings.max_park_cloud_cover,
                settings.min_park_usable_cover,
            )
        ).encode()
    ).hexdigest()
    path = work.cache / "scl" / f"{key}.json"
    if not force and path.is_file():
        try:
            return SceneQuality(**json.loads(path.read_text(encoding="utf-8")))
        except (TypeError, ValueError):
            pass
    quality = evaluate_scene_quality(scene, geometry, config.imagery, settings)
    save_json(path, asdict(quality))
    return quality


def _assess(
    work: _Workspace,
    config: ProjectConfig,
    scenes: list[Scene],
    geometry: AreaGeometry,
    park_id: str,
    force: bool,
) -> tuple[list[tuple[Scene, SceneQuality]], list[dict[str, Any]]]:
    options = []
    rows = []
    previous = {
        row["scene_id"]: row
        for row in read_rows(work.metadata / "scenes.csv")
        if row["park_id"] == park_id
    }
    for scene in scenes:
        row = {
            "park_id": park_id,
            "scene_id": scene.scene_id,
            "satellite": scene.satellite,
            "acquired_at": scene.timestamp.isoformat(),
            "scene_cloud_cover": scene.cloud_cover,
            "park_cloud_cover": "",
            "coverage_percent": "",
            "usable_percent": "",
            "selection_status": "failed",
            "reason": "",
            "updated_at": utc_now(),
            "download_status": previous.get(scene.scene_id, {}).get("download_status", "pending"),
            "metadata_path": previous.get(scene.scene_id, {}).get("metadata_path", ""),
        }
        try:
            quality = _quality(work, config, scene, geometry, force)
        except (RasterioError, OSError):
            row["reason"] = "scl_read_error"
            LOGGER.warning("%s: ошибка чтения SCL сцены %s", park_id, scene.scene_id)
        else:
            options.append((scene, quality))
            row.update(
                park_cloud_cover=quality.park_cloud,
                coverage_percent=quality.coverage,
                usable_percent=quality.usable,
                selection_status="excluded" if quality.reason else "candidate",
                reason=quality.reason,
            )
        rows.append(row)
    return options, rows


def _download(
    work: _Workspace,
    config: ProjectConfig,
    park: dict[str, Any],
    geometry: AreaGeometry,
    scene: Scene,
    quality: SceneQuality,
    force: bool,
) -> tuple[str, str, str, DownloadResult]:
    directory = (
        work.raw
        / park["city_code"]
        / park["park_id"]
        / str(scene.timestamp.date())
        / scene.scene_id
    )
    message = ""
    path = directory / "metadata.json"
    if path.is_file():
        save_metadata(
            path,
            park=park,
            geometry=geometry,
            scene=scene,
            quality=quality,
            result=DownloadResult({}, 0),
            settings=config.collection,
            status="pending",
        )
    try:
        result = download_spectral_bands(
            scene,
            directory,
            area=geometry,
            imagery=config.imagery,
            settings=config.collection,
            force=force,
        )
        status = "cached" if result.cached else "success"
    except DownloadError as exc:
        result = exc.result
        status = "partial" if result.bands else "failed"
        message = str(exc)
    save_metadata(
        path,
        park=park,
        geometry=geometry,
        scene=scene,
        quality=quality,
        result=result,
        settings=config.collection,
        status=status,
    )
    return status, message, work.relative(path), result


def _outcome(
    stage: Stage, code: str, park_id: str, started: float, *, status: str = "pending"
) -> dict[str, Any]:
    return {
        "stage": stage,
        "city_code": code,
        "park_id": park_id,
        "status": status,
        "scene_id": "",
        "reason": "",
        "bytes_written": 0,
        "bands_available": 0,
        "elapsed_seconds": round(monotonic() - started, 3),
        "updated_at": utc_now(),
    }


def _process_park(
    work: _Workspace,
    config: ProjectConfig,
    park: dict[str, Any],
    stage: Stage,
    *,
    skip_download: bool,
    force: bool,
) -> dict[str, Any]:
    started = monotonic()
    park_id = park["park_id"]
    result = _outcome(stage, park["city_code"], park_id, started)
    rows = []
    try:
        geometry = _read_park_geometry(work, park)
        LOGGER.info("Поиск спутниковых снимков для %s", park_id)
        scenes = search_satellite_scenes(geometry, config.collection)
        LOGGER.info("%s: найдено сцен по датам и облачности каталога: %d", park_id, len(scenes))
        options, rows = _assess(work, config, scenes, geometry, park_id, force)
        selected = select_best_scene(options, config.collection.preferred_resolution)
        if selected is None:
            reasons = Counter(row["reason"] for row in rows)
            status = "failed" if reasons["scl_read_error"] else "no_scenes"
            reason = ", ".join(f"{key} ({value})" for key, value in sorted(reasons.items()))
            result.update(status=status, reason=reason or "no_catalog_matches")
        else:
            scene, quality = selected
            result["scene_id"] = scene.scene_id
            row = next(row for row in rows if row["scene_id"] == scene.scene_id)
            row["selection_status"] = "selected"
            LOGGER.info(
                "%s: выбрана сцена %s от %s", park_id, scene.scene_id, scene.timestamp.date()
            )
            if not skip_download:
                status, error, path, downloaded = _download(
                    work, config, park, geometry, scene, quality, force
                )
                row.update(download_status=status, metadata_path=path)
                result.update(
                    status=status,
                    reason=error,
                    bytes_written=downloaded.written_bytes,
                    bands_available=len(downloaded.bands),
                )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RasterioError,
        GEOSException,
        ProjError,
        Timeout,
    ) as exc:
        result.update(status="failed", reason=str(exc))
    if rows:
        update_index(work.metadata / "scenes.csv", SCENE_FIELDS, ("park_id", "scene_id"), rows)
    result["elapsed_seconds"] = round(monotonic() - started, 3)
    result["updated_at"] = utc_now()
    if result["reason"]:
        LOGGER.warning("%s: %s (%s)", park_id, result["status"], result["reason"])
    return result


def run_data_pipeline(
    config: ProjectConfig,
    *,
    stage: Stage = "collect",
    city: str = "",
    city_code: str = "",
    region: str = "",
    country: str = "",
    osm_id: str = "",
    park_id: str = "",
    output_dir: Path | None = None,
    root: Path | None = None,
    limit: int | None = None,
    dry_run: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Выполнить один этап или коллекцию целиком, вернуть сводку с результатами.

    city/регион/страна/OSM ID задают географический поиск, park_id — известный парк.
    При dry_run выполняется поиск и чтение SCL без сохранения спутниковых GeoTIFF.
    Ошибки отдельного парка фиксируются в отчёте. Ошибка города записывается
    в отчёт и передаётся вызывающему коду. Пути сохраняются относительно root.
    """
    if stage not in ("parks", "search", "download", "collect"):
        raise ValueError("Неизвестный этап сбора")
    if limit is not None and limit < 1:
        raise ValueError("--limit должен быть положительным целым")
    if park_id and not PARK_ID.fullmatch(park_id):
        raise ValueError("Идентификатор парка должен иметь вид RND_001")
    if park_id and stage in ("parks", "collect"):
        raise ValueError("Для отдельного парка используйте этап search или download")
    if park_id:
        code = park_id[:3]
        location = CityLocation()
    else:
        city, code, location = _city_settings(config, city, city_code, region, country, osm_id)
    work = _workspace(config, (root or project_root()).resolve(), output_dir)
    work.metadata.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    outcomes = []
    with FileLock(work.metadata / ".collection.lock", timeout=60), raster_access(config.collection):
        if stage in ("parks", "collect"):
            try:
                inventory = _collect_parks(work, config, city, code, location, force)
            except (OSError, ValueError, LookupError, GEOSException, ProjError, Timeout) as exc:
                failure = _outcome(stage, code, "", started, status="failed")
                failure["reason"] = str(exc)
                generate_download_report(
                    work.metadata,
                    stage=stage,
                    city_code=code,
                    inventory=[],
                    outcomes=[failure],
                    elapsed_seconds=monotonic() - started,
                    dry_run=dry_run,
                )
                raise
            for item in read_rows(work.metadata / "excluded_parks.csv"):
                if item["city_code"] == code:
                    outcome = _outcome(stage, code, item["park_id"], started, status="excluded")
                    outcome["reason"] = item["reasons"]
                    outcomes.append(outcome)
        else:
            inventory = [
                row for row in read_rows(work.metadata / "parks.csv") if row["city_code"] == code
            ]
            if not inventory and (
                not (work.boundaries / code / "selected_parks.geojson").is_file() or park_id
            ):
                raise LookupError(f"Границы города {code} отсутствуют. Сначала выполните parks.")
        selected = [row for row in inventory if row["download_status"] != "excluded"]
        if park_id:
            selected = [row for row in selected if row["park_id"] == park_id]
            if not selected:
                raise LookupError(f"Парк {park_id} не найден среди отобранных парков.")
        if stage != "parks":
            scene_index = work.metadata / "scenes.csv"
            if not scene_index.exists():
                write_rows(scene_index, SCENE_FIELDS, [])
            for row in selected[:limit]:
                outcome = _process_park(
                    work,
                    config,
                    row,
                    stage,
                    skip_download=dry_run or stage == "search",
                    force=force,
                )
                outcomes.append(outcome)
                if not dry_run and stage != "search":
                    row.update(download_status=outcome["status"], updated_at=outcome["updated_at"])
                    update_index(work.metadata / "parks.csv", PARK_FIELDS, ("park_id",), [row])
                update_index(
                    work.metadata / "download_report.csv",
                    REPORT_FIELDS,
                    ("stage", "city_code", "park_id"),
                    [outcome],
                )
        summary = generate_download_report(
            work.metadata,
            stage=stage,
            city_code=code,
            inventory=inventory,
            outcomes=outcomes,
            elapsed_seconds=monotonic() - started,
            dry_run=dry_run,
        )
    LOGGER.info("Отчёт сохранён в %s", work.metadata / "download_summary.json")
    return summary
