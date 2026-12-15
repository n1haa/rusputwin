"""Обработка сцен, обнаружение исходных файлов и отчёты запуска."""

import contextlib
import hashlib
import json
import logging
import os
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import numpy as np
from filelock import FileLock

from rusputwin.data.storage import write_rows
from rusputwin.features.ndvi import calculate_ndvi
from rusputwin.utils.config import BANDS, ProjectConfig

from .alignment import align_bands
from .cloud_mask import create_scl_masks, create_valid_mask, remove_clouds
from .crop import crop_arrays
from .export import copy_file, prepare_annotation_data
from .loader import (
    Grid,
    ParkBoundary,
    Raster,
    band_paths,
    load_bands,
    load_metadata,
    load_park_boundary,
)
from .quality import calculate_quality_metrics
from .raster_io import save_mask, save_metadata, save_processed_image, save_quality_report
from .reflectance import convert_to_reflectance
from .stacking import FEATURE_ORDER, RGB_ORDER, stack_bands
from .validation import (
    PARK_ID,
    SCENE_ID,
    ValidationResult,
    project_boundary,
    validate_input_data,
    validate_scene_metadata,
)

LOG = logging.getLogger(__name__)
ALGORITHM_VERSION = "1.0.1"
ANNOTATION_FILES = (
    "rgb.tif",
    "park_mask.tif",
    "valid_mask.tif",
    "boundary.geojson",
    "label_template.tif",
    "metadata.json",
)
QUALITY_LEVELS = ("good", "warning", "poor", "invalid")
REPORT_FIELDS = (
    "city_code",
    "park_id",
    "date",
    "scene_id",
    "status",
    "quality",
    "valid_percentage",
    "cloud_percentage",
    "park_pixels",
    "valid_pixels",
    "nodata_pixels",
    "ndvi_mean",
    "duration_seconds",
    "output_path",
    "message",
)


@dataclass(frozen=True)
class Layout:
    """Каталоги одного набора входов и результатов."""

    root: Path
    raw: Path
    boundaries: Path
    processed: Path
    annotations: Path
    figures: Path
    tables: Path
    synthetic: bool = False

    def __post_init__(self) -> None:
        inputs = (self.raw.resolve(), self.boundaries.resolve())
        outputs = (
            self.processed.resolve(),
            self.annotations.resolve(),
            self.figures.resolve(),
            self.tables.resolve(),
        )
        for index, output in enumerate(outputs):
            if any(
                output.is_relative_to(other) or other.is_relative_to(output)
                for other in (*inputs, *outputs[:index])
            ):
                raise ValueError(f"Входные и выходные каталоги должны быть раздельными: {output}")


@dataclass(frozen=True)
class SceneInput:
    """Найденное окно Sentinel-2 и ожидаемая принадлежность файлов."""

    directory: Path
    boundary: Path
    city_code: str
    park_id: str
    date: str
    scene_id: str | None


def _is_day(value: str) -> bool:
    try:
        return date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def discover_scenes(
    layout: Layout,
    *,
    park_id: str | None = None,
    city: str | None = None,
    day: str | None = None,
    scene_id: str | None = None,
) -> list[SceneInput]:
    """Найти наборы каналов с отдельным каталогом сцены и с каталогом даты."""
    results = []
    for path in sorted(layout.raw.glob("*/*/*")):
        if not path.is_dir() or not _is_day(path.name):
            continue
        park = path.parent.name
        code = path.parent.parent.name
        if (
            not PARK_ID.fullmatch(park)
            or park.split("_")[0] != code
            or (park_id and park_id != park)
            or (city and city != code)
            or (day and day != path.name)
        ):
            continue
        boundary = layout.boundaries / code / "parks" / f"{park}.geojson"
        if not boundary.exists() and (path / "boundary.geojson").is_file():
            boundary = path / "boundary.geojson"
        if (path / "metadata.json").is_file() or any(path.glob("*.tif*")):
            key = None
            if scene_id is not None:
                with contextlib.suppress(OSError, ValueError):
                    key = load_metadata(path / "metadata.json").get("scene_id")
            if scene_id is None or key == scene_id:
                results.append(SceneInput(path, boundary, code, park, path.name, key))
        results.extend(
            SceneInput(
                child,
                child / "boundary.geojson"
                if not boundary.exists() and (child / "boundary.geojson").is_file()
                else boundary,
                code,
                park,
                path.name,
                child.name,
            )
            for child in sorted(path.iterdir())
            if child.is_dir()
            and SCENE_ID.fullmatch(child.name)
            and (scene_id is None or scene_id == child.name)
        )
    return results


def _read_scene_metadata(scene: SceneInput, layout: Layout) -> dict[str, Any]:
    metadata = load_metadata(scene.directory / "metadata.json")
    park, key, day = validate_scene_metadata(metadata)
    if park != scene.park_id or day != scene.date or scene.scene_id not in (None, key):
        raise ValueError("ID парка, дата или ID сцены не совпадают с путём исходных данных")
    if metadata.get("synthetic") and not layout.synthetic:
        raise ValueError("Синтетический снимок обрабатывается через --synthetic")
    if metadata.get("download_status", "success") not in {"success", "cached"}:
        raise ValueError("Сборщик ещё не подтвердил готовность снимка")
    return metadata


def _validate_scene(
    scene: SceneInput,
    metadata: dict[str, Any],
    config: ProjectConfig,
) -> tuple[dict[str, Raster], ParkBoundary, ValidationResult]:
    bands = load_bands(scene.directory, metadata)
    LOG.info("Загружено %d исходных каналов", len(bands))
    boundary = load_park_boundary(scene.boundary)
    checked = validate_input_data(
        bands,
        metadata,
        boundary,
        config.imagery,
        reference_band=config.preprocessing.reference_band,
        verified_offset_cog_root=config.preprocessing.verified_offset_cog_roots.get(
            metadata["scene_id"]
        ),
    )
    LOG.info("Проверка метаданных и покрытия парка завершена")
    if any(plan.offset_already_applied is not None for plan in checked.calibrations.values()):
        LOG.info("Подтверждена поправка BOA в COG, использованы действующие scale и offset")
    for warning in checked.warnings:
        LOG.warning("%s: %s", scene.park_id, warning)
    return bands, boundary, checked


def _sha256(path: Path) -> str:
    try:
        with path.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Исходный файл не найден: {path}") from exc


def _input_hashes(scene: SceneInput, metadata: dict[str, Any]) -> dict[str, str]:
    paths = band_paths(scene.directory, metadata)
    hashes = {
        "metadata": _sha256(scene.directory / "metadata.json"),
        "boundary": _sha256(scene.boundary),
    }
    for band, path in paths.items():
        hashes[band] = _sha256(path)
        expected = metadata.get("bands", {}).get(band, {})
        if "sha256" in expected and hashes[band] != expected["sha256"]:
            raise ValueError(
                f"{band}: контрольная сумма исходного файла отличается от metadata.json"
            )
        if "bytes" in expected and path.stat().st_size != expected["bytes"]:
            raise ValueError(f"{band}: размер исходного файла отличается от metadata.json")
        for extension in (".msk", ".aux.xml"):
            sidecar = path.with_name(path.name + extension)
            if sidecar.exists():
                hashes[f"{band}{extension}"] = _sha256(sidecar)
    return hashes


def _relative(path: Path, root: Path) -> str:
    absolute_path = path.absolute()
    try:
        relative_path = os.path.relpath(absolute_path, root)
    except ValueError:
        # Windows cannot construct a relative path across drives.
        return absolute_path.as_posix()
    return Path(relative_path).as_posix()


def _safe_child(root: Path, *parts: str) -> Path:
    path = root.joinpath(*parts)
    if path.resolve() != root.resolve().joinpath(*parts):
        raise ValueError(
            f"Выходной путь не должен перенаправляться через символическую ссылку: {path}"
        )
    return path


def _existing_metadata(directory: Path) -> dict[str, Any]:
    try:
        return load_metadata(directory / "metadata.json")
    except (OSError, ValueError):
        return {}


def _cached(
    prior: dict[str, Any],
    fingerprint: str,
    processed: Path,
    figures: Path,
    annotations: Path,
) -> bool:
    if prior.get("fingerprint") != fingerprint:
        return False
    try:
        for directory, key in (
            (processed, "processed"),
            (figures, "figures"),
            (annotations, "annotations"),
        ):
            for name in prior["files"][key]:
                if not (directory / name).is_file():
                    return False
        return (processed / "quality.json").is_file() and bool(prior["files"]["processed"])
    except (KeyError, TypeError):
        return False


def _stage_rasters(
    target: Path,
    grid: Grid,
    *,
    feature_stack: np.ndarray,
    rgb: np.ndarray,
    scl: np.ndarray,
    masks: dict[str, np.ndarray],
    full_grid: Grid,
    full_spectral: np.ndarray,
    full_scl: np.ndarray,
    scene_valid: np.ndarray,
    config: ProjectConfig,
    tags: dict[str, str],
) -> list[Path]:
    options = config.preprocessing.output
    kwargs = {"compression": options.compression, "tags": tags}
    files = [
        save_processed_image(target / "features.tif", feature_stack, grid, FEATURE_ORDER, **kwargs),
        save_processed_image(target / "reflectance.tif", feature_stack[:4], grid, BANDS, **kwargs),
        save_processed_image(target / "ndvi.tif", feature_stack[4], grid, ("NDVI",), **kwargs),
        save_processed_image(target / "rgb.tif", rgb, grid, RGB_ORDER, **kwargs),
        save_processed_image(target / "SCL.tif", scl, grid, ("SCL",), nodata=0, **kwargs),
        save_processed_image(
            target / "aligned" / "reflectance.tif", full_spectral, full_grid, BANDS, **kwargs
        ),
        save_processed_image(
            target / "aligned" / "scl.tif", full_scl, full_grid, ("SCL",), nodata=0, **kwargs
        ),
        save_mask(target / "aligned" / "scene_valid.tif", scene_valid, full_grid, **kwargs),
    ]
    files.extend(
        save_mask(target / f"{name}.tif", mask, grid, **kwargs) for name, mask in masks.items()
    )
    files.append(copy_file(target / "valid_mask.tif", target / "valid.tif"))
    if options.save_individual_bands:
        files.extend(
            save_processed_image(target / f"{name}.tif", data, grid, (name,), **kwargs)
            for name, data in zip(BANDS, feature_stack[:4], strict=True)
        )
    return files


def _generate(
    stage: Path,
    scene: SceneInput,
    layout: Layout,
    metadata: dict[str, Any],
    config: ProjectConfig,
    hashes: dict[str, str],
    fingerprint: str,
    parameters: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], ParkBoundary]:
    bands, boundary, checked = _validate_scene(scene, metadata, config)
    settings = config.preprocessing
    aligned, grid = align_bands(bands, settings, calibrations=checked.calibrations)
    LOG.info(
        "Каналы выровнены, шаг сетки %g м. SCL приведён ближайшим соседом",
        settings.target_resolution,
    )
    full_bands = {
        name: convert_to_reflectance(aligned[name], checked.calibrations[name]) for name in BANDS
    }
    LOG.info("Спектральные значения переведены в отражательную способность")
    full_scl_valid, full_reasons = create_scl_masks(
        aligned["SCL"],
        settings.cloud_mask.effective_classes,
        dilation_pixels=settings.cloud_mask.dilation_pixels,
    )
    full_spectral_valid = np.logical_and.reduce([np.isfinite(data) for data in full_bands.values()])
    crops, cropped_grid, park = crop_arrays(
        {
            **full_bands,
            **full_reasons,
            "SCL": aligned["SCL"],
            "scl_valid": full_scl_valid,
            "spectral_valid": full_spectral_valid,
        },
        grid,
        boundary,
        all_touched=settings.all_touched,
    )
    LOG.info(
        "Парк обрезан до окна %d × %d, сформированы маски облаков и теней",
        cropped_grid.width,
        cropped_grid.height,
    )
    ndvi, ndvi_invalid = calculate_ndvi(
        crops["B08"],
        crops["B04"],
        park & crops["spectral_valid"],
        epsilon=settings.ndvi.epsilon,
    )
    valid = create_valid_mask(park, crops["spectral_valid"], crops["scl_valid"], ~ndvi_invalid)
    masks = {
        "park_mask": park,
        "valid_mask": valid,
        "nodata_mask": park & (~crops["spectral_valid"] | (crops["SCL"] == 0)),
        "spectral_nodata_mask": park & ~crops["spectral_valid"],
        "ndvi_invalid_mask": park & crops["spectral_valid"] & ndvi_invalid,
        **{name: park & crops[name] for name in full_reasons},
    }
    quality = calculate_quality_metrics(
        park,
        valid,
        ndvi,
        masks,
        {name: crops[name] for name in BANDS},
        settings.quality,
    )
    LOG.info(
        "Пригодно для анализа %.1f%% территории. Статус %s",
        quality["valid_percentage"],
        quality["status"],
    )
    warnings = list(checked.warnings)
    if quality["ndvi_anomalous_pixels"]:
        warnings.append(
            "NDVI выходит за [-1, 1]; проверьте отрицательную BOA и малую сумму B08 и B04"
        )
    if any(quality["reflectance_anomalous_pixels_by_band"].values()):
        warnings.append("Внутри парка есть конечные значения BOA вне диапазона 0–1")
    if not valid.any():
        warnings.append("Пригодных пикселей нет; снимок сохранён со статусом invalid")
    for warning in warnings[len(checked.warnings) :]:
        LOG.warning("%s: %s", scene.park_id, warning)
    spectral = {name: remove_clouds(crops[name], ~valid) for name in BANDS}
    features = stack_bands(spectral, remove_clouds(ndvi, ~valid))
    # RGB для разметки показывает исходную поверхность в парке, в том числе облака.
    rgb = np.stack([np.where(park, crops[name], np.nan) for name in RGB_ORDER])
    synthetic = layout.synthetic or bool(metadata.get("synthetic"))
    tags = {key: metadata[key] for key in ("park_id", "scene_id", "date")}
    tags.update(synthetic=str(synthetic).lower(), source=metadata.get("source", "не указан"))
    LOG.info("NDVI рассчитан, собран стек из %d каналов", len(FEATURE_ORDER))

    output = stage / "processed"
    processed_files = _stage_rasters(
        output,
        cropped_grid,
        feature_stack=features,
        rgb=rgb,
        scl=np.where(park, crops["SCL"], 0).astype(np.uint8),
        masks=masks,
        full_grid=grid,
        full_spectral=np.stack([full_bands[name] for name in BANDS]),
        full_scl=aligned["SCL"],
        scene_valid=full_spectral_valid & full_scl_valid,
        config=config,
        tags=tags,
    )
    processed_files.append(save_quality_report(output / "quality.json", quality))
    previews = []
    if settings.output.save_previews:
        from .visualization import create_processing_report

        label = f"{scene.park_id}  /  {scene.date}"
        if synthetic:
            label += "  /  СИНТЕТИЧЕСКИЕ ДАННЫЕ"
        subtitle = f"Предобработка Sentinel-2 • пригодно {quality['valid_percentage']:.1f}% парка"
        previews = create_processing_report(
            stage / "figures",
            rgb=np.stack([full_bands[name] for name in RGB_ORDER]),
            grid=grid,
            geometry=project_boundary(boundary, grid.crs),
            cropped_rgb=rgb,
            cropped_grid=cropped_grid,
            ndvi=features[-1],
            park=park,
            masks=masks,
            label=label,
            subtitle=subtitle,
        )

    payload = {
        **tags,
        "synthetic": synthetic,
        "city_code": scene.city_code,
        "park_name": metadata.get("park_name", boundary.properties.get("park_name", scene.park_id)),
        "city": metadata.get(
            "city",
            boundary.properties.get("city", config.cities.get(scene.city_code, scene.city_code)),
        ),
        "processed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "source_path": _relative(scene.directory, layout.root),
        "boundary_path": _relative(scene.boundary, layout.root),
        "source_provenance": metadata.get("provenance", {}),
        "source_acquired_at": metadata.get("acquired_at"),
        "processed_channels": [*FEATURE_ORDER, "SCL"],
        "feature_order": list(FEATURE_ORDER),
        "rgb_order": list(RGB_ORDER),
        "resolution": list(cropped_grid.resolution),
        "crs": cropped_grid.crs.to_string(),
        "transform": list(tuple(cropped_grid.transform)[:6]),
        "width": cropped_grid.width,
        "height": cropped_grid.height,
        "radiometry": {name: asdict(value) for name, value in checked.calibrations.items()},
        "excluded_scl_classes": list(settings.cloud_mask.effective_classes),
        "parameters": parameters,
        "algorithm_version": ALGORITHM_VERSION,
        "quality": quality["status"],
        "warnings": warnings,
        "input_sha256": hashes,
        "fingerprint": fingerprint,
        "files": {
            "processed": [path.relative_to(output).as_posix() for path in processed_files],
            "figures": [path.name for path in previews],
            "annotations": list(ANNOTATION_FILES) if settings.output.prepare_annotations else [],
        },
    }
    return payload, quality, boundary


def _publish(
    stage: Path,
    output: Path,
    figures: Path,
    annotations: Path,
    payload: dict[str, Any],
    boundary: ParkBoundary,
) -> None:
    marker = output / "metadata.json"
    previous = _existing_metadata(output)
    marker.unlink(missing_ok=True)
    for name in payload["files"]["figures"]:
        copy_file(stage / "figures" / name, figures / name)
    if payload["files"]["annotations"]:
        warnings = prepare_annotation_data(
            stage / "processed",
            boundary,
            annotations,
            payload,
            compression=payload["parameters"]["preprocessing"]["output"]["compression"],
        )
        payload["warnings"].extend(warnings)
        for warning in warnings:
            LOG.warning("%s", warning)
        LOG.info("Подготовлены файлы для разметчиков")
    for name in payload["files"]["processed"]:
        destination = _safe_child(output, *Path(name).parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.replace(stage / "processed" / name, destination)
    for band in BANDS:
        name = f"{band}.tif"
        if (
            name in previous.get("files", {}).get("processed", [])
            and name not in payload["files"]["processed"]
        ):
            (output / name).unlink(missing_ok=True)
    save_metadata(marker, payload)


def process_scene(
    scene: SceneInput,
    layout: Layout,
    config: ProjectConfig,
    *,
    action: str = "run",
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Обработать одну сцену, проверить входы или обновить комплект разметки."""
    metadata = _read_scene_metadata(scene, layout)
    key = metadata["scene_id"]
    result = {"scene_id": key}
    if action == "validate" or dry_run:
        _input_hashes(scene, metadata)
        _, _, validated = _validate_scene(scene, metadata, config)
        return {**result, "status": "validated", "message": " | ".join(validated.warnings)}
    output = _safe_child(layout.processed, scene.park_id, key)
    figures = _safe_child(layout.figures, scene.park_id, scene.date, key)
    annotations = _safe_child(layout.annotations, scene.park_id, key)
    result["output_path"] = _relative(output, layout.root)
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = _safe_child(layout.processed, scene.park_id, f".{key}.lock")
    with FileLock(lock, timeout=60):
        prior = _existing_metadata(output)
        if prior and prior.get("date") != scene.date:
            raise ValueError("Один scene_id использован для разных дат этого парка")
        if action == "annotations":
            if not prior:
                raise ValueError("Для комплекта разметки сначала обработайте сцену")
            expected = prior.get("input_sha256", {}).get("boundary")
            if expected != _sha256(scene.boundary):
                raise ValueError("Граница изменилась после обработки, повторите run")
            warnings = prepare_annotation_data(
                output,
                load_park_boundary(scene.boundary),
                annotations,
                prior,
                compression=config.preprocessing.output.compression,
            )
            for warning in warnings:
                LOG.warning("%s", warning)
            return {
                **result,
                "status": "annotations",
                "quality": prior["quality"],
                "message": " | ".join(warnings),
            }
        if action != "run":
            raise ValueError(f"Неизвестный этап {action}")
        hashes = _input_hashes(scene, metadata)
        parameters = {
            "preprocessing": asdict(config.preprocessing),
            "imagery": asdict(config.imagery),
        }
        fingerprint = hashlib.sha256(
            json.dumps(
                [
                    ALGORITHM_VERSION,
                    hashes,
                    parameters,
                    layout.synthetic,
                    config.cities.get(scene.city_code),
                ],
                sort_keys=True,
            ).encode()
        ).hexdigest()
        if not force and _cached(prior, fingerprint, output, figures, annotations):
            try:
                quality = load_metadata(output / "quality.json")
                if quality["status"] == prior.get("quality"):
                    return _quality_result(result, quality, "cached", prior["warnings"])
            except (OSError, ValueError, KeyError):
                LOG.warning("Отчёт качества повреждён, сцена будет обработана повторно")
        with TemporaryDirectory(dir=output.parent, prefix=f".{key}-") as temporary:
            stage = Path(temporary)
            payload, quality, boundary = _generate(
                stage,
                scene,
                layout,
                metadata,
                config,
                hashes,
                fingerprint,
                parameters,
            )
            if _input_hashes(scene, metadata) != hashes:
                raise ValueError(
                    "Исходные файлы изменились во время обработки, запустите её повторно"
                )
            _publish(stage, output, figures, annotations, payload, boundary)
        LOG.info("Результаты сохранены в %s", result["output_path"])
        return _quality_result(result, quality, "processed", payload["warnings"])


def _quality_result(
    result: dict[str, Any],
    quality: dict[str, Any],
    status: str,
    warnings: list[str],
) -> dict[str, Any]:
    return {
        **result,
        "status": status,
        "quality": quality["status"],
        **{
            name: quality[name]
            for name in (
                "valid_percentage",
                "cloud_percentage",
                "park_pixels",
                "valid_pixels",
                "nodata_pixels",
                "ndvi_mean",
            )
        },
        "message": " | ".join(warnings),
    }


def run_batch(
    scenes: list[SceneInput],
    layout: Layout,
    config: ProjectConfig,
    *,
    action: str = "run",
    force: bool = False,
    dry_run: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Обработать список сцен независимо и сформировать CSV и JSON по запуску."""
    start = perf_counter()
    rows = []
    for scene in scenes:
        item_start = perf_counter()
        row = dict(
            city_code=scene.city_code,
            park_id=scene.park_id,
            date=scene.date,
            scene_id=scene.scene_id or "",
        )
        LOG.info(
            "Начало обработки парка %s (%s, %s)",
            scene.park_id,
            scene.date,
            scene.scene_id or scene.directory.name,
        )
        try:
            row.update(
                process_scene(
                    scene,
                    layout,
                    config,
                    action=action,
                    force=force,
                    dry_run=dry_run,
                )
            )
        except (ValueError, OSError) as exc:
            LOG.error("%s: %s", scene.park_id, exc)
            row.update(status="error", message=str(exc))
        except Exception as exc:
            LOG.exception("Ошибка обработки парка %s", scene.park_id)
            row.update(status="error", message=f"{type(exc).__name__}: {exc}")
        row["duration_seconds"] = round(perf_counter() - item_start, 3)
        rows.append(row)
    statuses = Counter(row["status"] for row in rows)
    levels = Counter(row["quality"] for row in rows if "quality" in row)
    summary = {
        "found": len(scenes),
        "processed": statuses["processed"],
        "skipped": statuses["cached"],
        "errors": statuses["error"],
        "validated": statuses["validated"],
        "annotations": statuses["annotations"]
        + statuses["processed"] * config.preprocessing.output.prepare_annotations,
        "quality": {key: levels[key] for key in QUALITY_LEVELS},
        "duration_seconds": round(perf_counter() - start, 3),
    }
    if not dry_run:
        report = _safe_child(layout.tables, "preprocessing_report.csv")
        summary_path = _safe_child(layout.tables, "preprocessing_summary.json")
        with FileLock(_safe_child(layout.tables, ".preprocessing.lock"), timeout=60):
            write_rows(report, REPORT_FIELDS, rows)
            save_metadata(summary_path, summary)
    LOG.info(
        "Найдено %d, обработано %d, пропущено %d, проверено %d, комплектов разметки %d, "
        "ошибок %d. Качество: good %d, warning %d, poor %d, invalid %d. Время %.2f с",
        summary["found"],
        summary["processed"],
        summary["skipped"],
        summary["validated"],
        summary["annotations"],
        summary["errors"],
        *summary["quality"].values(),
        summary["duration_seconds"],
    )
    return rows, summary
