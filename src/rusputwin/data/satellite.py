"""Поиск Sentinel-2 L2A и оценка сцены по SCL внутри контура парка."""

import json
import logging
import math
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urljoin, urlsplit

import numpy as np
import rasterio
from rasterio.features import geometry_mask
from shapely.geometry import box, mapping, shape

from rusputwin.data.geometry import (
    AreaGeometry,
    BBox,
    metric_crs,
    project_geometry,
    validate_geometry,
)
from rusputwin.data.network import ServiceHTTPError, request, response_json
from rusputwin.data.raster import raster_window
from rusputwin.utils.config import CollectionConfig, ImageryConfig

ASSET_KEYS = {"B02": "blue", "B03": "green", "B04": "red", "B08": "nir", "SCL": "scl"}
PATH_ID = re.compile(r"[A-Za-z0-9_-]{1,200}")
CLOUD_CLASSES = (3, 8, 9, 10)
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Asset:
    """COG и параметры его нативных значений."""

    href: str
    scale: float | None = None
    offset: float | None = None
    nodata: float | None = None
    resolution: float | None = None


@dataclass(frozen=True)
class Scene:
    """Гранула из STAC с геометрией покрытия и нужными каналами."""

    scene_id: str
    timestamp: datetime
    satellite: str
    cloud_cover: float
    geometry: AreaGeometry
    assets: dict[str, Asset]
    collection: str
    product_id: str | None = None
    boa_offset_applied: bool | None = None
    processing_baseline: str | None = None


@dataclass(frozen=True)
class SceneQuality:
    """Доли по SCL в процентах и код непригодности при наличии."""

    coverage: float
    park_cloud: float
    usable: float
    reason: str = ""


def _scene(item: dict[str, Any], collection: str) -> Scene:
    properties = item["properties"]
    scene_id = item["id"]
    if not PATH_ID.fullmatch(scene_id):
        raise ValueError(f"Недопустимый идентификатор сцены {scene_id!r}")
    assets = {}
    for band, common_name in ASSET_KEYS.items():
        raw = item["assets"].get(common_name) or item["assets"].get(band)
        if not raw or urlsplit(raw["href"]).scheme not in {"https", "http"}:
            continue
        if not raw.get("type", "").startswith("image/tiff"):
            continue
        raster = (raw.get("raster:bands") or [{}])[0]
        assets[band] = Asset(
            raw["href"],
            raster.get("scale"),
            raster.get("offset"),
            raster.get("nodata"),
            raster.get("spatial_resolution"),
        )
    timestamp = datetime.fromisoformat(properties["datetime"])
    if timestamp.tzinfo is None:
        raise ValueError("STAC вернул дату сцены без часового пояса")
    offset_applied = properties.get("earthsearch:boa_offset_applied")
    baseline = properties.get("s2:processing_baseline")
    return Scene(
        scene_id,
        timestamp.astimezone(UTC),
        properties.get("platform", "Sentinel-2"),
        float(properties["eo:cloud_cover"]),
        validate_geometry(shape(item["geometry"])),
        assets,
        collection,
        properties.get("s2:product_uri") or properties.get("sentinel:product_id"),
        boa_offset_applied=offset_applied if isinstance(offset_applied, bool) else None,
        processing_baseline=str(baseline) if baseline is not None else None,
    )


def _pages(
    url: str, method: str, payload: dict[str, Any], settings: CollectionConfig
) -> list[dict[str, Any]]:
    base = urlsplit(url)
    initial = payload
    visited = set()
    items = []
    while url:
        target = urlsplit(url)
        key = method, url, repr(payload)
        if (
            target.netloc != base.netloc
            or target.scheme != base.scheme
            or method not in ("GET", "POST")
            or key in visited
        ):
            raise ConnectionError("STAC вернул некорректную ссылку следующей страницы")
        visited.add(key)
        kwargs = {"json": payload} if method == "POST" else {"params": payload}
        page = response_json(request(method, url, settings, **kwargs))
        if not isinstance(page, dict) or not isinstance(page.get("features"), list):
            raise ConnectionError("STAC вернул неизвестный формат страницы поиска")
        items.extend(page["features"])
        matched = page.get("numberMatched")
        if not page["features"] or (type(matched) is int and len(items) >= matched):
            break
        link = next((link for link in page.get("links", []) if link.get("rel") == "next"), None)
        if link is None:
            break
        url = urljoin(url, link.get("href", ""))
        method = link.get("method", "GET").upper()
        payload = link.get("body") or {}
        if method == "POST" and link.get("merge"):
            payload = {**initial, **payload}
    return items


def search_satellite_scenes(area: AreaGeometry | BBox, settings: CollectionConfig) -> list[Scene]:
    """Найти уникальные сцены с COG в пределах полигона WGS 84 или bbox west/south/east/north.

    Учитывает даты включительно и лимит облачности. Возвращает список сцен,
    упорядоченных по облачности каталога. Ошибки ответа STAC дают ConnectionError.
    """
    if isinstance(area, tuple):
        if len(area) != 4 or not (
            -180 <= area[0] < area[2] <= 180 and -90 <= area[1] < area[3] <= 90
        ):
            raise ValueError("Ожидается bbox WGS 84 в порядке запад, юг, восток, север")
        footprint = box(*area)
    else:
        footprint = validate_geometry(area)
    interval = f"{settings.date_from}T00:00:00Z/{settings.date_to}T23:59:59.999999Z"
    filter_cloud = {"eo:cloud_cover": {"lte": settings.max_cloud_cover}}
    url = f"{settings.stac_url.rstrip('/')}/search"
    bbox_query = {
        "collections": settings.stac_collection,
        "bbox": ",".join(str(value) for value in footprint.bounds),
        "datetime": interval,
        "query": json.dumps(filter_cloud),
        "limit": 100,
    }
    if isinstance(area, tuple) or settings.search_geometry == "bbox":
        items = _pages(url, "GET", bbox_query, settings)
    else:
        payload = {
            "collections": [settings.stac_collection],
            "intersects": mapping(footprint),
            "datetime": interval,
            "query": filter_cloud,
            "limit": 100,
        }
        try:
            items = _pages(url, "POST", payload, settings)
        except ServiceHTTPError as exc:
            if exc.status not in (403, 405, 414):
                raise
            LOGGER.info("STAC не принял запрос с полигоном, проверяем bbox и пересечение локально")
            items = _pages(url, "GET", bbox_query, settings)

    scenes = {}
    for item in items:
        if item.get("collection", settings.stac_collection) != settings.stac_collection:
            continue
        try:
            scene = _scene(item, settings.stac_collection)
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            raise ConnectionError("STAC вернул некорректные данные сцены") from exc
        if (
            settings.date_from <= scene.timestamp.date() <= settings.date_to
            and 0 <= scene.cloud_cover <= settings.max_cloud_cover
            and scene.geometry.intersects(footprint)
        ):
            scenes[scene.scene_id] = scene
    return sorted(scenes.values(), key=lambda scene: (scene.cloud_cover, scene.scene_id))


def get_scene(scene_id: str, settings: CollectionConfig) -> Scene:
    """Получить метаданные конкретной сцены по STAC ID. Возможны ValueError и ConnectionError."""
    if not PATH_ID.fullmatch(scene_id):
        raise ValueError("Некорректный STAC ID сцены")
    url = f"{settings.stac_url.rstrip('/')}/collections/{settings.stac_collection}/items/{scene_id}"
    item = response_json(request("GET", url, settings))
    try:
        return _scene(item, settings.stac_collection)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ConnectionError("STAC вернул некорректные данные сцены") from exc


def evaluate_scene_quality(
    scene: Scene, park: AreaGeometry, imagery: ImageryConfig, settings: CollectionConfig
) -> SceneQuality:
    """Оценить доступность, облака и пригодные пиксели SCL по центрам ячеек внутри парка.

    Возвращает причину отказа, если нет всех каналов, целой гранулы или пригодного SCL.
    RasterioError означает ошибку чтения источника. SCL читается в родной сетке.
    """
    if not set(ASSET_KEYS).issubset(scene.assets):
        return SceneQuality(0, 0, 0, "missing_assets")
    if not scene.geometry.covers(park):
        crs = metric_crs(park)
        coverage = (
            100
            * project_geometry(scene.geometry.intersection(park), "EPSG:4326", crs).area
            / project_geometry(park, "EPSG:4326", crs).area
        )
        if coverage < 100 - 1e-6:
            return SceneQuality(coverage, 0, 0, "park_crosses_tile_edge")
    asset = scene.assets["SCL"]
    with rasterio.open(asset.href) as source:
        if not all(math.isclose(step, imagery.scl_resolution) for step in source.res):
            return SceneQuality(0, 0, 0, "unexpected_scl_resolution")
        try:
            window = raster_window(source, park, boundless=True)
        except ValueError:
            return SceneQuality(0, 0, 0, "park_crosses_tile_edge")
        projected = project_geometry(park, "EPSG:4326", source.crs.to_wkt())
        inside = geometry_mask(
            [mapping(projected)],
            (int(window.height), int(window.width)),
            source.window_transform(window),
            invert=True,
        )
        if not inside.any():
            return SceneQuality(0, 0, 0, "no_scl_pixel_centers")
        boundless = (
            window.col_off < 0
            or window.row_off < 0
            or window.col_off + window.width > source.width
            or window.row_off + window.height > source.height
        )
        scl = source.read(1, window=window, boundless=boundless, masked=True, fill_value=0)[inside]
    values = scl.filled(0)
    present = (values >= 1) & (values <= 11) & ~np.ma.getmaskarray(scl)
    coverage = 100 * np.count_nonzero(present) / values.size
    if not present.any():
        return SceneQuality(0, 0, 0, "incomplete_scl_coverage")
    cloud = (
        100 * np.count_nonzero(present & np.isin(values, CLOUD_CLASSES)) / np.count_nonzero(present)
    )
    usable = (
        100
        * np.count_nonzero(present & ~np.isin(values, imagery.invalid_scl_classes))
        / values.size
    )
    reason = ""
    if coverage < 100:
        reason = "incomplete_scl_coverage"
    elif cloud > settings.max_park_cloud_cover:
        reason = "park_cloud_limit"
    elif usable < settings.min_park_usable_cover:
        reason = "insufficient_usable_scl"
    return SceneQuality(coverage, cloud, usable, reason)


def select_best_scene(
    candidates: list[tuple[Scene, SceneQuality]], preferred_resolution: int
) -> tuple[Scene, SceneQuality] | None:
    """Выбрать пригодную сцену по разрешению, пригодности, местной и общей облачности."""

    def rank(candidate: tuple[Scene, SceneQuality]) -> tuple[float, float, float, float, str]:
        scene, quality = candidate
        resolution = scene.assets["B04"].resolution
        delta = abs(resolution - preferred_resolution) if resolution else math.inf
        return delta, -quality.usable, quality.park_cloud, scene.cloud_cover, scene.scene_id

    return min((item for item in candidates if not item[1].reason), key=rank, default=None)
