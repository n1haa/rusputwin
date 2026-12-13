"""Возобновляемая загрузка спектральных каналов Sentinel-2 L2A."""

import hashlib
import json
import logging
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import rasterio
from filelock import FileLock
from rasterio.enums import MaskFlags
from rasterio.errors import RasterioError

from rusputwin.data.geometry import AreaGeometry, BBox, buffered_geometry
from rusputwin.data.raster import raster_access, raster_window
from rusputwin.data.satellite import ASSET_KEYS, Asset, Scene, get_scene, search_satellite_scenes
from rusputwin.data.storage import atomic_path, save_json
from rusputwin.utils.config import CollectionConfig, ImageryConfig

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class DownloadResult:
    """Проверенные файлы, метаданные каналов и объём новой записи в байтах."""

    bands: dict[str, dict[str, Any]]
    written_bytes: int

    @property
    def cached(self) -> bool:
        """Сообщить, что все каналы уже находились в проверенном кэше."""
        return self.written_bytes == 0


class DownloadError(ConnectionError):
    """Ошибка получения канала с результатом завершённых файлов."""

    def __init__(self, message: str, result: DownloadResult) -> None:
        super().__init__(message)
        self.result = result


def public_href(href: str) -> str:
    """Вернуть ссылку для метаданных без учётных данных, строки запроса и фрагмента."""
    url = urlsplit(href)
    return urlunsplit((url.scheme, url.netloc.rsplit("@", 1)[-1], url.path, "", ""))


def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _verify_band(path: Path, record: dict[str, Any], band: str) -> bool:
    try:
        if path.stat().st_size != record["bytes"] or _digest(path) != record["sha256"]:
            return False
        with rasterio.open(path) as source:
            return (
                source.count == 1
                and source.driver == "GTiff"
                and source.crs is not None
                and source.descriptions == (band,)
            )
    except (OSError, RasterioError, KeyError):
        return False


def _write_band(
    path: Path, band: str, asset: Asset, area: AreaGeometry | None, scene: Scene, resolution: int
) -> dict[str, Any]:
    with rasterio.open(asset.href) as source:
        if source.count != 1 or not all(math.isclose(step, resolution) for step in source.res):
            raise ValueError(f"{band}: ожидался один слой с разрешением {resolution} м")
        window = raster_window(source, area, boundless=True)
        nodata = asset.nodata if asset.nodata is not None else source.nodata
        has_padding = (
            window.col_off < 0
            or window.row_off < 0
            or window.col_off + window.width > source.width
            or window.row_off + window.height > source.height
        )
        if has_padding and nodata is None:
            raise ValueError(f"{band}: для окна за пределами тайла требуется NoData")
        values = source.read(1, window=window, boundless=has_padding, fill_value=nodata)
        scale = asset.scale if asset.scale is not None else source.scales[0]
        offset = asset.offset if asset.offset is not None else source.offsets[0]
        transform = source.window_transform(window)
        dtype = source.dtypes[0]
        crs = source.crs
        with (
            atomic_path(path) as temporary,
            rasterio.open(
                temporary,
                "w",
                driver="GTiff",
                count=1,
                width=int(window.width),
                height=int(window.height),
                transform=transform,
                crs=crs,
                dtype=dtype,
                nodata=nodata,
                compress="deflate",
                BIGTIFF="IF_SAFER",
            ) as target,
        ):
            target.write(values, 1)
            if set(source.mask_flag_enums[0]) & {MaskFlags.per_dataset, MaskFlags.alpha}:
                target.write_mask(source.read_masks(1, window=window, boundless=has_padding))
            target.scales = (scale,)
            target.offsets = (offset,)
            target.set_band_description(1, band)
            target.update_tags(scene_id=scene.scene_id, date=scene.timestamp.date().isoformat())
            bounds = list(target.bounds)
    if isinstance(nodata, float) and not math.isfinite(nodata):
        nodata = "NaN" if math.isnan(nodata) else str(nodata)
    return {
        "file": path.name,
        "resolution": [abs(transform.a), abs(transform.e)],
        "dtype": dtype,
        "width": int(window.width),
        "height": int(window.height),
        "nodata": nodata,
        "crs": crs.to_string(),
        "transform": list(transform)[:6],
        "bounds": bounds,
        "scale": scale,
        "offset": offset,
        "asset": public_href(asset.href),
        "bytes": path.stat().st_size,
        "sha256": _digest(path),
    }


def _recipes(
    assets: dict[str, Asset], area: AreaGeometry | None, resolutions: dict[str, int]
) -> dict[str, str]:
    return {
        band: hashlib.sha256(
            repr(
                (
                    1,
                    public_href(asset.href),
                    asset.scale,
                    asset.offset,
                    asset.nodata,
                    area.wkb_hex if area is not None else None,
                    resolutions[band],
                )
            ).encode()
        ).hexdigest()
        for band, asset in assets.items()
        if band in resolutions
    }


def download_spectral_bands(
    scene: Scene,
    output_dir: Path,
    *,
    area: AreaGeometry | None,
    imagery: ImageryConfig,
    settings: CollectionConfig,
    force: bool = False,
) -> DownloadResult:
    """Сохранить нативные окна всех каналов scene в output_dir и вернуть их метаданные.

    area — полигон WGS 84 для bbox с настроенным буфером; None явно запрашивает
    полную гранулу. Проверяет размер и SHA-256 перед повторным использованием.
    DownloadError содержит уже готовые каналы, OSError означает сбой локальной записи.
    """
    padded = buffered_geometry(area, settings.buffer_meters) if area is not None else None
    resolutions = {band: imagery.resolution for band in imagery.bands}
    resolutions[imagery.classification_layer] = imagery.scl_resolution
    recipes = _recipes(scene.assets, padded, resolutions)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / ".download.json"
    with FileLock(output_dir / ".download.lock", timeout=60), raster_access(settings):
        try:
            cached = json.loads(manifest.read_text(encoding="utf-8"))
            if not isinstance(cached, dict):
                cached = {}
        except (FileNotFoundError, UnicodeError, json.JSONDecodeError):
            cached = {}
        records = {}
        written = 0
        for band, resolution in resolutions.items():
            path = output_dir / f"{band}.tif"
            record = cached.get(band, {})
            if (
                not force
                and band in recipes
                and isinstance(record, dict)
                and record.get("recipe") == recipes[band]
                and _verify_band(path, record, band)
            ):
                LOGGER.info("Проверенный канал %s используется из кэша", band)
                records[band] = record
                continue
            LOGGER.info("Загрузка канала %s", band)
            try:
                if band not in scene.assets:
                    raise ValueError("в STAC отсутствует GeoTIFF нужного канала")
                result = _write_band(path, band, scene.assets[band], padded, scene, resolution)
                records[band] = {**result, "recipe": recipes[band]}
                written += result["bytes"]
                cached[band] = records[band]
                save_json(manifest, cached)
            except RasterioError as exc:
                host = urlsplit(scene.assets[band].href).hostname
                raise DownloadError(
                    f"{band}: ошибка чтения или записи GeoTIFF ({host or 'локальный источник'})",
                    DownloadResult(records, written),
                ) from exc
            except (OSError, ValueError) as exc:
                raise DownloadError(f"{band}: {exc}", DownloadResult(records, written)) from exc
        return DownloadResult(records, written)


def find_sentinel_scenes(
    bbox: BBox,
    start_date: date,
    end_date: date,
    *,
    max_cloud_cover: float,
    settings: ImageryConfig,
) -> list[str]:
    """Вернуть STAC ID Sentinel-2 L2A для bbox WGS 84 и включительных дат.

    ValueError возникает при неверных настройках, ConnectionError — при сбое STAC.
    """
    options = CollectionConfig(
        date_from=start_date, date_to=end_date, max_cloud_cover=max_cloud_cover
    )
    required = {*settings.bands, settings.classification_layer}
    return [
        scene.scene_id
        for scene in search_satellite_scenes(bbox, options)
        if required.issubset(scene.assets)
    ]


def download_sentinel_scene(
    scene_id: str, output_dir: Path, *, settings: ImageryConfig
) -> dict[str, Path]:
    """Сохранить полную гранулу, когда вызывающему коду нужны сцена и нативные слои.

    Возвращает пути пяти GeoTIFF. Для одного парка вызывайте download_spectral_bands
    с полигоном. Возможны ValueError, ConnectionError и OSError.
    """
    options = CollectionConfig()
    scene = get_scene(scene_id, options)
    result = download_spectral_bands(
        scene, output_dir, area=None, imagery=settings, settings=options
    )
    return {band: output_dir / f"{band}.tif" for band in ASSET_KEYS if band in result.bands}
