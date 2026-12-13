"""Чтение нативных окон Sentinel-2 через Rasterio и HTTP Range."""

from collections.abc import Iterator
from contextlib import contextmanager
from math import ceil, floor

import rasterio
from rasterio.io import DatasetReader
from rasterio.windows import Window

from rusputwin.data.geometry import AreaGeometry, project_geometry
from rusputwin.data.network import USER_AGENT
from rusputwin.utils.config import CollectionConfig


@contextmanager
def raster_access(settings: CollectionConfig) -> Iterator[None]:
    """Настроить временные тайм-ауты, повторы и общий кэш блоков GDAL для серии чтений."""
    with rasterio.Env(
        GDAL_HTTP_USERAGENT=USER_AGENT,
        GDAL_HTTP_CONNECTTIMEOUT=str(min(settings.timeout_seconds, 10)),
        GDAL_HTTP_TIMEOUT=str(settings.timeout_seconds),
        GDAL_HTTP_MAX_RETRY=str(settings.retries),
        GDAL_HTTP_RETRY_DELAY="1",
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        GDAL_TIFF_INTERNAL_MASK=True,
        CPL_VSIL_CURL_CACHE_SIZE=32 * 1024 * 1024,
    ):
        yield


def raster_window(
    dataset: DatasetReader, area: AreaGeometry | None, *, boundless: bool = False
) -> Window:
    """Вернуть целочисленное окно area WGS 84 или полное окно при area=None.

    Сохраняет нативную сетку, при boundless дополняет края. ValueError
    возникает при отсутствующей CRS, неподдерживаемой сетке или пустом пересечении.
    """
    if not dataset.crs or not dataset.crs.is_projected:
        raise ValueError("У растра отсутствует метрическая проекция")
    transform = dataset.transform
    if transform.b or transform.d or transform.a <= 0 or transform.e >= 0:
        raise ValueError("Неподдерживаемая ориентация сетки растра")
    full = Window(0, 0, dataset.width, dataset.height)
    if area is None:
        return full
    projected = project_geometry(area, "EPSG:4326", dataset.crs.to_wkt())
    window = dataset.window(*projected.bounds)
    left, top = floor(window.col_off), floor(window.row_off)
    right, bottom = ceil(window.col_off + window.width), ceil(window.row_off + window.height)
    if min(right, full.width) <= max(left, 0) or min(bottom, full.height) <= max(top, 0):
        raise ValueError("Границы растра не пересекаются с областью")
    result = Window(left, top, right - left, bottom - top)
    return result if boundless else result.intersection(full)
