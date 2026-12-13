"""Чтение георастров, описания сцены и контура парка."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from numpy.typing import NDArray
from rasterio.crs import CRS
from rasterio.errors import RasterioError
from rasterio.transform import Affine
from shapely import MultiPolygon, Polygon
from shapely.errors import GEOSException
from shapely.geometry import shape
from shapely.geometry.polygon import orient

from rusputwin.utils.config import BANDS

REQUIRED_BANDS = (*BANDS, "SCL")


@dataclass(frozen=True)
class Grid:
    """Геопривязка и размер прямоугольной матрицы."""

    crs: CRS
    transform: Affine
    width: int
    height: int

    @property
    def shape(self) -> tuple[int, int]:
        """Вернуть размер в порядке строк и столбцов."""
        return self.height, self.width

    @property
    def resolution(self) -> tuple[float, float]:
        """Вернуть размеры пикселя в единицах CRS."""
        return (
            float(np.hypot(self.transform.a, self.transform.d)),
            float(np.hypot(self.transform.b, self.transform.e)),
        )

    @property
    def footprint(self) -> Polygon:
        """Вернуть полигон по четырём углам растра."""
        corners = [(0, 0), (self.width, 0), (self.width, self.height), (0, self.height)]
        return Polygon([self.transform @ corner for corner in corners])


@dataclass(frozen=True)
class Raster:
    """Значения с NaN вместо пропусков и сведения исходного GeoTIFF."""

    data: NDArray[np.floating]
    grid: Grid
    dtype: str
    nodata: float | None
    scale: float
    offset: float
    tags: dict[str, str]
    descriptions: tuple[str | None, ...]


@dataclass(frozen=True)
class ParkBoundary:
    """Контур парка, его система координат и атрибуты."""

    geometry: Polygon | MultiPolygon
    crs: CRS
    properties: dict[str, Any]


def load_image(path: Path, *, multiband: bool = False) -> Raster:
    """Прочитать GeoTIFF с внутренней маской, NoData и геопривязкой."""
    if not path.is_file():
        raise FileNotFoundError(f"Растр не найден: {path}")
    try:
        with rasterio.open(path) as source:
            if source.driver != "GTiff" or source.count == 0 or source.width * source.height == 0:
                raise ValueError(f"{path}: требуется непустой GeoTIFF")
            if not multiband and source.count != 1:
                raise ValueError(f"{path}: требуется одноканальный GeoTIFF")
            if not source.crs:
                raise ValueError(f"{path}: отсутствует CRS")
            transform = source.transform
            if (
                not np.isfinite(tuple(transform)).all()
                or transform.determinant == 0
                or transform in (Affine.identity(), Affine.scale(1, -1))
            ):
                raise ValueError(f"{path}: некорректная географическая привязка")
            dtype = np.dtype(source.dtypes[0])
            if dtype.kind not in "iuf" or dtype.itemsize > 8:
                raise ValueError(f"{path}: неподдерживаемый тип данных {dtype}")
            raw = source.read(None if multiband else 1, masked=True)
            data = raw.data.astype(np.result_type(dtype, np.float32), copy=True)
            invalid = np.ma.getmaskarray(raw) | ~np.isfinite(data)
            if source.nodata is not None:
                invalid |= raw.data == source.nodata
            data[invalid] = np.nan
            return Raster(
                data,
                Grid(source.crs, transform, source.width, source.height),
                dtype.name,
                source.nodata,
                source.scales[0],
                source.offsets[0],
                source.tags() | source.tags(1),
                source.descriptions,
            )
    except RasterioError as exc:
        raise ValueError(f"{path}: не удалось прочитать GeoTIFF ({exc})") from exc


def load_metadata(path: Path) -> dict[str, Any]:
    """Прочитать JSON-объект в UTF-8."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Файл JSON не найден: {path}") from exc
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: некорректный JSON ({exc})") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: ожидается объект JSON")
    return payload


def band_paths(directory: Path, metadata: dict[str, Any]) -> dict[str, Path]:
    """Найти пять файлов сцены по стандартным именам или по записям bands."""
    records = metadata.get("bands", {})
    if not isinstance(records, dict):
        raise ValueError("metadata.bands должен быть объектом")
    paths = {}
    for band in REQUIRED_BANDS:
        record = records.get(band, {})
        if not isinstance(record, dict):
            raise ValueError(f"metadata.bands.{band}: ожидается объект")
        name = record.get("file", f"{band}.tif")
        if (
            not isinstance(name, str)
            or Path(name).name != name
            or "\\" in name
            or Path(name).suffix.lower() not in {".tif", ".tiff"}
        ):
            raise ValueError(f"Недопустимое имя файла канала {band}: {name!r}")
        path = directory / name
        if not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError(f"Файл канала {band} находится вне каталога сцены")
        paths[band] = path
    if len(set(paths.values())) != len(REQUIRED_BANDS):
        raise ValueError("Для разных каналов указан один файл")
    return paths


def load_bands(directory: Path, metadata: dict[str, Any] | None = None) -> dict[str, Raster]:
    """Загрузить обязательные спектральные каналы и SCL."""
    return {band: load_image(path) for band, path in band_paths(directory, metadata or {}).items()}


def load_park_boundary(path: Path) -> ParkBoundary:
    """Прочитать один Polygon или MultiPolygon. CRS по умолчанию WGS 84."""
    data = load_metadata(path)
    try:
        crs = CRS.from_epsg(4326)
        if "crs" in data:
            descriptor = data["crs"]
            if descriptor["type"] != "name":
                raise ValueError("CRS GeoJSON должен быть задан именем")
            crs = CRS.from_user_input(descriptor["properties"]["name"])
        if data.get("type") == "FeatureCollection":
            items = data["features"]
            if len(items) != 1 or items[0]["type"] != "Feature":
                raise ValueError("ожидается один объект Feature")
            data = items[0]
        properties = {}
        if data.get("type") == "Feature":
            properties = data.get("properties") or {}
            data = data["geometry"]
        if not isinstance(properties, dict):
            raise ValueError("некорректные свойства Feature")
        geometry = shape(data)
        if (
            not isinstance(geometry, (Polygon, MultiPolygon))
            or geometry.is_empty
            or not geometry.is_valid
            or geometry.area <= 0
        ):
            raise ValueError("ожидается валидный непустой Polygon или MultiPolygon")
        if crs == CRS.from_epsg(4326):
            west, south, east, north = geometry.bounds
            if not (-180 <= west <= east <= 180 and -90 <= south <= north <= 90):
                raise ValueError("координаты выходят за пределы WGS 84")
    except (
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
        ValueError,
        RasterioError,
        GEOSException,
    ) as exc:
        raise ValueError(f"{path}: некорректная граница парка ({exc})") from exc
    if isinstance(geometry, Polygon):
        geometry = orient(geometry)
    else:
        geometry = MultiPolygon([orient(part) for part in geometry.geoms])
    return ParkBoundary(geometry, crs, properties)
