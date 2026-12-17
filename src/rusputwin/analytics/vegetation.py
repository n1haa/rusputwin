"""Расчёт растровой оценки озеленения и покрытия данными для одного парка."""

import logging
from dataclasses import dataclass
from datetime import date as Date
from math import isclose, isfinite
from pathlib import Path

import numpy as np
import rasterio
from numpy.typing import NDArray
from rasterio.errors import RasterioError
from rasterio.transform import Affine

from rusputwin.data.storage import write_rows
from rusputwin.features.ndvi import MASK_NODATA, NDVI_NODATA, classify_ndvi_values
from rusputwin.preprocessing.loader import Grid

logger = logging.getLogger(__name__)

M2_PER_HECTARE = 10_000


@dataclass(frozen=True)
class ParkSummary:
    """Метаданные, площади по растру и счётчики пикселей внутри контура.

    n — все пиксели, g — зелень, b — прочая территория, v — пригодные,
    m — пропуски. Дата приведена к формату ГГГГ-ММ-ДД.
    """

    park_id: str
    park_name: str
    city: str
    date: str
    model_name: str | None
    n: int
    g: int
    b: int
    v: int
    m: int
    pixel_area_m2: float
    area_ha: float
    green_ha: float | None
    other_ha: float | None
    missing_ha: float
    green_pct: float | None
    mean_ndvi: float | None
    coverage_pct: float


@dataclass(frozen=True)
class _Raster:
    """Исходный канал, геопривязка и сведения о пропусках."""

    path: Path
    grid: Grid
    values: np.ma.MaskedArray
    nodata: float | None


def _read_raster(path: Path) -> _Raster:
    """Прочитать одноканальный растр, сохранив значения под маской NoData."""
    if not path.is_file():
        raise FileNotFoundError(f"Растр не найден: {path}")
    try:
        with rasterio.open(path) as source:
            if source.count != 1 or source.width == 0 or source.height == 0:
                raise ValueError(f"{path}: требуется непустой одноканальный растр")
            if np.dtype(source.dtypes[0]).kind not in "iuf":
                raise ValueError(f"{path}: требуется растр с вещественными или целыми значениями")
            if not source.crs:
                raise ValueError(f"{path}: отсутствует CRS")
            grid = Grid(source.crs, source.transform, source.width, source.height)
            return _Raster(path, grid, source.read(1, masked=True), source.nodata)
    except RasterioError as exc:
        raise ValueError(f"{path}: ошибка открытия или чтения через Rasterio ({exc})") from exc


def _validate_grids(park: _Raster, *rasters: _Raster) -> None:
    """Проверить общую сетку и проекцию с единицами в метрах."""
    reference = park.grid
    for raster in rasters:
        grid = raster.grid
        if grid.shape != reference.shape:
            raise ValueError(f"{raster.path}: размеры {grid.shape} вместо {reference.shape}")
        if grid.crs != reference.crs:
            raise ValueError(f"{raster.path}: CRS отличается от CRS контура парка")
        if grid.transform != reference.transform:
            raise ValueError(f"{raster.path}: transform отличается от transform контура парка")
    if not reference.crs.is_projected or reference.crs.linear_units_factor[1] != 1:
        raise ValueError(f"{park.path}: требуется проекция с единицами в метрах")


def _pixel_area_m2(transform: Affine) -> float:
    """Вычислить площадь ячейки в м² по модулю определителя transform."""
    area = abs(transform.determinant)
    if not np.isfinite(tuple(transform)).all() or not isfinite(area) or area <= 0:
        raise ValueError("Некорректный transform: требуется конечная положительная площадь пикселя")
    return area


def _validate_boundary(park: _Raster) -> NDArray[np.bool_]:
    boundary = park.values.data
    if not np.isin(boundary, (0, 1)).all():
        raise ValueError(f"{park.path}: допустимы только коды 0 и 1")
    inside = boundary == 1
    if not inside.any():
        raise ValueError(f"{park.path}: пустой контур (N = 0)")
    if np.any(inside & np.ma.getmaskarray(park.values)) or park.nodata == 1:
        raise ValueError(f"{park.path}: пиксели контура с кодом 1 помечены как NoData")
    return inside


def _ndvi_inside(ndvi: _Raster, inside: NDArray[np.bool_]) -> tuple[NDArray, NDArray[np.bool_]]:
    values = ndvi.values.data[inside]
    present = np.isfinite(values) & (values != NDVI_NODATA)
    present &= ~np.ma.getmaskarray(ndvi.values)[inside]
    if ndvi.nodata is not None:
        present &= values != ndvi.nodata
    if np.any(present & ((values < -1) | (values > 1))):
        raise ValueError(f"{ndvi.path}: внутри парка есть значения NDVI вне диапазона [-1, 1]")
    return values, present


def _validate_pixels(park: _Raster, mask: _Raster, ndvi: _Raster) -> tuple[NDArray, NDArray]:
    """Вернуть коды внутри контура и NDVI, сверив пригодность по каждому пикселю."""
    inside = _validate_boundary(park)
    if not np.isin(mask.values.data, (0, 1, MASK_NODATA)).all():
        raise ValueError(f"{mask.path}: допустимы только коды 0, 1 и 255")
    classes = mask.values.data[inside]
    classified = classes != MASK_NODATA
    if np.any(classified & (np.ma.getmaskarray(mask.values)[inside] | (classes == mask.nodata))):
        raise ValueError(f"{mask.path}: пиксели класса 0 или 1 внутри парка помечены как NoData")

    values, present = _ndvi_inside(ndvi, inside)
    missing_ndvi = np.count_nonzero(classified & ~present)
    missing_class = np.count_nonzero(present & ~classified)
    if missing_ndvi or missing_class:
        raise ValueError(
            f"{mask.path} и {ndvi.path}: класс и NDVI не согласованы внутри парка "
            f"(класс 0 или 1 без NDVI: {missing_ndvi}; NDVI при классе 255: {missing_class})"
        )
    return classes, values[present]


def _calculate_summary(
    classes: NDArray,
    ndvi: NDArray,
    pixel_area_m2: float,
    *,
    park_id: str,
    park_name: str,
    city: str,
    date: str,
    model_name: str | None,
) -> ParkSummary:
    """Посчитать площади, доли и средний NDVI по проверенным массивам."""
    n = classes.size
    g = int(np.count_nonzero(classes == 1))
    b = int(np.count_nonzero(classes == 0))
    v = g + b
    m = n - v
    area_ha = n * pixel_area_m2 / M2_PER_HECTARE
    missing_ha = m * pixel_area_m2 / M2_PER_HECTARE
    green_ha = other_ha = green_pct = mean_ndvi = None
    if not isfinite(area_ha):
        raise ValueError("Площадь парка не представима конечным числом")
    if v:
        green_ha = g * pixel_area_m2 / M2_PER_HECTARE
        other_ha = b * pixel_area_m2 / M2_PER_HECTARE
        if not isclose(area_ha, green_ha + other_ha + missing_ha, rel_tol=1e-12):
            raise ValueError(
                "Площадь парка отличается от суммы площадей зелени, прочего и пропусков"
            )
        green_pct = 100 * g / v
        mean_ndvi = float(ndvi.mean(dtype=np.float64))
    else:
        logger.warning("Парк %s: нет пригодных пикселей. Подберите снимок повторно.", park_id)
    return ParkSummary(
        park_id=park_id,
        park_name=park_name,
        city=city,
        date=date,
        model_name=model_name,
        n=n,
        g=g,
        b=b,
        v=v,
        m=m,
        pixel_area_m2=pixel_area_m2,
        area_ha=area_ha,
        green_ha=green_ha,
        other_ha=other_ha,
        missing_ha=missing_ha,
        green_pct=green_pct,
        mean_ndvi=mean_ndvi,
        coverage_pct=100 * v / n,
    )


def summarize_park(
    park_path: str | Path,
    mask_path: str | Path,
    ndvi_path: str | Path,
    *,
    park_id: str,
    park_name: str,
    city: str,
    date: Date | str,
    model_name: str | None = None,
    threshold: float | None = None,
) -> ParkSummary:
    """Вернуть показатели парка по трём растрам на общей метрической сетке.

    Если указан порог, классы проверяются по правилу NDVI > threshold.
    Несовместимые данные вызывают ValueError, ошибки ввода-вывода — OSError.
    Сообщения об ошибках содержат идентификатор парка.
    """
    try:
        metadata = {"park_id": park_id, "park_name": park_name, "city": city}
        if model_name is not None:
            metadata["model_name"] = model_name
        for field, value in metadata.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field}: ожидается непустая строка")
        try:
            day = date.isoformat() if isinstance(date, Date) else date
            if not isinstance(day, str) or Date.fromisoformat(day).isoformat() != day:
                raise ValueError
        except ValueError as exc:
            raise ValueError("date: ожидается дата съёмки в формате ГГГГ-ММ-ДД") from exc

        park, mask, ndvi = (_read_raster(Path(path)) for path in (park_path, mask_path, ndvi_path))
        _validate_grids(park, mask, ndvi)
        pixel_area = _pixel_area_m2(park.grid.transform)
        classes, values = _validate_pixels(park, mask, ndvi)
        if threshold is not None:
            if not 0 <= threshold <= 1:
                raise ValueError("threshold: ожидается порог от 0 до 1")
            if np.any(classes[classes != MASK_NODATA] != (values > threshold)):
                raise ValueError(f"{mask.path}: классы не соответствуют порогу NDVI {threshold}")
        return _calculate_summary(
            classes,
            values,
            pixel_area,
            park_id=park_id,
            park_name=park_name,
            city=city,
            date=day,
            model_name=model_name,
        )
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Парк {park_id!r}: {exc}") from exc
    except OSError as exc:
        raise OSError(f"Парк {park_id!r}: {exc}") from exc
    except ValueError as exc:
        raise ValueError(f"Парк {park_id!r}: {exc}") from exc


def reclassify_park(
    park_path: Path,
    ndvi_path: Path,
    *,
    threshold: float,
    park_id: str,
    park_name: str,
    city: str,
    date: Date,
) -> tuple[ParkSummary, NDArray[np.uint8], NDArray[np.bool_]]:
    """Пересчитать маску и показатели из готового индекса и контура парка."""
    park, ndvi = _read_raster(park_path), _read_raster(ndvi_path)
    _validate_grids(park, ndvi)
    inside = _validate_boundary(park)
    values, present = _ndvi_inside(ndvi, inside)
    mask = np.full(inside.shape, MASK_NODATA, dtype=np.uint8)
    mask[inside] = classify_ndvi_values(np.where(present, values, np.nan), threshold)
    summary = _calculate_summary(
        mask[inside],
        values[present],
        _pixel_area_m2(park.grid.transform),
        park_id=park_id,
        park_name=park_name,
        city=city,
        date=date.isoformat(),
        model_name=None,
    )
    return summary, mask, inside


def calculate_park_statistics(
    prediction_path: Path,
    park_mask_path: Path,
    ndvi_path: Path,
    output_path: Path,
    *,
    park_id: str,
    park_name: str,
    city: str,
    date: Date,
    model_name: str,
) -> Path:
    """Сохранить показатели парка в существующей схеме CSV и вернуть путь."""
    summary = summarize_park(
        park_mask_path,
        prediction_path,
        ndvi_path,
        park_id=park_id,
        park_name=park_name,
        city=city,
        date=date,
        model_name=model_name,
    )
    row = {
        "park_id": summary.park_id,
        "park_name": summary.park_name,
        "city": summary.city,
        "date": summary.date,
        "total_area_m2": summary.n * summary.pixel_area_m2,
        "valid_area_m2": summary.v * summary.pixel_area_m2,
        "vegetation_area_m2": summary.g * summary.pixel_area_m2,
        "vegetation_percentage": summary.green_pct,
        "valid_pixel_percentage": summary.coverage_pct,
        "mean_ndvi": summary.mean_ndvi,
        "model_name": summary.model_name,
    }
    return write_rows(output_path, tuple(row), (row,))
