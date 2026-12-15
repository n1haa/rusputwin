"""Расчёт NDVI по отражательной способности."""

from pathlib import Path
from typing import overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rusputwin.preprocessing.loader import load_image
from rusputwin.preprocessing.raster_io import save_processed_image
from rusputwin.utils.config import NdviConfig

NDVI_NODATA = -9999
MASK_NODATA = 255


@overload
def calculate_ndvi(
    nir: ArrayLike,
    red: ArrayLike,
    valid_mask: ArrayLike | None = None,
    *,
    epsilon: float = NdviConfig.epsilon,
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]: ...


@overload
def calculate_ndvi(
    nir: Path,
    red: Path,
    valid_mask: Path,
    *,
    epsilon: float = NdviConfig.epsilon,
) -> Path: ...


def calculate_ndvi(
    nir: ArrayLike | Path,
    red: ArrayLike | Path,
    valid_mask: ArrayLike | Path | None = None,
    *,
    epsilon: float = NdviConfig.epsilon,
) -> tuple[NDArray[np.float32], NDArray[np.bool_]] | Path:
    """Вернуть NDVI и маску невозможного расчёта или сохранить индекс из GeoTIFF."""
    if isinstance(nir, Path) and isinstance(red, Path) and isinstance(valid_mask, Path):
        return _save_ndvi(nir, red, valid_mask, epsilon)
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon должен быть конечным положительным числом")
    near, visible = np.asarray(nir, dtype=np.float64), np.asarray(red, dtype=np.float64)
    if near.shape != visible.shape:
        raise ValueError("B08 и B04 должны иметь одинаковый размер")
    eligible = np.isfinite(near) & np.isfinite(visible)
    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.shape != near.shape:
            raise ValueError("Маска должна совпадать по размеру с B08 и B04")
        eligible &= mask
    with np.errstate(over="ignore", invalid="ignore"):
        denominator = near + visible
        eligible &= np.isfinite(denominator) & (np.abs(denominator) > epsilon)
        result = np.full(near.shape, np.nan, dtype=np.float64)
        np.divide(near - visible, denominator, where=eligible, out=result)
        result = result.astype(np.float32)
    invalid = ~np.isfinite(result)
    return np.where(invalid, np.float32(np.nan), result), invalid


def _save_ndvi(
    reflectance_path: Path, valid_mask_path: Path, output_path: Path, epsilon: float
) -> Path:
    reflectance = load_image(reflectance_path, multiband=True)
    valid = load_image(valid_mask_path)
    if reflectance.grid != valid.grid:
        raise ValueError("Маска и отражательность имеют разные сетки")
    try:
        red = reflectance.descriptions.index("B04")
        nir = reflectance.descriptions.index("B08")
    except ValueError as exc:
        raise ValueError("Для NDVI требуются каналы B04 и B08") from exc
    result, _ = calculate_ndvi(
        reflectance.data[nir], reflectance.data[red], valid.data == 1, epsilon=epsilon
    )
    return save_processed_image(
        output_path, result, reflectance.grid, ("NDVI",), tags=reflectance.tags
    )


def classify_ndvi(ndvi_path: Path, output_path: Path, *, threshold: float) -> Path:
    """Вернуть путь к маске классов 0/1/255, полученной по порогу NDVI.

    ndvi_path — GeoTIFF с индексом, output_path — путь к маске порогового метода,
    threshold — граница, выше которой пиксель относят к растительности.
    ValueError возможен при неверном пороге или растре, OSError — при сбое ввода-вывода.
    """
    ndvi = load_image(ndvi_path)
    mask = classify_ndvi_values(ndvi.data, threshold)
    return save_processed_image(
        output_path,
        mask,
        ndvi.grid,
        ("vegetation",),
        nodata=MASK_NODATA,
        tags=ndvi.tags | {"threshold": str(threshold)},
    )


def classify_ndvi_values(ndvi: ArrayLike, threshold: float) -> NDArray[np.uint8]:
    """Классифицировать индекс в точности выходного GeoTIFF float32."""
    if not 0 <= threshold <= 1:
        raise ValueError("Порог NDVI должен быть числом от 0 до 1")
    values = np.asarray(ndvi)
    valid = np.isfinite(values) & (values >= -1) & (values <= 1)
    mask = np.full(values.shape, MASK_NODATA, dtype=np.uint8)
    mask[valid] = values[valid].astype(np.float32) > np.float32(threshold)
    return mask
