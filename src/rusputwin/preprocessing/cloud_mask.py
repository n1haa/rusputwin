"""Маски облаков, теней, пропусков и пригодности."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .loader import load_image
from .raster_io import save_mask

CLOUD_CLASSES = (8, 9, 10)
CLOUD_SHADOW = 3


def create_cloud_mask(scl: NDArray, *, dilation_pixels: int = 0) -> NDArray[np.bool_]:
    """Отметить облака и тонкую перистую облачность по кодам SCL."""
    return dilate_mask(np.isin(scl, CLOUD_CLASSES), dilation_pixels)


def dilate_mask(mask: NDArray[np.bool_], pixels: int) -> NDArray[np.bool_]:
    """Расширить маску квадратным окном радиуса pixels без перехода через краи."""
    if type(pixels) is not int or pixels < 0:
        raise ValueError("Радиус расширения должен быть целым числом от нуля")
    if not pixels:
        return mask
    result = mask
    for axis, size in enumerate(mask.shape):
        indices = np.arange(size)
        radius = min(pixels, size)
        sums = np.cumsum(
            np.pad(result, [(int(dim == axis), 0) for dim in range(mask.ndim)]),
            axis=axis,
            dtype=np.int64,
        )
        result = np.take(sums, np.minimum(indices + radius + 1, size), axis=axis) > np.take(
            sums, np.maximum(indices - radius, 0), axis=axis
        )
    return result


def create_valid_mask(
    park_mask: NDArray[np.bool_],
    spectral_data_valid: NDArray[np.bool_],
    scl_valid: NDArray[np.bool_],
    ndvi_calculable: NDArray[np.bool_],
) -> NDArray[np.bool_]:
    """Пересечь четыре причины пригодности на одной сетке."""
    if (
        len({arr.shape for arr in (park_mask, spectral_data_valid, scl_valid, ndvi_calculable)})
        != 1
    ):
        raise ValueError("Для маски пригодности требуются массивы одинаковой формы")
    return (
        park_mask.astype(bool)
        & spectral_data_valid.astype(bool)
        & scl_valid.astype(bool)
        & ndvi_calculable.astype(bool)
    )


def remove_clouds(data: NDArray, excluded: NDArray[np.bool_]) -> NDArray[np.float32]:
    """Заполнить NaN исключённые пиксели одного канала или стека."""
    if data.shape[-2:] != excluded.shape:
        raise ValueError("Маска и растровые данные имеют разные размеры")
    return np.where(excluded, np.nan, data).astype(np.float32)


def create_scl_masks(
    scl: NDArray[np.uint8], excluded_classes: tuple[int, ...], *, dilation_pixels: int = 0
) -> tuple[NDArray[np.bool_], dict[str, NDArray[np.bool_]]]:
    """Вернуть пригодность SCL и отдельно наблюдаемые причины исключения."""
    if not np.isin(scl, np.arange(12)).all():
        raise ValueError("SCL: обнаружены коды вне диапазона 0–11")
    cloud = create_cloud_mask(scl)
    shadow = scl == CLOUD_SHADOW
    rejected = np.isin(scl, excluded_classes) | (scl == 0)
    expanded = dilate_mask(rejected & (cloud | shadow), dilation_pixels)
    extra = expanded & ~rejected
    return ~(rejected | expanded), {
        "cloud_mask": cloud,
        "cloud_shadow_mask": shadow,
        "scl_excluded_mask": rejected,
        "cloud_buffer_mask": extra,
        "unclassified_mask": scl == 7,
        "scl_nodata_mask": scl == 0,
        "defective_mask": scl == 1,
        "topographic_shadow_mask": scl == 2,
        "snow_ice_mask": scl == 11,
    }


def build_cloud_mask(
    reflectance_path: Path,
    scl_path: Path,
    output_path: Path,
    *,
    invalid_scl_classes: tuple[int, ...],
) -> Path:
    """Сохранить маску сцены по спектральным каналам и допустимым кодам SCL."""
    spectral = load_image(reflectance_path, multiband=True)
    scl = load_image(scl_path)
    if spectral.grid != scl.grid:
        raise ValueError("SCL и отражательность имеют разные сетки")
    scl_data = np.where(np.isfinite(scl.data), scl.data, 0)
    valid, _ = create_scl_masks(scl_data, invalid_scl_classes)
    return save_mask(
        output_path, valid & np.isfinite(spectral.data).all(axis=0), scl.grid, tags=scl.tags
    )
