"""Подготовка матрицы признаков для последующей обработки."""

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from rusputwin.utils.config import BANDS

FEATURE_ORDER = (*BANDS, "NDVI")
RGB_ORDER = ("B04", "B03", "B02")


def stack_bands(bands: Mapping[str, NDArray], ndvi: NDArray) -> NDArray[np.float32]:
    """Собрать float32-массив формы (5, высота, ширина) в порядке FEATURE_ORDER."""
    if ndvi.ndim != 2 or any(
        name not in bands or bands[name].shape != ndvi.shape for name in BANDS
    ):
        raise ValueError("Для стека нужны четыре спектральных канала и NDVI на общей сетке")
    return np.stack([*(bands[name] for name in BANDS), ndvi], dtype=np.float32)
