"""Статистика покрытия, масок качества и спектральных значений."""

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from rusputwin.utils.config import QualityConfig

DEFAULT_QUALITY = QualityConfig()


def calculate_quality_metrics(
    park: NDArray[np.bool_],
    valid: NDArray[np.bool_],
    ndvi: NDArray,
    masks: Mapping[str, NDArray[np.bool_]],
    bands: Mapping[str, NDArray],
    settings: QualityConfig = DEFAULT_QUALITY,
) -> dict[str, object]:
    """Посчитать метрики покрытия парка и статистику NDVI по пригодным пикселям."""
    park_pixels = int(np.count_nonzero(park))
    valid_pixels = int(np.count_nonzero(valid & park))
    counts = {name: int(np.count_nonzero(mask & park)) for name, mask in masks.items()}
    clouds = counts["cloud_mask"]
    percent = valid_pixels / park_pixels * 100 if park_pixels else None
    status = "invalid"
    if valid_pixels and percent is not None:
        if percent >= settings.good_threshold:
            status = "good"
        elif percent >= settings.warning_threshold:
            status = "warning"
        else:
            status = "poor"
    values = ndvi[park & valid & np.isfinite(ndvi)].astype(np.float64)
    unusual_index = park & valid & np.isfinite(ndvi) & (np.abs(ndvi) > 1)
    unusual_red = bands["B04"][unusual_index].astype(np.float64)
    unusual_nir = bands["B08"][unusual_index].astype(np.float64)
    anomalies = {
        name: int(np.count_nonzero(park & np.isfinite(data) & ((data < 0) | (data > 1))))
        for name, data in bands.items()
    }
    stats = {
        f"ndvi_{name}": float(fn(values)) if values.size else None
        for name, fn in (
            ("min", np.min),
            ("max", np.max),
            ("mean", np.mean),
            ("median", np.median),
            ("std", np.std),
        )
    }
    return {
        "total_pixels": int(park.size),
        "park_pixels": park_pixels,
        "valid_pixels": valid_pixels,
        "cloud_pixels_inside_park": clouds,
        "cloud_shadow_pixels": counts["cloud_shadow_mask"],
        "nodata_pixels": counts["nodata_mask"],
        "valid_percentage": percent,
        "cloud_percentage": clouds / park_pixels * 100 if park_pixels else None,
        "status": status,
        **stats,
        "ndvi_anomalous_pixels": unusual_red.size,
        "ndvi_anomalous_negative_b04_pixels": int(np.count_nonzero(unusual_red < 0)),
        "ndvi_anomalous_negative_b08_pixels": int(np.count_nonzero(unusual_nir < 0)),
        "ndvi_anomalous_min_abs_denominator": (
            float(np.min(np.abs(unusual_red + unusual_nir))) if unusual_red.size else None
        ),
        "reflectance_anomalous_pixels_by_band": anomalies,
        "mask_pixels_inside_park": counts,
    }
