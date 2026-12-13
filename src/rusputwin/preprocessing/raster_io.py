"""Запись результатов на согласованной сетке GeoTIFF."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import rasterio
from numpy.typing import ArrayLike

from rusputwin.data.storage import atomic_path, save_json

from .loader import Grid


def save_processed_image(
    path: Path,
    data: ArrayLike,
    grid: Grid,
    descriptions: Sequence[str],
    *,
    nodata: int | float | None = np.nan,
    compression: str = "DEFLATE",
    tags: Mapping[str, str] | None = None,
) -> Path:
    """Записать один или несколько каналов без потери значений и геопривязки."""
    values = np.asarray(data)
    if values.ndim == 2:
        values = values[np.newaxis, ...]
    if values.ndim != 3 or values.shape[1:] != grid.shape or len(descriptions) != values.shape[0]:
        raise ValueError(f"{path}: форма растра, сетка и число описаний должны совпадать")
    with (
        atomic_path(path) as temporary,
        rasterio.open(
            temporary,
            "w",
            driver="GTiff",
            width=grid.width,
            height=grid.height,
            crs=grid.crs,
            transform=grid.transform,
            count=values.shape[0],
            dtype=values.dtype,
            nodata=nodata,
            compress=compression,
            bigtiff="IF_SAFER",
        ) as target,
    ):
        target.write(values)
        target.descriptions = tuple(descriptions)
        if tags:
            target.update_tags(**tags)
        if tuple(descriptions) == ("B04", "B03", "B02"):
            target.colorinterp = (
                rasterio.enums.ColorInterp.red,
                rasterio.enums.ColorInterp.green,
                rasterio.enums.ColorInterp.blue,
            )
    return path


def save_mask(
    path: Path,
    mask: ArrayLike,
    grid: Grid,
    *,
    compression: str = "DEFLATE",
    tags: Mapping[str, str] | None = None,
) -> Path:
    """Записать двоичный GeoTIFF. И ноль, и единица являются данными."""
    binary = np.asarray(mask)
    if binary.ndim != 2 or not np.isin(binary, (0, 1)).all():
        raise ValueError(f"{path}: требуется двумерная двоичная маска")
    return save_processed_image(
        path,
        binary.astype(np.uint8),
        grid,
        (path.stem,),
        nodata=None,
        compression=compression,
        tags=tags,
    )


def save_metadata(path: Path, payload: Mapping[str, object]) -> Path:
    """Сохранить JSON с метаданными, пригодный для обмена между модулями."""
    return save_json(path, dict(payload))


def save_quality_report(path: Path, payload: Mapping[str, object]) -> Path:
    """Сохранить статистику качества в JSON."""
    return save_json(path, dict(payload))
