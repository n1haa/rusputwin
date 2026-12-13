"""Обрезка сцены с сохранением пиксельной сетки."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from rasterio.errors import WindowError
from rasterio.features import geometry_mask, geometry_window
from rasterio.windows import transform as window_transform
from shapely import MultiPolygon, Polygon

from rusputwin.utils.config import BANDS

from .loader import Grid, ParkBoundary, load_image, load_park_boundary
from .raster_io import save_mask, save_processed_image
from .validation import project_boundary


def create_park_mask(
    geometry: Polygon | MultiPolygon, grid: Grid, *, all_touched: bool = False
) -> NDArray[np.bool_]:
    """Растеризовать полигон с отверстиями на указанной сетке."""
    return geometry_mask(
        [geometry],
        out_shape=grid.shape,
        transform=grid.transform,
        invert=True,
        all_touched=all_touched,
    )


def crop_arrays(
    layers: Mapping[str, NDArray],
    grid: Grid,
    boundary: ParkBoundary,
    *,
    all_touched: bool = False,
) -> tuple[dict[str, NDArray], Grid, NDArray[np.bool_]]:
    """Обрезать совмещённые массивы до минимального окна и построить маску парка."""
    geometry = project_boundary(boundary, grid.crs)
    if not grid.footprint.intersection(geometry).area:
        raise ValueError("Парк не пересекается со снимком")
    if not grid.footprint.buffer(1e-6).covers(geometry):
        raise ValueError("Снимок покрывает парк только частично")
    try:
        window = geometry_window(grid, [geometry])
    except WindowError as exc:
        raise ValueError("Не удалось определить окно парка") from exc
    cropped = Grid(
        grid.crs, window_transform(window, grid.transform), int(window.width), int(window.height)
    )
    if any(layer.shape[-2:] != grid.shape for layer in layers.values()):
        raise ValueError("Размеры каналов должны совпадать с сеткой")
    rows, cols = window.toslices()
    mask = create_park_mask(geometry, cropped, all_touched=all_touched)
    if not mask.any():
        raise ValueError("В границу парка не попал ни один пиксель по выбранному правилу")
    return {name: layer[..., rows, cols] for name, layer in layers.items()}, cropped, mask


def crop_to_park(
    reflectance_path: Path,
    scene_valid_path: Path,
    boundary_path: Path,
    output_dir: Path,
    *,
    all_touched: bool = False,
) -> tuple[Path, Path, Path]:
    """Обрезать выровненную сцену и сохранить reflectance.tif, park_mask.tif и valid.tif."""
    reflectance = load_image(reflectance_path, multiband=True)
    valid = load_image(scene_valid_path)
    if valid.grid != reflectance.grid:
        raise ValueError("Отражательность и маска имеют разные сетки")
    if reflectance.data.shape[0] != len(BANDS):
        raise ValueError("Ожидаются четыре спектральных канала")
    boundary = load_park_boundary(boundary_path)
    layers, grid, park = crop_arrays(
        {"reflectance": reflectance.data, "valid": valid.data},
        reflectance.grid,
        boundary,
        all_touched=all_touched,
    )
    mask = park & (layers["valid"] == 1) & np.isfinite(layers["reflectance"]).all(axis=0)
    data = np.where(mask, layers["reflectance"], np.nan).astype(np.float32)
    tags = reflectance.tags | {
        "park_id": str(boundary.properties.get("park_id", boundary_path.stem))
    }
    return (
        save_processed_image(output_dir / "reflectance.tif", data, grid, BANDS, tags=tags),
        save_mask(output_dir / "park_mask.tif", park, grid, tags=tags),
        save_mask(output_dir / "valid.tif", mask, grid, tags=tags),
    )
