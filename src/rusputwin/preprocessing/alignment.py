"""Приведение каналов и SCL к одной географической сетке."""

import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject

from rusputwin.utils.config import BANDS, ImageryConfig, PreprocessingConfig

from .loader import REQUIRED_BANDS, Grid, Raster, load_image, load_metadata
from .raster_io import save_processed_image
from .reflectance import Calibration, convert_to_reflectance, resolve_calibration

DEFAULT_SETTINGS = PreprocessingConfig()


def align_bands(
    bands: Mapping[str, Raster],
    settings: PreprocessingConfig = DEFAULT_SETTINGS,
    *,
    calibrations: Mapping[str, Calibration] | None = None,
) -> tuple[dict[str, NDArray], Grid]:
    """Совместить растры, исключив NoData из интерполяции и сохранив коды SCL."""
    grid = bands[settings.reference_band].grid
    if not grid.crs.is_projected or grid.crs.linear_units_factor[1] != 1:
        raise ValueError("Эталонная сетка должна быть в проекции с единицами в метрах")
    resolution = settings.target_resolution
    transform = grid.transform
    if (transform.a, transform.b, transform.d, transform.e) != (resolution, 0, 0, -resolution):
        west, south, east, north = grid.footprint.bounds
        grid = Grid(
            grid.crs,
            from_origin(west, north, resolution, resolution),
            math.ceil((east - west) / resolution),
            math.ceil((north - south) / resolution),
        )
    aligned = {}
    for name in REQUIRED_BANDS:
        raster = bands[name]
        data = raster.data
        categorical = name == "SCL"
        if categorical:
            if not np.isin(data[np.isfinite(data)], np.arange(12)).all():
                raise ValueError("SCL: обнаружены коды вне диапазона 0–11")
            data = np.where(np.isfinite(data), data, 0).astype(np.uint8)
        elif calibrations and calibrations[name].zero_is_nodata:
            data = np.where(data == 0, np.nan, data)
        if raster.grid != grid:
            nodata = 0 if categorical else np.nan
            destination = np.full(grid.shape, nodata, dtype=data.dtype)
            source_grid = raster.grid
            method = (
                settings.resampling.categorical if categorical else settings.resampling.spectral
            )
            reproject(
                data,
                destination,
                src_transform=source_grid.transform,
                src_crs=source_grid.crs,
                src_nodata=nodata,
                dst_transform=grid.transform,
                dst_crs=grid.crs,
                dst_nodata=nodata,
                resampling=Resampling[method],
            )
            data = destination
        if data.shape != grid.shape:
            raise ValueError(f"{name}: после выравнивания форма отличается от эталонной сетки")
        aligned[name] = data
    return aligned, grid


def align_scene(
    raw_layers: Mapping[str, Path],
    output_dir: Path,
    *,
    settings: ImageryConfig,
    preprocessing: PreprocessingConfig | None = None,
) -> tuple[Path, Path]:
    """Сохранить совмещённую сцену как reflectance.tif и scl.tif."""
    bands = {name: load_image(raw_layers[name]) for name in REQUIRED_BANDS if name in raw_layers}
    if set(bands) != set(REQUIRED_BANDS):
        raise ValueError("Для выравнивания нужны B02, B03, B04, B08 и SCL")
    metadata_path = raw_layers["B04"].parent / "metadata.json"
    metadata = load_metadata(metadata_path) if metadata_path.is_file() else {}
    preprocessing = preprocessing or PreprocessingConfig(target_resolution=settings.resolution)
    verified_cog = preprocessing.verified_offset_cog_roots.get(metadata.get("scene_id"))
    calibrations = {
        name: resolve_calibration(
            name,
            bands[name],
            metadata,
            verified_offset_cog_root=verified_cog,
        )
        for name in BANDS
    }
    aligned, grid = align_bands(bands, preprocessing, calibrations=calibrations)
    reflectance = np.stack(
        [convert_to_reflectance(aligned[name], calibrations[name]) for name in BANDS]
    )
    tags = {key: metadata[key] for key in ("scene_id", "date") if key in metadata}
    return (
        save_processed_image(output_dir / "reflectance.tif", reflectance, grid, BANDS, tags=tags),
        save_processed_image(
            output_dir / "scl.tif", aligned["SCL"], grid, ("SCL",), nodata=0, tags=tags
        ),
    )
