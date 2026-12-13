"""Передача снимков и шаблонов разметчикам."""

import contextlib
import os
from collections.abc import Mapping
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
from rasterio.crs import CRS
from shapely.geometry import mapping

from rusputwin.data.storage import atomic_path

from .loader import ParkBoundary, load_image
from .raster_io import save_metadata, save_processed_image
from .validation import project_boundary


def copy_file(source: Path, destination: Path) -> Path:
    """Скопировать файл с атомарной заменой получателя."""
    with atomic_path(destination) as temporary:
        copyfile(source, temporary)
    return destination


def prepare_annotation_data(
    processed_dir: Path,
    boundary: ParkBoundary,
    output_dir: Path,
    metadata: Mapping[str, object],
    *,
    compression: str = "DEFLATE",
) -> list[str]:
    """Собрать комплект QGIS и создать пустой шаблон, сохраняя любую разметку."""
    valid_path = processed_dir / "valid_mask.tif"
    image = load_image(valid_path)
    grid = image.grid
    warnings = []
    incompatible = []
    for name in ("labels.tif", "label_template.tif"):
        label = output_dir / name
        if label.exists() or label.is_symlink():
            try:
                existing = load_image(label)
                if (
                    existing.grid != grid
                    or existing.dtype != "uint8"
                    or existing.nodata != 255
                    or not np.isin(existing.data[np.isfinite(existing.data)], (0, 1)).all()
                ):
                    incompatible.append(name)
            except (OSError, ValueError):
                incompatible.append(name)
    if incompatible:
        warnings.append(
            "Существующая разметка требует проверки сетки или кодов: " + ", ".join(incompatible)
        )
    for source in (processed_dir / "rgb.tif", valid_path, processed_dir / "park_mask.tif"):
        copy_file(source, output_dir / source.name)

    boundary_wgs84 = project_boundary(boundary, CRS.from_epsg(4326))
    save_metadata(
        output_dir / "boundary.geojson",
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": boundary.properties,
                    "geometry": mapping(boundary_wgs84),
                }
            ],
        },
    )
    template = output_dir / "label_template.tif"
    if not template.exists() and not template.is_symlink():
        tags = {key: str(metadata[key]) for key in ("park_id", "scene_id", "date")}
        with TemporaryDirectory(dir=output_dir) as work_dir:
            temporary = Path(work_dir) / template.name
            save_processed_image(
                temporary,
                np.full(grid.shape, 255, dtype=np.uint8),
                grid,
                ("label",),
                nodata=255,
                compression=compression,
                tags=tags,
            )
            # Ссылка появляется целиком и никогда не заменяет файл, созданный разметчиком.
            with contextlib.suppress(FileExistsError):
                os.link(temporary, template)
    payload = dict(metadata)
    payload.update(
        label_codes={"0": "без растительности", "1": "растительность", "255": "не размечено"},
        incompatible_label_files=incompatible,
        annotation_warnings=warnings,
    )
    save_metadata(output_dir / "metadata.json", payload)
    return warnings
