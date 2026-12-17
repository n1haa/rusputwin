"""Prepare park rasters from the locally downloaded Sentinel-2 L2A products.

Run from the repository with: python scripts/prepare_local_parks.py
Uses data/parks.csv, data/boundaries/<id>.geojson and data/raw/{ros,kr}.
All derived filenames contain the park ID. Original SAFE products are unchanged.
"""

import csv
import hashlib
import json
import sys
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import geometry_mask, geometry_window
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_geom
from shapely.geometry import mapping, shape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from check_local_scenes import EXPECTED_IDS, check_park  # noqa: E402

from rusputwin.features.ndvi import calculate_ndvi  # noqa: E402
from rusputwin.preprocessing.cloud_mask import create_scl_masks, create_valid_mask  # noqa: E402
from rusputwin.preprocessing.loader import Grid, Raster  # noqa: E402
from rusputwin.preprocessing.quality import calculate_quality_metrics  # noqa: E402
from rusputwin.preprocessing.raster_io import (  # noqa: E402
    save_mask,
    save_metadata,
    save_processed_image,
)
from rusputwin.preprocessing.reflectance import (  # noqa: E402
    convert_to_reflectance,
    resolve_calibration,
)
from rusputwin.preprocessing.stacking import FEATURE_ORDER, RGB_ORDER, stack_bands  # noqa: E402
from rusputwin.preprocessing.visualization import (  # noqa: E402
    create_ndvi_preview,
    create_rgb_preview,
)
from rusputwin.utils.config import BANDS, load_config  # noqa: E402


@cache
def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def native_metadata(path):
    """Resolve band IDs from XML instead of treating B08 as XML band_id 8."""
    tree = ET.parse(path)

    def elements(tag):
        return [e for e in tree.iter() if e.tag.split("}")[-1] == tag]

    def value(tag):
        found = elements(tag)
        if len(found) != 1:
            raise ValueError(f"{path}: expected exactly one {tag}")
        return found[0].text

    physical = {}
    for element in elements("Spectral_Information"):
        name = element.attrib["physicalBand"]
        if name[1:].isdigit():
            name = f"B{int(name[1:]):02d}"
        physical[element.attrib["bandId"]] = name
    offsets = {physical[e.attrib["band_id"]]: float(e.text) for e in elements("BOA_ADD_OFFSET")}
    if not set(BANDS).issubset(offsets):
        raise ValueError(f"{path}: missing native BOA offsets")
    return {
        "scene_id": value("PRODUCT_URI").removesuffix(".SAFE"),
        "acquired_at": value("PRODUCT_START_TIME"),
        "processing_baseline": value("PROCESSING_BASELINE"),
        "spectral_representation": "dn",
        "quantification_value": float(value("BOA_QUANTIFICATION_VALUE")),
        "boa_add_offset": {name: offsets[name] for name in BANDS},
    }


def prepare_park(row, settings):
    checked = check_park(ROOT, row)
    pid = row["id"]
    if not checked["fully_inside_tile"] or not checked.get("scl_fully_inside_tile"):
        raise ValueError(f"{pid}: the scene does not cover the whole park")
    if settings.cloud_mask.dilation_pixels:
        raise ValueError("Local window processing currently requires dilation_pixels=0")
    paths = {name: ROOT / record["path"] for name, record in checked["bands"].items()}
    paths["SCL"] = ROOT / checked["scl_path"]
    boundary_path = ROOT / checked["boundary_path"]
    boundary = json.loads(boundary_path.read_text(encoding="utf-8-sig"))
    geometry = boundary["features"][0]["geometry"]
    xml_path = ROOT / "data/raw" / pid.split("_")[0] / "MTD_MSIL2A.xml"
    native = native_metadata(xml_path)
    if native["scene_id"] != checked["scene_id"]:
        raise ValueError(f"{pid}: product metadata changed during processing")
    calibrated = {}
    plans = {}
    with rasterio.open(paths["B04"]) as reference:
        if reference.res != (10, 10):
            raise ValueError("Expected the native 10 m B04 grid")
        projected = shape(transform_geom("EPSG:4326", reference.crs, geometry))
        window = geometry_window(reference, [mapping(projected)])
        grid = Grid(
            reference.crs, reference.window_transform(window), int(window.width), int(window.height)
        )
        park = geometry_mask(
            [mapping(projected)],
            grid.shape,
            grid.transform,
            invert=True,
            all_touched=settings.all_touched,
        )
        for name in BANDS:
            with rasterio.open(paths[name]) as source:
                if (source.crs, source.transform, source.shape) != (
                    reference.crs,
                    reference.transform,
                    reference.shape,
                ):
                    raise ValueError(f"{pid}: {name} must share the native B04 grid")
                raw = source.read(1, window=window, masked=True)
                data = raw.astype(np.float32).filled(np.nan)
                raster = Raster(
                    data,
                    grid,
                    source.dtypes[0],
                    source.nodata,
                    source.scales[0],
                    source.offsets[0],
                    source.tags(),
                    source.descriptions,
                )
                plan = resolve_calibration(name, raster, native)
                calibrated[name] = convert_to_reflectance(data, plan)
                plans[name] = {
                    "scale": plan.scale,
                    "offset": plan.offset,
                    "source": plan.source,
                    "zero_is_nodata": plan.zero_is_nodata,
                }
        with (
            rasterio.open(paths["SCL"]) as source,
            WarpedVRT(
                source,
                crs=reference.crs,
                transform=reference.transform,
                width=reference.width,
                height=reference.height,
                resampling=Resampling.nearest,
            ) as vrt,
        ):
            scl = vrt.read(1, window=window)

    spectral_valid = np.logical_and.reduce([np.isfinite(calibrated[b]) for b in BANDS])
    scl_valid, reasons = create_scl_masks(scl, settings.cloud_mask.effective_classes)
    ndvi, invalid_ndvi = calculate_ndvi(
        calibrated["B08"], calibrated["B04"], park & spectral_valid, epsilon=settings.ndvi.epsilon
    )
    valid = create_valid_mask(park, spectral_valid, scl_valid, ~invalid_ndvi)
    masks = {
        "park_mask": park,
        "valid_mask": valid,
        "nodata_mask": park & (~spectral_valid | (scl == 0)),
        "spectral_nodata_mask": park & ~spectral_valid,
        "ndvi_invalid_mask": park & spectral_valid & invalid_ndvi,
        **{name: park & mask for name, mask in reasons.items()},
    }
    quality = calculate_quality_metrics(park, valid, ndvi, masks, calibrated, settings.quality)
    spectral = {name: np.where(valid, calibrated[name], np.nan) for name in BANDS}
    ndvi = np.where(valid, ndvi, np.nan).astype(np.float32)
    rgb = np.stack([np.where(park, calibrated[name], np.nan) for name in RGB_ORDER])
    output = ROOT / "data/processed" / pid / native["scene_id"]
    figures = ROOT / "results/figures/preprocessing" / pid / native["scene_id"]
    tags = {
        "park_id": pid,
        "scene_id": native["scene_id"],
        "date": checked["date"],
        "source": "Copernicus Data Space / Sentinel-2 L2A native SAFE",
        "spectral_representation": "reflectance",
        "synthetic": "false",
    }
    files = {}

    def save(name, data, descriptions, nodata=np.nan):
        path = output / f"{pid}_{name}.tif"
        save_processed_image(path, data, grid, descriptions, nodata=nodata, tags=tags)
        files[name] = path

    for name in BANDS:
        save(name, spectral[name], (name,))
    save("reflectance", np.stack([spectral[name] for name in BANDS]), BANDS)
    save("features", stack_bands(spectral, ndvi), FEATURE_ORDER)
    save("ndvi", ndvi, ("NDVI",))
    save("rgb", rgb, RGB_ORDER)
    save("SCL", np.where(park, scl, 0).astype(np.uint8), ("SCL",), nodata=0)
    for name, mask in masks.items():
        path = output / f"{pid}_{name}.tif"
        save_mask(path, mask, grid, tags=tags)
        files[name] = path
    quality_path = output / f"{pid}_quality.json"
    save_metadata(quality_path, quality)
    label = f"{row['name']} / {checked['date']}"
    rgb_preview = figures / f"{pid}_rgb.png"
    ndvi_preview = figures / f"{pid}_ndvi.png"
    create_rgb_preview(rgb_preview, rgb, grid, label, geometry=projected)
    create_ndvi_preview(ndvi_preview, ndvi, label)
    provenance = {
        name: {
            "path": path.relative_to(ROOT).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for name, path in {**paths, "product_metadata": xml_path, "boundary": boundary_path}.items()
    }
    metadata = {
        **tags,
        "synthetic": False,
        "city": row["city"],
        "park_name": row["name"],
        "created_at": datetime.now(UTC).isoformat(),
        "native_radiometry": native,
        "applied_calibration": plans,
        "crs": grid.crs.to_string(),
        "transform": list(grid.transform)[:6],
        "width": grid.width,
        "height": grid.height,
        "resolution_m": 10,
        "source_scl_resolution_m": 20,
        "scl_resampling": "nearest",
        "all_touched": settings.all_touched,
        "excluded_scl_classes": list(settings.cloud_mask.effective_classes),
        "ndvi_epsilon": settings.ndvi.epsilon,
        "boundary_accuracy": checked["boundary_accuracy"],
        "area_ha": checked["area_ha"],
        "quality": quality,
        "attribution": "Contains modified Copernicus Sentinel data (2026)",
        "source_files": provenance,
        "files": {
            name: {
                "path": path.relative_to(ROOT).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for name, path in files.items()
        },
        "previews": [p.relative_to(ROOT).as_posix() for p in (rgb_preview, ndvi_preview)],
    }
    save_metadata(output / f"{pid}_metadata.json", metadata)
    print(
        json.dumps(
            {
                "park_id": pid,
                "size": [grid.width, grid.height],
                "valid_percent": quality["valid_percentage"],
                "ndvi_mean": quality["ndvi_mean"],
                "quality": quality["status"],
            }
        )
    )


def main():
    settings = load_config().preprocessing
    with (ROOT / "data/parks.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 6 or {row["id"] for row in rows} != EXPECTED_IDS:
        raise ValueError("Expected six unique park IDs")
    for row in rows:
        prepare_park(row, settings)


if __name__ == "__main__":
    main()
