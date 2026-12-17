"""Clip five aligned bands per park on a common native B04 grid.

Preserve source missing-data masks and use pixel-centre inclusion for the whole
MultiPolygon feature (including all its parts and any interior rings).
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import rasterio
import shapely
from pyogrio.raw import read
from rasterio.features import geometry_mask
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parents[1]
BANDS = ("B02", "B03", "B04", "B08", "SCL")


def main():
    metadata, _, geometries, columns = read(ROOT / "data/parks.gpkg", layer="parks")
    ids = list(columns[list(metadata["fields"]).index("id")])
    if len(ids) != 6 or len(set(ids)) != 6:
        raise ValueError("Expected six unique park IDs")
    alignment = json.loads(
        (ROOT / "results/tables/parks_alignment_20261217.json").read_text(encoding="utf-8")
    )
    inputs = {item["id"]: ROOT / item["directory"] for item in alignment["parks"]}
    # Do not silently overwrite later manual or analysis products on a repeated run.
    existing = [
        ROOT / "data/processed" / park / f"{band}.tif"
        for park in ids
        for band in BANDS
        if (ROOT / "data/processed" / park / f"{band}.tif").exists()
    ]
    if existing:
        raise FileExistsError(f"Inspect existing outputs before replacing: {existing[0]}")
    report = {
        "date_created": "2026-12-17",
        "acquisition_date": alignment["acquisition_date"],
        "boundary_source": "data/parks.gpkg|layername=parks",
        "reference_band": "B04",
        "pixel_inclusion": "centre; all_touched=False",
        "nodata": 0,
        "mask_rule": "output_valid = inside_entire_park_MultiPolygon AND source_valid",
        "resampling": "none; input SCL was previously aligned using nearest only",
        "parks": [],
    }
    for park, wkb in zip(ids, geometries, strict=True):
        geometry = shapely.from_wkb(wkb)
        if geometry.is_empty or not geometry.is_valid or geometry.geom_type != "MultiPolygon":
            raise ValueError(f"Invalid MultiPolygon: {park}")
        with rasterio.open(inputs[park] / "B04.tif") as reference:
            if reference.crs != rasterio.crs.CRS.from_user_input(metadata["crs"]):
                raise ValueError("Geometry/B04 CRS mismatch")
            if (
                reference.transform.a,
                reference.transform.b,
                reference.transform.d,
                reference.transform.e,
            ) != (10, 0, 0, -10):
                raise ValueError("Expected native 10 m B04 grid")
            xmin, ymin, xmax, ymax = geometry.bounds
            left, top = ~reference.transform * (xmin, ymax)
            right, bottom = ~reference.transform * (xmax, ymin)
            col, row = math.floor(left), math.floor(top)
            width, height = math.ceil(right) - col, math.ceil(bottom) - row
            if (
                min(col, row) < 0
                or col + width > reference.width
                or row + height > reference.height
            ):
                raise ValueError("Aligned source does not cover the new polygon")
            window = Window(col, row, width, height)
            transform = reference.window_transform(window)
            crs = reference.crs
            source_signature = (reference.crs, reference.transform, reference.shape)
        inside = geometry_mask(
            [shapely.geometry.mapping(geometry)],
            out_shape=(height, width),
            transform=transform,
            all_touched=False,
            invert=True,
        )
        if not inside.any():
            raise ValueError(f"No park pixel centres: {park}")
        directory = ROOT / "data/processed" / park
        directory.mkdir(parents=True, exist_ok=True)
        bands = {}
        for band in BANDS:
            source_path = inputs[park] / f"{band}.tif"
            with rasterio.open(source_path) as source:
                if (source.crs, source.transform, source.shape) != source_signature:
                    raise ValueError(f"Input grid mismatch: {park}/{band}")
                values = source.read(1, window=window)
                source_valid = (source.read_masks(1, window=window) != 0) & np.isfinite(values)
                if np.any(source_valid & (values == 0)):
                    raise ValueError(
                        "Zero is valid source data; choose a different NoData sentinel"
                    )
                valid = inside & source_valid
                clipped = np.where(valid, values, 0).astype(values.dtype)
                path = directory / f"{band}.tif"
                with (
                    rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True),
                    rasterio.open(
                        path,
                        "w",
                        driver="GTiff",
                        width=width,
                        height=height,
                        count=1,
                        dtype=values.dtype,
                        crs=crs,
                        transform=transform,
                        nodata=0,
                        compress="deflate",
                        tiled=True,
                    ) as target,
                ):
                    target.write(clipped, 1)
                    target.write_mask(valid.astype(np.uint8) * 255)
                    target.set_band_description(1, band)
                    target.update_tags(
                        PARK_ID=park,
                        BAND=band,
                        ACQUISITION_DATE=alignment["acquisition_date"],
                        SOURCE=source_path.relative_to(ROOT).as_posix(),
                        BOUNDARY="data/parks.gpkg|layername=parks",
                        REFERENCE_GRID="B04",
                        PIXEL_INCLUSION="centre",
                        RESAMPLING="none",
                        NODATA_RULE="outside_or_source_invalid",
                        REPRESENTATION="class_codes" if band == "SCL" else "original_L2A_DN",
                    )
                with rasterio.open(path) as check:
                    if (check.crs, check.transform, check.shape) != (crs, transform, inside.shape):
                        raise ValueError("Written grid mismatch")
                    stored, stored_valid = check.read(1), check.read_masks(1) != 0
                    if not np.array_equal(stored_valid, valid):
                        raise ValueError("Source missing data lost or outside pixels left valid")
                    if not np.array_equal(stored[valid], values[valid]) or np.any(
                        stored[~valid] != 0
                    ):
                        raise ValueError("Values or NoData changed incorrectly")
                bands[band] = {
                    "path": path.relative_to(ROOT).as_posix(),
                    "dtype": str(values.dtype),
                    "source_missing_inside": int(np.count_nonzero(inside & ~source_valid)),
                    "valid_inside": int(valid.sum()),
                    "output_missing": int((~valid).sum()),
                    "outside_all_nodata": True,
                    "source_missing_preserved": True,
                    "valid_values_unchanged": True,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
        record = {
            "id": park,
            "parts": len(geometry.geoms),
            "features_used": 1,
            "geometry_sha256": hashlib.sha256(wkb).hexdigest(),
            "crs": crs.to_string(),
            "geotransform": transform.to_gdal(),
            "width": width,
            "height": height,
            "pixel_size": [10, -10],
            "park_pixels": int(inside.sum()),
            "outside_pixels": int((~inside).sum()),
            "same_grid_all_five_bands": True,
            "bands": bands,
        }
        (directory / "clip_metadata.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        report["parks"].append(record)
        print(
            f"{park}: {width} x {height}; {inside.sum()} park pixels; all five verified", flush=True
        )
    report["status"] = "passed"
    (ROOT / "results/tables/parks_clip_20261217.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
