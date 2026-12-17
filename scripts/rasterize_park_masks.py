"""Create geometric coverage denominators, independent of satellite validity."""

import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio
import shapely
from pyogrio.raw import read
from rasterio.features import rasterize

ROOT = Path(__file__).resolve().parents[1]


def main():
    metadata, _, geometries, columns = read(ROOT / "data/parks.gpkg", layer="parks")
    ids = list(columns[list(metadata["fields"]).index("id")])
    if len(ids) != 6 or len(set(ids)) != 6:
        raise ValueError("Expected six unique parks")
    if any((ROOT / "data/processed" / park / "park.tif").exists() for park in ids):
        raise FileExistsError("Inspect existing park.tif files before replacing them")
    report = {
        "date": "2026-12-17",
        "source": "data/parks.gpkg|layername=parks",
        "reference": "data/processed/<id>/B04.tif",
        "all_touched": False,
        "inside": 1,
        "outside": 0,
        "nodata": None,
        "satellite_validity_used_to_build_mask": False,
        "parks": [],
    }
    for park, wkb in zip(ids, geometries, strict=True):
        geometry = shapely.from_wkb(wkb)
        if geometry.is_empty or not geometry.is_valid:
            raise ValueError(f"Invalid park geometry: {park}")
        directory = ROOT / "data/processed" / park
        # Read only spatial metadata for rasterization, never satellite data/masks.
        with rasterio.open(directory / "B04.tif") as reference:
            transform, shape, crs = reference.transform, reference.shape, reference.crs
        if crs != rasterio.crs.CRS.from_user_input(metadata["crs"]):
            raise ValueError("Polygon/B04 CRS mismatch")
        values = rasterize(
            [(shapely.geometry.mapping(geometry), 1)],
            out_shape=shape,
            transform=transform,
            fill=0,
            all_touched=False,
            dtype="uint8",
        )
        if not values.any():
            raise ValueError(f"No park pixels: {park}")
        path = directory / "park.tif"
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=shape[1],
            height=shape[0],
            count=1,
            dtype="uint8",
            crs=crs,
            transform=transform,
            nodata=None,
            compress="deflate",
            tiled=True,
        ) as target:
            target.write(values, 1)
            target.set_band_description(1, "park")
            target.update_tags(
                PARK_ID=park,
                PURPOSE="geometric_coverage_denominator",
                INSIDE="1",
                OUTSIDE="0",
                PIXEL_INCLUSION="centre",
                SOURCE="data/parks.gpkg|layername=parks",
                REFERENCE_GRID="B04.tif",
                SATELLITE_NODATA_IGNORED="YES",
            )
        with rasterio.open(path) as check:
            assert (check.crs, check.transform, check.shape) == (crs, transform, shape)
            assert check.nodata is None and np.all(check.read_masks(1) == 255)
            assert np.array_equal(check.read(1), values)
            assert set(np.unique(values)) <= {0, 1}
        # Diagnostic only: this must not alter values or the coverage denominator.
        with rasterio.open(directory / "B04.tif") as reference:
            missing = reference.read_masks(1) == 0
        count = int(values.sum())
        report["parks"].append(
            {
                "id": park,
                "path": path.relative_to(ROOT).as_posix(),
                "parts_used": len(geometry.geoms),
                "grid_matches_B04": True,
                "width": shape[1],
                "height": shape[0],
                "geotransform": transform.to_gdal(),
                "park_pixels": count,
                "outside_pixels": int(values.size - count),
                "park_area_on_grid_m2": count * abs(transform.a * transform.e),
                "inside_pixels_without_B04_data_retained": int(
                    np.count_nonzero((values == 1) & missing)
                ),
                "geometry_sha256": hashlib.sha256(wkb).hexdigest(),
            }
        )
        print(f"{park}: {count} inside pixels; outside value=0; no NoData", flush=True)
    report["status"] = "passed"
    (ROOT / "results/tables/park_masks_20261217.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
