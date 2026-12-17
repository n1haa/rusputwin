"""Check supplied GeoJSON parks against local Sentinel-2 L2A SAFE products.

Run with a Python environment containing numpy, rasterio, and shapely.
Inputs: data/parks.csv, data/boundaries/<id>.geojson, data/raw/{ros,kr}.
Outputs: results/tables/<id>_scene_check.json. Source files are unchanged.
"""

import csv
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import geometry_mask, geometry_window
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_geom
from shapely.geometry import box, mapping, shape
from shapely.validation import explain_validity

BANDS = ("B02", "B03", "B04", "B08")
EXPECTED_IDS = {
    "ros_ostrovsky",
    "ros_revolution",
    "ros_druzhba",
    "kr_chistyakov",
    "kr_sun",
    "kr_krasnodar",
}


def check_park(root, row):
    pid = row["id"]
    boundary = root / "data/boundaries" / f"{pid}.geojson"
    document = json.loads(boundary.read_text(encoding="utf-8-sig"))
    if document["type"] != "FeatureCollection" or len(document["features"]) != 1:
        raise ValueError(f"{pid}: expected one feature")
    geometry = shape(document["features"][0]["geometry"])
    if geometry.geom_type not in ("Polygon", "MultiPolygon"):
        raise ValueError(f"{pid}: expected a polygon")
    if geometry.is_empty or not geometry.is_valid:
        raise ValueError(f"{pid}: {explain_validity(geometry)}")
    if document.get("crs") is not None:
        raise ValueError(f"{pid}: expected RFC 7946 longitude/latitude coordinates")
    scene_dir = root / "data/raw" / pid.split("_")[0]
    metadata = ET.parse(scene_dir / "MTD_MSIL2A.xml")

    def meta_text(tag):
        return next(e.text for e in metadata.iter() if e.tag.split("}")[-1] == tag)

    scene_id = meta_text("PRODUCT_URI").removesuffix(".SAFE")
    date = meta_text("PRODUCT_START_TIME")[:10]
    if not "2026-06-01" <= date <= "2026-08-31":
        raise ValueError(f"{pid}: date outside requested interval")
    if meta_text("PROCESSING_LEVEL") != "Level-2A":
        raise ValueError(f"{pid}: expected Level-2A")
    paths = {}
    for band in (*BANDS, "SCL"):
        resolution = 20 if band == "SCL" else 10
        matches = list(
            scene_dir.glob(f"GRANULE/*/IMG_DATA/R{resolution}m/*_{band}_{resolution}m.jp2")
        )
        if len(matches) != 1:
            raise ValueError(f"{pid}: expected exactly one {band} file")
        paths[band] = matches[0]
    report = {
        "park_id": pid,
        "city": row["city"],
        "name": row["name"],
        "scene_id": scene_id,
        "date": date,
        "boundary_path": boundary.relative_to(root).as_posix(),
        "geometry_valid": True,
        "boundary_accuracy": "user_supplied_not_verified_against_map",
        "pixel_selection": "pixel_centres_inside_polygon",
        "scl_resampling": "nearest_20m_to_10m",
        "usable_scl_classes": [4, 5, 6],
        "bands": {},
        "scl_path": paths["SCL"].relative_to(root).as_posix(),
    }
    with rasterio.open(paths["B04"]) as reference:
        projected = shape(transform_geom("EPSG:4326", reference.crs, mapping(geometry)))
        report["area_ha"] = round(projected.area / 10000, 3)
        report["crs"] = str(reference.crs)
        report["fully_inside_tile"] = box(*reference.bounds).covers(projected)
        if not report["fully_inside_tile"]:
            return report
        window = geometry_window(reference, [mapping(projected)])
        mask = geometry_mask(
            [mapping(projected)],
            (int(window.height), int(window.width)),
            reference.window_transform(window),
            invert=True,
        )
        count = int(mask.sum())
        if count == 0:
            raise ValueError(f"{pid}: no pixel centres inside boundary")
        valid = mask.copy()
        for band in BANDS:
            with rasterio.open(paths[band]) as source:
                if (source.crs, source.transform, source.shape) != (
                    reference.crs,
                    reference.transform,
                    reference.shape,
                ):
                    raise ValueError(f"{pid}: {band} grid differs from B04")
                samples = source.read(1, window=window, masked=True)
                band_valid = (~np.ma.getmaskarray(samples)) & (samples.data != 0)
                valid &= band_valid
                report["bands"][band] = {
                    "path": paths[band].relative_to(root).as_posix(),
                    "valid_pixels_in_park": int((mask & band_valid).sum()),
                }
        with rasterio.open(paths["SCL"]) as source:
            scl_geometry = shape(transform_geom("EPSG:4326", source.crs, mapping(geometry)))
            report["scl_fully_inside_tile"] = box(*source.bounds).covers(scl_geometry)
            with WarpedVRT(
                source,
                crs=reference.crs,
                transform=reference.transform,
                width=reference.width,
                height=reference.height,
                resampling=Resampling.nearest,
            ) as vrt:
                scl = vrt.read(1, window=window)
        classes, counts = np.unique(scl[mask], return_counts=True)
        report["scl_counts"] = {str(int(k)): int(v) for k, v in zip(classes, counts, strict=True)}
        report["park_pixels_10m"] = count

        def percent(selection):
            return round(100 * int((mask & selection).sum()) / count, 3)

        report["spectral_valid_percent"] = percent(valid)
        report["cloud_percent"] = percent(np.isin(scl, [8, 9, 10]))
        report["cloud_shadow_percent"] = percent(scl == 3)
        report["usable_percent"] = percent(valid & np.isin(scl, [4, 5, 6]))
        report["meets_90_percent_usable"] = (
            report["scl_fully_inside_tile"] and report["usable_percent"] >= 90
        )
    return report


def main():
    root = Path(__file__).resolve().parents[1]
    with (root / "data/parks.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 6 or {row["id"] for row in rows} != EXPECTED_IDS:
        raise ValueError("Expected the six unique park IDs")
    output = root / "results/tables"
    output.mkdir(parents=True, exist_ok=True)
    for row in rows:
        report = check_park(root, row)
        path = output / f"{row['id']}_scene_check.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        keys = (
            "park_id",
            "date",
            "area_ha",
            "fully_inside_tile",
            "spectral_valid_percent",
            "cloud_percent",
            "cloud_shadow_percent",
            "usable_percent",
        )
        print(json.dumps({key: report.get(key) for key in keys}))


if __name__ == "__main__":
    main()
