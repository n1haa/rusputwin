"""Export native B04/B08 DN windows without calibration or resampling.

Run: .venv/Scripts/python scripts/export_local_dn.py
The rectangular windows retain all source pixels, including outside the park.
"""

import csv
import hashlib
import json
import re
from functools import cache
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import rasterio
from rasterio.features import geometry_window
from rasterio.warp import transform_geom
from shapely.geometry import box, shape

ROOT = Path(__file__).resolve().parents[1]
BANDS = ("B04", "B08")


@cache
def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def values(tree, tag):
    return [e.text for e in tree.iter() if e.tag.split("}")[-1] == tag]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def export_scene(row):
    pid, sid, tile = row["park_id"], row["scene_id"], row["tile_id"]
    source_dir = ROOT / row["source_path"]
    product_xml = source_dir / "MTD_MSIL2A.xml"
    product = ET.parse(product_xml)
    require(values(product, "PRODUCT_URI") == [sid + ".SAFE"], "Product mismatch")
    require(values(product, "PROCESSING_LEVEL") == ["Level-2A"], "Not L2A")
    acquired_at = values(product, "PRODUCT_START_TIME")[0]
    require(acquired_at[:10] == row["date"], "Product date mismatch")
    require(f"_T{tile}_" in sid, "Product tile mismatch")
    references = set(values(product, "IMAGE_FILE"))
    boundary_path = ROOT / "data/boundaries" / f"{pid}.geojson"
    boundary = json.loads(boundary_path.read_text(encoding="utf-8-sig"))
    require(len(boundary["features"]) == 1, "Expected one park geometry")
    geometry = boundary["features"][0]["geometry"]
    require(shape(geometry).is_valid, "Invalid park geometry")
    paths = {}
    timestamps = set()
    for band in BANDS:
        candidates = list(source_dir.glob(f"GRANULE/*/IMG_DATA/R10m/*_{band}_10m.jp2"))
        require(len(candidates) == 1, f"Expected one native {band} 10 m file")
        path = candidates[0]
        match = re.fullmatch(rf"T{tile}_(\d{{8}}T\d{{6}})_{band}_10m.jp2", path.name)
        require(match is not None, f"Wrong tile/band/resolution: {path}")
        timestamp = match.group(1)
        require(timestamp[:8] == row["date"].replace("-", ""), "Band date mismatch")
        require(timestamp == sid.split("_")[2], "Band/product timestamp mismatch")
        timestamps.add(timestamp)
        require(
            path.relative_to(source_dir).with_suffix("").as_posix() in references,
            "Band is not listed in product metadata",
        )
        paths[band] = path
    require(len(timestamps) == 1, "Band timestamps differ")
    require(paths["B04"].parents[2] == paths["B08"].parents[2], "Granules differ")
    tile_xml = paths["B04"].parents[2] / "MTD_TL.xml"
    tile_metadata = ET.parse(tile_xml)
    require(f"_T{tile}_" in values(tile_metadata, "TILE_ID")[0], "Tile XML mismatch")
    sensing_time = values(tile_metadata, "SENSING_TIME")[0]
    require(sensing_time[:10] == row["date"], "Tile sensing date mismatch")
    destination = ROOT / "data/native_dn" / pid / sid
    destination.mkdir(parents=True, exist_ok=True)
    report = {
        "park_id": pid,
        "scene_id": sid,
        "date": row["date"],
        "tile_id": tile,
        "product_start_time": acquired_at,
        "tile_sensing_time": sensing_time,
        "representation": "original_L2A_DN",
        "resolution_m": 10,
        "calibration_applied": False,
        "resampling": "none",
        "brightness_stretch": False,
        "color_palette": False,
        "crop": "rectangular pixel-aligned window; outside-park values preserved",
        "mask_applied": False,
        "bands": {},
        "product_metadata_sha256": sha256(product_xml),
        "tile_metadata_sha256": sha256(tile_xml),
        "boundary_sha256": sha256(boundary_path),
    }
    with rasterio.open(paths["B04"]) as reference:
        projected = transform_geom("EPSG:4326", reference.crs, geometry)
        require(box(*reference.bounds).covers(shape(projected)), "Incomplete park coverage")
        window = geometry_window(reference, [projected])
        transform = reference.window_transform(window)
        report["source_window"] = {
            key: int(getattr(window, key)) for key in ("col_off", "row_off", "width", "height")
        }
        report["crs"] = reference.crs.to_string()
        report["transform"] = list(transform)[:6]
        for band, path in paths.items():
            with rasterio.open(path) as source:
                require(
                    source.res == (10, 10)
                    and source.crs.is_projected
                    and source.crs.linear_units == "metre",
                    "Expected 10 metre pixels",
                )
                require(
                    (source.crs, source.transform, source.shape)
                    == (reference.crs, reference.transform, reference.shape),
                    "Grids differ",
                )
                require(source.count == 1 and source.dtypes == ("uint16",), "Expected UInt16")
                require(
                    source.scales == (1.0,) and source.offsets == (0.0,),
                    "Unexpected implicit raster scaling",
                )
                data = source.read(1, window=window, masked=False)
                output = destination / f"{pid}_{band}_10m_DN.tif"
                with rasterio.open(
                    output,
                    "w",
                    driver="GTiff",
                    width=data.shape[1],
                    height=data.shape[0],
                    count=1,
                    dtype=data.dtype,
                    crs=source.crs,
                    transform=transform,
                    nodata=source.nodata,
                    compress="deflate",
                ) as target:
                    target.write(data, 1)
                    target.set_band_description(1, f"{band} original L2A DN")
                    target.update_tags(
                        park_id=pid,
                        scene_id=sid,
                        date=row["date"],
                        tile_id=tile,
                        band=band,
                        spectral_representation="dn",
                        calibration_applied="false",
                        resampling="none",
                    )
                with rasterio.open(output) as saved:
                    require(np.array_equal(saved.read(1), data), "DN values changed")
                    require(
                        saved.dtypes == source.dtypes and saved.nodata == source.nodata,
                        "Data type or NoData changed",
                    )
                    require(
                        saved.transform == transform
                        and saved.crs == source.crs
                        and saved.res == (10, 10),
                        "Output grid changed",
                    )
                    require(saved.scales == (1.0,) and saved.offsets == (0.0,), "Scaling added")
                    try:
                        saved.colormap(1)
                    except ValueError:
                        pass
                    else:
                        raise ValueError("Unexpected color palette")
                report["bands"][band] = {
                    "source": path.relative_to(ROOT).as_posix(),
                    "source_sha256": sha256(path),
                    "output": output.relative_to(ROOT).as_posix(),
                    "output_sha256": sha256(output),
                    "dtype": str(data.dtype),
                    "source_nodata": source.nodata,
                    "min_dn": int(data.min()),
                    "max_dn": int(data.max()),
                    "exact_pixel_equality": True,
                }
    (destination / f"{pid}_DN_metadata.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{pid}: {row['date']} T{tile}, B04/B08 10 m UInt16, exact DN equality verified")


def main():
    with (ROOT / "data/scenes.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["status"] == "selected"]
    with (ROOT / "data/parks.csv").open(encoding="utf-8-sig", newline="") as handle:
        ids = {row["id"] for row in csv.DictReader(handle)}
    require(
        len(rows) == len(ids) == 6 and {r["park_id"] for r in rows} == ids,
        "Expected six selected park/scene pairs",
    )
    for row in rows:
        export_scene(row)


if __name__ == "__main__":
    main()
