"""Align the current six parks to their native B04 grids without altering DN.

Run with OSGeo4W/bin/python-qgis.bat. A full-scene VRT and a buffered GeoTIFF
window are written per band. This dataset needs one tile per city, not a mosaic.
"""

import hashlib
import json
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from osgeo import gdal, ogr

gdal.UseExceptions()
ogr.UseExceptions()
ROOT = Path(__file__).resolve().parents[1]
BANDS = ("B04", "B02", "B03", "B08", "SCL")
BUFFER = 250


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def portable_vrt(path):
    tree = ET.parse(path)
    for tag in ("SourceFilename", "SourceDataset"):
        for node in tree.findall(".//" + tag):
            if node.get("relativeToVRT") != "1":
                node.text = Path(os.path.relpath(node.text, path.parent)).as_posix()
                node.set("relativeToVRT", "1")
    tree.write(path, encoding="utf-8", xml_declaration=True)


def grid(dataset):
    return (dataset.GetGeoTransform(), dataset.RasterXSize, dataset.RasterYSize)


def same_crs(first, second):
    return bool(first.GetSpatialRef().IsSame(second.GetSpatialRef()))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    metadata_paths = sorted((ROOT / "data/raw").glob("S2*/*native_bands.json"))
    manifests = [json.loads(path.read_text(encoding="utf-8")) for path in metadata_paths]
    if len(manifests) != 2 or {item["date"] for item in manifests} != {"2026-08-24"}:
        raise ValueError("Reinspect acquisition dates/tile selection before alignment")
    vector = ogr.Open(str(ROOT / "data/parks.gpkg"), 0)
    layer = vector.GetLayerByName("parks")
    parks = {}
    for feature in layer:
        park = feature.GetField("id")
        if park in parks:
            raise ValueError("Duplicate park ID")
        parks[park] = feature.GetGeometryRef().Clone()
    if len(parks) != 6 or set(parks) != {park for item in manifests for park in item["park_ids"]}:
        raise ValueError("Park registry and source manifests disagree")
    output = ROOT / "data/aligned/2026-08-24"
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "date_created": "2026-12-17",
        "acquisition_date": "2026-08-24",
        "gdal_version": gdal.VersionInfo("RELEASE_NAME"),
        "reference_band": "B04",
        "buffer_m": BUFFER,
        "mosaic_required": False,
        "mosaic_decision": "Each current park plus 250 m buffer is fully covered by one "
        "tile of the same acquisition. Distant city tiles are not joined.",
        "scl_resampling": "nearest",
        "spectral_calibration_applied": False,
        "scenes": [],
        "parks": [],
    }
    for manifest in manifests:
        scene_dir = output / manifest["tile_id"]
        scene_dir.mkdir(exist_ok=True)
        paths = {band: ROOT / manifest["bands"][band]["path"] for band in BANDS[:-1]}
        paths["SCL"] = ROOT / manifest["scl"]["path"]
        sources = {band: gdal.Open(str(path)) for band, path in paths.items()}
        reference = sources["B04"]
        gt, width, height = grid(reference)
        crs = reference.GetSpatialRef()
        if not crs.IsProjected() or crs.GetLinearUnits() != 1 or gt[1:3] != (10, 0):
            raise ValueError("Expected native metric north-up 10 m B04")
        if gt[4:] != (0, -10) or not crs.IsSame(layer.GetSpatialRef()):
            raise ValueError("B04/park CRS or grid mismatch")
        bounds = (gt[0], gt[3] - height * 10, gt[0] + width * 10, gt[3])
        windows = {}
        for park in manifest["park_ids"]:
            xmin, xmax, ymin, ymax = parks[park].GetEnvelope()
            col = math.floor((xmin - BUFFER - gt[0]) / 10)
            row = math.floor((gt[3] - ymax - BUFFER) / 10)
            end_col = math.ceil((xmax + BUFFER - gt[0]) / 10)
            end_row = math.ceil((gt[3] - ymin + BUFFER) / 10)
            if min(col, row) < 0 or end_col > width or end_row > height:
                raise ValueError(f"{park}: needs neighbouring same-date tiles before alignment")
            windows[park] = (col, row, end_col - col, end_row - row)
        aligned, band_report = {}, {}
        for band in BANDS:
            source = sources[band]
            expected_hash = (
                manifest["scl"]["sha256"] if band == "SCL" else manifest["bands"][band]["sha256"]
            )
            with paths[band].open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != expected_hash:
                raise ValueError(f"Source differs from recorded original: {band}")
            target = scene_dir / f"{band}.vrt"
            identical_grid = grid(source) == grid(reference) and same_crs(source, reference)
            if identical_grid:
                dataset = gdal.Translate(str(target), source, format="VRT", noData=0)
                operation = "identity; no interpolation"
            else:
                method = "near" if band == "SCL" else "bilinear"
                dataset = gdal.Warp(
                    str(target),
                    source,
                    format="VRT",
                    dstSRS=reference.GetProjection(),
                    outputBounds=bounds,
                    width=width,
                    height=height,
                    resampleAlg=method,
                    srcNodata=0,
                    dstNodata=0,
                    outputType=gdal.GDT_Byte if band == "SCL" else gdal.GDT_Float32,
                )
                operation = "nearest" if band == "SCL" else "bilinear"
            dataset = None
            portable_vrt(target)
            aligned[band] = gdal.Open(str(target))
            if grid(aligned[band]) != grid(reference) or not same_crs(aligned[band], reference):
                raise ValueError(f"Full output grid mismatch: {band}")
            band_report[band] = {
                "source": relative(paths[band]),
                "source_sha256": digest,
                "source_unchanged": True,
                "source_geotransform": source.GetGeoTransform(),
                "output": relative(target),
                "operation": operation,
                "grid_exactly_equals_B04": True,
            }
        # Exhaustive SCL check, independent of GDAL's warp: four children per 20 m cell.
        scl = sources["SCL"]
        if (
            not same_crs(scl, reference)
            or scl.GetGeoTransform() != (gt[0], 20, 0, gt[3], 0, -20)
            or (scl.RasterXSize * 2, scl.RasterYSize * 2) != (width, height)
        ):
            raise ValueError("SCL is not the expected aligned 20 m source; inspect mapping")
        categories = set()
        for start in range(0, scl.RasterYSize, 256):
            count = min(256, scl.RasterYSize - start)
            original = scl.ReadAsArray(0, start, scl.RasterXSize, count)
            categories.update(int(value) for value in np.unique(original))
            expected = original.repeat(2, axis=0).repeat(2, axis=1)
            actual = aligned["SCL"].ReadAsArray(0, start * 2, width, count * 2)
            if not np.array_equal(actual, expected):
                raise ValueError("SCL nearest-neighbour verification failed")
        if not categories <= set(range(12)):
            raise ValueError("Unexpected SCL classes")
        report["scenes"].append(
            {
                "scene_id": manifest["scene_id"],
                "tile": manifest["tile_id"],
                "acquisition_date": manifest["date"],
                "crs": "EPSG:" + crs.GetAuthorityCode(None),
                "origin_xy": [gt[0], gt[3]],
                "pixel_size_xy": [gt[1], gt[5]],
                "rotation_xy": [gt[2], gt[4]],
                "width": width,
                "height": height,
                "bands": band_report,
                "scl_full_grid_nearest_verified": True,
                "scl_classes": sorted(categories),
                "scl_new_classes_created": False,
            }
        )
        print(manifest["tile_id"], "full-scene grids match; SCL nearest verified", flush=True)
        for park, window in windows.items():
            park_dir = output / "parks" / park
            park_dir.mkdir(parents=True, exist_ok=True)
            col, row, cols, rows = window
            crop_gt = (gt[0] + col * 10, 10, 0, gt[3] - row * 10, 0, -10)
            mask_ds = gdal.GetDriverByName("MEM").Create("", cols, rows, 1, gdal.GDT_Byte)
            mask_ds.SetGeoTransform(crop_gt)
            mask_ds.SetProjection(reference.GetProjection())
            memory = ogr.GetDriverByName("MEM").CreateDataSource("")
            mask_layer = memory.CreateLayer("park", crs, ogr.wkbMultiPolygon)
            mask_feature = ogr.Feature(mask_layer.GetLayerDefn())
            mask_feature.SetGeometry(parks[park])
            mask_layer.CreateFeature(mask_feature)
            gdal.RasterizeLayer(mask_ds, [1], mask_layer, burn_values=[1])
            mask = mask_ds.ReadAsArray().astype(bool)
            if not mask.any():
                raise ValueError("Empty park mask")
            nodata = {}
            for band in BANDS:
                path = park_dir / f"{band}.tif"
                dataset = gdal.Translate(
                    str(path),
                    aligned[band],
                    format="GTiff",
                    srcWin=window,
                    creationOptions=["COMPRESS=DEFLATE", "TILED=YES"],
                )
                dataset.SetMetadata(
                    {
                        "ACQUISITION_DATE": manifest["date"],
                        "TILE": manifest["tile_id"],
                        "PARK_ID": park,
                        "BAND": band,
                        "REFERENCE_GRID": "B04",
                        "REPRESENTATION": "class_codes" if band == "SCL" else "original_L2A_DN",
                        "RESAMPLING": "nearest"
                        if band == "SCL"
                        else band_report[band]["operation"],
                    }
                )
                dataset.GetRasterBand(1).SetDescription(band)
                dataset = None
                check = gdal.Open(str(path))
                if grid(check) != (crop_gt, cols, rows) or not same_crs(check, reference):
                    raise ValueError(f"Park output grid mismatch: {park}/{band}")
                values = check.ReadAsArray()
                if not np.array_equal(values, aligned[band].ReadAsArray(*window)):
                    raise ValueError("Output values differ from aligned source")
                nodata[band] = int(np.count_nonzero(values[mask] == 0))
                if (
                    band != "SCL"
                    and band_report[band]["operation"].startswith("identity")
                    and not np.array_equal(values, sources[band].ReadAsArray(*window))
                ):
                    raise ValueError("Original spectral DN changed")
                check = None
            if any(nodata.values()):
                raise ValueError(
                    f"{park}: missing source data inside park; inspect adjacent coverage"
                )
            park_record = {
                "id": park,
                "tile": manifest["tile_id"],
                "date": manifest["date"],
                "directory": relative(park_dir),
                "reference_window_col_row_width_height": window,
                "origin_xy": [crop_gt[0], crop_gt[3]],
                "pixel_size_xy": [10, -10],
                "geotransform": crop_gt,
                "width": cols,
                "height": rows,
                "all_five_grids_identical": True,
                "integer_offset_from_native_B04": [col, row],
                "buffer_covered": True,
                "park_pixels": int(mask.sum()),
                "nodata_pixels_inside_park": nodata,
                "spectral_DN_unchanged": True,
                "geometry_sha256": hashlib.sha256(parks[park].ExportToWkb()).hexdigest(),
            }
            write_json(park_dir / "alignment.json", park_record)
            report["parks"].append(park_record)
            print(park, "five aligned bands saved; no missing data inside park", flush=True)
        aligned.clear()
        sources.clear()
    report["status"] = "passed"
    write_json(output / "alignment_report.json", report)
    write_json(ROOT / "results/tables/parks_alignment_20261217.json", report)
    print(
        "PASS: six parks, 30 GeoTIFFs, ten full-scene VRTs; origins/pixels/CRS verified", flush=True
    )


if __name__ == "__main__":
    main()
