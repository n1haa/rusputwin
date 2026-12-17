"""Collect four unchanged native L2A bands per selected scene and an RGB VRT."""

import argparse
import csv
import json
import os
import shutil
from xml.etree import ElementTree as ET

import numpy as np
import rasterio
from export_local_dn import ROOT, require, sha256, values

BANDS = ("B02", "B03", "B04", "B08")


def add_scene_metadata(manifest_path):
    """Preserve native SCL/XML and record, without applying, XML calibration."""
    report = json.loads(manifest_path.read_text(encoding="utf-8"))
    sid, tile = report["scene_id"], report["tile_id"]
    prefix = "__".join(report["park_ids"])
    source_band = ROOT / report["bands"]["B04"]["source"]
    granule = source_band.parents[2]
    source_dir = granule.parent.parent
    destination = ROOT / "data/raw" / sid
    xml_source = source_dir / "MTD_MSIL2A.xml"
    product = ET.parse(xml_source)
    require(values(product, "PRODUCT_URI") == [sid + ".SAFE"], "XML product mismatch")
    require(values(product, "PROCESSING_LEVEL") == ["Level-2A"], "Not L2A")
    require(values(product, "PRODUCT_START_TIME")[0][:10] == report["date"], "XML date mismatch")
    require(f"_T{tile}_" in sid, "XML tile mismatch")
    references = set(values(product, "IMAGE_FILE"))

    def copy_exact(source, output):
        digest = sha256(source)
        if output.exists():
            require(sha256(output) == digest, f"Refusing to overwrite different file: {output}")
        else:
            shutil.copyfile(source, output)
        require(sha256(output) == digest, "Copied file differs from source")
        return {
            "source": source.relative_to(ROOT).as_posix(),
            "path": output.relative_to(ROOT).as_posix(),
            "sha256": digest,
            "bytes": output.stat().st_size,
            "byte_equality": True,
        }

    quantification = float(values(product, "BOA_QUANTIFICATION_VALUE")[0])
    require(quantification > 0, "Invalid quantification value")
    physical = {}
    offsets = {}
    for element in product.iter():
        tag = element.tag.split("}")[-1]
        if tag == "Spectral_Information":
            name = element.attrib["physicalBand"]
            if name[1:].isdigit():
                name = f"B{int(name[1:]):02d}"
            physical[name] = element.attrib["bandId"]
        elif tag == "BOA_ADD_OFFSET":
            offsets[element.attrib["band_id"]] = float(element.text)
    special_values = {}
    for element in product.iter():
        if element.tag.split("}")[-1] == "Special_Values":
            special_values[values(element, "SPECIAL_VALUE_TEXT")[0]] = int(
                values(element, "SPECIAL_VALUE_INDEX")[0]
            )
    calibration = {}
    for band in BANDS:
        record = report["bands"][band]
        source, output = ROOT / record["source"], ROOT / record["path"]
        require(source.parents[2] == granule, "Band granules differ")
        require(
            source.relative_to(source_dir).with_suffix("").as_posix() in references,
            "Band is absent from product XML",
        )
        require(sha256(source) == sha256(output) == record["sha256"], "Band file changed")
        with rasterio.open(output) as ds:
            require(ds.dtypes == ("uint16",) and ds.res == (10, 10), "Band format changed")
            require(ds.scales == (1.0,) and ds.offsets == (0.0,), "Raster has implicit scaling")
        band_id = physical[band]
        offset = offsets[band_id]
        calibration[band] = {
            "xml_band_id": int(band_id),
            "boa_quantification_value": quantification,
            "boa_add_offset_dn": offset,
            "reflectance_scale": 1 / quantification,
            "reflectance_offset": offset / quantification,
            "converted_to_reflectance_on_export": False,
        }
        record["calibration"] = calibration[band]
    report["radiometry"] = {
        "processing_baseline": values(product, "PROCESSING_BASELINE")[0],
        "stored_values": "original_L2A_DN",
        "converted_to_reflectance_on_export": False,
        "evidence": "Copied JP2 files are byte-identical to native SAFE; raster scale=1, offset=0",
        "formula": "reflectance = (DN + BOA_ADD_OFFSET) / BOA_QUANTIFICATION_VALUE",
        "equivalent_formula": "reflectance = DN * reflectance_scale + reflectance_offset",
        "special_values_excluded_from_conversion": special_values,
        "bands": calibration,
        "formula_reference": "https://sentiwiki.copernicus.eu/web/s2-products",
        "other_outputs": {
            "data/native_dn": "original DN; conversion not applied",
            "data/rgb": "VRT references original DN; conversion not applied",
            "data/processed": (
                "spectral bands already converted to reflectance by prepare_local_parks.py"
            ),
        },
    }
    report["product_metadata"] = copy_exact(xml_source, destination / "MTD_MSIL2A.xml")
    scl_source = granule / "IMG_DATA/R20m" / f"T{tile}_{sid.split('_')[2]}_SCL_20m.jp2"
    require(
        scl_source.relative_to(source_dir).with_suffix("").as_posix() in references,
        "SCL is absent from product XML",
    )
    scl_output = destination / f"{prefix}_SCL_20m.jp2"
    scl_record = copy_exact(scl_source, scl_output)
    with (
        rasterio.open(scl_output) as scl,
        rasterio.open(ROOT / report["bands"]["B04"]["path"]) as red,
    ):
        require(
            scl.count == 1 and scl.dtypes == ("uint8",) and scl.res == (20, 20),
            "Expected single-band UInt8 SCL at 20 m",
        )
        require(
            scl.crs == red.crs
            and scl.bounds == red.bounds
            and scl.width * 2 == red.width
            and scl.height * 2 == red.height
            and scl.transform == red.transform * rasterio.Affine.scale(2),
            "SCL and spectral grids do not align",
        )
        classes, counts = np.unique(scl.read(1), return_counts=True)
        require(set(map(int, classes)).issubset(range(12)), "Unexpected SCL classes")
        scl_record.update(
            {
                "resolution_m": 20,
                "dtype": scl.dtypes[0],
                "width": scl.width,
                "height": scl.height,
                "crs": scl.crs.to_string(),
                "transform": list(scl.transform)[:6],
                "class_counts": {str(int(k)): int(v) for k, v in zip(classes, counts, strict=True)},
                "full_read_passed": True,
                "resampling": "none",
                "representation": "categorical_class_codes",
                "reflectance_scale": None,
                "reflectance_offset": None,
                "radiometric_calibration": "not_applicable",
            }
        )
    report["scl"] = scl_record
    require(len(list(destination.glob("*_B??_10m.jp2"))) == 4, "Missing spectral bands")
    report["scene_manifest"] = (destination / manifest_path.name).relative_to(ROOT).as_posix()
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    manifest_path.write_text(text, encoding="utf-8")
    (destination / manifest_path.name).write_text(text, encoding="utf-8")
    print(
        f"{tile}: SCL 20 m + original XML saved; B02/B03/B04/B08 calibration recorded, not applied",
        flush=True,
    )


def collect(rows):
    row = rows[0]
    sid, tile = row["scene_id"], row["tile_id"]
    ids = [r["park_id"] for r in rows]
    prefix = "__".join(ids)
    require(
        all(
            (r["scene_id"], r["date"], r["tile_id"], r["source_path"])
            == (sid, row["date"], tile, row["source_path"])
            for r in rows
        ),
        "Inconsistent scene registry",
    )
    source_dir = ROOT / row["source_path"]
    product = ET.parse(source_dir / "MTD_MSIL2A.xml")
    require(values(product, "PRODUCT_URI") == [sid + ".SAFE"], "Product mismatch")
    require(values(product, "PROCESSING_LEVEL") == ["Level-2A"], "Not L2A")
    require(values(product, "PRODUCT_START_TIME")[0][:10] == row["date"], "Wrong date")
    require(f"_T{tile}_" in sid, "Wrong tile")
    references = set(values(product, "IMAGE_FILE"))
    destination = ROOT / "data/raw" / sid
    destination.mkdir(parents=True, exist_ok=True)
    report = {
        "scene_id": sid,
        "date": row["date"],
        "tile_id": tile,
        "park_ids": ids,
        "representation": "original_L2A_DN",
        "resolution_m": 10,
        "calibration_applied": False,
        "resampling": "none",
        "brightness_stretch": False,
        "color_palette": False,
        "qgis_check": "not_run_QGIS_not_found_on_this_computer",
        "validation": "SHA256 byte equality and full raster decoding with GDAL/Rasterio",
        "bands": {},
    }
    common_grid = None
    common_granule = None
    for band in BANDS:
        name = f"T{tile}_{sid.split('_')[2]}_{band}_10m.jp2"
        matches = list(source_dir.glob(f"GRANULE/*/IMG_DATA/R10m/{name}"))
        require(len(matches) == 1, f"Missing or ambiguous {band}")
        source = matches[0]
        require(
            source.relative_to(source_dir).with_suffix("").as_posix() in references,
            "Band not listed in product XML",
        )
        granule = source.parents[2]
        if common_granule is None:
            common_granule = granule
            tile_xml = ET.parse(granule / "MTD_TL.xml")
            require(f"_T{tile}_" in values(tile_xml, "TILE_ID")[0], "Tile XML mismatch")
            require(values(tile_xml, "SENSING_TIME")[0][:10] == row["date"], "Tile date mismatch")
        require(granule == common_granule, "Different granules")
        source_hash = sha256(source)
        # Confirm B04/B08 are precisely the sources used for the previous DN crops.
        if band in ("B04", "B08"):
            for pid in ids:
                previous = ROOT / "data/native_dn" / pid / sid / f"{pid}_DN_metadata.json"
                metadata = json.loads(previous.read_text(encoding="utf-8"))
                require(
                    metadata["bands"][band]["source_sha256"] == source_hash,
                    f"{pid}: {band} changed since DN export",
                )
        output = destination / f"{prefix}_{band}_10m.jp2"
        if output.exists():
            require(
                sha256(output) == source_hash, f"Refusing to overwrite different file: {output}"
            )
        else:
            shutil.copyfile(source, output)
        require(sha256(output) == source_hash, "Copy checksum mismatch")
        with rasterio.open(output) as ds:
            require(ds.count == 1 and ds.dtypes == ("uint16",), "Expected single-band UInt16")
            require(
                ds.res == (10, 10) and ds.crs.is_projected and ds.crs.linear_units == "metre",
                "Expected 10 metre grid",
            )
            require(ds.scales == (1.0,) and ds.offsets == (0.0,), "Unexpected raster scaling")
            grid = (ds.crs, ds.transform, ds.width, ds.height)
            if common_grid is None:
                common_grid = grid
            require(grid == common_grid, "Band grids do not match")
            samples = ds.read(1)
            require(samples.shape == (ds.height, ds.width), "Incomplete raster read")
            report["bands"][band] = {
                "source": source.relative_to(ROOT).as_posix(),
                "path": output.relative_to(ROOT).as_posix(),
                "sha256": source_hash,
                "bytes": output.stat().st_size,
                "dtype": ds.dtypes[0],
                "width": ds.width,
                "height": ds.height,
                "min_dn": int(samples.min()),
                "max_dn": int(samples.max()),
                "full_read_passed": True,
            }
            del samples
        print(f"{tile} {band}: unchanged bytes, full raster read passed", flush=True)
    require(
        len(list(destination.glob("*_B??_10m.jp2"))) == 4,
        "Expected exactly four spectral JP2 files",
    )

    crs, transform, width, height = common_grid
    rgb_dir = ROOT / "data/rgb" / sid
    rgb_dir.mkdir(parents=True, exist_ok=True)
    rgb_path = rgb_dir / f"{prefix}_RGB.vrt"
    vrt = ET.Element("VRTDataset", rasterXSize=str(width), rasterYSize=str(height))
    ET.SubElement(vrt, "SRS").text = crs.to_wkt()
    ET.SubElement(vrt, "GeoTransform").text = ", ".join(map(str, transform.to_gdal()))
    channels = zip(("B04", "B03", "B02"), ("Red", "Green", "Blue"), strict=True)
    for index, (band, color) in enumerate(channels, 1):
        raster_band = ET.SubElement(vrt, "VRTRasterBand", dataType="UInt16", band=str(index))
        ET.SubElement(raster_band, "Description").text = f"{band} original L2A DN"
        ET.SubElement(raster_band, "ColorInterp").text = color
        simple = ET.SubElement(raster_band, "SimpleSource")
        relative = os.path.relpath(ROOT / report["bands"][band]["path"], rgb_dir).replace("\\", "/")
        ET.SubElement(simple, "SourceFilename", relativeToVRT="1").text = relative
        ET.SubElement(simple, "SourceBand").text = "1"
        for tag in ("SrcRect", "DstRect"):
            ET.SubElement(simple, tag, xOff="0", yOff="0", xSize=str(width), ySize=str(height))
    ET.indent(vrt)
    ET.ElementTree(vrt).write(rgb_path, encoding="UTF-8", xml_declaration=True)
    with rasterio.open(rgb_path) as ds:
        require(ds.count == 3 and ds.dtypes == ("uint16",) * 3, "Invalid RGB stack")
        require((ds.crs, ds.transform, ds.width, ds.height) == common_grid, "RGB grid mismatch")
        for index, band in enumerate(("B04", "B03", "B02"), 1):
            with rasterio.open(ROOT / report["bands"][band]["path"]) as source:
                require(np.array_equal(ds.read(index), source.read(1)), "RGB band values differ")
    report["rgb"] = {
        "path": rgb_path.relative_to(ROOT).as_posix(),
        "band_order": ["B04", "B03", "B02"],
        "exact_pixel_equality": True,
    }
    report["crs"] = crs.to_string()
    report["transform"] = list(transform)[:6]
    manifest_dir = ROOT / "configs/scenes"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / f"{prefix}_native_bands.json"
    manifest_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    add_scene_metadata(manifest_path)
    print(f"{tile}: four bands complete; RGB B04/B03/B02 verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Add SCL/XML/calibration to existing verified band collections",
    )
    args = parser.parse_args()
    with (ROOT / "data/scenes.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["status"] == "selected"]
    require(len(rows) == len({r["park_id"] for r in rows}) == 6, "Expected six selected parks")
    for sid in dict.fromkeys(r["scene_id"] for r in rows):
        selected = [r for r in rows if r["scene_id"] == sid]
        if args.metadata_only:
            prefix = "__".join(r["park_id"] for r in selected)
            add_scene_metadata(ROOT / "configs/scenes" / f"{prefix}_native_bands.json")
        else:
            collect(selected)


if __name__ == "__main__":
    main()
