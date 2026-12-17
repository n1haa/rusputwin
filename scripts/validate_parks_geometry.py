"""Run QGIS/GEOS validity checks and render six boundaries over native RGB.

Run with OSGeo4W/bin/python-qgis.bat. Source data and the open parks.qgz are
preserved; parks_geometry_review.qgz stores the RGB review display separately.
"""

import csv
import gc
import hashlib
import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from osgeo import gdal
from qgis.core import (
    Qgis,
    QgsApplication,
    QgsBookmark,
    QgsFillSymbol,
    QgsMapRendererParallelJob,
    QgsMapSettings,
    QgsProcessingContext,
    QgsProcessingFeedback,
    QgsProject,
    QgsReferencedRectangle,
)
from qgis.PyQt.QtCore import QSize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/figures/qgis/geometry_check_20261217"


def signature(layer):
    return {
        feature.id(): (feature.attributes(), bytes(feature.geometry().asWkb()))
        for feature in layer.getFeatures()
    }


def main():
    import processing

    project = QgsProject.instance()
    if not project.read(str(ROOT / "parks.qgz")):
        raise RuntimeError("Cannot load parks.qgz")
    layer = next(
        item
        for item in project.mapLayers().values()
        if "parks.gpkg|layername=parks" in item.source()
    )
    if not layer.isValid():
        raise RuntimeError("Invalid parks source")
    before = signature(layer)
    context = QgsProcessingContext()
    context.setProject(project)
    feedback = QgsProcessingFeedback()
    checks = {}
    for label, method in (("QGIS", 1), ("GEOS", 2)):
        result = processing.run(
            "native:checkvalidity",
            {
                "INPUT_LAYER": layer,
                "METHOD": method,
                "IGNORE_RING_SELF_INTERSECTION": False,
                "VALID_OUTPUT": "memory:",
                "INVALID_OUTPUT": "memory:",
                "ERROR_OUTPUT": "memory:",
            },
            context=context,
            feedback=feedback,
        )
        checks[label] = {
            "valid": int(result["VALID_COUNT"]),
            "invalid": int(result["INVALID_COUNT"]),
            "errors": int(result["ERROR_COUNT"]),
            "ignore_ring_self_intersection": False,
        }
        print(label, checks[label], flush=True)

    with (ROOT / "data/parks.csv").open(encoding="utf-8-sig", newline="") as registry_file:
        registry = {row["id"]: row for row in csv.DictReader(registry_file)}
    features = list(layer.getFeatures())
    ids = Counter(feature["id"] for feature in features)
    duplicates = {key: count for key, count in ids.items() if count > 1}
    records = []
    for feature in features:
        geometry = feature.geometry()
        polygons = geometry.asMultiPolygon()
        holes = [
            {"part": index + 1, "ring": ring_index, "vertices": len(ring)}
            for index, part in enumerate(polygons)
            for ring_index, ring in enumerate(part[1:], 1)
        ]
        records.append(
            {
                "fid": feature.id(),
                "id": feature["id"],
                "name": feature["name"],
                "geometry_type": geometry.wkbType().name,
                "null": geometry.isNull(),
                "empty": geometry.isEmpty(),
                "parts": len(polygons),
                "holes": holes,
                "hole_count": len(holes),
                "area_m2": geometry.area(),
                "positive_area": geometry.area() > 0,
                "geometry_sha256": hashlib.sha256(bytes(geometry.asWkb())).hexdigest(),
                "attributes_match_csv": feature["id"] in registry
                and all(
                    feature[key] == registry[feature["id"]][key] for key in ("id", "city", "name")
                ),
            }
        )
    passed = (
        len(features) == 6
        and len(ids) == 6
        and set(ids) == set(registry)
        and not duplicates
        and all(key and key.strip() == key for key in ids)
        and all(
            check == {"valid": 6, "invalid": 0, "errors": 0, "ignore_ring_self_intersection": False}
            for check in checks.values()
        )
        and all(
            not row["empty"]
            and not row["null"]
            and row["positive_area"]
            and row["geometry_type"] == "MultiPolygon"
            and not row["holes"]
            and row["attributes_match_csv"]
            for row in records
        )
    )
    report = {
        "date": "2026-12-17",
        "qgis_version": Qgis.QGIS_VERSION,
        "algorithm": "native:checkvalidity",
        "methods": checks,
        "source": "data/parks.gpkg|layername=parks",
        "crs": layer.crs().authid(),
        "feature_count": len(features),
        "unique_ids": len(ids),
        "duplicate_ids": duplicates,
        "hole_count": sum(row["hole_count"] for row in records),
        "features": records,
        "passed": passed,
        "repairs_applied": [],
        "repair_decision": "No invalid geometries, holes or duplicate IDs found; no repairs needed"
        if passed
        else "Inspection required; source data has not been changed",
    }
    report_path = ROOT / "results/tables/parks_geometry_check_20261217.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not passed:
        raise RuntimeError("Geometry check found issues; see saved report before repair")

    OUT.mkdir(parents=True, exist_ok=True)
    layer.renderer().setSymbol(
        QgsFillSymbol.createSimple(
            {
                "color": "0,0,0,0",
                "style": "no",
                "outline_color": "255,240,0,255",
                "outline_style": "solid",
                "outline_width": "0.45",
                "outline_width_unit": "MM",
                "joinstyle": "round",
            }
        )
    )
    tree = project.layerTreeRoot()
    for node in tree.findLayers():
        node.setItemVisibilityChecked(False)
    tree.findLayer(layer.id()).setItemVisibilityCheckedParentRecursive(True)
    rgb_reviews = []
    for feature in features:
        park = feature["id"]
        source = ROOT / f"data/qgis/{park}_rgb_native.vrt"
        rgb = next(item for item in project.mapLayers().values() if Path(item.source()) == source)
        extent = feature.geometry().boundingBox()
        extent.grow(110)
        expanded = not rgb.extent().contains(extent)
        original_renderer = rgb.renderer().clone()
        if expanded:
            # Extend a virtual window on the unchanged native grid for complete coverage.
            xml = ET.parse(source).getroot()
            inputs = []
            for node in xml.findall("./VRTRasterBand/SimpleSource/SourceFilename"):
                inputs.append(str((source.parent / node.text).resolve()))
            if len(inputs) != 3:
                raise ValueError(f"Expected B04/B03/B02 sources: {park}")
            dataset = gdal.Open(inputs[0])
            gt = dataset.GetGeoTransform()
            step = gt[1]
            xmin = gt[0] + math.floor((extent.xMinimum() - gt[0]) / step) * step
            xmax = gt[0] + math.ceil((extent.xMaximum() - gt[0]) / step) * step
            ymin = gt[3] + math.floor((extent.yMinimum() - gt[3]) / step) * step
            ymax = gt[3] + math.ceil((extent.yMaximum() - gt[3]) / step) * step
            source = ROOT / f"data/qgis/{park}_rgb_geometry_review.vrt"
            vrt = gdal.BuildVRT(
                str(source),
                inputs,
                options=gdal.BuildVRTOptions(
                    separate=True,
                    outputBounds=(xmin, ymin, xmax, ymax),
                    resolution="user",
                    xRes=step,
                    yRes=step,
                ),
            )
            if vrt is None:
                raise RuntimeError(f"Cannot build expanded RGB view: {park}")
            vrt = None
            dataset = None
            vrt_xml = ET.parse(source)
            for index, band in enumerate(vrt_xml.getroot().findall("VRTRasterBand")):
                band.find("Description").text = ("B04", "B03", "B02")[index]
                ET.SubElement(band, "ColorInterp").text = ("Red", "Green", "Blue")[index]
                ET.SubElement(band, "NoDataValue").text = "0"
                for node in band.findall(".//SourceFilename"):
                    node.text = Path(os.path.relpath(node.text, source.parent)).as_posix()
                    node.set("relativeToVRT", "1")
            vrt_xml.write(source, encoding="utf-8", xml_declaration=True)
            rgb.setDataSource(str(source), rgb.name() + " — полный контур", "gdal")
            if not rgb.isValid():
                raise RuntimeError(f"Invalid expanded RGB: {park}")
            rgb.setRenderer(original_renderer)
            rgb.saveNamedStyle(str(source.with_suffix(".qml")))
        if not rgb.extent().contains(feature.geometry().boundingBox()):
            raise RuntimeError(f"Boundary is not covered by RGB: {park}")
        tree.findLayer(rgb.id()).setItemVisibilityCheckedParentRecursive(True)
        settings = QgsMapSettings()
        settings.setDestinationCrs(layer.crs())
        settings.setLayers([layer, rgb])
        settings.setExtent(extent)
        settings.setOutputSize(QSize(1100, 1000))
        job = QgsMapRendererParallelJob(settings)
        job.start()
        job.waitForFinished()
        if not job.renderedImage().save(str(OUT / f"{park}.png")):
            raise RuntimeError(f"Render failed: {park}")
        bookmark = QgsBookmark()
        bookmark.setName(feature["name"] + " — RGB")
        bookmark.setGroup("Проверка геометрий 17.12.2026")
        bookmark.setExtent(QgsReferencedRectangle(extent, layer.crs()))
        project.bookmarkManager().addBookmark(bookmark)
        rgb_reviews.append(
            {
                "id": park,
                "rgb_source": source.relative_to(ROOT).as_posix(),
                "boundary_covered": True,
                "expanded_virtual_window": expanded,
                "bands": ["B04", "B03", "B02"],
                "renderer": rgb.renderer().type(),
                "preview": (OUT / f"{park}.png").relative_to(ROOT).as_posix(),
            }
        )
        if park == "kr_sun":
            project.viewSettings().setDefaultViewExtent(QgsReferencedRectangle(extent, layer.crs()))
        settings.setLayers([])

    project.setFilePathStorage(Qgis.FilePathType.Relative)
    review_project = ROOT / "parks_geometry_review.qgz"
    project.setFileName(str(review_project))
    if not project.write():
        raise RuntimeError("Could not save RGB review project")
    if signature(layer) != before:
        raise RuntimeError("Source geometries or attributes changed unexpectedly")
    report.update(
        {
            "data_unchanged": True,
            "rgb_reviews": rgb_reviews,
            "review_project": review_project.relative_to(ROOT).as_posix(),
            "display": "Yellow outlines over native B04/B03/B02 RGB; original 2-98% display limits",
            "limitation": "Sentinel-2 RGB has 10 m pixels; hidden fences are not refined",
        }
    )
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        "PASS: six nonempty MultiPolygons, positive areas; "
        "zero holes and duplicates; six RGB previews",
        flush=True,
    )


if __name__ == "__main__":
    app = QgsApplication([], False)
    app.initQgis()
    sys.path.append(QgsApplication.pkgDataPath() + "/python/plugins")
    from processing.core.Processing import Processing

    Processing.initialize()
    main()
    QgsProject.instance().clear()
    gc.collect()
    app.exitQgis()
