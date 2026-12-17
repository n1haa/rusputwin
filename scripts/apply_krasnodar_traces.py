"""Apply visually reviewed Krasnodar traces using installed QGIS Python.

Run with OSGeo4W/bin/python-qgis.bat while parks.qgz is closed in the GUI.
Pixel positions are observations on georeferenced images, not guessed map coordinates.
"""

import gc
import hashlib
import json
import os
import shutil
import sqlite3
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qgis.core import (
    Qgis,
    QgsApplication,
    QgsGeometry,
    QgsMapRendererParallelJob,
    QgsMapSettings,
    QgsMultiBandColorRenderer,
    QgsPointXY,
    QgsProject,
    QgsRasterLayer,
    QgsReferencedRectangle,
    QgsVectorLayer,
)
from qgis.PyQt.QtCore import QSize

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/qgis/digitizing"


def main():
    project = QgsProject.instance()
    if not project.read(str(ROOT / "parks.qgz")):
        raise RuntimeError("Cannot read parks.qgz")
    layer = next(
        item
        for item in project.mapLayers().values()
        if "parks.gpkg|layername=parks" in item.source()
    )
    if not layer.isValid() or layer.isEditable():
        raise RuntimeError("Expected a valid parks layer with no active edit buffer")
    before = {feature["id"]: feature for feature in layer.getFeatures()}
    if len(before) != 6:
        raise ValueError("Expected six unique park IDs")
    plan = json.loads((SOURCE / "krasnodar_trace_pixels.json").read_text(encoding="utf-8"))
    if set(plan["parks"]) != {"kr_chistyakov", "kr_krasnodar", "kr_sun"}:
        raise ValueError("Only the three Krasnodar parks may be changed")

    rasters, replacements, changes = {}, {}, []
    for park, item in plan["parks"].items():
        path = SOURCE / item["source_image"]
        raster = QgsRasterLayer(str(path), before[park]["name"] + " — Esri World Imagery", "gdal")
        reference = QgsRasterLayer(
            str(ROOT / f"data/qgis/{park}_rgb_native.vrt"), "B04 grid", "gdal"
        )
        if not reference.isValid() or reference.crs() != layer.crs():
            raise ValueError(f"Native B04/RGB reference CRS mismatch: {park}")
        if not raster.isValid() or raster.crs() != reference.crs():
            raise ValueError(f"Invalid imagery or CRS: {park}")
        extent = raster.extent()
        polygons = []
        for part in item["parts"]:
            rings = []
            for vertices in part:
                ring = []
                for column, row in vertices:
                    if not (0 <= column <= raster.width() and 0 <= row <= raster.height()):
                        raise ValueError(f"Trace outside source image: {park}")
                    ring.append(
                        QgsPointXY(
                            extent.xMinimum() + column * extent.width() / raster.width(),
                            extent.yMaximum() - row * extent.height() / raster.height(),
                        )
                    )
                ring.append(ring[0])
                rings.append(ring)
            polygons.append(rings)
        geometry = QgsGeometry.fromMultiPolygonXY(polygons)
        if geometry.isEmpty() or not geometry.isGeosValid():
            raise ValueError(f"Invalid traced MultiPolygon: {park}")
        replacements[park] = geometry
        raster.setRenderer(QgsMultiBandColorRenderer(raster.dataProvider(), 1, 2, 3))
        metadata = raster.metadata()
        metadata.setAbstract(
            "Source: Esri, Vantor, Earthstar Geographics and GIS User Community. "
            "Retrieved 2026-12-16; acquisition date unknown. Visual tracing reference. "
            "1 metre output grid is not a statement of positional accuracy."
        )
        raster.setMetadata(metadata)
        rasters[park] = raster
        changes.append(
            {
                "id": park,
                "parts": len(polygons),
                "area_before_m2": before[park].geometry().area(),
                "area_after_m2": geometry.area(),
                "source_image": path.relative_to(ROOT).as_posix(),
                "source_image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "notes": item["notes"],
                "valid": True,
            }
        )

    backup_dir = ROOT / "data/backups"
    backup_dir.mkdir(exist_ok=True)
    backup_gpkg = backup_dir / "parks_before_krasnodar_trace_20261216.gpkg"
    if backup_gpkg.exists():
        raise RuntimeError("Backup already exists; inspect previous results before applying again")
    with (
        sqlite3.connect(ROOT / "data/parks.gpkg") as source_db,
        sqlite3.connect(backup_gpkg) as destination_db,
    ):
        source_db.backup(destination_db)
    shutil.copy2(ROOT / "parks.qgz", backup_dir / "parks_before_krasnodar_trace_20261216.qgz")

    if not layer.startEditing():
        raise RuntimeError("Cannot start editing parks")
    try:
        for park, geometry in replacements.items():
            if not layer.changeGeometry(before[park].id(), geometry):
                raise RuntimeError(f"Geometry update failed: {park}")
        if not layer.commitChanges():
            raise RuntimeError("Commit failed: " + "; ".join(layer.commitErrors()))
    except Exception:
        layer.rollBack()
        raise

    check = QgsVectorLayer(str(ROOT / "data/parks.gpkg") + "|layername=parks", "check", "ogr")
    after = {feature["id"]: feature for feature in check.getFeatures()}
    if set(after) != set(before) or len(after) != 6:
        raise RuntimeError("Park identity/count changed")
    for park, feature in after.items():
        if feature.attributes() != before[park].attributes():
            raise RuntimeError(f"Attributes changed: {park}")
        if not feature.geometry().isGeosValid():
            raise RuntimeError(f"Stored geometry invalid: {park}")
        expected = replacements.get(park, before[park].geometry())
        if feature.geometry().asWkb() != expected.asWkb():
            raise RuntimeError(f"Stored geometry differs from expected: {park}")

    root = project.layerTreeRoot()
    group = root.findGroup("Обводка — Esri World Imagery")
    if group is None:
        group = root.insertGroup(1, "Обводка — Esri World Imagery")
    for raster in rasters.values():
        for existing in list(project.mapLayers().values()):
            if existing.source() == raster.source():
                project.removeMapLayer(existing)
        project.addMapLayer(raster, False)
        group.addLayer(raster)
    group.setExpanded(False)
    project.setFilePathStorage(Qgis.FilePathType.Relative)
    view = replacements["kr_sun"].boundingBox()
    view.grow(140)
    project.viewSettings().setDefaultViewExtent(QgsReferencedRectangle(view, layer.crs()))
    if not project.write():
        raise RuntimeError("Could not save parks.qgz")

    figures = ROOT / "results/figures/qgis/krasnodar_traced"
    figures.mkdir(exist_ok=True)
    for park, raster in rasters.items():
        settings = QgsMapSettings()
        settings.setDestinationCrs(layer.crs())
        settings.setLayers([layer, raster])
        if park == "kr_sun":
            settings.setExtent(view)
            settings.setOutputSize(QSize(1100, 1450))
        else:
            settings.setExtent(raster.extent())
            settings.setOutputSize(QSize(raster.width(), raster.height()))
        job = QgsMapRendererParallelJob(settings)
        job.start()
        job.waitForFinished()
        if not job.renderedImage().save(str(figures / f"{park}.png")):
            raise RuntimeError(f"Failed to save rendered review: {park}")
        settings.setLayers([])

    report = {
        "qgis_version": Qgis.QGIS_VERSION,
        "status": "saved",
        "method": plan["method"],
        "image_acquisition_date": plan["image_acquisition_date"],
        "coordinate_source": "Inspected image pixels transformed using image georeferencing",
        "backup": backup_gpkg.relative_to(ROOT).as_posix(),
        "feature_count": 6,
        "attributes_unchanged": True,
        "rostov_geometries_unchanged": True,
        "geometry_type": "MultiPolygon",
        "crs": layer.crs().authid(),
        "crs_matches_native_b04_rgb": True,
        "parks": changes,
        "sun_park_vs_island": "Northeast park lobe only; southwest woodland and separating "
        "channel excluded. Opposite channel bank independently reviewed in saved pixel plan.",
        "limitation": "Visual territory outlines, not cadastral boundaries. Tree-covered "
        "banks and functional divisions remain approximate; see data/boundaries.md.",
        "derived_products": "Existing processed rasters and per-park GeoJSON boundaries "
        "were not regenerated; use updated parks.gpkg for subsequent clipping.",
        "project_layers": len(project.mapLayers()),
        "invalid_layers": [
            item.name() for item in project.mapLayers().values() if not item.isValid()
        ],
    }
    (ROOT / "results/tables/krasnodar_tracing_validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=True, indent=2), flush=True)


if __name__ == "__main__":
    app = QgsApplication([], False)
    app.initQgis()
    main()
    QgsProject.instance().clear()
    gc.collect()
    app.exitQgis()
