"""Open all 36 TIFFs in QGIS, verify grids and overlay geometric masks on RGB."""

import csv
import gc
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from osgeo import gdal
from qgis.core import (
    Qgis,
    QgsApplication,
    QgsBookmark,
    QgsCoordinateReferenceSystem,
    QgsMapRendererParallelJob,
    QgsMapSettings,
    QgsPalettedRasterRenderer,
    QgsProject,
    QgsRasterLayer,
    QgsReferencedRectangle,
)
from qgis.PyQt.QtCore import QSize
from qgis.PyQt.QtGui import QColor

gdal.UseExceptions()

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/figures/qgis/six_tiff_check_20261217"
BANDS = ("B02", "B03", "B04", "B08", "SCL", "park")


def main():
    project = QgsProject.instance()
    if not project.read(str(ROOT / "parks.qgz")):
        raise RuntimeError("Cannot load saved RGB display styles")
    styles = {}
    for layer in project.mapLayers().values():
        source = Path(layer.source())
        if source.name.endswith("_rgb_native.vrt"):
            styles[source.name.removesuffix("_rgb_native.vrt")] = layer.renderer().clone()
    with (ROOT / "data/parks.csv").open(encoding="utf-8-sig", newline="") as source:
        registry = list(csv.DictReader(source))
    if len(registry) != 6 or len(styles) != 6:
        raise RuntimeError("Expected six park definitions and RGB styles")
    project.clear()
    project.setCrs(QgsCoordinateReferenceSystem("EPSG:32637"))
    project.setTitle("Парки — проверка шести TIFF и наложение park на RGB")
    project.setFileName(str(ROOT / "parks_raster_check.qgz"))
    project.setFilePathStorage(Qgis.FilePathType.Relative)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for park in registry:
        key = park["id"]
        directory = ROOT / "data/processed" / key
        group = project.layerTreeRoot().addGroup(park["name"])
        layers = {}
        ref = gdal.Open(str(directory / "B04.tif"))
        expected = (ref.GetGeoTransform(), ref.RasterXSize, ref.RasterYSize)
        for band in BANDS:
            path = directory / f"{band}.tif"
            layer = QgsRasterLayer(str(path), f"{key} — {band}", "gdal")
            ds = gdal.Open(str(path))
            if not layer.isValid() or not ds.GetSpatialRef().IsSame(ref.GetSpatialRef()):
                raise ValueError(f"Invalid TIFF or CRS mismatch: {key}/{band}")
            gt = ds.GetGeoTransform()
            if (gt, ds.RasterXSize, ds.RasterYSize) != expected:
                raise ValueError(f"Grid mismatch; realign/reclip before calculations: {key}/{band}")
            # Decode every TIFF as well as opening its metadata/provider.
            if ds.ReadAsArray().shape != (ref.RasterYSize, ref.RasterXSize):
                raise ValueError("TIFF decoding failed")
            rows.append(
                {
                    "id": key,
                    "band": band,
                    "crs": layer.crs().authid(),
                    "width": ds.RasterXSize,
                    "height": ds.RasterYSize,
                    "pixel_x": gt[1],
                    "pixel_y": gt[5],
                    "upper_left_x": gt[0],
                    "upper_left_y": gt[3],
                    "rotation_x": gt[2],
                    "rotation_y": gt[4],
                    "grid_matches_B04": True,
                    "qgis_layer_valid": True,
                    "full_read_passed": True,
                }
            )
            project.addMapLayer(layer, False)
            layers[band] = layer
            ds = None
        vrt_path = directory / "RGB.vrt"
        vrt = gdal.BuildVRT(
            str(vrt_path),
            [str(directory / f"{band}.tif") for band in ("B04", "B03", "B02")],
            options=gdal.BuildVRTOptions(separate=True, srcNodata=0, VRTNodata=0),
        )
        if vrt is None:
            raise RuntimeError("Cannot build RGB")
        vrt = None
        xml = ET.parse(vrt_path)
        for index, band in enumerate(xml.getroot().findall("VRTRasterBand")):
            description = band.find("Description")
            if description is None:
                description = ET.SubElement(band, "Description")
            description.text = ("B04", "B03", "B02")[index]
            for node in band.findall(".//SourceFilename"):
                if node.get("relativeToVRT") != "1":
                    node.text = Path(os.path.relpath(node.text, directory)).as_posix()
                    node.set("relativeToVRT", "1")
        xml.write(vrt_path, encoding="utf-8", xml_declaration=True)
        rgb = QgsRasterLayer(str(vrt_path), key + " — RGB B04/B03/B02, 2–98%", "gdal")
        rgb.setRenderer(styles[key])
        rgb.saveNamedStyle(str(directory / "RGB.qml"))
        mask = layers["park"]
        mask.setRenderer(
            QgsPalettedRasterRenderer(
                mask.dataProvider(),
                1,
                [
                    QgsPalettedRasterRenderer.Class(0, QColor(0, 0, 0, 0), "Вне парка"),
                    QgsPalettedRasterRenderer.Class(
                        1, QColor(255, 230, 0, 65), "Парк — геометрическая маска"
                    ),
                ],
            )
        )
        mask.saveNamedStyle(str(directory / "park.qml"))
        project.addMapLayer(rgb, False)
        group.addLayer(mask)
        group.addLayer(rgb)
        for band in BANDS[:-1]:
            group.addLayer(layers[band]).setItemVisibilityChecked(False)
        group.setExpanded(False)
        extent = layers["B04"].extent()
        bookmark = QgsBookmark()
        bookmark.setName(park["name"])
        bookmark.setGroup("park.tif поверх RGB")
        bookmark.setExtent(QgsReferencedRectangle(extent, project.crs()))
        project.bookmarkManager().addBookmark(bookmark)
        settings = QgsMapSettings()
        settings.setDestinationCrs(project.crs())
        settings.setLayers([mask, rgb])
        settings.setExtent(extent)
        settings.setOutputSize(QSize(1100, 950))
        job = QgsMapRendererParallelJob(settings)
        job.start()
        job.waitForFinished()
        if not job.renderedImage().save(str(OUT / f"{key}.png")):
            raise RuntimeError("Render failed")
        settings.setLayers([])
        if key == "kr_sun":
            project.viewSettings().setDefaultViewExtent(
                QgsReferencedRectangle(extent, project.crs())
            )
        print(key, "six TIFFs match; mask/RGB overlay saved", flush=True)
    if len(rows) != 36 or not all(layer.isValid() for layer in project.mapLayers().values()):
        raise ValueError("Missing or invalid rasters")
    if not project.write():
        raise RuntimeError("Cannot save review project")
    report = {
        "date": "2026-12-17",
        "status": "passed",
        "qgis_version": Qgis.QGIS_VERSION,
        "files_opened_and_decoded": 36,
        "mismatches": [],
        "realignment_required": False,
        "rows": rows,
        "project": "parks_raster_check.qgz",
        "overlay": "park=1 translucent yellow; park=0 transparent; "
        "underlying clipped RGB B04/B03/B02",
        "data_modified": False,
        "calculations_performed": False,
    }
    (ROOT / "results/tables/six_tiff_grid_audit_20261217.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (ROOT / "results/tables/six_tiff_grid_audit_20261217.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    app = QgsApplication([], False)
    app.initQgis()
    main()
    QgsProject.instance().clear()
    gc.collect()
    app.exitQgis()
