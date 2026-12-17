"""Run in the QGIS Python console or with --code after opening parks.qgz."""

import json
from pathlib import Path

from qgis.core import Qgis, QgsProject, QgsSnappingConfig
from qgis.PyQt.QtCore import QTimer
from qgis.utils import iface

project = QgsProject.instance()
layers = [
    layer
    for layer in project.mapLayers().values()
    if layer.providerType() == "ogr" and "parks.gpkg|layername=parks" in layer.source()
]
if len(layers) != 1 or not layers[0].isValid():
    raise RuntimeError("Open parks.qgz with its parks layer first")
layer = layers[0]
layer.setReadOnly(False)
iface.setActiveLayer(layer)
config = project.snappingConfig()
config.setEnabled(True)
config.setMode(Qgis.SnappingMode.AdvancedConfiguration)
config.clearIndividualLayerSettings()
config.setIndividualLayerSettings(
    layer,
    QgsSnappingConfig.IndividualLayerSettings(
        True, Qgis.SnappingType.Vertex, 12, Qgis.MapToolUnit.Pixels
    ),
)
config.setSelfSnapping(True)
project.setSnappingConfig(config)
if not layer.isEditable() and not layer.startEditing():
    raise RuntimeError("Could not start editing parks; check GeoPackage write access")
iface.mapCanvas().refresh()
iface.mainWindow().showNormal()
iface.mainWindow().raise_()
iface.mainWindow().activateWindow()
root = Path(project.fileName()).resolve().parent
report = {
    "qgis_version": Qgis.QGIS_VERSION,
    "project": project.fileName(),
    "layer_count": len(project.mapLayers()),
    "invalid_layers": [item.name() for item in project.mapLayers().values() if not item.isValid()],
    "active_layer": iface.activeLayer().name(),
    "parks_feature_count": layer.featureCount(),
    "parks_wkb_type": layer.wkbType().name,
    "parks_crs": layer.crs().authid(),
    "parks_fields": layer.fields().names(),
    "editing_active": layer.isEditable(),
    "snapping_enabled": project.snappingConfig().enabled(),
    "vertex_snapping_tolerance_pixels": config.individualLayerSettings(layer).tolerance(),
    "rgb_layers": [],
}
for item in project.mapLayers().values():
    if item.source().endswith("_rgb_native.vrt"):
        renderer = item.renderer()
        report["rgb_layers"].append(
            {
                "name": item.name(),
                "renderer": renderer.type(),
                "rgb_bands": [renderer.redBand(), renderer.greenBand(), renderer.blueBand()],
                "contrast_limits": [
                    [contrast.minimumValue(), contrast.maximumValue()]
                    for contrast in (
                        renderer.redContrastEnhancement(),
                        renderer.greenContrastEnhancement(),
                        renderer.blueContrastEnhancement(),
                    )
                ],
            }
        )
(root / "results/tables/qgis_live_session.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
)


def save_canvas_preview():
    iface.mapCanvas().saveAsImage(str(root / "results/figures/qgis/qgis_live_canvas.png"))


QTimer.singleShot(8000, save_canvas_preview)
print(
    "parks: editing enabled; vertex snapping at 12 pixels. Use Add Part for additional park parts."
)
