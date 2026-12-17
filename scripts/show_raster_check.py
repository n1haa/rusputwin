"""Display the saved raster audit project in the QGIS GUI."""

import json
from pathlib import Path

from qgis.core import QgsProject
from qgis.PyQt.QtCore import QTimer
from qgis.utils import iface

project = QgsProject.instance()
root = Path(project.fileName()).resolve().parent
layers = list(project.mapLayers().values())
iface.setActiveLayer(next(layer for layer in layers if layer.name() == "kr_sun — park"))
iface.mainWindow().showNormal()
iface.mainWindow().raise_()
iface.mainWindow().activateWindow()
iface.mapCanvas().refresh()
(root / "results/tables/six_tiff_live_qgis.json").write_text(
    json.dumps(
        {
            "project": project.fileName(),
            "layers": len(layers),
            "tiff_count": sum(layer.source().lower().endswith(".tif") for layer in layers),
            "invalid_layers": [layer.name() for layer in layers if not layer.isValid()],
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)
QTimer.singleShot(
    5000,
    lambda: iface.mapCanvas().saveAsImage(
        str(root / "results/figures/qgis/six_tiff_check_20261217/live_canvas.png")
    ),
)
