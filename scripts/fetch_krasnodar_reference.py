"""Cache georeferenced Esri exports for visual boundary inspection, not analysis."""

import io
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import rasterio
from PIL import Image
from rasterio.transform import from_bounds

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/qgis/digitizing"
SERVICE = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer"
# Inspection windows in the source B04 metric CRS, not proposed park boundaries.
WINDOWS = {
    "kr_chistyakov_wide": (498950, 4988900, 500200, 4990200),
    "kr_chistyakov_full": (498700, 4988900, 500200, 4990200),
    "kr_krasnodar": (502000, 4987050, 503650, 4988800),
    "kr_sun": (503100, 4981800, 505200, 4984600),
}


def get(url):
    with urlopen(
        Request(url, headers={"User-Agent": "ParksVisualReview/1.0"}), timeout=90
    ) as reply:
        return reply.read()


for park, bounds in WINDOWS.items():
    if (OUT / f"{park}.tif").exists():
        print(f"Cached: {park}")
        continue
    width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
    query = urlencode(
        {
            "bbox": ",".join(map(str, bounds)),
            "bboxSR": 32637,
            "imageSR": 32637,
            "size": f"{width},{height}",
            "format": "jpg",
            "f": "json",
            "dpi": 96,
        }
    )
    metadata = json.loads(get(SERVICE + "/export?" + query))
    if "href" not in metadata:
        raise RuntimeError(metadata)
    picture = get(metadata["href"])
    (OUT / f"{park}.jpg").write_bytes(picture)
    metadata["request_url"] = SERVICE + "/export?" + query
    metadata["retrieved_date"] = "2026-12-16"
    metadata["acquisition_date"] = "unknown"
    (OUT / f"{park}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    pixels = np.array(Image.open(io.BytesIO(picture)).convert("RGB"))
    extent = metadata["extent"]
    actual_bounds = [extent[key] for key in ("xmin", "ymin", "xmax", "ymax")]
    with rasterio.open(
        OUT / f"{park}.tif",
        "w",
        driver="GTiff",
        width=pixels.shape[1],
        height=pixels.shape[0],
        count=3,
        dtype="uint8",
        crs="EPSG:32637",
        transform=from_bounds(*actual_bounds, pixels.shape[1], pixels.shape[0]),
        compress="deflate",
    ) as target:
        target.write(pixels.transpose(2, 0, 1))
        target.update_tags(source=SERVICE, acquisition_date="unknown", purpose="visual tracing")
    print(f"Saved: {park}, {pixels.shape}, {actual_bounds}", flush=True)
