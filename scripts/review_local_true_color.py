"""Prepare enlarged True Color views and scene-cloud checks for local parks.

No visual acceptance is inferred from SCL: an assistant or operator must inspect
the exported image and record a separate visual review.
"""

import csv
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import rasterio
from check_local_scenes import check_park
from matplotlib.figure import Figure
from prepare_local_parks import native_metadata, sha256
from rasterio.features import geometry_window
from rasterio.warp import transform_geom
from rasterio.windows import bounds
from shapely.geometry import shape

from rusputwin.data.storage import save_json
from rusputwin.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def xml_value(path, tag):
    nodes = [node for node in ET.parse(path).iter() if node.tag.split("}")[-1] == tag]
    if len(nodes) != 1:
        raise ValueError(f"Expected exactly one {tag} in {path}")
    return nodes[0].text


def review_materials(row, threshold):
    checked = check_park(ROOT, row)
    pid = row["id"]
    scene = ROOT / "data/raw" / pid.split("_")[0]
    tile_files = list(scene.glob("GRANULE/*/MTD_TL.xml"))
    tci_files = list(scene.glob("GRANULE/*/IMG_DATA/R10m/*_TCI_10m.jp2"))
    if len(tile_files) != 1 or len(tci_files) != 1:
        raise ValueError(f"{pid}: expected one granule and one True Color image")
    cloud_percent = float(xml_value(tile_files[0], "CLOUDY_PIXEL_PERCENTAGE"))
    native = native_metadata(scene / "MTD_MSIL2A.xml")
    boundary_path = ROOT / checked["boundary_path"]
    feature = json.loads(boundary_path.read_text(encoding="utf-8-sig"))["features"][0]
    with rasterio.open(tci_files[0]) as source:
        geometry = shape(transform_geom("EPSG:4326", source.crs, feature["geometry"]))
        context_window = geometry_window(source, [geometry.buffer(200)])
        tci = np.moveaxis(source.read(window=context_window), 0, -1)
        tci_bounds = bounds(context_window, source.transform)
        projected_crs = source.crs
    channels = []
    for band in ("B04", "B03", "B02"):
        with rasterio.open(ROOT / checked["bands"][band]["path"]) as source:
            if source.crs != projected_crs:
                raise ValueError("TCI and bands must share a CRS")
            window = geometry_window(source, [geometry])
            dn = source.read(1, window=window).astype(np.float32)
            boa = (dn + native["boa_add_offset"][band]) / native["quantification_value"]
            boa[dn == 0] = np.nan
            channels.append(boa)
            rgb_bounds = bounds(window, source.transform)
    rgb = np.moveaxis(np.stack(channels), 0, -1)
    # Fixed display range across parks retains broad low-contrast differences.
    colors = np.clip(rgb / 0.3, 0, 1) ** (1 / 2.2)
    rgba = np.dstack((np.nan_to_num(colors), np.isfinite(rgb).all(axis=2)))
    figure = Figure(figsize=(16, 8), layout="constrained")
    axes = figure.subplots(1, 2)
    for ax, image, extent, title in zip(
        axes,
        (tci, rgba),
        (tci_bounds, rgb_bounds),
        ("True Color (TCI): парк и окружение 200 м", "Парк крупно: B04/B03/B02, BOA 0–0.3, γ=2.2"),
        strict=True,
    ):
        west, south, east, north = extent
        ax.imshow(image, extent=(west, east, south, north), interpolation="nearest")
        polygons = (geometry,) if geometry.geom_type == "Polygon" else geometry.geoms
        for polygon in polygons:
            for ring in (polygon.exterior, *polygon.interiors):
                ax.plot(*ring.xy, color="#ffcc00", linewidth=1)
        ax.set_title(title, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
    figure.suptitle(
        f"{row['name']} · {checked['date']} · {pid}\n"
        f"Облачность сцены: {cloud_percent:.6f}% / фильтр ≤{threshold:g}% · "
        f"SCL в парке: облака {checked.get('cloud_percent', 0):g}%, "
        f"облачные тени {checked.get('cloud_shadow_percent', 0):g}%",
        fontsize=12,
    )
    figure_path = ROOT / "results/figures/scene_review" / pid / f"{pid}_true_color_review.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_path, dpi=140)
    payload = {
        **checked,
        "scene_cloud_percent": cloud_percent,
        "scene_cloud_limit_percent": threshold,
        "passes_scene_filter": cloud_percent <= threshold,
        "threshold_relaxed": False,
        "visual_status": "pending",
        "source_tile_metadata": tile_files[0].relative_to(ROOT).as_posix(),
        "source_tile_metadata_sha256": sha256(tile_files[0]),
        "source_tci": tci_files[0].relative_to(ROOT).as_posix(),
        "source_tci_sha256": sha256(tci_files[0]),
        "boundary_sha256": sha256(boundary_path),
        "review_image": figure_path.relative_to(ROOT).as_posix(),
        "review_image_sha256": sha256(figure_path),
        "display": {
            "context_buffer_m": 200,
            "zoom": "native_10m_pixels_enlarged",
            "rgb_bands": ["B04", "B03", "B02"],
            "boa_range": [0, 0.3],
            "gamma": 2.2,
            "interpolation": "nearest",
        },
    }
    save_json(ROOT / "results/tables" / f"{pid}_cloud_screening.json", payload)
    print(
        json.dumps(
            {
                key: payload[key]
                for key in (
                    "park_id",
                    "date",
                    "scene_cloud_percent",
                    "passes_scene_filter",
                    "cloud_percent",
                    "cloud_shadow_percent",
                )
            }
        )
    )


if __name__ == "__main__":
    config = load_config()
    with (ROOT / "data/parks.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        review_materials(row, config.collection.max_cloud_cover)
