"""Draw image-pixel grids and saved/traced boundaries for manual inspection."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import shapely
from pyogrio.raw import read

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/qgis/digitizing"
parser = argparse.ArgumentParser()
parser.add_argument("park")
parser.add_argument("--image")
parser.add_argument("--crop", nargs=4, type=int, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
parser.add_argument("--suffix", default="grid")
args = parser.parse_args()
path = SOURCE / (args.image or f"{args.park}.tif")
with rasterio.open(path) as src:
    picture = src.read().transpose(1, 2, 0)
    inverse = ~src.transform
metadata, _, geometries, columns = read(ROOT / "data/parks.gpkg", layer="parks")
index = list(columns[0]).index(args.park)
old = shapely.from_wkb(geometries[index])
fig, ax = plt.subplots(figsize=(15, 13), dpi=120)
ax.imshow(picture)
for part in old.geoms:
    xy = np.array([inverse * pair for pair in part.exterior.coords])
    ax.plot(xy[:, 0], xy[:, 1], color="orange", lw=1.5, label="Saved boundary")
plan_path = SOURCE / "krasnodar_trace_pixels.json"
if plan_path.exists():
    item = json.loads(plan_path.read_text(encoding="utf-8"))["parks"].get(args.park)
    if item and item["source_image"] == path.name:
        for part in item["parts"]:
            for ring in part:
                xy = np.array(ring + [ring[0]])
                ax.plot(xy[:, 0], xy[:, 1], color="cyan", lw=1.3, label="New trace")
        for line in item.get("shoreline_review", []):
            xy = np.array(line)
            ax.plot(xy[:, 0], xy[:, 1], color="magenta", lw=1.4)
if args.crop:
    left, top, right, bottom = args.crop
else:
    left, top, right, bottom = 0, 0, picture.shape[1], picture.shape[0]
ax.set_xlim(left, right)
ax.set_ylim(bottom, top)
step = 50 if max(right - left, bottom - top) < 1400 else 100
ax.set_xticks(np.arange((left // step) * step, right + 1, step))
ax.set_yticks(np.arange((top // step) * step, bottom + 1, step))
ax.grid(alpha=0.3)
ax.set_title(f"{args.park}: orange=saved; cyan=trace; magenta=shoreline check")
ax.set_xlabel("Source image column")
ax.set_ylabel("Source image row")
fig.tight_layout()
fig.savefig(SOURCE / f"{args.park}_{args.suffix}.png")
plt.close(fig)
