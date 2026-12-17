"""Build auditable visual annotation drafts for the six local parks.

Selections in configs/annotations/<id>_visual_selections.json are selected by
visual inspection of RGB, not generated from NDVI or SCL classes. SCL-derived
validity only excludes unsuitable pixels. Drafts require human review.
Existing drafts and human label files are never overwritten.
"""

import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from shutil import copyfile

import numpy as np
import rasterio
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from rasterio.features import shapes
from rasterio.warp import transform_geom

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rusputwin.data.storage import save_json, write_rows  # noqa: E402
from rusputwin.preprocessing.loader import Grid  # noqa: E402
from rusputwin.preprocessing.raster_io import save_processed_image  # noqa: E402


def build_draft(valid, selections):
    """Apply exclusive-end pixel rectangles, retaining 255 outside valid pixels."""
    if valid.ndim != 2 or not np.isin(valid, (0, 1)).all():
        raise ValueError("Expected a binary two-dimensional validity mask")
    labels = np.full(valid.shape, 255, dtype=np.uint8)
    for selection in selections:
        label = selection["label"]
        if type(label) is not int or label not in (0, 1):
            raise ValueError("Visual label must be 0 or 1")
        r0, r1, c0, c1 = selection["window"]
        if not all(type(v) is int for v in (r0, r1, c0, c1)):
            raise ValueError("Pixel indices must be integers")
        if not (0 <= r0 < r1 <= valid.shape[0] and 0 <= c0 < c1 <= valid.shape[1]):
            raise ValueError("Visual selection is outside the raster")
        target = labels[r0:r1, c0:c1]
        eligible = valid[r0:r1, c0:c1].astype(bool)
        if np.any(eligible & (target != 255) & (target != label)):
            raise ValueError("Contradictory visual labels overlap")
        target[eligible] = label
    return labels


def save_draft(path, labels, grid, tags):
    if path.exists():
        raise FileExistsError(f"Preserving existing draft: {path}")
    save_processed_image(path, labels, grid, ("visual_label_draft",), nodata=255, tags=tags)


def make_preview(path, rgb, labels, pid, counts):
    data = np.moveaxis(rgb, 0, -1)
    low, high = np.percentile(data[np.isfinite(data)], [2, 98])
    colors = np.clip((data - low) / max(high - low, 1e-6), 0, 1) ** (1 / 2.2)
    rgba = np.dstack((np.nan_to_num(colors), np.isfinite(data).all(axis=2)))
    overlay = np.zeros((*labels.shape, 4))
    overlay[labels == 0] = (1, 0.18, 0.65, 0.8)
    overlay[labels == 1] = (0, 0.9, 1, 0.8)
    fig = Figure(
        figsize=(14, max(5, 6 * labels.shape[0] / labels.shape[1] + 1.5)), layout="constrained"
    )
    axes = fig.subplots(1, 2)
    for ax in axes:
        ax.set_facecolor("#282828")
        ax.imshow(rgba, interpolation="nearest")
        ax.set_xlabel("col (с нуля)")
        ax.set_ylabel("row (с нуля)")
    axes[0].set_title("Исходный RGB, 10 м")
    axes[1].imshow(overlay, interpolation="nearest")
    axes[1].set_title("Черновые визуальные метки")
    axes[1].legend(
        handles=[
            Patch(color="#ff2ea6", label=f"0: без растительности ({counts[0]})"),
            Patch(color="#00e6ff", label=f"1: растительность ({counts[1]})"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.25),
        frameon=False,
    )
    fig.suptitle(
        f"{pid} · 24.08.2026 · требуется проверка человеком\n"
        "Без цветной отметки: 255 — не размечено; это не класс 0",
        fontsize=12,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)


def prepare(selection_path):
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    pid, scene_id = selection["park_id"], selection["scene_id"]
    processed = ROOT / "data/processed" / pid / scene_id
    meta = json.loads((processed / f"{pid}_metadata.json").read_text(encoding="utf-8"))
    rgb_path = ROOT / meta["files"]["rgb"]["path"]
    if hashlib.sha256(rgb_path.read_bytes()).hexdigest() != selection["source_rgb_sha256"]:
        raise ValueError(f"{pid}: the RGB image changed since visual annotation")
    with rasterio.open(ROOT / meta["files"]["valid_mask"]["path"]) as source:
        valid = source.read(1)
        grid = Grid(source.crs, source.transform, source.width, source.height)
    with rasterio.open(rgb_path) as source:
        if (source.crs, source.transform, source.shape) != (grid.crs, grid.transform, grid.shape):
            raise ValueError("RGB and validity grids differ")
        rgb = source.read()
    labels = build_draft(valid, selection["selections"])
    directory = ROOT / "data/annotations" / pid / scene_id
    draft = directory / f"{pid}_labels_draft.tif"
    tags = {
        "park_id": pid,
        "scene_id": scene_id,
        "date": meta["date"],
        "label_source": "assistant_visual_rgb",
        "review_status": "pending_human_review",
    }
    save_draft(draft, labels, grid, tags)
    template = directory / f"{pid}_label_template.tif"
    if not template.exists():
        save_processed_image(
            template,
            np.full(grid.shape, 255, dtype=np.uint8),
            grid,
            ("label",),
            nodata=255,
            tags=tags,
        )
    for name in ("rgb", "park_mask", "valid_mask"):
        copyfile(ROOT / meta["files"][name]["path"], directory / f"{pid}_{name}.tif")
    copyfile(ROOT / meta["source_files"]["boundary"]["path"], directory / f"{pid}_boundary.geojson")
    copyfile(selection_path, directory / selection_path.name)
    counts = {label: int(np.count_nonzero(labels == label)) for label in (0, 1)}
    rr, cc = np.where(labels != 255)
    fields = ("park_id", "scene_id", "row", "col", "label", "label_source", "review_status")
    write_rows(
        directory / f"{pid}_draft_pixels.csv",
        fields,
        [
            {
                **{k: tags[k] for k in ("park_id", "scene_id", "label_source", "review_status")},
                "row": int(r),
                "col": int(c),
                "label": int(labels[r, c]),
            }
            for r, c in zip(rr, cc, strict=True)
        ],
    )
    features = []
    for geometry, label in shapes(labels, mask=labels != 255, transform=grid.transform):
        features.append(
            {
                "type": "Feature",
                "geometry": transform_geom(grid.crs, "EPSG:4326", geometry),
                "properties": {**tags, "label": int(label)},
            }
        )
    save_json(
        directory / f"{pid}_draft_regions.geojson",
        {"type": "FeatureCollection", "features": features},
    )
    preview = ROOT / "results/figures/annotation" / pid / f"{pid}_draft_review.png"
    make_preview(preview, rgb, labels, pid, counts)
    summary = {
        **tags,
        "created_at": datetime.now(UTC).isoformat(),
        "human_verified": False,
        "annotation_complete": False,
        "reference_resolution_m": 10,
        "reference_source": "same-date Sentinel-2 RGB; no independent high-resolution reference",
        "selection_method": "visual inspection of RGB only; valid_mask excludes unsuitable pixels",
        "sampling": "selected clear patches; not representative random sampling",
        "class_codes": {"0": "non_vegetation", "1": "vegetation", "255": "unlabelled_or_invalid"},
        "counts": {
            "non_vegetation": counts[0],
            "vegetation": counts[1],
            "labelled": counts[0] + counts[1],
            "valid": int(valid.sum()),
            "unlabelled_valid": int(valid.sum()) - counts[0] - counts[1],
        },
        "labelled_percent_of_valid": 100 * (counts[0] + counts[1]) / int(valid.sum()),
        "source_rgb_sha256": selection["source_rgb_sha256"],
        "source_valid_mask_sha256": hashlib.sha256(
            (directory / f"{pid}_valid_mask.tif").read_bytes()
        ).hexdigest(),
        "draft_sha256": hashlib.sha256(draft.read_bytes()).hexdigest(),
        "grid": {
            "crs": grid.crs.to_string(),
            "transform": list(grid.transform)[:6],
            "width": grid.width,
            "height": grid.height,
        },
        "review_preview": preview.relative_to(ROOT).as_posix(),
        "not_for_final_model_evaluation": True,
    }
    save_json(directory / f"{pid}_annotation_metadata.json", summary)
    print(json.dumps({"park_id": pid, **summary["counts"]}))


if __name__ == "__main__":
    for path in sorted((ROOT / "configs/annotations").glob("*_visual_selections.json")):
        prepare(path)
