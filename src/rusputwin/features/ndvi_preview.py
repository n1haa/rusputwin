"""PNG этапа NDVI в сетке исходных пикселей."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from rusputwin.features.ndvi_inputs import ParkInputs

CHECK_THRESHOLDS = (0.2, 0.3, 0.4)
NDVI_LEVELS = (-1.0, -0.5, 0.0, 0.3, 0.6, 1.0)
NDVI_COLORS = np.array(
    [[22, 58, 112], [82, 158, 212], [245, 240, 218], [182, 217, 87], [54, 150, 76], [0, 83, 47]]
)


def _background(inside: NDArray[np.bool_]) -> NDArray[np.uint8]:
    pixels = np.zeros((*inside.shape, 4), dtype=np.uint8)
    pixels[inside] = (85, 85, 85, 255)
    return pixels


def color_rgb(park: ParkInputs) -> NDArray[np.uint8]:
    """Растянуть яркость на перцентилях 2–98 только для изображения."""
    pixels = _background(park.inside)
    rgb = np.stack([park.bands[name] for name in ("B04", "B03", "B02")], axis=-1)
    visible = park.inside & np.isfinite(rgb).all(axis=-1)
    if visible.any():
        for channel in range(3):
            values = rgb[visible, channel].astype(np.float64)
            low, high = np.percentile(values, [2, 98])
            if high > low:
                values = (values - low) / (high - low)
            pixels[visible, channel] = np.rint(255 * np.clip(values, 0, 1)).astype(np.uint8)
    return pixels


def _color_ndvi(ndvi: NDArray[np.float32], inside: NDArray[np.bool_]) -> NDArray[np.uint8]:
    pixels = _background(inside)
    valid = inside & np.isfinite(ndvi)
    for channel in range(3):
        colors = np.interp(ndvi[valid], NDVI_LEVELS, NDVI_COLORS[:, channel])
        pixels[valid, channel] = np.rint(colors).astype(np.uint8)
    return pixels


def color_mask(mask: NDArray[np.uint8], inside: NDArray[np.bool_]) -> NDArray[np.uint8]:
    """Показать зелень, остальную территорию, пропуски и фон."""
    pixels = _background(inside)
    pixels[inside & (mask == 0)] = (213, 213, 213, 255)
    pixels[inside & (mask == 1)] = (39, 131, 79, 255)
    return pixels


def _save_png(path: Path, pixels: NDArray[np.uint8], inside: NDArray[np.bool_]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)
    with Image.open(path) as saved:
        if saved.format != "PNG" or saved.mode != "RGBA" or saved.size != inside.shape[::-1]:
            raise ValueError(f"{path}: неожиданная сетка или формат сохранённого PNG")
        if not np.array_equal(np.asarray(saved.getchannel("A")), inside.astype(np.uint8) * 255):
            raise ValueError(f"{path}: прозрачность не соответствует контуру парка")


def export_images(
    folder: Path,
    park: ParkInputs,
    ndvi: NDArray[np.float32],
    mask: NDArray[np.uint8],
    *,
    include_rgb: bool = True,
) -> None:
    """Сохранить NDVI, маску и, при наличии каналов, RGB одинакового размера."""
    if include_rgb:
        _save_png(folder / "rgb.png", color_rgb(park), park.inside)
    _save_png(folder / "ndvi.png", _color_ndvi(ndvi, park.inside), park.inside)
    export_mask_png(folder / "mask.png", mask, park.inside)


def export_mask_png(path: Path, mask: NDArray[np.uint8], inside: NDArray[np.bool_]) -> None:
    """Сохранить PNG маски с общей палитрой и прозрачностью контура."""
    _save_png(path, color_mask(mask, inside), inside)


def export_comparison(folder: Path, park: ParkInputs, masks: list[NDArray[np.uint8]]) -> None:
    """Сохранить маски и панель для визуальной проверки по RGB."""
    panels = [color_rgb(park)]
    for threshold, mask in zip(CHECK_THRESHOLDS, masks, strict=True):
        pixels = color_mask(mask, park.inside)
        _save_png(folder / f"mask_{round(10 * threshold):02d}.png", pixels, park.inside)
        panels.append(pixels)
    height, width = park.grid.shape
    scale = min(8, 320 / max(width, height))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    cell_width = max(size[0], 160)
    gap, header = 12, 40
    canvas = Image.new("RGB", (4 * cell_width + 5 * gap, size[1] + header + gap), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=16)
    labels = ["RGB", *(f"NDVI > {threshold}" for threshold in CHECK_THRESHOLDS)]
    for index, (pixels, label) in enumerate(zip(panels, labels, strict=True)):
        left = gap + index * (cell_width + gap)
        draw.text(
            (left + cell_width // 2, header // 2), label, font=font, anchor="mm", fill="#183B30"
        )
        panel = Image.fromarray(pixels).resize(size, Image.Resampling.NEAREST)
        canvas.paste(panel, (left + (cell_width - size[0]) // 2, header), panel)
    canvas.save(folder / "comparison.png")
