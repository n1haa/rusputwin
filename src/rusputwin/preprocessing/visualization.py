"""PNG для проверки обрезки, масок качества и NDVI."""

from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from numpy.typing import NDArray
from shapely import MultiPolygon, Polygon

from rusputwin.data.storage import atomic_path

from .loader import Grid

BACKGROUND = "#171f24"
CLOUD_COLORS = ("#1e2b34", "#f7cd68", "#a893d5")
VALID_COLORS = ("#1e2b34", "#364650", "#53cead")


def _figure(*, panel: bool = False) -> Figure:
    figure = Figure(figsize=(13.2, 8.6) if panel else (6.2, 5.3), layout="constrained")
    figure.set_facecolor(BACKGROUND)
    return figure


def _write(figure: Figure, path: Path) -> Path:
    with atomic_path(path) as temporary:
        figure.savefig(temporary, format="png", dpi=140)
    return path


def _plot_rgb(
    ax: Axes,
    rgb: NDArray,
    grid: Grid,
    title: str,
    bounds: tuple[float, float],
    geometry: Polygon | MultiPolygon | None = None,
) -> None:
    low, high = bounds
    colors = np.clip((np.moveaxis(rgb, 0, -1) - low) / (high - low), 0, 1)
    colors = np.power(colors, 1 / 2.2)
    alpha = np.isfinite(colors).all(axis=-1)
    rgba = np.dstack((np.nan_to_num(colors, nan=0.0), alpha))
    west, south, east, north = grid.footprint.bounds
    ax.imshow(rgba, extent=(west, east, south, north), interpolation="nearest")
    if geometry is not None:
        polygons = (geometry,) if isinstance(geometry, Polygon) else geometry.geoms
        for polygon in polygons:
            for ring in (polygon.exterior, *polygon.interiors):
                ax.plot(*ring.xy, color="#fbea9d", linewidth=1.5)
    _style(ax, title)


def _rgb_bounds(rgb: NDArray) -> tuple[float, float]:
    finite = rgb[np.isfinite(rgb)]
    if not finite.size:
        return 0.0, 1.0
    low, high = np.percentile(finite, [2, 98])
    return float(low), float(high if high > low else low + 1)


def _style(ax: Axes, title: str) -> None:
    ax.set_facecolor(BACKGROUND)
    ax.set_title(title, fontsize=11, loc="left", color="#eff4f1", fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _plot_ndvi(ax: Axes, ndvi: NDArray) -> None:
    cmap = colormaps["BrBG"].with_extremes(bad=BACKGROUND)
    image = ax.imshow(ndvi, cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
    colorbar = ax.figure.colorbar(
        image,
        ax=ax,
        orientation="horizontal",
        fraction=0.07,
        pad=0.03,
        ticks=[-1, -0.5, 0, 0.5, 1],
    )
    colorbar.ax.tick_params(colors="#dbe4e0", labelsize=8, length=2)
    colorbar.set_label("NDVI · тёмный фон — нет данных", color="#dbe4e0", fontsize=8)
    colorbar.outline.set_visible(False)
    _style(ax, "Индекс растительности NDVI")


def _plot_mask(ax: Axes, mask: NDArray, title: str, labels: Mapping[str, str]) -> None:
    ax.imshow(
        mask,
        cmap=ListedColormap(list(labels)),
        vmin=0,
        vmax=len(labels) - 1,
        interpolation="nearest",
    )
    ax.legend(
        handles=[Patch(color=color, label=label) for color, label in labels.items()],
        loc="upper center",
        bbox_to_anchor=(0.5, 0),
        ncols=len(labels),
        frameon=False,
        labelcolor="#dbe4e0",
        fontsize=8,
        handlelength=1,
        columnspacing=0.9,
    )
    _style(ax, title)


def _single(path: Path, label: str, draw: Callable[[Axes], None]) -> Path:
    figure = _figure()
    figure.suptitle(label, color="#dbe4e0", fontsize=11, x=0.05, ha="left")
    draw(figure.subplots())
    return _write(figure, path)


def create_rgb_preview(
    path: Path,
    rgb: NDArray,
    grid: Grid,
    label: str,
    *,
    title: str = "RGB в естественных цветах",
    geometry: Polygon | MultiPolygon | None = None,
) -> Path:
    """Сохранить RGB-превью с процентильной растяжкой и гамма-коррекцией."""
    bounds = _rgb_bounds(rgb)
    return _single(path, label, lambda ax: _plot_rgb(ax, rgb, grid, title, bounds, geometry))


def create_ndvi_preview(path: Path, ndvi: NDArray, label: str) -> Path:
    """Сохранить PNG индекса с цветовой шкалой и цветом для пропусков."""
    return _single(path, label, lambda ax: _plot_ndvi(ax, ndvi))


def create_mask_preview(
    path: Path,
    mask: NDArray,
    label: str,
    title: str,
    labels: Mapping[str, str],
) -> Path:
    """Сохранить PNG маски с дискретной легендой."""
    return _single(path, label, lambda ax: _plot_mask(ax, mask, title, labels))


def create_processing_report(
    directory: Path,
    *,
    rgb: NDArray,
    grid: Grid,
    geometry: Polygon | MultiPolygon,
    cropped_rgb: NDArray,
    cropped_grid: Grid,
    ndvi: NDArray,
    park: NDArray[np.bool_],
    masks: Mapping[str, NDArray[np.bool_]],
    label: str,
    subtitle: str,
) -> list[Path]:
    """Сохранить шесть этапов проверки и общую панель."""
    cloud = np.where(masks["cloud_mask"], 1, np.where(masks["cloud_shadow_mask"], 2, 0))
    valid = np.where(park, np.where(masks["valid_mask"], 2, 1), 0)
    cloud_labels = dict(zip(CLOUD_COLORS, ("Остальное", "Облака", "Тени"), strict=True))
    valid_labels = dict(zip(VALID_COLORS, ("Вне парка", "Исключено", "Пригодно"), strict=True))
    paths = [
        create_rgb_preview(
            directory / "rgb.png", rgb, grid, label, title="Исходная RGB-композиция"
        ),
        create_rgb_preview(
            directory / "boundary.png", rgb, grid, label, title="Граница парка", geometry=geometry
        ),
        create_rgb_preview(
            directory / "cropped.png", cropped_rgb, cropped_grid, label, title="Окно парка"
        ),
        create_mask_preview(
            directory / "cloud_mask.png", cloud, label, "Облака и тени", cloud_labels
        ),
        create_mask_preview(
            directory / "valid_mask.png", valid, label, "Маска пригодности", valid_labels
        ),
        create_ndvi_preview(directory / "ndvi.png", ndvi, label),
    ]
    figure = _figure(panel=True)
    figure.set_layout_engine("constrained", h_pad=0.12, w_pad=0.14)
    figure.suptitle(
        f"{label}\n{subtitle}",
        color="#eff4f1",
        fontsize=15,
        x=0.025,
        ha="left",
        fontweight="bold",
        linespacing=1.65,
    )
    axes = figure.subplots(2, 3)
    bounds = _rgb_bounds(rgb)
    _plot_rgb(axes[0, 0], rgb, grid, "Исходная RGB-композиция", bounds)
    _plot_rgb(axes[0, 1], rgb, grid, "Граница парка", bounds, geometry)
    _plot_rgb(axes[0, 2], cropped_rgb, cropped_grid, "Окно парка", bounds)
    _plot_mask(axes[1, 0], cloud, "Облака и тени", cloud_labels)
    _plot_mask(axes[1, 1], valid, "Маска пригодности", valid_labels)
    _plot_ndvi(axes[1, 2], ndvi)
    paths.append(_write(figure, directory / "comparison.png"))
    return paths
