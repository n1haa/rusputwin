"""Подготовить каналы этапа NDVI из экспорта QGIS или предобработки проекта."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from rasterio.windows import Window
from rasterio.windows import transform as window_transform

from rusputwin.analytics.statistics import is_synthetic, park_boundary_path
from rusputwin.data.storage import read_rows
from rusputwin.preprocessing.loader import Grid, Raster, load_image
from rusputwin.preprocessing.reflectance import convert_to_reflectance, resolve_calibration
from rusputwin.preprocessing.validation import SCENE_ID
from rusputwin.utils.config import BANDS


@dataclass(frozen=True)
class ParkInputs:
    grid: Grid
    bands: dict[str, NDArray[np.float32]]
    inside: NDArray[np.bool_]
    valid: NDArray[np.bool_]
    tags: dict[str, str]


def _read_calibration(path: Path) -> dict:
    """Прочитать радиометрию L2A, сопоставив индексы XML с именами каналов."""
    try:
        root = ET.parse(path).getroot()
        (quantification,) = root.findall(".//{*}BOA_QUANTIFICATION_VALUE")
        offsets = {}
        for item in root.findall(".//{*}BOA_ADD_OFFSET"):
            index = int(item.attrib["band_id"])
            if index in offsets:
                raise ValueError(f"повторное смещение band_id={index}")
            offsets[index] = float(item.text or "")
        indices = {}
        for item in root.findall(".//{*}Spectral_Information"):
            name = "B" + item.attrib["physicalBand"].removeprefix("B").zfill(2)
            index = int(item.attrib["bandId"])
            if name in indices or index in indices.values():
                raise ValueError(f"неоднозначный канал {name} с bandId={index}")
            indices[name] = index
        return {
            "spectral_representation": "dn",
            "quantification_value": float(quantification.text or ""),
            "boa_add_offset": {band: offsets[indices[band]] for band in BANDS},
        }
    except (ET.ParseError, KeyError, ValueError) as exc:
        raise ValueError(f"{path}: некорректная радиометрия Sentinel-2 L2A ({exc})") from exc


def _flat_calibration(root: Path, park_id: str, scenes: list[dict[str, str]]) -> dict:
    table = root / "data/radiometry.csv"
    overrides = [row for row in read_rows(table) if row.get("park_id") == park_id]
    if len(overrides) > 1:
        raise ValueError(f"{table}: ожидается одна строка на парк {park_id}")
    settings = overrides[0] if overrides else {}
    declared = (settings.get("stored_units") or "").strip().lower()
    before_mosaic = (settings.get("before_mosaic") or "").strip().lower() == "yes"
    units = {row["units"].lower() or declared for row in scenes}
    if len(units) != 1 or (declared and declared not in units):
        raise ValueError("Единицы каналов должны совпадать в data/scenes.csv и data/radiometry.csv")
    representation = units.pop()
    if representation == "reflectance":
        if len(scenes) > 1 and not before_mosaic:
            raise ValueError(f"{table}: для мозаики укажите before_mosaic=yes")
        return {"spectral_representation": "reflectance"}
    if representation != "dn" or before_mosaic:
        raise ValueError(f"{table} и data/scenes.csv: ожидались DN или reflectance")

    calibrations = []
    for row in scenes:
        if not row["path"] and not SCENE_ID.fullmatch(row["scene_id"]):
            raise ValueError(f"Недопустимый scene_id {row['scene_id']!r}")
        directory = Path(row["path"] or f"data/raw/{row['scene_id']}")
        if directory.is_absolute() or ".." in directory.parts:
            raise ValueError(f"Путь к сцене должен быть относительным внутри проекта: {directory}")
        calibrations.append(_read_calibration(root / directory / "MTD_MSIL2A.xml"))
    if any(item != calibrations[0] for item in calibrations[1:]):
        raise ValueError("У сцен разные коэффициенты DN. Пересчитайте каналы до сборки мозаики")
    return calibrations[0]


def _flat_bands(
    root: Path, folder: Path, park_id: str, scenes: list[dict[str, str]]
) -> tuple[dict[str, NDArray[np.float32]], Grid, dict[str, str]]:
    layers = {band: load_image(folder / f"{band}.tif") for band in ("B04", "B02", "B03", "B08")}
    reference = layers["B04"]
    metadata = _flat_calibration(root, park_id, scenes)
    units = metadata["spectral_representation"]
    bands = {}
    for name, raster in layers.items():
        path = folder / f"{name}.tif"
        if raster.grid != reference.grid:
            raise ValueError(f"{path}: сетка отличается от B04.tif")
        stored_units = raster.tags.get("STORED_UNITS", "").strip().lower()
        if stored_units and stored_units != units:
            raise ValueError(f"{path}: STORED_UNITS={stored_units}, ожидалось {units}")
        if units == "reflectance" and (raster.scale, raster.offset) != (1, 0):
            raise ValueError(f"{path}: к готовой отражательной способности задан scale/offset")
        try:
            calibration = resolve_calibration(name, raster, metadata)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        bands[name] = convert_to_reflectance(raster.data, calibration)
    return bands, reference.grid, reference.tags


def _aligned_bands(path: Path, grid: Grid) -> tuple[dict[str, NDArray[np.float32]], dict[str, str]]:
    source = load_image(path, multiband=True)
    col, row = (~source.grid.transform) * (grid.transform.c, grid.transform.f)
    window = Window(round(col), round(row), grid.width, grid.height)
    if (
        source.grid.crs != grid.crs
        or not window_transform(window, source.grid.transform).almost_equals(grid.transform, 1e-8)
        or window.col_off < 0
        or window.row_off < 0
        or window.col_off + grid.width > source.grid.width
        or window.row_off + grid.height > source.grid.height
    ):
        raise ValueError(f"{path}: контур парка не совпадает с окном на сетке B04")
    if source.descriptions != BANDS or source.dtype != "float32":
        raise ValueError(f"{path}: ожидался стек BOA float32 с каналами {', '.join(BANDS)}")
    rows, cols = window.toslices()
    return dict(zip(BANDS, source.data[:, rows, cols], strict=True)), source.tags


def _check_codes(path: Path, raster: Raster, allowed: tuple[int, ...]) -> None:
    data = raster.data[np.isfinite(raster.data)]
    if not np.isin(data, allowed).all():
        raise ValueError(f"{path}: допустимые коды {allowed}")


def load_park(
    root: Path,
    park_id: str,
    scenes: list[dict[str, str]],
    *,
    synthetic: bool = False,
) -> ParkInputs:
    """Проверить общую сетку, контур, радиометрию и пригодность пикселей."""
    if not scenes:
        raise ValueError(f"В data/scenes.csv отсутствует сцена для {park_id}")
    dates = {row["date"] for row in scenes}
    if len(dates) != 1:
        raise ValueError("У выбранных сцен разные даты съёмки")
    (date,) = dates
    boundary = park_boundary_path(root, park_id, scenes)
    park = load_image(boundary)
    scl_path = boundary.with_name("SCL.tif")
    scl = load_image(scl_path)
    if boundary.name == "park.tif":
        bands, grid, band_tags = _flat_bands(root, boundary.parent, park_id, scenes)
    else:
        aligned = boundary.parent / "aligned/reflectance.tif"
        grid = park.grid
        bands, band_tags = _aligned_bands(aligned, grid)
    if (
        not grid.crs.is_projected
        or grid.crs.linear_units_factor[1] != 1
        or not np.allclose(grid.resolution, 10, rtol=0, atol=1e-8)
    ):
        raise ValueError(f"{boundary.parent}: требуется метрическая сетка B04 10 × 10 м")
    for path, raster in ((boundary, park), (scl_path, scl)):
        if raster.grid != grid:
            raise ValueError(f"{path}: сетка отличается от B04")
    _check_codes(boundary, park, (0, 1))
    _check_codes(scl_path, scl, tuple(range(12)))
    inside = park.data == 1
    if not inside.any():
        raise ValueError(f"{boundary}: пустой контур")
    tags = {"park_id": park_id, "synthetic": str(synthetic).lower()}
    if date:
        tags["date"] = date
    if len(scenes) == 1:
        tags["scene_id"] = scenes[0]["scene_id"]
    for source_tags in (park.tags, scl.tags, band_tags):
        for key in ("park_id", "date", "scene_id"):
            if key in tags and key in source_tags and source_tags[key] != tags[key]:
                raise ValueError(f"{boundary.parent}: тег {key} отличается от реестра")
    source_synthetic = any(row["source"].lower() == "synthetic" for row in scenes)
    if synthetic != is_synthetic(park.tags) or (
        not synthetic and (source_synthetic or any(is_synthetic(t) for t in (scl.tags, band_tags)))
    ):
        raise ValueError(f"{boundary}: для тестового набора нужен --synthetic и тег контура")
    valid = inside & np.isin(scl.data, (4, 5, 6))
    valid &= np.isfinite(bands["B04"]) & np.isfinite(bands["B08"])
    return ParkInputs(grid, bands, inside, valid, tags)
