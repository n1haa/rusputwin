"""Интеграция растрового этапа NDVI с PNG и статистикой."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.crs import CRS
from rasterio.transform import from_origin

from rusputwin.analytics.statistics import summarize_parks
from rusputwin.features.ndvi import classify_ndvi
from rusputwin.preprocessing.loader import Grid
from rusputwin.preprocessing.raster_io import save_processed_image
from rusputwin.utils.config import BANDS

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/process.py"
CRS_UTM = CRS.from_epsg(32637)
GRID = Grid(CRS_UTM, from_origin(500_000, 5_200_000, 10, 10), 5, 2)
RED = np.array([[0.2, 0.25, 0, 0.4375, 0.2], [-0.1, 0.2, 0.3, 0.2, 0.3]], dtype="float32")
NIR = np.array([[0.6, 0.25, 0, 0.8125, 0.6], [0.4, 0.6, 0.1, 0.6, np.nan]], dtype="float32")
SCL = np.array([[4, 5, 4, 4, 9], [4, 4, 6, 6, 4]], dtype="uint8")
PARK = np.array([[1, 1, 1, 1, 1], [1, 0, 1, 1, 1]], dtype="uint8")
EXPECTED_MASK = [[1, 0, 255, 0, 255], [255, 255, 0, 1, 255]]


def _catalog(root: Path, park_ids: list[str], units: str = "reflectance") -> None:
    data = root / "data"
    data.mkdir()
    (data / "parks.csv").write_text(
        "id,city,name\n" + "".join(f"{park_id},Город,Парк {park_id}\n" for park_id in park_ids),
        encoding="utf-8",
    )
    (data / "scenes.csv").write_text(
        "park_id,scene_id,date,units\n"
        + "".join(f"{park_id},S2,2026-07-18,{units}\n" for park_id in park_ids),
        encoding="utf-8",
    )


def _band(folder: Path, name: str, values: np.ndarray, *, grid: Grid = GRID, nodata=None) -> None:
    save_processed_image(folder / f"{name}.tif", values, grid, (name,), nodata=nodata)


def _spectral() -> dict[str, np.ndarray]:
    blue = RED.copy()
    blue[0, 0] = np.nan
    return {"B02": blue, "B03": RED, "B04": RED, "B08": NIR}


def _run(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-X", "utf8", str(SCRIPT), "--root", str(root), *args],
        capture_output=True,
        encoding="utf-8",
    )


def test_six_parks_pipeline_with_nested_inputs_and_rollback(tmp_path):
    park_ids = [f"park_{index}" for index in range(6)]
    _catalog(tmp_path, park_ids)
    for park_id in park_ids[:-1]:
        folder = tmp_path / "data/processed" / park_id
        for name, values in _spectral().items():
            _band(folder, name, values, nodata=np.nan)
        _band(folder, "park", PARK)
        _band(folder, "SCL", SCL, nodata=0)

    folder = tmp_path / "data/processed" / park_ids[-1] / "S2"
    _band(folder, "park_mask", PARK)
    _band(folder, "SCL", SCL, nodata=0)
    aligned_grid = Grid(CRS_UTM, from_origin(499_990, 5_200_020, 10, 10), 7, 5)
    cube = np.stack([np.pad(layer, ((2, 1), (1, 1))) for layer in _spectral().values()])
    save_processed_image(folder / "aligned/reflectance.tif", cube, aligned_grid, BANDS)

    preflight = _run(tmp_path, "--check-inputs")
    assert preflight.returncode == 0, preflight.stderr
    assert not (tmp_path / "results").exists()
    finished = _run(tmp_path)
    assert finished.returncode == 0, finished.stderr
    assert finished.stdout.count("NDVI вне диапазона: 1") == 6
    output = tmp_path / "frontend/data/parks.json"
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert [row["id"] for row in payload] == park_ids
    assert all(row["threshold"] == 0.3 and row["green_pct"] == 40 for row in payload)
    assert len(summarize_parks(tmp_path, expected_count=6)) == 6

    for park_id in park_ids:
        results = tmp_path / "results" / park_id
        with rasterio.open(results / "ndvi.tif") as ndvi:
            assert ndvi.nodata == -9999 and ndvi.dtypes == ("float32",)
            assert ndvi.crs == GRID.crs and ndvi.transform == GRID.transform
            pixels = ndvi.read(1, masked=True)
            assert pixels.count() == 5
            assert pixels[0, 0] == 0.5 and pixels[0, 1] == 0 and pixels[0, 3] == np.float32(0.3)
        with rasterio.open(results / "mask.tif") as mask:
            np.testing.assert_array_equal(mask.read(1), EXPECTED_MASK)
            assert mask.nodata == 255 and mask.tags()["threshold"] == "0.3"
        images = tmp_path / "frontend/images" / park_id
        for name in ("rgb", "ndvi", "mask"):
            with Image.open(images / f"{name}.png") as image:
                assert image.size == (5, 2)
                np.testing.assert_array_equal(np.asarray(image)[..., 3], PARK * 255)
                if name == "mask":
                    assert image.getpixel((0, 0)) == (39, 131, 79, 255)
                    assert image.getpixel((1, 0)) == (213, 213, 213, 255)
                    assert image.getpixel((2, 0)) == (85, 85, 85, 255)

    primary = tmp_path / "results" / park_ids[0] / "mask.tif"
    previous = (output.read_bytes(), primary.read_bytes())
    compared = _run(tmp_path, "--compare-thresholds")
    assert compared.returncode == 0, compared.stderr
    with (tmp_path / "results/threshold_check/thresholds.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 18
    assert [int(row["green_pixels"]) for row in rows[:3]] == [3, 2, 2]
    invalid_grid = Grid(CRS_UTM, from_origin(500_010, 5_200_000, 10, 10), 5, 2)
    _band(folder, "SCL", SCL, grid=invalid_grid, nodata=0)
    failed = _run(tmp_path, "--threshold", "0.4")
    assert failed.returncode == 1
    assert park_ids[-1] in failed.stderr and "SCL.tif" in failed.stderr
    assert (output.read_bytes(), primary.read_bytes()) == previous


def test_native_dn_conversion_masks_zero_and_exposes_threshold_api(tmp_path):
    _catalog(tmp_path, ["a"], units="dn")
    raw = tmp_path / "data/raw/S2"
    raw.mkdir(parents=True)
    spectral = "".join(
        f'<Spectral_Information physicalBand="{band}" bandId="{index}"/>'
        f'<BOA_ADD_OFFSET band_id="{index}">{-1000 - 100 * index}</BOA_ADD_OFFSET>'
        for index, band in enumerate(BANDS)
    )
    (raw / "MTD_MSIL2A.xml").write_text(
        f"<root><BOA_QUANTIFICATION_VALUE>10000</BOA_QUANTIFICATION_VALUE>{spectral}</root>",
        encoding="utf-8",
    )
    folder = tmp_path / "data/processed/a"
    for index, (band, values) in enumerate(_spectral().items()):
        dn = np.where(np.isfinite(values), np.rint(values * 10000) + 1000 + 100 * index, 0)
        _band(folder, band, dn.astype("uint16"))
    _band(folder, "park", PARK)
    _band(folder, "SCL", SCL, nodata=0)
    completed = _run(tmp_path, "--park", "a")
    assert completed.returncode == 0, completed.stderr
    results = tmp_path / "results/a"
    with rasterio.open(results / "park.tif") as boundary:
        np.testing.assert_array_equal(boundary.read(1), PARK)
    with rasterio.open(results / "mask.tif") as mask:
        np.testing.assert_array_equal(mask.read(1), EXPECTED_MASK)
    classify_ndvi(results / "ndvi.tif", results / "higher.tif", threshold=0.5)
    with rasterio.open(results / "higher.tif") as mask:
        assert mask.read(1)[0].tolist() == [0, 0, 255, 0, 255]
        assert mask.tags()["threshold"] == "0.5"
