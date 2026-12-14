"""Проверки синтетического набора через команду запуска и Rasterio."""

import csv
import subprocess
import sys
from datetime import date
from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest
import rasterio

from rusputwin.analytics.vegetation import summarize_park

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/generate_analytics_samples.py"
# Форма растра, N, G, B, V, пропуски, доля зелени, покрытие, средний NDVI.
EXPECTED = {
    "ros_ostrovsky": ((12, 14), 120, 108, 12, 120, 0, 90, 100, 0.55125),
    "ros_revolution": ((12, 12), 100, 48, 52, 100, 0, 48, 100, 0.2415),
    "ros_druzhba": ((10, 12), 80, 12, 68, 80, 0, 15, 100, -0.001875),
    "kr_chistyakov": ((12, 12), 100, 60, 20, 80, 20, 75, 80, 0.440625),
    "kr_sun": ((10, 14), 96, 0, 96, 96, 0, 0, 100, -0.1125),
    "kr_krasnodar": ((14, 14), 144, 144, 0, 144, 0, 100, 100, 0.625),
}


def run_generator(root: Path) -> subprocess.CompletedProcess:
    """Выполнить команду в тестовой копии структуры проекта."""
    script = root / "scripts" / SCRIPT.name
    script.parent.mkdir(parents=True, exist_ok=True)
    copyfile(SCRIPT, script)
    return subprocess.run(
        [sys.executable, "-X", "utf8", str(script)], cwd=root, capture_output=True, encoding="utf-8"
    )


@pytest.fixture(scope="module")
def sample_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("analytics")
    result = run_generator(root)
    assert result.returncode == 0, result.stderr
    return root / "data/samples/analytics"


def test_catalogs(sample_root):
    with (sample_root / "data/parks.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        parks = list(reader)
        assert reader.fieldnames == ["id", "city", "name"]
    with (sample_root / "data/scenes.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        scenes = list(reader)
        assert reader.fieldnames == [
            "park_id",
            "scene_id",
            "date",
            "tile",
            "path",
            "units",
            "source",
        ]

    assert len(parks) == len(scenes) == 6
    assert {row["id"] for row in parks} == {row["park_id"] for row in scenes} == EXPECTED.keys()
    assert len({row["scene_id"] for row in scenes}) == 6
    for park, scene in zip(parks, scenes, strict=True):
        park_id = park["id"]
        assert park_id == scene["park_id"]
        assert park["city"] == ("Ростов-на-Дону" if park_id.startswith("ros_") else "Краснодар")
        assert park["name"]
        assert date(2026, 6, 1) <= date.fromisoformat(scene["date"]) <= date(2026, 8, 31)
        assert scene["tile"] and scene["units"] and scene["source"] == "Синтетические данные"
        assert scene["path"] == f"data/processed/{park_id}"
        assert (sample_root / scene["path"] / "park.tif").is_file()
    assert len(list(sample_root.rglob("*.tif"))) == 18


@pytest.mark.parametrize("park_id", EXPECTED)
def test_rasters_and_expected_statistics(sample_root, park_id):
    shape, n, g, b, v, missing, green_pct, coverage_pct, mean_ndvi = EXPECTED[park_id]
    results = sample_root / "results" / park_id
    with (
        rasterio.open(sample_root / "data/processed" / park_id / "park.tif") as park_file,
        rasterio.open(results / "mask.tif") as mask_file,
        rasterio.open(results / "ndvi.tif") as ndvi_file,
    ):
        for layer in (park_file, mask_file, ndvi_file):
            assert layer.driver == "GTiff" and layer.count == 1
            assert layer.shape == shape
            assert layer.crs.to_epsg() == 32637 and layer.crs.linear_units == "metre"
            assert layer.transform == park_file.transform
            assert layer.res == (10, 10)
            assert layer.tags()["synthetic"] == "true"
            assert layer.tags()["park_id"] == park_id
        assert park_file.dtypes == mask_file.dtypes == ("uint8",)
        assert ndvi_file.dtypes == ("float32",)
        assert park_file.nodata is None and mask_file.nodata == 255 and ndvi_file.nodata == -9999
        area_per_pixel = abs(park_file.transform.determinant) / 10_000
        assert area_per_pixel == 0.01
        park, mask, ndvi = (layer.read(1) for layer in (park_file, mask_file, ndvi_file))
        assert mask_file.read(1, masked=True).count() == ndvi_file.read(1, masked=True).count() == v

    assert set(np.unique(park)) == {0, 1}
    assert set(np.unique(mask)) <= {0, 1, 255}
    inside = park == 1
    green = inside & (mask == 1)
    other = inside & (mask == 0)
    valid = green | other
    assert (mask[~inside] == 255).all()
    np.testing.assert_array_equal(ndvi != -9999, valid)
    assert ((ndvi[valid] >= -1) & (ndvi[valid] <= 1)).all()
    threshold = np.float32(0.3)
    np.testing.assert_array_equal(mask[valid], ndvi[valid] > threshold)
    if b:
        assert (ndvi[valid] == threshold).any()
    actual_counts = [
        np.count_nonzero(part) for part in (inside, green, other, valid, inside & ~valid)
    ]
    assert actual_counts == [n, g, b, v, missing]
    assert sum(count * area_per_pixel for count in (g, b, missing)) == pytest.approx(n / 100)
    assert 100 * actual_counts[1] / actual_counts[3] == green_pct
    assert 100 * actual_counts[3] / actual_counts[0] == coverage_pct
    assert ndvi[valid].mean(dtype=np.float64) == pytest.approx(mean_ndvi, abs=1e-8)


@pytest.mark.parametrize("park_id", EXPECTED)
def test_summarize_park_matches_reference(sample_root, park_id):
    shape, n, g, b, v, missing, green_pct, coverage_pct, mean_ndvi = EXPECTED[park_id]
    with (sample_root / "data/parks.csv").open(encoding="utf-8", newline="") as handle:
        park = next(row for row in csv.DictReader(handle) if row["id"] == park_id)
    with (sample_root / "data/scenes.csv").open(encoding="utf-8", newline="") as handle:
        scene = next(row for row in csv.DictReader(handle) if row["park_id"] == park_id)
    results = sample_root / "results" / park_id
    summary = summarize_park(
        sample_root / scene["path"] / "park.tif",
        results / "mask.tif",
        results / "ndvi.tif",
        park_id=park_id,
        park_name=park["name"],
        city=park["city"],
        date=scene["date"],
    )
    assert (summary.n, summary.g, summary.b, summary.v, summary.m) == (n, g, b, v, missing)
    assert summary.pixel_area_m2 == 100
    # У контура генератора отступ в одну ячейку с каждой стороны растра.
    width_m, height_m = (10 * (size - 2) for size in shape)
    assert summary.area_ha == width_m * height_m / 10_000 == n / 100
    assert (summary.green_ha, summary.other_ha, summary.missing_ha) == (
        g / 100,
        b / 100,
        missing / 100,
    )
    assert (summary.green_pct, summary.coverage_pct) == (green_pct, coverage_pct)
    assert summary.mean_ndvi == pytest.approx(mean_ndvi, abs=1e-8)


def test_repeatable_generation(sample_root, tmp_path):
    result = run_generator(tmp_path)
    assert result.returncode == 0, result.stderr
    fresh_root = tmp_path / "data/samples/analytics"
    expected = {
        path.relative_to(sample_root): path.read_bytes()
        for path in sample_root.rglob("*")
        if path.is_file()
    }
    actual = {
        path.relative_to(fresh_root): path.read_bytes()
        for path in fresh_root.rglob("*")
        if path.is_file()
    }
    assert actual == expected
    result = run_generator(tmp_path)
    assert result.returncode == 0, result.stderr
    assert "совпал" in result.stdout


def test_existing_file_is_preserved(tmp_path):
    existing = tmp_path / "data/samples/analytics/data/parks.csv"
    existing.parent.mkdir(parents=True)
    existing.write_text("Пользовательские данные\n", encoding="utf-8")
    result = run_generator(tmp_path)
    assert result.returncode == 1
    assert "Существующий набор отличается" in result.stderr
    assert existing.read_text(encoding="utf-8") == "Пользовательские данные\n"
    assert set(existing.parent.iterdir()) == {existing}
