"""Проверки пакетного экспорта, изоляции деморежима и атомарной записи."""

import json
import subprocess
import sys
from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine

from rusputwin.analytics.export import export_parks_json, validate_parks_json
from rusputwin.analytics.statistics import read_park_scenes, read_parks, summarize_parks

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_cli_separates_demo_from_real_and_is_repeatable(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("run_analytics.py", "generate_analytics_samples.py"):
        copyfile(SCRIPTS / name, scripts / name)

    command = [sys.executable, "-X", "utf8", str(scripts / "run_analytics.py")]
    real = tmp_path / "frontend/data/parks.json"
    real.parent.mkdir(parents=True)
    real.write_text('[{"previous": true}]\n', encoding="utf-8")
    previous = real.read_bytes()

    first = subprocess.run([*command, "--demo"], capture_output=True, encoding="utf-8")
    assert first.returncode == 0, first.stderr
    assert "синтетические данные" in first.stdout
    assert "Парков: 6" in first.stdout
    demo = real.with_name("parks.demo.json")
    original = demo.read_bytes()
    results = json.loads(original)
    catalog = tmp_path / "data/samples/analytics/data/parks.csv"
    validate_parks_json(results, catalog)
    assert {row["threshold"] for row in results} == {0.3}
    assert "Ростов-на-Дону" in original.decode("utf-8")

    subprocess.run([*command, "--demo"], capture_output=True, check=True)
    assert demo.read_bytes() == original
    failed = subprocess.run(command, capture_output=True, encoding="utf-8")
    assert failed.returncode == 1
    assert "реальный режим" in failed.stderr
    assert "data/parks.csv" in failed.stderr.replace("\\", "/")
    assert real.read_bytes() == previous


@pytest.fixture
def park_root(tmp_path):
    parks = tmp_path / "data/parks.csv"
    parks.parent.mkdir()
    parks.write_text("id,city,name\na,Город,Парк\n", encoding="utf-8")
    (parks.parent / "scenes.csv").write_text(
        "park_id,scene_id,date\na,scene,2026-07-15\n", encoding="utf-8"
    )
    boundary = tmp_path / "data/processed/a/park.tif"
    results = tmp_path / "results/a"
    boundary.parent.mkdir(parents=True)
    results.mkdir(parents=True)
    for path, values, nodata in (
        (boundary, np.array([[1, 1]], dtype="uint8"), None),
        (results / "mask.tif", np.array([[255, 255]], dtype="uint8"), 255),
        (results / "ndvi.tif", np.array([[-9999, -9999]], dtype="float32"), -9999),
    ):
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=2,
            height=1,
            count=1,
            dtype=values.dtype,
            nodata=nodata,
            crs="EPSG:32637",
            transform=Affine(10, 0, 500_000, 0, -10, 5_300_000),
        ) as target:
            target.write(values, 1)
            if path.name == "mask.tif":
                target.update_tags(threshold="0.4")
    return tmp_path


def test_project_catalog_uses_selected_scene_and_source_path(park_root):
    catalog = park_root / "data/scenes.csv"
    catalog.write_text(
        "park_id,scene_id,date,status,units,data_path\n"
        "a,excluded_scene,2026-07-14,excluded,unknown,\n"
        "a,chosen_scene,2026-07-15,selected,DN,data/raw/chosen_scene\n",
        encoding="utf-8",
    )
    parks = read_parks(park_root / "data/parks.csv")
    (scene,) = read_park_scenes(catalog, parks)["a"]
    assert scene["scene_id"] == "chosen_scene"
    assert scene["path"] == "data/raw/chosen_scene"
    assert summarize_parks(park_root)[0].summary.date == "2026-07-15"


def test_zero_coverage_and_rejected_partial_export(park_root):
    output = park_root / "parks.json"
    catalog = park_root / "data/parks.csv"
    results = summarize_parks(park_root)
    export_parks_json(results, catalog, output)
    original = output.read_bytes()
    rows = json.loads(original)
    assert rows == [
        {
            "id": "a",
            "city": "Город",
            "name": "Парк",
            "date": "2026-07-15",
            "threshold": 0.4,
            "area_ha": 0.02,
            "green_ha": None,
            "other_ha": None,
            "missing_ha": 0.02,
            "green_pct": None,
            "mean_ndvi": None,
            "coverage_pct": 0.0,
        }
    ]
    for changes in (
        {"date": "2026-7-15"},
        {"threshold": float("inf")},
        {"area_ha": float("nan")},
        {"missing_ha": -1},
        {"missing_ha": 0.01},
        {"coverage_pct": 101},
        {"green_pct": 0},
        {"mean_ndvi": 1.1},
        {"city": "Другой город"},
        {"extra": 1},
    ):
        with pytest.raises(ValueError):
            validate_parks_json([rows[0] | changes], catalog)
    with pytest.raises(ValueError, match="Повторяющийся id"):
        validate_parks_json(rows * 2, catalog)
    with pytest.raises(ValueError, match="отсутствуют парки"):
        export_parks_json([], catalog, output)
    assert output.read_bytes() == original


def test_rejects_mask_that_disagrees_with_declared_threshold(park_root):
    with rasterio.open(park_root / "results/a/ndvi.tif", "r+") as target:
        target.write(np.array([[0.4, 0.5]], dtype="float32"), 1)
    with rasterio.open(park_root / "results/a/mask.tif", "r+") as target:
        target.write(np.array([[0, 0]], dtype="uint8"), 1)
    with pytest.raises(ValueError, match="классы не соответствуют порогу NDVI"):
        summarize_parks(park_root)
