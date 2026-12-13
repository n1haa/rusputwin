"""Опциональная проверка одного парка на реальных OSM и Earth Search."""

import hashlib
import json
import os
from pathlib import Path

import pytest
import rasterio

from rusputwin.data.pipeline import run_data_pipeline
from rusputwin.data.satellite import ASSET_KEYS
from rusputwin.data.storage import read_rows
from rusputwin.utils.config import load_config

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("RUSPUTWIN_LIVE_TEST") != "1",
        reason="Включите RUSPUTWIN_LIVE_TEST=1 для запросов к реальным источникам",
    ),
]


def test_rostov_one_park_end_to_end(tmp_path: Path) -> None:
    live_root = os.environ.get("RUSPUTWIN_LIVE_ROOT")
    root = Path(live_root).resolve() if live_root else tmp_path
    summary = run_data_pipeline(
        load_config(), stage="collect", city="Ростов-на-Дону", limit=1, root=root
    )
    assert summary["found_parks"] >= summary["selected_parks"] > 0
    assert summary["error_count"] == 0
    assert summary["downloaded_scenes"] + summary["cached_scenes"] == 1
    assert (root / "data/boundaries/RND/city.geojson").is_file()
    rows = read_rows(root / "data/metadata/scenes.csv")
    scene = next(row for row in rows if row["download_status"] in ("success", "cached"))
    path = root / scene["metadata_path"]
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["coverage_percent"] == 100
    assert record["park_cloud_cover"] <= 10
    assert set(record["bands"]) == set(ASSET_KEYS)
    for name, metadata in record["bands"].items():
        band = path.parent / f"{name}.tif"
        with band.open("rb") as handle:
            assert hashlib.file_digest(handle, "sha256").hexdigest() == metadata["sha256"]
        with rasterio.open(band) as layer:
            assert layer.crs and layer.count == 1 and layer.nodata == 0
            assert layer.res == ((20, 20) if name == "SCL" else (10, 10))
            assert layer.dtypes == (("uint8",) if name == "SCL" else ("uint16",))
            assert layer.read(1, masked=True).count() > 0
