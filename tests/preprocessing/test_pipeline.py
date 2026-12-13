"""Проверка выходных файлов, CLI и повторной обработки."""

import csv
from dataclasses import replace

import numpy as np
import pytest
import rasterio

from rusputwin.features.ndvi import calculate_ndvi
from rusputwin.preprocessing.cli import main
from rusputwin.preprocessing.loader import load_metadata
from rusputwin.preprocessing.pipeline import Layout, discover_scenes, process_scene, run_batch
from rusputwin.preprocessing.raster_io import save_metadata
from rusputwin.preprocessing.stacking import FEATURE_ORDER
from rusputwin.utils.config import CloudMaskConfig, ConfigError, SyntheticConfig


def test_full_synthetic_batch_and_export(sample: Layout, config) -> None:
    scenes = discover_scenes(sample)
    rows, summary = run_batch(scenes, sample, config)
    assert summary["found"] == summary["processed"] == 3
    assert summary["quality"] == {"good": 1, "warning": 1, "poor": 0, "invalid": 1}
    with (sample.tables / "preprocessing_report.csv").open(newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 3
    assert load_metadata(sample.tables / "preprocessing_summary.json") == summary
    for scene, row in zip(scenes, rows, strict=True):
        folder = sample.processed / scene.park_id / row["scene_id"]
        with rasterio.open(folder / "features.tif") as src:
            features = src.read()
            grid = src.crs, src.transform, src.shape
            assert src.descriptions == FEATURE_ORDER
            assert src.tags()["park_id"] == scene.park_id
            assert src.tags()["date"] == scene.date
            assert src.compression.value == "DEFLATE"
            assert src.crs.to_epsg() == 32637
            assert src.res == (10, 10)
            assert src.count == 5
            assert all(dtype == "float32" for dtype in src.dtypes)
            assert np.isnan(src.nodata)
        for file in list(folder.glob("*.tif")):
            with rasterio.open(file) as src:
                assert (src.crs, src.transform, src.shape) == grid
                if file.name.endswith("_mask.tif") or file.name == "valid.tif":
                    assert src.nodata is None
                    assert set(np.unique(src.read())) <= {0, 1}
        quality = load_metadata(folder / "quality.json")
        metadata = load_metadata(folder / "metadata.json")
        assert metadata["feature_order"] == list(FEATURE_ORDER)
        assert metadata["scene_id"] == row["scene_id"] and metadata["synthetic"]
        assert metadata["width"] == features.shape[2] and metadata["height"] == features.shape[1]
        assert metadata["radiometry"]["B04"]["offset"] == -0.1
        with (
            rasterio.open(folder / "park_mask.tif") as park_src,
            rasterio.open(folder / "valid_mask.tif") as valid_src,
            rasterio.open(folder / "SCL.tif") as scl_src,
        ):
            park, valid = park_src.read(1).astype(bool), valid_src.read(1).astype(bool)
            scl = scl_src.read(1)
            assert np.all(park[valid])
            assert np.isin(scl[valid], (4, 5, 6)).all()
            assert np.isnan(features[:, ~valid]).all()
            assert np.isfinite(features[:, valid]).all()
            assert np.count_nonzero(valid) == quality["valid_pixels"]
            assert np.count_nonzero(park) == quality["park_pixels"]
            if quality["status"] != "invalid":
                assert np.any(valid & (scl == 6))
                np.testing.assert_allclose(
                    features[4, valid],
                    (features[3, valid] - features[2, valid])
                    / (features[3, valid] + features[2, valid]),
                    atol=2e-7,
                )
            else:
                assert not valid.any()
                assert quality["cloud_percentage"] == 100
                assert quality["ndvi_mean"] is None
        annotations = sample.annotations / scene.park_id / row["scene_id"]
        with rasterio.open(annotations / "label_template.tif") as src:
            assert (src.crs, src.transform, src.shape) == grid
            assert (src.nodata, src.dtypes) == (255, ("uint8",))
            assert np.all(src.read(1) == 255)
        assert load_metadata(annotations / "boundary.geojson")["type"] == "FeatureCollection"
        with rasterio.open(annotations / "rgb.tif") as src:
            assert src.descriptions == ("B04", "B03", "B02")
        path_ndvi = calculate_ndvi(
            folder / "reflectance.tif",
            folder / "valid.tif",
            folder / "ndvi_standalone.tif",
        )
        with rasterio.open(path_ndvi) as src:
            assert (src.crs, src.transform, src.shape) == grid
            np.testing.assert_allclose(src.read(1), features[4], equal_nan=True)


def test_cache_changes_source_and_config_and_preserves_manual_labels(
    sample: Layout, config
) -> None:
    scene = discover_scenes(sample)[0]
    status = process_scene(scene, sample, config)
    area = sample.annotations / scene.park_id / status["scene_id"]
    template = area / "label_template.tif"
    labels = area / "labels.tif"
    with rasterio.open(template, "r+") as src:
        data = src.read(1)
        data[4, 3] = 1
        src.write(data, 1)
    labels.write_bytes(template.read_bytes())
    original = {path: path.read_bytes() for path in (labels, template)}
    processed = sample.processed / scene.park_id / status["scene_id"]
    marker = processed / "metadata.json"
    baseline = load_metadata(marker)
    mtime = marker.stat().st_mtime_ns
    assert process_scene(scene, sample, config)["status"] == "cached"
    assert marker.stat().st_mtime_ns == mtime
    with rasterio.open(scene.directory / "B02.tif", "r+") as src:
        data = src.read(1)
        data[10, 10] = 1700 if data[10, 10] != 1700 else 1800
        src.write(data, 1)
    assert process_scene(scene, sample, config)["status"] == "processed"
    source_changed = load_metadata(marker)
    assert baseline["input_sha256"]["B02"] != source_changed["input_sha256"]["B02"]
    new_config = replace(config, preprocessing=replace(config.preprocessing, target_resolution=20))
    assert process_scene(scene, sample, new_config)["status"] == "processed"
    assert load_metadata(marker)["fingerprint"] != source_changed["fingerprint"]
    assert load_metadata(area / "metadata.json")["incompatible_label_files"] == [
        "labels.tif",
        "label_template.tif",
    ]
    assert process_scene(scene, sample, new_config, action="annotations")["status"] == "annotations"
    assert process_scene(scene, sample, new_config, force=True)["status"] == "processed"
    assert {path: path.read_bytes() for path in original} == original
    (processed / "ndvi.tif").unlink()
    assert process_scene(scene, sample, new_config)["status"] == "processed"


def test_failure_does_not_stop_batch_and_dry_run_does_not_write(sample: Layout, config) -> None:
    edge = sample.raw.parent / "edge_cases"
    layout = Layout(
        edge,
        edge / "raw",
        edge / "boundaries",
        edge / "processed",
        edge / "annotations",
        edge / "figures",
        edge / "tables",
        True,
    )
    scenes = discover_scenes(layout)
    rows, summary = run_batch(scenes, layout, config, dry_run=True)
    assert summary["validated"] == 4 and summary["errors"] == 2
    assert all(
        not directory.exists()
        for directory in (
            layout.processed,
            layout.annotations,
            layout.figures,
            layout.tables,
        )
    )
    errors = {row["scene_id"]: row["message"] for row in rows if row["status"] == "error"}
    assert "B08.tif" in errors["SYN_MISSING"]
    assert "не пересекается" in errors["SYN_OUTSIDE"]
    rows, summary = run_batch(scenes, layout, config)
    assert summary["processed"] == 4 and summary["errors"] == 2
    assert sum(row["park_id"] == "SYN_001" and row["status"] == "processed" for row in rows) == 3
    dates = [
        load_metadata(layout.processed / "SYN_001" / row["scene_id"] / "metadata.json")["date"]
        for row in rows
        if row["status"] == "processed" and row["park_id"] == "SYN_001"
    ]
    assert len(set(dates)) == 3


def test_cli_supports_preview_annotations_and_compact_date_directory(sample: Layout) -> None:
    scene = discover_scenes(sample)[0]
    for path in scene.directory.iterdir():
        path.rename(scene.directory.parent / path.name)
    scene.directory.rmdir()
    experimental = sample.root / "experiment"
    args = [
        "--synthetic",
        "--input-dir",
        str(sample.root),
        "--output-dir",
        str(experimental),
        "--park-id",
        "SYN_001",
        "--date",
        scene.date,
        "--scene-id",
        "SYN_PARTIAL",
    ]
    assert main(["run", *args, "--dry-run"]) == 0
    assert not experimental.exists()
    assert main(["validate", *args]) == 0
    assert main(["run", *args]) == 0
    previews = experimental / "figures" / "preprocessing" / "SYN_001" / scene.date / "SYN_PARTIAL"
    assert {path.name for path in previews.glob("*.png")} == {
        "rgb.png",
        "boundary.png",
        "cropped.png",
        "cloud_mask.png",
        "valid_mask.png",
        "ndvi.png",
        "comparison.png",
    }
    assert (previews / "comparison.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert main(["annotations", *args]) == 0
    assert main(["run", *args, "--no-preview", "--force"]) == 0


def test_declared_checksum_is_validated(sample: Layout, config) -> None:
    scene = discover_scenes(sample)[0]
    path = scene.directory / "metadata.json"
    metadata = load_metadata(path)
    metadata["bands"]["B02"]["sha256"] = "0" * 64
    save_metadata(path, metadata)
    with pytest.raises(ValueError, match="контрольная сумма"):
        process_scene(scene, sample, config, action="validate")


def test_config_rejects_bad_options() -> None:
    with pytest.raises(ConfigError):
        CloudMaskConfig(excluded_classes=(6,))
    with pytest.raises(ConfigError):
        CloudMaskConfig(dilation_pixels=-1)
    with pytest.raises(ConfigError):
        SyntheticConfig(width=65)
