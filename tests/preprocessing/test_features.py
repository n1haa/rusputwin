"""Радиометрия, маски, спектральные признаки и статистика качества."""

from dataclasses import replace

import numpy as np
import pytest

from rusputwin.features.ndvi import calculate_ndvi
from rusputwin.preprocessing.cloud_mask import (
    create_cloud_mask,
    create_scl_masks,
    create_valid_mask,
)
from rusputwin.preprocessing.loader import load_bands, load_metadata
from rusputwin.preprocessing.pipeline import discover_scenes
from rusputwin.preprocessing.quality import calculate_quality_metrics
from rusputwin.preprocessing.reflectance import convert_to_reflectance, resolve_calibration
from rusputwin.preprocessing.stacking import FEATURE_ORDER, stack_bands
from rusputwin.utils.config import BANDS, CloudMaskConfig


def test_native_radiometry_and_legacy_baseline(sample) -> None:
    scene = discover_scenes(sample)[0]
    raster = load_bands(scene.directory)["B04"]
    settings = {"quantification_value": 10000, "boa_add_offset": {"B04": -1000}}
    calibration = resolve_calibration("B04", raster, settings)
    np.testing.assert_allclose(
        convert_to_reflectance([0, 500, 3000, 12000], calibration),
        [np.nan, -0.05, 0.2, 1.1],
    )
    old = resolve_calibration(
        "B04", raster, {"quantification_value": 5000, "processing_baseline": "03.01"}
    )
    assert old.scale == 0.0002
    assert old.offset == 0
    with pytest.raises(ValueError, match="boa_add_offset"):
        resolve_calibration(
            "B04", raster, {"quantification_value": 10000, "processing_baseline": "05.12"}
        )


def test_radiometry_reads_scale_offset_and_does_not_guess(sample) -> None:
    scene = discover_scenes(sample)[0]
    raster = load_bands(scene.directory)["B04"]
    metadata = load_metadata(scene.directory / "metadata.json")
    calibrated = resolve_calibration("B04", raster, metadata)
    assert calibrated.scale == 0.0001
    assert calibrated.offset == -0.1
    tagged = replace(raster, scale=0.0002, offset=-0.3)
    with pytest.raises(ValueError, match="различаются"):
        resolve_calibration("B04", tagged, metadata)
    embedded = resolve_calibration("B04", tagged, {})
    assert (embedded.scale, embedded.offset) == (0.0002, -0.3)
    with pytest.raises(ValueError, match="не указаны"):
        resolve_calibration("B04", raster, {})


def test_already_reflectance_is_not_scaled_again(sample) -> None:
    scene = discover_scenes(sample)[0]
    raster = replace(load_bands(scene.directory)["B04"], scale=0.0001, offset=-0.2, dtype="float32")
    plan = resolve_calibration("B04", raster, {"spectral_representation": "reflectance"})
    raw = np.array([0, 0.24, -0.1, 1.3, np.nan, np.inf], dtype=np.float32)
    np.testing.assert_array_equal(
        convert_to_reflectance(raw, plan),
        [*raw[:4], np.nan, np.nan],
    )


def test_earth_search_boa_offset_is_not_applied_twice(sample) -> None:
    scene = discover_scenes(sample)[0]
    raster = replace(load_bands(scene.directory)["B04"], scale=0.0001, offset=-0.1)
    cog_root = "https://example.test/tiles/S2B_TEST"
    record = {"scale": 0.0001, "offset": -0.1, "asset": f"{cog_root}/B04.tif"}
    metadata = {
        "bands": {"B04": record},
        "provenance": {"earthsearch:boa_offset_applied": True},
    }
    plan = resolve_calibration("B04", raster, metadata)
    assert plan.offset_already_applied == -0.1
    assert plan.offset == 0
    np.testing.assert_allclose(convert_to_reflectance([280, 1000], plan), [0.028, 0.1])
    assert resolve_calibration("B04", replace(raster, offset=0), metadata) == plan
    metadata["provenance"].clear()
    assert resolve_calibration("B04", raster, metadata).offset == -0.1
    assert (
        resolve_calibration(
            "B04",
            raster,
            metadata,
            verified_offset_cog_root=cog_root,
        ).source
        == "verified_cog"
    )
    record["asset"] = f"{cog_root}/B04.jp2"
    assert (
        resolve_calibration(
            "B04",
            raster,
            metadata,
            verified_offset_cog_root=cog_root,
        ).offset
        == -0.1
    )


def test_all_scl_codes_cloud_shadow_water_and_optional_class_7() -> None:
    scl = np.arange(12, dtype=np.uint8).reshape((1, 12))
    cfg = CloudMaskConfig()
    strict, reasons = create_scl_masks(scl, cfg.effective_classes)
    np.testing.assert_array_equal(np.flatnonzero(strict), [4, 5, 6])
    assert np.flatnonzero(reasons["cloud_shadow_mask"]).tolist() == [3]
    assert np.flatnonzero(reasons["cloud_mask"]).tolist() == [8, 9, 10]
    relaxed, _ = create_scl_masks(scl, replace(cfg, exclude_unclassified=False).effective_classes)
    np.testing.assert_array_equal(np.flatnonzero(relaxed), [4, 5, 6, 7])
    valid = create_valid_mask(np.ones_like(strict), scl != 4, strict, np.ones_like(strict))
    np.testing.assert_array_equal(np.flatnonzero(valid), [5, 6])


def test_dilation_stays_inside_grid_and_does_not_include_noncloud_reasons() -> None:
    scl = np.full((5, 5), 4, dtype=np.uint8)
    scl[0, 0] = 9
    scl[3, 3] = 3
    scl[0, 4] = 1
    cfg = CloudMaskConfig(dilation_pixels=1)
    valid, reasons = create_scl_masks(
        scl, cfg.effective_classes, dilation_pixels=cfg.dilation_pixels
    )
    assert create_cloud_mask(scl, dilation_pixels=1).sum() == 4
    assert not valid[:2, :2].any()
    assert not valid[2:, 2:].any()
    assert not valid[0, 4]
    assert valid[1, 4]
    assert reasons["cloud_buffer_mask"].sum() == 11


def test_ndvi_examples_and_missing_values() -> None:
    nir = np.array([0.8, 0.4, 0.2, 0, 1, np.nan, np.inf, -0.1, 0.5, 1.0, 0.7])
    red = np.array([0.2, 0.4, 0.6, 0, -1 + 1e-10, 0.3, 0.3, -0.2, -0.1, -np.inf, 0.3])
    mask = np.array([1] * 10 + [0], dtype=bool)
    result, invalid = calculate_ndvi(nir, red, mask)
    assert result.dtype == np.float32
    np.testing.assert_allclose(
        result,
        [0.6, 0, -0.5, np.nan, np.nan, np.nan, np.nan, -1 / 3, 1.5, np.nan, np.nan],
        atol=1e-6,
    )
    assert np.array_equal(invalid, np.isnan(result))
    high, _ = calculate_ndvi(np.array([65000], dtype=np.uint16), np.array([35000], dtype=np.uint16))
    assert high[0] == pytest.approx(0.3)
    with pytest.raises(ValueError, match="одинаковый размер"):
        calculate_ndvi(np.zeros(2), np.zeros(3))


def test_feature_order_and_quality_bounds() -> None:
    channels = {name: np.full((2, 3), i + 1, dtype=np.float32) for i, name in enumerate(BANDS)}
    ndvi = np.array([[0.2, 1.5, np.nan], [0, -0.4, np.nan]], dtype=np.float32)
    features = stack_bands(channels, ndvi)
    assert FEATURE_ORDER == ("B02", "B03", "B04", "B08", "NDVI")
    assert features.shape == (5, 2, 3)
    assert features.dtype == np.float32
    np.testing.assert_allclose(features[:, 0, 0], [1, 2, 3, 4, 0.2])
    park = np.array([[1, 1, 1], [1, 0, 0]], dtype=bool)
    valid = np.array([[1, 1, 0], [1, 0, 0]], dtype=bool)
    masks = {"cloud_mask": ~valid, "cloud_shadow_mask": ~park, "nodata_mask": ~valid}
    report = calculate_quality_metrics(park, valid, ndvi, masks, channels)
    assert report["status"] == "warning"
    assert report["valid_percentage"] == 75
    assert report["cloud_percentage"] == 25
    assert report["nodata_pixels"] == 1
    assert report["ndvi_min"] == 0
    assert report["ndvi_max"] == 1.5
    assert report["ndvi_anomalous_pixels"] == 1
    assert report["ndvi_median"] == pytest.approx(0.2)
    assert report["ndvi_mean"] == pytest.approx(1.7 / 3)
    assert report["ndvi_std"] == pytest.approx(np.std([0.2, 1.5, 0]))
    assert report["reflectance_anomalous_pixels_by_band"]["B04"] == 4
    report = calculate_quality_metrics(park, np.zeros_like(park), ndvi, masks, channels)
    assert report["status"] == "invalid"
    assert all(report[f"ndvi_{name}"] is None for name in ("min", "max", "mean", "median", "std"))
