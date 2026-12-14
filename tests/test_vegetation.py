"""Проверки расчёта озеленения и обработки несовместимых растров."""

import csv
import logging
from datetime import date

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine

from rusputwin.analytics.vegetation import calculate_park_statistics, summarize_park

TRANSFORM = Affine(10, 0, 500_000, 0, -10, 5_300_000)
CRS = "EPSG:32637"
METADATA = {
    "park_id": "test_park",
    "park_name": "Тестовый парк",
    "city": "Тестовый город",
    "date": date(2026, 7, 17),
    "model_name": "ndvi_threshold_v1",
}


def write_layer(path, values, *, crs=CRS, transform=TRANSFORM, nodata=None):
    """Создать тестовый GeoTIFF с заданными значениями и геопривязкой."""
    values = np.asarray(values).astype("float32" if path.stem == "ndvi" else "uint8")
    height, width = values.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        count=1,
        height=height,
        width=width,
        dtype=values.dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as layer:
        layer.write(values, 1)


def write_park(tmp_path, park, mask, ndvi, **grid):
    """Создать три растра на одной сетке и вернуть пути в порядке расчёта."""
    paths = tuple(tmp_path / name for name in ("park.tif", "mask.tif", "ndvi.tif"))
    for path, values in zip(paths, (park, mask, ndvi), strict=True):
        write_layer(path, values, **grid)
    return paths


def test_control_example(tmp_path):
    mask = np.repeat([1, 0, 255], [60, 20, 20]).reshape(10, 10)
    ndvi = np.repeat([0.5, -0.5, -9999], [60, 20, 20]).reshape(10, 10)
    paths = write_park(tmp_path, np.ones((10, 10)), mask, ndvi)

    result = summarize_park(*paths, **METADATA)

    assert (result.n, result.g, result.b, result.v, result.m) == (100, 60, 20, 80, 20)
    assert result.pixel_area_m2 == 100
    assert (result.area_ha, result.green_ha, result.other_ha, result.missing_ha) == (
        1,
        0.6,
        0.2,
        0.2,
    )
    assert (result.green_pct, result.coverage_pct, result.mean_ndvi) == (75, 80, 0.25)


def test_affine_determinant_and_background(tmp_path):
    paths = write_park(
        tmp_path,
        [[1, 1, 1, 0]],
        [[1, 0, 255, 1]],
        [[1, -1, -9999, 20]],
        transform=Affine(10, 3, 500_000, 2, -10, 5_300_000),
    )

    result = summarize_park(*paths, **METADATA)

    assert result.pixel_area_m2 == 106
    assert (result.n, result.g, result.b, result.v, result.m) == (3, 1, 1, 2, 1)
    assert (result.area_ha, result.green_ha, result.other_ha, result.missing_ha) == (
        0.0318,
        0.0106,
        0.0106,
        0.0106,
    )
    assert result.mean_ndvi == 0


def test_no_coverage(tmp_path, caplog):
    paths = write_park(
        tmp_path,
        [[1, 1, 1, 1, 0]],
        [[255, 255, 255, 255, 0]],
        [[-9999, np.nan, np.inf, -np.inf, 0.5]],
    )
    with caplog.at_level(logging.WARNING, logger="rusputwin.analytics.vegetation"):
        result = summarize_park(*paths, **METADATA)

    assert (result.n, result.g, result.b, result.v, result.m) == (4, 0, 0, 0, 4)
    assert result.area_ha == result.missing_ha == 0.04
    assert result.coverage_pct == 0
    assert (result.green_ha, result.other_ha, result.green_pct, result.mean_ndvi) == (None,) * 4
    assert "test_park" in caplog.text and "Подберите снимок повторно" in caplog.text


@pytest.mark.parametrize(
    ("park", "mask", "ndvi", "message"),
    [
        ([[0, 0]], [[255, 255]], [[np.nan, np.nan]], "пустой контур"),
        ([[1, 2]], [[255, 255]], [[np.nan, np.nan]], r"park\.tif.*коды 0 и 1"),
        ([[1, 1]], [[0, 2]], [[0.1, 0.9]], r"mask\.tif.*коды 0, 1 и 255"),
        ([[1, 1]], [[0, 1]], [[0.1, 1.01]], r"NDVI вне диапазона"),
        (
            [[1, 1]],
            [[0, 255]],
            [[-9999, 0.5]],
            r"класс 0 или 1 без NDVI: 1; NDVI при классе 255: 1",
        ),
        ([[1, 1]], [[1, 0]], [[np.inf, 0]], r"класс 0 или 1 без NDVI: 1"),
    ],
)
def test_invalid_pixels(tmp_path, park, mask, ndvi, message):
    paths = write_park(tmp_path, park, mask, ndvi)

    with pytest.raises(ValueError, match=f"Парк 'test_park'.*{message}"):
        summarize_park(*paths, **METADATA)


@pytest.mark.parametrize(
    ("values", "grid", "message"),
    [
        ([[0.2, 0.3]], {}, "размеры"),
        ([[0.2]], {"crs": "EPSG:32638"}, "CRS отличается"),
        ([[0.2]], {"crs": None}, "отсутствует CRS"),
        ([[0.2]], {"transform": TRANSFORM @ Affine.translation(1, 0)}, "transform отличается"),
    ],
)
def test_incompatible_grid(tmp_path, values, grid, message):
    paths = write_park(tmp_path, [[1]], [[0]], [[0.2]])
    write_layer(paths[2], values, **grid)

    with pytest.raises(ValueError, match=rf"Парк 'test_park'.*ndvi\.tif.*{message}"):
        summarize_park(*paths, **METADATA)


@pytest.mark.parametrize("crs", ["EPSG:4326", "EPSG:2263"])
def test_non_metric_crs(tmp_path, crs):
    paths = write_park(tmp_path, [[1]], [[0]], [[0.2]], crs=crs)

    with pytest.raises(ValueError, match="test_park.*проекция с единицами в метрах"):
        summarize_park(*paths, **METADATA)


def test_singular_transform(tmp_path):
    paths = write_park(
        tmp_path, [[1]], [[0]], [[0.2]], transform=Affine(10, 5, 500_000, 2, 1, 5_300_000)
    )

    with pytest.raises(ValueError, match="test_park.*Некорректный transform"):
        summarize_park(*paths, **METADATA)


def test_missing_and_unreadable_files(tmp_path):
    paths = write_park(tmp_path, [[1]], [[0]], [[0.2]])

    with pytest.raises(FileNotFoundError, match=r"test_park.*Растр не найден.*missing\.tif"):
        summarize_park(paths[0], paths[1], tmp_path / "missing.tif", **METADATA)

    paths[2].write_bytes(b"corrupt")
    with pytest.raises(ValueError, match=r"test_park.*ndvi\.tif.*Rasterio"):
        summarize_park(*paths, **METADATA)


def test_existing_csv_contract(tmp_path):
    park, mask, ndvi = write_park(tmp_path, [[1, 1]], [[1, 0]], [[0.75, -0.25]])
    output = tmp_path / "tables" / "park.csv"

    assert calculate_park_statistics(mask, park, ndvi, output, **METADATA) == output
    with output.open(encoding="utf-8", newline="") as handle:
        assert list(csv.DictReader(handle)) == [
            {
                "park_id": "test_park",
                "park_name": "Тестовый парк",
                "city": "Тестовый город",
                "date": "2026-07-17",
                "total_area_m2": "200.0",
                "valid_area_m2": "200.0",
                "vegetation_area_m2": "100.0",
                "vegetation_percentage": "50.0",
                "valid_pixel_percentage": "100.0",
                "mean_ndvi": "0.25",
                "model_name": "ndvi_threshold_v1",
            }
        ]
