"""Чтение, валидация, выравнивание и геометрия."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin
from shapely import MultiPolygon, Polygon, box

from rusputwin.preprocessing.alignment import align_bands, align_scene
from rusputwin.preprocessing.cloud_mask import build_cloud_mask
from rusputwin.preprocessing.crop import create_park_mask, crop_arrays, crop_to_park
from rusputwin.preprocessing.loader import (
    Grid,
    ParkBoundary,
    band_paths,
    load_bands,
    load_image,
    load_metadata,
    load_park_boundary,
)
from rusputwin.preprocessing.pipeline import Layout, discover_scenes
from rusputwin.preprocessing.raster_io import save_metadata
from rusputwin.preprocessing.validation import validate_input_data
from rusputwin.utils.config import ProjectConfig

CRS_UTM = CRS.from_epsg(32637)


def test_load_geotiff_metadata_and_internal_mask(tmp_path: Path) -> None:
    path = tmp_path / "raster.tif"
    transform = from_origin(500_000, 5_000_000, 10, 10)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=3,
        height=2,
        count=1,
        dtype="float32",
        crs=CRS_UTM,
        transform=transform,
        nodata=-9999,
    ) as target:
        target.write(np.array([[0, -9999, 2], [np.nan, np.inf, -np.inf]], dtype=np.float32), 1)
        target.write_mask(np.array([[255, 255, 0], [255, 255, 255]], dtype=np.uint8))
        target.scales = (0.25,)
        target.offsets = (-0.1,)
        target.update_tags(date="2026-06-15")
    raster = load_image(path)
    assert raster.grid == Grid(CRS_UTM, transform, 3, 2)
    assert raster.grid.resolution == (10, 10)
    assert raster.dtype == "float32"
    assert raster.nodata == -9999
    assert (raster.scale, raster.offset) == (0.25, -0.1)
    assert raster.tags == {"AREA_OR_POINT": "Area", "date": "2026-06-15"}
    assert raster.data[0, 0] == 0
    assert np.isfinite(raster.data).sum() == 1
    assert load_metadata(save_metadata(tmp_path / "metadata.json", {"name": "Парк"})) == {
        "name": "Парк"
    }


def test_loader_handles_bad_inputs(tmp_path: Path) -> None:
    path = tmp_path / "broken.tif"
    with pytest.raises(FileNotFoundError, match="Растр не найден"):
        load_image(path)
    path.write_text("повреждённые данные", encoding="utf-8")
    with pytest.raises(ValueError, match="не удалось прочитать GeoTIFF"):
        load_image(path)
    path.write_text("[1]", encoding="utf-8")
    with pytest.raises(ValueError, match="ожидается объект JSON"):
        load_metadata(path)
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="некорректный JSON"):
        load_metadata(path)
    broken_geojson = save_metadata(
        tmp_path / "boundary.geojson",
        {
            "type": "Polygon",
            "coordinates": [[[0, 0], [1, 1], [1, 0], [0, 1], [0, 0]]],
        },
    )
    with pytest.raises(ValueError, match="некорректная граница"):
        load_park_boundary(broken_geojson)


@pytest.mark.parametrize(
    ("crs", "transform", "dtype", "error"),
    [
        (None, from_origin(500_000, 5_000_000, 10, 10), "uint16", "отсутствует CRS"),
        (CRS_UTM, from_origin(0, 0, 1, 1), "uint16", "географическая привязка"),
        (CRS_UTM, from_origin(500_000, 5_000_000, 10, 10), "complex64", "тип данных"),
    ],
)
def test_bad_raster_metadata(tmp_path: Path, crs, transform, dtype, error: str) -> None:
    path = tmp_path / "bad.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=3,
        height=2,
        count=1,
        dtype=dtype,
        crs=crs,
        transform=transform,
    ) as target:
        target.write(np.zeros((2, 3), dtype=dtype), 1)
    with pytest.raises(ValueError, match=error):
        load_image(path)


def test_validation_rejects_mixed_date_and_scene(sample: Layout, config: ProjectConfig) -> None:
    scene = discover_scenes(sample)[0]
    metadata = load_metadata(scene.directory / "metadata.json")
    bands = load_bands(scene.directory, metadata)
    park = load_park_boundary(scene.boundary)
    with pytest.raises(ValueError, match="Отсутствуют каналы: B08"):
        validate_input_data(
            {name: raster for name, raster in bands.items() if name != "B08"},
            metadata,
            park,
            config.imagery,
        )
    for key in ("date", "scene_id"):
        mismatch = {**bands["B03"].tags, key: "другой"}
        with pytest.raises(ValueError, match=key):
            validate_input_data(
                {**bands, "B03": replace(bands["B03"], tags=mismatch)},
                metadata,
                park,
                config.imagery,
            )
    with pytest.raises(ValueError, match="дата UTC"):
        validate_input_data(bands, {**metadata, "date": "2026-06-26"}, park, config.imagery)
    wrong = replace(bands["B04"], grid=replace(bands["B04"].grid, crs=CRS.from_epsg(4326)))
    with pytest.raises(ValueError, match="единицами в метрах"):
        validate_input_data({**bands, "B04": wrong}, metadata, park, config.imagery)


def test_validation_requires_coverage_and_recognized_scl(sample: Layout, config: ProjectConfig):
    scene = discover_scenes(sample)[0]
    metadata = load_metadata(scene.directory / "metadata.json")
    bands = load_bands(scene.directory, metadata)
    park = load_park_boundary(scene.boundary)
    outside = ParkBoundary(box(0, 0, 1, 1), CRS_UTM, {})
    with pytest.raises(ValueError, match="Парк не пересекается"):
        validate_input_data(bands, metadata, outside, config.imagery)
    scl = bands["SCL"]
    scl.data[0, 0] = 12
    with pytest.raises(ValueError, match="коды вне"):
        validate_input_data(bands, metadata, park, config.imagery)
    scl.data[0, 0] = 0
    bands["B08"].data[:] = np.nan
    with pytest.raises(ValueError, match="не содержит спектральных значений"):
        validate_input_data(bands, metadata, park, config.imagery)


def test_alignment_keeps_native_pixels_and_nearest_scl(sample: Layout) -> None:
    scene = discover_scenes(sample)[0]
    bands = load_bands(scene.directory)
    aligned, grid = align_bands(bands)
    assert grid == bands["B04"].grid
    assert aligned["B04"] is bands["B04"].data
    assert bands["SCL"].grid.resolution == (20, 20)
    expected = np.nan_to_num(bands["SCL"].data).repeat(2, axis=0).repeat(2, axis=1)
    np.testing.assert_array_equal(aligned["SCL"], expected)
    assert all(value.shape == grid.shape for value in aligned.values())
    assert aligned["SCL"].dtype == np.uint8


def test_alignment_reprojects_geographic_grid_and_uses_reference(sample: Layout, config) -> None:
    edge = sample.raw.parent / "edge_cases"
    directory = next((edge / "raw").glob("*/*/*/SYN_REPROJECT"))
    bands = load_bands(directory)
    assert bands["B08"].grid.crs == CRS.from_epsg(4326)
    result, grid = align_bands(bands, replace(config.preprocessing, target_resolution=20))
    assert grid.crs == CRS_UTM
    assert grid.resolution == (20, 20)
    assert grid.shape == bands["SCL"].data.shape
    assert np.isfinite(result["B08"]).mean() > 0.9


def test_bilinear_interpolation_ignores_nodata(sample: Layout) -> None:
    scene = discover_scenes(sample)[0]
    bands = load_bands(scene.directory)
    source = bands["B02"]
    data = np.full(source.grid.shape, 1700.0, dtype=np.float32)
    data[8:14, 8:14] = np.nan
    shifted = replace(source.grid, transform=from_origin(500_005, 5_300_000, 10, 10))
    aligned, _ = align_bands({**bands, "B02": replace(source, data=data, grid=shifted)})
    assert np.isnan(aligned["B02"][10, 10])
    np.testing.assert_array_equal(np.unique(aligned["B02"][np.isfinite(aligned["B02"])]), [1700])


def test_crop_polygon_hole_multipolygon_and_all_touched() -> None:
    grid = Grid(CRS_UTM, from_origin(100, 200, 10, 10), 8, 8)
    poly = Polygon(
        box(110, 150, 150, 190).exterior.coords, [box(120, 160, 130, 170).exterior.coords]
    )
    geometry = MultiPolygon([poly, box(160, 140, 180, 160)])
    layers = {"test": np.ones(grid.shape)}
    window, crop_grid, mask = crop_arrays(layers, grid, ParkBoundary(geometry, CRS_UTM, {}))
    assert window["test"].shape == (5, 7)
    assert crop_grid.transform == from_origin(110, 190, 10, 10)
    assert mask.sum() == 19
    assert not mask[2, 1]
    subpixel = box(112, 192, 113, 193)
    assert not create_park_mask(subpixel, grid).any()
    assert create_park_mask(subpixel, grid, all_touched=True).sum() == 1


def test_file_based_stages_still_work(sample: Layout, config: ProjectConfig) -> None:
    scene = discover_scenes(sample)[0]
    paths = band_paths(scene.directory, load_metadata(scene.directory / "metadata.json"))
    reflectance, scl = align_scene(paths, sample.processed / "aligned", settings=config.imagery)
    valid = build_cloud_mask(
        reflectance,
        scl,
        sample.processed / "aligned" / "scene_valid.tif",
        invalid_scl_classes=config.imagery.invalid_scl_classes,
    )
    cropped, park_mask, valid_mask = crop_to_park(
        reflectance,
        valid,
        scene.boundary,
        sample.processed / "park",
    )
    assert load_image(cropped, multiband=True).grid == load_image(park_mask).grid
    assert np.any(load_image(valid_mask).data == 1)
