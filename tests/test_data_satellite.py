"""Локальные растры и STAC-ответы для проверок поиска, SCL и загрузки."""

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box, mapping

from rusputwin.data import satellite
from rusputwin.data.cli import main
from rusputwin.data.download import DownloadError, download_spectral_bands, public_href
from rusputwin.data.geometry import project_geometry
from rusputwin.data.metadata import save_metadata
from rusputwin.data.network import ServiceHTTPError
from rusputwin.data.satellite import (
    ASSET_KEYS,
    Asset,
    Scene,
    evaluate_scene_quality,
    search_satellite_scenes,
    select_best_scene,
)
from rusputwin.utils.config import CollectionConfig, load_config


@pytest.mark.parametrize("command", [[], ["parks"], ["search"], ["download"], ["collect"]])
def test_cli_help(command: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_code:
        main([*command, "--help"])
    assert exit_code.value.code == 0
    assert "--help" in capsys.readouterr().out


def stac_item(identifier: str, cloud: float, timestamp: str = "2026-07-18T08:00:00Z") -> dict:
    return {
        "id": identifier,
        "collection": "sentinel-2-l2a",
        "geometry": mapping(box(39, 47, 40, 48)),
        "properties": {"datetime": timestamp, "eo:cloud_cover": cloud, "platform": "sentinel-2b"},
        "assets": {
            name: {
                "href": f"https://example.test/{band}.tif",
                "type": "image/tiff; application=geotiff; profile=cloud-optimized",
                "raster:bands": [{"spatial_resolution": 20 if band == "SCL" else 10}],
            }
            for band, name in ASSET_KEYS.items()
        },
    }


@pytest.mark.parametrize("as_bbox", [True, False])
def test_search_paginates_and_filters(monkeypatch, as_bbox: bool) -> None:
    best = stac_item("best", 2)
    best["properties"].update(
        {"earthsearch:boa_offset_applied": True, "s2:processing_baseline": "05.12"}
    )
    second_page = {
        "features": [
            stac_item("old", 0, "2026-05-01T08:00:00Z"),
            best,
            stac_item("first", 6),
            stac_item("late", 3, "2026-07-31T23:59:59.999000Z"),
        ]
    }
    first_page = {
        "features": [stac_item("first", 6), stac_item("cloudy", 11)],
        "links": [{"rel": "next", "href": "/v1/search?next=1"}],
    }
    call = Mock(side_effect=[Mock(json=lambda: first_page), Mock(json=lambda: second_page)])
    monkeypatch.setattr(satellite, "request", call)
    area = box(39.6, 47.1, 39.8, 47.3)
    result = search_satellite_scenes(area.bounds if as_bbox else area, CollectionConfig())
    assert [scene.scene_id for scene in result] == ["best", "late", "first"]
    assert result[0].boa_offset_applied is True
    assert result[0].processing_baseline == "05.12"
    assert call.call_args_list[0].args[0] == ("GET" if as_bbox else "POST")
    if not as_bbox:
        assert call.call_args_list[0].kwargs["json"]["intersects"] == mapping(area)
    assert call.call_count == 2


def test_no_catalog_matches(monkeypatch) -> None:
    monkeypatch.setattr(
        satellite, "request", Mock(return_value=Mock(json=lambda: {"features": []}))
    )
    assert search_satellite_scenes((39.6, 47.1, 39.8, 47.3), CollectionConfig()) == []
    assert select_best_scene([], 10) is None


def test_polygon_search_uses_local_intersection_when_post_is_unavailable(monkeypatch) -> None:
    outside = {**stac_item("outside", 2), "geometry": mapping(box(39, 47, 39.5, 47.5))}
    inside = stac_item("accepted", 3)
    result_page = {"features": [outside, inside], "numberMatched": 2}
    call = Mock(
        side_effect=[
            ServiceHTTPError("HTTP 403", 403),
            Mock(json=lambda: result_page),
        ]
    )
    monkeypatch.setattr(satellite, "request", call)
    result = search_satellite_scenes(box(39.6, 47.1, 39.8, 47.3), CollectionConfig())
    assert [scene.scene_id for scene in result] == ["accepted"]
    assert call.call_args_list[1].args[0] == "GET"


def rasters(tmp_path: Path) -> tuple[Scene, object, Path]:
    park = project_geometry(box(550304, 5230304, 550596, 5230596), "EPSG:32637", "EPSG:4326")
    tile = project_geometry(box(550000, 5230000, 551000, 5231000), "EPSG:32637", "EPSG:4326")
    assets = {}
    for band in ASSET_KEYS:
        is_scl = band == "SCL"
        resolution = 20 if is_scl else 10
        side = 1000 // resolution
        filename = tmp_path / f"source-{band}.tif"
        dtype = "uint8" if is_scl else "uint16"
        with rasterio.open(
            filename,
            "w",
            driver="GTiff",
            width=side,
            height=side,
            count=1,
            dtype=dtype,
            crs="EPSG:32637",
            transform=from_origin(550000, 5231000, resolution, resolution),
            nodata=0,
        ) as layer:
            layer.write(np.full((side, side), 4 if is_scl else 1800, dtype=dtype), 1)
        assets[band] = Asset(
            str(filename), None if is_scl else 0.0001, None if is_scl else -0.1, 0, resolution
        )
    scene = Scene(
        "S2B_TEST",
        datetime(2026, 7, 18, 8, tzinfo=UTC),
        "sentinel-2b",
        6,
        tile,
        assets,
        "sentinel-2-l2a",
    )
    return scene, park, Path(assets["SCL"].href)


def test_local_quality_and_tile_boundary(tmp_path: Path) -> None:
    scene, park, scl = rasters(tmp_path)
    imagery = load_config().imagery
    options = CollectionConfig()
    clear = evaluate_scene_quality(scene, park, imagery, options)
    assert (clear.coverage, clear.park_cloud, clear.usable, clear.reason) == (100, 0, 100, "")
    partial_tile = replace(scene, geometry=box(0, 0, 1, 1))
    assert (
        evaluate_scene_quality(partial_tile, park, imagery, options).reason
        == "park_crosses_tile_edge"
    )
    with rasterio.open(scl, "r+") as layer:
        values = layer.read(1)
        values[15:36, 10:37] = 9
        layer.write(values, 1)
    cloudy = replace(scene, scene_id="SCENE_CLOUDY", cloud_cover=1)
    bad = evaluate_scene_quality(cloudy, park, imagery, options)
    assert bad.coverage == 100
    assert bad.park_cloud == 100
    assert bad.reason == "park_cloud_limit"
    assert select_best_scene([(cloudy, bad), (scene, clear)], 10) == (scene, clear)
    with rasterio.open(scl, "r+") as layer:
        layer.write(np.zeros((50, 50), dtype="uint8"), 1)
    assert evaluate_scene_quality(scene, park, imagery, options).reason == "incomplete_scl_coverage"


def test_download_geotiff_metadata_cache_and_repair(tmp_path: Path) -> None:
    scene, park, _ = rasters(tmp_path)
    scene = replace(scene, boa_offset_applied=True, processing_baseline="05.12")
    imagery = load_config().imagery
    settings = CollectionConfig(buffer_meters=100)
    output = tmp_path / "scene"
    result = download_spectral_bands(scene, output, area=park, imagery=imagery, settings=settings)
    assert result.written_bytes > 0
    assert set(result.bands) == set(ASSET_KEYS)
    with rasterio.open(output / "B04.tif") as layer:
        assert layer.crs.to_epsg() == 32637
        assert layer.res == (10, 10)
        assert layer.width < 100
        assert layer.dtypes == ("uint16",)
        assert layer.nodata == 0
        assert layer.scales == (0.0001,)
        assert layer.offsets == (-0.1,)
        assert (layer.read(1) == 1800).all()
    with rasterio.open(output / "SCL.tif") as layer:
        assert layer.res == (20, 20)
        assert layer.dtypes == ("uint8",)
    meta = save_metadata(
        output / "metadata.json",
        park={"park_id": "RND_001", "park_name": "Парк", "city": "Ростов"},
        geometry=park,
        scene=scene,
        quality=evaluate_scene_quality(scene, park, imagery, settings),
        result=result,
        settings=settings,
        status="success",
    )
    record = json.loads(meta.read_text(encoding="utf-8"))
    assert record["park_id"] == "RND_001"
    assert record["date"] == "2026-07-18"
    assert record["coverage_percent"] == 100
    assert record["bands"]["B04"]["scale"] == 0.0001
    assert record["bands"]["B04"]["offset"] == -0.1
    assert record["provenance"]["earthsearch:boa_offset_applied"] is True
    assert record["provenance"]["processing_baseline"] == "05.12"
    assert record["provenance"]["reflectance_formula"] == "sample * scale"
    assert (
        public_href("https://user:pw@example.test/a.tif?token=123#a")
        == "https://example.test/a.tif"
    )
    again = download_spectral_bands(scene, output, area=park, imagery=imagery, settings=settings)
    assert again.cached
    (output / "B03.tif").write_bytes(b"damaged")
    repair = download_spectral_bands(scene, output, area=park, imagery=imagery, settings=settings)
    assert repair.written_bytes == result.bands["B03"]["bytes"]
    assert repair.bands["B02"] == result.bands["B02"]
    changed = download_spectral_bands(
        scene, output, area=park, imagery=imagery, settings=replace(settings, buffer_meters=0)
    )
    assert changed.bands["B04"]["width"] < result.bands["B04"]["width"]


def test_partial_download_resumes(tmp_path: Path) -> None:
    scene, park, _ = rasters(tmp_path)
    bad = replace(scene, assets={**scene.assets, "B03": Asset(str(tmp_path / "absent.tif"))})
    output = tmp_path / "scene"
    kwargs = {"area": park, "imagery": load_config().imagery, "settings": CollectionConfig()}
    with pytest.raises(DownloadError, match="B03") as failure:
        download_spectral_bands(bad, output, **kwargs)
    assert list(failure.value.result.bands) == ["B02"]
    resumed = download_spectral_bands(scene, output, **kwargs)
    assert resumed.written_bytes == sum(
        band["bytes"] for key, band in resumed.bands.items() if key != "B02"
    )


def test_pipeline_independent_stages_and_repeated_run(tmp_path: Path, monkeypatch) -> None:
    from rusputwin.data import pipeline
    from rusputwin.data.boundaries import CityBoundary
    from rusputwin.data.parks import OSMObject
    from rusputwin.data.storage import read_rows

    scene, geometry, _ = rasters(tmp_path)
    other = project_geometry(box(550100, 5230100, 550300, 5230300), "EPSG:32637", "EPSG:4326")
    disconnected = project_geometry(
        box(550610, 5230610, 550900, 5230900), "EPSG:32637", "EPSG:4326"
    )
    tiny = project_geometry(box(550010, 5230010, 550020, 5230020), "EPSG:32637", "EPSG:4326")
    config = load_config()
    monkeypatch.setattr(
        pipeline,
        "get_city_boundary",
        Mock(
            return_value=CityBoundary(
                "Ростов-на-Дону", "Ростовская область", "Россия", "relation", 1, scene.geometry
            )
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "get_city_parks",
        Mock(
            return_value=[
                OSMObject("way", 1, "Первый", geometry),
                OSMObject("way", 2, "Второй", disconnected),
                OSMObject("way", 3, "Третий", other),
                OSMObject("way", 4, "Малый", tiny),
            ]
        ),
    )

    def search(park, _settings):
        if park.equals(disconnected):
            raise ConnectionError("сбой каталога")
        return [scene] if park.equals(geometry) else []

    monkeypatch.setattr(pipeline, "search_satellite_scenes", search)
    args = {"city": "Ростов-на-Дону", "root": tmp_path}
    summary = pipeline.run_data_pipeline(config, stage="parks", **args)
    assert (summary["found_parks"], summary["selected_parks"], summary["excluded_parks"]) == (
        4,
        3,
        1,
    )
    summary = pipeline.run_data_pipeline(config, stage="search", limit=1, **args)
    assert summary["processed_parks"] == 1
    assert not list((tmp_path / "data" / "raw").glob("**/*.tif"))
    dry = pipeline.run_data_pipeline(config, dry_run=True, limit=1, **args)
    assert dry["dry_run"] and dry["bytes_written"] == 0
    run = pipeline.run_data_pipeline(config, **args)
    assert (run["downloaded_scenes"], run["no_scenes"], run["error_count"]) == (1, 1, 1)
    assert run["errors"][0]["reason"] == "сбой каталога"
    again = pipeline.run_data_pipeline(config, stage="download", park_id="RND_001", root=tmp_path)
    assert (again["cached_scenes"], again["downloaded_scenes"], again["bytes_written"]) == (1, 0, 0)
    files = list((tmp_path / "data" / "raw").glob("**/*.tif"))
    assert len(files) == 5
    assert all("RND_001" in path.parts and "2026-07-18" in path.parts for path in files)
    metadata_dir = tmp_path / "data" / "metadata"
    index = read_rows(metadata_dir / "parks.csv")
    assert [row["download_status"] for row in index] == [
        "cached",
        "failed",
        "no_scenes",
        "excluded",
    ]
    assert index[0]["geometry_path"] == "data/boundaries/RND/parks/RND_001.geojson"
    assert len(read_rows(metadata_dir / "scenes.csv")) == 1
    report = read_rows(metadata_dir / "download_report.csv")
    assert len({(row["stage"], row["city_code"], row["park_id"]) for row in report}) == len(report)
