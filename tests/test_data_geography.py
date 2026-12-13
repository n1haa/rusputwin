"""Проверки геокодирования, геометрии, отбора и реестра без сети."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests
from shapely.geometry import MultiPolygon, Point, Polygon, box, mapping, shape

from rusputwin.data import boundaries, network
from rusputwin.data.boundaries import CityBoundary, get_city_boundary, save_boundaries
from rusputwin.data.geometry import calculate_park_area, project_geometry, validate_geometry
from rusputwin.data.parks import OSMObject, filter_parks, get_city_parks
from rusputwin.data.registry import assign_park_ids
from rusputwin.utils.config import CollectionConfig


def city_hit(identifier: int, polygon: bool = True) -> dict:
    geometry = box(39, 47, 40, 48) if polygon else Point(39.1, 47.1)
    return {
        "name": "Ростов-на-Дону",
        "addresstype": "city",
        "osm_type": "relation" if polygon else "node",
        "osm_id": identifier,
        "geojson": mapping(geometry),
        "address": {"state": "Ростовская область", "country": "Россия"},
        "display_name": f"Ростов-на-Дону, результат {identifier}",
    }


def test_get_city_and_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    response = Mock()
    response.json.return_value = [city_hit(1), city_hit(2, polygon=False)]
    call = Mock(return_value=response)
    monkeypatch.setattr(boundaries, "request", call)
    first = get_city_boundary("Ростов-на-Дону", country="Россия", cache_dir=tmp_path)
    second = get_city_boundary("Ростов-на-Дону", country="Россия", cache_dir=tmp_path)
    assert first == second
    assert first.osm_id == 1
    assert first.geometry.equals(box(39, 47, 40, 48))
    assert call.call_count == 1
    assert call.call_args.kwargs["min_interval"] >= 1
    explicit = get_city_boundary("Ростов-на-Дону", osm_id="r1", cache_dir=tmp_path)
    assert explicit.osm_id == 1
    assert call.call_args.args[1].endswith("/lookup")
    assert call.call_args.kwargs["params"]["osm_ids"] == "R1"


@pytest.mark.parametrize(
    ("payload", "error", "match"),
    [
        ([], LookupError, "не найден"),
        ([city_hit(1), city_hit(2)], ValueError, "неоднозначен"),
        ([city_hit(1, polygon=False)], ValueError, "отсутствует полигон"),
    ],
)
def test_city_errors(monkeypatch, payload, error, match) -> None:
    monkeypatch.setattr(boundaries, "request", Mock(return_value=Mock(json=lambda: payload)))
    with pytest.raises(error, match=match):
        get_city_boundary("Ростов-на-Дону")


def test_projected_area_and_geometry_repair() -> None:
    first = box(550000, 5230000, 550200, 5230200)
    hole = box(550050, 5230050, 550150, 5230150)
    polygon = Polygon(first.exterior.coords, [hole.exterior.coords])
    second = box(551000, 5230000, 551100, 5230100)
    for local, expected in ((polygon, 30000), (MultiPolygon([polygon, second]), 40000)):
        wgs = project_geometry(local, "EPSG:32637", "EPSG:4326")
        area_m2, area_ha = calculate_park_area(wgs)
        assert area_m2 == pytest.approx(expected, abs=1e-4)
        assert area_ha == pytest.approx(expected / 10000)
    bowtie = Polygon([(0, 0), (1, 1), (0, 1), (1, 0), (0, 0)])
    assert validate_geometry(bowtie).geom_type == "MultiPolygon"
    with pytest.raises(ValueError):
        validate_geometry(Point(39, 47))


def test_filter_and_geojson(tmp_path: Path) -> None:
    geom = box(39.71, 47.20, 39.72, 47.21)
    city = CityBoundary("Ростов-на-Дону", "", "Россия", "relation", 1, box(39.6, 47.1, 39.8, 47.3))
    objects = [
        OSMObject("way", 1, "Большой", geom),
        OSMObject("way", 2, "Большой", geom),
        OSMObject("way", 3, "Сосед", box(39.715, 47.20, 39.725, 47.21)),
        OSMObject("node", 1, "Точка", Point(39.71, 47.20)),
        OSMObject("way", 4, "Малый", box(39.701, 47.201, 39.702, 47.202)),
        OSMObject("way", 5, "За городом", box(39.801, 47.21, 39.81, 47.22)),
        OSMObject("way", 6, "", geom),
        OSMObject("way", 7, "На границе", box(39.79, 47.21, 39.81, 47.22)),
        OSMObject("way", 8, "Пустой", None),
    ]
    ids = {obj.key: f"RND_{i:03d}" for i, obj in enumerate(objects, 1)}
    parks = filter_parks(objects, city, ids, CollectionConfig())
    assert [park.park_id for park in parks if not park.reasons] == ["RND_001", "RND_003"]
    assert parks[1].reasons == ("duplicate_of:RND_001",)
    assert parks[3].reasons == ("non_polygon",)
    assert "below_min_area" in parks[4].reasons
    assert "below_min_estimated_pixels" in parks[4].reasons
    assert parks[5].reasons == ("outside_city",)
    assert parks[6].reasons == ("unnamed",)
    assert parks[7].reasons == ("crosses_city_boundary",)
    assert parks[8].reasons == ("empty_geometry",)
    path = save_boundaries(tmp_path / "parks.geojson", [(geom, {"park_id": parks[0].park_id})])
    feature = json.loads(path.read_text(encoding="utf-8"))["features"][0]
    assert shape(feature["geometry"]).equals(geom)
    assert feature["properties"]["park_id"] == "RND_001"
    assert feature["properties"]["license"] == "ODbL-1.0"


def test_registry_does_not_renumber_or_mix_types(tmp_path: Path) -> None:
    file = tmp_path / "park_registry.csv"
    first = assign_park_ids(file, "RND", [("way", 50)], "2026-12-13")
    next_ids = assign_park_ids(
        file, "RND", [("way", 1), ("relation", 50), ("way", 50)], "2026-12-14"
    )
    assert next_ids["way", 50] == first["way", 50] == "RND_001"
    assert len(set(next_ids.values())) == 3
    assert assign_park_ids(file, "RND", [("way", 50)], "2026-12-15") == first
    assert file.read_text(encoding="utf-8").count("RND_001") == 1


def test_overpass_assembles_way_and_preserves_non_polygon(monkeypatch, tmp_path: Path) -> None:
    xml = b"""<osm version="0.6">
    <node id="1" lat="47.1" lon="39.1" />
    <node id="2" lat="47.1" lon="39.2" />
    <node id="3" lat="47.2" lon="39.2" />
    <node id="4" lat="47.1" lon="39.3"><tag k="leisure" v="park"/></node>
    <way id="1"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="1"/>
    <tag k="leisure" v="park"/><tag k="name" v="Test park"/></way>
    </osm>"""
    response = Mock(content=xml)
    monkeypatch.setattr("rusputwin.data.parks.request", Mock(return_value=response))
    city = CityBoundary("Тест", "", "", "relation", 5, box(39, 47, 40, 48))
    objects = get_city_parks(city, CollectionConfig(), cache_dir=tmp_path)
    assert [(obj.key, obj.geometry.geom_type) for obj in objects] == [
        (("node", 4), "Point"),
        (("way", 1), "Polygon"),
    ]


def test_bounded_timeout_and_quota(monkeypatch) -> None:
    mock = Mock(side_effect=[requests.Timeout(), Mock(ok=False, status_code=429, headers={})])
    monkeypatch.setattr(network.requests, "request", mock)
    sleep = Mock()
    monkeypatch.setattr(network.time, "sleep", sleep)
    with pytest.raises(ConnectionError, match="HTTP 429"):
        network.request("GET", "https://example.test", CollectionConfig(retries=1), min_interval=1)
    assert mock.call_count == 2
    assert sleep.call_count == 3
