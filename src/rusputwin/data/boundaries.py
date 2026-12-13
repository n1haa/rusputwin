"""Границы города и парков OpenStreetMap."""

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from filelock import FileLock
from shapely.geometry import mapping, shape
from shapely.geometry.base import BaseGeometry

from rusputwin.data.geometry import AreaGeometry, validate_geometry
from rusputwin.data.network import request, response_json
from rusputwin.data.storage import save_json
from rusputwin.utils.config import CollectionConfig

OSM_SOURCE = {
    "source": "OpenStreetMap",
    "attribution": "© OpenStreetMap contributors",
    "license": "ODbL-1.0",
    "license_url": "https://www.openstreetmap.org/copyright",
}
CITY_TYPES = {"city", "town", "village", "municipality", "hamlet", "borough"}
OSM_ID = re.compile(r"[NWR][1-9][0-9]*")


@dataclass(frozen=True)
class CityBoundary:
    """Выбранная административная граница и её происхождение."""

    city: str
    region: str
    country: str
    osm_type: str
    osm_id: int
    geometry: AreaGeometry


def _name(value: str) -> str:
    return " ".join(value.casefold().replace("ё", "е").split())


def _is_city_place(item: dict[str, Any]) -> bool:
    return item.get("addresstype") in CITY_TYPES or (
        item.get("category") == "boundary" and item.get("type") == "administrative"
    )


def _city_candidates(payload: list[dict[str, Any]], city: str) -> list[dict[str, Any]]:
    candidates = []
    for item in payload:
        names = [item.get("name", ""), *item.get("namedetails", {}).values()]
        if not any(_name(part) == _name(city) for name in names for part in name.split(";")):
            continue
        if _is_city_place(item):
            candidates.append(item)
    return candidates


def _boundary_geometry(item: dict[str, Any]) -> AreaGeometry | None:
    try:
        return validate_geometry(shape(item["geojson"]))
    except (KeyError, AttributeError, TypeError, ValueError):
        return None


def _choose_city(
    candidates: list[dict[str, Any]], label: str
) -> tuple[dict[str, Any], AreaGeometry]:
    unique = {(item["osm_type"], item["osm_id"]): item for item in candidates}
    if not unique:
        raise LookupError(f"Город «{label}» не найден. Уточните регион, страну или OSM ID.")
    polygons = [(item, _boundary_geometry(item)) for item in unique.values()]
    areas = [(item, geometry) for item, geometry in polygons if geometry is not None]
    if not areas:
        if len(unique) > 1:
            raise ValueError(f"Город «{label}» неоднозначен, найдено объектов: {len(unique)}.")
        raise ValueError(f"Для «{label}» отсутствует полигон границы. Укажите OSM ID границы.")
    if len(areas) == 1:
        chosen, geometry = areas[0]
        # Nominatim может вернуть узел населённого пункта и его административную границу.
        other_places = [
            item
            for item, area in polygons
            if area is None
            and not (
                item["osm_type"] == "node"
                and item.get("geojson", {}).get("type") == "Point"
                and geometry.covers(shape(item["geojson"]))
            )
        ]
        if not other_places:
            return chosen, geometry
    labels = "; ".join(
        f"{item.get('display_name', label)} ({item['osm_type'][0].upper()}{item['osm_id']})"
        for item in unique.values()
    )
    raise ValueError(f"Город «{label}» неоднозначен: {labels}. Уточните регион, страну или OSM ID.")


def get_city_boundary(
    city: str,
    *,
    region: str = "",
    country: str = "",
    osm_id: str = "",
    settings: CollectionConfig | None = None,
    cache_dir: Path | None = None,
    refresh: bool = False,
) -> CityBoundary:
    """Найти единственную границу WGS 84 для города, региона, страны или ID вида R123.

    Возвращает границу с идентификатором OSM. LookupError означает отсутствие города,
    ValueError — неоднозначность или отсутствие полигона, ConnectionError — сбой API.
    cache_dir хранит успешные ответы Nominatim, refresh обновляет запись.
    """
    settings = settings or CollectionConfig()
    city, region, country, osm_id = (value.strip() for value in (city, region, country, osm_id))
    if not city:
        raise ValueError("Укажите название города.")
    if osm_id and not OSM_ID.fullmatch(osm_id.upper()):
        raise ValueError("OSM ID должен иметь вид R123, W123 или N123.")
    label = ", ".join(filter(None, (city, region, country)))
    params: dict[str, str | int] = {
        "format": "jsonv2",
        "polygon_geojson": 1,
        "addressdetails": 1,
        "namedetails": 1,
        "accept-language": "ru,en",
    }
    if osm_id:
        params["osm_ids"] = osm_id.upper()
        endpoint = "lookup"
    else:
        params.update(q=label, limit=30, dedupe=0)
        endpoint = "search"
    url = f"{settings.nominatim_url.rstrip('/')}/{endpoint}"
    digest = hashlib.sha256(json.dumps([url, params], sort_keys=True).encode()).hexdigest()
    cached = cache_dir / f"nominatim-{digest}.json" if cache_dir else None

    interval = 1.1 if urlsplit(url).hostname == "nominatim.openstreetmap.org" else 0
    if cached:
        cached.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(cached.parent / "nominatim.lock", timeout=600):
            if cached.is_file() and not refresh:
                payload = json.loads(cached.read_text(encoding="utf-8"))
            else:
                payload = _geocode(url, params, settings, interval)
                save_json(cached, payload)
    else:
        payload = _geocode(url, params, settings, interval)
    if osm_id and any(not _is_city_place(item) for item in payload):
        raise ValueError(f"Объект OSM {osm_id.upper()} не описывает населённый пункт или границу.")
    item, geometry = _choose_city(payload if osm_id else _city_candidates(payload, city), label)
    address = item.get("address", {})
    return CityBoundary(
        city,
        region or address.get("state", ""),
        country or address.get("country", ""),
        item["osm_type"],
        int(item["osm_id"]),
        geometry,
    )


def _geocode(
    url: str, params: dict[str, str | int], settings: CollectionConfig, interval: float
) -> list[dict[str, Any]]:
    payload = response_json(request("GET", url, settings, params=params, min_interval=interval))
    if not isinstance(payload, list) or not all(
        isinstance(item, dict) and {"osm_type", "osm_id"} <= item.keys() for item in payload
    ):
        raise ConnectionError("Nominatim вернул ответ неизвестного формата")
    return payload


def save_boundaries(
    path: Path, features: Iterable[tuple[BaseGeometry | None, dict[str, Any]]]
) -> Path:
    """Сохранить features с геометрией WGS 84 и свойствами в GeoJSON по path."""
    return save_json(
        path,
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": mapping(geometry) if geometry is not None else None,
                    "properties": {**OSM_SOURCE, **properties},
                }
                for geometry, properties in features
            ],
        },
    )


def fetch_park_boundary(park_id: str, park_name: str, city: str, output_path: Path) -> Path:
    """Найти единственный парк по имени и записать его контур под заданным park_id.

    LookupError означает отсутствие совпадений, ValueError — неоднозначность или
    непригодный контур. Возможны ConnectionError и OSError.
    """
    from rusputwin.data.parks import get_city_parks
    from rusputwin.utils.config import CityLocation, load_config
    from rusputwin.utils.paths import project_root

    config = load_config()
    city_code = next(
        (code for code, name in config.cities.items() if _name(name) == _name(city)), ""
    )
    location = config.collection.city_locations.get(city_code, CityLocation())
    cache_dir = project_root() / config.collection.metadata_dir / ".cache"
    boundary = get_city_boundary(
        city,
        region=location.region,
        country=location.country,
        osm_id=location.osm_id,
        settings=config.collection,
        cache_dir=cache_dir,
    )
    matches = [
        item
        for item in get_city_parks(boundary, config.collection, cache_dir=cache_dir)
        if _name(item.name) == _name(park_name)
    ]
    if not matches:
        raise LookupError(f"Парк «{park_name}» не найден в городе «{city}».")
    if len(matches) != 1:
        raise ValueError(f"Название парка «{park_name}» неоднозначно.")
    item = matches[0]
    geometry = validate_geometry(item.geometry)
    if not boundary.geometry.covers(geometry):
        raise ValueError(f"Граница парка «{park_name}» выходит за пределы города «{city}».")
    return save_boundaries(
        output_path,
        [
            (
                geometry,
                {
                    "park_id": park_id,
                    "park_name": item.name,
                    "city": city,
                    "osm_type": item.osm_type,
                    "osm_id": item.osm_id,
                },
            )
        ],
    )
