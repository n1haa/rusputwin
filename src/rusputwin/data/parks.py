"""Извлечение парков из OSM, проверка и фильтрация объектов."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import osmnx as ox
from osmnx._errors import InsufficientResponseError
from shapely.errors import GEOSException
from shapely.geometry.base import BaseGeometry

from rusputwin.data.boundaries import CityBoundary
from rusputwin.data.geometry import AreaGeometry, calculate_park_area, validate_geometry
from rusputwin.data.network import request
from rusputwin.data.registry import OSMKey
from rusputwin.data.storage import atomic_path
from rusputwin.utils.config import CollectionConfig


@dataclass(frozen=True)
class OSMObject:
    """Объект каталога OSM с исходной или восстановленной геометрией."""

    osm_type: str
    osm_id: int
    name: str
    geometry: BaseGeometry | None

    @property
    def key(self) -> OSMKey:
        """Вернуть пару из типа и идентификатора OSM."""
        return self.osm_type, self.osm_id


@dataclass(frozen=True)
class Park:
    """Объект со стабильным ID, рассчитанной площадью и результатом отбора."""

    park_id: str
    source: OSMObject
    geometry: AreaGeometry | None
    area_m2: float | None
    area_ha: float | None
    reasons: tuple[str, ...]

    @property
    def estimated_pixels(self) -> float | None:
        """Вернуть оценку числа ячеек 10 × 10 м или None при отсутствии площади."""
        return self.area_m2 / 100 if self.area_m2 is not None else None

    @property
    def name(self) -> str:
        """Вернуть название OSM или подпись для выбранного безымянного парка."""
        return self.source.name or f"Парк без названия ({self.park_id})"


def _overpass_query(boundary: CityBoundary, settings: CollectionConfig) -> str:
    west, south, east, north = boundary.geometry.bounds
    bbox = f"{south},{west},{north},{east}"
    selectors = [
        f"nwr[{json.dumps(key, ensure_ascii=False)}="
        f"{json.dumps(value, ensure_ascii=False)}]({bbox});"
        for key, values in settings.park_tags.items()
        for value in values
    ]
    return (
        f"[out:xml][timeout:{max(1, settings.timeout_seconds - 5)}];"
        f"({''.join(selectors)});(._;>>;);out body;"
    )


def _read_osm(path: Path, settings: CollectionConfig) -> list[OSMObject]:
    try:
        root = ElementTree.parse(path).getroot()
    except ElementTree.ParseError as exc:
        raise ConnectionError("Overpass вернул ответ, который не является OSM XML") from exc
    remark = root.findtext("remark") or root.findtext("error")
    if root.tag != "osm" or remark:
        if root.tag != "osm" and not remark:
            remark = next(
                (p.text.strip() for p in root.iter() if p.text and "runtime error" in p.text), ""
            )
        raise ConnectionError(f"Overpass не выполнил запрос{': ' + remark if remark else ''}")
    objects = {}
    for element in root:
        if element.tag not in ("node", "way", "relation"):
            continue
        tags = {tag.attrib["k"]: tag.attrib["v"] for tag in element.findall("tag")}
        if any(tags.get(key) in values for key, values in settings.park_tags.items()):
            objects[element.tag, int(element.attrib["id"])] = tags.get("name", "").strip()
    if not objects:
        return []
    tags = {key: list(values) for key, values in settings.park_tags.items()}
    try:
        frame = ox.features.features_from_xml(path, tags=tags)
    except InsufficientResponseError:
        geometries = {}
    else:
        geometries = frame.to_crs("EPSG:4326").geometry.to_dict()
    return [
        OSMObject(kind, ident, name, geometries.get((kind, ident)))
        for (kind, ident), name in sorted(objects.items())
    ]


def _fetch_parks(boundary: CityBoundary, settings: CollectionConfig, path: Path) -> list[OSMObject]:
    query = _overpass_query(boundary, settings)
    response = request("GET", settings.overpass_url, settings, params={"data": query})
    with atomic_path(path) as temporary:
        temporary.write_bytes(response.content)
        return _read_osm(temporary, settings)


def get_city_parks(
    boundary: CityBoundary,
    settings: CollectionConfig,
    *,
    cache_dir: Path | None = None,
    refresh: bool = False,
) -> list[OSMObject]:
    """Получить объекты с настроенными тегами в bbox города, включая неплощадные.

    OSMnx собирает геометрию OSM, принадлежность полигону проверяет filter_parks.
    Возвращает исходные идентификаторы; ConnectionError означает сбой Overpass.
    """
    if cache_dir is None:
        with TemporaryDirectory() as temporary:
            return _fetch_parks(boundary, settings, Path(temporary) / "parks.osm")
    query = _overpass_query(boundary, settings)
    digest = hashlib.sha256(f"{settings.overpass_url}\n{query}".encode()).hexdigest()
    cached = cache_dir / f"overpass-{digest}.osm"
    if cached.is_file() and not refresh:
        return _read_osm(cached, settings)
    return _fetch_parks(boundary, settings, cached)


def filter_parks(
    objects: list[OSMObject],
    boundary: CityBoundary,
    ids: dict[OSMKey, str],
    settings: CollectionConfig,
) -> list[Park]:
    """Проверить геометрию, площадь, принадлежность городу и вернуть все результаты.

    Неподходящие объекты получают причины. Совпадающие контуры с одним именем
    получают причину дубля, при сохранении выбирается ранее выданный park_id.
    """
    parks = []
    known: dict[tuple[str, tuple[float, ...]], list[Park]] = {}
    for item in sorted(objects, key=lambda source: ids[source.key]):
        park_id = ids[item.key]
        reasons: list[str] = []
        geometry = None
        area_m2 = area_ha = None
        try:
            geometry = validate_geometry(item.geometry)
            area_m2, area_ha = calculate_park_area(geometry)
        except (ValueError, GEOSException):
            reason = "invalid_geometry"
            if item.geometry is None or item.geometry.is_empty:
                reason = "empty_geometry"
            elif item.geometry.geom_type not in ("Polygon", "MultiPolygon"):
                reason = "non_polygon"
            reasons.append(reason)

        if geometry is not None and area_ha is not None and area_m2 is not None:
            if not boundary.geometry.covers(geometry):
                reason = (
                    "crosses_city_boundary"
                    if boundary.geometry.intersects(geometry)
                    else "outside_city"
                )
                reasons.append(reason)
            if area_ha < settings.min_area_ha:
                reasons.append("below_min_area")
            if settings.max_area_ha is not None and area_ha > settings.max_area_ha:
                reasons.append("above_max_area")
            if area_m2 / 100 < settings.min_estimated_pixels:
                reasons.append("below_min_estimated_pixels")
            key = item.name.casefold(), geometry.bounds
            for other in known.get(key, []):
                if geometry.equals(other.geometry):
                    reasons.append(f"duplicate_of:{other.park_id}")
                    break
        if not item.name and not settings.include_unnamed:
            reasons.append("unnamed")
        park = Park(park_id, item, geometry, area_m2, area_ha, tuple(reasons))
        parks.append(park)
        if geometry is not None:
            known.setdefault((item.name.casefold(), geometry.bounds), []).append(park)
    return parks
