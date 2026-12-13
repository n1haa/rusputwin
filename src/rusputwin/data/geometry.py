"""Проверка полигонов WGS 84 и метрические вычисления."""

import numpy as np
from pyproj import CRS, Transformer
from shapely import make_valid, transform
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

AreaGeometry = Polygon | MultiPolygon
BBox = tuple[float, float, float, float]


def validate_geometry(geometry: BaseGeometry | None) -> AreaGeometry:
    """Вернуть непустой валидный Polygon/MultiPolygon, восстановив кольца при необходимости.

    ValueError возникает для пустой, неплощадной или невосстановимой геометрии.
    """
    if not isinstance(geometry, (Polygon, MultiPolygon)) or geometry.is_empty:
        raise ValueError("ожидается непустой Polygon или MultiPolygon")
    if geometry.is_valid:
        return geometry
    fixed = make_valid(geometry)
    if fixed.geom_type == "GeometryCollection":
        fixed = unary_union(
            [part for part in fixed.geoms if isinstance(part, (Polygon, MultiPolygon))]
        )
    if not isinstance(fixed, (Polygon, MultiPolygon)) or fixed.is_empty or not fixed.is_valid:
        raise ValueError("невозможно восстановить площадную геометрию")
    return fixed


def project_geometry(geometry: BaseGeometry, source: CRS | str, target: CRS | str) -> BaseGeometry:
    """Преобразовать геометрию из source в target с порядком координат x, y."""
    transformer = Transformer.from_crs(source, target, always_xy=True)
    return transform(
        geometry, lambda coordinates: np.column_stack(transformer.transform(*coordinates.T))
    )


def metric_crs(geometry: AreaGeometry) -> CRS:
    """Определить локальную UTM либо равновеликую проекцию для полигона WGS 84."""
    point = geometry.representative_point()
    west, south, east, north = geometry.bounds
    if -80 <= south <= north <= 84 and east - west <= 6:
        zone = max(1, min(60, int((point.x + 180) // 6) + 1))
        return CRS.from_epsg((32600 if point.y >= 0 else 32700) + zone)
    return CRS.from_proj4(
        f"+proj=laea +lat_0={point.y} +lon_0={point.x} +datum=WGS84 +units=m +no_defs"
    )


def calculate_park_area(geometry: AreaGeometry) -> tuple[float, float]:
    """Вернуть площадь полигона WGS 84 в м² и гектарах с учётом внутренних колец.

    ValueError возникает, если геометрия не образует область положительной площади.
    """
    polygon = validate_geometry(geometry)
    area = project_geometry(polygon, "EPSG:4326", metric_crs(polygon)).area
    if not 0 < area < float("inf"):
        raise ValueError("невозможно вычислить положительную площадь")
    return area, area / 10_000


def buffered_geometry(geometry: AreaGeometry, meters: float) -> AreaGeometry:
    """Расширить полигон WGS 84 на meters в местной проекции и вернуть его в WGS 84."""
    if meters == 0:
        return geometry
    crs = metric_crs(geometry)
    local = project_geometry(geometry, "EPSG:4326", crs)
    return validate_geometry(project_geometry(local.buffer(meters), crs, "EPSG:4326"))
