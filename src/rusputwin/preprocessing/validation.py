"""Проверки согласованности входных файлов одной сцены."""

import re
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

import numpy as np
from pyproj import CRS as PyprojCRS
from pyproj import ProjError
from rasterio.crs import CRS
from shapely import MultiPolygon, Polygon
from shapely.errors import GEOSException

from rusputwin.data.geometry import project_geometry
from rusputwin.utils.config import BANDS, ImageryConfig

from .loader import REQUIRED_BANDS, ParkBoundary, Raster
from .reflectance import Calibration, resolve_calibration

PARK_ID = re.compile(r"[A-Z]{3}_[0-9]{3}")
SCENE_ID = re.compile(r"[A-Za-z0-9_-]+")


@dataclass(frozen=True)
class ValidationResult:
    """Радиометрия, подтверждённая проверкой, и предупреждения для отчёта."""

    calibrations: dict[str, Calibration]
    warnings: tuple[str, ...]


def project_boundary(boundary: ParkBoundary, target: CRS) -> Polygon | MultiPolygon:
    """Перевести полигон в другую CRS, сохраняя порядок X, Y."""
    if boundary.crs == target:
        return boundary.geometry
    try:
        result = project_geometry(boundary.geometry, boundary.crs.to_wkt(), target.to_wkt())
    except (ProjError, ValueError, GEOSException) as exc:
        raise ValueError(f"Не удалось перепроецировать геометрию в {target}: {exc}") from exc
    if (
        not isinstance(result, (Polygon, MultiPolygon))
        or not result.is_valid
        or result.is_empty
        or not np.isfinite(result.bounds).all()
    ):
        raise ValueError("Геометрия после перепроецирования некорректна")
    return result


def validate_scene_metadata(metadata: dict[str, Any]) -> tuple[str, str, str]:
    """Проверить идентификаторы сцены и дату UTC из JSON."""
    park_id, scene_id, day = (metadata.get(key) for key in ("park_id", "scene_id", "date"))
    if not isinstance(park_id, str) or not PARK_ID.fullmatch(park_id):
        raise ValueError("metadata.park_id: ожидается идентификатор вида RND_001")
    if not isinstance(scene_id, str) or not SCENE_ID.fullmatch(scene_id):
        raise ValueError("metadata.scene_id: ожидаются ASCII-буквы, цифры, дефис или подчёркивание")
    try:
        acquired = metadata.get("acquired_at")
        if not isinstance(day, str) or date.fromisoformat(day).isoformat() != day:
            raise ValueError
        if acquired is not None:
            timestamp = datetime.fromisoformat(acquired)
            if timestamp.tzinfo is None or timestamp.astimezone(UTC).date().isoformat() != day:
                raise ValueError
    except (ValueError, TypeError) as exc:
        raise ValueError("metadata.date и acquired_at: нужна согласованная дата UTC") from exc
    for key in ("provenance", "bands"):
        if not isinstance(metadata.get(key, {}), dict):
            raise ValueError(f"metadata.{key}: ожидается объект")
    for key in ("source", "park_name", "city"):
        if key in metadata and (not isinstance(metadata[key], str) or not metadata[key].strip()):
            raise ValueError(f"metadata.{key}: ожидается непустая строка")
    if "synthetic" in metadata and type(metadata["synthetic"]) is not bool:
        raise ValueError("metadata.synthetic: ожидается true или false")
    return park_id, scene_id, day


def _check_band_metadata(
    band: str, raster: Raster, record: dict[str, Any], scene_id: str, day: str
) -> bool:
    for key, expected in (("scene_id", scene_id), ("date", day)):
        for fields in (record, raster.tags):
            if key in fields and fields[key] != expected:
                raise ValueError(f"{band}: {key} не совпадает с метаданными сцены")
    for key, actual in (
        ("width", raster.grid.width),
        ("height", raster.grid.height),
        ("dtype", raster.dtype),
    ):
        if key in record and record[key] != actual:
            raise ValueError(f"{band}: поле {key} отличается от GeoTIFF")
    for key, actual in (
        ("transform", tuple(raster.grid.transform)[:6]),
        ("resolution", raster.grid.resolution),
    ):
        if key in record:
            declared = np.asarray(record[key], dtype=float)
            if declared.shape != (len(actual),) or not np.allclose(
                declared, actual, rtol=0, atol=1e-6
            ):
                raise ValueError(f"{band}: поле {key} отличается от GeoTIFF")
    if "crs" in record and CRS.from_user_input(record["crs"]) != raster.grid.crs:
        raise ValueError(f"{band}: CRS отличается от метаданных GeoTIFF")
    if "nodata" in record:
        declared = record["nodata"]
        actual = raster.nodata
        if declared != actual and not (
            actual is not None and np.isnan(actual) and str(declared).lower() == "nan"
        ):
            raise ValueError(f"{band}: NoData отличается от метаданных GeoTIFF")
    desc = raster.descriptions[0]
    if desc in REQUIRED_BANDS and desc != band:
        raise ValueError(f"{band}: в GeoTIFF записан канал {desc}")
    return all(key in record or key in raster.tags for key in ("scene_id", "date"))


def validate_input_data(
    bands: dict[str, Raster],
    metadata: dict[str, Any],
    boundary: ParkBoundary,
    imagery: ImageryConfig,
    *,
    reference_band: str = "B04",
    verified_offset_cog_root: str | None = None,
) -> ValidationResult:
    """Проверить идентичность сцены, радиометрию, покрытие и геопривязку."""
    missing = set(REQUIRED_BANDS) - bands.keys()
    if missing:
        raise ValueError(f"Отсутствуют каналы: {', '.join(sorted(missing))}")
    park_id, scene_id, day = validate_scene_metadata(metadata)
    if boundary.properties.get("park_id", park_id) != park_id:
        raise ValueError("Граница относится к другому парку")
    reference = bands[reference_band].grid
    if not reference.crs.is_projected or reference.crs.linear_units_factor[1] != 1:
        raise ValueError("Эталонный канал должен быть в проекции с единицами в метрах")
    park = project_boundary(boundary, reference.crs)
    if park.is_empty or not park.is_valid or park.area <= 0 or not np.isfinite(park.bounds).all():
        raise ValueError("Некорректная геометрия парка")
    reference_area = reference.footprint
    if not reference_area.intersection(park).area:
        raise ValueError("Парк не пересекается с эталонной сеткой")
    if not reference_area.buffer(1e-6).covers(park):
        raise ValueError("Эталонная сетка покрывает парк только частично")

    warnings = []
    unidentified = []
    if not metadata.get("source"):
        warnings.append("В метаданных отсутствует название источника")
    common = reference_area
    calibrations = {}
    for band in REQUIRED_BANDS:
        raster = bands[band]
        if not _check_band_metadata(
            band, raster, metadata.get("bands", {}).get(band, {}), scene_id, day
        ):
            unidentified.append(band)
        grid = raster.grid
        footprint = project_boundary(ParkBoundary(grid.footprint, grid.crs, {}), reference.crs)
        common = common.intersection(footprint)
        if not footprint.intersection(park).area:
            raise ValueError(f"{band}: канал не пересекается с парком")
        if not footprint.buffer(1e-6).covers(park):
            warnings.append(f"{band}: канал покрывает парк частично")
        expected = imagery.resolution if band in BANDS else imagery.scl_resolution
        if grid.crs.is_projected:
            meters = np.asarray(grid.resolution) * grid.crs.linear_units_factor[1]
        else:
            corners = np.asarray(
                [
                    grid.transform @ point
                    for point in (
                        (grid.width / 2, grid.height / 2),
                        (grid.width / 2 + 1, grid.height / 2),
                        (grid.width / 2, grid.height / 2 + 1),
                    )
                ]
            )
            geod = PyprojCRS(grid.crs).get_geod()
            meters = np.abs(
                geod.inv(corners[[0, 0], 0], corners[[0, 0], 1], corners[1:, 0], corners[1:, 1])[2]
            )
        if not np.allclose(meters, expected, rtol=0.02, atol=0):
            warnings.append(
                f"{band}: шаг {meters[0]:.2f} × {meters[1]:.2f} м, ожидается {expected} м"
            )
        finite = np.isfinite(raster.data)
        if band in BANDS:
            calibration = resolve_calibration(
                band,
                raster,
                metadata,
                verified_offset_cog_root=verified_offset_cog_root,
            )
            calibrations[band] = calibration
            if calibration.zero_is_nodata:
                finite &= raster.data != 0
            if not finite.any():
                raise ValueError(f"{band}: канал не содержит спектральных значений")
        else:
            if (raster.scale, raster.offset) != (1, 0):
                raise ValueError("SCL: требуется категориальный растр без scale/offset")
            if not np.isin(raster.data[finite], np.arange(12)).all():
                raise ValueError("SCL: обнаружены коды вне диапазона 0–11")
            if not np.any(finite & (raster.data != 0)):
                warnings.append("SCL не содержит классифицированных пикселей")
    if not common.intersection(park).area:
        raise ValueError("У каналов нет общего покрытия внутри парка")
    if unidentified:
        warnings.append("Сцена и дата указаны только в общем JSON для " + ", ".join(unidentified))
    if len({(cal.scale, cal.offset) for cal in calibrations.values()}) > 1:
        warnings.append("Использованы различные коэффициенты радиометрии для разных каналов")
    if (
        "earth search" in metadata.get("source", "").casefold()
        and metadata.get("provenance", {}).get("earthsearch:boa_offset_applied") is None
        and any(
            cal.offset != 0 and cal.offset_already_applied is None for cal in calibrations.values()
        )
    ):
        warnings.append("У Earth Search отсутствует признак внесения смещения в COG; сверьте STAC")
    return ValidationResult(calibrations, tuple(warnings))
