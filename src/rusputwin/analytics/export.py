"""Проверка и экспорт итоговых показателей для frontend по пункту 4.9."""

from collections.abc import Iterable
from datetime import date
from math import isclose
from pathlib import Path
from sys import float_info
from typing import TYPE_CHECKING

from rusputwin.analytics.catalog import read_parks
from rusputwin.data.storage import save_json

if TYPE_CHECKING:
    from rusputwin.analytics.statistics import ParkStatistics

FIELDS = {
    "id",
    "city",
    "name",
    "date",
    "threshold",
    "area_ha",
    "green_ha",
    "other_ha",
    "missing_ha",
    "green_pct",
    "mean_ndvi",
    "coverage_pct",
}
NULLABLE_FIELDS = ("green_ha", "other_ha", "green_pct", "mean_ndvi")


def _number(row: dict, field: str, minimum: float, maximum: float = float_info.max) -> float:
    value = row[field]
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not minimum <= value <= maximum
    ):
        raise ValueError(f"Парк {row['id']!r}: некорректное значение {field}={value!r}")
    return value


def validate_parks_json(payload: object, parks_csv: Path) -> None:
    """Проверить структуру и значения массива по составу и метаданным реестра парков."""
    parks = read_parks(parks_csv)
    if not isinstance(payload, list):
        raise ValueError("В JSON ожидается массив парков")

    seen: set[str] = set()
    for row in payload:
        if not isinstance(row, dict) or row.keys() != FIELDS:
            raise ValueError(f"Строка JSON №{len(seen) + 1}: неверный набор полей")
        park_id = row["id"]
        if not isinstance(park_id, str) or park_id not in parks:
            raise ValueError(f"Парк {park_id!r} отсутствует в {parks_csv}")
        if park_id in seen:
            raise ValueError(f"Повторяющийся id в JSON: {park_id!r}")
        seen.add(park_id)
        park = parks[park_id]
        if (row["city"], row["name"]) != (park.city, park.name):
            raise ValueError(f"Парк {park_id!r}: город или название отличается от реестра")
        day = row["date"]
        try:
            if not isinstance(day, str) or date.fromisoformat(day).isoformat() != day:
                raise ValueError
        except ValueError as exc:
            raise ValueError(
                f"Парк {park_id!r}: ожидается дата YYYY-MM-DD, получено {day!r}"
            ) from exc

        _number(row, "threshold", 0, 1)
        area = _number(row, "area_ha", 0)
        missing = _number(row, "missing_ha", 0)
        coverage = _number(row, "coverage_pct", 0, 100)
        if coverage == 0:
            if any(row[field] is not None for field in NULLABLE_FIELDS):
                raise ValueError(f"Парк {park_id!r}: при нулевом покрытии ожидается null")
            total = missing
        else:
            green = _number(row, "green_ha", 0)
            other = _number(row, "other_ha", 0)
            _number(row, "green_pct", 0, 100)
            _number(row, "mean_ndvi", -1, 1)
            total = green + other + missing
        if not isclose(area, total, rel_tol=1e-12):
            raise ValueError(f"Парк {park_id!r}: сумма площадей {total} га вместо {area} га")

    absent = parks.keys() - seen
    if absent:
        raise ValueError(f"В JSON отсутствуют парки {', '.join(sorted(absent))}")


def export_parks_json(
    results: Iterable["ParkStatistics"], parks_csv: Path, output_path: Path
) -> Path:
    """Сохранить полный проверенный массив атомарно и вернуть путь к JSON."""
    payload = []
    for result in results:
        summary = result.summary
        payload.append(
            {
                "id": summary.park_id,
                "city": summary.city,
                "name": summary.park_name,
                "date": summary.date,
                "threshold": result.threshold,
                "area_ha": summary.area_ha,
                "green_ha": summary.green_ha,
                "other_ha": summary.other_ha,
                "missing_ha": summary.missing_ha,
                "green_pct": summary.green_pct,
                "mean_ndvi": summary.mean_ndvi,
                "coverage_pct": summary.coverage_pct,
            }
        )
    validate_parks_json(payload, parks_csv)
    return save_json(output_path, payload)
