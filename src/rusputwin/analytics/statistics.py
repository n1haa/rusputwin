"""Подготовка общей таблицы для сравнения парков и городов."""

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import rasterio

from rusputwin.analytics.vegetation import ParkSummary, summarize_park


@dataclass(frozen=True)
class Park:
    id: str
    city: str
    name: str


@dataclass(frozen=True)
class ParkStatistics:
    summary: ParkSummary
    threshold: float


def _read_catalog(path: Path, fields: tuple[str, ...]) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Не найден входной реестр {path}")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        try:
            header = reader.fieldnames or []
            missing = set(fields).difference(header)
            if missing:
                raise ValueError(f"{path}: отсутствуют столбцы {', '.join(sorted(missing))}")
            if len(set(header)) != len(header):
                raise ValueError(f"{path}: повторяющиеся имена столбцов")
            rows = []
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"{path}, строка {reader.line_num}: неверное число столбцов")
                values = {field: row[field].strip() for field in fields}
                if not all(values.values()):
                    raise ValueError(f"{path}, строка {reader.line_num}: пустые обязательные поля")
                rows.append(values)
        except csv.Error as exc:
            raise ValueError(f"{path}, строка {reader.line_num}: некорректный CSV ({exc})") from exc
    if not rows:
        raise ValueError(f"{path}: нет записей")
    return rows


def read_parks(path: Path) -> dict[str, Park]:
    """Прочитать каталог парков в порядке строк CSV с проверкой идентификаторов."""
    parks: dict[str, Park] = {}
    for row in _read_catalog(path, ("id", "city", "name")):
        park = Park(**row)
        if park.id in parks:
            raise ValueError(f"{path}: повторяющийся id {park.id!r}")
        if park.id in {".", ".."} or any(separator in park.id for separator in "/\\:\x00"):
            raise ValueError(f"{path}: id {park.id!r} нельзя использовать как имя каталога")
        parks[park.id] = park
    return parks


def _read_scene_dates(path: Path, parks: dict[str, Park]) -> dict[str, str]:
    dates: dict[str, str] = {}
    scenes: set[tuple[str, str]] = set()
    for row in _read_catalog(path, ("park_id", "scene_id", "date")):
        park_id, scene_id, date = row["park_id"], row["scene_id"], row["date"]
        if park_id not in parks:
            raise ValueError(f"{path}: парк {park_id!r} отсутствует в parks.csv")
        key = (park_id, scene_id)
        if key in scenes:
            raise ValueError(f"{path}: повторяющаяся пара парк/сцена {key}")
        scenes.add(key)
        if dates.setdefault(park_id, date) != date:
            raise ValueError(f"{path}: для парка {park_id!r} указаны разные даты съёмки")
    missing = parks.keys() - dates.keys()
    if missing:
        raise ValueError(f"{path}: отсутствуют сцены для парков {', '.join(sorted(missing))}")
    return dates


def _read_threshold(
    park_path: Path, mask_path: Path, ndvi_path: Path, *, demo_threshold: float | None
) -> float:
    mask_tags = {}
    for path in (park_path, mask_path, ndvi_path):
        with rasterio.open(path) as source:
            tags = source.tags()
        synthetic = tags.get("synthetic", "").strip().lower() in {"true", "yes", "1"}
        if synthetic != (demo_threshold is not None):
            raise ValueError(f"{path}: признак синтетических данных не соответствует режиму")
        if path == mask_path:
            mask_tags = tags

    value = mask_tags.get("threshold", demo_threshold)
    try:
        threshold = float(value)
        if not 0 <= threshold <= 1:
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{mask_path}: требуется фактический порог в теге threshold (от 0 до 1)"
        ) from exc
    return threshold


def summarize_parks(
    root: Path, *, demo_threshold: float | None = None, expected_count: int | None = None
) -> list[ParkStatistics]:
    """Посчитать все парки из data/parks.csv в порядке реестра.

    Для реальных данных порог берётся из тега threshold маски. Синтетические
    растры допускаются при переданном пороге генератора. expected_count задаёт
    отдельную проверку размера набора для итогового проекта.
    """
    parks = read_parks(root / "data/parks.csv")
    if expected_count is not None and len(parks) != expected_count:
        raise ValueError(
            f"В data/parks.csv ожидается {expected_count} парков, найдено {len(parks)}"
        )
    dates = _read_scene_dates(root / "data/scenes.csv", parks)

    rasters = {
        park_id: (
            root / "data/processed" / park_id / "park.tif",
            root / "results" / park_id / "mask.tif",
            root / "results" / park_id / "ndvi.tif",
        )
        for park_id in parks
    }
    missing = [str(path) for paths in rasters.values() for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Отсутствуют входные растры:\n  " + "\n  ".join(missing))

    results = []
    for park in parks.values():
        paths = rasters[park.id]
        threshold = _read_threshold(*paths, demo_threshold=demo_threshold)
        if results and threshold != results[0].threshold:
            raise ValueError(f"Парк {park.id!r}: порог {threshold} отличается от общего порога")
        summary = summarize_park(
            *paths,
            park_id=park.id,
            park_name=park.name,
            city=park.city,
            date=dates[park.id],
            threshold=threshold,
        )
        results.append(ParkStatistics(summary, threshold))
    return results


def collect_park_statistics(park_tables: Iterable[Path], output_path: Path) -> Path:
    """Объединить CSV парков в общую таблицу той же схемы и вернуть её путь.

    park_tables — результаты расчёта по парку, дате и методу, output_path —
    путь к таблице для фильтрации и сравнения городов в приложении.
    ValueError возможен при неверной схеме или дублировании ключей,
    OSError — при сбое ввода-вывода.
    """
    raise NotImplementedError("Сбор общей таблицы показателей ещё не реализован.")
