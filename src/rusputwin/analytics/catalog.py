"""Чтение реестров парков и сцен без зависимости от растровых модулей."""

import csv
from dataclasses import dataclass
from pathlib import Path

PROJECT_PARK_COUNT = 6


@dataclass(frozen=True)
class Park:
    id: str
    city: str
    name: str


def _read_catalog(
    path: Path, fields: tuple[str, ...], optional: tuple[str, ...] = ()
) -> list[dict[str, str]]:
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
                rows.append(values | {field: row.get(field, "").strip() for field in optional})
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
