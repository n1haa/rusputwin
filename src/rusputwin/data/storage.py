"""Атомарная запись и чтение артефактов сбора."""

import csv
import json
import os
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


@contextmanager
def atomic_path(path: Path) -> Iterator[Path]:
    """Дать временный путь рядом с path и заменить файл после успешной записи.

    OSError передаётся вызывающему коду, временный файл удаляется при сбое.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix + ".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path: Path, payload: Any) -> Path:
    """Записать JSON в UTF-8 по path и вернуть путь. Возможны ValueError и OSError."""
    with atomic_path(path) as temporary, temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    return path


def read_rows(path: Path) -> list[dict[str, str]]:
    """Прочитать таблицу UTF-8 или вернуть пустой список для отсутствующей таблицы."""
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    except FileNotFoundError:
        return []


def write_rows(path: Path, fields: tuple[str, ...], rows: Iterable[dict[str, Any]]) -> Path:
    """Атомарно записать rows с колонками fields и вернуть path. Возможен OSError."""
    with atomic_path(path) as temporary, temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path
