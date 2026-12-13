"""Стабильный связующий ключ между парком и объектом OSM."""

import re
from collections.abc import Iterable
from pathlib import Path

from filelock import FileLock

from rusputwin.data.storage import read_rows, write_rows

OSMKey = tuple[str, int]
FIELDS = ("city_code", "osm_type", "osm_id", "park_id", "created_at")


def assign_park_ids(
    path: Path, city_code: str, keys: Iterable[OSMKey], timestamp: str
) -> dict[OSMKey, str]:
    """Прочитать реестр path, дополнить его ключами (тип, ID OSM) и вернуть park_id.

    Номера выделяются монотонно внутри city_code. ValueError сообщает о дубликатах,
    повреждении реестра или исчерпании номеров. Возможны OSError и Timeout блокировки.
    """
    if not re.fullmatch(r"[A-Z]{3}", city_code):
        raise ValueError("Код города должен состоять из трёх заглавных латинских букв.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(path.with_suffix(".lock"), timeout=60):
        rows = read_rows(path)
        ids = {}
        known_ids = set()
        for row in rows:
            key = row["city_code"], row["osm_type"], int(row["osm_id"])
            park_id = row["park_id"]
            if (
                key in ids
                or park_id in known_ids
                or not re.fullmatch(re.escape(key[0]) + r"_(?!000)[0-9]{3}", park_id)
            ):
                raise ValueError(f"Некорректная запись в реестре парков: {row}")
            ids[key] = park_id
            known_ids.add(park_id)
        serial = max(
            (int(pid[-3:]) for pid in known_ids if pid.startswith(city_code + "_")), default=0
        )
        result = {}
        for osm_type, osm_id in sorted(set(keys)):
            key = city_code, osm_type, osm_id
            if key not in ids:
                serial += 1
                if serial > 999:
                    raise ValueError(f"Исчерпаны номера парков города {city_code}.")
                ids[key] = f"{city_code}_{serial:03d}"
                rows.append(dict(zip(FIELDS, (*key, ids[key], timestamp), strict=True)))
            result[osm_type, osm_id] = ids[key]
        if len(rows) != len(known_ids) or not path.is_file():
            write_rows(path, FIELDS, rows)
        return result
