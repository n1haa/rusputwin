"""Подготовка общей таблицы для сравнения парков и городов."""

from collections.abc import Iterable
from pathlib import Path


def collect_park_statistics(park_tables: Iterable[Path], output_path: Path) -> Path:
    """Объединить CSV парков в общую таблицу той же схемы и вернуть её путь.

    park_tables — результаты расчёта по парку, дате и методу, output_path —
    путь к таблице для фильтрации и сравнения городов в приложении.
    ValueError возможен при неверной схеме или дублировании ключей,
    OSError — при сбое ввода-вывода.
    """
    raise NotImplementedError("Сбор общей таблицы показателей ещё не реализован.")
