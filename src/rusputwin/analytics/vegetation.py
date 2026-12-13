"""Расчёт площадей и доли растительности по маске."""

from datetime import date
from pathlib import Path


def calculate_park_statistics(
    prediction_path: Path,
    park_mask_path: Path,
    ndvi_path: Path,
    output_path: Path,
    *,
    park_id: str,
    park_name: str,
    city: str,
    date: date,
    model_name: str,
) -> Path:
    """Вернуть путь к CSV с одной строкой показателей парка.

    prediction_path, park_mask_path и ndvi_path — растры на общей сетке,
    output_path — файл результата. park_id, park_name и city описывают парк,
    date — дата съёмки, model_name — версия метода.
    ValueError возможен при неверных метаданных или несовместимых сетках,
    OSError — при сбое ввода-вывода.
    """
    raise NotImplementedError("Расчёт площадей и доли растительности ещё не реализован.")
