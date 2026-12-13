"""Оценка пиксельных прогнозов и ошибки доли растительности."""

from collections.abc import Iterable
from pathlib import Path


def evaluate_pixel_metrics(
    truth_path: Path, prediction_paths: Iterable[Path]
) -> dict[Path, dict[str, float | None]]:
    """Вернуть precision, recall, f1 и iou для класса 1 для каждого прогноза.

    truth_path — эталонная маска, prediction_paths — маски сравниваемых методов
    на той же сетке. Метрики считаются на общем наборе пригодных размеченных пикселей.
    ValueError возможен при несовпадающих сетках или пустом наборе, OSError — при чтении.
    """
    raise NotImplementedError("Оценка качества пиксельной классификации ещё не реализована.")


def vegetation_share_mae(errors_by_park: dict[str, float]) -> float:
    """Усреднить ошибки доли в процентных пунктах с одинаковым весом каждого парка.

    errors_by_park сопоставляет park_id и разность долей прогноза и эталона,
    измеренных на одних пикселях. Возвращает MAE в процентных пунктах.
    ValueError возможен при отсутствии парков или некорректной разности.
    """
    raise NotImplementedError("Расчёт MAE по паркам ещё не реализован.")
