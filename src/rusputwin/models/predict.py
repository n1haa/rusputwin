"""Пиксельный прогноз по обученной модели."""

from pathlib import Path


def predict_vegetation_mask(
    model_path: Path, reflectance_path: Path, ndvi_path: Path, output_path: Path
) -> Path:
    """Вернуть путь к GeoTIFF с классами 0/1/255 на сетке снимка парка.

    model_path — доверенный артефакт Joblib, reflectance_path и ndvi_path —
    совмещённые признаки, output_path — путь к прогнозу.
    ValueError возможен при несовпадении схемы признаков, модели или сеток,
    OSError — при сбое ввода-вывода.
    """
    raise NotImplementedError("Пиксельный прогноз Random Forest ещё не реализован.")
