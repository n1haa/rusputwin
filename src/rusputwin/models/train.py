"""Обучение и сохранение Random Forest."""

from pathlib import Path

from rusputwin.utils.config import RandomForestConfig


def train_random_forest(
    dataset_path: Path, output_path: Path, *, settings: RandomForestConfig, random_state: int
) -> Path:
    """Обучить модель на split=train и вернуть путь к артефакту Joblib.

    dataset_path — CSV с признаками и метками, output_path — путь
    модели, settings — параметры леса, random_state — зерно обучения.
    ValueError возможен при ошибке схемы, разбиения или нехватке классов в train,
    OSError — при сбое чтения или записи.
    """
    raise NotImplementedError("Обучение Random Forest ещё не реализовано.")
