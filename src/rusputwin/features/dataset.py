"""Сбор размеченных пикселей и разделение по паркам."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from rusputwin.utils.config import SplitConfig


@dataclass(frozen=True)
class AnnotatedScene:
    """Метаданные и пути к трём совмещённым растрам одной сцены парка."""

    park_id: str
    city: str
    scene_id: str
    date: date
    reflectance_path: Path
    ndvi_path: Path
    annotation_path: Path


def build_dataset(
    scenes: Iterable[AnnotatedScene],
    output_path: Path,
    *,
    split: SplitConfig,
    random_state: int,
    split_assignments: Mapping[str, str] | None = None,
) -> Path:
    """Собрать признаки и метки, назначить выборку каждому park_id и вернуть путь к CSV.

    scenes — размеченные сцены, output_path — путь к датасету, split — целевые
    доли парков, random_state — зерно воспроизводимого разбиения.
    split_assignments хранит ранее назначенные группы по park_id при добавлении дат.
    ValueError возможен при несовпадении сеток, нехватке парков или меток,
    OSError — при сбое ввода-вывода.
    """
    raise NotImplementedError("Сбор датасета и разделение по паркам ещё не реализованы.")
