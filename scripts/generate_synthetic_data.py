"""Создать локальные образцы Sentinel-2 для инженерной проверки."""

import argparse
from pathlib import Path

from rusputwin.preprocessing.synthetic import generate_synthetic_data
from rusputwin.utils.config import load_config
from rusputwin.utils.paths import project_root


def main() -> None:
    """Запустить генератор с настройками из файла проекта."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Путь к YAML")
    parser.add_argument("--output-dir", type=Path, help="Отдельный корень синтетического набора")
    parser.add_argument("--edge-cases", action="store_true", help="Создать пограничные сценарии")
    args = parser.parse_args()
    settings = load_config(args.config)
    directory = args.output_dir or project_root() / settings.paths["samples"] / "synthetic"
    scenes = generate_synthetic_data(directory, settings.synthetic, edge_cases=args.edge_cases)
    print(f"Создано синтетических сцен: {len(scenes)}. Каталог: {directory}")


if __name__ == "__main__":
    main()
