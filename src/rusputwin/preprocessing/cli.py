"""Команды предобработки локальных сцен Sentinel-2."""

import argparse
import logging
from dataclasses import replace
from datetime import date
from pathlib import Path

from rusputwin.utils.config import ProjectConfig, load_config
from rusputwin.utils.logger import configure_logging
from rusputwin.utils.paths import ProjectPaths, project_root

from .export import copy_file
from .pipeline import Layout, discover_scenes, run_batch
from .validation import PARK_ID, SCENE_ID

LOG = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Предобработка локальных снимков Sentinel-2.")
    parser.add_argument("--config", type=Path, help="Путь к YAML")
    commands = parser.add_subparsers(dest="action", required=True)
    for action, description in (
        ("run", "Обработать снимки"),
        ("validate", "Проверить наличие, геопривязку и метаданные исходных файлов"),
        ("annotations", "Собрать комплект разметки из готовых результатов"),
    ):
        command = commands.add_parser(action, help=description, description=description)
        command.add_argument("--config", type=Path, default=argparse.SUPPRESS, help="Путь к YAML")
        command.add_argument("--input-dir", type=Path, help="Каталог данных с raw и boundaries")
        command.add_argument("--output-dir", type=Path, help="Корень результатов эксперимента")
        command.add_argument(
            "--synthetic", action="store_true", help="Выбрать синтетические данные"
        )
        selector = command.add_mutually_exclusive_group()
        selector.add_argument("--park-id", help="Идентификатор парка, например RND_001")
        selector.add_argument("--city", help="Код города, например RND")
        selector.add_argument("--all", action="store_true", help="Выбрать все доступные сцены")
        command.add_argument("--date", type=date.fromisoformat, help="Дата съёмки YYYY-MM-DD")
        command.add_argument("--scene-id", help="Идентификатор спутниковой сцены")
        command.add_argument("--dry-run", action="store_true", help="Проверить входы без записи")
        if action == "run":
            command.add_argument("--force", action="store_true", help="Пересчитать готовые сцены")
            command.add_argument(
                "--no-preview", action="store_true", help="Пропустить создание PNG"
            )
    return parser


def _layout(args: argparse.Namespace, config: ProjectConfig, root: Path) -> Layout:
    paths = ProjectPaths.from_config(config.paths, root=root).directories
    synthetic = paths["samples"] / "synthetic"
    if args.input_dir:
        supplied = args.input_dir.resolve()
        if (supplied / "raw").is_dir():
            raw, boundaries = supplied / "raw", supplied / "boundaries"
        else:
            raw, boundaries = supplied, supplied.parent / "boundaries"
    elif args.synthetic:
        raw, boundaries = synthetic / "raw", synthetic / "boundaries"
    else:
        raw, boundaries = paths["raw"], paths["boundaries"]
    out = args.output_dir.resolve() if args.output_dir else synthetic if args.synthetic else None
    if out is not None:
        return Layout(
            root,
            raw,
            boundaries,
            out / "processed",
            out / "annotations",
            out / "figures" / "preprocessing",
            out / "tables",
            args.synthetic,
        )
    return Layout(
        root,
        raw,
        boundaries,
        paths["processed"],
        paths["annotations"],
        paths["figures"] / "preprocessing",
        paths["tables"],
    )


def main(argv: list[str] | None = None) -> int:
    """Запустить CLI. Код 1 означает ошибку хотя бы одной сцены или пустой выбор."""
    parser = _parser()
    args = parser.parse_args(argv)
    if not any((args.all, args.park_id, args.city, args.synthetic, args.date, args.scene_id)):
        parser.error("Укажите --park-id, --city, --all, --date, --scene-id или --synthetic")
    if args.park_id and not PARK_ID.fullmatch(args.park_id):
        parser.error("--park-id должен иметь вид RND_001")
    if args.city and (len(args.city) != 3 or not args.city.isascii() or not args.city.isalpha()):
        parser.error("--city должен содержать три латинские буквы")
    if args.scene_id and not SCENE_ID.fullmatch(args.scene_id):
        parser.error("--scene-id может содержать ASCII-буквы, цифры, дефис и подчёркивание")
    try:
        config = load_config(args.config)
        configure_logging(config.logging)
        no_preview = getattr(args, "no_preview", False)
        if no_preview:
            preprocess = config.preprocessing
            config = replace(
                config,
                preprocessing=replace(
                    preprocess,
                    output=replace(preprocess.output, save_previews=False),
                ),
            )
        layout = _layout(args, config, project_root())
        scenes = discover_scenes(
            layout,
            park_id=args.park_id,
            city=args.city.upper() if args.city else None,
            day=args.date.isoformat() if args.date else None,
            scene_id=args.scene_id,
        )
        if not scenes:
            LOG.error("Сцены по заданным условиям не найдены в %s", layout.raw)
        rows, summary = run_batch(
            scenes,
            layout,
            config,
            action=args.action,
            force=getattr(args, "force", False),
            dry_run=args.dry_run,
        )
        if (
            args.action == "run"
            and args.synthetic
            and not args.input_dir
            and not args.output_dir
            and not args.dry_run
            and config.preprocessing.output.save_previews
        ):
            for row in rows:
                if row["scene_id"] == "SYN_PARTIAL" and row["status"] in ("processed", "cached"):
                    source = (
                        layout.figures
                        / row["park_id"]
                        / row["date"]
                        / row["scene_id"]
                        / "comparison.png"
                    )
                    demo = (
                        layout.root
                        / config.paths["figures"]
                        / "preprocessing"
                        / "demo_pipeline.png"
                    )
                    if row["status"] == "processed" or not demo.is_file():
                        copy_file(source, demo)
        return int(not scenes or summary["errors"] > 0)
    except (OSError, ValueError) as exc:
        LOG.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
