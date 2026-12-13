"""Командная строка модуля сбора данных."""

import argparse
import logging
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

from filelock import Timeout
from pyproj.exceptions import ProjError
from shapely.errors import GEOSException

from rusputwin.data.pipeline import run_data_pipeline
from rusputwin.utils.config import load_config
from rusputwin.utils.logger import configure_logging

LOGGER = logging.getLogger("rusputwin.data.cli")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Сбор границ парков OSM и окон Sentinel-2 L2A")
    commands = parser.add_subparsers(dest="stage", required=True, title="этапы")
    for stage, help_text in (
        ("parks", "получить границу города и отобрать парки"),
        ("search", "найти сцены и проверить SCL для сохранённых парков"),
        ("download", "подобрать и скачать сцену для сохранённых парков"),
        ("collect", "получить парки, подобрать и скачать сцены"),
    ):
        command = commands.add_parser(stage, help=help_text, description=help_text)
        targets = command.add_mutually_exclusive_group(required=True)
        targets.add_argument("--city", help="город или «город, регион, страна»")
        if stage in ("search", "download"):
            targets.add_argument("--park-id", help="сохранённый идентификатор, например RND_001")
        command.add_argument("--city-code", help="код города из трёх букв A–Z")
        command.add_argument("--region", help="уточнение региона для поиска границы")
        command.add_argument("--country", help="уточнение страны для поиска границы")
        command.add_argument("--osm-id", help="идентификатор границы OSM, например R1285772")
        command.add_argument("--config", type=Path, help="альтернативный файл YAML")
        command.add_argument("--output-dir", type=Path, help="каталог результатов внутри проекта")
        command.add_argument(
            "--force", action="store_true", help="обновить используемые данные из источников"
        )
        if stage in ("parks", "collect"):
            command.add_argument(
                "--min-area", type=float, dest="min_area_ha", help="минимум гектаров"
            )
        if stage != "parks":
            command.add_argument(
                "--date-from", type=date.fromisoformat, help="первая дата YYYY-MM-DD"
            )
            command.add_argument(
                "--date-to", type=date.fromisoformat, help="последняя дата YYYY-MM-DD"
            )
            command.add_argument(
                "--max-cloud-cover", type=float, help="максимум облачности сцены в процентах"
            )
            command.add_argument(
                "--max-park-cloud-cover",
                type=float,
                help="максимум облаков и теней над парком в процентах",
            )
            command.add_argument(
                "--preferred-resolution", type=int, help="предпочтительное разрешение, м"
            )
            command.add_argument("--buffer-meters", type=float, help="запас вокруг парка, м")
            command.add_argument(
                "--search-geometry", choices=("polygon", "bbox"), help="область поиска STAC"
            )
            command.add_argument("--limit", type=int, help="число парков на спутниковом этапе")
            command.add_argument(
                "--dry-run", action="store_true", help="поиск и SCL без сохранения GeoTIFF"
            )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Разобрать argv и выполнить этап. Код 1 означает ошибку этапа или парка."""
    args = vars(_parser().parse_args(argv))
    try:
        config = load_config(args.pop("config"))
        configure_logging(config.logging)
        overrides = {}
        for key in (
            "date_from",
            "date_to",
            "min_area_ha",
            "max_cloud_cover",
            "max_park_cloud_cover",
            "preferred_resolution",
            "search_geometry",
            "buffer_meters",
        ):
            value = args.pop(key, None)
            if value is not None:
                overrides[key] = value
        config = replace(config, collection=replace(config.collection, **overrides))
        for key in ("city", "city_code", "region", "country", "osm_id", "park_id"):
            if key in args and args[key] is None:
                args[key] = ""
        summary = run_data_pipeline(config, **args)
    except (OSError, ValueError, LookupError, GEOSException, ProjError, Timeout) as exc:
        if LOGGER.hasHandlers():
            LOGGER.error("%s", exc)
        else:
            print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    LOGGER.info(
        "Парков найдено %d, отобрано %d, исключено %d. Сцен загружено %d, из кэша %d. Ошибок %d.",
        summary["found_parks"],
        summary["selected_parks"],
        summary["excluded_parks"],
        summary["downloaded_scenes"],
        summary["cached_scenes"],
        summary["error_count"],
    )
    return int(summary["error_count"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
