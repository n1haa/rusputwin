"""Посчитать показатели парков и выгрузить JSON для frontend."""

import argparse
import json
from pathlib import Path

from filelock import FileLock

from rusputwin.analytics.export import export_parks_json, validate_parks_json
from rusputwin.analytics.statistics import PROJECT_PARK_COUNT, summarize_parks

ROOT = Path(__file__).resolve().parents[1]


def _format(value: float | None, precision: int = 2) -> str:
    return "—" if value is None else f"{value:.{precision}f}"


def _print_table(rows: list[dict]) -> None:
    table = [
        (
            "Город",
            "Парк",
            "Дата",
            "Всего, га",
            "Зелень, га",
            "Прочее, га",
            "Пропуски, га",
            "Зелень, %",
            "NDVI",
            "Покрытие, %",
        ),
        *(
            (
                row["city"],
                row["name"],
                row["date"],
                _format(row["area_ha"]),
                _format(row["green_ha"]),
                _format(row["other_ha"]),
                _format(row["missing_ha"]),
                _format(row["green_pct"]),
                _format(row["mean_ndvi"], 4),
                _format(row["coverage_pct"]),
            )
            for row in rows
        ),
    ]
    widths = [max(map(len, column)) for column in zip(*table, strict=True)]
    for row in table:
        cells = [
            cell.ljust(width) if index < 3 else cell.rjust(width)
            for index, (cell, width) in enumerate(zip(row, widths, strict=True))
        ]
        print("  ".join(cells).rstrip())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="использовать синтетический набор")
    args = parser.parse_args()

    input_root = ROOT
    output = ROOT / "frontend/data/parks.json"
    threshold = None
    try:
        if args.demo:
            from generate_analytics_samples import THRESHOLD, generate_samples

            print("Тестовый режим. Используются синтетические данные.", flush=True)
            input_root = ROOT / "data/samples/analytics"
            output = ROOT / "frontend/data/parks.demo.json"
            if not input_root.exists():
                generate_samples(input_root)
            threshold = float(str(THRESHOLD))
        parks_csv = input_root / "data/parks.csv"
        with FileLock(input_root / "results/tables/.ndvi.lock"):
            results = summarize_parks(
                input_root, demo_threshold=threshold, expected_count=PROJECT_PARK_COUNT
            )
            export_parks_json(results, parks_csv, output)
            with output.open(encoding="utf-8") as handle:
                rows = json.load(handle)
            validate_parks_json(rows, parks_csv)
    except (OSError, ValueError) as exc:
        mode = "тестовый" if args.demo else "реальный"
        parser.exit(1, f"Ошибка аналитики ({mode} режим): {exc}\n")

    print(f"JSON записан и проверен. Парков: {len(rows)}. Файл: {output.relative_to(ROOT)}")
    _print_table(rows)


if __name__ == "__main__":
    main()
