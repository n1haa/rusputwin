"""Подготовить NDVI, маски растительности и изображения парков."""

import argparse
import csv
import os
import sys
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from filelock import FileLock
from rasterio.errors import RasterioError

from rusputwin.analytics.export import export_parks_json
from rusputwin.analytics.statistics import (
    PROJECT_PARK_COUNT,
    read_park_scenes,
    read_parks,
    summarize_parks,
)
from rusputwin.data.storage import write_rows
from rusputwin.features.ndvi import (
    MASK_NODATA,
    NDVI_NODATA,
    calculate_ndvi,
    classify_ndvi_values,
)
from rusputwin.features.ndvi_inputs import ParkInputs, load_park
from rusputwin.features.ndvi_preview import CHECK_THRESHOLDS, export_comparison, export_images
from rusputwin.preprocessing.loader import Grid
from rusputwin.preprocessing.raster_io import save_mask, save_processed_image
from rusputwin.utils.config import NdviConfig

ROOT = Path(__file__).resolve().parents[1]
CHECK_FIELDS = ("park_id", "threshold", "valid_pixels", "green_pixels", "other_pixels", "green_pct")


def _verify_raster(path: Path, expected: np.ndarray, grid: Grid, nodata: int) -> None:
    with rasterio.open(path) as source:
        actual_grid = Grid(source.crs, source.transform, source.width, source.height)
        if (
            actual_grid != grid
            or source.count != 1
            or source.dtypes[0] != expected.dtype.name
            or source.nodata != nodata
        ):
            raise ValueError(f"{path}: неверная сетка, тип или NoData")
        values = source.read(1, masked=True)
        if not np.array_equal(values.data, expected) or not np.array_equal(
            np.ma.getmaskarray(values), expected == nodata
        ):
            raise ValueError(f"{path}: записанные значения или NoData отличаются от расчёта")


def _write_rasters(
    folder: Path, park: ParkInputs, ndvi: np.ndarray, mask: np.ndarray, threshold: float
) -> None:
    valid = np.isfinite(ndvi)
    if (
        np.any(valid & ~park.inside)
        or not np.isin(mask, (0, 1, MASK_NODATA)).all()
        or not np.array_equal(valid, mask != MASK_NODATA)
    ):
        raise ValueError("NDVI, коды маски и контур парка расходятся")
    values = np.where(valid, ndvi, np.float32(NDVI_NODATA))
    ndvi_path = save_processed_image(
        folder / "ndvi.tif", values, park.grid, ("NDVI",), nodata=NDVI_NODATA, tags=park.tags
    )
    mask_path = save_processed_image(
        folder / "mask.tif",
        mask,
        park.grid,
        ("vegetation",),
        nodata=MASK_NODATA,
        tags=park.tags | {"threshold": str(threshold)},
    )
    _verify_raster(ndvi_path, values, park.grid, NDVI_NODATA)
    _verify_raster(mask_path, mask, park.grid, MASK_NODATA)
    save_mask(folder / "park.tif", park.inside, park.grid, tags=park.tags)


def _compare(folder: Path, park_id: str, park: ParkInputs, ndvi: np.ndarray) -> list[dict]:
    masks = [classify_ndvi_values(ndvi, threshold) for threshold in CHECK_THRESHOLDS]
    valid = int(np.count_nonzero(np.isfinite(ndvi)))
    rows = []
    previous_green = valid
    for threshold, mask in zip(CHECK_THRESHOLDS, masks, strict=True):
        green = int(np.count_nonzero(mask == 1))
        other = int(np.count_nonzero(mask == 0))
        if green + other != valid or green > previous_green:
            raise ValueError("При смене порога изменилось покрытие или выросла доля зелени")
        previous_green = green
        rows.append(
            {
                "park_id": park_id,
                "threshold": threshold,
                "valid_pixels": valid,
                "green_pixels": green,
                "other_pixels": other,
                "green_pct": 100 * green / valid if valid else None,
            }
        )
    export_comparison(folder, park, masks)
    return rows


def _process(
    args: argparse.Namespace,
    stage: Path | None,
    park_id: str,
    scenes: list[dict[str, str]],
) -> list[dict]:
    park = load_park(args.root, park_id, scenes, synthetic=args.synthetic)
    if stage is None:
        print(f"{park_id} — входные файлы проверены")
        return []
    ndvi, invalid = calculate_ndvi(
        park.bands["B08"], park.bands["B04"], park.valid, epsilon=args.epsilon
    )
    outside = np.isfinite(ndvi) & ((ndvi < -1) | (ndvi > 1))
    ndvi[outside] = np.nan
    valid = int(np.count_nonzero(np.isfinite(ndvi)))
    print(
        f"{park_id} — внутри: {park.inside.sum()}, пригодно: {valid}, "
        f"сумма каналов или результат непригодны: {np.count_nonzero(park.valid & invalid)}, "
        f"NDVI вне диапазона: {outside.sum()}"
    )
    if not valid:
        print(f"{park_id} — нет пригодных пикселей, требуется другая сцена")
    if args.compare_thresholds:
        return _compare(stage / "results/threshold_check" / park_id, park_id, park, ndvi)
    mask = classify_ndvi_values(ndvi, args.threshold)
    _write_rasters(stage / "results" / park_id, park, ndvi, mask, args.threshold)
    export_images(stage / "frontend/images" / park_id, park, ndvi, mask)
    print(f"{park_id} — порог {args.threshold}, зелень: {np.count_nonzero(mask == 1)} пикселей")
    return []


def _process_batch(
    args: argparse.Namespace, scenes: dict[str, list[dict[str, str]]], stage: Path | None
) -> tuple[int, list[dict]]:
    succeeded = 0
    rows = []
    for park_id, chosen in scenes.items():
        try:
            rows.extend(_process(args, stage, park_id, chosen))
            succeeded += 1
        except (OSError, RasterioError, ValueError, csv.Error) as exc:
            print(f"{park_id} — {exc}", file=sys.stderr)
    print(f"Парков успешно проверено и обработано в выбранном режиме: {succeeded} из {len(scenes)}")
    return succeeded, rows


def _publish(stage: Path, root: Path) -> None:
    """Заменить готовые файлы, опубликовать JSON последним и откатить сбой записи."""
    outputs = sorted(
        (path for path in stage.rglob("*") if path.is_file()),
        key=lambda path: (path.suffix == ".json", path),
    )
    backups = stage / "backups"
    published = []
    try:
        for source in outputs:
            relative = source.relative_to(stage)
            target, backup = root / relative, backups / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_file():
                backup.parent.mkdir(parents=True, exist_ok=True)
                copy2(target, backup)
            os.replace(source, target)
            published.append((target, backup))
    except OSError:
        for target, backup in reversed(published):
            if backup.is_file():
                os.replace(backup, target)
            else:
                target.unlink()
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=ROOT, help="корень проекта или тестовых данных"
    )
    parser.add_argument("--park", help="id одного парка из data/parks.csv")
    parser.add_argument("--threshold", type=float, default=0.3, help="порог NDVI от 0 до 1")
    parser.add_argument(
        "--epsilon", type=float, default=NdviConfig.epsilon, help="допуск для суммы каналов"
    )
    parser.add_argument(
        "--synthetic", action="store_true", help="обработать помеченные тестовые данные"
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check-inputs", action="store_true", help="проверить входы без записи")
    modes.add_argument(
        "--compare-thresholds", action="store_true", help="сравнить пороги 0.2, 0.3 и 0.4"
    )
    args = parser.parse_args(argv)
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold должен быть числом от 0 до 1")
    if not np.isfinite(args.epsilon) or args.epsilon <= 0:
        parser.error("--epsilon должен быть конечным положительным числом")

    args.root = args.root.resolve()
    catalog = args.root / "data/parks.csv"
    try:
        parks = read_parks(catalog)
        scenes = read_park_scenes(args.root / "data/scenes.csv", parks)
        if args.park is not None:
            if args.park not in parks:
                raise ValueError(f"{catalog}: неизвестный парк {args.park!r}")
            scenes = {args.park: scenes[args.park]}
        if args.check_inputs:
            succeeded, _ = _process_batch(args, scenes, None)
            return int(succeeded != len(scenes))

        lock = FileLock(args.root / "results/tables/.ndvi.lock")
        with lock, TemporaryDirectory(prefix=".ndvi-", dir=args.root) as temporary:
            stage = Path(temporary)
            succeeded, rows = _process_batch(args, scenes, stage)
            if succeeded != len(scenes):
                return 1
            if args.compare_thresholds:
                folder = stage / "results/threshold_check"
                if args.park:
                    folder /= args.park
                write_rows(folder / "thresholds.csv", CHECK_FIELDS, rows)
            elif args.park is None:
                statistics = summarize_parks(
                    args.root,
                    demo_threshold=args.threshold if args.synthetic else None,
                    expected_count=None if args.synthetic else PROJECT_PARK_COUNT,
                    results_dir=stage / "results",
                )
                output = "parks.demo.json" if args.synthetic else "parks.json"
                export_parks_json(statistics, catalog, stage / "frontend/data" / output)
            _publish(stage, args.root)
    except (OSError, RasterioError, ValueError, csv.Error) as exc:
        print(f"Ошибка этапа NDVI: {exc}", file=sys.stderr)
        return 1
    print("Результаты записаны")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
