"""Создать синтетические входы этапа статистики для шести парков."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from numpy.typing import NDArray
from rasterio.transform import Affine

SAMPLE_ROOT = Path(__file__).resolve().parents[1] / "data/samples/analytics"
SEED = 2026
THRESHOLD = np.float32(0.3)
NDVI_NODATA = -9999
MASK_NODATA = 255
ROSTOV = "Ростов-на-Дону"
KRASNODAR = "Краснодар"


@dataclass(frozen=True)
class Sample:
    park_id: str
    city: str
    name: str
    date: str
    rows: int
    columns: int
    green: int
    other: int


SAMPLES = (
    Sample("ros_ostrovsky", ROSTOV, "Парк им. Островского", "2026-07-15", 10, 12, 108, 12),
    Sample("ros_revolution", ROSTOV, "Парк Октябрьской Революции", "2026-07-15", 10, 10, 48, 52),
    Sample("ros_druzhba", ROSTOV, "Парк «Дружба»", "2026-07-15", 8, 10, 12, 68),
    Sample("kr_chistyakov", KRASNODAR, "Чистяковская роща", "2026-07-17", 10, 10, 60, 20),
    Sample("kr_sun", KRASNODAR, "Парк «Солнечный остров»", "2026-07-17", 8, 12, 0, 96),
    Sample("kr_krasnodar", KRASNODAR, "Парк «Краснодар»", "2026-07-17", 12, 12, 144, 0),
)


def write_raster(
    path: Path,
    data: NDArray,
    transform: Affine,
    tags: dict[str, str],
    nodata: int | None = None,
) -> None:
    """Записать одноканальный GeoTIFF с заданной сеткой и NoData."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype=data.dtype,
        crs="EPSG:32637",
        transform=transform,
        nodata=nodata,
    ) as raster:
        raster.write(data, 1)
        raster.update_tags(**tags)


def write_sample(
    directory: Path, sample: Sample, index: int, random: np.random.Generator, scene_id: str
) -> None:
    """Создать контур с рамкой фона и перемешать значения NDVI внутри него."""
    shape = (sample.rows + 2, sample.columns + 2)
    park = np.zeros(shape, dtype=np.uint8)
    park[1:-1, 1:-1] = 1
    missing = sample.rows * sample.columns - sample.green - sample.other
    values = np.array(
        [0.50, 0.75] * (sample.green // 2)
        + [-0.50, -0.25, 0.00, THRESHOLD] * (sample.other // 4)
        + [NDVI_NODATA] * missing,
        dtype=np.float32,
    )
    random.shuffle(values)
    ndvi = np.full(shape, NDVI_NODATA, dtype=np.float32)
    ndvi[park == 1] = values
    valid = (park == 1) & (ndvi != NDVI_NODATA)
    mask = np.full(shape, MASK_NODATA, dtype=np.uint8)
    mask[valid] = ndvi[valid] > THRESHOLD

    transform = Affine(10, 0, 500_000 + 2_000 * index, 0, -10, 5_300_000)
    tags = {"synthetic": "true", "park_id": sample.park_id, "scene_id": scene_id}
    processed = directory / "data/processed" / sample.park_id
    results = directory / "results" / sample.park_id
    write_raster(processed / "park.tif", park, transform, tags)
    write_raster(results / "mask.tif", mask, transform, tags, MASK_NODATA)
    write_raster(results / "ndvi.tif", ndvi, transform, tags, NDVI_NODATA)


def write_samples(directory: Path) -> None:
    """Записать растры и два реестра в новый каталог набора."""
    (directory / "data").mkdir(parents=True)
    random = np.random.default_rng(SEED)
    with (
        (directory / "data/parks.csv").open("w", encoding="utf-8", newline="") as parks_file,
        (directory / "data/scenes.csv").open("w", encoding="utf-8", newline="") as scenes_file,
    ):
        parks = csv.writer(parks_file, lineterminator="\n")
        scenes = csv.writer(scenes_file, lineterminator="\n")
        parks.writerow(("id", "city", "name"))
        scenes.writerow(("park_id", "scene_id", "date", "tile", "path", "units", "source"))
        for index, sample in enumerate(SAMPLES):
            scene_id = f"SYN_{sample.park_id}"
            parks.writerow((sample.park_id, sample.city, sample.name))
            scenes.writerow(
                (
                    sample.park_id,
                    scene_id,
                    sample.date,
                    "SYNTHETIC_37N",
                    f"data/processed/{sample.park_id}",
                    "Безразмерный NDVI",
                    "Синтетические данные",
                )
            )
            write_sample(directory, sample, index, random, scene_id)


def generate_samples(directory: Path) -> bool:
    """Опубликовать новый набор или сверить существующий побайтно."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".analytics-", dir=directory.parent) as temp:
        staged = Path(temp) / "analytics"
        write_samples(staged)
        if not directory.exists():
            try:
                staged.rename(directory)
            except OSError:
                if not directory.exists():
                    raise
            else:
                return True

        for staged_file in staged.rglob("*"):
            if staged_file.is_file():
                existing = directory / staged_file.relative_to(staged)
                if not existing.is_file() or existing.read_bytes() != staged_file.read_bytes():
                    raise ValueError(f"Существующий набор отличается: {existing}")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if SAMPLE_ROOT.resolve() != SAMPLE_ROOT:
        parser.exit(1, f"Путь к набору проходит через символическую ссылку: {SAMPLE_ROOT}\n")
    try:
        created = generate_samples(SAMPLE_ROOT)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ошибка генерации: {error}\n")
    message = "Создан набор" if created else "Существующий набор совпал с новым побайтно"
    print(f"{message} для {len(SAMPLES)} парков. Каталог: {SAMPLE_ROOT}")


if __name__ == "__main__":
    main()
