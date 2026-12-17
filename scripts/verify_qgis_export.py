"""Проверить все GeoTIFF этапа 2 по реестру парков и сетке B04."""

import argparse
import hashlib
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import shapely
from rasterio.features import geometry_mask
from shapely.geometry import mapping

from rusputwin.analytics.statistics import read_park_scenes, read_parks
from rusputwin.data.storage import save_json

BANDS = ("B02", "B03", "B04", "B08", "SCL", "park")
ROOT = Path(__file__).resolve().parents[1]


def verify_park(directory, geometry, crs, date):
    """Прочитать все пиксели и сверить растровый контур с центрами ячеек."""
    with rasterio.open(directory / "B04.tif") as reference:
        grid = (reference.crs, reference.transform, reference.shape)
    if grid[0] != crs:
        raise ValueError(f"{directory.name}: CRS B04 не совпадает с контуром")

    transform, (height, width) = grid[1:]
    if (transform.a, transform.b, transform.d, transform.e) != (10, 0, 0, -10):
        raise ValueError(f"{directory.name}: ожидалась метрическая сетка 10 × 10 м")

    row, col = np.indices((height, width))
    x, y = transform * (col + 0.5, row + 0.5)
    interior = shapely.contains_xy(geometry, x, y)
    intersects = shapely.intersects_xy(geometry, x, y)
    inside = geometry_mask(
        [mapping(geometry)], (height, width), transform, all_touched=False, invert=True
    )
    # GDAL's scanline rule resolves centres exactly on the polygon boundary.
    if not inside.any() or np.any(interior & ~inside) or np.any(inside & ~intersects):
        raise ValueError(f"{directory.name}: растеризация расходится с центрами пикселей")

    files = {}
    for band in BANDS:
        path = directory / f"{band}.tif"
        with rasterio.open(path) as source:
            if (
                source.driver != "GTiff"
                or source.count != 1
                or (source.crs, source.transform, source.shape) != grid
            ):
                raise ValueError(f"{path}: сетка или формат отличается от B04")
            values = source.read(1)
            valid = source.read_masks(1) != 0
            if band == "park":
                if (
                    values.dtype != np.uint8
                    or source.nodata is not None
                    or not valid.all()
                    or not np.array_equal(values, inside)
                ):
                    raise ValueError(f"{path}: маска расходится с контурами по центрам пикселей")
            else:
                dtype = np.uint8 if band == "SCL" else np.uint16
                if (
                    values.dtype != dtype
                    or source.nodata != 0
                    or not np.array_equal(values != 0, valid)
                    or np.any(valid & ~inside)
                    or source.tags().get("ACQUISITION_DATE") != date
                ):
                    raise ValueError(f"{path}: неверные тип данных, маска NoData или дата")
                if band == "SCL" and not np.isin(values, range(12)).all():
                    raise ValueError(f"{path}: недопустимые коды SCL")

            files[band] = {
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "valid_inside": int(np.count_nonzero(valid & inside)),
            }

    return {
        "id": directory.name,
        "date": date,
        "crs": crs.to_string(),
        "geotransform": transform.to_gdal(),
        "width": width,
        "height": height,
        "park_pixels": int(inside.sum()),
        "pixel_centres_on_boundary": int(np.count_nonzero(intersects & ~interior)),
        "files": files,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--report", type=Path, help="Сохранить результат проверки в JSON")
    args = parser.parse_args()
    root = args.root
    registry = read_parks(root / "data/parks.csv")
    scenes = read_park_scenes(root / "data/scenes.csv", registry)
    parks = gpd.read_file(root / "data/parks.gpkg", layer="parks")
    if (
        len(parks) != 6
        or not parks["id"].is_unique
        or set(parks["id"]) != set(registry)
        or parks.crs is None
        or not parks.geom_type.eq("MultiPolygon").all()
        or parks.is_empty.any()
        or not parks.is_valid.all()
    ):
        raise ValueError("Ожидались шесть корректных MultiPolygon с ID из реестра парков")

    crs = rasterio.crs.CRS.from_user_input(parks.crs)
    if not crs.is_projected or crs.linear_units_factor[1] != 1:
        raise ValueError("Ожидалась метрическая проекция парков")

    checks = []
    for park in parks.itertuples():
        if (park.city, park.name) != (registry[park.id].city, registry[park.id].name):
            raise ValueError(f"{park.id}: атрибуты GeoPackage и CSV расходятся")
        dates = {scene["date"] for scene in scenes[park.id]}
        if len(dates) != 1 or "" in dates:
            raise ValueError(f"{park.id}: ожидалась одна дата съёмки")
        directory = root / "data/processed" / park.id
        checks.append(verify_park(directory, park.geometry, crs, dates.pop()))

    count = sum(len(item["files"]) for item in checks)
    if args.report:
        save_json(args.report, {"status": "passed", "files_checked": count, "parks": checks})
    print(f"Проверено {count} GeoTIFF для {len(checks)} парков. Сетки и контуры совпадают.")


if __name__ == "__main__":
    main()
