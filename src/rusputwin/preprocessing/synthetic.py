"""Воспроизводимые образцы спектральных каналов и геометрий."""

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from rasterio.crs import CRS
from rasterio.transform import Affine, from_origin
from rasterio.warp import Resampling, calculate_default_transform, reproject
from shapely import MultiPolygon, Polygon
from shapely.geometry import mapping

from rusputwin.utils.config import BANDS, SyntheticConfig

from .loader import Grid, ParkBoundary
from .raster_io import save_metadata, save_processed_image
from .validation import project_boundary

# Отражательная способность в порядке B02, B03, B04, B08.
SPECTRA = np.array(
    [
        [0.039, 0.089, 0.043, 0.52],  # Древесная растительность
        [0.063, 0.128, 0.084, 0.39],  # Трава
        [0.149, 0.192, 0.259, 0.31],  # Открытый грунт
        [0.092, 0.098, 0.106, 0.123],  # Асфальт
        [0.216, 0.213, 0.205, 0.224],  # Крыши
        [0.072, 0.091, 0.052, 0.018],  # Вода
        [0.58, 0.62, 0.67, 0.71],  # Облака
        [0.032, 0.039, 0.047, 0.109],  # Облачная тень
    ],
    dtype=np.float32,
)
SCL_BY_SURFACE = np.array([4, 4, 5, 5, 5, 6, 9, 3], dtype=np.uint8)
SCALE = 0.0001
OFFSET = -0.1
DEFAULT_SYNTHETIC = SyntheticConfig()


@dataclass(frozen=True)
class Scenario:
    """Один набор входных файлов с заданным типом сцены и контура."""

    park_id: str
    scene_id: str
    appearance: str
    geometry: str
    grid_variant: str = ""


CORE = (
    Scenario("SYN_001", "SYN_PARTIAL", "partial", "hole"),
    Scenario("SYN_002", "SYN_CLEAR", "clear", "multi"),
    Scenario("SYN_003", "SYN_OVERCAST", "overcast", "simple"),
)
EDGE_CASES = (
    Scenario("SYN_001", "SYN_NODATA", "nodata", "hole"),
    Scenario("SYN_001", "SYN_SHIFTED", "clear", "hole", "shift"),
    Scenario("SYN_001", "SYN_REPROJECT", "clear", "hole", "reproject"),
    Scenario("SYN_002", "SYN_MULTI", "clear", "multi"),
    Scenario("SYN_003", "SYN_OUTSIDE", "clear", "outside"),
    Scenario("SYN_001", "SYN_MISSING", "clear", "hole", "missing"),
)


def _surface(settings: SyntheticConfig, appearance: str) -> tuple[NDArray, NDArray]:
    y, x = np.ogrid[: settings.height // 2, : settings.width // 2]
    y = (y + 0.5) / (settings.height / 2)
    x = (x + 0.5) / (settings.width / 2)
    terrain = np.ones((settings.height // 2, settings.width // 2), dtype=np.uint8)
    wood = (((x - 0.30) / 0.25) ** 2 + ((y - 0.32) / 0.29) ** 2 < 1) | (
        ((x - 0.68) / 0.29) ** 2 + ((y - 0.75) / 0.26) ** 2 < 1
    )
    wood &= (np.sin(x * 29 + y * 22) + np.cos(x * 61 - y * 20)) > -1.30
    terrain[wood] = 0
    terrain[(x > 0.73 + 0.09 * np.sin(y * 10)) & (y < 0.44)] = 2
    terrain[np.abs(x - (0.28 + 0.38 * y + 0.04 * np.sin(y * 10))) < 0.012] = 3
    terrain[(x > 0.67) & (x < 0.82) & (y > 0.48) & (y < 0.60)] = 3
    terrain[(x > 0.70) & (x < 0.78) & (y > 0.50) & (y < 0.57)] = 4
    water = ((x - 0.50 + 0.08 * np.sin(y * 16)) / 0.10) ** 2 + ((y - 0.54) / 0.16) ** 2 < 1
    terrain[water] = 5
    if appearance == "partial":
        shadow = ((x - 0.67) / 0.13) ** 2 + ((y - 0.39) / 0.08) ** 2 < 1
        cloud = (
            (((x - 0.71) / 0.13) ** 2 + ((y - 0.32) / 0.079) ** 2 < 1)
            | (((x - 0.80) / 0.064) ** 2 + ((y - 0.29) / 0.062) ** 2 < 1)
            | (((x - 0.61) / 0.082) ** 2 + ((y - 0.29) / 0.045) ** 2 < 1)
        )
        terrain[shadow] = 7
        terrain[cloud] = 6
    if appearance == "overcast":
        terrain[:] = 6
    missing = (x > 0.15) & (x < 0.25) & (y > 0.58) & (y < 0.68)
    scl = SCL_BY_SURFACE[terrain]
    if appearance in ("partial", "nodata"):
        scl[missing] = 0
    if appearance == "partial":
        scl[(x > 0.56) & (x < 0.60) & (y > 0.65) & (y < 0.70)] = 7
        scl[(terrain == 6) & (x < 0.64)] = 8
        scl[(terrain == 6) & (y < 0.27)] = 10
    fine = terrain.repeat(2, axis=0).repeat(2, axis=1)
    reflectance = SPECTRA[fine]
    fine_y, fine_x = np.ogrid[0 : settings.height, 0 : settings.width]
    smooth = 1 + 0.065 * np.sin(fine_x * 0.1 + fine_y * 0.07) * np.cos(fine_y * 0.12)
    random = np.random.default_rng(settings.random_seed)
    reflectance = reflectance * smooth[..., None] + random.normal(0, 0.003, reflectance.shape)
    dn = np.rint((reflectance - OFFSET) / SCALE).astype(np.uint16)
    if appearance in ("partial", "nodata"):
        dn[missing.repeat(2, axis=0).repeat(2, axis=1)] = 0
    if appearance == "nodata":
        # Отдельный пропуск одного спектрального канала при пригодном SCL.
        dn[
            settings.height // 3 : settings.height // 2,
            settings.width // 4 : settings.width // 3,
            0,
        ] = 0
    return np.moveaxis(dn, -1, 0), scl


def _boundary(grid: Grid, kind: str) -> Polygon | MultiPolygon:
    def points(coords: list[tuple[float, float]]) -> list[tuple[float, float]]:
        return [grid.transform @ (x * grid.width, y * grid.height) for x, y in coords]

    main = points(
        [
            (0.09, 0.21),
            (0.27, 0.13),
            (0.49, 0.17),
            (0.63, 0.10),
            (0.83, 0.21),
            (0.88, 0.41),
            (0.78, 0.53),
            (0.87, 0.73),
            (0.69, 0.87),
            (0.51, 0.77),
            (0.38, 0.89),
            (0.14, 0.78),
            (0.17, 0.56),
            (0.10, 0.43),
        ]
    )
    if kind == "hole":
        ring = points([(0.31, 0.38), (0.40, 0.34), (0.43, 0.43), (0.35, 0.49)])
        return Polygon(main, [ring])
    if kind == "multi":
        return MultiPolygon(
            [
                Polygon(
                    points([(0.10, 0.20), (0.60, 0.15), (0.53, 0.65), (0.32, 0.83), (0.11, 0.70)])
                ),
                Polygon(points([(0.66, 0.51), (0.88, 0.52), (0.91, 0.80), (0.72, 0.90)])),
            ]
        )
    if kind == "outside":
        return Polygon(points([(1.2, 0.2), (1.5, 0.3), (1.4, 0.6), (1.2, 0.5)]))
    return Polygon(main)


def _reproject_example(data: NDArray, grid: Grid) -> tuple[NDArray, Grid]:
    crs = CRS.from_epsg(4326)
    transform, width, height = calculate_default_transform(
        grid.crs, crs, grid.width, grid.height, *grid.footprint.bounds
    )
    converted = np.zeros((height, width), dtype=data.dtype)
    reproject(
        data,
        converted,
        src_crs=grid.crs,
        src_transform=grid.transform,
        src_nodata=0,
        dst_crs=crs,
        dst_transform=transform,
        dst_nodata=0,
        resampling=Resampling.nearest,
    )
    return converted, Grid(crs, transform, width, height)


def _generate_scenario(
    root: Path,
    scenario: Scenario,
    settings: SyntheticConfig,
    acquisition_day: date,
) -> Path:
    origin_x, origin_y = 500_000, 5_300_000
    grid = Grid(
        CRS.from_epsg(32637),
        from_origin(origin_x, origin_y, settings.resolution, settings.resolution),
        settings.width,
        settings.height,
    )
    scl_grid = Grid(grid.crs, grid.transform @ Affine.scale(2), grid.width // 2, grid.height // 2)
    dn, scl = _surface(settings, scenario.appearance)
    day = acquisition_day.isoformat()
    directory = root / "raw" / "SYN" / scenario.park_id / day / scenario.scene_id
    tags = {
        "scene_id": scenario.scene_id,
        "park_id": scenario.park_id,
        "date": day,
        "synthetic": "true",
        "source": "Синтетический генератор",
    }
    band_records = {}
    for band, data in (*zip(BANDS, dn, strict=True), ("SCL", scl)):
        if scenario.grid_variant == "missing" and band == "B08":
            continue
        band_grid = scl_grid if band == "SCL" else grid
        if scenario.grid_variant == "shift" and band == "B02":
            band_grid = Grid(
                grid.crs, grid.transform @ Affine.translation(0.5, 0), grid.width, grid.height
            )
        if scenario.grid_variant == "reproject" and band == "B08":
            data, band_grid = _reproject_example(data, grid)
        raster = save_processed_image(
            directory / f"{band}.tif",
            data,
            band_grid,
            (band,),
            nodata=0,
            tags=tags,
        )
        band_records[band] = {
            "file": raster.name,
            "dtype": data.dtype.name,
            "crs": band_grid.crs.to_string(),
            "width": band_grid.width,
            "height": band_grid.height,
            "nodata": 0,
            "resolution": list(band_grid.resolution),
            "transform": list(tuple(band_grid.transform)[:6]),
            "scale": SCALE if band != "SCL" else 1,
            "offset": OFFSET if band != "SCL" else 0,
        }
    properties = {
        "park_id": scenario.park_id,
        "park_name": f"Синтетический парк {scenario.park_id[-3:]}",
        "city": "Синтетические данные",
        "source": tags["source"],
    }
    projected = project_boundary(
        ParkBoundary(_boundary(grid, scenario.geometry), grid.crs, properties), CRS.from_epsg(4326)
    )
    boundary = {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "properties": properties, "geometry": mapping(projected)}],
    }
    save_metadata(root / "boundaries" / "SYN" / "parks" / f"{scenario.park_id}.geojson", boundary)
    save_metadata(directory / "boundary.geojson", boundary)
    save_metadata(
        directory / "metadata.json",
        {
            **properties,
            **tags,
            "synthetic": True,
            "acquired_at": day + "T09:30:00+00:00",
            "random_seed": settings.random_seed,
            "spectral_representation": "dn",
            "scenario": scenario.appearance,
            "bands": band_records,
        },
    )
    return directory


def generate_synthetic_data(
    root: Path,
    settings: SyntheticConfig = DEFAULT_SYNTHETIC,
    *,
    edge_cases: bool = False,
) -> list[Path]:
    """Создать основной набор и по запросу каталог с пограничными сценариями."""
    start = date(2026, 6, 15)
    scenes = [
        _generate_scenario(root, scenario, settings, start + timedelta(days=index))
        for index, scenario in enumerate(CORE)
    ]
    if edge_cases:
        scenes.extend(
            _generate_scenario(
                root / "edge_cases", scenario, settings, start + timedelta(days=index)
            )
            for index, scenario in enumerate(EDGE_CASES)
        )
    return scenes
