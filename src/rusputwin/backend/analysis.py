"""Изолированный NDVI-анализ загруженных GeoTIFF (без записи в данные парков)."""

from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO
from uuid import uuid4

import numpy as np
import rasterio
from pyproj import CRS
from pyproj.exceptions import CRSError
from rasterio.errors import RasterioError
from rasterio.transform import Affine

from rusputwin.backend.recalculations import save_recalculation
from rusputwin.data.storage import save_json
from rusputwin.features.ndvi import MASK_NODATA, calculate_ndvi, classify_ndvi_values
from rusputwin.features.ndvi_inputs import ParkInputs
from rusputwin.features.ndvi_preview import export_images
from rusputwin.preprocessing.cloud_mask import create_scl_masks
from rusputwin.preprocessing.loader import Grid
from rusputwin.utils.config import CloudMaskConfig

FILE_FIELDS = ("B04", "B08", "B02", "B03", "SCL", "boundary")
IMAGE_NAMES = ("ndvi.png", "mask.png", "rgb.png")
MAX_FILE_BYTES = 32 * 1024**2
MAX_REQUEST_BYTES = 128 * 1024**2
MAX_PIXELS = 4_000_000
MAX_SIDE = 8192
DEFAULT_THRESHOLD = 0.3


class InvalidInput(ValueError):
    """Некорректный пользовательский снимок."""


class UploadTooLarge(InvalidInput):
    """Превышено ограничение объёма загрузки."""


class NDVIUnavailable(Exception):
    """Для анализа, сохранённого до обновления, массива NDVI нет."""


@dataclass(frozen=True)
class UploadedRaster:
    grid: Grid
    values: np.ndarray


@dataclass(frozen=True)
class AnalysisResult:
    id: str
    threshold: float
    width: int
    height: int
    crs: str
    boundary_used: bool
    scl_used: bool
    total_pixels: int
    valid_pixels: int
    green_pixels: int
    other_pixels: int
    missing_pixels: int
    green_pct: float | None
    mean_ndvi: float | None
    coverage_pct: float
    pixel_area_m2: float | None
    area_ha: float | None
    green_ha: float | None
    other_ha: float | None
    missing_ha: float | None
    images: dict[str, str]
    warnings: list[str]


def _copy_upload(stream: BinaryIO, path: Path, field: str) -> None:
    """Копировать частями под служебным именем, проверяя фактический размер."""
    total = 0
    with path.open("xb") as target:
        while chunk := stream.read(1024**2):
            total += len(chunk)
            if total > MAX_FILE_BYTES:
                raise UploadTooLarge(f"{field}: файл слишком большой")
            target.write(chunk)
    if not total:
        raise InvalidInput(f"{field}: пустой файл")


def _read_raster(path: Path, field: str) -> UploadedRaster:
    """Проверить метаданные до декодирования; принимать только локальный GeoTIFF."""
    try:
        # Не позволяем другим драйверам интерпретировать файл как VRT/контейнер.
        with path.open("rb") as handle:
            if handle.read(4) not in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
                raise InvalidInput(f"{field}: требуется GeoTIFF")
        with (
            rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_PAM_ENABLED="NO"),
            rasterio.open(path, driver="GTiff") as src,
        ):
            if src.driver != "GTiff" or src.count != 1:
                raise InvalidInput(f"{field}: требуется одноканальный GeoTIFF")
            if (
                not 0 < src.width <= MAX_SIDE
                or not 0 < src.height <= MAX_SIDE
                or src.width * src.height > MAX_PIXELS
                or any(h * w > MAX_PIXELS for h, w in src.block_shapes)
            ):
                raise InvalidInput(f"{field}: превышен допустимый размер растра")
            if not src.crs or not (src.crs.is_projected or src.crs.is_geographic):
                raise InvalidInput(f"{field}: требуется географическая или проекционная CRS")
            # Дополнительно проверяем, что CRS распознаётся PROJ.
            CRS.from_wkt(src.crs.to_wkt())
            t = src.transform
            if (
                not np.isfinite(tuple(t)).all()
                or not isfinite(t.determinant)
                or t.determinant == 0
                or t in (Affine.identity(), Affine.scale(1, -1))
                or not np.isfinite(tuple(src.bounds)).all()
            ):
                raise InvalidInput(f"{field}: некорректная географическая привязка")
            if src.crs.is_geographic and src.crs.to_epsg() == 4326:
                corners = [
                    t @ p
                    for p in ((0, 0), (src.width, 0), (0, src.height), (src.width, src.height))
                ]
                if any(not (-180 <= x <= 180 and -90 <= y <= 90) for x, y in corners):
                    raise InvalidInput(f"{field}: координаты вне границ WGS 84")
            dtype = np.dtype(src.dtypes[0])
            if dtype.kind not in "iuf" or dtype.itemsize > 8:
                raise InvalidInput(f"{field}: неподдерживаемый тип данных")
            if (src.scales[0], src.offsets[0]) != (1.0, 0.0):
                raise InvalidInput(
                    f"{field}: сначала примените scale/offset; нужны готовые значения"
                )
            if field.startswith("B"):
                tags = {k.lower(): v.strip().lower() for k, v in (src.tags() | src.tags(1)).items()}
                if (
                    dtype.kind != "f"
                    or any(
                        "dn" in tags.get(k, "") or tags.get(k) == "source_sample"
                        for k in (
                            "stored_units",
                            "units",
                            "representation",
                            "spectral_representation",
                        )
                    )
                    or (src.units[0] or "").lower() in {"dn", "digital number", "digital numbers"}
                ):
                    raise InvalidInput(
                        f"{field}: требуется готовая отражательная способность, не DN"
                    )
                if tags.get("band", field.lower()) != field.lower():
                    raise InvalidInput(f"{field}: тег BAND не соответствует каналу")
                description = (src.descriptions[0] or "").strip().upper()
                if description in {f"B{i:02d}" for i in range(1, 13)} | {"B8A"} and (
                    description != field
                ):
                    raise InvalidInput(f"{field}: описание GeoTIFF указывает другой канал")
            raw = src.read(1, masked=True)
            data = raw.data.astype(np.float64, copy=True)
            data[np.ma.getmaskarray(raw) | ~np.isfinite(data)] = np.nan
            present = data[np.isfinite(data)]
            if field.startswith("B") and np.any((present < 0) | (present > 1)):
                raise InvalidInput(
                    f"{field}: ожидается отражательная способность в диапазоне [0, 1], не DN"
                )
            if field == "SCL" and not np.isin(present, np.arange(12)).all():
                raise InvalidInput("SCL: допустимы только коды 0–11 и NoData")
            if field == "boundary" and (src.nodata == 1 or not np.isin(present, (0, 1)).all()):
                raise InvalidInput("boundary: допустимы коды 0/1; NoData не может быть 1")
            return UploadedRaster(Grid(src.crs, t, src.width, src.height), data.astype(np.float32))
    except InvalidInput:
        raise
    except (RasterioError, CRSError, ValueError, OverflowError) as exc:
        raise InvalidInput(f"{field}: не удалось прочитать GeoTIFF или его CRS") from exc


def _pixel_area(grid: Grid) -> float | None:
    """Площадь ячейки в проекции: только метрические UTM/равновеликие системы.

    Для UTM это приближение площади на местной плоскости, как в основном проекте.
    Не выдаём квадратные градусы или сильно искажённые площади Web Mercator за м².
    """
    if not grid.crs.is_projected or grid.crs.linear_units_factor[1] != 1:
        return None
    crs = CRS.from_wkt(grid.crs.to_wkt())
    method = crs.coordinate_operation.method_name if crs.coordinate_operation else ""
    if not crs.utm_zone and "equal area" not in method.lower():
        return None
    area = abs(grid.transform.determinant)
    if not isfinite(area * grid.width * grid.height):
        return None
    return area


def _vegetation_statistics(mask: np.ndarray, area: float | None) -> dict:
    green = int(np.count_nonzero(mask == 1))
    other = int(np.count_nonzero(mask == 0))
    valid = green + other
    return {
        "green_pixels": green,
        "other_pixels": other,
        "green_pct": 100 * green / valid if valid else None,
        "green_ha": green * area / 10_000 if valid and area is not None else None,
        "other_ha": other * area / 10_000 if valid and area is not None else None,
    }


def _process(
    folder: Path, paths: dict[str, Path], analysis_id: str, threshold: float
) -> AnalysisResult:
    layers = {field: _read_raster(path, field) for field, path in paths.items()}
    grid = layers["B04"].grid
    for field, layer in layers.items():
        if layer.grid != grid:
            raise InvalidInput(f"{field}: размеры, CRS или географическая сетка отличаются от B04")
    bands = {name: layer.values for name, layer in layers.items() if name.startswith("B")}
    inside = layers["boundary"].values == 1 if "boundary" in layers else np.ones(grid.shape, bool)
    n = int(np.count_nonzero(inside))
    if not n:
        raise InvalidInput("boundary: пустая исследуемая территория")
    warnings = []
    eligible = inside.copy()
    if "SCL" in layers:
        scl = np.nan_to_num(layers["SCL"].values, nan=0).astype(np.uint8)
        valid_scl, _ = create_scl_masks(scl, CloudMaskConfig().effective_classes)
        eligible &= valid_scl
    else:
        warnings.append("SCL не загружена: облака, тени и другие помехи не исключены.")
    ndvi, _ = calculate_ndvi(bands["B08"], bands["B04"], eligible)
    mask = classify_ndvi_values(ndvi, threshold)
    classified = mask != MASK_NODATA
    ndvi[~classified] = np.nan
    valid = int(np.count_nonzero(classified))
    missing = n - valid
    if not valid:
        warnings.append("Нет пригодных пикселей для расчёта NDVI.")
    rgb = {"B02", "B03"} <= bands.keys()
    if not rgb and ("B02" in bands or "B03" in bands):
        warnings.append("Для RGB необходимы оба канала B02 и B03.")
    area = _pixel_area(grid)
    if area is None:
        warnings.append(
            "Площадь в гектарах недоступна: требуется метрическая UTM или равновеликая проекция."
        )

    def hectares(count: int) -> float | None:
        return count * area / 10_000 if area is not None else None

    inputs = ParkInputs(grid, bands, inside, classified, {})
    export_images(folder, inputs, ndvi, mask, include_rgb=rgb)
    np.savez_compressed(folder / "ndvi.npz", ndvi=ndvi, inside=inside)
    images = {
        name.removesuffix(".png"): f"/api/analyses/{analysis_id}/images/{name}"
        for name in IMAGE_NAMES
        if (folder / name).is_file()
    }
    return AnalysisResult(
        id=analysis_id,
        threshold=threshold,
        width=grid.width,
        height=grid.height,
        crs=grid.crs.to_string(),
        boundary_used="boundary" in layers,
        scl_used="SCL" in layers,
        total_pixels=n,
        valid_pixels=valid,
        missing_pixels=missing,
        mean_ndvi=float(np.nanmean(ndvi, dtype=np.float64)) if valid else None,
        coverage_pct=100 * valid / n,
        pixel_area_m2=area,
        area_ha=hectares(n),
        missing_ha=hectares(missing),
        images=images,
        warnings=warnings,
        **_vegetation_statistics(mask, area),
    )


def analyze_uploads(
    store: Path, files: dict[str, BinaryIO], threshold: float = DEFAULT_THRESHOLD
) -> AnalysisResult:
    """Вычислить результат и опубликовать только готовую уникальную директорию.

    Загруженные исходники и частично обработанные результаты удаляются в любом случае.
    """
    if not {"B04", "B08"} <= files.keys() or not files.keys() <= set(FILE_FIELDS):
        raise InvalidInput("Требуются B04 и B08; допустимы B02, B03, SCL, boundary")
    if not isfinite(threshold) or not 0 <= threshold <= 1:
        raise InvalidInput("threshold: ожидается конечное число от 0 до 1")
    store.mkdir(parents=True, exist_ok=True)
    analysis_id = str(uuid4())
    with TemporaryDirectory(prefix=".analysis-", dir=store) as tmp:
        stage = Path(tmp)
        paths = {name: stage / f"{name}.tif" for name in files}
        for name, stream in files.items():
            _copy_upload(stream, paths[name], name)
        output = stage / "output"
        output.mkdir()
        result = _process(output, paths, analysis_id, threshold)
        save_json(output / "result.json", asdict(result))
        output.rename(store / analysis_id)
    return result


def recalculate_analysis(folder: Path, result: dict, threshold: float) -> dict:
    """Применить порог к сохранённому индексу и обновить зависимые показатели."""
    try:
        archive = np.load(folder / "ndvi.npz", allow_pickle=False)
    except FileNotFoundError as exc:
        raise NDVIUnavailable from exc
    with archive:
        ndvi, inside = archive["ndvi"], archive["inside"]
    shape = (result["height"], result["width"])
    if (
        ndvi.shape != shape
        or ndvi.dtype != np.float32
        or inside.shape != shape
        or inside.dtype != np.bool_
        or np.count_nonzero(inside) != result["total_pixels"]
    ):
        raise ValueError("Сохранённый NDVI не соответствует анализу")
    mask = classify_ndvi_values(ndvi, threshold)
    mask[~inside] = MASK_NODATA
    if np.count_nonzero(mask != MASK_NODATA) != result["valid_pixels"]:
        raise ValueError("Сохранённый NDVI не соответствует числу пригодных пикселей")
    result = result | _vegetation_statistics(mask, result["pixel_area_m2"])
    result["threshold"] = threshold
    return save_recalculation(
        folder / "recalculations",
        f"/api/analyses/{folder.name}/recalculations",
        result,
        mask,
        inside,
    )
