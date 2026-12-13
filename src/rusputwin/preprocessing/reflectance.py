"""Преобразование значений Sentinel-2 L2A в отражательную способность."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .loader import Raster


@dataclass(frozen=True)
class Calibration:
    """Линейное преобразование и сведения о его происхождении."""

    scale: float
    offset: float
    representation: str
    source: str
    zero_is_nodata: bool = False
    offset_already_applied: float | None = None


def _number(value: object, key: str) -> float:
    if type(value) not in (int, float) or not np.isfinite(value):
        raise ValueError(f"{key}: ожидается конечное число")
    return float(value)


def resolve_calibration(
    band: str,
    raster: Raster,
    metadata: dict[str, Any],
    *,
    verified_offset_cog_root: str | None = None,
) -> Calibration:
    """Согласовать BOA, scale/offset или нативную радиометрию L2A."""
    record = metadata.get("bands", {}).get(band, {})
    provenance = metadata.get("provenance", {})
    representation = record.get(
        "representation",
        metadata.get("spectral_representation", provenance.get("spectral_representation")),
    )
    if representation not in (None, "source_sample", "dn", "reflectance", "boa"):
        raise ValueError(f"{band}: неизвестное представление {representation!r}")
    embedded = (raster.scale, raster.offset)
    if not np.isfinite(embedded).all() or embedded[0] <= 0:
        raise ValueError(f"{band}: недопустимые scale/offset GeoTIFF")
    declared = "scale" in record or "offset" in record
    if declared and ("scale" not in record or "offset" not in record):
        raise ValueError(f"{band}: в метаданных нужны оба поля scale и offset")
    pair = (
        (_number(record["scale"], f"{band}.scale"), _number(record["offset"], f"{band}.offset"))
        if declared
        else None
    )
    quant = record.get("quantification_value", metadata.get("quantification_value"))
    native_offset = record.get("boa_add_offset", metadata.get("boa_add_offset"))
    if isinstance(native_offset, dict):
        native_offset = native_offset.get(band)
    native = quant is not None or native_offset is not None
    if representation in ("reflectance", "boa"):
        # Явное представление BOA имеет приоритет над сохранёнными исходными тегами.
        if pair not in (None, (1.0, 0.0)) or native:
            raise ValueError(f"{band}: метаданные BOA противоречат параметрам преобразования")
        return Calibration(1, 0, "reflectance", "explicit_boa")
    offset_flag = record.get("boa_offset_applied", provenance.get("earthsearch:boa_offset_applied"))
    if offset_flag is not None and type(offset_flag) is not bool:
        raise ValueError(f"{band}: признак boa_offset_applied должен быть логическим")
    confirmed_cog = verified_offset_cog_root and record.get("asset") == (
        f"{verified_offset_cog_root.rstrip('/')}/{band}.tif"
    )
    offset_applied = offset_flag is True or bool(confirmed_cog)
    if native:
        quant = _number(quant, f"{band}.quantification_value")
        if quant <= 0:
            raise ValueError(f"{band}: quantification_value должен быть положительным")
        if native_offset is None:
            baseline = metadata.get("processing_baseline", provenance.get("processing_baseline"))
            try:
                legacy = 0 < float(baseline) < 4
            except (TypeError, ValueError):
                legacy = False
            if not legacy:
                raise ValueError(f"{band}: для нативной радиометрии требуется boa_add_offset")
            native_offset = 0
        candidate = (1 / quant, _number(native_offset, f"{band}.boa_add_offset") / quant)
        if pair is not None and not np.allclose(candidate, pair, rtol=1e-6, atol=1e-9):
            raise ValueError(f"{band}: параметры L2A и scale/offset противоречат друг другу")
        pair = candidate
    if pair is not None:
        tagged_pair = (embedded[0], pair[1]) if offset_applied and embedded[1] == 0 else embedded
        if embedded != (1.0, 0.0) and not np.allclose(pair, tagged_pair, rtol=1e-6, atol=1e-9):
            raise ValueError(f"{band}: scale/offset JSON и GeoTIFF различаются")
    elif embedded != (1.0, 0.0):
        pair = embedded
    else:
        raise ValueError(f"{band}: не указаны радиометрия или готовая reflectance")
    if not np.isfinite(pair).all() or pair[0] <= 0:
        raise ValueError(f"{band}: scale должен быть положительным, offset конечным")
    if pair == (1.0, 0.0) and np.dtype(raster.dtype).kind in "iu" and not native:
        raise ValueError(f"{band}: единичные коэффициенты не определяют радиометрию целых DN")
    if offset_applied:
        return Calibration(
            pair[0],
            0.0,
            "source_sample",
            "verified_cog" if confirmed_cog else "provider_offset_applied",
            native or representation == "dn",
            pair[1],
        )
    source = "native_l2a" if native else "metadata" if declared else "geotiff"
    return Calibration(
        *pair,
        "dn" if native else representation or "source_sample",
        source,
        native or representation == "dn",
    )


def convert_to_reflectance(data: ArrayLike, calibration: Calibration) -> NDArray[np.float32]:
    """Применить линейную формулу, сохранив конечные значения вне диапазона 0–1."""
    values = np.asarray(data, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        result = (values * calibration.scale + calibration.offset).astype(np.float32)
    result[~np.isfinite(result)] = np.nan
    if calibration.zero_is_nodata:
        result[values == 0] = np.nan
    return result
