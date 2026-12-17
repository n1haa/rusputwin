"""Чтение опубликованной статистики парков без повторного расчёта NDVI."""

import json
from datetime import date as Date
from pathlib import Path

from pydantic import BaseModel

from rusputwin.analytics.catalog import PROJECT_PARK_COUNT
from rusputwin.analytics.export import validate_parks_json
from rusputwin.analytics.vegetation import reclassify_park
from rusputwin.backend.recalculations import save_recalculation


class ParkResponse(BaseModel):
    """Статистика парка в существующем формате JSON для сайта."""

    id: str
    city: str
    name: str
    date: Date
    threshold: float
    area_ha: float
    green_ha: float | None
    other_ha: float | None
    missing_ha: float
    green_pct: float | None
    mean_ndvi: float | None
    coverage_pct: float


class ParkRecalculation(ParkResponse):
    total_pixels: int
    valid_pixels: int
    green_pixels: int
    other_pixels: int
    missing_pixels: int
    images: dict[str, str]


def calculate_park_variant(root: Path, park: ParkResponse, threshold: float) -> dict:
    published = root / "results" / park.id
    boundary = published / "park.tif"
    if not boundary.is_file():
        boundary = root / "data/processed" / park.id / "park.tif"
    summary, mask, inside = reclassify_park(
        boundary,
        published / "ndvi.tif",
        threshold=threshold,
        park_id=park.id,
        park_name=park.name,
        city=park.city,
        date=park.date,
    )
    store = root / "data/park_recalculations"
    store.mkdir(exist_ok=True)
    return save_recalculation(
        store / park.id,
        f"/api/parks/{park.id}/recalculations",
        {
            **park.model_dump(mode="json"),
            "threshold": threshold,
            "area_ha": summary.area_ha,
            "green_ha": summary.green_ha,
            "other_ha": summary.other_ha,
            "missing_ha": summary.missing_ha,
            "green_pct": summary.green_pct,
            "mean_ndvi": summary.mean_ndvi,
            "coverage_pct": summary.coverage_pct,
            "total_pixels": summary.n,
            "valid_pixels": summary.v,
            "green_pixels": summary.g,
            "other_pixels": summary.b,
            "missing_pixels": summary.m,
        },
        mask,
        inside,
    )


def load_statistics(root: Path) -> list[ParkResponse]:
    """Прочитать актуальный экспорт и проверить его по проектному реестру."""
    with (root / "frontend/data/parks.json").open(encoding="utf-8") as handle:
        payload = json.load(handle)
    validate_parks_json(payload, root / "data/parks.csv")
    if len(payload) != PROJECT_PARK_COUNT:
        raise ValueError(f"Ожидалось {PROJECT_PARK_COUNT} парков в экспорте статистики")
    return [ParkResponse.model_validate(row) for row in payload]
