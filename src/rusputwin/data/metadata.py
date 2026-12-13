"""Метаданные сцен, состояние парка и итоговый отчёт."""

import json
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rusputwin.data.download import DownloadResult, public_href
from rusputwin.data.geometry import AreaGeometry, buffered_geometry
from rusputwin.data.satellite import Scene, SceneQuality
from rusputwin.data.storage import read_rows, save_json, write_rows
from rusputwin.utils.config import CollectionConfig

PARK_FIELDS = (
    "park_id",
    "osm_id",
    "osm_type",
    "park_name",
    "city",
    "city_code",
    "country",
    "latitude",
    "longitude",
    "area_m2",
    "area_ha",
    "estimated_pixels",
    "geometry_path",
    "download_status",
    "created_at",
    "updated_at",
)
SCENE_FIELDS = (
    "park_id",
    "scene_id",
    "satellite",
    "acquired_at",
    "scene_cloud_cover",
    "park_cloud_cover",
    "coverage_percent",
    "usable_percent",
    "selection_status",
    "reason",
    "download_status",
    "metadata_path",
    "updated_at",
)
REPORT_FIELDS = (
    "stage",
    "city_code",
    "park_id",
    "status",
    "scene_id",
    "reason",
    "bytes_written",
    "bands_available",
    "elapsed_seconds",
    "updated_at",
)
ATTRIBUTION = "Contains modified Copernicus Sentinel data ({year}), processed by Element 84"


def utc_now() -> str:
    """Вернуть текущую дату и время UTC в ISO 8601."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def save_metadata(
    path: Path,
    *,
    park: dict[str, Any],
    geometry: AreaGeometry,
    scene: Scene,
    quality: SceneQuality,
    result: DownloadResult,
    settings: CollectionConfig,
    status: str,
) -> Path:
    """Записать метаданные подтверждённых каналов и происхождения в JSON по path."""
    downloaded_at = utc_now()
    if result.cached and status in ("cached", "pending") and path.is_file():
        with suppress(json.JSONDecodeError, UnicodeError, AttributeError):
            downloaded_at = json.loads(path.read_text(encoding="utf-8")).get(
                "downloaded_at", downloaded_at
            )
    return save_json(
        path,
        {
            "park_id": park["park_id"],
            "park_name": park["park_name"],
            "city": park["city"],
            "source": "Earth Search STAC",
            "scene_id": scene.scene_id,
            "satellite": scene.satellite,
            "acquired_at": scene.timestamp.isoformat(),
            "date": scene.timestamp.date().isoformat(),
            "downloaded_at": downloaded_at,
            "download_status": status,
            "scene_cloud_cover": scene.cloud_cover,
            "park_cloud_cover": quality.park_cloud,
            "coverage_percent": quality.coverage,
            "usable_percent": quality.usable,
            "park_bbox_wgs84": list(geometry.bounds),
            "buffer_meters": settings.buffer_meters,
            "requested_bbox_wgs84": list(
                buffered_geometry(geometry, settings.buffer_meters).bounds
            ),
            "crs": result.bands.get("B04", {}).get("crs"),
            "bands": {
                name: {key: value for key, value in band.items() if key != "recipe"}
                for name, band in result.bands.items()
            },
            "provenance": {
                "collection": scene.collection,
                "product_id": scene.product_id,
                "stac_url": public_href(
                    f"{settings.stac_url.rstrip('/')}/collections/{scene.collection}/items/{scene.scene_id}"
                ),
                "attribution": ATTRIBUTION.format(year=scene.timestamp.year),
                "license_url": "https://dataspace.copernicus.eu/terms-and-conditions",
                "spectral_representation": "source_sample",
                "processing_baseline": scene.processing_baseline,
                "earthsearch:boa_offset_applied": scene.boa_offset_applied,
                "reflectance_formula": (
                    "sample * scale" if scene.boa_offset_applied else "sample * scale + offset"
                ),
            },
        },
    )


def update_index(
    path: Path,
    fields: tuple[str, ...],
    keys: tuple[str, ...],
    additions: list[dict[str, Any]],
) -> Path:
    """Добавить или обновить строки CSV по составному ключу и вернуть путь."""
    rows = {tuple(row[key] for key in keys): row for row in read_rows(path)}
    for row in additions:
        rows[tuple(str(row[key]) for key in keys)] = row
    return write_rows(path, fields, [rows[key] for key in sorted(rows)])


def generate_download_report(
    directory: Path,
    *,
    stage: str,
    city_code: str,
    inventory: list[dict[str, Any]],
    outcomes: list[dict[str, Any]],
    elapsed_seconds: float,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Обновить download_report.csv и сохранить сводку этого запуска в JSON.

    inventory содержит весь город, outcomes — только обработанные в этом запуске
    строки. Возвращает записанную сводку. OSError означает сбой записи.
    """
    update_index(
        directory / "download_report.csv",
        REPORT_FIELDS,
        ("stage", "city_code", "park_id"),
        outcomes,
    )
    errors = [
        {"park_id": row["park_id"], "reason": row["reason"]}
        for row in outcomes
        if row["status"] in ("failed", "partial")
    ]
    excluded = sum(row["download_status"] == "excluded" for row in inventory)
    summary = {
        "stage": stage,
        "city_code": city_code,
        "dry_run": dry_run,
        "finished_at": utc_now(),
        "found_parks": len(inventory),
        "selected_parks": len(inventory) - excluded,
        "excluded_parks": excluded,
        "processed_parks": sum(
            bool(row["park_id"]) and row["status"] != "excluded" for row in outcomes
        ),
        "downloaded_scenes": sum(row["status"] == "success" for row in outcomes),
        "cached_scenes": sum(row["status"] == "cached" for row in outcomes),
        "no_scenes": sum(row["status"] == "no_scenes" for row in outcomes),
        "error_count": len(errors),
        "errors": errors,
        "bytes_written": sum(row["bytes_written"] for row in outcomes),
        "elapsed_seconds": round(elapsed_seconds, 3),
    }
    save_json(directory / "download_summary.json", summary)
    return summary
