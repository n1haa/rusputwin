"""FastAPI-сервер для опубликованных результатов и статического frontend."""

import logging
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Response
from fastapi import Path as PathParam
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from rusputwin.backend.analyses import create_analysis_router
from rusputwin.backend.parks import (
    ParkRecalculation,
    ParkResponse,
    calculate_park_variant,
    load_statistics,
)
from rusputwin.backend.recalculations import ThresholdRequest, VariantId
from rusputwin.utils.paths import project_root

logger = logging.getLogger(__name__)


def create_app(root: Path | None = None) -> FastAPI:
    """Создать приложение; root можно передать для изолированных тестов."""
    root = project_root() if root is None else root.resolve()
    api = FastAPI(title="Зелёный каркас города", version="0.1.0")

    def get_statistics() -> list[ParkResponse]:
        try:
            return load_statistics(root)
        except (OSError, ValueError) as exc:
            logger.warning("Не удалось прочитать опубликованную статистику: %s", exc)
            raise HTTPException(
                status_code=503, detail="Статистика парков недоступна или некорректна"
            ) from exc

    def get_park(park_id: str) -> ParkResponse:
        for park in get_statistics():
            if park.id == park_id:
                return park
        raise HTTPException(status_code=404, detail="Парк не найден")

    @api.get("/api/health", tags=["Сервер"])
    def health() -> dict[str, str]:
        """Проверить доступность HTTP-сервера независимо от наличия статистики."""
        return {"status": "ok"}

    @api.get(
        "/api/parks",
        tags=["Парки"],
        responses={503: {"description": "Статистика недоступна или некорректна"}},
    )
    def list_parks(response: Response) -> list[ParkResponse]:
        """Вернуть шесть парков с опубликованными показателями."""
        response.headers["Cache-Control"] = "no-store"
        return get_statistics()

    @api.get(
        "/api/parks/{park_id}",
        tags=["Парки"],
        responses={
            404: {"description": "Парк не найден"},
            503: {"description": "Статистика недоступна или некорректна"},
        },
    )
    def park_details(park_id: str, response: Response) -> ParkResponse:
        """Вернуть статистику одного парка по его идентификатору."""
        response.headers["Cache-Control"] = "no-store"
        return get_park(park_id)

    @api.post("/api/parks/{park_id}/recalculate", tags=["Парки"], response_model=ParkRecalculation)
    def park_recalculation(park_id: str, body: ThresholdRequest, response: Response) -> dict:
        """Применить порог к готовому NDVI парка."""
        park = get_park(park_id)
        try:
            result = calculate_park_variant(root, park, body.threshold)
        except (FileNotFoundError, ValueError) as exc:
            logger.warning("Готовый NDVI парка %s недоступен: %s", park.id, exc)
            raise HTTPException(503, "Готовый NDVI или контур парка недоступен") from exc
        except OSError as exc:
            logger.exception("Ошибка хранения пересчёта парка %s", park.id)
            raise HTTPException(500, "Не удалось сохранить результат пересчёта") from exc
        response.headers["Cache-Control"] = "no-store"
        return result

    @api.get("/api/parks/{park_id}/recalculations/{variant_id}/mask.png", tags=["Парки"])
    def get_park_mask(park_id: str, variant_id: VariantId) -> FileResponse:
        park = get_park(park_id)
        path = root / "data/park_recalculations" / park.id / variant_id / "mask.png"
        if not path.is_file():
            raise HTTPException(404, "Маска не найдена")
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})

    api.include_router(create_analysis_router(root / "data/user_analyses"))

    @api.api_route(
        "/images/{park_id}/{layer}.png", methods=["GET", "HEAD"], include_in_schema=False
    )
    def published_image(
        park_id: Annotated[str, PathParam(pattern=r"^[a-zA-Z0-9_-]+$")],
        layer: Literal["rgb", "ndvi", "mask"],
    ) -> FileResponse:
        # CLI заменяет PNG по прежнему адресу, иногда несколько раз за секунду.
        path = root / "frontend/images" / park_id / f"{layer}.png"
        if not path.is_file():
            raise HTTPException(404, "Изображение парка не найдено")
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})

    # API и Swagger регистрируются раньше корневого статического маршрута.
    api.mount("/", StaticFiles(directory=root / "frontend", html=True), name="frontend")
    return api


app = create_app()
