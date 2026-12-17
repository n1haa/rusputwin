"""HTTP-интерфейс пользовательского анализа и выдачи только его PNG/JSON."""

import asyncio
import json
import logging
from pathlib import Path
from shutil import rmtree
from typing import Literal
from uuid import UUID
from zipfile import BadZipFile

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from python_multipart.exceptions import MultipartParseError
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException

from rusputwin.backend import analysis
from rusputwin.backend.recalculations import ThresholdRequest, VariantId
from rusputwin.backend.uploads import RequestTooLarge, UploadParser, limited_stream

logger = logging.getLogger(__name__)

UPLOAD_SCHEMA = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["B04", "B08"],
                    "properties": {
                        **{
                            field: {"type": "string", "format": "binary"}
                            for field in analysis.FILE_FIELDS
                        },
                        "threshold": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 1,
                            "default": analysis.DEFAULT_THRESHOLD,
                        },
                    },
                },
            },
        },
    },
}


def create_analysis_router(store: Path) -> APIRouter:
    router = APIRouter(prefix="/api/analyses", tags=["Пользовательский анализ"])
    # Ограничиваем число одновременных загрузок и декодирований на процесс.
    slots = asyncio.Semaphore(2)

    @router.post(
        "",
        status_code=201,
        response_model=analysis.AnalysisResult,
        openapi_extra=UPLOAD_SCHEMA,
        responses={
            400: {"description": "Некорректный multipart"},
            413: {"description": "Превышен размер файла или тела запроса"},
            415: {"description": "Требуется multipart/form-data"},
            422: {"description": "Невалидный GeoTIFF, поля или параметры"},
        },
    )
    async def create_analysis(request: Request, response: Response) -> analysis.AnalysisResult:
        """Загрузить GeoTIFF в единицах BOA и вычислить NDVI на общей сетке."""
        if request.headers.get("content-type", "").split(";")[0].strip().lower() != (
            "multipart/form-data"
        ):
            raise HTTPException(415, "Требуется multipart/form-data")
        try:
            length = int(request.headers.get("content-length", "0"))
        except ValueError as exc:
            raise HTTPException(400, "Некорректный Content-Length") from exc
        if length < 0:
            raise HTTPException(400, "Некорректный Content-Length")
        if length > analysis.MAX_REQUEST_BYTES:
            raise HTTPException(413, "Превышен допустимый размер HTTP-запроса")

        async with slots:
            parser = UploadParser(
                request.headers,
                limited_stream(request),
                max_files=len(analysis.FILE_FIELDS),
                max_fields=1,
                max_part_size=1024,
            )
            try:
                form = await parser.parse()
            except RequestTooLarge as exc:
                raise HTTPException(413, exc.message) from exc
            except (MultiPartException, MultipartParseError) as exc:
                raise HTTPException(400, "Некорректная multipart-загрузка") from exc
            try:
                files = {}
                threshold = analysis.DEFAULT_THRESHOLD
                seen = set()
                for field, value in form.multi_items():
                    if field in seen:
                        raise analysis.InvalidInput(f"Повторяющееся поле {field}")
                    seen.add(field)
                    if field == "threshold" and isinstance(value, str):
                        try:
                            threshold = float(value)
                        except ValueError as exc:
                            raise analysis.InvalidInput("threshold: ожидается число") from exc
                    elif field in analysis.FILE_FIELDS and isinstance(value, UploadFile):
                        # Имя используется только для проверки расширения; путь
                        # на диске строится из фиксированного имени поля.
                        if not (value.filename or "").lower().endswith((".tif", ".tiff")):
                            raise analysis.InvalidInput(f"{field}: требуется .tif или .tiff")
                        if value.size is not None and value.size > analysis.MAX_FILE_BYTES:
                            raise analysis.UploadTooLarge(f"{field}: файл слишком большой")
                        files[field] = value.file
                    else:
                        raise analysis.InvalidInput(f"Недопустимое поле или тип поля: {field}")
                result = await run_in_threadpool(analysis.analyze_uploads, store, files, threshold)
            except analysis.UploadTooLarge as exc:
                raise HTTPException(413, str(exc)) from exc
            except analysis.InvalidInput as exc:
                raise HTTPException(422, str(exc)) from exc
            except OSError as exc:
                logger.exception("Ошибка хранения пользовательского анализа")
                raise HTTPException(500, "Не удалось сохранить результат анализа") from exc
            finally:
                await form.close()
        response.headers["Cache-Control"] = "no-store"
        return result

    def result_folder(analysis_id: UUID) -> Path:
        folder = store / str(analysis_id)
        if not (folder / "result.json").is_file():
            raise HTTPException(404, "Анализ не найден")
        return folder

    def read_result(folder: Path) -> dict:
        try:
            return json.loads((folder / "result.json").read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise HTTPException(404, "Анализ не найден") from exc
        except (OSError, ValueError) as exc:
            raise HTTPException(500, "Результат анализа недоступен") from exc

    @router.get("/{analysis_id}", response_model=analysis.AnalysisResult)
    def get_analysis(analysis_id: UUID, response: Response) -> dict:
        """Получить сохранённые результаты по идентификатору."""
        response.headers["Cache-Control"] = "no-store"
        return read_result(result_folder(analysis_id))

    @router.post("/{analysis_id}/recalculate", response_model=analysis.AnalysisResult)
    async def recalculate(analysis_id: UUID, body: ThresholdRequest, response: Response) -> dict:
        """Применить новый порог к сохранённому NDVI."""
        async with slots:
            folder = result_folder(analysis_id)
            try:
                result = await run_in_threadpool(
                    analysis.recalculate_analysis, folder, read_result(folder), body.threshold
                )
            except analysis.NDVIUnavailable as exc:
                if not folder.is_dir():
                    raise HTTPException(404, "Анализ не найден") from exc
                raise HTTPException(
                    409, "Для этого анализа NDVI не сохранён. Запустите новый анализ снимка."
                ) from exc
            except (OSError, ValueError, BadZipFile, KeyError, TypeError, EOFError) as exc:
                logger.exception("Ошибка пересчёта пользовательского анализа")
                raise HTTPException(500, "Не удалось пересчитать сохранённый анализ") from exc
        response.headers["Cache-Control"] = "no-store"
        return result

    @router.get("/{analysis_id}/recalculations/{variant_id}/mask.png", response_class=FileResponse)
    def get_recalculated_mask(analysis_id: UUID, variant_id: VariantId) -> FileResponse:
        path = result_folder(analysis_id) / "recalculations" / variant_id / "mask.png"
        if not path.is_file():
            raise HTTPException(404, "Маска не найдена")
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})

    @router.get("/{analysis_id}/images/{name}", response_class=FileResponse)
    def get_image(
        analysis_id: UUID, name: Literal["ndvi.png", "mask.png", "rgb.png"]
    ) -> FileResponse:
        """Получить PNG анализа; исходные загрузки не раздаются."""
        path = result_folder(analysis_id) / name
        if not path.is_file():
            raise HTTPException(404, "Изображение не найдено")
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})

    @router.delete("/{analysis_id}", status_code=204, response_class=Response)
    def delete_analysis(analysis_id: UUID) -> Response:
        """Удалить сохранённый результат и изображения."""
        try:
            rmtree(result_folder(analysis_id))
        except FileNotFoundError as exc:
            raise HTTPException(404, "Анализ не найден") from exc
        except OSError as exc:
            raise HTTPException(500, "Не удалось удалить анализ") from exc
        return Response(status_code=204)

    return router
