"""Ограниченный потоковый разбор multipart-загрузок средствами Starlette."""

from collections.abc import AsyncIterator

from starlette.datastructures import FormData
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import Request

from rusputwin.backend import analysis


class RequestTooLarge(MultiPartException):
    """Ограничение файла или тела HTTP-запроса, включая multipart-обвязку."""


async def limited_stream(request: Request) -> AsyncIterator[bytes]:
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > analysis.MAX_REQUEST_BYTES:
            raise RequestTooLarge("Превышен допустимый размер HTTP-запроса")
        yield chunk


class UploadParser(MultiPartParser):
    """Ограничивает части, отклоняет незавершённый запрос и закрывает спул-файлы."""

    complete = False
    part_bytes = 0

    def on_part_begin(self) -> None:
        super().on_part_begin()
        self.part_bytes = 0

    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        if self._current_part.file is not None:
            self.part_bytes += end - start
            if self.part_bytes > analysis.MAX_FILE_BYTES:
                raise RequestTooLarge("Превышен допустимый размер файла")
        super().on_part_data(data, start, end)

    def on_end(self) -> None:
        super().on_end()
        self.complete = True

    async def parse(self) -> FormData:
        try:
            form = await super().parse()
            if not self.complete:
                raise MultiPartException("Незавершённый multipart-запрос")
            return form
        except BaseException:
            # Starlette также закрывает файлы при MultiPartException; здесь
            # учитываем разрыв соединения и неполное тело на разных версиях.
            for file in self._files_to_close_on_error:
                file.close()
            raise
