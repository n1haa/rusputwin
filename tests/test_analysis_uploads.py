"""Проверки потокового разбора multipart независимо от вычислений и FastAPI."""

import asyncio

import pytest
from starlette.datastructures import Headers
from starlette.formparsers import MultiPartException
from starlette.requests import ClientDisconnect, Request

from rusputwin.backend import analysis
from rusputwin.backend.uploads import RequestTooLarge, UploadParser, limited_stream

HEADERS = Headers({"content-type": "multipart/form-data; boundary=test"})
PART = (
    b'--test\r\nContent-Disposition: form-data; name="B04"; filename="../../x.tif"\r\n'
    b"Content-Type: image/tiff\r\n\r\n"
)


def parser_for(chunks, *, disconnect=False):
    chunks = iter(chunks)

    async def receive():
        chunk = next(chunks, None)
        if chunk is None:
            if disconnect:
                return {"type": "http.disconnect"}
            return {"type": "http.request", "body": b"", "more_body": False}
        return {"type": "http.request", "body": chunk, "more_body": True}

    request = Request(
        {"type": "http", "headers": HEADERS.raw},
        receive=receive,
    )
    return UploadParser(
        HEADERS, limited_stream(request), max_files=6, max_fields=1, max_part_size=1024
    )


def test_valid_multipart_closes_upload():
    async def check():
        parser = parser_for([PART, b"example", b"\r\n--test--\r\n"])
        form = await parser.parse()
        file = form["B04"]
        assert await file.read() == b"example"
        assert file.filename == "../../x.tif"
        await form.close()
        assert file.file.closed

    asyncio.run(check())


@pytest.mark.parametrize("disconnect", [False, True])
def test_incomplete_upload_is_closed(disconnect):
    async def check():
        parser = parser_for([PART, b"partial"], disconnect=disconnect)
        with pytest.raises(ClientDisconnect if disconnect else MultiPartException):
            await parser.parse()
        assert parser._files_to_close_on_error
        assert all(file.closed for file in parser._files_to_close_on_error)

    asyncio.run(check())


@pytest.mark.parametrize("limit", ["MAX_REQUEST_BYTES", "MAX_FILE_BYTES"])
def test_stream_limits_close_files(monkeypatch, limit):
    monkeypatch.setattr(analysis, limit, len(PART) + 10 if limit == "MAX_REQUEST_BYTES" else 10)

    async def check():
        parser = parser_for([PART, b"x" * 100, b"\r\n--test--\r\n"])
        with pytest.raises(RequestTooLarge):
            await parser.parse()
        assert parser._files_to_close_on_error
        assert all(file.closed for file in parser._files_to_close_on_error)

    asyncio.run(check())
