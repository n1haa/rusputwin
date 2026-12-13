"""Ограниченные запросы к открытым каталогам."""

import logging
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlsplit

import requests

from rusputwin.utils.config import CollectionConfig

LOGGER = logging.getLogger(__name__)
USER_AGENT = "rusputwin/0.1 (https://github.com/n1haa/rusputwin)"
TRANSIENT = {408, 425, 429, 500, 502, 503, 504}


class ServiceHTTPError(ConnectionError):
    """Ошибка HTTP с кодом ответа, пригодным для выбора допустимого метода запроса."""

    def __init__(self, message: str, status: int | None) -> None:
        super().__init__(message)
        self.status = status


def _retry_delay(value: str, attempt: int) -> float:
    if value.isdigit():
        return float(value)
    try:
        return max(0, (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds())
    except (ValueError, TypeError):
        return float(2**attempt)


def request(
    method: str,
    url: str,
    settings: CollectionConfig,
    *,
    min_interval: float = 0,
    **kwargs: Any,
) -> requests.Response:
    """Выполнить запрос с тайм-аутом, паузой и ограниченными повторами.

    Возвращает успешный HTTP-ответ. ConnectionError описывает недоступность,
    ограничение запросов или HTTP-ошибку без публикации параметров URL.
    """
    service = urlsplit(url).hostname
    for attempt in range(settings.retries + 1):
        try:
            response = requests.request(
                method,
                url,
                headers={"User-Agent": USER_AGENT},
                timeout=(min(10, settings.timeout_seconds), settings.timeout_seconds),
                **kwargs,
            )
        except (requests.ConnectionError, requests.Timeout):
            response = None
        except requests.RequestException as exc:
            raise ConnectionError(f"{service}: ошибка HTTP-запроса") from exc
        finally:
            if min_interval:
                time.sleep(min_interval)
        if response is not None and response.ok:
            return response
        status = response.status_code if response is not None else None
        if status == 429:
            reason = "HTTP 429, превышен лимит запросов"
        else:
            reason = f"HTTP {status}" if status else "сетевая ошибка или тайм-аут"
        if attempt == settings.retries or (status is not None and status not in TRANSIENT):
            raise ServiceHTTPError(f"{service}: {reason}", status)
        delay = (
            _retry_delay(response.headers.get("Retry-After", ""), attempt) if status else 2**attempt
        )
        if delay > settings.timeout_seconds:
            raise ServiceHTTPError(f"{service}: {reason}, повторите позже", status)
        LOGGER.warning("%s: %s, повтор через %g с", service, reason, delay)
        time.sleep(delay)
    raise AssertionError("Цикл запросов завершился без результата")


def response_json(response: requests.Response) -> Any:
    """Прочитать JSON из HTTP-ответа. Неверный JSON переводится в ConnectionError."""
    try:
        return response.json()
    except requests.exceptions.JSONDecodeError as exc:
        raise ConnectionError("Сервис вернул некорректный JSON") from exc
