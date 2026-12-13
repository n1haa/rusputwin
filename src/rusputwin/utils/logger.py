"""Настройка журналов пакета в точке входа."""

import logging

from .config import LoggingConfig

HANDLER_NAME = "rusputwin.console"


def configure_logging(config: LoggingConfig) -> logging.Logger:
    """Настроить вывод сообщений пакета в stderr и вернуть его корневой журнал.

    Повторный вызов обновляет существующий обработчик. ValueError возможен
    при передаче LoggingConfig с некорректным уровнем или шаблоном.
    """
    logger = logging.getLogger("rusputwin")
    formatter = logging.Formatter(config.format)
    logger.setLevel(config.level)
    logger.propagate = False
    handler = next((item for item in logger.handlers if item.name == HANDLER_NAME), None)
    if handler is None:
        handler = logging.StreamHandler()
        handler.name = HANDLER_NAME
        logger.addHandler(handler)
    handler.setFormatter(formatter)
    return logger
