"""Стартовая страница для проверки запуска Streamlit."""

import streamlit as st

from rusputwin.utils.config import load_config
from rusputwin.utils.logger import configure_logging
from rusputwin.utils.paths import ProjectPaths


def main() -> None:
    """Показать статус инфраструктуры. Ошибки файлов и конфигурации передаются Streamlit."""
    config = load_config()
    configure_logging(config.logging)
    ProjectPaths.from_config(config.paths).validate_directories()

    st.set_page_config(page_title=config.project_name)
    st.title(config.project_name)
    st.info("Инфраструктура проекта готова. Карта и показатели появятся после подключения данных.")


if __name__ == "__main__":
    main()
