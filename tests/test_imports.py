"""Проверки импортов пакета и библиотек рабочего окружения."""

from importlib import import_module

import pytest

MODULES = (
    "rusputwin",
    "rusputwin.data.download",
    "rusputwin.data.boundaries",
    "rusputwin.preprocessing.alignment",
    "rusputwin.preprocessing.cloud_mask",
    "rusputwin.preprocessing.crop",
    "rusputwin.features.ndvi",
    "rusputwin.features.dataset",
    "rusputwin.models.train",
    "rusputwin.models.predict",
    "rusputwin.evaluation.metrics",
    "rusputwin.analytics.vegetation",
    "rusputwin.analytics.statistics",
    "rusputwin.utils.config",
    "rusputwin.utils.paths",
    "rusputwin.utils.logger",
)

DEPENDENCIES = (
    "numpy",
    "pandas",
    "geopandas",
    "rasterio",
    "shapely",
    "osmnx",
    "pyproj",
    "sklearn",
    "joblib",
    "matplotlib",
    "seaborn",
    "plotly",
    "folium",
    "streamlit",
    "streamlit_folium",
    "yaml",
    "dotenv",
)


@pytest.mark.parametrize("module_name", (*MODULES, *DEPENDENCIES))
def test_import(module_name: str) -> None:
    assert import_module(module_name).__name__ == module_name
