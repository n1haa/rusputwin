"""Локальные синтетические входы для тестов предобработки."""

from dataclasses import replace
from pathlib import Path

import pytest

from rusputwin.preprocessing.pipeline import Layout
from rusputwin.preprocessing.synthetic import generate_synthetic_data
from rusputwin.utils.config import ProjectConfig, SyntheticConfig, load_config


@pytest.fixture
def config() -> ProjectConfig:
    config = load_config()
    preprocessing = config.preprocessing
    return replace(
        config,
        preprocessing=replace(
            preprocessing,
            output=replace(preprocessing.output, save_previews=False),
        ),
    )


@pytest.fixture
def sample(tmp_path: Path) -> Layout:
    generate_synthetic_data(tmp_path, SyntheticConfig(width=64, height=64), edge_cases=True)
    return make_layout(tmp_path)


def make_layout(root: Path) -> Layout:
    return Layout(
        root,
        root / "raw",
        root / "boundaries",
        root / "processed",
        root / "annotations",
        root / "figures",
        root / "tables",
        synthetic=True,
    )
