"""Проверки схемы YAML и настроек журнала."""

import logging
from pathlib import Path

import pytest
import yaml

from rusputwin.utils.config import ClassCodes, ConfigError, LoggingConfig, load_config
from rusputwin.utils.logger import configure_logging
from rusputwin.utils.paths import project_root


def test_default_config_is_available_outside_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    config = load_config()

    assert config.project_name
    assert config.imagery.satellite == "Sentinel-2 L2A"
    assert config.imagery.bands == ("B02", "B03", "B04", "B08")
    assert config.imagery.classification_layer == "SCL"
    assert config.imagery.resolution == 10
    assert config.imagery.scl_resolution == 20
    assert config.ndvi_threshold == 0.3
    assert config.random_state == 42
    assert {"RND", "KRD", "VLG"} <= config.cities.keys()


def test_class_and_split_contract() -> None:
    config = load_config()
    assert config.classes == ClassCodes(0, 1, 255)
    fractions = (config.split.train_size, config.split.validation_size, config.split.test_size)
    assert fractions == (0.70, 0.15, 0.15)
    assert sum(fractions) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("section", "key", "invalid_value", "message"),
    [
        ("paths", "raw", "/tmp/raw", r"paths\.raw"),
        ("paths", "raw", "C:/local/raw", r"paths\.raw"),
        ("paths", "raw", r"C:\local\raw", r"paths\.raw"),
        ("paths", "raw", r"\\server\share", r"paths\.raw"),
        ("paths", "raw", "../raw", r"paths\.raw"),
        ("paths", "raw", "data/aux", r"paths\.raw"),
        ("paths", "raw", "data/bad\tname", r"paths\.raw"),
        ("classes", "vegetation", True, r"classes\.vegetation"),
        ("classes", "no_data", 99, r"classes:"),
        ("imagery", "bands", ["B08", "B04"], r"imagery:"),
        ("split", "train_size", 0.60, r"split:"),
        ("random_forest", "max_depth", 0, r"random_forest\.max_depth"),
        ("logging", "format", "%(undefined)s", r"logging\.format"),
        (None, "random_state", -1, r"random_state:"),
        (None, "ndvi_threshold", float("nan"), r"ndvi_threshold:"),
    ],
)
def test_invalid_config_values_are_reported(
    tmp_path: Path,
    section: str | None,
    key: str,
    invalid_value: object,
    message: str,
) -> None:
    default = project_root() / "configs" / "config.yaml"
    raw = yaml.safe_load(default.read_text(encoding="utf-8"))
    target = raw if section is None else raw[section]
    target[key] = invalid_value
    path = tmp_path / "custom.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")

    with pytest.raises(ConfigError, match=message):
        load_config(path)


def test_reports_invalid_yaml(tmp_path: Path) -> None:
    path = tmp_path / "broken.yaml"
    path.write_text("paths: [", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"broken\.yaml"):
        load_config(path)


def test_log_configuration_can_be_reloaded(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    logger = logging.getLogger("rusputwin")
    monkeypatch.setattr(logger, "handlers", [])
    monkeypatch.setattr(logger, "propagate", logger.propagate)
    # Смена уровня через setLevel очищает внутренний кэш logging.
    original_level = logger.level
    try:
        configure_logging(LoggingConfig("INFO", "%(levelname)s %(message)s"))
        configure_logging(LoggingConfig("WARNING", "%(levelname)s %(message)s"))
        child = logging.getLogger("rusputwin.tests")
        child.info("скрыто")
        child.warning("проверка")
        assert capsys.readouterr().err == "WARNING проверка\n"
    finally:
        logger.setLevel(original_level)
