"""Проверки структуры рабочей копии без внешних данных."""

from pathlib import Path

import nbformat
import pytest
from streamlit.testing.v1 import AppTest

from rusputwin.utils.config import load_config
from rusputwin.utils.paths import ProjectPaths, project_root

REQUIRED_FILES = (
    ".env.example",
    ".gitignore",
    ".github/pull_request_template.md",
    ".github/workflows/tests.yml",
    "README.md",
    "CONTRIBUTING.md",
    "app/main.py",
    "app/components/__init__.py",
    "app/pages/.gitkeep",
    "configs/config.yaml",
    "docs/architecture.md",
    "docs/data_contract.md",
    "docs/git_workflow.md",
    "docs/setup.md",
    "docs/team_roles.md",
    "pyproject.toml",
    "requirements.txt",
    "requirements-dev.txt",
    "tests/test_config.py",
    "tests/test_imports.py",
    "tests/test_structure.py",
)

NOTEBOOKS = (
    "01_data_exploration.ipynb",
    "02_eda.ipynb",
    "03_ndvi.ipynb",
    "04_random_forest.ipynb",
    "05_model_comparison.ipynb",
)


@pytest.mark.parametrize("filename", REQUIRED_FILES)
def test_required_project_file_exists(filename: str) -> None:
    assert (project_root() / filename).is_file()


def test_workspace_dirs_from_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    config = load_config()
    workspace = ProjectPaths.from_config(config.paths)

    assert workspace.root != tmp_path
    workspace.validate_directories()
    project_paths = ProjectPaths.from_config(config.paths, root=tmp_path)
    for name, relative in config.paths.items():
        assert workspace.directories[name] == workspace.root / relative
        assert (workspace.directories[name] / ".gitkeep").is_file()
        assert project_paths.directories[name] == tmp_path / relative

    with pytest.raises(FileNotFoundError, match="data"):
        project_paths.validate_directories()


@pytest.mark.parametrize("filename", NOTEBOOKS)
def test_notebook_is_valid(filename: str) -> None:
    path = project_root() / "notebooks" / filename
    notebook = nbformat.read(path, as_version=nbformat.NO_CONVERT)
    nbformat.validate(notebook)
    assert notebook.cells[0].cell_type == "markdown"
    assert notebook.cells[0].source.startswith("# ")
    assert len(notebook.cells[0].source.splitlines()) > 2
    assert "## План исследования" in notebook.cells[1].source


def test_streamlit_startup_without_data() -> None:
    page = AppTest.from_file(str(project_root() / "app" / "main.py")).run()
    assert not page.exception
    assert page.title[0].value == load_config().project_name
