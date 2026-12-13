"""Пути к файлам проекта, независимые от текущего рабочего каталога."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath


def project_root() -> Path:
    """Найти корень репозитория по расположению установленного исходного пакета.

    FileNotFoundError возникает, если пакет расположен вне исходного дерева.
    """
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() and (parent / "configs").is_dir():
            return parent
    raise FileNotFoundError(
        "Не найден корень rusputwin. Установите пакет командой pip install -e ."
    )


def relative_project_path(value: str) -> PurePosixPath:
    """Проверить переносимый путь из YAML. При неверном пути возникает ValueError."""
    path = PurePosixPath(value)
    windows_path = PureWindowsPath(value)
    if (
        not path.parts
        or path.is_absolute()
        or windows_path.anchor
        or ".." in path.parts
        or any(ord(char) < 32 or char in '\\:*?"<>|' for char in value)
        or any(
            part.endswith((" ", ".")) or PureWindowsPath(part).is_reserved() for part in path.parts
        )
    ):
        raise ValueError(f"Ожидался относительный путь внутри проекта: {value!r}")
    return path


@dataclass(frozen=True)
class ProjectPaths:
    """Абсолютный корень и разрешённые рабочие каталоги из конфигурации."""

    root: Path
    directories: Mapping[str, Path]

    @classmethod
    def from_config(
        cls, directories: Mapping[str, PurePosixPath], *, root: Path | None = None
    ) -> "ProjectPaths":
        """Разрешить каталоги относительно root или корня исходного проекта.

        ValueError возникает, если путь выходит за корень, в том числе через ссылку.
        FileNotFoundError возникает, если корень проекта определить не удалось.
        """
        root = project_root() if root is None else root.resolve()
        resolved = {}
        for name, relative in directories.items():
            path = root.joinpath(*relative.parts).resolve()
            if path == root or not path.is_relative_to(root):
                raise ValueError(f"Каталог {name} должен находиться внутри {root}: {relative}")
            resolved[name] = path
        return cls(root=root, directories=resolved)

    def validate_directories(self) -> None:
        """Проверить структуру рабочих каталогов. При пропуске возникает FileNotFoundError."""
        missing = [
            str(path.relative_to(self.root))
            for path in self.directories.values()
            if not path.is_dir()
        ]
        if missing:
            raise FileNotFoundError(f"Отсутствуют рабочие каталоги: {', '.join(missing)}")
