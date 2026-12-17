"""Checks for safe conversion of visual selections to draft labels."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "local_annotations",
    Path(__file__).resolve().parents[1] / "scripts/prepare_local_annotations.py",
)
annotations = importlib.util.module_from_spec(spec)
spec.loader.exec_module(annotations)


def test_unknown_is_not_background_and_invalid_pixels_are_excluded():
    valid = np.ones((4, 5), dtype=np.uint8)
    valid[1, 1] = 0
    result = annotations.build_draft(
        valid,
        [
            {"label": 1, "window": [0, 2, 0, 2]},
            {"label": 0, "window": [2, 4, 3, 5]},
        ],
    )
    assert result.dtype == np.uint8
    assert np.count_nonzero(result == 1) == 3
    assert np.count_nonzero(result == 0) == 4
    assert result[1, 1] == result[0, 4] == 255


def test_conflicting_overlaps_are_rejected():
    with pytest.raises(ValueError, match="Contradictory"):
        annotations.build_draft(
            np.ones((3, 3)),
            [
                {"label": 0, "window": [0, 2, 0, 2]},
                {"label": 1, "window": [1, 3, 1, 3]},
            ],
        )


@pytest.mark.parametrize(
    "selection",
    [
        {"label": 2, "window": [0, 1, 0, 1]},
        {"label": True, "window": [0, 1, 0, 1]},
        {"label": 1, "window": [-1, 1, 0, 1]},
        {"label": 1, "window": [0, 4, 0, 1]},
        {"label": 1, "window": [0, 0, 0, 1]},
        {"label": 1, "window": [0, 1.5, 0, 1]},
    ],
)
def test_invalid_selections_fail(selection):
    with pytest.raises(ValueError):
        annotations.build_draft(np.ones((3, 3)), [selection])


def test_existing_annotation_is_preserved(tmp_path):
    path = tmp_path / "park_labels_draft.tif"
    original = b"existing edited draft"
    path.write_bytes(original)
    with pytest.raises(FileExistsError, match="Preserving"):
        annotations.save_draft(path, np.zeros((2, 2)), None, {})
    assert path.read_bytes() == original
