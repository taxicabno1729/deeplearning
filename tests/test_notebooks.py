"""Notebooks must stay valid JSON with a well-formed cell list."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_notebooks_are_valid_json():
    notebooks = sorted(ROOT.glob("*.ipynb"))
    assert notebooks, "expected notebooks at repo root"
    for path in notebooks:
        nb = json.loads(path.read_text())
        assert nb["nbformat"] == 4
        assert isinstance(nb["cells"], list)
        for cell in nb["cells"]:
            assert "cell_type" in cell
            assert "source" in cell
