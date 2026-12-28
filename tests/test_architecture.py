"""Repo hygiene: no machine paths in the library, no code at the root, declared files exist."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

from swissisoform.setup import databases

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "path",
    sorted((REPO_ROOT / "src").rglob("*.py")),
    ids=lambda p: str(p.relative_to(REPO_ROOT)),
)
def test_library_has_no_machine_paths(path):
    found = re.findall(r"""["'](?:/lab/|/home/|/tmp/)[^"']*""", path.read_text())
    assert not found, f"take the path from swissisoform.paths or the environment: {found}"


def test_no_code_at_repo_root():
    assert not [p.name for p in REPO_ROOT.iterdir() if p.suffix in {".py", ".ipynb"}]


def test_declared_license_exists():
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]
    assert (REPO_ROOT / project["license"]["file"]).is_file()


def test_gencode_setup_runs_a_script_that_exists(monkeypatch):
    calls = []
    monkeypatch.setattr(databases, "run", calls.append)
    databases.setup_gencode()
    assert Path(calls[0][1]).is_file()
