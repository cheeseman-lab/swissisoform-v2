"""The data root follows SWISSISO_DATA; the checkout root follows SWISSISO_ROOT."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_PRINT = (
    "from swissisoform import paths, references;"
    "from swissisoform.structure.fold import DEFAULT_CACHE_DIR;"
    "print(paths.ROOT, references.GTF.parent, references.OUT, DEFAULT_CACHE_DIR, sep='\\n')"
)


def _paths(**env: str) -> list[Path]:
    clean = {k: v for k, v in os.environ.items() if not k.startswith("SWISSISO_")}
    out = subprocess.run(
        [sys.executable, "-c", _PRINT], env=clean | env, capture_output=True, text=True, check=True
    )
    return [Path(line) for line in out.stdout.split()]


def test_data_paths_default_to_the_checkout() -> None:
    root, reference, output, fold = _paths()
    assert (root / "pyproject.toml").exists()
    assert reference == root / "data" / "reference"
    assert output == root / "data" / "output"
    assert fold == root / "data" / "cache" / "structure"


def test_data_paths_follow_swissiso_data(tmp_path: Path) -> None:
    root, reference, output, fold = _paths(SWISSISO_DATA=str(tmp_path))
    assert (root / "pyproject.toml").exists()
    assert (reference, output, fold) == (
        tmp_path / "reference",
        tmp_path / "output",
        tmp_path / "cache" / "structure",
    )


def test_every_module_imports_with_the_data_outside_the_checkout(tmp_path: Path) -> None:
    code = (
        "import importlib, pkgutil, swissisoform;"
        "[importlib.import_module(m.name)"
        " for m in pkgutil.walk_packages(swissisoform.__path__, 'swissisoform.')]"
    )
    clean = {k: v for k, v in os.environ.items() if not k.startswith("SWISSISO_")}
    env = clean | {"SWISSISO_DATA": str(tmp_path)}
    subprocess.run([sys.executable, "-c", code], env=env, check=True, capture_output=True)


def test_gpu_results_follow_swissiso_gpu_cache(tmp_path: Path) -> None:
    code = (
        "from swissisoform import paths;"
        "from swissisoform.plm.embed import DEFAULT_CACHE_DIR as plm;"
        "from swissisoform.plm.sae import DEFAULT_SAE_CACHE_DIR as sae;"
        "from swissisoform.structure.fold import DEFAULT_CACHE_DIR as fold;"
        "print(paths.CACHE, plm.parent, sae.parent, fold, sep='\\n')"
    )
    clean = {k: v for k, v in os.environ.items() if not k.startswith("SWISSISO_")}
    env = clean | {
        "SWISSISO_DATA": str(tmp_path / "data"),
        "SWISSISO_GPU_CACHE": str(tmp_path / "gpu"),
    }
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    )
    cache, plm, sae, fold = (Path(line) for line in out.stdout.split())
    assert cache == tmp_path / "data" / "cache"  # scratch and the other caches stay put
    assert (plm, sae, fold) == (
        tmp_path / "gpu" / "plm_esmc",
        tmp_path / "gpu" / "sae_esmc",
        tmp_path / "gpu" / "structure",
    )
