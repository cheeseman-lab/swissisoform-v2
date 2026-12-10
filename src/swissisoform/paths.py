"""Where the checkout and its data live.

Every module takes its data paths from here. ``SWISSISO_ROOT`` and
``SWISSISO_DATA`` move them: a package installed into a container has no
checkout above it, and a run may read data mounted somewhere else.
``SWISSISO_GPU_CACHE`` moves the GPU results alone (ESM-C, SAE, folds): a
workflow step reads and writes them in the directory it was handed
(``workflow/gpu.py``).
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("SWISSISO_ROOT") or Path(__file__).resolve().parents[2])
DATA_DIR = Path(os.environ.get("SWISSISO_DATA") or ROOT / "data")

REFERENCE = DATA_DIR / "reference"
CACHE = DATA_DIR / "cache"
GPU_CACHE = Path(os.environ.get("SWISSISO_GPU_CACHE") or CACHE)
OUTPUT = DATA_DIR / "output"
# One root for all transient scratch (never the repo root or /tmp: shared HPC).
SCRATCH = CACHE / "tmp"

__all__ = ["CACHE", "DATA_DIR", "GPU_CACHE", "OUTPUT", "REFERENCE", "ROOT", "SCRATCH"]
