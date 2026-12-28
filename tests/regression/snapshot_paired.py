"""Regression snapshot of the 13-gene paired output.

Captures a run's paired table (``pairs.parquet`` and the ``prot_annot.parquet`` it
joins) so any refactor can prove the 13-gene run is unchanged, and compares the
two as ``io.pairs.load_paired`` reads them: every column, protein columns
included, by its old name. Run ``capture`` once to write the baseline, then
``compare`` after each refactor task. A legacy ``all_paired.parquet`` baseline or
run is read as is.

Usage:
    python tests/regression/snapshot_paired.py capture   # write baseline (pre-refactor)
    python tests/regression/snapshot_paired.py compare    # assert current == baseline
    python tests/regression/snapshot_paired.py compare --paired <run dir>  # a scratch run
    ... --baseline tests/regression/baseline/cheeseman_test               # another baseline
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from swissisoform.io.pairs import PROT_ANNOT_FILE, load_paired, paired_file, prot_annot_for

ROOT = Path(__file__).resolve().parents[2]
PAIRED = ROOT / "data" / "output" / "cheeseman_13gene"
BASELINE = ROOT / "tests" / "regression" / "baseline" / "cheeseman_13gene"
SORT_KEYS = ["gene_name", "tis_id"]


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(SORT_KEYS).reset_index(drop=True)
    return df[sorted(df.columns)]


def capture(paired: Path = PAIRED, baseline: Path = BASELINE) -> None:
    # Byte copies: re-writing through pandas loses the paired table's pinned
    # schema (the tag structs). Rows are ordered at compare time.
    source = paired_file(paired)
    if source is None:
        raise SystemExit(f"no paired table at {paired}")
    baseline.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, baseline / source.name)
    annot = prot_annot_for(source)
    if annot is not None:
        shutil.copyfile(annot, baseline / PROT_ANNOT_FILE)
    print(f"baseline written: {baseline}")


#: Float tolerances. Default: relative 1e-9 (summation-order noise, e.g. RMSD
#: superposition). SignalP/TargetP probabilities are float32 model outputs printed
#: to 6 decimals and move by ~1e-5 between runs: absolute 1e-4.
REL_TOL = 1e-9
ABS_TOL = {"signalp": 1e-4, "targetp": 1e-4}
#: Fields holding a file path: compared from their ``/data/`` component on, so two
#: checkouts (even one since removed) reaching one file through their own ``data``
#: link agree.
PATH_FIELDS = ("hal_path", "phylop_bigwig", "phastcons_bigwig")


def _data_path(path: str) -> str:
    resolved = os.path.realpath(path)
    return resolved[resolved.index("/data/") :] if "/data/" in resolved else resolved
#: PIRSR hits' E-values: InterProScan runs PIRSR with ``hmmsearch`` and no fixed Z,
#: so the E-value scales with the number of proteins per call (0.83-0.94x seen).
#: Nothing downstream reads ``score``; names and positions stay exact.
BATCH_SCORE_RTOL = {"PIRSR": 0.2}
_NUM = re.compile(r"-?\d+\.\d+")


def _close(a, b, atol: float) -> bool:
    """Equal, NaN == NaN, floats within tolerance, recursing into dicts / lists / arrays."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close_field(a, b, k, atol) for k in a)
    if isinstance(a, (list, tuple, np.ndarray)) and isinstance(b, (list, tuple, np.ndarray)):
        return len(a) == len(b) and all(_close(x, y, atol) for x, y in zip(a, b))
    if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
        if np.isnan(a) or np.isnan(b):
            return bool(np.isnan(a) and np.isnan(b))
        return bool(np.isclose(a, b, rtol=REL_TOL, atol=atol))
    if a is None or b is None:
        return a is b or (pd.isna(a) and pd.isna(b))
    if atol and isinstance(a, str) and isinstance(b, str) and a != b:
        # Probabilities printed inside text, e.g. SignalP's "CS pos: 23-24. Pr: 0.9078".
        na, nb = _NUM.findall(a), _NUM.findall(b)
        return (
            _NUM.split(a) == _NUM.split(b)
            and len(na) == len(nb)
            and all(
                np.isclose(float(x), float(y), rtol=0.0, atol=atol * (1 + 1e-9))
                for x, y in zip(na, nb)
            )
        )
    return bool(a == b)


def _close_field(a: dict, b: dict, k, atol: float) -> bool:
    x, y = a[k], b[k]
    if k in PATH_FIELDS and isinstance(x, str) and isinstance(y, str):
        return _data_path(x) == _data_path(y)
    same_db = k == "score" and a.get("db") == b.get("db")
    rtol = BATCH_SCORE_RTOL.get(a.get("db")) if same_db else None
    if rtol is not None and isinstance(x, float) and isinstance(y, float):
        return bool(np.isclose(x, y, rtol=rtol, atol=0.0))
    return _close(x, y, atol)


def compare(paired: Path = PAIRED, baseline: Path = BASELINE) -> bool:
    """Exact, except the tolerances above and resolved ``PATH_FIELDS``."""
    if not baseline.exists():
        print(f"no baseline at {baseline} — run `capture` first")
        return False
    cur = _normalize(load_paired(paired))
    base = _normalize(load_paired(baseline))
    if list(cur.columns) != list(base.columns):
        only_cur = sorted(set(cur.columns) - set(base.columns))
        only_base = sorted(set(base.columns) - set(cur.columns))
        print(f"COLUMNS differ — added {only_cur} / removed {only_base}")
        return False
    if cur.shape != base.shape:
        print(f"SHAPE differs: current {cur.shape} vs baseline {base.shape}")
        return False
    n_tol, changed = 0, []
    for col in cur.columns:
        if cur[col].equals(base[col]):
            continue
        atol = next((t for k, t in ABS_TOL.items() if k in col), 0.0)
        bad = [i for i, (x, y) in enumerate(zip(cur[col], base[col])) if not _close(x, y, atol)]
        if bad:
            changed.append((col, len(bad)))
        else:
            n_tol += 1
    for col, n in changed:
        print(f"  column changed: {col} ({n} rows)")
    print(f"{n_tol} columns equal within tolerance")
    print("MATCH" if not changed else "MISMATCH")
    return not changed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["capture", "compare"], nargs="?", default="compare")
    ap.add_argument("--paired", type=Path, default=PAIRED)
    ap.add_argument("--baseline", type=Path, default=BASELINE)
    args = ap.parse_args()
    if args.cmd == "capture":
        capture(args.paired, args.baseline)
        return 0
    return 0 if compare(args.paired, args.baseline) else 1


if __name__ == "__main__":
    sys.exit(main())
