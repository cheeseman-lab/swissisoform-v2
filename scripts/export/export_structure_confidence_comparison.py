"""Compare per-residue confidence (pLDDT) between two fold backends.

Compares the two structure caches, one row per protein folded by BOTH
backends. Which two is given on the command line (``--a`` / ``--b``, any of
``structure.fold.BACKENDS`` plus ``esmfold2`` for the folds the esm package
wrote); the default compares today's folds against that old cache.

For each sequence hash present in both backends' cache directories:
  - pull the per-residue pLDDT vector from each confidence.json
  - cosine similarity of the two vectors (+ Pearson r and MAE as more
    discriminative companions — see notes below)
  - side-by-side + delta of the metrics.json scalars (plddt_mean, plddt_std, ptm)

Reads the caches read-only; writes one new CSV. Does not touch the pipeline.

Usage:
    python scripts/export/export_structure_confidence_comparison.py
    python scripts/export/export_structure_confidence_comparison.py --a boltz2 --b ef2-fast
    # → data/output/cheeseman_13gene/structure_confidence_comparison.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from swissisoform.structure.fold import DEFAULT_BACKEND, DEFAULT_CACHE_DIR, backend_dir, load_cache

ROOT = Path(__file__).resolve().parents[2]
# The fold cache's layout belongs to fold.py; naming it again here is how an
# export silently stops seeing a relocated cache — so the directory for a backend
# comes from backend_dir(), and the backends themselves are arguments.
CACHE = DEFAULT_CACHE_DIR
# Whether to write the full per-residue vectors into the CSV (semicolon-joined,
# rounded). They make cells very wide; set False to keep the CSV scalar-only.
INCLUDE_VECTORS = True
VEC_ROUND = 4


def _load(backend: str, h: str) -> tuple[list[float] | None, dict]:
    """Per-residue pLDDT and the metrics dict for one cached fold.

    Reads through ``fold.load_cache`` rather than re-deriving the cache layout,
    so a change to where folds live reaches this export too.
    """
    cached = load_cache(h, backend=backend) or {}
    plddt = (cached.get("confidence") or {}).get("plddt")
    return plddt, cached.get("metrics") or {}


def main(argv: list[str] | None = None) -> int:
    """Build the per-residue confidence comparison CSV for two backends."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path,
                   default=ROOT / "data" / "output" / "cheeseman_13gene"
                   / "structure_confidence_comparison.csv")
    p.add_argument("--a", default=DEFAULT_BACKEND, help="first backend (default: %(default)s)")
    p.add_argument("--b", default="esmfold2", help="second backend (default: %(default)s)")
    args = p.parse_args(argv)
    a_backend, b_backend = args.a, args.b

    a_dir, b_dir = CACHE / backend_dir(a_backend), CACHE / backend_dir(b_backend)
    for backend, d in ((a_backend, a_dir), (b_backend, b_dir)):
        if not d.is_dir():
            p.error(f"no cache for backend {backend!r} at {d}")
    a_hashes = {d.name for d in a_dir.iterdir() if d.is_dir()}
    b_hashes = {d.name for d in b_dir.iterdir() if d.is_dir()}
    both = sorted(a_hashes & b_hashes)
    print(f"{a_backend}={len(a_hashes)} {b_backend}={len(b_hashes)} "
          f"in_both={len(both)}  ({a_backend}_only={len(a_hashes - b_hashes)}, "
          f"{b_backend}_only={len(b_hashes - a_hashes)})")

    rows: list[dict] = []
    for h in both:
        a_vec, a_met = _load(a_backend, h)
        b_vec, b_met = _load(b_backend, h)

        cos = pear = mae = None
        len_a = len(a_vec) if a_vec else None
        len_b = len(b_vec) if b_vec else None
        if a_vec and b_vec:
            n = min(len(a_vec), len(b_vec))  # align to overlap if lengths differ
            x, y = np.asarray(a_vec[:n], float), np.asarray(b_vec[:n], float)
            if n and np.linalg.norm(x) and np.linalg.norm(y):
                cos = float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))
                pear = float(np.corrcoef(x, y)[0, 1]) if n > 1 else None
                mae = float(np.mean(np.abs(x - y)))

        row = {
            "hash": h,
            f"len_{a_backend}": len_a,
            f"len_{b_backend}": len_b,
            "len_mismatch": (len_a != len_b),
            "cosine_similarity": cos,
            "pearson_r": pear,
            "mae": mae,
            f"status_{a_backend}": a_met.get("status"),
            f"status_{b_backend}": b_met.get("status"),
        }
        for field in ("plddt_mean", "plddt_std", "ptm"):
            av, bv = a_met.get(field), b_met.get(field)
            row[f"{a_backend}_{field}"] = av
            row[f"{b_backend}_{field}"] = bv
            row[f"delta_{field}"] = (
                (bv - av) if isinstance(av, (int, float)) and isinstance(bv, (int, float))
                else None
            )
        if INCLUDE_VECTORS:
            row[f"plddt_{a_backend}"] = (
                ";".join(f"{v:.{VEC_ROUND}f}" for v in a_vec) if a_vec else ""
            )
            row[f"plddt_{b_backend}"] = (
                ";".join(f"{v:.{VEC_ROUND}f}" for v in b_vec) if b_vec else ""
            )
        rows.append(row)

    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"wrote {len(df)} rows x {len(df.columns)} cols → {args.out}")
    if len(df):
        print(f"  cosine: mean={df['cosine_similarity'].mean():.4f} "
              f"min={df['cosine_similarity'].min():.4f}")
        print(f"  pearson_r: mean={df['pearson_r'].mean():.4f} "
              f"min={df['pearson_r'].min():.4f}")
        print(f"  delta_plddt_mean ({b_backend}-{a_backend}): "
              f"mean={df['delta_plddt_mean'].mean():.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
