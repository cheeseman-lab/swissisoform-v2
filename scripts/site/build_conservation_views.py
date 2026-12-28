"""Thin CLI for the per-isoform conservation views the isoform page draws.

Logic lives in ``swissisoform.site.conservation_views``. Reads a workflow
campaign's published layer store (``<run>/layers``) and catalog ORF table
(``<run>/orfs.parquet``), and writes one row per ORF of the paired table:
the per-residue PhyloP/PhastCons track and the species tree with each species'
frame result, as JSON text.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from swissisoform.io.pairs import load_paired
from swissisoform.site.conservation_views import write_conservation_views


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", required=True, type=Path, help="The run's layers/ directory.")
    parser.add_argument("--orfs", required=True, type=Path, help="The run's orfs.parquet.")
    parser.add_argument(
        "--parquet", required=True, type=Path,
        help="pairs.parquet (tis_id column drives the subset).",
    )
    parser.add_argument("--out", required=True, type=Path, help="Output parquet path.")
    args = parser.parse_args()

    for path in (args.layers, args.orfs, args.parquet):
        if not path.exists():
            raise SystemExit(f"Not found: {path}")

    tis_ids = load_paired(args.parquet, ["tis_id"])["tis_id"].astype(str)
    orfs = pd.read_parquet(args.orfs)
    n = write_conservation_views(args.layers, orfs, args.out, tis_ids=tis_ids)
    missing = len(set(tis_ids) - set(orfs["tis_id"].astype(str)))
    print(f"Wrote conservation views for {n} ORFs → {args.out}")
    if missing:
        print(f"  note: {missing} tis_id(s) of {args.parquet} are not in {args.orfs}")


if __name__ == "__main__":
    main()
