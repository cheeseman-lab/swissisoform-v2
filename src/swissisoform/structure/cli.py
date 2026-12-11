"""CLI entrypoint: precompute ESMFold2 (esm package or cf-ef2) / Boltz-2 / Chai-1 structures.

Invoked from ``scripts/slurm/run_fold.sbatch`` on a GPU node. Reads a FASTA,
dedupes by sequence hash, runs the chosen backend, writes per-protein
cache directories under ``data/cache/structure/<backend_dir>/<hash>/``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from swissisoform.io.canonical import read_fasta
from swissisoform.structure.fold import (
    BACKENDS,
    DEFAULT_BACKEND,
    DEFAULT_CACHE_DIR,
    DEFAULT_MAX_SEQ_LEN,
    precompute_fold,
)


def main(argv: list[str] | None = None) -> int:
    """Run structure precompute over a FASTA and populate the cache."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fasta", type=Path, help="FASTA of proteins to fold.")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Root cache directory (per-backend subdirs underneath).",
    )
    parser.add_argument(
        "--backend",
        choices=BACKENDS,
        default=DEFAULT_BACKEND,
        help="Folding backend (default: esmfold2).",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=DEFAULT_MAX_SEQ_LEN,
        help="Skip sequences longer than this (status=too_long).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    if not args.fasta.exists():
        print(f"FASTA not found: {args.fasta}", file=sys.stderr)
        return 2

    seqs = read_fasta(args.fasta)
    if not seqs:
        print(f"No sequences in {args.fasta}", file=sys.stderr)
        return 2

    try:
        res = precompute_fold(
            seqs,
            backend=args.backend,
            cache_dir=args.cache_dir,
            max_seq_len=args.max_seq_len,
            inline=True,
        )
    except FileNotFoundError as exc:  # a backend's binary is not built (cfef2)
        print(exc, file=sys.stderr)
        return 2
    n_ok = sum(1 for e in res.values() if ((e or {}).get("metrics") or {}).get("status") == "ok")
    print(f"{n_ok}/{len(seqs)} folded ok; {len(res)} cache entries under {args.cache_dir}")
    # Every protein failing is an environment or model problem, not a protein one:
    # fail the job so Slurm / Nextflow show it instead of a silent success.
    return 0 if n_ok or not seqs else 1


if __name__ == "__main__":
    sys.exit(main())
