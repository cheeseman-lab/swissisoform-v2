r"""Build the per-init-site genome-LM training skeleton.

One row per genomic initiation site (``chrom:gstart:strand:codon``) — the
natural unit for a DNA foundation model (Evo2 / AlphaGenome). Carries
per-condition usage labels (``max_norm_{sample}`` + ``present_{sample}``),
reproducibility, full ORF/protein/gene provenance, and transcription context,
but **no DNA sequence**: window extraction is the consuming repo's concern.

This is the contract file a sibling embedding repo reads. See
``docs/training-skeleton-plan.md``.

Usage:
    python scripts/export/build_init_site_skeleton.py \\
        [--starts-dir <ribotish release>] [--out data/output/init_site_skeleton.parquet]
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from swissisoform.combine import dedupe_unique_init_sites
from swissisoform.io.starts import load_starts
from swissisoform.references import STARTS_DIR

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "data" / "output" / "init_site_skeleton.parquet"


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--starts-dir", type=Path, default=STARTS_DIR, help="ribotish release directory."
    )
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output skeleton parquet.")
    args = ap.parse_args()

    df = load_starts(args.starts_dir).frame
    sites = dedupe_unique_init_sites(df)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sites.to_parquet(args.out, index=False)
    print(f"Wrote {len(sites)} init sites × {sites.shape[1]} cols → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
