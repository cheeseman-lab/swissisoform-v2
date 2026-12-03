"""Kozak context at every start the catalog's ORFs use, as a genome-keyed Feature layer.

One row per distinct start (each ORF's own and its baseline's), keyed by
chromosome, with ``strand`` and ``position`` (``TIS.position`` convention) to
find it again. ``start``/``end`` is the 13-nt window on the plus strand, ``name``
the start codon, ``score`` the partial Hamming distance, and ``attrs`` the
``initiation_context`` dict (context, Hamming distances, GC). Compare reads an
ORF's row and its baseline's: ``initiation_context`` and its canonical twin.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from swissisoform.assembly import canonical_start_position, extract_kozak_context
from swissisoform.layers.module import LayerModule, LayerSpec
from swissisoform.layers.shapes import NO_DATA, OK
from swissisoform.layers.store import LayerStore
from swissisoform.modules.initiation_context import kozak_features

MODULE = "initiation"
LAYER = "kozak"
COLUMNS = ["key", "start", "end", "type", "name", "score", "attrs", "strand", "position"]

Start = tuple[str, str, int]  # chrom, strand, TIS.position


def _exons(v: Any) -> list:
    return [] if v is None else list(v)


def baseline_start(canonical_orf_exons: Any, strand: str) -> int | None:
    """The baseline's start position, as assembly finds it for ``canonical_kozak_context``."""
    return canonical_start_position(_exons(canonical_orf_exons), strand)


def start_sites(orfs: pd.DataFrame) -> list[Start]:
    """Every distinct start the ORFs and their baselines use, sorted."""
    out: set[Start] = set()
    for r in orfs.itertuples(index=False):
        out.add((r.chrom, r.strand, int(r.position)))
        pos = baseline_start(r.canonical_orf_exons, r.strand)
        if pos is not None:
            out.add((r.chrom, r.strand, pos))
    return sorted(out)


def _window(strand: str, position: int) -> tuple[int, int]:
    a, b = (position - 9, position + 4) if strand == "+" else (position - 4, position + 9)
    return max(a, 0), max(b, 0)


def write_kozak(orfs: pd.DataFrame, fasta: Any, store: LayerStore, part: str) -> int:
    """Write the Kozak row of every start in *orfs*; returns the row count."""
    rows = []
    for chrom, strand, pos in start_sites(orfs):
        context = extract_kozak_context(fasta, chrom, pos, strand)
        feats = kozak_features(context)
        a, b = _window(strand, pos)
        rows.append(
            {
                "key": chrom,
                "start": a,
                "end": b,
                "type": "kozak",
                "name": context[9:12] if context else None,
                "score": feats["kozak_hamming_partial"],
                "attrs": feats,
                "strand": strand,
                "position": pos,
            }
        )
    store.write_rows(MODULE, LAYER, part, pd.DataFrame(rows, columns=COLUMNS))
    chroms = sorted({r["key"] for r in rows})
    status = [(c, LAYER, OK) for c in chroms] or [("", LAYER, NO_DATA)]
    store.write_status(MODULE, part, status)
    return len(rows)


class KozakLayer:
    """Kozak rows by start, read once from a store."""

    def __init__(self, store: LayerStore) -> None:
        """Index every row of *store*'s ``initiation/kozak`` layer."""
        df = store.rows(MODULE, LAYER)
        self._by_start: dict[Start, dict] = {
            (k, s, int(p)): a
            for k, s, p, a in zip(
                df.get("key", []), df.get("strand", []), df.get("position", []), df.get("attrs", [])
            )
        }

    def get(self, chrom: str, strand: str, position: int | None) -> dict | None:
        """The ``initiation_context`` dict at a start, or None when it has no row."""
        if position is None:
            return None
        return self._by_start.get((chrom, strand, int(position)))


class Initiation(LayerModule):
    """The Kozak row of every start the shard's ORFs and baselines use."""

    MODULE_NAME = MODULE
    UNIT = "shard"
    REQUIRES = ("initiation_context",)
    LAYERS = (LayerSpec(MODULE, LAYER, "feature", "genome", "Kozak window of every start in use"),)

    def write_layers(self, catalog, unit: int, store: LayerStore, part: str) -> int:
        """Write the shard's starts; returns the row count."""
        import pysam

        orfs = catalog.orfs()
        orfs = orfs[orfs["gene_name"].isin(catalog.shard_genes(unit))]
        with pysam.FastaFile(catalog.meta["genome"]) as fasta:
            return write_kozak(orfs, fasta, store, part)


__all__ = ["Initiation", "KozakLayer", "baseline_start", "start_sites", "write_kozak"]
