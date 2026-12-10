"""Per-base conservation over the catalog's exons, as a genome-keyed Track layer.

The ``conservation`` module reads PhyloP (241 mammals) and PhastCons BigWigs; this
extracts their per-base values once, over every base the catalog's ORFs touch
(their exons, the baseline's exons, and a window around each start for the TIS
codon and Kozak values), so compare and the MCP read positions rather than the
BigWigs. One ``conservation/bases/<chrom>.npz`` per chromosome, tracks
``phylop`` and ``phastcons``.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from swissisoform.layers.module import LayerModule, LayerSpec
from swissisoform.layers.shapes import OK
from swissisoform.layers.store import LayerStore

logger = logging.getLogger(__name__)

MODULE = "conservation"
LAYER = "bases"
TRACKS = ["phylop", "phastcons"]
START_PAD = 20  # covers the TIS codon and the 13-nt Kozak window on either strand


def _merge(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def catalog_regions(orfs: pd.DataFrame) -> dict[str, list[tuple[int, int]]]:
    """Merged, sorted intervals per chromosome covering every base the ORFs need."""
    per: dict[str, list[tuple[int, int]]] = {}
    for r in orfs.itertuples(index=False):
        ivs = per.setdefault(r.chrom, [])
        for exons in (r.orf_exons, r.canonical_orf_exons):
            ivs.extend((int(a), int(b)) for a, b in (exons if exons is not None else []))
            if exons is not None and len(exons):
                first = exons[0] if r.strand == "+" else exons[-1]
                edge = int(first[0]) if r.strand == "+" else int(first[1])
                ivs.append((max(edge - START_PAD, 0), edge + START_PAD))
        pos = int(r.position)
        ivs.append((max(pos - START_PAD, 0), pos + START_PAD))
    return {c: _merge([iv for iv in ivs if iv[1] > iv[0]]) for c, ivs in per.items()}


def _bw_chrom(bw, chrom: str) -> str | None:
    chroms = bw.chroms()
    alt = chrom[3:] if chrom.startswith("chr") else f"chr{chrom}"
    return chrom if chrom in chroms else (alt if alt in chroms else None)


def _values(bw, chrom: str, intervals: list[tuple[int, int]]) -> np.ndarray:
    name = _bw_chrom(bw, chrom)
    parts = []
    for a, b in intervals:
        if name is None or a >= bw.chroms()[name]:
            parts.append(np.full(b - a, np.nan, dtype=np.float32))
            continue
        end = min(b, bw.chroms()[name])
        v = np.asarray(bw.values(name, a, end), dtype=np.float32)
        parts.append(np.concatenate([v, np.full(b - end, np.nan, dtype=np.float32)]))
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.float32)


def write_conservation(
    orfs: pd.DataFrame, phylop_bw, phastcons_bw, store: LayerStore, part: str | None = None
) -> int:
    """Extract and write every chromosome's bases; returns the number of bases.

    With *part*, also records each chromosome as ``ok`` in the status table.
    """
    total, chroms = 0, []
    for chrom, ivs in sorted(catalog_regions(orfs).items()):
        values = np.column_stack(
            [_values(phylop_bw, chrom, ivs), _values(phastcons_bw, chrom, ivs)]
        )
        store.write_genome_track(MODULE, LAYER, chrom, ivs, values, TRACKS)
        total += len(values)
        chroms.append(chrom)
    if part is not None:
        store.write_status(MODULE, part, [(c, LAYER, OK) for c in chroms])
    return total


class Conservation(LayerModule):
    """Per-base PhyloP and PhastCons over the bases the shard's ORFs touch."""

    MODULE_NAME = MODULE
    UNIT = "shard"
    REQUIRES = ("conservation",)
    LAYERS = (
        LayerSpec(
            MODULE,
            LAYER,
            "track",
            "genome",
            "Zoonomia PhyloP and PhastCons over the catalog's ORF exons",
            columns=tuple(TRACKS),
        ),
    )

    def write_layers(self, catalog, unit: int, store: LayerStore, part: str) -> int:
        """Write the shard's bases; returns how many."""
        from swissisoform.modules.conservation import ConservationModule

        mod = ConservationModule(catalog.config())
        if mod._phylop_bw is None or mod._phastcons_bw is None:
            logger.warning("conservation: BigWigs not configured; layer not written")
            return 0
        orfs = catalog.orfs()
        orfs = orfs[orfs["gene_name"].isin(catalog.shard_genes(unit))]
        return write_conservation(orfs, mod._phylop_bw, mod._phastcons_bw, store, part)


__all__ = ["LAYER", "MODULE", "TRACKS", "Conservation", "catalog_regions", "write_conservation"]
