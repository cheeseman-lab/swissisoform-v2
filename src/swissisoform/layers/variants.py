"""Clinical variants (ClinVar, gnomAD, COSMIC) as a Variant layer, one key per gene.

Variants are fetched per gene and validated against the gene's canonical
transcript (``ClinicalModule.fetch_variants``); the layer holds exactly those
records, before any ORF touches them. ``pos`` is the genomic position; ``attrs``
keeps the whole record in its original key order, so compare rebuilds the
module's cache identical and every later step (isoform-frame revalidation,
region tags, ΔLLR) runs on the same input as ``run.py``.
"""

from __future__ import annotations

import pandas as pd

from swissisoform.layers.shapes import NO_DATA, OK
from swissisoform.layers.store import LayerStore

MODULE = "variants"
LAYER = "alleles"


def write_variants(by_gene: dict[str, list[dict]], store: LayerStore, part: str) -> None:
    """``{gene: fetched variant records}`` for one unit."""
    rows = [
        {
            "key": gene,
            "pos": h.get("genomic_pos"),
            "ref": h.get("ref"),
            "alt": h.get("alt"),
            "source": h.get("source"),
            "variant_id": h.get("variant_id"),
            "attrs": h,
        }
        for gene, hits in by_gene.items()
        for h in hits
    ]
    cols = ["key", "pos", "ref", "alt", "source", "variant_id", "attrs"]
    store.write_rows(MODULE, LAYER, part, pd.DataFrame(rows, columns=cols))
    store.write_status(
        MODULE, part, [(g, LAYER, OK if hits else NO_DATA) for g, hits in by_gene.items()]
    )


def read_variants(store: LayerStore, genes: list[str]) -> dict[str, list[dict]]:
    """The records per gene, in fetch order; genes never fetched are absent."""
    df = store.rows(MODULE, LAYER, genes)
    out: dict[str, list[dict]] = {
        g: [] for g in genes if store.status(MODULE, LAYER, g) in (OK, NO_DATA)
    }
    for gene, attrs in zip(df["key"], df["attrs"]) if not df.empty else []:
        out.setdefault(gene, []).append(attrs)
    return out


__all__ = ["LAYER", "MODULE", "read_variants", "write_variants"]
