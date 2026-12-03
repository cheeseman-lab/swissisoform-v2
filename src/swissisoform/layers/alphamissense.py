"""AlphaMissense over the catalog's ORF exons, as a genome-keyed Variant layer.

Today ``varianteffect`` looks AlphaMissense up only for clinical variants. This
layer holds every scored substitution over the bases the catalog's ORFs touch
(``layers.conservation.catalog_regions``), one row per (position, alt,
transcript) in the table's order, keyed by chromosome. ``pos`` is 0-based (as
every layer); ``attrs`` keeps the 1-based ``POS`` and the table's fields.

``lookup_from_layer`` answers ``AlphaMissenseLookup.lookup`` from it, with the
same rules (prefer the matching transcript, else the first row).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from swissisoform.clinical.alphamissense import AlphaMissenseLookup, _strip_version
from swissisoform.layers.conservation import catalog_regions
from swissisoform.layers.module import LayerModule, LayerSpec
from swissisoform.layers.shapes import NO_DATA, OK, Interval
from swissisoform.layers.store import LayerStore

MODULE = "alphamissense"
LAYER = "missense"
COLUMNS = ["key", "pos", "ref", "alt", "source", "variant_id", "attrs"]


def write_alphamissense(
    orfs: pd.DataFrame, lookup: AlphaMissenseLookup, store: LayerStore, part: str
) -> int:
    """Every AlphaMissense row over the ORFs' regions; returns the row count."""
    tbx = lookup._handle()
    rows, status = [], []
    for chrom, regions in sorted(catalog_regions(orfs).items()):
        n0 = len(rows)
        for start, end in regions:
            try:
                lines = list(tbx.fetch(chrom, start, end)) if tbx is not None else []
            except (ValueError, OSError):
                lines = []
            for line in lines:
                f = line.split("\t")
                if len(f) < 10:
                    continue
                try:
                    score = float(f[8])
                except ValueError:
                    continue
                rows.append(
                    {
                        "key": chrom,
                        "pos": int(f[1]) - 1,
                        "ref": f[2],
                        "alt": f[3],
                        "source": "alphamissense",
                        "variant_id": f"{chrom}:{f[1]}:{f[2]}>{f[3]}:{f[6]}",
                        "attrs": {
                            "POS": int(f[1]),
                            "am_pathogenicity": score,
                            "am_class": f[9],
                            "protein_variant": f[7],
                            "transcript_id": f[6],
                            "uniprot_id": f[5],
                        },
                    }
                )
        status.append((chrom, LAYER, OK if len(rows) > n0 else NO_DATA))
    store.write_rows(MODULE, LAYER, part, pd.DataFrame(rows, columns=COLUMNS, dtype=object))
    store.write_status(MODULE, part, status)
    return len(rows)


def lookup_from_layer(
    store: LayerStore, chrom: str, pos: int, ref: str, alt: str, *, transcript_id: str | None = None
) -> dict[str, Any] | None:
    """``AlphaMissenseLookup.lookup`` (1-based *pos*) answered from the layer."""
    if not chrom or not isinstance(pos, int) or pos <= 0:
        return None
    if not ref or not alt or len(ref) != 1 or len(alt) != 1:
        return None
    v = store.variants(MODULE, LAYER, Interval("genome", chrom, pos - 1, pos)).variants
    want = _strip_version(transcript_id)
    first = None
    for r in v.to_dict("records"):
        if r["ref"].upper() != ref.upper() or r["alt"].upper() != alt.upper():
            continue
        a = r["attrs"]
        rec = {
            k: a[k]
            for k in (
                "am_pathogenicity",
                "am_class",
                "protein_variant",
                "transcript_id",
                "uniprot_id",
            )
        }
        if want is not None and _strip_version(a["transcript_id"]) == want:
            return rec
        first = first or rec
    return first


class AlphaMissense(LayerModule):
    """Every AlphaMissense score over the shard's ORF exons."""

    MODULE_NAME = MODULE
    UNIT = "shard"
    REQUIRES = ("clinical", "varianteffect")
    LAYERS = (LayerSpec(MODULE, LAYER, "variant", "genome", "AlphaMissense scores over ORF exons"),)

    def write_layers(self, catalog, unit: int, store: LayerStore, part: str) -> int:
        """Write the shard's rows; nothing when no AlphaMissense table is configured."""
        cfg = catalog.config()
        am_db = cfg.clinical.alphamissense_db if cfg.clinical else None
        if am_db is None:
            return 0
        orfs = catalog.shard_orfs(unit)
        return write_alphamissense(orfs, AlphaMissenseLookup(am_db), store, part)


__all__ = ["LAYER", "MODULE", "AlphaMissense", "lookup_from_layer", "write_alphamissense"]
