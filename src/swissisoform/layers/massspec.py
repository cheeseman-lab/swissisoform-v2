"""PepQuery's confident peptide-spectrum matches as a layer, one key per peptide.

``PEPQUERY_COLLECT`` aggregates every search's ``psm_rank.txt`` across datasets
(``parse_psm_rank_files``) into hyperscore, p-value and PSM count per peptide;
this layer holds exactly those, in place of ``validated.json``. Compare reads
them back as the ``{peptide: metrics}`` dict ``MassSpecModule`` takes, and
keeps the isoform-unique logic (which peptides are diagnostic of which ORF).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from swissisoform.layers.shapes import OK
from swissisoform.layers.store import LayerStore

MODULE = "massspec"
LAYER = "psms"
METRICS = ("hyperscore", "n_psms", "pvalue")  # validated.json's (sorted) key order


def write_psms(validated: dict[str, dict[str, Any]], store: LayerStore, part: str) -> None:
    """``{peptide: {hyperscore, n_psms, pvalue}}`` as rows keyed by peptide."""
    extra = {k for m in validated.values() for k in m} - set(METRICS)
    if extra:
        raise ValueError(f"unexpected PSM metrics {sorted(extra)}")
    rows = [{"key": p, **{k: m.get(k) for k in METRICS}} for p, m in sorted(validated.items())]
    store.write_rows(MODULE, LAYER, part, pd.DataFrame(rows, columns=["key", *METRICS]))
    store.write_status(MODULE, part, [(p, LAYER, OK) for p in sorted(validated)])


def _plain(v):
    return v.item() if hasattr(v, "item") else v


def read_validated(store: LayerStore, peptides: list[str] | None = None) -> dict[str, dict]:
    """The confident peptides (all, or those in *peptides*) with their metrics."""
    df = store.rows(MODULE, LAYER, peptides)
    return {r["key"]: {k: _plain(r[k]) for k in METRICS} for r in df.to_dict("records")}


__all__ = ["LAYER", "METRICS", "MODULE", "read_validated", "write_psms"]
