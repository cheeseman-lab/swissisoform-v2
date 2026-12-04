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


def write_psms_by_dataset(
    by_dataset: dict[tuple[str, str], dict[str, Any]], store: LayerStore, part: str
) -> None:
    """``psms_by_dataset``: one row per (peptide, dataset), the evidence ``psms`` merges."""
    rows = [
        {"key": pep, "dataset": ds, **{k: m.get(k) for k in METRICS}}
        for (pep, ds), m in sorted(by_dataset.items())
    ]
    cols = ["key", "dataset", *METRICS]
    store.write_rows(
        MODULE, "psms_by_dataset", part, pd.DataFrame(rows, columns=cols, dtype=object)
    )


def write_peptides(
    proteins: dict[str, str],
    by_dataset: dict[tuple[str, str], dict[str, Any]],
    store: LayerStore,
    part: str,
) -> None:
    """``peptides``: each protein's tryptic peptides (the module's digest) with their PSMs.

    Feature rows per ``protein_hash``: ``start``/``end`` the peptide's residues,
    ``name`` the peptide, ``score`` its best hyperscore over datasets (None when
    no confident PSM), ``attrs`` the PSM count, best p-value and the datasets.
    """
    from swissisoform.evidence.d3_mass_spec.massspec import tryptic_digest

    per_pep: dict[str, dict[str, Any]] = {}
    for (pep, ds), m in by_dataset.items():
        agg = per_pep.setdefault(
            pep, {"hyperscore": None, "pvalue": None, "n_psms": 0, "datasets": []}
        )
        agg["n_psms"] += m["n_psms"]
        for k, best in (("hyperscore", max), ("pvalue", min)):
            if m[k] is not None:
                agg[k] = m[k] if agg[k] is None else best(agg[k], m[k])
        agg["datasets"].append(ds)
    rows, status = [], []
    for h, seq in sorted(proteins.items()):
        for d in tryptic_digest(seq):
            ev = per_pep.get(d["peptide"])
            rows.append(
                {
                    "key": h,
                    "start": d["pos"],
                    "end": d["end"],
                    "type": "tryptic",
                    "name": d["peptide"],
                    "score": ev["hyperscore"] if ev else None,
                    "attrs": {
                        "n_psms": ev["n_psms"] if ev else 0,
                        "pvalue": ev["pvalue"] if ev else None,
                        "datasets": sorted(ev["datasets"]) if ev else [],
                    },
                }
            )
        status.append((h, "peptides", OK))
    cols = ["key", "start", "end", "type", "name", "score", "attrs"]
    store.write_rows(MODULE, "peptides", part, pd.DataFrame(rows, columns=cols, dtype=object))
    store.write_status(MODULE, part, status)


__all__ = [
    "LAYER",
    "METRICS",
    "MODULE",
    "read_validated",
    "write_peptides",
    "write_psms",
    "write_psms_by_dataset",
]
