"""Mass spec as layers: PepQuery's confident PSMs per peptide, and each protein's digest.

``PEPQUERY_COLLECT`` aggregates every search's ``psm_rank.txt`` across datasets
(``parse_psm_rank_files``) into hyperscore, p-value and PSM count per peptide
(``psms``, ``psms_by_dataset``), and writes each catalog protein's tryptic digest
with that evidence (``peptides``). Compare (``compare.massspec``) reads the digest
and the PSMs and keeps the ORF logic: which peptides are diagnostic of which ORF,
unique against its canonical, and validated for its gene.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from swissisoform.layers.module import LayerModule, LayerSpec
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


def searched_any(store: LayerStore) -> bool:
    """Whether any search reached PEPQUERY_COLLECT (it wrote the ``psms`` layer)."""
    return (MODULE, LAYER) in store.layers()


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
    searched: set[str] | None = None,
) -> None:
    """``peptides``: each protein's tryptic peptides (the module's digest) with their PSMs.

    Feature rows per ``protein_hash``: ``start``/``end`` the peptide's residues,
    ``name`` the peptide, ``score`` its best hyperscore over datasets (None when
    no confident PSM), ``attrs`` the PSM count, best p-value, the datasets, and
    whether the peptide was searched at all (*searched*; None when unknown), so
    0 PSMs reads as "searched, no match" only where it was.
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
                        "searched": None if searched is None else d["peptide"] in searched,
                    },
                }
            )
        status.append((h, "peptides", OK))
    cols = ["key", "start", "end", "type", "name", "score", "attrs"]
    store.write_rows(MODULE, "peptides", part, pd.DataFrame(rows, columns=cols, dtype=object))
    # Its own status part: psms writes ``part``, and one would overwrite the other.
    store.write_status(MODULE, f"{part}_peptides", status)


def read_digest(store: LayerStore, protein_hash: str) -> list[dict[str, Any]] | None:
    """The protein's tryptic digest from ``peptides``, as ``tryptic_digest`` returns it.

    None when the protein has no ``peptides`` rows (not collected).
    """
    if store.status(MODULE, "peptides", protein_hash) != OK:
        return None
    df = store.rows(MODULE, "peptides", [protein_hash])
    return [
        {"peptide": n, "pos": int(a), "end": int(b), "length": int(b) - int(a)}
        for n, a, b in zip(df["name"], df["start"], df["end"])
    ]


def read_digests(store: LayerStore) -> dict[str, list[dict[str, Any]]]:
    """Every protein's digest from ``peptides`` in one read, keyed by protein hash.

    A protein with no peptide rows is absent: ask :func:`read_digest` for it.
    """
    df = store.rows(MODULE, "peptides")
    out: dict[str, list[dict[str, Any]]] = {}
    for key, n, a, b in zip(df["key"], df["name"], df["start"], df["end"]):
        out.setdefault(key, []).append(
            {"peptide": n, "pos": int(a), "end": int(b), "length": int(b) - int(a)}
        )
    return out


class MassSpec(LayerModule):
    """PepQuery's confident PSMs across the campaign's searches, and every protein's digest."""

    MODULE_NAME = MODULE
    UNIT = "campaign"
    LAYERS = (
        LayerSpec(MODULE, LAYER, "scalar", "peptide", "confident PSMs per peptide"),
        LayerSpec(
            MODULE, "psms_by_dataset", "scalar", "peptide", "confident PSMs per peptide and dataset"
        ),
        LayerSpec(
            MODULE, "peptides", "feature", "protein", "tryptic digest with each peptide's evidence"
        ),
    )

    def write_layers(self, catalog, unit: list, store: LayerStore, part: str) -> int:
        """Aggregate the search directories in *unit*; returns the validated peptide count.

        Without a catalog (``None``) only the PSM layers are written. Without a
        search directory nothing was searched: no PSM layers, so compare reads mass
        spec as not evaluated rather than absent, and no peptide is ``searched``.
        """
        from pathlib import Path

        from swissisoform.evidence.d3_mass_spec.massspec import (
            parse_psm_rank_by_dataset,
            parse_psm_rank_files,
        )

        rank_files = sorted(
            p for d in unit for p in Path(d).glob("*/psm_rank.txt") if p.parent.name != "database"
        )
        validated = parse_psm_rank_files(rank_files) if rank_files else {}
        by_dataset = parse_psm_rank_by_dataset(rank_files) if rank_files else {}
        if unit:
            write_psms(validated, store, part)
            write_psms_by_dataset(by_dataset, store, part)
        if catalog is not None:
            prots = pd.read_parquet(catalog.root / "proteins.parquet")
            proteins = dict(zip(prots["protein_hash"], prots["sequence"]))
            searched = set((catalog.root / "peptides.txt").read_text().split()) if unit else set()
            write_peptides(proteins, by_dataset, store, part, searched)
        return len(validated)


__all__ = [
    "LAYER",
    "METRICS",
    "MODULE",
    "MassSpec",
    "read_digest",
    "read_digests",
    "read_validated",
    "searched_any",
    "write_peptides",
    "write_psms",
    "write_psms_by_dataset",
]
