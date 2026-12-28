"""``prot_annot``: one row per protein, what that protein's own layers say.

Built per protein chunk by PROT_ANNOT from the chunk's protein-module layers, the
SSE and mass-spec layers and the GPU caches; COLLECT concatenates the chunks into
``prot_annot.parquet``. Compare reads protein-level results from it.

Per module two views of the same result:

* ``{module}`` -- the module's dict as JSON, exactly what compare used to read
  from the layers (``ADAPTERS[*].from_layers``); compare reads this one.
* ``{module}_{key}`` for each scalar field, ``{module}_summary_{key}`` for each
  scalar of a ``summary`` dict (motifs, domains) and ``{module}_n_hits`` -- readable
  columns, plus ``{module}_status``. ``pairs.parquet`` reads protein results here.

Genome-keyed layers (variants, AlphaMissense, conservation, Kozak, frame) are
not here: they describe a locus, not a protein.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from swissisoform.layers.massspec import MODULE as MS_MODULE
from swissisoform.layers.protein import ADAPTERS, LAYER_NAME
from swissisoform.layers.shapes import NOT_RUN, OK
from swissisoform.layers.store import LayerStore

#: Protein modules, by the name the paired table uses (``interproscan`` is layer ``domains``).
MODULES = (
    "biophysics",
    "motifs",
    "stability",
    "localization",
    "signalp",
    "targetp",
    "interproscan",
)
#: The layer whose status stands for the module's (every layer of a key shares it).
_STATUS_LAYER = {"motifs": "hits", "domains": "hits"}


def _plain(v: Any) -> Any:
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    raise TypeError(f"not JSON serialisable: {type(v).__name__}")


def _dumps(v: Any) -> str:
    return json.dumps(v, default=_plain)


def _identity(orfs: pd.DataFrame | None) -> dict[str, dict[str, list]]:
    """``{protein_hash: {gene_names, tis_ids, roles}}`` from the catalog's ORFs."""
    out: dict[str, dict[str, set]] = {}

    def add(h: Any, gene: str, role: str, tis: str | None = None) -> None:
        if not isinstance(h, str):
            return
        d = out.setdefault(h, {"gene_names": set(), "tis_ids": set(), "roles": set()})
        d["gene_names"].add(gene)
        d["roles"].add(role)
        if tis is not None:
            d["tis_ids"].add(tis)

    for r in (orfs if orfs is not None else pd.DataFrame()).itertuples(index=False):
        add(r.protein_hash, r.gene_name, "isoform", r.tis_id)
        add(r.baseline_hash, r.gene_name, "canonical")
        add(r.gene_canonical_hash, r.gene_name, "gene_canonical")
    return {h: {k: sorted(v) for k, v in d.items()} for h, d in out.items()}


def _massspec(store: LayerStore, h: str, df: pd.DataFrame | None) -> dict[str, Any]:
    """*df*: the protein's ``peptides`` rows (read once for the chunk)."""
    if store.status(MS_MODULE, "peptides", h) != OK or df is None:
        return {"massspec_status": NOT_RUN, "massspec_peptides": None}
    peps = []
    for name, a, b, score, attrs in zip(
        df["name"], df["start"], df["end"], df["score"], df["attrs"]
    ):
        peps.append(
            {
                "peptide": name,
                "pos": int(a),
                "end": int(b),
                "length": int(b) - int(a),
                "searched": attrs.get("searched"),
                "hyperscore": None if score is None or pd.isna(score) else float(score),
                "n_psms": int(attrs.get("n_psms") or 0),
                "pvalue": attrs.get("pvalue"),
                "datasets": list(attrs.get("datasets") or []),
            }
        )
    hits = [p for p in peps if p["n_psms"]]
    return {
        "massspec_status": OK,
        "massspec_peptides": _dumps(peps),
        "massspec_n_peptides": len(peps),
        "massspec_n_searched": sum(bool(p["searched"]) for p in peps),
        "massspec_n_validated": len(hits),
        "massspec_best_hyperscore": max((p["hyperscore"] for p in hits), default=None),
        "massspec_total_psms": sum(p["n_psms"] for p in hits),
    }


def _gpu(store: LayerStore, h: str) -> dict[str, Any]:
    from swissisoform.layers.sse import read_sse
    from swissisoform.structure.sse import MIN_LENGTH, sse_elements

    out: dict[str, Any] = {
        "esmc_status": OK if store.track("esmc", "logp_wt", h) is not None else NOT_RUN,
        "sae_status": OK if store.track("sae", "feature_idx", h) is not None else NOT_RUN,
    }
    fold = store.scalars("fold", "scalars", h)
    out["fold_status"] = fold.status
    out["fold_ptm"] = fold.get("ptm") if fold.status == OK else None
    plddt = store.track("fold", "plddt", h)
    out["fold_plddt_mean"] = float(np.nanmean(plddt.column("plddt"))) if plddt is not None else None
    sse = read_sse(store, h)
    out["sse_status"] = store.status("sse", "elements", h)
    elements = sse_elements(sse, min_length=MIN_LENGTH) if sse is not None else None
    for kind in ("helix", "strand"):
        out[f"sse_n_{kind}"] = (
            None if elements is None else sum(e.get("type") == kind for e in elements)
        )
    return out


def _module_columns(m: str, status: str, result: dict | None) -> dict[str, Any]:
    """One module's columns of a protein's row: status, its dict as JSON, readable copies."""
    row: dict[str, Any] = {f"{m}_status": status, m: _dumps(result)}
    for k, v in (result or {}).items():
        if k == "hits":
            row[f"{m}_n_hits"] = len(v)
        elif k == "summary" and isinstance(v, dict):
            for sk, sv in v.items():
                if isinstance(sv, np.generic):
                    sv = _plain(sv)
                if not isinstance(sv, (dict, list)):
                    row[f"{m}_summary_{sk}"] = sv
        elif not isinstance(v, (dict, list)):
            row[f"{m}_{k}"] = _plain(v) if isinstance(v, np.generic) else v
    return row


def prot_annot_from_genes(genes: Iterable[Any]) -> pd.DataFrame:
    """``prot_annot`` for a single-process run, from the module dicts annotated in memory.

    One row per isoform and per-transcript canonical (each TIS's own), in the
    columns :func:`build_prot_annot` writes for the protein modules, so
    ``io.pairs.load_paired`` reads a ``scripts/run.py`` output as it reads a
    workflow campaign's. No mass-spec digest or GPU columns: those come from the
    workflow's layers.
    """
    from swissisoform.hashing import protein_hash

    orfs, seqs, results = [], {}, {}
    for gene in genes:
        gene_canonical = protein_hash(gene.canonical_protein) if gene.canonical_protein else None
        for site in gene.tis_sites:
            iso, can = protein_hash(site.isoform_protein), protein_hash(site.canonical_protein)
            orfs.append(
                {
                    "tis_id": site.tis_id,
                    "gene_name": gene.gene_name,
                    "protein_hash": iso,
                    "baseline_hash": can,
                    "gene_canonical_hash": gene_canonical,
                }
            )
            for h, seq, annots in (
                (iso, site.isoform_protein, site.isoform_annotations),
                (can, site.canonical_protein, site.canonical_annotations),
            ):
                seqs.setdefault(h, seq.rstrip("*").upper())
                results.setdefault(h, annots or {})
    ident = _identity(pd.DataFrame(orfs) if orfs else None)
    rows = []
    for h in sorted(results):
        seq = seqs[h]
        row: dict[str, Any] = {"protein_hash": h, "sequence": seq, "length": len(seq)}
        row |= ident.get(h, {"gene_names": [], "tis_ids": [], "roles": []})
        for m in MODULES:
            result = results[h].get(m)
            row |= _module_columns(m, OK if result is not None else NOT_RUN, result)
        rows.append(row)
    return pd.DataFrame(rows)


def build_prot_annot(
    store: LayerStore,
    proteins: dict[str, str],
    orfs: pd.DataFrame | None = None,
    inputs: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per protein of *proteins* (``{protein_hash: sequence}``), sorted by hash.

    *inputs* (a FASTA catalog's ``label``, ``protein_hash``) adds ``input_labels``.
    """
    ident = _identity(orfs)
    labels: dict[str, list[str]] = {}
    for label, h in (
        zip(*(inputs[c] for c in ("label", "protein_hash"))) if inputs is not None else ()
    ):
        labels.setdefault(h, []).append(label)
    # One read of the (campaign-wide) peptides layer for the chunk, not one per protein.
    peptides = store.rows(MS_MODULE, "peptides", sorted(proteins))
    by_protein = dict(tuple(peptides.groupby("key", sort=False))) if not peptides.empty else {}
    rows = []
    for h, seq in sorted(proteins.items()):
        row: dict[str, Any] = {"protein_hash": h, "sequence": seq, "length": len(seq)}
        row |= ident.get(h, {"gene_names": [], "tis_ids": [], "roles": ["input"]})
        if inputs is not None:
            row["input_labels"] = sorted(labels.get(h, []))
        for m in MODULES:
            lm = LAYER_NAME.get(m, m)
            status = store.status(lm, _STATUS_LAYER.get(lm, "scalars"), h)
            # Motifs has no reading for a protein it never saw (compare never asks).
            never_ran = status == NOT_RUN and lm == "motifs"
            result = None if never_ran else ADAPTERS[lm].from_layers(store, h, seq)
            row |= _module_columns(m, status, result)
        row |= _massspec(store, h, by_protein.get(h, peptides.iloc[:0]))
        row |= _gpu(store, h)
        rows.append(row)
    return pd.DataFrame(rows)


class ProtAnnot:
    """``prot_annot`` read back: each protein's module dicts and its tryptic digest."""

    def __init__(self, paths: Iterable[Path]) -> None:
        """Read the ``prot_annot`` parquet(s) at *paths* (the chunks, or the collected file)."""
        cols = ["protein_hash", *MODULES, "massspec_peptides"]
        frames = [pd.read_parquet(p, columns=cols) for p in paths]
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)
        if df["protein_hash"].duplicated().any():
            raise ValueError("prot_annot lists a protein more than once")
        self._rows = df.set_index("protein_hash").to_dict("index")

    def __contains__(self, h: str) -> bool:
        """Whether *h* has a row."""
        return h in self._rows

    def module(self, name: str, h: str) -> dict[str, Any]:
        """Module *name*'s dict for protein *h*, as its layers gave it."""
        return json.loads(self._rows[h][name])

    def digest(self, h: str) -> list[dict[str, Any]] | None:
        """Protein *h*'s tryptic digest (``tryptic_digest``'s rows); None without mass spec."""
        peps = self._rows[h]["massspec_peptides"]
        if peps is None or (isinstance(peps, float) and np.isnan(peps)):
            return None
        return [{k: p[k] for k in ("peptide", "pos", "end", "length")} for p in json.loads(peps)]


__all__ = ["MODULES", "ProtAnnot", "build_prot_annot"]
