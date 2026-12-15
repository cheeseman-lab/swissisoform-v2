"""Protein modules whose data already exists, as layers (§3.4 "reader only").

``motifs``, ``domains`` (InterProScan) and ``localization`` (DeepLoc) already
compute everything positional; their output is rewritten as layers here, and
read back into today's dict shape for compare, which must see exactly what the
module returned. For each module:

* ``to_layers(key, result)`` -> ``{layer: rows}`` plus a status;
* ``from_layers(store, key, seq)`` -> the dict ``annotate`` returned.

Hit lists become Feature rows: ``start``/``end`` = the hit's ``pos``/``end``,
``name``, a ``type``, a ``score``, and ``attrs`` holding the hit's other fields in
their original order, so a hit reads back identical.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from swissisoform.evidence.l1_localization.localization import LocalizationModule
from swissisoform.layers.module import LayerModule, LayerSpec
from swissisoform.layers.shapes import FEATURE_COLUMNS, NO_DATA, NOT_RUN, OK
from swissisoform.layers.store import LayerStore
from swissisoform.modules.motifs import _MOTIF_NAMES

_HIT_CORE = ("name", "pos", "end")


def hits_to_rows(key: str, hits: list[dict], type_of, score_of) -> pd.DataFrame:
    """Feature rows for one protein's hit list."""
    rows = [
        {
            "key": key,
            "start": h.get("pos"),
            "end": h.get("end"),
            "type": type_of(h),
            "name": h.get("name"),
            "score": score_of(h),
            "attrs": {k: v for k, v in h.items() if k not in _HIT_CORE},
        }
        for h in hits
    ]
    return pd.DataFrame(rows, columns=["key", "start", "end", "type", "name", "score", "attrs"])


def rows_to_hits(features: pd.DataFrame) -> list[dict]:
    """The hit dicts back, in stored order."""
    out = []
    for r in features.itertuples(index=False):
        out.append({"name": r.name, "pos": _int(r.start), "end": _int(r.end), **(r.attrs or {})})
    return out


def _int(v):
    return None if v is None or pd.isna(v) else int(v)


def _score(v) -> float | None:
    return float(v) if isinstance(v, int | float) and not isinstance(v, bool) else None


# ── motifs ──────────────────────────────────────────────────────────────────


class Motifs:
    """Regex SLiM hits (Feature) and the two whole-sequence flags (Scalar).

    The per-motif counts and densities are not stored: they are the hit count
    over the protein, recomputed on read exactly as ``MotifsModule.annotate`` does.
    """

    MODULE = "motifs"

    @staticmethod
    def to_layers(key: str, result: dict, seq: str = "") -> tuple[dict, str]:
        """Layer rows and the key's status from today's result."""
        s = result["summary"]
        rows = hits_to_rows(key, result["hits"], lambda h: "motif", lambda h: None)
        scal = pd.DataFrame(
            [{"key": key, "RGG_clusters": s["RGG_clusters"], "RG_rich": s["RG_rich"]}]
        )
        return {"hits": rows, "flags": scal}, OK

    @staticmethod
    def from_layers(store: LayerStore, key: str, seq: str) -> dict[str, Any]:
        """Today's result, read back from the layers."""
        seq_len = len(seq.upper().rstrip("*")) if seq else 0
        summary: dict[str, Any] = {}
        for name in _MOTIF_NAMES:
            summary[name] = 0
            summary[f"{name}_density_per100aa"] = 0.0
        summary.update(
            {"total_1433": 0, "density_1433_per100aa": 0.0, "RGG_clusters": 0, "RG_rich": 0}
        )
        if seq_len == 0:
            return {"hits": [], "summary": summary}
        hits = rows_to_hits(store.features("motifs", "hits", key).features)
        # annotate() lists hits motif by motif, in definition order.
        order = {n: i for i, n in enumerate(_MOTIF_NAMES)}
        hits.sort(key=lambda h: (order[h["name"]], h["pos"]))
        for name in _MOTIF_NAMES:
            count = sum(h["name"] == name for h in hits)
            summary[name] = count
            summary[f"{name}_density_per100aa"] = round(count * 100.0 / seq_len, 4)
        total = summary["Mode1_1433"] + summary["Mode2_1433"]
        summary["total_1433"] = total
        summary["density_1433_per100aa"] = round(total * 100.0 / seq_len, 4)
        flags = store.scalars("motifs", "flags", key)
        summary["RGG_clusters"] = int(flags.get("RGG_clusters"))
        summary["RG_rich"] = int(flags.get("RG_rich"))
        return {"hits": hits, "summary": summary}


# ── domains (InterProScan) ──────────────────────────────────────────────────

_DOMAIN_SUMMARY = ("n_hits", "n_databases", "n_interpro")


class Domains:
    """InterProScan signature hits (Feature, ``type`` = member database) and counts."""

    MODULE = "domains"

    @staticmethod
    def to_layers(key: str, result: dict, seq: str = "") -> tuple[dict, str]:
        """Layer rows and the key's status from today's result."""
        s = result["summary"]
        extra = set(s) - {*_DOMAIN_SUMMARY, "status"}
        if extra:
            raise ValueError(f"unexpected InterProScan summary keys {sorted(extra)}")
        rows = hits_to_rows(
            key, result["hits"], lambda h: h.get("db"), lambda h: _score(h.get("score"))
        )
        scal = pd.DataFrame([{"key": key, **{k: s[k] for k in _DOMAIN_SUMMARY}}])
        return {"hits": rows, "summary": scal}, s.get("status", OK)

    @staticmethod
    def from_layers(store: LayerStore, key: str, seq: str) -> dict[str, Any]:
        """Today's result, read back from the layers."""
        status = store.status("domains", "hits", key)
        if status in (NO_DATA, NOT_RUN):
            return {"hits": [], "summary": {k: 0 for k in _DOMAIN_SUMMARY} | {"status": "no_data"}}
        hits = rows_to_hits(store.features("domains", "hits", key).features)
        # InterProScanModule.annotate's deterministic order.
        hits.sort(
            key=lambda h: (
                h.get("pos") if isinstance(h.get("pos"), int) else 10**9,
                h.get("end") if isinstance(h.get("end"), int) else 10**9,
                str(h.get("name", "")),
                str(h.get("db", "")),
            )
        )
        scal = store.scalars("domains", "summary", key)
        summary = {k: int(scal.get(k)) for k in _DOMAIN_SUMMARY} | {"status": status}
        return {"hits": hits, "summary": summary}


# ── localization (DeepLoc 2) ────────────────────────────────────────────────


class Localization:
    """DeepLoc's class, signals, membrane type and class probabilities (Scalar)."""

    MODULE = "localization"
    FIELDS = tuple(LocalizationModule._format_prediction({}))

    @classmethod
    def to_layers(
        cls, key: str, result: dict, seq: str = ""
    ) -> tuple[dict[str, pd.DataFrame], str]:
        """Layer rows and the key's status from today's result."""
        status = OK if result.get("deeploc_prediction") is not None else NO_DATA
        return {"scalars": pd.DataFrame([{"key": key, **result}])}, status

    @classmethod
    def from_layers(cls, store: LayerStore, key: str, seq: str) -> dict[str, Any]:
        """Today's result, read back from the layers."""
        s = store.scalars("localization", "scalars", key)
        out = {f: _plain(s.get(f)) for f in cls.FIELDS}
        # A scored protein without signal peptides reads NaN from DeepLoc's CSV;
        # an unscored one gets None. Parquet keeps neither apart in a text column.
        if s.status == OK and out["deeploc_signals"] is None:
            out["deeploc_signals"] = float("nan")
        return out


def _plain(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    return v.item() if hasattr(v, "item") else v


class Scalars:
    """A module whose whole output is one flat dict of scalars per protein.

    Stored as one Scalar row; the columns keep the dict's key order, and a null
    reads back as None (the modules return None, never NaN, for a missing value;
    the real-data check holds them to that).
    """

    def __init__(self, module: str, has_value: str) -> None:
        """*has_value*: the field whose presence means the predictor scored the protein."""
        self.MODULE = module
        self._has_value = has_value

    def to_layers(
        self, key: str, result: dict, seq: str = ""
    ) -> tuple[dict[str, pd.DataFrame], str]:
        """Layer rows and the key's status from today's result."""
        status = OK if result.get(self._has_value) is not None else NO_DATA
        return {"scalars": pd.DataFrame([{"key": key, **result}])}, status

    def from_layers(self, store: LayerStore, key: str, seq: str) -> dict[str, Any]:
        """Today's result, read back from the layers."""
        s = store.scalars(self.MODULE, "scalars", key)
        return {f: _plain(v) for f, v in s.values.items()}


_CLEAVAGE = re.compile(r"CS pos:\s*(\d+)-(\d+)(?:\.\s*Pr:\s*([0-9.eE+-]+))?")


def parse_cleavage(cs: str | None) -> tuple[int, float | None] | None:
    """``"CS pos: 20-21. Pr: 0.9241"`` -> ``(20, 0.9241)``: the peptide is residues [0, 20)."""
    m = _CLEAVAGE.search(cs) if isinstance(cs, str) else None
    if m is None:
        return None
    return int(m.group(1)), (float(m.group(3)) if m.group(3) else None)


class Targeting(Scalars):
    """SignalP / TargetP: the scalar call, plus the targeting peptide as a Feature.

    ``peptide`` holds one interval per protein with a cleavage site: start 0, end
    the last residue before the cut (0-based, half-open), ``type`` the predicted
    class, ``score`` the module's probability, ``attrs`` the cleavage probability.
    """

    def to_layers(
        self, key: str, result: dict, seq: str = ""
    ) -> tuple[dict[str, pd.DataFrame], str]:
        """Layer rows and the key's status from today's result."""
        layers, status = super().to_layers(key, result, seq)
        p = self.MODULE
        cut = parse_cleavage(result.get(f"{p}_cleavage_site"))
        rows = []
        if cut is not None:
            rows.append(
                {
                    "key": key,
                    "start": 0,
                    "end": cut[0],
                    "type": result.get(f"{p}_prediction"),
                    "name": f"{p}_peptide",
                    "score": result.get(f"{p}_probability"),
                    "attrs": {"cleavage_probability": cut[1]},
                }
            )
        layers["peptide"] = pd.DataFrame(rows, columns=["key", *FEATURE_COLUMNS])
        return layers, status


class BiophysicsLayers(Scalars):
    """Biophysics: the whole-protein scalars, per-residue tracks and regions.

    ``residue`` is a Track (``RESIDUE_TRACKS``) and ``regions`` a Feature layer
    (low-complexity regions, homopolymer runs), both from the sequence.
    """

    def to_layers(self, key: str, result: dict, seq: str = "") -> tuple[dict, str]:
        """Layer rows (and the track, under ``_tracks``) and the key's status."""
        from swissisoform.modules.biophysics import residue_regions, residue_tracks

        layers, status = super().to_layers(key, result, seq)
        regions = [
            {
                "key": key,
                "start": r["start"],
                "end": r["end"],
                "type": r["type"],
                "name": r["name"],
                "score": None,
                "attrs": {},
            }
            for r in residue_regions(seq)
        ]
        layers["regions"] = pd.DataFrame(regions, columns=["key", *FEATURE_COLUMNS])
        if seq:
            layers["_tracks"] = {"residue": residue_tracks(seq)}
        return layers, status


Biophysics = BiophysicsLayers("biophysics", "length")
Stability = Scalars("stability", "psi")
SignalP = Targeting("signalp", "signalp_prediction")
TargetP = Targeting("targetp", "targetp_prediction")

ADAPTERS = {
    a.MODULE: a
    for a in (Motifs, Domains, Localization, Biophysics, Stability, SignalP, TargetP)
}

#: Pipeline module name -> layer module name, where they differ.
LAYER_NAME = {"interproscan": "domains"}


def write_module_layers(
    module: str,
    results: dict[str, dict],
    store: LayerStore,
    part: str,
    seqs: dict[str, str] | None = None,
) -> None:
    """Write ``{protein_hash: today's dict}`` for one unit as layers."""
    adapter = ADAPTERS[module]
    tables: dict[str, list[pd.DataFrame]] = {}
    tracks: dict[str, tuple[dict, list[str]]] = {}
    status = []
    for key, result in results.items():
        layers, st = adapter.to_layers(key, result, (seqs or {}).get(key, ""))
        for name, (values, names) in layers.pop("_tracks", {}).items():
            tracks.setdefault(name, ({}, names))[0][key] = values
            status.append((key, name, st))
        for name, df in layers.items():
            tables.setdefault(name, []).append(df)
            status.append((key, name, st))
    for name, dfs in tables.items():
        # Object columns from plain records: pandas would widen an int column to
        # float where another protein's value is None; pyarrow keeps it int.
        records = [r for df in dfs for r in df.to_dict("records")]
        store.write_rows(
            module, name, part, pd.DataFrame(records, columns=dfs[0].columns, dtype=object)
        )
    for name, (by_key, names) in tracks.items():
        store.write_tracks(module, name, part, by_key, names)
    store.write_status(module, part, status)


#: Pipeline module -> the prediction table its precomputed tool fills.
PRECOMPUTED = {
    "localization": "deeploc",
    "signalp": "signalp",
    "targetp": "targetp",
    "interproscan": "interproscan",
}


def empty_preds() -> dict[str, dict]:
    """The prediction tables ``build_pipeline`` expects, all empty."""
    return {"deeploc": {}, "pepquery": {}, "signalp": {}, "targetp": {}, "interproscan": {}}


class ProteinModule(LayerModule):
    """A module that reads only the sequence, run on every protein of a chunk."""

    UNIT = "chunk"

    def __init__(self, adapter: Any, pipeline_module: str, layers: tuple[LayerSpec, ...]) -> None:
        """*adapter* turns the pipeline module's dict into layer rows and back."""
        self.MODULE_NAME = adapter.MODULE
        self.REQUIRES = (pipeline_module,)
        self.LAYERS = layers
        self.pipeline_module = pipeline_module

    def annotate(self, catalog: Any, chunk: int) -> dict[str, dict]:
        """``{protein_hash: the pipeline module's dict}`` for one chunk."""
        from swissisoform.io.canonical import read_fasta
        from swissisoform.pipeline import _call_annotate
        from swissisoform.references import (
            ALL_GENE_MODULES,
            ALL_PROTEIN_MODULES,
            ALL_SITE_MODULES,
        )
        from swissisoform.runner import build_pipeline, precompute_protein_tool

        name = self.pipeline_module
        proteins = read_fasta(catalog.root / "protein_chunks" / f"chunk_{chunk}.fa")
        preds = empty_preds()
        if name in PRECOMPUTED:
            preds[PRECOMPUTED[name]] = precompute_protein_tool(name, dict(proteins))
            if proteins and not preds[PRECOMPUTED[name]]:
                # The tools log and return nothing when they fail or are not installed;
                # a step that went on would record every protein as no_data and exit 0.
                raise RuntimeError(
                    f"{name}: the tool returned nothing for chunk {chunk}'s "
                    f"{len(proteins)} proteins (its error is logged above)"
                )
        others = {*ALL_PROTEIN_MODULES, *ALL_SITE_MODULES, *ALL_GENE_MODULES} - {name}
        pipeline = build_pipeline(catalog.config(), preds, ref=None, genes=[], skip=others)
        return {
            h: _call_annotate(mod, seq)
            for h, seq in proteins.items()
            for mod in pipeline.protein_modules
        }

    def write_layers(self, catalog: Any, unit: int, store: LayerStore, part: str) -> int:
        """Run the module on the chunk and write its layers; returns the protein count."""
        from swissisoform.io.canonical import read_fasta

        results = self.annotate(catalog, unit)
        seqs = read_fasta(catalog.root / "protein_chunks" / f"chunk_{unit}.fa")
        if results:
            write_module_layers(self.MODULE_NAME, results, store, part, dict(seqs))
        return len(results)


def _spec(module: str, name: str, shape: str, description: str, **kw) -> LayerSpec:
    return LayerSpec(module, name, shape, "protein", description, **kw)


def _targeting(adapter: Targeting, tool: str) -> ProteinModule:
    m = adapter.MODULE
    return ProteinModule(
        adapter,
        m,
        (
            _spec(m, "scalars", "scalar", f"{tool} prediction and probabilities"),
            _spec(m, "peptide", "feature", f"the predicted {tool} peptide"),
        ),
    )


PROTEIN_MODULES = (
    ProteinModule(
        Biophysics,
        "biophysics",
        (
            _spec("biophysics", "scalars", "scalar", "whole-protein properties (pI, GRAVY, ...)"),
            _spec(
                "biophysics",
                "residue",
                "track",
                "per-residue hydropathy, charge, disorder and windowed entropy",
                columns=("hydropathy", "charge", "disorder", "window_entropy"),
            ),
            _spec("biophysics", "regions", "feature", "low-complexity and homopolymer runs"),
        ),
    ),
    ProteinModule(
        Motifs,
        "motifs",
        (
            _spec("motifs", "hits", "feature", "regex motif matches"),
            _spec("motifs", "flags", "scalar", "RGG-cluster and RG-rich summary of the motif hits"),
        ),
    ),
    ProteinModule(
        Domains,
        "interproscan",
        (
            _spec("domains", "hits", "feature", "InterProScan matches, type = member database"),
            _spec("domains", "summary", "scalar", "InterProScan hit counts and run status"),
        ),
    ),
    ProteinModule(
        Stability,
        "stability",
        (
            _spec(
                "stability",
                "scalars",
                "scalar",
                "predicted N-terminal stability index and the ensemble's spread",
            ),
        ),
    ),
    ProteinModule(
        Localization,
        "localization",
        (_spec("localization", "scalars", "scalar", "DeepLoc class, signals and probabilities"),),
    ),
    _targeting(SignalP, "SignalP"),
    _targeting(TargetP, "TargetP"),
)

__all__ = [
    "ADAPTERS",
    "LAYER_NAME",
    "PRECOMPUTED",
    "PROTEIN_MODULES",
    "Biophysics",
    "BiophysicsLayers",
    "Domains",
    "Localization",
    "Motifs",
    "ProteinModule",
    "Scalars",
    "SignalP",
    "Stability",
    "TargetP",
    "Targeting",
    "empty_preds",
    "parse_cleavage",
    "write_module_layers",
]
