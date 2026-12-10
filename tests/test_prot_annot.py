"""prot_annot: one row per protein, round-tripping each module's dict exactly."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from swissisoform.config import PipelineConfig
from swissisoform.evidence.d3_mass_spec.massspec import tryptic_digest
from swissisoform.layers import LayerStore
from swissisoform.layers.massspec import write_peptides
from swissisoform.layers.prot_annot import MODULES, ProtAnnot, add_massspec, build_prot_annot
from swissisoform.layers.protein import ADAPTERS, LAYER_NAME, write_module_layers
from swissisoform.modules.biophysics import BiophysicsModule
from swissisoform.modules.motifs import MotifsModule

SEQS = {"h_iso": "MRSASLPRGGAARGGRGSPTQRGGCAACHSTPQK", "h_can": "MKRSTLLVAAGRPQDEWKAAAAAAAR"}


def _store(tmp_path: Path) -> LayerStore:
    store = LayerStore(tmp_path / "layers")
    cfg = PipelineConfig()
    for name, mod in (("biophysics", BiophysicsModule(cfg)), ("motifs", MotifsModule(cfg))):
        results = {h: mod.annotate(s) for h, s in SEQS.items()}
        write_module_layers(name, results, store, "chunk_0", SEQS)
    write_module_layers(
        "localization",
        {"h_iso": {"deeploc_prediction": "Nucleus", "deeploc_signals": None}},
        store,
        "chunk_0",
    )
    write_peptides(
        SEQS, {}, store, "collect", searched={tryptic_digest(SEQS["h_iso"])[0]["peptide"]}
    )
    return store


def _same(a, b) -> bool:
    """Equal, with NaN == NaN (as the snapshot harness compares)."""
    return json.dumps(a, default=str) == json.dumps(b, default=str)


def test_every_module_round_trips_as_its_layers_give_it(tmp_path: Path) -> None:
    store = _store(tmp_path)
    orfs = pd.DataFrame(
        [
            {
                "tis_id": "t1",
                "gene_name": "G",
                "protein_hash": "h_iso",
                "baseline_hash": "h_can",
                "gene_canonical_hash": "h_can",
            }
        ]
    )
    table = build_prot_annot(store, SEQS, orfs)
    path = tmp_path / "prot_annot.parquet"
    table.to_parquet(path)
    pa = ProtAnnot([path])
    for h, seq in SEQS.items():
        for m in MODULES:
            want = ADAPTERS[LAYER_NAME.get(m, m)].from_layers(store, h, seq)
            assert _same(pa.module(m, h), want), (m, h)
    row = table.set_index("protein_hash").loc["h_can"]
    assert list(row["roles"]) == ["canonical", "gene_canonical"]
    assert row["biophysics_status"] == "ok" and row["signalp_status"] == "not_run"
    iso = table.set_index("protein_hash").loc["h_iso"]
    assert iso["localization_deeploc_prediction"] == "Nucleus"
    assert not any(c.startswith("massspec") for c in table.columns)


def test_mass_spec_joins_before_the_GPU_columns(tmp_path: Path) -> None:
    """``add_massspec`` (COLLECT) gives each protein its digest with PSM evidence."""
    store = _store(tmp_path)
    table = build_prot_annot(store, SEQS)
    path = tmp_path / "chunk.parquet"
    table.to_parquet(path)
    full = add_massspec(pd.read_parquet(path), store)
    cols = list(full.columns)
    ms = [c for c in cols if c.startswith("massspec")]
    assert cols[cols.index(ms[0]) : cols.index("esmc_status")] == ms
    rows = full.set_index("protein_hash")
    for h, seq in SEQS.items():
        peps = json.loads(rows.loc[h, "massspec_peptides"])
        assert [{k: p[k] for k in ("peptide", "pos", "end", "length")} for p in peps] == (
            tryptic_digest(seq)
        )
    assert rows.loc["h_iso", "massspec_n_searched"] == 1
    assert rows.loc["h_iso", "massspec_n_validated"] == 0
    # Without the PepQuery layers, mass spec was not run.
    bare = add_massspec(table, None).iloc[0]
    assert bare["massspec_status"] == "not_run" and bare["massspec_peptides"] is None


def test_a_protein_with_no_ORF_is_an_input(tmp_path: Path) -> None:
    table = add_massspec(build_prot_annot(LayerStore(tmp_path), {"h": "MKAAAAAAAR"}), None)
    row = table.iloc[0]
    assert list(row["roles"]) == ["input"] and list(row["tis_ids"]) == []
    assert row["massspec_status"] == "not_run" and row["fold_status"] == "not_run"


def test_a_protein_listed_twice_is_refused(tmp_path: Path) -> None:
    table = build_prot_annot(LayerStore(tmp_path), {"h": "MKAAAAAAAR"})
    for i in (0, 1):
        table.to_parquet(tmp_path / f"c{i}.parquet")
    try:
        ProtAnnot([tmp_path / "c0.parquet", tmp_path / "c1.parquet"])
    except ValueError:
        return
    raise AssertionError("duplicate protein accepted")
