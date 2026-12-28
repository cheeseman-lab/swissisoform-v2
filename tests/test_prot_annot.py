"""prot_annot: one row per protein, round-tripping each module's dict exactly."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from swissisoform.config import PipelineConfig
from swissisoform.evidence.d3_mass_spec.massspec import tryptic_digest
from swissisoform.layers import LayerStore
from swissisoform.layers.massspec import write_peptides
from swissisoform.layers.prot_annot import MODULES, ProtAnnot, build_prot_annot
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
        assert pa.digest(h) == tryptic_digest(seq)
    row = table.set_index("protein_hash").loc["h_can"]
    assert list(row["roles"]) == ["canonical", "gene_canonical"]
    assert row["biophysics_status"] == "ok" and row["signalp_status"] == "not_run"
    iso = table.set_index("protein_hash").loc["h_iso"]
    assert iso["massspec_n_searched"] == 1 and iso["massspec_n_validated"] == 0
    assert iso["localization_deeploc_prediction"] == "Nucleus"
    # Each scalar of the motif summary is a readable column too (pairs reads these).
    for h, seq in SEQS.items():
        summary = ADAPTERS["motifs"].from_layers(store, h, seq)["summary"]
        row = table.set_index("protein_hash").loc[h]
        assert {k: row[f"motifs_summary_{k}"] for k in summary} == summary


def test_a_protein_with_no_ORF_is_an_input(tmp_path: Path) -> None:
    table = build_prot_annot(LayerStore(tmp_path), {"h": "MKAAAAAAAR"})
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


def test_a_single_process_run_builds_prot_annot_from_its_module_dicts() -> None:
    from types import SimpleNamespace

    from swissisoform.hashing import protein_hash
    from swissisoform.layers.prot_annot import prot_annot_from_genes

    can = {"biophysics": {"pI": 5.0}, "motifs": {"hits": [], "summary": {"A": 0}}}
    iso = {"biophysics": {"pI": 6.0}, "motifs": {"hits": [{"name": "A"}], "summary": {"A": 1}}}
    site = SimpleNamespace(
        tis_id="t1",
        isoform_protein="MKKK*",
        canonical_protein="MRRRR",
        isoform_annotations=iso,
        canonical_annotations=can,
    )
    gene = SimpleNamespace(gene_name="G", canonical_protein="MRRRR", tis_sites=[site])
    table = prot_annot_from_genes([gene]).set_index("protein_hash")
    h_iso, h_can = protein_hash("MKKK"), protein_hash("MRRRR")
    assert sorted(table.index) == sorted([h_iso, h_can])
    assert table.at[h_iso, "biophysics_pI"] == 6.0
    assert table.at[h_iso, "motifs_n_hits"] == 1 and table.at[h_can, "motifs_summary_A"] == 0
    assert json.loads(table.at[h_iso, "motifs"]) == iso["motifs"]
    assert list(table.at[h_can, "roles"]) == ["canonical", "gene_canonical"]
    assert table.at[h_can, "stability_status"] == "not_run"
