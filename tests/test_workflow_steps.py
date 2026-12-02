"""The workflow's step plumbing: step coverage, PepQuery collect, the catalog's tables."""

from __future__ import annotations

from pathlib import Path

import pytest

from swissisoform.evidence.d3_mass_spec.massspec import _parse_pepquery_output
from swissisoform.layers import LayerStore
from swissisoform.layers.massspec import read_validated
from swissisoform.references import ALL_GENE_MODULES, ALL_PROTEIN_MODULES, ALL_SITE_MODULES
from swissisoform.workflow import pepquery
from swissisoform.workflow.catalog import annotated_proteins
from swissisoform.workflow.steps import (
    COMPARE_MODULES,
    PROTEIN_STEPS,
    SHARD_STEPS,
    active_modules,
)


def test_an_unknown_step_is_refused(tmp_path: Path) -> None:
    from swissisoform.workflow.catalog import Catalog
    from swissisoform.workflow.steps import run_step

    with pytest.raises(ValueError):
        run_step("nosuchstep", Catalog(root=tmp_path, meta={"skip": []}), 0, tmp_path / "out")


def test_every_module_runs_in_exactly_one_step() -> None:
    steps = list(PROTEIN_STEPS.values()) + list(SHARD_STEPS.values()) + [COMPARE_MODULES]
    placed = [m for ms in steps for m in ms]
    assert sorted(placed) == sorted(ALL_PROTEIN_MODULES + ALL_SITE_MODULES + ALL_GENE_MODULES)


def test_skipped_modules_drop_out_of_their_step() -> None:
    assert active_modules("variants", set()) == ["clinical"]
    assert active_modules("variants", {"clinical"}) == []
    with pytest.raises(ValueError, match="unknown step"):
        active_modules("nope", set())


def _rank(dir_: Path, rows: list[tuple[str, str, float, float]]) -> None:
    dir_.mkdir(parents=True)
    lines = ["peptide\tconfident\tscore\tpvalue"] + [f"{p}\t{c}\t{s}\t{v}" for p, c, s, v in rows]
    (dir_ / "psm_rank.txt").write_text("\n".join(lines) + "\n")


def test_collect_over_split_searches_equals_one_pooled_search(tmp_path: Path) -> None:
    deep = [("PEPA", "Yes", 30.0, 0.01), ("PEPB", "No", 5.0, 0.5)]
    gtex = [("PEPA", "Yes", 41.5, 0.002), ("PEPC", "Yes", 12.0, 0.03)]
    # One pooled search: one directory, one sub-folder per dataset.
    _rank(tmp_path / "pooled" / "deep", deep)
    _rank(tmp_path / "pooled" / "gtex", gtex)
    # Split: one search per chunk x dataset.
    _rank(tmp_path / "c0_deep" / "deep", deep)
    _rank(tmp_path / "c0_gtex" / "gtex", gtex)

    out = tmp_path / "pepquery"
    pepquery.collect([tmp_path / "c0_deep", tmp_path / "c0_gtex"], out)
    got = read_validated(LayerStore(out))
    assert got == _parse_pepquery_output(tmp_path / "pooled")
    assert got["PEPA"] == {"hyperscore": 41.5, "pvalue": 0.002, "n_psms": 2}


class _Site:
    def __init__(self, protein: str, canonical: str) -> None:
        self.isoform_protein = protein
        self.canonical_protein = canonical


class _Gene:
    def __init__(self, canonical: str, isoforms: list[str], own: str | None = None) -> None:
        self.gene_name = "G"
        self.canonical_protein = canonical
        self.tis_sites = [_Site(p, own or canonical) for p in isoforms]


def test_annotated_proteins_dedupes_and_refuses_unnormalised() -> None:
    assert len(annotated_proteins([_Gene("MAAA", ["MAAA", "MCC"])])) == 2
    # Each isoform's own (per-transcript) canonical is annotated too.
    assert len(annotated_proteins([_Gene("MAAA", ["MCC"], own="MDDD")])) == 3
    with pytest.raises(ValueError, match="normalised"):
        annotated_proteins([_Gene("MAAA*", [])])


def test_catalog_generef_round_trips_the_module(
    tmp_path: Path, synthetic_genes, monkeypatch
) -> None:
    import pandas as pd

    import swissisoform.runner as runner
    from swissisoform.config import PipelineConfig
    from swissisoform.modules.generef import GeneRefModule
    from swissisoform.workflow.catalog import GENEREF_PARQUET, Catalog, generef_frame

    first = synthetic_genes[0].gene_name
    table = {first: {"uniprot_id": "P1", "keywords": ["Kinase", "ATP-binding"], "function": None}}
    monkeypatch.setattr(runner, "_load_generef", lambda: table)
    generef_frame(synthetic_genes).to_parquet(tmp_path / GENEREF_PARQUET)
    got = Catalog(root=tmp_path, meta={}).generef()
    module = GeneRefModule(PipelineConfig(), gene_annotations=table)
    for g in synthetic_genes:
        assert got[g.gene_name] == module.annotate_gene(g)
    monkeypatch.setattr(runner, "_load_generef", lambda: None)
    assert generef_frame(synthetic_genes) is None
    assert Catalog(root=tmp_path / "none", meta={}).generef() is None
    assert isinstance(pd.read_parquet(tmp_path / GENEREF_PARQUET), pd.DataFrame)


def test_fasta_catalog_holds_proteins_only(tmp_path: Path) -> None:
    import pandas as pd

    from swissisoform.workflow.catalog import Catalog, write_fasta_catalog

    fasta = tmp_path / "in.fa"
    fasta.write_text(">a\nMKAAAAAAAR*\n>b desc\nmkaaaaaaar\n>c\nMQQQQQQQQK\n>empty\n*\n")
    cat = Catalog.open(
        write_fasta_catalog(fasta, tmp_path / "cat", "run", set(), protein_chunk_size=1)
    )
    assert cat.meta["n_shards"] == 0 and cat.meta["n_peptides"] == 0
    assert cat.meta["n_protein_chunks"] == 2  # a and b are one protein
    inputs = pd.read_parquet(cat.root / "inputs.parquet")
    assert sorted(inputs["label"]) == ["a", "b", "c"]
    assert (
        inputs.set_index("label").loc["a", "protein_hash"]
        == inputs.set_index("label").loc["b", "protein_hash"]
    )
    assert (cat.root / "peptides.txt").read_text() == ""
    assert "n_shards\t0" in (cat.root / "split_manifest.txt").read_text()
