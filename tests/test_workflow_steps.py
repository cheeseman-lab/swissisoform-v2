"""The workflow's step plumbing: step coverage, PepQuery collect, the catalog's tables."""

from __future__ import annotations

from pathlib import Path

import pytest

from swissisoform.evidence.d3_mass_spec.massspec import _parse_pepquery_output
from swissisoform.layers import LayerStore
from swissisoform.layers.massspec import read_validated
from swissisoform.references import ALL_GENE_MODULES, ALL_PROTEIN_MODULES, ALL_SITE_MODULES
from swissisoform.workflow import massspec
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
    massspec.collect([tmp_path / "c0_deep", tmp_path / "c0_gtex"], out)
    got = read_validated(LayerStore(out))
    assert got == _parse_pepquery_output(tmp_path / "pooled")
    assert got["PEPA"] == {"hyperscore": 41.5, "pvalue": 0.002, "n_psms": 2, "reproduced": False}


def test_no_search_reads_as_not_evaluated(tmp_path: Path, monkeypatch) -> None:
    """No search reached collect: no peptide searched, and D3 is None rather than False.

    A search that ran and matched nothing for the gene stays evaluated (D3 False).
    """
    import pandas as pd

    import swissisoform.evidence.d3_mass_spec as d3
    from swissisoform.compare.massspec import MassSpecCompare
    from swissisoform.config import ScoringConfig
    from swissisoform.contract import ORFType
    from swissisoform.hashing import protein_hash
    from swissisoform.models import TranslationInitiationSite
    from swissisoform.modules.scoring import _d3_mass_spec
    from swissisoform.workflow.steps import _massspec_digest, _massspec_peptides

    seq, can = "MKAAAAAAARGGGGGGGK", "MKGGGGGGGK"
    cat = tmp_path / "catalog"
    cat.mkdir()
    (cat / "catalog.json").write_text('{"skip": []}')
    pd.DataFrame(
        {"protein_hash": [protein_hash(p) for p in (seq, can)], "sequence": [seq, can]}
    ).to_parquet(cat / "proteins.parquet")
    (cat / "peptides.txt").write_text("AAAAAAAR\n")
    monkeypatch.setattr(d3, "collect_unique_peptides", lambda genes: {"G": {"AAAAAAAR"}})
    _rank(tmp_path / "s0" / "deep", [("OTHERPEPK", "Yes", 30.0, 0.01)])
    for searches, ran in (([], False), ([tmp_path / "s0"], True)):
        out = tmp_path / f"pepquery_{ran}"
        massspec.collect(searches, out, catalog=cat)
        peps = LayerStore(out).rows("massspec", "peptides")
        assert {a["searched"] for a, n in zip(peps["attrs"], peps["name"]) if n == "AAAAAAAR"} == {
            ran
        }
        validated = _massspec_peptides([], out)
        assert validated == ({"G": {}} if ran else {})
        site = TranslationInitiationSite(
            tis_id="chr1:1000:+:ATG", gene_name="G", transcript_id="ENST_G", chrom="chr1",
            position=1000, strand="+", start_codon="ATG", orf_type=ORFType.EXTENDED,
            canonical_protein=can, isoform_protein=seq,
        )
        ms = MassSpecCompare(validated, digest=_massspec_digest(out))
        site.isoform_annotations["massspec"] = ms.annotate(
            seq, canonical_protein=can, gene_name="G"
        )
        summary = site.isoform_annotations["massspec"]["summary"]
        assert summary["pepquery_run"] is ran
        assert summary["validated_peptides"] == (0 if ran else None)
        assert _d3_mass_spec(site, ScoringConfig()).value is (False if ran else None)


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


def _table_catalog(tmp_path: Path, genes: list):
    """A catalog holding only the tables the genome-keyed steps read."""
    from swissisoform.workflow.catalog import (
        GENES_PARQUET,
        Catalog,
        gene_frame,
        orf_frame,
        protein_frame,
    )

    orf_frame(genes).to_parquet(tmp_path / "orfs.parquet", index=False)
    protein_frame(genes).to_parquet(tmp_path / "proteins.parquet", index=False)
    gene_frame(genes).to_parquet(tmp_path / GENES_PARQUET, index=False)
    (tmp_path / "shards").mkdir()
    (tmp_path / "shards" / "shard_0.txt").write_text("".join(f"{g.gene_name}\n" for g in genes))
    return Catalog(root=tmp_path, meta={"skip": []})


def test_catalog_sites_are_the_assembled_sites(tmp_path: Path, synthetic_genes: list) -> None:
    from swissisoform.models import is_separate_orf, region_split

    for n, gene in enumerate(synthetic_genes):
        for m, s in enumerate(gene.tis_sites):  # exons, so the region split has something to cut
            s.chrom, s.strand = "chr1", "+" if n % 2 else "-"
            s.canonical_orf_exons = [
                (1000 * n + 100, 1000 * n + 400),
                (1000 * n + 500, 1000 * n + 560),
            ]
            s.orf_exons = [
                (1000 * n + 100 - 30 * m, 1000 * n + 400),
                (1000 * n + 500, 1000 * n + 560),
            ]
    want = [s for g in synthetic_genes for s in g.tis_sites]
    got = _table_catalog(tmp_path, synthetic_genes).shard_sites(0)

    assert [s.tis_id for s in got] == [s.tis_id for s in want]
    for a, b in zip(got, want):
        for f in (
            "gene_name",
            "transcript_id",
            "chrom",
            "position",
            "strand",
            "start_codon",
            "orf_type",
            "aa_len",
            "orf_exons",
            "canonical_orf_exons",
            "kozak_context",
        ):
            assert getattr(a, f) == getattr(b, f), (b.tis_id, f)
        assert a.isoform_protein == b.isoform_protein.rstrip("*").upper()
        assert a.canonical_protein == b.canonical_protein.rstrip("*").upper()
        assert region_split(a) == region_split(b)
        assert is_separate_orf(a) == is_separate_orf(b)


def test_catalog_genes_table_gives_each_gene_its_transcript_and_locus(
    tmp_path: Path, synthetic_genes: list
) -> None:
    import pandas as pd

    from swissisoform.runner import _gene_locus

    for n, gene in enumerate(synthetic_genes[:-1]):  # the last gene keeps no exons: no locus
        for s in gene.tis_sites:
            s.chrom, s.orf_exons = "chr2", [(50 * n, 50 * n + 90)]
    table = _table_catalog(tmp_path, synthetic_genes).shard_genes_table(0)
    assert list(table["gene_name"]) == [g.gene_name for g in synthetic_genes]
    for row, gene in zip(table.itertuples(index=False), synthetic_genes):
        assert row.canonical_transcript_id == gene.canonical_transcript_id
        locus = None
        if not pd.isna(row.locus_chrom):
            locus = (row.locus_chrom, row.locus_start, row.locus_end)
        assert locus == _gene_locus(gene)
