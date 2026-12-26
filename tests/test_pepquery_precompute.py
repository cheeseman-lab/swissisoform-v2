"""Unit tests for PepQuery2 precompute helpers (pure logic only).

The actual ``pepquery`` subprocess is not exercised here.  These tests
cover the pure helpers: peptide collection, output parsing and regrouping.
"""

from __future__ import annotations

import gzip
import importlib.util
import io
import re
import sys
from pathlib import Path

import pytest

from swissisoform.evidence.d3_mass_spec import massspec
from swissisoform.evidence.d3_mass_spec.libraries import LIBRARIES, search_settings
from swissisoform.evidence.d3_mass_spec.massspec import (
    _parse_pepquery_output,
    _regroup_by_gene,
    collect_unique_peptides,
    is_reproduced,
    is_searchable,
)
from swissisoform.models import (
    DifferentialRegion,
    Gene,
    ORFType,
    TranslationInitiationSite,
)


def _gene_with_isoform(
    gene_name: str,
    canonical: str,
    isoform: str,
    *,
    orf_type: ORFType = ORFType.EXTENDED,
    diff_region: DifferentialRegion | None = None,
) -> Gene:
    """Build a single-TIS gene for peptide-collection tests."""
    site = TranslationInitiationSite(
        tis_id=f"chr1:100:+:ATG:{gene_name}",
        gene_name=gene_name,
        transcript_id="ENST_T",
        chrom="chr1",
        position=100,
        strand="+",
        start_codon="ATG",
        orf_type=orf_type,
        canonical_protein=canonical,
        isoform_protein=isoform,
        diff_region=diff_region,
    )
    return Gene(
        gene_name=gene_name,
        gene_id="ENSG_T",
        canonical_transcript_id="ENST_T",
        canonical_protein=canonical,
        tis_sites=[site],
    )


class TestCollectUniquePeptides:
    def test_isoform_only_peptides_included(self):
        # Isoform has a 7-aa extension that introduces one new tryptic peptide
        gene = _gene_with_isoform(
            "TESTGENE",
            canonical="MAAAAAAKVVVVVVVR",
            isoform="MNNNNNNKMAAAAAAKVVVVVVVR",
        )
        peptides = collect_unique_peptides([gene])
        assert "TESTGENE" in peptides
        # The extension introduces at least one peptide not in canonical
        assert any(len(p) >= 7 for p in peptides["TESTGENE"])

    def test_gene_skipped_when_no_isoform(self):
        gene = _gene_with_isoform("TESTGENE", canonical="MAAAKVVVR", isoform="")
        assert collect_unique_peptides([gene]) == {}

    def test_peptides_without_a_shuffle_are_not_searched(self):
        # PepQuery exits on them, losing the rest of the batch.
        assert not is_searchable("GGGGGGGGR")
        assert is_searchable("GGGAGGGGGR")

    def test_extension_scoped_to_diff_region(self):
        # Extension = isoform[0:8] ("MNNNNNNK"). Only peptides overlapping the
        # extension are collected; the shared core peptides are excluded by
        # scope (and would be dropped by the set-difference anyway).
        gene = _gene_with_isoform(
            "EXTGENE",
            canonical="MAAAAAAKVVVVVVVR",
            isoform="MNNNNNNKMAAAAAAKVVVVVVVR",
            orf_type=ORFType.EXTENDED,
            diff_region=DifferentialRegion(isoform_start=0, isoform_end=8),
        )
        peptides = collect_unique_peptides([gene])
        assert "MNNNNNNK" in peptides["EXTGENE"]
        # The shared-core peptide is outside the extension scope.
        assert "VVVVVVVR" not in peptides["EXTGENE"]

    def test_truncation_collects_only_start_peptide(self):
        # Truncation: isoform is the canonical C-terminus with a new Met start.
        # diff_region is canonical-space, so scope falls to pos==0 start peptides.
        # Second residue G → an NME (Met-excised) variant is also collected.
        # Canonical's residue at the new start is L (the near-cognate codon
        # Ribo-TISH would translate); the isoform installs M there, so the
        # Met-started peptide is genuinely absent from the canonical digest.
        gene = _gene_with_isoform(
            "TRUNCGENE",
            canonical="MZZZZZZZKLGAAAAAAKVVVVVVVR",
            isoform="MGAAAAAAKVVVVVVVR",
            orf_type=ORFType.TRUNCATED,
            diff_region=DifferentialRegion(canonical_start=0, canonical_end=9),
        )
        peptides = collect_unique_peptides([gene])
        peps = peptides.get("TRUNCGENE", set())
        # Met-retained start peptide is unique vs canonical (canonical's twin
        # lacks the new Met context); the Met-excised twin GAAAAAAK is also present.
        assert "MGAAAAAAK" in peps
        assert "GAAAAAAK" in peps
        # Downstream shared peptide is out of scope.
        assert "VVVVVVVR" not in peps


def test_proteome_sidecar_does_not_share_the_jar_s_directory():
    """write_sidecar writes _setup.json in its dir; sharing one overwrote the other."""
    from swissisoform.setup import databases as db

    assert db.PEPQUERY_DB_FASTA.parent != db.PEPQUERY_DIR
    assert db.PEPQUERY_DB_FASTA.parent == db.PEPQUERY_DB_DIR


class TestParsePepqueryOutput:
    def test_no_file_returns_empty(self, tmp_path):
        assert _parse_pepquery_output(tmp_path) == {}

    def test_confident_yes_extracted_in_dataset_subdir(self, tmp_path):
        # PepQuery2 writes output/<dataset>/psm_rank.txt, not output/psm_rank.txt
        dataset_dir = tmp_path / "CPTAC_LUAD_Discovery_Study_Proteome_PDC000153"
        dataset_dir.mkdir()
        (dataset_dir / "psm_rank.txt").write_text(
            "peptide\tscore\tpvalue\tconfident\trank\n"
            "VALIDHIT\t42.0\t0.001\tYes\t1\n"
            "REJECTED\t5.0\t0.4\tNo\t1\n"
            "ALSOHIT\t30.0\t0.01\tyes\t1\n"
        )
        out = _parse_pepquery_output(tmp_path)
        assert set(out) == {"VALIDHIT", "ALSOHIT"}
        assert out["VALIDHIT"]["hyperscore"] == 42.0
        assert out["VALIDHIT"]["pvalue"] == 0.001
        assert out["VALIDHIT"]["n_psms"] == 1

    def test_aggregates_multiple_psms_per_peptide(self, tmp_path):
        # Two confident PSMs for the same peptide → best score, min p-value, count 2.
        ds = tmp_path / "ds"
        ds.mkdir()
        (ds / "psm_rank.txt").write_text(
            "peptide\tscore\tpvalue\tconfident\n"
            "PEPK\t20.0\t0.01\tYes\n"
            "PEPK\t35.0\t0.002\tYes\n"
        )
        out = _parse_pepquery_output(tmp_path)
        assert out["PEPK"]["hyperscore"] == 35.0
        assert out["PEPK"]["pvalue"] == 0.002
        assert out["PEPK"]["n_psms"] == 2

    def test_multiple_datasets_union(self, tmp_path):
        for ds, peps in (
            ("GTEx_32_Tissues_Proteome_PXD016999", "A\tYes\nB\tNo\n"),
            ("Deep_29_healthy_human_tissues_PXD010154", "C\tYes\nA\tYes\n"),
        ):
            d = tmp_path / ds
            d.mkdir()
            (d / "psm_rank.txt").write_text("peptide\tconfident\n" + peps)
        out = _parse_pepquery_output(tmp_path)
        assert set(out) == {"A", "C"}
        # 'A' is confident in both datasets → 2 spectra.
        assert out["A"]["n_psms"] == 2

    def test_ignores_database_subdir(self, tmp_path):
        # The FMIndex build leaves output/database/ — no psm_rank.txt but
        # glob must not trip over it either.
        (tmp_path / "database").mkdir()
        (tmp_path / "database" / "some_index.fmi").write_text("binary")
        assert _parse_pepquery_output(tmp_path) == {}

    def test_falls_back_to_rank_when_no_confident_col(self, tmp_path):
        ds = tmp_path / "any_dataset"
        ds.mkdir()
        (ds / "psm_rank.txt").write_text(
            "peptide\trank\n"
            "R1HIT\t1\n"
            "R2MISS\t2\n"
        )
        assert set(_parse_pepquery_output(tmp_path)) == {"R1HIT"}


class TestRegroupByGene:
    def test_regroup_spreads_shared_peptide_to_all_genes(self):
        peptide_to_genes = {
            "SHARED": {"GENE_A", "GENE_B"},
            "UNIQUE": {"GENE_A"},
        }
        validated = {
            "SHARED": {"hyperscore": 40.0, "pvalue": 0.001, "n_psms": 3},
            "UNIQUE": {"hyperscore": 22.0, "pvalue": 0.02, "n_psms": 1},
        }
        out = _regroup_by_gene(validated, peptide_to_genes)
        assert set(out["GENE_A"]) == {"SHARED", "UNIQUE"}
        assert set(out["GENE_B"]) == {"SHARED"}
        assert out["GENE_A"]["SHARED"]["n_psms"] == 3

    def test_unvalidated_peptide_absent(self):
        # The unvalidated peptide must not appear in any gene's map, but the
        # queried gene itself stays present with an empty dict — that is how
        # MassSpecCompare tells "queried, no evidence" (D3=False) apart from
        # "never queried" (D3=None). See _regroup_by_gene's docstring.
        peptide_to_genes = {"UNVALIDATED": {"GENE_A"}}
        assert _regroup_by_gene({}, peptide_to_genes) == {"GENE_A": {}}


ROOT = Path(__file__).resolve().parents[1]
DEEP = "Deep_29_healthy_human_tissues_PXD010154"
GTEX = "GTEx_32_Tissues_Proteome_PXD016999"


def _command(dataset: str, out: Path) -> list[str]:
    return massspec.pepquery_command(
        Path("peptides.txt"), dataset, out, reference_db="db.fa", fix_mods="1", var_mods="2,5",
        max_var=3, cpu=8, memory_gb=12,
    )


class TestSearchSettings:
    def test_label_free_library_adds_no_modification(self):
        assert search_settings(DEEP, "1", "2,5", 3) == ("MS1_H_MS2_H_LF", "1", "2,5", 3)

    def test_labelled_library_adds_the_label(self):
        # TMT is fixed on lysine and competes with acetylation at the N-terminus.
        assert search_settings(GTEX, "1", "2,5", 3) == ("TMT10_11_MS2_L", "1,11", "2,5,12", 4)

    def test_unknown_library_is_refused(self):
        with pytest.raises(ValueError, match="no search settings"):
            search_settings("CPTAC", "1", "2,5", 3)

    def test_workflow_searches_every_library(self):
        nf = (ROOT / "workflow" / "main.nf").read_text()
        datasets = re.search(r"params.datasets\s*=\s*'([^']*)'", nf).group(1).split(",")
        assert datasets == list(LIBRARIES)

    def test_staged_library_is_read_from_disk(self, tmp_path, monkeypatch):
        monkeypatch.setattr(massspec, "PEPQUERY_SPECTRA_DIR", tmp_path)
        cmd = _command(GTEX, tmp_path / "out")
        assert cmd[cmd.index("-b") + 1] == GTEX
        (tmp_path / GTEX).mkdir()
        (tmp_path / GTEX / "10000.mgf.gz").touch()
        cmd = _command(GTEX, tmp_path / "out")
        assert cmd[cmd.index("-ms") + 1] == str(tmp_path / GTEX)
        assert cmd[cmd.index("-o") + 1] == str(tmp_path / "out" / GTEX)
        assert cmd[cmd.index("-p") + 1] == "TMT10_11_MS2_L"
        assert {"-Xmx12g", "-XX:+ExitOnOutOfMemoryError"} <= set(cmd[: cmd.index("-jar")])


def _index_spectra():
    spec = importlib.util.spec_from_file_location(
        "index_spectra", ROOT / "scripts" / "setup" / "index_spectra.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_index_spectra_bins_runs_by_precursor_mass(tmp_path, monkeypatch):
    ix = _index_spectra()

    def mgf(scan: int, charge: str) -> str:
        return (
            f"BEGIN IONS\nTITLE=x\nSCANS={scan}\nRTINSECONDS=1.5\nPEPMASS=501.007276466 9.0\n"
            f"{charge}100.123456 7.001\n200.5 3\nEND IONS\n"
        )

    (tmp_path / "runs").mkdir()
    for run, text in (("a", mgf(1, "CHARGE=2+\n") + mgf(2, "")), ("b", mgf(1, "CHARGE=2+\n"))):
        monkeypatch.setattr(sys, "stdin", io.StringIO(text))
        ix.convert(run, tmp_path / "runs")
    with pytest.raises(SystemExit, match="expected 3"):
        ix.merge(tmp_path / "runs", tmp_path / "lib", expected=3)
    ix.merge(tmp_path / "runs", tmp_path / "lib", expected=2)
    # 2+ at m/z 501.007 is 1000.0 Da; a spectrum without a charge is filed as 2+ and 3+.
    assert {p.name for p in (tmp_path / "lib").glob("*.gz")} == {"10000.mgf.gz", "15000.mgf.gz"}
    text = gzip.open(tmp_path / "lib" / "10000.mgf.gz", "rt").read()
    assert re.findall(r"TITLE=(.*)", text) == ["a:1:2", "a:2:2", "b:1:2"]
    assert "100.1235 7.00\n200.5000 3.00\nEND IONS" in text


class TestIsReproduced:
    """A match is evidence only when separate runs see the same molecule."""

    @staticmethod
    def _psm(run, score=40.0, ppm=0.0):
        return {"peptide": "P", "score": score, "pvalue": 1e-4, "run": run, "ppm": ppm}

    def test_two_runs_with_one_mass_error(self):
        assert is_reproduced([self._psm("a", ppm=-1.0), self._psm("b", ppm=2.0)])

    def test_two_spectra_of_one_run_are_not_two_runs(self):
        assert not is_reproduced([self._psm("a"), self._psm("a")])

    def test_scattered_mass_errors_and_low_scores_do_not_count(self):
        assert not is_reproduced([self._psm("a", ppm=-6.0), self._psm("b", ppm=5.0)])
        assert not is_reproduced([self._psm("a"), self._psm("b", score=29.0)])

    def test_runs_of_different_datasets_do_not_add_up(self, tmp_path):
        head = "peptide\tspectrum_title\ttol_ppm\tscore\tpvalue\tconfident\n"
        for ds, titles in {"d1": ["a:1:2"], "d2": ["b:7:2"], "d3": ["c:1:2", "d:9:3"]}.items():
            (tmp_path / ds).mkdir()
            pep = "SPLITK" if ds != "d3" else "SAMEK"
            (tmp_path / ds / "psm_rank.txt").write_text(
                head + "".join(f"{pep}\t{t}\t0.5\t45\t0.0001\tYes\n" for t in titles)
            )
        got = _parse_pepquery_output(tmp_path)
        assert got["SPLITK"]["n_psms"] == 2 and got["SPLITK"]["reproduced"] is False
        assert got["SAMEK"]["reproduced"] is True
