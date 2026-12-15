"""Ribo-TISH-format rows from external start-codon positions (``io/external_tis.py``).

The geometry is checked on a synthetic spliced transcript on both strands: the stop
codon sits in the second exon, so the ORF span crosses the intron. On real data the
same conversion reproduces Ribo-TISH's own rows (GenomePos, Start, AALen, AASeq)
for CDC73, RRM2 and PSMB2; that check needs the genome and is not a unit test.
"""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from swissisoform.coords import iter_coding_positions
from swissisoform.io.external_tis import (
    StartSite,
    build_tis_rows,
    read_maf_starts,
    resolve_transcript,
    tis_row_for_start,
)
from swissisoform.models import TranscriptCoordinates

_COMP = str.maketrans("ACGT", "TGCA")

# 50-nt mRNA: CTG start at index 5, three Ala codons, TAA stop at index 17.
MRNA = "GGGGG" + "CTG" + "GCA" * 3 + "TAA" + "C" * 30
assert len(MRNA) == 50 and MRNA[17:20] == "TAA"


class FakeGenome:
    """``pysam.FastaFile``-like stub over one in-memory chromosome."""

    def __init__(self, seq: str) -> None:
        """Store the chromosome sequence."""
        self.seq = seq

    def fetch(self, chrom: str, start: int, end: int) -> str:
        return self.seq[start:end]


def _place(exons, strand):
    """Genome whose transcript on ``exons``/``strand`` reads ``MRNA``; and its gpos."""
    genome = ["N"] * 100
    gpos = [g for g, _ in iter_coding_positions(exons, strand)]
    for base, g in zip(MRNA, gpos, strict=True):
        genome[g - 1] = base if strand == "+" else base.translate(_COMP)
    return FakeGenome("".join(genome)), gpos


def _site(strand, gpos, **kw):
    lo, hi = sorted((gpos[5], gpos[7]))
    return StartSite(
        gene="G",
        chrom="chrT",
        strand=strand,
        codon_start=lo,
        codon_end=hi,
        transcript_id="T.1",
        tis_type="Truncated",
        **kw,
    )


PLUS_EXONS = [(10, 22), (40, 78)]  # 12 + 38 nt; the stop falls in exon 2
MINUS_EXONS = [(10, 48), (60, 72)]  # mRNA order: (60, 72) first


class TestTisRowForStart:
    def test_plus_strand_row(self):
        genome, gpos = _place(PLUS_EXONS, "+")
        sk = TranscriptCoordinates(transcript_id="T.1", chrom="chrT", strand="+", exons=PLUS_EXONS)
        row, why = tis_row_for_start(_site("+", gpos, codon="CTG"), "T.1", sk, genome)
        assert why is None
        # A at 0-based 15; stop TAA at mRNA 17-19 = genomic 46-48 (1-based), past the intron.
        assert row["GenomePos"] == "chrT:15-48:+"
        assert row["StartCodon"] == "CTG"
        assert row["Start"] == 5.0
        assert row["AASeq"] == "LAAA" and row["AALen"] == 4.0
        assert pd.isna(row["TISPvalue"]) and pd.isna(row["TISCounts"])

    def test_minus_strand_row(self):
        genome, gpos = _place(MINUS_EXONS, "-")
        sk = TranscriptCoordinates(transcript_id="T.1", chrom="chrT", strand="-", exons=MINUS_EXONS)
        row, why = tis_row_for_start(_site("-", gpos, codon="CTG"), "T.1", sk, genome)
        assert why is None
        # Ribo-TISH's minus convention: 0-based low end of the stop, 1-based A.
        assert row["GenomePos"] == f"chrT:{gpos[19] - 1}-{gpos[5]}:-"
        assert row["AASeq"] == "LAAA" and row["Start"] == 5.0

    def test_codon_mismatch_rejected(self):
        genome, gpos = _place(PLUS_EXONS, "+")
        sk = TranscriptCoordinates(transcript_id="T.1", chrom="chrT", strand="+", exons=PLUS_EXONS)
        row, why = tis_row_for_start(_site("+", gpos, codon="ATG"), "T.1", sk, genome)
        assert row is None and "CTG" in why

    def test_intronic_start_rejected(self):
        genome, _ = _place(PLUS_EXONS, "+")
        sk = TranscriptCoordinates(transcript_id="T.1", chrom="chrT", strand="+", exons=PLUS_EXONS)
        site = StartSite("G", "chrT", "+", 31, 33, "T.1", "Truncated")  # inside the intron
        row, why = tis_row_for_start(site, "T.1", sk, genome)
        assert row is None and "not on the exons" in why

    def test_no_stop_rejected(self):
        genome = FakeGenome("A" * 100)  # AAA… never reads a stop
        sk = TranscriptCoordinates(transcript_id="T.1", chrom="chrT", strand="+", exons=[(10, 40)])
        row, why = tis_row_for_start(
            StartSite("G", "chrT", "+", 12, 14, "T.1", "Extended"), "T.1", sk, genome
        )
        assert row is None and "no in-frame stop" in why


class TestResolveTranscript:
    site = StartSite("G", "chr1", "+", 1, 3, "ENST1.3", "Truncated")

    def test_same_version(self):
        assert resolve_transcript(self.site, {"ENST1": "ENST1.3"}, {}) == ("ENST1.3", "same")

    def test_version_changed(self):
        assert resolve_transcript(self.site, {"ENST1": "ENST1.5"}, {}) == (
            "ENST1.5",
            "version_changed",
        )

    def test_retired_falls_back_to_mane(self):
        assert resolve_transcript(self.site, {}, {"G": "ENST9.1"}) == ("ENST9.1", "retired_to_mane")

    def test_override_wins(self):
        got = resolve_transcript(
            self.site, {"ENST1": "ENST1.3"}, {"G": "ENST9.1"}, {"G": "ENST7.2"}
        )
        assert got == ("ENST7.2", "override")

    def test_unresolved(self):
        assert resolve_transcript(self.site, {}, {}) == (None, "unresolved")


def test_read_maf_starts_normalises_chrom_and_strand(tmp_path):
    p = tmp_path / "starts.tsv"
    p.write_text(
        "Hugo_Symbol\tChromosome\tStart_Position\tEnd_Position\tVariant_Type\tReference_Allele"
        "\tTumor_Seq_Allele2\tStrand\tTranscript_ID\tEntrez_Transcript_ID\tType\tProvenance\n"
        "RPL35A\t3\t197951160\t197951162\t\tCTG\t\t1\tENST00000464167.5\tNM_1\tTruncated\tipsc\n"
        "PSMB2\tchr1\t35605239\t35605241\t\tCTG\t\t-\tENST00000621781.4\tNM_2\tTruncated\thela\n"
    )
    a, b = read_maf_starts(p)
    assert (a.chrom, a.strand, a.codon, a.source) == ("chr3", "+", "CTG", "ipsc")
    assert (b.chrom, b.strand, b.codon_start, b.codon_end) == ("chr1", "-", 35605239, 35605241)


def test_read_maf_starts_requires_columns(tmp_path):
    p = tmp_path / "bad.tsv"
    p.write_text("Hugo_Symbol\tChromosome\nX\t1\n")
    with pytest.raises(ValueError, match="missing columns"):
        read_maf_starts(p)


def test_build_tis_rows_skips_and_imputes(monkeypatch):
    genome, gpos = _place(PLUS_EXONS, "+")
    sk = TranscriptCoordinates(transcript_id="T.1", chrom="chrT", strand="+", exons=PLUS_EXONS)
    ref = SimpleNamespace(
        exon_skeletons={"T.1": sk},
        genome_pos=None,
        utr_lengths=None,
        start_codons=None,
        protein_products=None,
    )
    tx = pd.DataFrame(
        [
            {
                "transcript_id": "T.1",
                "gene_id": "GENE1",
                "gene_name": "G",
                "gene_type": "protein_coding",
                "MANE_Select": True,
                "transcript_support_level": "1",
            }
        ]
    )

    def fake_impute(df, **_):
        return pd.DataFrame(
            [
                {
                    "Gid": "GENE1",
                    "Tid": "T.1",
                    "Symbol": "G",
                    "TisType": "Annotated",
                    "RecatTISType": "Annotated",
                    "AASeq": "MXXXX",
                    "Imputed": True,
                }
            ]
        )

    monkeypatch.setattr("swissisoform.io.canonical.impute_missing_canonical_starts", fake_impute)
    sites = [_site("+", gpos, codon="CTG"), _site("+", gpos, codon="GTG")]
    rows, notes = build_tis_rows(sites, ref, genome, tx)
    assert list(rows["Imputed"]) == [False, True]
    assert rows.loc[0, "Gid"] == "GENE1" and bool(rows.loc[0, "MANE_Select"]) is True
    assert notes[0]["skipped"] is None and "!= source GTG" in notes[1]["skipped"]


# --- Ribo-TISH evidence ------------------------------------------------------------

_HDR = "\t".join(
    ["Gid", "Tid", "Symbol", "GeneType", "GenomePos", "StartCodon", "Start", "Stop",
     "TisType", "TISGroup", "TISCounts", "TISPvalue", "RiboPvalue", "RiboPStatus",
     "FisherPvalue", "TISQvalue", "FrameQvalue", "FisherQvalue", "AALen", "Seq", "AASeq",
     "InFrameCount"]
)  # fmt: skip


def _predict_line(genome_pos, tid, counts, tisp, ribop, q):
    f = ["G", tid, "S", "pc", genome_pos, "CTG", "5", "20", "Truncated", "1", str(counts),
         str(tisp), str(ribop), "T", "0.1", "0.1", "0.1", str(q), "4", "ACGT", "LAAA"]  # fmt: skip
    return "\t".join(f)


def test_site_key_strands():
    from swissisoform.io.external_tis import site_key

    assert site_key("chr1:15-48:+") == ("chr1", "+", 15)
    assert site_key("chr1:35603266-35605241:-") == ("chr1", "-", 35605241)


def test_attach_evidence_by_site_across_replicates_and_transcripts(tmp_path):
    from swissisoform.io.external_tis import attach_evidence

    # Replicate 1 has a header and an extra column; it calls the site on two
    # transcripts (other annotation versions) with different p-values.
    r1 = tmp_path / "r1.txt"
    r1.write_text("\n".join([
        _HDR,
        _predict_line("chrT:15-48:+", "T.1", 10, 0.004, 0.001, 0.02) + "\t3",
        _predict_line("chrT:15-60:+", "T.9", 10, 0.0001, 0.01, 0.003) + "\t3",
    ]) + "\n")  # fmt: skip
    # Replicate 2 is headerless and calls it once more; sample B never calls it.
    r2 = tmp_path / "r2.txt"
    r2.write_text(_predict_line("chrT:15-48:+", "T.1", 6, 0.002, "None", 0.01) + "\n")
    b = tmp_path / "b.txt"
    b.write_text(_predict_line("chrT:99-120:+", "T.1", 50, 0.001, 0.001, 0.001) + "\n")
    rows = pd.DataFrame(
        {"GenomePos": ["chrT:15-48:+", "chrT:200-230:+"], "TISPvalue": [float("nan")] * 2}
    )
    manifest = pd.DataFrame({"sample": ["A", "A", "B"], "predict_file": [r1, r2, b]})

    out = attach_evidence(rows, manifest)
    assert "TISPvalue" not in out  # per-sample-mode column replaced by the wide ones
    assert list(out["present_A"]) == [True, False] and list(out["present_B"]) == [False, False]
    # Counts: max over transcripts within a replicate, summed over replicates.
    assert out.loc[0, "A_TISCounts"] == 16.0
    # p/q: the smallest over every call of the site; "None" is not a value.
    assert out.loc[0, "A_TISPvalue"] == 0.0001
    assert out.loc[0, "A_RiboPvalue"] == 0.001
    assert out.loc[0, "A_FisherQvalue"] == 0.003
    assert pd.isna(out.loc[0, "A_NormTISCounts"]) and pd.isna(out.loc[1, "A_TISCounts"])
    assert list(out["samples"]) == [["A"], []] and list(out["n_samples"]) == [1, 0]


def test_expression_kept_without_normalised_count():
    # External evidence has no RNA-seq totals: the call still counts toward D1.
    from swissisoform.assembly import _expression_from_row

    row = pd.Series(
        {
            "present_A": True,
            "A_TISCounts": 16.0,
            "A_NormTISCounts": float("nan"),
            "A_FisherQvalue": 0.003,
            "present_B": False,
        }
    )
    expr = _expression_from_row(row, ["A", "B"])
    assert list(expr) == ["A"]
    assert expr["A"].raw_count == 16 and expr["A"].cpm is None
    assert expr["A"].initiation_efficiency is None


# --- the workflow catalog from an external start table (scripts/run.py) ---------

# A 66-nt mRNA on two exons: CTG extension start at 9, canonical ATG at 18, TAA at 33
# (in exon 2). Isoform LAAMAAAK (assembly installs the Met), canonical MAAAK. T.2 has
# T.1's exons, for the transcript override.
CAT_MRNA = "GCCGCCACC" + "CTG" + "GCA" * 2 + "ATG" + "GCA" * 3 + "AAA" + "TAA" + "C" * 30
CAT_EXONS = [(40, 70), (100, 136)]
CAT_TIDS = ("T.1", "T.2")
CAT_HEADER = (
    "Hugo_Symbol\tChromosome\tStart_Position\tEnd_Position\tStrand\tTranscript_ID\tType"
    "\tReference_Allele\n"
)
CAT_ROWS = (
    "G\tT\t50\t52\t+\tT.1\tExtended\tCTG\n"
    "G\tT\t50\t52\t+\tT.1\tExtended\tGTG\n"  # wrong codon: skipped, audited
)


def _load_run_script():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "run.py"
    spec = importlib.util.spec_from_file_location("run_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _catalog_inputs(tmp_path, monkeypatch, table_text: str):
    """``scripts/run.py`` on a synthetic genome and GENCODE; returns (run, ref, table)."""
    import functools

    import pysam

    from swissisoform.pipeline import UpstreamReference

    genome = ["T"] * 200
    gpos = [g for g, _ in iter_coding_positions(CAT_EXONS, "+")]
    for base, g in zip(CAT_MRNA, gpos, strict=True):
        genome[g - 1] = base
    fasta = tmp_path / "genome.fa"
    fasta.write_text(">chrT\n" + "".join(genome) + "\n")
    pysam.faidx(str(fasta))
    sks = {
        t: TranscriptCoordinates(
            transcript_id=t, chrom="chrT", strand="+", exons=CAT_EXONS, cds_start=58, cds_end=106
        )
        for t in CAT_TIDS
    }
    canon, _ = tis_row_for_start(
        StartSite("G", "chrT", "+", 59, 61, "T.1", "Annotated", codon="ATG"),
        "T.1",
        sks["T.1"],
        pysam.FastaFile(str(fasta)),
    )
    tids = list(CAT_TIDS)
    ref = SimpleNamespace(
        exon_skeletons=sks,
        genome_pos=pd.DataFrame({"Tid": tids, "GenomePos": [canon["GenomePos"]] * 2}),
        utr_lengths=pd.DataFrame({"Tid": tids, "Start": [18.0] * 2}),
        start_codons=pd.DataFrame({"Tid": tids, "StartCodon": ["ATG"] * 2}),
        protein_products=pd.DataFrame({"Tid": tids, "AASeq": ["MAAAK"] * 2, "AALen": [5.0] * 2}),
    )
    tx = pd.DataFrame(
        [
            {
                "transcript_id": t,
                "gene_id": "GENE1",
                "gene_name": "G",
                "gene_type": "protein_coding",
                "MANE_Select": t == "T.1",
                "transcript_support_level": "1",
            }
            for t in CAT_TIDS
        ]
    )
    monkeypatch.setattr(UpstreamReference, "load", classmethod(lambda cls, **_: ref))
    monkeypatch.setattr("swissisoform.io.gtf.load_transcript_annotations", lambda *_: tx)

    table = tmp_path / "starts.tsv"
    table.write_text(CAT_HEADER + table_text)
    run = _load_run_script()
    paths = {"gtf": tmp_path / "x.gtf", "genome": fasta, "protein_fasta": tmp_path / "x.fa"}
    monkeypatch.setattr(run, "GTF", paths["gtf"])
    monkeypatch.setattr(run, "GENOME", fasta)
    monkeypatch.setattr(run, "PROTEIN", paths["protein_fasta"])
    monkeypatch.setattr(run, "RunSpec", functools.partial(run.RunSpec, **paths))
    return run, ref, table


def test_external_starts_build_a_self_contained_catalog(tmp_path, monkeypatch):
    import json

    from swissisoform.workflow.catalog import Catalog

    run, ref, table = _catalog_inputs(tmp_path, monkeypatch, CAT_ROWS)
    out = tmp_path / "catalog"
    argv = ["--external-starts", str(table), "--run-name", "ext", "--catalog-out", str(out)]
    assert run.main([*argv, "--skip-modules", "generef"]) == 0

    notes = pd.read_csv(out / "external_tis_placements.csv")
    assert notes["skipped"].isna().tolist() == [True, False]
    rows = pd.read_csv(out / "external_tis_rows.csv")
    assert rows["Imputed"].tolist() == [False, True]

    cat = Catalog.open(out)
    assert cat.meta["cell_lines"] == ["external"] and cat.meta["n_tis"] == 1
    starts = cat.meta["population"]["starts"]
    assert starts["table"] == str(table.resolve())
    assert starts["evidence"] is None and starts["transcript_overrides"] == {}
    # Later steps read the catalog alone: the shard re-assembles from its own frame.
    (gene,) = cat.assemble_shard(0, ref)
    (site,) = gene.tis_sites
    assert site.isoform_protein.rstrip("*") == "MAAMAAAK"
    assert site.canonical_protein.rstrip("*") == "MAAAK"
    assert site.orf_exons == [(49, 70), (100, 103)]  # 8 codons, the stop excluded
    # No read evidence: expression is not evaluable, never zero.
    assert site.expression == {} and site.tis_pvalue is None
    (orf,) = cat.shard_sites(0)
    assert (orf.tis_id, orf.orf_type) == (site.tis_id, site.orf_type)
    assert orf.orf_exons == site.orf_exons
    assert json.loads((out / "catalog.json").read_text())["n_shards"] == 1


def test_external_starts_options_reach_the_catalog(tmp_path, monkeypatch):
    from swissisoform.workflow.catalog import Catalog

    # A start in another gene, dropped by --keep-starts before placement.
    run, ref, table = _catalog_inputs(
        tmp_path, monkeypatch, CAT_ROWS + "H\tT\t150\t152\t+\tT.9\tuORF\tATG\n"
    )
    keep = tmp_path / "keep.csv"
    keep.write_text("gene,codon_start,codon_end\nG,50,52\n")
    # Sample HeLa calls the CTG (site chrT:+:49) on two replicates; RPE1 never does.
    reps = []
    for n, counts in enumerate((10, 6)):
        line = _predict_line("chrT:49-106:+", "T.1", counts, 0.001, 0.01, 0.02 + n)
        reps.append(tmp_path / f"hela_{n}.txt")
        reps[-1].write_text(_HDR + "\n" + line + "\n")
    rpe1 = tmp_path / "rpe1.txt"
    rpe1.write_text(_predict_line("chrT:58-106:+", "T.1", 50, 0.001, 0.001, 0.001) + "\n")
    evidence = tmp_path / "evidence.csv"
    evidence.write_text(f"sample,predict_file\nHeLa,{reps[0]}\nHeLa,{reps[1]}\nRPE1,{rpe1}\n")
    out = tmp_path / "catalog"
    argv = [
        "--external-starts", str(table), "--run-name", "ext", "--catalog-out", str(out),
        "--skip-modules", "generef", "--keep-starts", str(keep),
        "--transcript-override", "G=T.2", "--evidence", str(evidence),
    ]  # fmt: skip
    assert run.main(argv) == 0

    notes = pd.read_csv(out / "external_tis_placements.csv")
    assert notes["gene"].tolist() == ["G", "G"]  # H was not kept
    assert notes["placement"].tolist() == ["override", "override"]
    assert set(pd.read_csv(out / "external_tis_rows.csv")["Tid"]) == {"T.2"}

    cat = Catalog.open(out)
    assert cat.meta["cell_lines"] == ["HeLa", "RPE1"]
    starts = cat.meta["population"]["starts"]
    assert starts["keep_starts"] == str(keep.resolve())
    assert starts["transcript_overrides"] == {"G": "T.2"}
    assert starts["evidence"] == str(evidence.resolve())
    # The evidence lives in the catalog's own frame: re-assembly reads no predict file.
    for f in [*reps, rpe1, evidence]:
        f.unlink()
    (gene,) = cat.assemble_shard(0, ref)
    (site,) = gene.tis_sites
    assert site.transcript_id == "T.2"
    assert list(site.expression) == ["HeLa"]
    assert site.expression["HeLa"].raw_count == 16 and site.expression["HeLa"].p_value == 0.02
    assert site.expression["HeLa"].cpm is None  # no RNA-seq totals


def test_external_starts_options_need_the_mode(monkeypatch):
    run = _load_run_script()
    assert run.main(["--genes", "TP53", "--evidence", "ev.csv"]) == 2


def test_a_run_that_places_nothing_leaves_no_earlier_rows(tmp_path):
    """The audit describes this run: a stale rows CSV would be re-assembled as its own."""
    from swissisoform.io.external_tis import PLACEMENTS_CSV, ROWS_CSV, write_placement_audit

    placed = pd.DataFrame([{"Symbol": "G", "Tid": "T.1"}])
    write_placement_audit(tmp_path, placed, [{"gene": "G", "skipped": None}])
    assert (tmp_path / ROWS_CSV).is_file()

    # A second run into the same directory, this time placing nothing.
    write_placement_audit(tmp_path, pd.DataFrame(), [{"gene": "H", "skipped": "no transcript"}])
    assert not (tmp_path / ROWS_CSV).exists()
    assert pd.read_csv(tmp_path / PLACEMENTS_CSV)["gene"].tolist() == ["H"]


def test_external_starts_keep_the_shared_worklist(tmp_path, monkeypatch):
    """Another caller's few proteins must not replace the FASTA the GPU jobs read."""
    run, _ref, table = _catalog_inputs(tmp_path, monkeypatch, CAT_ROWS)
    shared = tmp_path / "cache" / "proteins.fa"
    shared.parent.mkdir(parents=True)
    shared.write_text(">kept\nMKEPT\n")
    monkeypatch.setattr(run, "SHARED_FASTA", shared)
    monkeypatch.setattr(run, "OUT", tmp_path / "output")

    specs = []
    monkeypatch.setattr(run.runner, "run", lambda spec: (specs.append(spec), 0)[1])

    assert run.main(["--external-starts", str(table), "--run-name", "ext"]) == 0
    assert specs[-1].fasta_out == tmp_path / "output" / "ext" / "proteins.fa"
    assert shared.read_text() == ">kept\nMKEPT\n"

    # Every other mode still writes the shared worklist, as the GPU jobs expect.
    assert run.main(["--genes", "G", "--run-name", "normal"]) == 0
    assert specs[-1].fasta_out == shared

    # An explicit --fasta-out always wins.
    assert run.main(["--external-starts", str(table), "--fasta-out", str(shared)]) == 0
    assert specs[-1].fasta_out == shared
