"""Tests for Parquet serialization round-trip."""

from __future__ import annotations

import pandas as pd
import pyarrow as pa

from swissisoform.io.parquet import (
    dataframe_to_tis,
    genes_to_dataframe,
    paired_tis_dataframe,
    tis_to_dataframe,
)
from swissisoform.models import (
    CellLineExpression,
    DifferentialRegion,
    Gene,
    ORFType,
    TranslationInitiationSite,
)


def _make_tis() -> TranslationInitiationSite:
    """Create a minimal TIS for testing."""
    return TranslationInitiationSite(
        tis_id="chr1:100:+:ATG",
        gene_name="BRCA1",
        transcript_id="ENST00000001",
        chrom="chr1",
        position=100,
        strand="+",
        start_codon="ATG",
        orf_type=ORFType.ANNOTATED,
        canonical_protein="MVLSPADKTNVKAAWGKVGAHAGEYGAEALERM",
        isoform_protein="MVLSPADKTNVK",
        diff_region=DifferentialRegion(sequence="AAWGKVGAHAGEYGAEALERM"),
        kozak_context="GCCACCATGG",
        expression={
            "HeLa": CellLineExpression(
                raw_count=500,
                cpm=12.5,
                p_value=0.001,
                initiation_efficiency=0.45,
            ),
            "HEK293": CellLineExpression(
                raw_count=300,
                cpm=8.2,
                p_value=0.01,
                initiation_efficiency=None,
            ),
        },
        isoform_annotations={
            "testmod": {"score": 0.95, "label": "high"},
            "biophysics": {"disorder_fraction": 0.3},
        },
    )


class TestTisToDataframe:
    """Tests for tis_to_dataframe."""

    def test_returns_dataframe_with_correct_length(self) -> None:
        sites = [_make_tis(), _make_tis()]
        df = tis_to_dataframe(sites)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2

    def test_has_identity_columns(self) -> None:
        df = tis_to_dataframe([_make_tis()])
        for col in [
            "tis_id",
            "gene_name",
            "transcript_id",
            "chrom",
            "position",
            "strand",
            "start_codon",
            "orf_type",
        ]:
            assert col in df.columns, f"Missing identity column: {col}"

    def test_orf_type_serialized_as_string(self) -> None:
        df = tis_to_dataframe([_make_tis()])
        assert df["orf_type"].iloc[0] == "annotated"

    def test_has_expression_columns(self) -> None:
        df = tis_to_dataframe([_make_tis()])
        assert "expr_HeLa_cpm" in df.columns
        assert "expr_HeLa_raw_count" in df.columns
        assert "expr_HEK293_p_value" in df.columns
        assert "expr_HeLa_initiation_efficiency" in df.columns

    def test_has_annotation_columns(self) -> None:
        df = tis_to_dataframe([_make_tis()])
        assert "testmod_score" in df.columns
        assert "testmod_label" in df.columns
        assert "biophysics_disorder_fraction" in df.columns

    def test_protein_columns(self) -> None:
        df = tis_to_dataframe([_make_tis()])
        assert df["canonical_protein"].iloc[0] == "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERM"
        assert df["isoform_protein"].iloc[0] == "MVLSPADKTNVK"


class TestRoundTrip:
    """Tests for tis_to_dataframe -> dataframe_to_tis round-trip."""

    def test_identity_fields_preserved(self) -> None:
        original = _make_tis()
        df = tis_to_dataframe([original])
        restored = dataframe_to_tis(df)
        assert len(restored) == 1
        r = restored[0]
        assert r.tis_id == original.tis_id
        assert r.gene_name == original.gene_name
        assert r.orf_type == ORFType.ANNOTATED

    def test_protein_fields_preserved(self) -> None:
        original = _make_tis()
        df = tis_to_dataframe([original])
        restored = dataframe_to_tis(df)[0]
        assert restored.canonical_protein == original.canonical_protein
        assert restored.isoform_protein == original.isoform_protein

    def test_expression_round_trip(self) -> None:
        original = _make_tis()
        df = tis_to_dataframe([original])
        restored = dataframe_to_tis(df)[0]
        assert "HeLa" in restored.expression
        assert restored.expression["HeLa"].raw_count == 500
        assert restored.expression["HeLa"].cpm == 12.5
        assert restored.expression["HEK293"].raw_count == 300

    def test_annotation_round_trip(self) -> None:
        original = _make_tis()
        df = tis_to_dataframe([original])
        restored = dataframe_to_tis(df)[0]
        assert "testmod" in restored.isoform_annotations
        assert restored.isoform_annotations["testmod"]["score"] == 0.95
        assert restored.isoform_annotations["testmod"]["label"] == "high"
        assert restored.isoform_annotations["biophysics"]["disorder_fraction"] == 0.3

    def test_none_initiation_efficiency_round_trip(self) -> None:
        original = _make_tis()
        df = tis_to_dataframe([original])
        restored = dataframe_to_tis(df)[0]
        assert restored.expression["HEK293"].initiation_efficiency is None


class TestGenesToDataframe:
    """Tests for genes_to_dataframe."""

    def test_basic_gene_serialization(self) -> None:
        gene = Gene(
            gene_name="BRCA1",
            gene_id="ENSG00000001",
            canonical_transcript_id="ENST00000001",
            canonical_protein="MVLSPADKTNVK",
            gene_annotations={"summary": {"score": 0.8}},
        )
        df = genes_to_dataframe([gene])
        assert len(df) == 1
        assert df["gene_name"].iloc[0] == "BRCA1"
        assert df["gene_id"].iloc[0] == "ENSG00000001"
        assert df["canonical_transcript_id"].iloc[0] == "ENST00000001"
        assert df["canonical_protein"].iloc[0] == "MVLSPADKTNVK"
        assert "summary_score" in df.columns
        assert df["summary_score"].iloc[0] == 0.8


# ─────────────────────────────────────────────────────────────────────────────
# paired_tis_dataframe — genomic ORF intervals for downstream GLM handoff
# ─────────────────────────────────────────────────────────────────────────────


def _gene_with_orf_exons(
    *,
    orf_type: ORFType,
    orf_exons: list[tuple[int, int]],
    canonical_orf_exons: list[tuple[int, int]],
    strand: str = "+",
    iso_protein: str = "MVLSPADKTNVK",
    canonical_protein: str = "MVLSPADKTNVKAAWGKVGAHAGEYG",
) -> Gene:
    """Synthetic Gene with a single TIS carrying explicit ORF exon intervals."""
    site = TranslationInitiationSite(
        tis_id=f"chr1:100:{strand}:ATG:ENST_TEST.1",
        gene_name="GENE",
        transcript_id="ENST_TEST.1",
        chrom="chr1",
        position=100,
        strand=strand,
        start_codon="ATG",
        orf_type=orf_type,
        aa_len=len(iso_protein),
        canonical_protein=canonical_protein,
        isoform_protein=iso_protein,
        diff_region=DifferentialRegion(sequence="X"),
        orf_exons=orf_exons,
        canonical_orf_exons=canonical_orf_exons,
        expression={
            "HeLa": CellLineExpression(raw_count=1, cpm=1.0, p_value=1.0),
        },
    )
    return Gene(
        gene_name="GENE",
        gene_id="ENSG_TEST",
        canonical_transcript_id="ENST_TEST.1",
        canonical_protein=canonical_protein,
        tis_sites=[site],
    )


class TestPairedDataframeGenomicIntervals:
    """Verify the GLM-handoff fields land in the paired dataframe correctly."""

    EXPECTED_COLS = (
        "orf_exons",
        "canonical_orf_exons",
        "unique_genomic_intervals",
        "shared_genomic_intervals",
    )

    def test_columns_present(self) -> None:
        gene = _gene_with_orf_exons(
            orf_type=ORFType.EXTENDED,
            orf_exons=[(100, 200), (300, 400)],
            canonical_orf_exons=[(150, 200), (300, 400)],
        )
        df = paired_tis_dataframe([gene])
        for c in self.EXPECTED_COLS:
            assert c in df.columns, f"missing column: {c}"

    def test_isoform_clinical_hits_not_written(self) -> None:
        """Clinical's hits are the gene's list; the ORF's view is variant_intersection's."""
        gene = _gene_with_orf_exons(
            orf_type=ORFType.EXTENDED,
            orf_exons=[(100, 200)],
            canonical_orf_exons=[(150, 200)],
        )
        site = gene.tis_sites[0]
        site.isoform_annotations["clinical"] = {"hits": [{"variant_id": "v"}], "summary": {}}
        site.canonical_annotations["clinical"] = {"hits": [{"variant_id": "v"}], "summary": {}}
        df = paired_tis_dataframe([gene])
        assert "isoform_clinical_hits" not in df.columns
        assert "isoform_clinical_summary" in df.columns
        assert "canonical_clinical_hits" in df.columns

    def test_extension_unique_is_isoform_minus_canonical(self) -> None:
        r"""Extension: unique = isoform_orf \ canonical_orf (the added 5' region)."""
        gene = _gene_with_orf_exons(
            orf_type=ORFType.EXTENDED,
            orf_exons=[(100, 200), (300, 400)],  # isoform adds [100,150)
            canonical_orf_exons=[(150, 200), (300, 400)],
        )
        df = paired_tis_dataframe([gene])
        row = df.iloc[0]
        assert list(map(tuple, row["orf_exons"])) == [(100, 200), (300, 400)]
        assert list(map(tuple, row["canonical_orf_exons"])) == [(150, 200), (300, 400)]
        # Unique = the new extension exon segment [100, 150).
        assert list(map(tuple, row["unique_genomic_intervals"])) == [(100, 150)]
        # Shared = the body the two ORFs overlap on.
        assert list(map(tuple, row["shared_genomic_intervals"])) == [
            (150, 200),
            (300, 400),
        ]

    def test_truncation_unique_is_canonical_minus_isoform(self) -> None:
        r"""Truncation: unique = canonical_orf \ isoform_orf (the LOST N-terminus)."""
        gene = _gene_with_orf_exons(
            orf_type=ORFType.TRUNCATED,
            orf_exons=[(150, 200), (300, 400)],  # isoform starts later
            canonical_orf_exons=[(100, 200), (300, 400)],
        )
        df = paired_tis_dataframe([gene])
        row = df.iloc[0]
        # Unique = the LOST canonical N-terminus [100, 150).
        assert list(map(tuple, row["unique_genomic_intervals"])) == [(100, 150)]
        # Shared = everything the truncated isoform retains.
        assert list(map(tuple, row["shared_genomic_intervals"])) == [
            (150, 200),
            (300, 400),
        ]

    def test_minus_strand_intervals_emitted_in_plus_coords(self) -> None:
        """orf_exons are documented as 0-based half-open *plus-strand* — verify
        we don't accidentally strand-flip the coordinates on serialization.
        """
        gene = _gene_with_orf_exons(
            orf_type=ORFType.EXTENDED,
            orf_exons=[(1000, 1200), (2000, 2300)],
            canonical_orf_exons=[(1100, 1200), (2000, 2300)],
            strand="-",
        )
        df = paired_tis_dataframe([gene])
        row = df.iloc[0]
        assert row["strand"] == "-"
        # Coords ascend even though the mRNA is read 3'→5' on the plus strand.
        assert list(map(tuple, row["orf_exons"])) == [(1000, 1200), (2000, 2300)]
        # Unique = the minus-strand-mRNA-leading extension exon segment.
        assert list(map(tuple, row["unique_genomic_intervals"])) == [(1000, 1100)]

    def test_missing_skeleton_yields_empty_lists(self) -> None:
        """If either orf_exons or canonical_orf_exons is empty (no skeleton)
        we don't synthesize fake intervals — both derived sets are empty.
        """
        gene = _gene_with_orf_exons(
            orf_type=ORFType.EXTENDED,
            orf_exons=[],
            canonical_orf_exons=[],
        )
        df = paired_tis_dataframe([gene])
        row = df.iloc[0]
        assert list(row["orf_exons"]) == []
        assert list(row["canonical_orf_exons"]) == []
        assert list(row["unique_genomic_intervals"]) == []
        assert list(row["shared_genomic_intervals"]) == []

    def test_parquet_round_trip_preserves_interval_lists(self, tmp_path) -> None:
        """Write to parquet + read back — interval lists survive the trip."""
        gene = _gene_with_orf_exons(
            orf_type=ORFType.EXTENDED,
            orf_exons=[(100, 200), (300, 400)],
            canonical_orf_exons=[(150, 200), (300, 400)],
        )
        df = paired_tis_dataframe([gene])
        path = tmp_path / "paired.parquet"
        df.to_parquet(path, index=False)
        back = pd.read_parquet(path)
        for c in self.EXPECTED_COLS:
            assert c in back.columns
        # The round-tripped values should match the originals coordinate-wise.
        for c in self.EXPECTED_COLS:
            orig = [tuple(x) for x in df[c].iloc[0]]
            roundtripped = [tuple(x) for x in back[c].iloc[0]]
            assert orig == roundtripped, f"round-trip failed for {c}"


# ─────────────────────────────────────────────────────────────────────────────
# Fold-cache hash columns reach the parquet natively
# ─────────────────────────────────────────────────────────────────────────────


class TestStructureHashColumnsInParquet:
    """The pipeline must EMIT the hash columns, not need them patched in.

    ``scripts/backfill/backfill_structure_hashes.py`` splices these columns into
    runs that predate ``StructureModule`` emitting them. That backfill is only
    deletable if a normal run produces the columns itself, so this test walks the
    real serialization path — ``AnnotationPipeline`` stores
    ``StructureModule.annotate_site`` output in
    ``site.isoform_annotations["structure"]``, and ``_flatten_annotations`` turns
    those keys into ``isoform_structure_<key>`` columns.
    """

    @staticmethod
    def _gene() -> Gene:
        iso = "MVLSPADKTNVK"
        can = "MVLSPADKTNVKAAWGKVGAHAGEYG"
        site = TranslationInitiationSite(
            tis_id="chr1:100:+:ATG:ENST_TEST.1",
            gene_name="GENE",
            transcript_id="ENST_TEST.1",
            chrom="chr1",
            position=100,
            strand="+",
            start_codon="ATG",
            orf_type=ORFType.EXTENDED,
            aa_len=len(iso),
            canonical_protein=can,
            isoform_protein=iso,
            diff_region=DifferentialRegion(sequence="X"),
            expression={"HeLa": CellLineExpression(raw_count=1, cpm=1.0, p_value=1.0)},
        )
        return Gene(
            gene_name="GENE",
            gene_id="ENSG_TEST",
            canonical_transcript_id="ENST_TEST.1",
            canonical_protein=can,
            tis_sites=[site],
        )

    def test_hash_columns_emitted_by_a_normal_run(self, tmp_path) -> None:
        from swissisoform.config import PipelineConfig
        from swissisoform.pipeline import AnnotationPipeline
        from swissisoform.structure.fold import protein_hash
        from swissisoform.structure.module import StructureModule

        gene = self._gene()
        # Empty cache dir: the hashes must still be emitted (they come from the
        # sequences), which is exactly the "exists but never folded" case.
        module = StructureModule(PipelineConfig(), cache_dir=tmp_path, backend="esmfold2")
        AnnotationPipeline(site_modules=[module]).run([gene])
        df = paired_tis_dataframe([gene])

        for c in ("isoform_structure_canonical_hash", "isoform_structure_isoform_hash"):
            assert c in df.columns, f"pipeline did not emit {c}"
        row = df.iloc[0]
        assert row["isoform_structure_canonical_hash"] == protein_hash(gene.canonical_protein)
        assert row["isoform_structure_isoform_hash"] == protein_hash(
            gene.tis_sites[0].isoform_protein
        )
        # And they survive a parquet round-trip, since that is how the LLM pass
        # reads them (via build_gene_record's _raw mirror).
        path = tmp_path / "paired.parquet"
        df.to_parquet(path, index=False)
        back = pd.read_parquet(path)
        assert back["isoform_structure_isoform_hash"].iloc[0] == protein_hash(
            gene.tis_sites[0].isoform_protein
        )


class TestFlatFrame:
    """Profilers read runs flattened; the clinical summaries are maps since b828ec4."""

    @staticmethod
    def _table() -> pa.Table:
        from swissisoform.io.parquet import CLINICAL_SUMMARY_TYPE

        rows = [
            {"total_variants": 3, "by_source": {"gnomAD": 2, "ClinVar": 1},
             "by_consequence": {"missense_variant": 3}, "pathogenic_count": 1},
            {"total_variants": 1, "by_source": {"COSMIC": 1},
             "by_consequence": {}, "pathogenic_count": 0},
            None,
        ]
        return pa.table({
            "tis_id": ["a", "b", "c"],
            "canonical_clinical_summary": pa.array(
                [None if r is None else {**r, "by_source": list(r["by_source"].items()),
                 "by_consequence": list(r["by_consequence"].items())} for r in rows],
                type=CLINICAL_SUMMARY_TYPE,
            ),
        })

    def test_map_keys_become_dotted_columns(self, tmp_path):
        """A key a present count map lacks is 0; only a missing summary is null."""
        import pyarrow.parquet as pq

        from swissisoform.io.parquet import flat_files

        path = tmp_path / "all_paired.parquet"
        pq.write_table(self._table(), path)
        df = flat_files([path])[0].fillna(-1)
        assert list(df["canonical_clinical_summary.by_source.gnomAD"]) == [2, 0, -1]
        assert list(df["canonical_clinical_summary.by_source.COSMIC"]) == [0, 1, -1]
        # An empty map is present: no missense variants is a 0, not unknown.
        assert list(df["canonical_clinical_summary.by_consequence.missense_variant"]) == [3, 0, -1]
        # Struct leaves still flatten, and the map column itself is gone.
        assert list(df["canonical_clinical_summary.total_variants"]) == [3, 1, -1]
        assert "canonical_clinical_summary.by_source" not in df.columns

    def test_a_key_one_file_never_saw_is_still_zero_there(self, tmp_path):
        """read_flat expands over every file at once, not per file."""
        import pyarrow.parquet as pq

        from swissisoform.setup.distributions import read_flat

        table = self._table()
        a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
        pq.write_table(table.slice(0, 1), a)  # holds gnomAD/ClinVar, no COSMIC
        pq.write_table(table.slice(1, 1), b)  # holds COSMIC only
        df = read_flat([a, b])
        assert list(df["canonical_clinical_summary.by_source.COSMIC"]) == [0, 1]
        assert list(df["canonical_clinical_summary.by_source.gnomAD"]) == [2, 0]

    def test_distributions_read_flat_sees_the_map_keys(self, tmp_path):
        import pyarrow.parquet as pq

        from swissisoform.setup.distributions import read_flat

        path = tmp_path / "all_paired.parquet"
        pq.write_table(self._table(), path)
        df = read_flat([path])
        assert "canonical_clinical_summary.by_consequence.missense_variant" in df.columns

    def test_resolve_walks_the_same_name_into_the_runtime_frame(self):
        """In memory a map is a dict; read back from Parquet, a list of pairs."""
        from swissisoform import metrics

        metric = "canonical_clinical_summary.by_source.gnomAD"
        runtime = pd.DataFrame({"canonical_clinical_summary": [
            {"by_source": {"gnomAD": 2}}, {"by_source": [("gnomAD", 5)]}, None, {"by_source": {}},
        ]})
        # A present map without the key counts 0; a missing summary is not evaluable.
        values = metrics.resolve(metric, runtime)
        assert values.tolist()[:2] == [2.0, 5.0]
        assert values.iloc[3] == 0
        assert pd.isna(values.iloc[2])

    def test_resolvable_needs_a_real_leaf_not_just_its_column(self):
        from swissisoform import metrics
        from swissisoform.io.parquet import schema_paths

        paths = schema_paths(self._table().schema)
        assert metrics.resolvable("canonical_clinical_summary.by_source.gnomAD", paths)
        assert metrics.resolvable("canonical_clinical_summary.total_variants", paths)
        # A typo'd struct leaf used to pass because its first segment is a column.
        assert not metrics.resolvable("canonical_clinical_summary.total_variant", paths)
        assert not metrics.resolvable("isoform_clinical_summary.by_source.gnomAD", paths)

    def test_abs_and_ratio_guard_walk_a_nested_path(self):
        """resolvable says yes to them, so resolve must produce them (review finding 1)."""
        from swissisoform import metrics

        runtime = pd.DataFrame({"s": [{"v": -2.0, "x_ratio": 3.0, "x_shared": 0.0},
                                      {"v": 4.0, "x_ratio": 2.0, "x_shared": 1.0}]})
        assert metrics.resolvable("abs:s.v", {"s", "s.v"})
        assert metrics.resolve("abs:s.v", runtime).tolist() == [2.0, 4.0]
        # The ratio over a zero shared value is not evaluable, as on a flat frame.
        ratio = metrics.resolve("s.x_ratio", runtime)
        assert pd.isna(ratio.iloc[0]) and ratio.iloc[1] == 2.0
        assert not metrics.resolvable("abs:s.nope", {"s", "s.v"})

    def test_a_map_key_with_a_dot_resolves_at_runtime(self):
        from swissisoform import metrics

        runtime = pd.DataFrame({"canonical_clinical_summary": [{"by_source": {"gnomAD.v4": 7}}]})
        metric = "canonical_clinical_summary.by_source.gnomAD.v4"
        assert metrics.resolve(metric, runtime).tolist() == [7.0]

    def test_mapping_of_takes_only_pairs_and_never_a_scalar(self):
        import numpy as np

        from swissisoform.io.parquet import mapping_of

        assert mapping_of([("a", 1)]) == {"a": 1}
        rows = np.empty(1, dtype=object)
        rows[0] = ("a", 1)
        assert mapping_of(rows) == {"a": 1}  # an object ndarray of pairs, as pandas may hand back
        assert mapping_of(np.float64(1.5)) is None
        assert mapping_of([[1, 2], [3, 4]]) is None
        assert mapping_of([]) == {}
