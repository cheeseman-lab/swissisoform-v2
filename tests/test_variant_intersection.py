"""Tests for VariantIntersectionModule."""

from __future__ import annotations

from swissisoform.models import DifferentialRegion, ORFType, TranslationInitiationSite
from swissisoform.modules.variant_intersection import VariantIntersectionModule


def _site(
    orf_exons: list[tuple[int, int]] | None = None,
    canonical_orf_exons: list[tuple[int, int]] | None = None,
    hits: list[dict] | None = None,
    strand: str = "+",
) -> TranslationInitiationSite:
    site = TranslationInitiationSite(
        tis_id="chr1:1000:+:ATG",
        gene_name="TEST",
        transcript_id="ENST_TEST",
        chrom="chr1",
        position=1000,
        strand=strand,
        start_codon="ATG",
        orf_type=ORFType.EXTENDED,
        canonical_protein="MAAA",
        isoform_protein="MXXMAAA",
    )
    site.orf_exons = orf_exons or []
    site.canonical_orf_exons = canonical_orf_exons or []
    site.isoform_annotations["clinical"] = {"hits": hits or [], "summary": {}}
    return site


def _hit(pos: int, *, sig: str | None = None, source: str = "gnomAD") -> dict:
    return {
        "source": source,
        "variant_id": f"x{pos}",
        "chrom": "chr1",
        "genomic_pos": pos,
        "ref": "A",
        "alt": "G",
        "consequence": "missense_variant",
        "protein_pos": 0,
        "hgvsp": None,
        "allele_frequency": None,
        "clinical_significance": sig,
        "metadata": {},
    }


class TestBasicIntersection:
    def test_extension_hit_in_unique_region(self):
        # isoform = [900,930) + [1000,1030); canonical = [1000,1030) → unique=[900,930)
        mod = VariantIntersectionModule()
        site = _site(
            orf_exons=[(900, 930), (1000, 1030)],
            canonical_orf_exons=[(1000, 1030)],
            hits=[_hit(910), _hit(1010)],
        )
        out = mod.annotate_site(site)

        assert out["n_total"] == 2
        assert out["n_in_unique_region"] == 1
        assert out["n_in_shared_region"] == 1
        assert out["hits"][0]["in_isoform_unique"] is True
        assert out["hits"][0]["in_isoform_shared"] is False
        assert out["hits"][1]["in_isoform_unique"] is False
        assert out["hits"][1]["in_isoform_shared"] is True
        assert out["summary"]["status"] == "ok"

    def test_hit_outside_isoform_is_dropped(self):
        """Variants outside both coding regions are dropped (n_dropped_outside_coding++)."""
        mod = VariantIntersectionModule()
        site = _site(
            orf_exons=[(1000, 1030)],
            canonical_orf_exons=[(1000, 1030)],
            hits=[_hit(2000)],
        )
        out = mod.annotate_site(site)
        assert out["n_total"] == 0
        assert out["n_in_unique_region"] == 0
        assert out["n_in_shared_region"] == 0
        assert out["n_dropped_outside_coding"] == 1
        assert out["hits"] == []

    def test_pathogenic_tallied_in_unique(self):
        mod = VariantIntersectionModule()
        site = _site(
            orf_exons=[(900, 930), (1000, 1030)],
            canonical_orf_exons=[(1000, 1030)],
            hits=[
                _hit(910, sig="Pathogenic"),
                _hit(920, sig="Benign"),
                _hit(1010, sig="Likely_pathogenic"),
            ],
        )
        out = mod.annotate_site(site)
        assert out["n_pathogenic_in_unique_region"] == 1
        assert out["n_pathogenic_in_shared_region"] == 1

    def test_conflicting_and_uncertain_not_tallied_as_pathogenic(self):
        """'Conflicting classifications of pathogenicity' contains 'pathogenic'."""
        mod = VariantIntersectionModule()
        site = _site(
            orf_exons=[(900, 930), (1000, 1030)],
            canonical_orf_exons=[(1000, 1030)],
            hits=[
                _hit(910, sig="Conflicting classifications of pathogenicity"),
                _hit(915, sig="Pathogenic/Likely pathogenic"),
                _hit(920, sig="Uncertain significance"),
                _hit(1010, sig="Conflicting classifications of pathogenicity"),
                _hit(1020, sig="Likely benign"),
            ],
        )
        out = mod.annotate_site(site)
        assert out["n_pathogenic_in_unique_region"] == 1
        assert out["n_pathogenic_in_shared_region"] == 0


class TestSeparateOrf:
    """A separate ORF shares no frame with the canonical, so it has no shared region."""

    def test_internal_oof_variants_are_all_unique(self):
        # Out-of-frame ORF [1010,1020) sits inside the canonical CDS [1000,1030).
        mod = VariantIntersectionModule()
        site = _site(
            orf_exons=[(1010, 1020)],
            canonical_orf_exons=[(1000, 1030)],
            hits=[_hit(1012, sig="Pathogenic"), _hit(1015), _hit(1025)],
        )
        site.orf_type = ORFType.INTERNAL_OUT_OF_FRAME
        site.isoform_protein = "MXX"
        site.diff_region = DifferentialRegion(isoform_start=0, isoform_end=3, sequence="MXX")
        out = mod.annotate_site(site)

        # The canonical-only variant at 1025 is not this isoform's; the two inside
        # the ORF are unique, even though the canonical CDS covers them too.
        assert out["n_total"] == 2
        assert out["n_dropped_outside_coding"] == 1
        assert out["n_in_unique_region"] == 2
        assert out["n_in_shared_region"] == 0
        assert out["n_pathogenic_in_unique_region"] == 1
        assert out["shared_region_nt"] == 0
        assert out["unique_region_nt"] == 10
        assert all(h["in_isoform_unique"] and not h["in_isoform_shared"] for h in out["hits"])

    def test_uoorf_matched_as_extension_keeps_its_shared_region(self):
        mod = VariantIntersectionModule()
        site = _site(
            orf_exons=[(900, 930), (1000, 1030)],
            canonical_orf_exons=[(1000, 1030)],
            hits=[_hit(910), _hit(1010)],
        )
        site.orf_type = ORFType.UOORF
        site.diff_region = DifferentialRegion(isoform_start=0, isoform_end=3, sequence="MXX")
        out = mod.annotate_site(site)
        assert out["n_in_unique_region"] == 1
        assert out["n_in_shared_region"] == 1


class TestMissingInputs:
    def test_no_skeleton(self):
        mod = VariantIntersectionModule()
        site = _site(orf_exons=[], hits=[_hit(910)])
        out = mod.annotate_site(site)
        assert out["summary"]["status"] == "no_skeleton"
        assert out["hits"][0]["in_isoform"] is None
        assert out["n_in_unique_region"] is None

    def test_hit_without_genomic_pos(self):
        mod = VariantIntersectionModule()
        hit = _hit(910)
        hit.pop("genomic_pos")
        site = _site(
            orf_exons=[(900, 930)],
            canonical_orf_exons=[],
            hits=[hit],
        )
        out = mod.annotate_site(site)
        assert out["n_total"] == 1
        assert out["summary"]["n_scored"] == 0
        assert out["summary"]["n_unscored"] == 1
        assert out["hits"][0]["in_isoform_unique"] is None

    def test_no_clinical_data(self):
        mod = VariantIntersectionModule()
        site = _site(orf_exons=[(900, 930)], canonical_orf_exons=[])
        site.isoform_annotations.pop("clinical", None)
        out = mod.annotate_site(site)
        assert out["n_total"] == 0
        assert out["summary"]["status"] == "ok"


class TestClinicalHitsUntouched:
    def test_clinical_hits_stay_as_fetched(self):
        """The tags and frame fields go on variant_intersection's copies only."""
        hit = _hit(910)
        before = dict(hit)
        site = _site(orf_exons=[(900, 930)], canonical_orf_exons=[], hits=[hit])
        out = VariantIntersectionModule().annotate_site(site)
        assert out["hits"][0]["in_isoform_unique"] is True
        assert site.isoform_annotations["clinical"]["hits"] == [before]


class TestRegionDensityRatios:
    """New contract — region nt lengths + per-nt density ratios."""

    def test_region_nt_lengths(self):
        # unique=[900,930) → 30 nt; shared=[1000,1030) → 30 nt
        mod = VariantIntersectionModule()
        site = _site(
            orf_exons=[(900, 930), (1000, 1030)],
            canonical_orf_exons=[(1000, 1030)],
            hits=[_hit(910)],
        )
        out = mod.annotate_site(site)
        assert out["unique_region_nt"] == 30
        assert out["shared_region_nt"] == 30

    def test_gnomad_depletion_ratio(self):
        # gnomAD: unique has 1 in 30 nt, shared has 2 in 30 nt → ratio = 0.5
        mod = VariantIntersectionModule()
        site = _site(
            orf_exons=[(900, 930), (1000, 1030)],
            canonical_orf_exons=[(1000, 1030)],
            hits=[
                _hit(910, source="gnomAD"),
                _hit(1010, source="gnomAD"),
                _hit(1015, source="gnomAD"),
            ],
        )
        out = mod.annotate_site(site)
        assert out["gnomad_depletion_ratio"] == 0.5

    def test_disease_enrichment_ratio(self):
        # disease (clinvar): unique 2 in 30 nt, shared 1 in 30 nt → ratio = 2.0
        mod = VariantIntersectionModule()
        site = _site(
            orf_exons=[(900, 930), (1000, 1030)],
            canonical_orf_exons=[(1000, 1030)],
            hits=[
                _hit(910, source="clinvar"),
                _hit(915, source="clinvar"),
                _hit(1010, source="clinvar"),
            ],
        )
        out = mod.annotate_site(site)
        assert out["disease_enrichment_ratio"] == 2.0

    def test_ratio_none_when_shared_density_zero(self):
        # gnomAD only in unique; shared region exists but has 0 gnomAD → None
        mod = VariantIntersectionModule()
        site = _site(
            orf_exons=[(900, 930), (1000, 1030)],
            canonical_orf_exons=[(1000, 1030)],
            hits=[_hit(910, source="gnomAD")],
        )
        out = mod.annotate_site(site)
        assert out["gnomad_depletion_ratio"] is None


class TestMetadata:
    def test_module_name(self):
        assert VariantIntersectionModule.MODULE_NAME == "variant_intersection"

    def test_scope(self):
        assert VariantIntersectionModule.SCOPE == "C"

    def test_output_columns(self):
        cols = VariantIntersectionModule.OUTPUT_COLUMNS
        assert "variant_intersection_n_in_unique_region" in cols
        assert "variant_intersection_n_pathogenic_in_unique_region" in cols
        assert "variant_intersection_summary" in cols

    def test_new_region_density_columns(self):
        cols = VariantIntersectionModule.OUTPUT_COLUMNS
        assert "variant_intersection_unique_region_nt" in cols
        assert "variant_intersection_shared_region_nt" in cols
        assert "variant_intersection_gnomad_depletion_ratio" in cols
        assert "variant_intersection_disease_enrichment_ratio" in cols


class TestSourceSeparation:
    """§3 — disease (ClinVar+COSMIC) vs tolerance (gnomAD) counts per region."""

    def test_disease_vs_gnomad_counts(self):
        mod = VariantIntersectionModule()
        site = _site(
            orf_exons=[(900, 930), (1000, 1030)],
            canonical_orf_exons=[(1000, 1030)],
            hits=[
                _hit(910, source="clinvar"),  # unique, disease
                _hit(915, source="cosmic"),  # unique, disease
                _hit(920, source="gnomAD"),  # unique, tolerance
                _hit(1010, source="gnomAD"),  # shared, tolerance
                _hit(1015, source="clinvar"),  # shared, disease
            ],
        )
        out = mod.annotate_site(site)
        assert out["n_disease_in_unique_region"] == 2
        assert out["n_gnomad_in_unique_region"] == 1
        assert out["n_disease_in_shared_region"] == 1
        assert out["n_gnomad_in_shared_region"] == 1


def test_every_split_agrees_on_a_separate_orf():
    """The parquet writer and the variant module take one split (#44 review, finding 7).

    The writer used to report the overlap with canonical CDS as a shared region
    while this module reported none, so one isoform carried two splits.
    """
    from swissisoform.io.parquet import _genomic_unique_shared
    from swissisoform.models import is_separate_orf

    site = _site(orf_exons=[(1010, 1020)], canonical_orf_exons=[(1000, 1030)])
    site.orf_type = ORFType.INTERNAL_OUT_OF_FRAME
    site.isoform_protein = "MXX"
    site.diff_region = DifferentialRegion(isoform_start=0, isoform_end=3, sequence="MXX")

    assert is_separate_orf(site)
    unique, shared = _genomic_unique_shared(site)
    assert (unique, shared) == ([(1010, 1020)], [])
    out = VariantIntersectionModule().annotate_site(site)
    assert out["unique_region_nt"] == 10 and out["shared_region_nt"] == 0


def test_a_separate_orf_without_a_canonical_skeleton_is_still_all_unique():
    """No canonical skeleton is no reason to give a separate ORF an empty split."""
    from swissisoform.io.parquet import _genomic_unique_shared
    from swissisoform.models import region_split

    site = _site(orf_exons=[(1010, 1020)], canonical_orf_exons=None)
    site.orf_type = ORFType.INTERNAL_OUT_OF_FRAME
    site.isoform_protein = "MXX"
    site.diff_region = DifferentialRegion(isoform_start=0, isoform_end=3, sequence="MXX")

    assert _genomic_unique_shared(site) == region_split(site) == ([(1010, 1020)], [])
    assert VariantIntersectionModule().annotate_site(site)["unique_region_nt"] == 10


class TestUpstreamOfTheStart:
    """Issue #34: 5'UTR variants are kept and classified, not dropped.

    One plus-strand transcript, exons [100,140) + [200,260) (mRNA 0-39, 40-99). An
    extension starts at mRNA 15 (genomic 115), the canonical at mRNA 45 (genomic
    205), so the extension's unique region is [115,140) + [200,205).
    """

    EXONS = [(100, 140), (200, 260)]

    def _mrna(self) -> str:
        seq = ["C"] * 100
        for i, b in ((3, "ACG"), (15, "ATG"), (42, "A"), (45, "ATG")):
            seq[i : i + len(b)] = b
        return "".join(seq)

    def _validator(self):
        from swissisoform.variantclass import position_map

        plus = ["N"] * 300
        mrna = iter(self._mrna())
        for s, e in self.EXONS:
            for g in range(s, e):
                plus[g] = next(mrna)
        genome = "".join(plus)

        class _Validator:
            def validate_variants_against_orf(self, hits, **kw):
                return hits

            def build_position_map_from_orf(self, exons, strand, orf_key=None):
                return position_map(exons, strand)

            def build_coding_sequence_from_orf(self, exons, strand, chrom, orf_key=None):
                return "".join(genome[s:e] for s, e in exons)

        return _Validator()

    def _site(self, hits):
        from swissisoform.models import TranscriptCoordinates

        site = _site(
            orf_exons=[(115, 140), (200, 259)],
            canonical_orf_exons=[(205, 259)],
            hits=hits,
        )
        site.position = 115
        skeletons = {
            "ENST_TEST": TranscriptCoordinates(
                transcript_id="ENST_TEST", chrom="chr1", strand="+", exons=self.EXONS
            )
        }
        return site, skeletons

    @staticmethod
    def _var(pos: int, ref: str, alt: str) -> dict:
        return dict(
            _hit(pos),
            ref=ref,
            alt=alt,
            consequence="intronic",
            isoform_consequence="intronic",
            protein_pos=None,
        )

    def test_utr_variants_kept_and_classified(self):
        from swissisoform.variantclass import UTR5_START_GAIN, UTR5_VARIANT

        hits = [
            self._var(105, "C", "T"),  # mRNA 4: ACG -> ATG at 3, in frame with 15
            self._var(111, "C", "G"),  # mRNA 10: an ordinary 5'UTR change
            self._var(150, "C", "G"),  # intronic
            self._var(203, "A", "C"),  # mRNA 42: the canonical's -3, in the extension
            self._var(50, "C", "G"),  # beyond the transcript
        ]
        site, skeletons = self._site(hits)
        out = VariantIntersectionModule(self._validator(), skeletons).annotate_site(site)

        assert out["n_dropped_outside_coding"] == 2
        assert out["n_total"] == 3
        assert out["n_in_5utr"] == 2
        assert out["n_start_gain_extension"] == 1
        assert out["n_start_gain_uorf"] == 0
        assert out["n_canonical_kozak_change"] == 1
        assert out["n_kozak_change"] == 0
        assert out["n_uorf_reaches_main"] is None  # not a uORF

        by_pos = {h["genomic_pos"]: h for h in out["hits"]}
        gain = by_pos[105]
        assert gain["in_5utr"] is True and gain["consequence"] == UTR5_START_GAIN
        assert gain["start_gains"] == [
            {"frame": 0, "outcome": "extension", "distance": 12, "relative_to": "orf"}
        ]
        assert gain["isoform_consequence"] == UTR5_START_GAIN
        assert by_pos[111]["consequence"] == UTR5_VARIANT and by_pos[111]["start_gains"] == []
        assert by_pos[111]["isoform_consequence"] == UTR5_VARIANT
        kozak = by_pos[203]
        assert kozak["in_5utr"] is False and kozak["in_isoform_unique"] is True
        assert kozak["canonical_kozak_effect"]["effect"] == "weakened"
        assert kozak["canonical_kozak_effect"]["minus3"] == ["A", "C"]

    def test_utr_hit_keeps_an_orf_frame_call(self):
        from swissisoform.variantclass import UTR5_VARIANT

        hit = self._var(111, "C", "G")
        hit["isoform_consequence"] = "start_lost"  # e.g. a deletion running into the start
        site, skeletons = self._site([hit])
        out = VariantIntersectionModule(self._validator(), skeletons).annotate_site(site)
        (h,) = out["hits"]
        assert h["in_5utr"] is True
        assert h["isoform_consequence"] == "start_lost" and h["consequence"] == UTR5_VARIANT

    def test_utr_variants_do_not_reach_the_region_counts(self):
        hits = [self._var(105, "C", "T"), self._var(111, "C", "G")]
        site, skeletons = self._site(hits)
        out = VariantIntersectionModule(self._validator(), skeletons).annotate_site(site)
        assert out["n_in_unique_region"] == 0 and out["n_in_shared_region"] == 0

    def test_without_a_skeleton_utr_variants_are_dropped_and_counts_none(self):
        hits = [self._var(105, "C", "T")]
        site, _ = self._site(hits)
        out = VariantIntersectionModule(self._validator()).annotate_site(site)
        assert out["n_dropped_outside_coding"] == 1
        assert out["n_in_5utr"] is None and out["n_start_gain_extension"] is None
