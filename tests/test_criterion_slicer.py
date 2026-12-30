"""Tests for slice_criterion — the per-criterion LLM/UI input builder."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from swissisoform.site import evidence as ber


def test_criteria_dict_has_exactly_16_entries() -> None:
    # 13 flat criteria + S2 biophysics + S3 SAE + P3 secondary structure.
    assert len(ber.CRITERIA) == 16
    # 6 E and 10 F (S2/S3/P3 are functional-axis)
    e_count = sum(1 for c in ber.CRITERIA.values() if c["axis"] == "E")
    f_count = sum(1 for c in ber.CRITERIA.values() if c["axis"] == "F")
    assert e_count == 6
    assert f_count == 10


def test_criterion_ids_match_scoring_module() -> None:
    """The 16 criterion ids must match what src/swissisoform/modules/scoring.py emits."""
    expected = {
        "C1_primate_conservation",
        "C2_mammalian_conservation",
        "C3_phylop_coding_selection",
        "D1_multi_cell_line",
        "D2_initiation_efficiency",
        "D3_mass_spec",
        "P1_structured_extension",
        "P3_secondary_structure",
        "L1_localization_change",
        "S1_domain_change",
        "L2_targeting_change",
        "M1_pathogenic_variant_enrichment",
        "M2_clinical_variant_overlap",
        "P2_shared_structural_change",
        "S2_biophysics",
        "S3_sae",
    }
    assert set(ber.CRITERIA) == expected


def test_unknown_criterion_raises_key_error() -> None:
    with pytest.raises(KeyError):
        ber.slice_criterion({}, "bogus_criterion")


def test_slice_carries_criterion_metadata() -> None:
    sl = ber.slice_criterion({"tis_id": "x"}, "C1_primate_conservation")
    assert sl["criterion_id"] == "C1_primate_conservation"
    assert sl["axis"] == "E"
    assert sl["label"] == "Primate conservation"
    assert "frame" in sl["interpretation_hint"].lower()


def test_slice_includes_isoform_identity() -> None:
    sl = ber.slice_criterion(
        {
            "tis_id": "T1",
            "gene": {"name": "G1"},
            "orf_type": "truncated",
            "diff_space": "canonical",
        },
        "C1_primate_conservation",
    )
    assert sl["isoform"]["tis_id"] == "T1"
    assert sl["isoform"]["gene_name"] == "G1"
    assert sl["isoform"]["orf_type"] == "truncated"


def test_slice_extracts_value_and_reason_from_scoring() -> None:
    sl = ber.slice_criterion(
        {
            "tis_id": "x",
            "scoring": {
                "criteria": {
                    "C1_primate_conservation": {"value": True, "reason": "0.96 >= 0.30"},
                },
            },
        },
        "C1_primate_conservation",
    )
    assert sl["value"] is True
    assert sl["reason"] == "0.96 >= 0.30"


def test_slice_extracts_headline_from_raw() -> None:
    # C1 headline is a composed similarity string over mean_pident.
    sl = ber.slice_criterion(
        {
            "tis_id": "x",
            "_raw": {"isoform_conservation_frame_primate_mean_pident": 0.96},
        },
        "C1_primate_conservation",
    )
    assert sl["headline"] == "Unique region 96.0% similar across primates"


def test_d3_headline_counts_are_integers() -> None:
    # pandas reads an int struct field as float64 once any row holds a null, so the
    # summary arrives as 2.0 / 6.0; the headline must still say "2/6".
    summary = {"pepquery_run": True, "validated_peptides": 2.0, "unique_peptides": 6.0}
    sl = ber.slice_criterion(
        {"tis_id": "x", "_raw": {"isoform_massspec_summary": summary}}, "D3_mass_spec"
    )
    assert sl["headline"] == "2/6 isoform-unique peptides validated"


def test_slice_extracts_all_evidence_cols() -> None:
    raw = {
        "isoform_conservation_frame_primate_mean_pident": 0.96,
        "isoform_conservation_frame_primate_frac_intact": 0.88,
        "isoform_conservation_frame_primate_n_species_aligned": 25,
        "isoform_conservation_frame_primate_deepest_species": "Callithrix_jacchus",
        # Should not be picked up:
        "isoform_conservation_frame_mammalian_frac_intact": 0.05,
    }
    sl = ber.slice_criterion({"_raw": raw}, "C1_primate_conservation")
    assert sl["evidence"]["isoform_conservation_frame_primate_mean_pident"] == 0.96
    assert sl["evidence"]["isoform_conservation_frame_primate_frac_intact"] == 0.88
    assert sl["evidence"]["isoform_conservation_frame_primate_n_species_aligned"] == 25
    # Cross-criterion col not present:
    assert "isoform_conservation_frame_mammalian_frac_intact" not in sl["evidence"]


def test_real_trnt1_record_e1_e2_e3() -> None:
    """End-to-end: refresh TRNT1 record, slice C1/C2/C3, sanity-check values."""
    p = Path("data/output/cheeseman_13gene/llm_evidence/TRNT1.json")
    if not p.exists():
        pytest.skip("real TRNT1 record not present")
    rec = json.loads(p.read_text())
    iso = rec["isoforms"][0]
    iso_with_gene = {**iso, "gene": {"name": "TRNT1"}}

    e1 = ber.slice_criterion(iso_with_gene, "C1_primate_conservation")
    # C1's headline is a styled string now ("Unique region X% similar across primates").
    assert e1["headline"] is not None
    assert isinstance(e1["headline"], str) and e1["headline"]

    e3 = ber.slice_criterion(iso_with_gene, "C3_phylop_coding_selection")
    assert "isoform_conservation_phylop_unique_region_mean" in e3["evidence"]


def test_f5_extracts_variants_as_hits() -> None:
    """M1 has evidence_hits_col — must populate hits list; headline is the
    gnomAD depletion ratio (germline tolerance/constraint), not a damaging count.
    """
    iso = {
        "_raw": {
            "isoform_variant_intersection_hits": [
                {"variant_id": "V1", "clinical_significance": "Pathogenic"},
                {"variant_id": "V2"},
            ],
            "isoform_variant_intersection_gnomad_depletion_ratio": 0.5,
        },
    }
    sl = ber.slice_criterion(iso, "M1_pathogenic_variant_enrichment")
    assert len(sl["hits"]) == 2
    assert sl["headline"] == "gnomAD variants 2.00× less in unique region — constrained"


def test_expression_samples_catalog_and_external_panels() -> None:
    catalog = {f"expr_{s}_p_value": None for s in ber.CELL_LINES}
    assert ber.expression_samples(catalog) == list(ber.CELL_LINES)
    assert ber.expression_samples({}) == list(ber.CELL_LINES)  # no columns: default panel
    external = {
        "expr_HeLa_Async_p_value": 1e-6,
        "expr_HeLa_Shake_raw_count": None,
        "canonical_expr_RPE1_Async_initiation_efficiency": None,
        "gene_name": "X",
    }
    assert ber.expression_samples(external) == ["RPE1_Async", "HeLa_Async", "HeLa_Shake"]
    assert ber.CRITERIA_METRIC_LABELS["expr_HeLa_Shake_p_value"]["label"] == "HeLa Shake: p-value"


def test_d1_slice_follows_the_record_panel() -> None:
    # Two external samples; the TIS was called in one. The evidence lists those
    # samples' columns (not the six catalog lines) and the headline counts over them.
    raw = {
        "expr_HeLa_Async_p_value": 1e-6,
        "expr_HeLa_Async_raw_count": 16,
        "expr_HeLa_Shake_p_value": None,
        "expr_HeLa_Shake_raw_count": None,
    }
    sl = ber.slice_criterion({"tis_id": "x", "_raw": raw}, "D1_multi_cell_line")
    assert sl["headline"] == "detected in 1/2 samples"
    assert "expr_HeLa_Async_p_value" in sl["evidence"]
    assert not any(k.startswith("expr_K562") for k in sl["evidence"])


def test_d1_slice_unchanged_for_catalog_panel() -> None:
    raw = {f"expr_{s}_p_value": (1e-6 if s == "HeLa" else None) for s in ber.CELL_LINES}
    sl = ber.slice_criterion({"tis_id": "x", "_raw": raw}, "D1_multi_cell_line")
    assert sl["headline"] == f"detected in 1/{len(ber.CELL_LINES)} cell lines"
    assert list(sl["evidence"]) == ber.CRITERIA["D1_multi_cell_line"]["evidence_cols"]


def test_p2_blocks_are_labelled_against_the_active_cutoff() -> None:
    from swissisoform.config import ScoringConfig

    record = {
        "tis_id": "x",
        "_raw": {
            "isoform_structure_rmsd_shared_block": 2.6,
            "isoform_structure_shared_block_hits": [
                {"pos": 10, "end": 60, "n": 50, "rmsd": 2.6},
                {"pos": 70, "end": 115, "n": 46, "rmsd": 0.4},
            ],
        },
    }
    try:
        sl = ber.slice_criterion(record, "P2_shared_structural_change")
        assert [h["refolds"] for h in sl["hits"]] == [True, False]
        assert sl["refold_cutoff_angstrom"] == 2.0
        # A recalibrated cutoff relabels without touching the stored hits.
        ber.use_scoring_config(ScoringConfig(p2_rmsd_shared_min=3.0))
        sl = ber.slice_criterion(record, "P2_shared_structural_change")
        assert [h["refolds"] for h in sl["hits"]] == [False, False]
        assert "refolds" not in record["_raw"]["isoform_structure_shared_block_hits"][0]
    finally:
        ber.use_scoring_config(None)
