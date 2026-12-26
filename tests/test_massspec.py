"""Tests for the massspec annotation module."""

from __future__ import annotations

from swissisoform.assembly import install_initiator_met
from swissisoform.compare.massspec import MassSpecCompare
from swissisoform.contract import ORFType
from swissisoform.evidence.d3_mass_spec.massspec import (
    diagnostic_peptides,
    tryptic_digest,
)
from swissisoform.models import DifferentialRegion


class TestMassSpecCompare:
    """Tests for MassSpecCompare (mass spec's ORF logic, in compare)."""

    def test_tryptic_digest_simple(self, config):
        """Digest a protein with clear cleavage sites, verify expected peptides."""
        # MAAAAAALLLLLLLRBBBBBBBBR*
        # R at index 14 and R at index 23
        # 0-missed: MAAAAAALLLLLLR (0-15, 15 AA), BBBBBBBBBR (15-24, 9 AA) — wait,
        # need no K/R in internal fragments. Use only R as cleavage.
        # Protein with exactly two R cleavage sites and no K:
        protein = "MAAAAAALLLLLLLRBBBBBBBBR*"
        peptides = tryptic_digest(protein)
        pep_seqs = [p["peptide"] for p in peptides]
        # 0-missed cleavages:
        assert "MAAAAAALLLLLLLR" in pep_seqs  # pos 0-15, 15 AA
        assert "BBBBBBBBR" in pep_seqs  # pos 15-24, 9 AA
        # 1-missed cleavage:
        assert "MAAAAAALLLLLLLRBBBBBBBBR" in pep_seqs  # pos 0-24, 24 AA

    def test_tryptic_digest_kp_exception(self, config):
        """K followed by P should NOT be a cleavage site."""
        # MAAAAAAKPBBBBBBBR — K at index 7 followed by P, not a site.
        # R at index 16 is a site.
        # Only cleavage at R(16), so 0-missed: MAAAAAAKPBBBBBBBR (0-17, 17 AA)
        protein = "MAAAAAAKPBBBBBBBR"
        peptides = tryptic_digest(protein)
        pep_seqs = [p["peptide"] for p in peptides]
        # The whole protein should be one peptide (0-missed cleavage)
        assert "MAAAAAAKPBBBBBBBR" in pep_seqs
        # Should NOT have been split at the KP site
        assert "MAAAAAAK" not in pep_seqs

    def test_tryptic_digest_positions(self, config):
        """Verify pos and end fields match where peptide appears in sequence."""
        protein = "MAAAAAALLLLLLLRKKKKKKKR*"
        peptides = tryptic_digest(protein)
        seq = protein.rstrip("*").upper()
        for pep in peptides:
            assert seq[pep["pos"] : pep["end"]] == pep["peptide"]
            assert pep["length"] == pep["end"] - pep["pos"]

    def test_tryptic_digest_min_max_length(self, config):
        """Very short and very long peptides should be filtered out."""
        # Short peptides: MR (2 AA) at start, then a long stretch
        # R at index 1 → fragment "MR" (len 2, filtered), then rest
        protein = "MR" + "A" * 35 + "R"
        peptides = tryptic_digest(protein, missed_cleavages=0)
        for pep in peptides:
            assert pep["length"] >= 7
            assert pep["length"] <= 30
        # "MR" (len 2) should be filtered
        assert all(p["peptide"] != "MR" for p in peptides)
        # "A"*35 + "R" (len 36) should be filtered
        assert all(p["length"] <= 30 for p in peptides)

    def test_annotate_returns_hits_and_summary(self, config):
        """annotate should return dict with 'hits' and 'summary' keys."""
        module = MassSpecCompare()
        protein = "MAAAAAALLLLLLLRKKKKKKKR*"
        result = module.annotate(protein)
        assert "hits" in result
        assert "summary" in result
        assert isinstance(result["hits"], list)
        assert isinstance(result["summary"], dict)
        assert result["summary"]["total_peptides"] == len(result["hits"])
        assert result["summary"]["total_peptides"] > 0
        assert result["summary"]["min_peptide_length"] is not None
        assert result["summary"]["max_peptide_length"] is not None

    def test_unique_to_isoform(self, config):
        """Peptides not found in canonical digest should be flagged unique."""
        module = MassSpecCompare()
        # Isoform has an extra N-terminal region
        canonical = "MAAAAAALLLLLLLRKKKKKKKR*"
        isoform = "MXXXXXXLLLLLLLR" + canonical.rstrip("*") + "*"
        result = module.annotate(isoform, canonical_protein=canonical)
        unique_peps = [h for h in result["hits"] if h["unique_to_isoform"]]
        non_unique_peps = [h for h in result["hits"] if not h["unique_to_isoform"]]
        # There should be some unique peptides (from the MXXXXXXLLLLLLLR region)
        assert len(unique_peps) > 0
        # And some non-unique peptides (shared with canonical)
        assert len(non_unique_peps) > 0
        assert result["summary"]["unique_peptides"] == len(unique_peps)

    def test_unique_to_isoform_no_canonical(self, config):
        """Without canonical, unique_to_isoform is None (unknown) not False.

        Silently defaulting to False would hide the fact that the caller
        didn't provide a canonical, and would look identical to "peptide
        is in canonical".
        """
        module = MassSpecCompare()
        protein = "MAAAAAALLLLLLLRKKKKKKKR*"
        result = module.annotate(protein)
        for hit in result["hits"]:
            assert hit["unique_to_isoform"] is None
        # Summary should also reflect "unknown"
        assert result["summary"]["unique_peptides"] is None

    def test_validated_peptides(self, config):
        """Peptides in validated_peptides dict should be marked validated."""
        protein = "MAAAAAALLLLLLLRKKKKKKKR*"
        # First get the peptides to know what to validate
        probe_result = tryptic_digest(protein)
        first_pep = probe_result[0]["peptide"]

        validated = {"TESTGENE": {first_pep}}
        module = MassSpecCompare(validated_peptides=validated)
        # A canonical is required for the unique-scoped count: without one,
        # uniqueness is unknown and the summary reports None, not a number.
        result = module.annotate(protein, canonical_protein="MQQQQQR*", gene_name="TESTGENE")
        validated_hits = [h for h in result["hits"] if h["validated"]]
        assert len(validated_hits) >= 1
        assert result["summary"]["validated_peptides"] >= 1

    def test_validated_peptides_is_unknown_without_a_canonical(self, config):
        """Uniqueness unknown -> the unique-scoped count is None, never 0.

        Reporting 0 would read as "searched and found nothing unique" when the
        truth is that we cannot tell which peptides are unique at all.
        """
        protein = "MAAAAAALLLLLLLRKKKKKKKR*"
        first_pep = tryptic_digest(protein)[0]["peptide"]
        module = MassSpecCompare(validated_peptides={"TESTGENE": {first_pep}})
        result = module.annotate(protein, gene_name="TESTGENE")
        assert result["summary"]["pepquery_run"] is True
        assert result["summary"]["unique_peptides"] is None
        assert result["summary"]["validated_peptides"] is None

    def test_validated_non_unique_peptide_is_not_counted(self, config):
        """The headline numerator must equal D3's: unique AND validated.

        A validated peptide the canonical also produces is evidence the canonical
        exists, not the isoform, so counting it inflated the site headline above
        both the unique total and the score it summarises.
        """
        protein = "MAAAAAALLLLLLLRKKKKKKKR*"
        shared_pep = tryptic_digest(protein)[0]["peptide"]
        # Same peptide in the canonical digest -> not unique, but validated.
        module = MassSpecCompare(validated_peptides={"TESTGENE": {shared_pep}})
        result = module.annotate(protein, canonical_protein=protein, gene_name="TESTGENE")
        assert any(h["validated"] and h["unique_to_isoform"] is False for h in result["hits"])
        assert result["summary"]["validated_peptides"] == 0

    def test_empty_protein(self, config):
        """Empty string returns empty hits; unique/validated are None (unknown)
        when no canonical/gene was supplied.
        """
        module = MassSpecCompare()
        result = module.annotate("")
        assert result["hits"] == []
        assert result["summary"]["total_peptides"] == 0
        # No canonical given → uniqueness is unknown
        assert result["summary"]["unique_peptides"] is None
        # No gene given → validation is unknown
        assert result["summary"]["validated_peptides"] is None
        assert result["summary"]["min_peptide_length"] is None
        assert result["summary"]["max_peptide_length"] is None

    def test_empty_protein_with_canonical(self, config):
        """Empty isoform with a canonical supplied: unique_peptides is 0 (known).

        ``validated_peptides`` stays None because PepQuery2 has not been
        precomputed for this gene (the cache dict passed at init was
        empty).  Only an actual PepQuery2 precompute should make
        ``pepquery_run`` True.
        """
        module = MassSpecCompare()
        result = module.annotate("", canonical_protein="MKKKKK*", gene_name="GENE")
        assert result["hits"] == []
        assert result["summary"]["unique_peptides"] == 0
        assert result["summary"]["validated_peptides"] is None
        assert result["summary"]["pepquery_run"] is False

    def test_validated_peptides_marks_pepquery_run(self, config):
        """Providing a validated-peptides cache flips ``pepquery_run`` True."""
        protein = "MAAAAAALLLLLLLRKKKKKKKR*"
        first_pep = tryptic_digest(protein)[0]["peptide"]
        module = MassSpecCompare(validated_peptides={"TESTGENE": {first_pep}})
        result = module.annotate(protein, canonical_protein="MQQQQQR*", gene_name="TESTGENE")
        assert result["summary"]["pepquery_run"] is True
        assert result["summary"]["validated_peptides"] >= 1

    def test_per_psm_metrics_threaded(self, config):
        """New dict schema: per-PSM confidence reaches hits + summary roll-up."""
        protein = "MAAAAAALLLLLLLRKKKKKKKR*"
        first_pep = tryptic_digest(protein)[0]["peptide"]
        metrics = {"hyperscore": 55.0, "pvalue": 1e-4, "n_psms": 3, "reproduced": True}
        validated = {"TESTGENE": {first_pep: metrics}}
        module = MassSpecCompare(validated_peptides=validated)
        result = module.annotate(protein, gene_name="TESTGENE")
        hit = next(h for h in result["hits"] if h["peptide"] == first_pep)
        assert hit["pepquery_hyperscore"] == 55.0
        assert hit["pepquery_pvalue"] == 1e-4
        assert hit["pepquery_n_psms"] == 3
        assert result["summary"]["best_hyperscore"] == 55.0
        assert result["summary"]["min_pvalue"] == 1e-4
        assert result["summary"]["total_psms"] == 3

    def test_unreproduced_match_is_possible_not_validated(self, config):
        """A match short of the rule keeps its metrics but never counts as validated."""
        protein = "MAAAAAALLLLLLLRKKKKKKKR*"
        first_pep = tryptic_digest(protein)[0]["peptide"]
        metrics = {"hyperscore": 55.0, "pvalue": 1e-4, "n_psms": 1, "reproduced": False}
        module = MassSpecCompare(validated_peptides={"TESTGENE": {first_pep: metrics}})
        result = module.annotate(protein, canonical_protein="MCCCCCCCR", gene_name="TESTGENE")
        hit = next(h for h in result["hits"] if h["peptide"] == first_pep)
        assert hit["validated"] is False and hit["pepquery_n_psms"] == 1
        assert result["summary"]["validated_peptides"] == 0
        assert result["summary"]["possible_peptides"] == 1

    def test_legacy_set_schema_still_validates(self, config):
        """A legacy set-based cache still marks validation; PSM metrics are None."""
        protein = "MAAAAAALLLLLLLRKKKKKKKR*"
        first_pep = tryptic_digest(protein)[0]["peptide"]
        module = MassSpecCompare(validated_peptides={"TESTGENE": {first_pep}})
        result = module.annotate(protein, gene_name="TESTGENE")
        hit = next(h for h in result["hits"] if h["peptide"] == first_pep)
        assert hit["validated"] is True
        assert hit["pepquery_hyperscore"] is None
        assert result["summary"]["best_hyperscore"] is None

    def test_module_scope(self, config):
        """Module SCOPE should be 'C'."""
        module = MassSpecCompare()
        assert module.SCOPE == "C"

    def test_annotate_pure_function(self, config):
        """Two calls with same input should produce identical results."""
        module = MassSpecCompare()
        protein = "MAAAAAALLLLLLLRKKKKKKKR*"
        result1 = module.annotate(protein)
        result2 = module.annotate(protein)
        assert result1 == result2

    def test_pepquery_run_true_when_queried_but_zero_validated(self, config):
        """A gene whose peptides PepQuery queried but didn't validate must show
        ``pepquery_run=True, validated_peptides=0`` — not pepquery_run=False.

        Pre-fix, ``_regroup_by_gene`` skipped genes with no validated peptides,
        so MassSpecCompare couldn't tell "queried + no MS evidence" from "never
        queried" — and D3 returned None instead of False for TRNT1 / CDC34 /
        SRSF2.
        """
        from swissisoform.evidence.d3_mass_spec.massspec import _regroup_by_gene

        peptide_to_genes = {
            "PEPONE": {"GENE_A"},
            "PEPTWO": {"GENE_A", "GENE_B"},
            "PEPTHREE": {"GENE_C"},  # GENE_C queried but PepQuery doesn't validate it
        }
        # GENE_A and GENE_B get hits; GENE_C does not.
        validated = {
            "PEPONE": {"hyperscore": 30.0, "pvalue": 0.01, "n_psms": 1},
            "PEPTWO": {"hyperscore": 40.0, "pvalue": 0.001, "n_psms": 2},
        }
        out = _regroup_by_gene(validated, peptide_to_genes)
        assert set(out.keys()) == {"GENE_A", "GENE_B", "GENE_C"}, (
            "every queried gene must appear in the output, including ones with "
            "zero validated peptides"
        )
        assert out["GENE_C"] == {}, "queried-but-unvalidated gene has empty map"
        assert set(out["GENE_A"]) == {"PEPONE", "PEPTWO"}
        assert set(out["GENE_B"]) == {"PEPTWO"}

        # And downstream: MassSpecCompare on GENE_C now correctly reports
        # pepquery_run=True (it ran) + validated_peptides=0 (found nothing) —
        # distinct from None, which means it never ran. The canonical is supplied
        # because the count is unique-scoped: without one, uniqueness is unknown
        # and the answer is None for a third reason.
        module = MassSpecCompare(validated_peptides=out)
        result = module.annotate(
            "MAAAAAALLLLLLLRKKKKKKKR*", canonical_protein="MQQQQQR*", gene_name="GENE_C"
        )
        assert result["summary"]["pepquery_run"] is True
        assert result["summary"]["validated_peptides"] == 0


class TestInstallInitiatorMet:
    """Part 1 — the initiator-Met install at assembly time."""

    def test_near_cognate_start_gets_met(self):
        # CBX1 CTG isoform begins with L (Leu) — should become M.
        assert install_initiator_met("LGATPPGDPTRR") == "MGATPPGDPTRR"
        # GTG isoform begins with V (Val).
        assert install_initiator_met("VRDATAATR") == "MRDATAATR"

    def test_atg_start_is_noop(self):
        assert install_initiator_met("MSRAAAA") == "MSRAAAA"

    def test_trailing_stop_preserved(self):
        assert install_initiator_met("LGATPP*") == "MGATPP*"

    def test_empty_returns_empty(self):
        assert install_initiator_met("") == ""
        assert install_initiator_met("*") == "*"


class TestDiagnosticPeptides:
    """Part 3 — diagnostic-region digest scope + NME variants."""

    # A protein with the CBX1-extension shape: M start, NME-substrate 2nd
    # residue (G), and tryptic sites so we get several peptides.
    PROT = "MGATPPGDPTRRKAAAAAAAAKLLLLLLLLLK"

    def test_orf_type_none_is_full_digest_no_nme(self):
        from swissisoform.evidence.d3_mass_spec.massspec import tryptic_digest

        full = {p["peptide"] for p in tryptic_digest(self.PROT)}
        out = diagnostic_peptides(tryptic_digest(self.PROT), orf_type=None)
        assert {p["peptide"] for p in out} == full
        assert all(p["nme"] is False for p in out)

    def test_truncated_keeps_only_start_peptides(self):
        out = diagnostic_peptides(tryptic_digest(self.PROT), orf_type=ORFType.TRUNCATED)
        # Every kept peptide starts at the new initiator (pos 0) or is its
        # Met-excised twin (pos 1) — nothing downstream of the first cleavage.
        assert {p["pos"] for p in out} <= {0, 1}
        assert all(p["peptide"].startswith("M") or p["nme"] for p in out)

    def test_extended_keeps_extension_overlap_including_junction(self):
        # Extension = isoform[0:10]; the junction peptide MGATPPGDPTR (0–11)
        # overlaps it and must be kept; the downstream KAAAA… peptide must not.
        dr = DifferentialRegion(isoform_start=0, isoform_end=10)
        out = diagnostic_peptides(
            tryptic_digest(self.PROT), orf_type=ORFType.EXTENDED, diff_region=dr
        )
        kept = {p["peptide"] for p in out}
        assert any(p.startswith("MGATPP") for p in kept)  # junction-spanning
        assert all(p["pos"] < 10 and p["end"] > 0 for p in out if not p["nme"])

    def test_extended_without_diff_region_falls_back_to_full(self):
        full = {p["peptide"] for p in diagnostic_peptides(tryptic_digest(self.PROT), orf_type=None)}
        out = diagnostic_peptides(
            tryptic_digest(self.PROT), orf_type=ORFType.EXTENDED, diff_region=None
        )
        # Same peptide set as a full digest (NME variants aside).
        assert {p["peptide"] for p in out if not p["nme"]} == full

    def test_whole_isoform_is_full_digest(self):
        from swissisoform.evidence.d3_mass_spec.massspec import tryptic_digest

        full = {p["peptide"] for p in tryptic_digest(self.PROT)}
        out = diagnostic_peptides(tryptic_digest(self.PROT), orf_type=ORFType.UORF)
        # Whole-isoform ORFs keep the full digest (all unique by definition).
        assert full <= {p["peptide"] for p in out}

    def test_nme_variant_emitted_for_substrate_second_residue(self):
        out = diagnostic_peptides(tryptic_digest(self.PROT), orf_type=ORFType.TRUNCATED)
        nme = [p for p in out if p["nme"]]
        assert nme, "expected a Met-excised variant (residue 2 = G)"
        for p in nme:
            assert p["pos"] == 1
            assert not p["peptide"].startswith("M")
            # The excised twin is one residue shorter than its Met-retained form.
            assert p["length"] == p["end"] - p["pos"]

    def test_no_nme_when_second_residue_not_substrate(self):
        # Second residue K is not an NME substrate.
        prot = "MKAAAAAAAAR"
        out = diagnostic_peptides(tryptic_digest(prot), orf_type=ORFType.TRUNCATED)
        assert all(p["nme"] is False for p in out)

    def test_annotate_passes_orf_context(self, config):
        """annotate() scoped by orf_type matches the helper's isoform set."""
        module = MassSpecCompare()
        dr = DifferentialRegion(isoform_start=0, isoform_end=10)
        result = module.annotate(self.PROT, orf_type=ORFType.EXTENDED, diff_region=dr)
        expected = {
            p["peptide"]
            for p in diagnostic_peptides(
                tryptic_digest(self.PROT), orf_type=ORFType.EXTENDED, diff_region=dr
            )
        }
        assert {h["peptide"] for h in result["hits"]} == expected
        assert all("nme" in h for h in result["hits"])


def test_layer_digest_round_trips_with_evidence(tmp_path):
    """massspec/peptides holds each protein's tryptic_digest; psms keeps its own status."""
    from swissisoform.hashing import protein_hash
    from swissisoform.layers import LayerStore
    from swissisoform.layers.massspec import (
        read_digest,
        read_validated,
        write_peptides,
        write_psms,
    )

    prot = "MAAAAAALLLLLLLRKKKKKKKRGGGGGGGGK"
    digest = tryptic_digest(prot)
    found, missed = digest[0]["peptide"], digest[1]["peptide"]
    metrics = {"hyperscore": 30.0, "n_psms": 2, "pvalue": 1e-4, "reproduced": True}
    store = LayerStore(tmp_path)
    write_psms({found: metrics}, store, "collect")
    write_peptides(
        {protein_hash(prot): prot},
        {(found, "ds1"): metrics},
        store,
        "collect",
        searched={found, missed},
    )
    assert read_digest(store, protein_hash(prot)) == digest
    assert read_digest(store, "absent") is None
    assert read_validated(store, [found]) == {found: metrics}
    attrs = dict(
        zip(store.rows("massspec", "peptides")["name"], store.rows("massspec", "peptides")["attrs"])
    )
    assert attrs[found]["searched"] is True and attrs[found]["n_psms"] == 2
    assert attrs[missed]["searched"] is True and attrs[missed]["n_psms"] == 0
    assert all(a["searched"] is False for n, a in attrs.items() if n not in (found, missed))
    assert store.status("massspec", "psms", found) == "ok"


def test_compare_reads_the_same_with_a_layer_digest(tmp_path):
    """MassSpecCompare gives one dict whether the digest is inline or from the layer."""
    from swissisoform.hashing import protein_hash
    from swissisoform.layers import LayerStore
    from swissisoform.layers.massspec import read_digest, write_peptides

    iso, can = "MQQKAAAAAAALLLLLLLRKKKKKKKR", "MAAAAAALLLLLLLRKKKKKKKR"
    store = LayerStore(tmp_path)
    write_peptides({protein_hash(p): p for p in (iso, can)}, {}, store, "collect")
    from_layer = MassSpecCompare(digest=lambda p: read_digest(store, protein_hash(p)))
    dr = DifferentialRegion(isoform_start=0, isoform_end=4)
    kw = {
        "canonical_protein": can,
        "gene_name": "G",
        "orf_type": ORFType.EXTENDED,
        "diff_region": dr,
    }
    assert from_layer.annotate(iso, **kw) == MassSpecCompare().annotate(iso, **kw)
    assert from_layer.annotate(can, gene_name="G") == MassSpecCompare().annotate(can, gene_name="G")
