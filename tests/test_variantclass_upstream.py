"""Upstream effects (issue #34): start gain, Kozak −3/+4 and uORF stop changes.

Most cases build an mRNA by hand and edit it directly; ``apply_to_mrna`` is checked
separately on both strands, since it is the only place genomic coordinates enter.
"""

from __future__ import annotations

from swissisoform.coords import revcomp
from swissisoform.variantclass import (
    MrnaEdit,
    apply_to_mrna,
    kozak_change,
    orf_outcome,
    position_map,
    start_gains,
    uorf_stop_change,
)

MAIN = 30  # the main start's A, mRNA index


def _mrna(utr: dict[int, str] | None = None, *, m3: str = "C", p4: str = "G") -> str:
    """30 nt of C-only 5'UTR (no ATG, no stop), then ATG, a stop-free CDS and a stop."""
    seq = list("C" * MAIN)
    for i, b in (utr or {}).items():
        seq[i : i + len(b)] = b
    seq[MAIN - 3] = m3
    cds = "ATG" + p4 + "CC" + "GCC" * 8 + "TAA"
    return "".join(seq[:MAIN]) + cds


def _snv(mrna: str, i: int, alt: str) -> MrnaEdit:
    return MrnaEdit(mrna, i, 1, alt)


class TestStartGain:
    def test_in_frame_without_a_stop_is_an_extension(self):
        mrna = _mrna({12: "ACG"})
        (gain,) = start_gains(mrna, _snv(mrna, 13, "T"), MAIN)
        assert gain == {"frame": 0, "outcome": "extension", "distance": 18}

    def test_in_frame_with_a_stop_before_the_start_is_a_uorf(self):
        mrna = _mrna({12: "ACG", 21: "TAG"})
        (gain,) = start_gains(mrna, _snv(mrna, 13, "T"), MAIN)
        assert (gain["frame"], gain["outcome"]) == (0, "uorf")

    def test_out_of_frame_running_past_the_start_overlaps_it(self):
        mrna = _mrna({13: "ACG"})
        (gain,) = start_gains(mrna, _snv(mrna, 14, "T"), MAIN)
        assert (gain["frame"], gain["outcome"], gain["distance"]) == (2, "overlapping_uorf", 17)

    def test_out_of_frame_ending_before_the_start_is_a_uorf(self):
        mrna = _mrna({13: "ACG", 22: "TGA"})
        (gain,) = start_gains(mrna, _snv(mrna, 14, "T"), MAIN)
        assert (gain["frame"], gain["outcome"]) == (2, "uorf")

    def test_an_existing_atg_is_not_a_gain(self):
        mrna = _mrna({12: "ATG"})
        assert start_gains(mrna, _snv(mrna, 15, "A"), MAIN) == []

    def test_a_deletion_can_create_an_atg_and_moves_the_start(self):
        mrna = _mrna({11: "ACTG"})  # deleting the C joins A..TG
        (gain,) = start_gains(mrna, MrnaEdit(mrna, 12, 1, ""), MAIN)
        assert gain == {"frame": 0, "outcome": "extension", "distance": 18}

    def test_an_edit_reaching_the_start_codon_is_not_upstream(self):
        mrna = _mrna()
        assert start_gains(mrna, _snv(mrna, MAIN + 1, "C"), MAIN) == []


class TestKozak:
    def test_minus3_purine_lost_weakens(self):
        mrna = _mrna(m3="A")
        change = kozak_change(mrna, _snv(mrna, MAIN - 3, "C"), MAIN)
        assert change["minus3"] == ["A", "C"]
        assert change["plus4"] == ["G", "G"]
        assert change["effect"] == "weakened"
        assert change["ref_window"] == mrna[MAIN - 9 : MAIN + 4]
        assert change["alt_window"][6] == "C"

    def test_plus4_g_gained_strengthens(self):
        mrna = _mrna(p4="A")
        change = kozak_change(mrna, _snv(mrna, MAIN + 3, "G"), MAIN)
        assert change["plus4"] == ["A", "G"] and change["effect"] == "strengthened"

    def test_purine_to_purine_is_neutral(self):
        mrna = _mrna(m3="A")
        assert kozak_change(mrna, _snv(mrna, MAIN - 3, "G"), MAIN)["effect"] == "neutral"

    def test_other_positions_and_the_start_codon_are_not_kozak_calls(self):
        mrna = _mrna()
        assert kozak_change(mrna, _snv(mrna, MAIN - 2, "A"), MAIN) is None
        assert kozak_change(mrna, _snv(mrna, MAIN, "G"), MAIN) is None

    def test_an_indel_upstream_that_shifts_no_flank_is_not_a_change(self):
        mrna = _mrna(m3="A")
        assert kozak_change(mrna, MrnaEdit(mrna, 5, 0, "T"), MAIN) is None

    def test_a_deletion_that_pulls_a_new_base_into_minus3_is(self):
        mrna = _mrna({26: "T"}, m3="A")  # ...T A C C ATG
        change = kozak_change(mrna, MrnaEdit(mrna, 27, 1, ""), MAIN)
        assert change["minus3"] == ["A", "T"] and change["effect"] == "weakened"


class TestUorfStop:
    # A uORF at 3 in frame with the main start (30 - 3 = 27), its stop at 9.
    def _uorf(self) -> str:
        return _mrna({3: "ATG", 9: "TAA"})

    def test_the_reference_uorf_ends_before_the_main_start(self):
        assert orf_outcome(self._uorf(), 3, MAIN) == "ends_before_main"

    def test_stop_loss_in_frame_runs_into_the_main_orf(self):
        mrna = self._uorf()
        change = uorf_stop_change(mrna, _snv(mrna, 9, "C"), 3, MAIN)
        assert change == {"ref": "ends_before_main", "alt": "in_frame_with_main"}

    def test_frameshift_out_of_frame_overlaps_the_main_start(self):
        mrna = self._uorf()
        change = uorf_stop_change(mrna, MrnaEdit(mrna, 7, 1, ""), 3, MAIN)
        assert change == {"ref": "ends_before_main", "alt": "overlaps_main"}

    def test_stop_gain_releases_an_overlapping_uorf(self):
        mrna = _mrna({4: "ATG"})  # 30 - 4 = 26: out of frame, no stop before the start
        assert orf_outcome(mrna, 4, MAIN) == "overlaps_main"
        change = uorf_stop_change(mrna, MrnaEdit(mrna, 10, 3, "TAG"), 4, MAIN)
        assert change == {"ref": "overlaps_main", "alt": "ends_before_main"}

    def test_no_change_is_none(self):
        mrna = self._uorf()
        assert uorf_stop_change(mrna, _snv(mrna, 20, "G"), 3, MAIN) is None


class TestApplyToMrna:
    # Exons [100,110) and [200,210): 20 nt of mRNA, 0-based half-open plus-strand.
    EXONS = [(100, 110), (200, 210)]
    PLUS = {100: "ACGTACGTAC", 200: "GGCCTTAAGC"}

    def _tx(self, strand: str) -> tuple[dict[int, int], str]:
        plus = self.PLUS[100] + self.PLUS[200]
        return position_map(self.EXONS, strand), plus if strand == "+" else revcomp(plus)

    def test_plus_strand_snv(self):
        pos_map, mrna = self._tx("+")
        edit = apply_to_mrna(
            pos_map=pos_map, mrna=mrna, strand="+", genomic_pos=203, ref="C", alt="T"
        )
        assert edit.lo == 12 and edit.alt_mrna == mrna[:12] + "T" + mrna[13:]

    def test_minus_strand_snv_is_complemented(self):
        pos_map, mrna = self._tx("-")
        # Genomic 203 is plus "C"; on the minus strand it reads G at mRNA index 7.
        edit = apply_to_mrna(
            pos_map=pos_map, mrna=mrna, strand="-", genomic_pos=203, ref="C", alt="T"
        )
        assert edit.lo == 7 and mrna[7] == "G" and edit.alt_mrna[7] == "A"

    def test_minus_strand_insertion_lands_between_its_neighbours(self):
        pos_map, mrna = self._tx("-")
        # VCF POS 204 pads with plus "C" (genomic 204); the T goes between 204 and 205.
        edit = apply_to_mrna(
            pos_map=pos_map, mrna=mrna, strand="-", genomic_pos=204, ref="C", alt="CT"
        )
        assert (edit.lo, edit.ref_len, edit.alt) == (6, 0, "A")

    def test_changed_bases_off_the_exons_are_off_the_transcript(self):
        pos_map, mrna = self._tx("+")
        kw = dict(pos_map=pos_map, mrna=mrna, strand="+")
        assert apply_to_mrna(genomic_pos=150, ref="A", alt="G", **kw) is None
        assert apply_to_mrna(genomic_pos=110, ref="CA", alt="C", **kw) is None

    def test_a_ref_that_disagrees_is_a_mismatch(self):
        pos_map, mrna = self._tx("+")
        got = apply_to_mrna(
            pos_map=pos_map, mrna=mrna, strand="+", genomic_pos=203, ref="A", alt="T"
        )
        assert got == "reference_mismatch"
