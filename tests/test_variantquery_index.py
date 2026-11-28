"""Interval index and frame arithmetic on synthetic ORFs.

Synthetic so the membership convention and the minus-strand walk are pinned
without needing a pipeline run; the real-data assertions live in
``test_variantquery_fixture.py``.
"""

from __future__ import annotations

from dataclasses import replace

from swissisoform.variantquery.frame import (
    FRAME_CANONICAL,
    FRAME_ISOFORM,
    REGION_SHARED,
    REGION_UNIQUE,
    coding_offset,
    plotly_x,
    region_for,
    resolve_residue,
)
from swissisoform.variantquery.index import OrfIndex, OrfRecord

# Two exons, plus strand: coding offsets 0..29 then 30..59.
PLUS = OrfRecord(
    gene_name="PLUS",
    tis_id="chr1:101:+:ATG:T1",
    transcript_id="T1",
    chrom="chr1",
    strand="+",
    orf_exons=((100, 130), (200, 230)),
    canonical_orf_exons=((100, 130), (200, 230)),
    unique_intervals=((100, 130),),
    shared_intervals=((200, 230),),
    canonical_len=20,
    isoform_len=20,
    diff_space="isoform",
    orf_type="extended",
)

# Same coordinates, minus strand: mRNA order runs (200,230) first, high→low.
MINUS = OrfRecord(
    gene_name="MINUS",
    tis_id="chr1:230:-:ATG:T2",
    transcript_id="T2",
    chrom="chr1",
    strand="-",
    orf_exons=((100, 130), (200, 230)),
    canonical_orf_exons=((100, 130), (200, 230)),
    unique_intervals=((200, 230),),
    shared_intervals=((100, 130),),
    canonical_len=20,
    isoform_len=20,
    diff_space="isoform",
    orf_type="extended",
)


# ----------------------------------------------------------------------
# Membership convention: start < pos <= end
# ----------------------------------------------------------------------


def test_exclusive_start_inclusive_end() -> None:
    """Intervals are 0-based half-open; VCF positions are 1-based."""
    index = OrfIndex.from_records([PLUS])
    assert index.lookup("chr1", 100) == []  # the exclusive start
    assert index.lookup("chr1", 101) == [PLUS]  # first in-ORF base
    assert index.lookup("chr1", 130) == [PLUS]  # last in-ORF base
    assert index.lookup("chr1", 131) == []


def test_intronic_position_between_exons_is_not_a_hit() -> None:
    index = OrfIndex.from_records([PLUS])
    assert index.lookup("chr1", 165) == []


def test_unknown_chromosome_is_distinguishable_from_no_orf() -> None:
    index = OrfIndex.from_records([PLUS])
    assert index.has_chrom("chr1") is True
    assert index.has_chrom("chr9") is False
    assert index.lookup("chr9", 101) == []


def test_lookup_span_catches_a_deletion_reaching_into_an_exon() -> None:
    """A deletion starting in an intron still overlaps the ORF."""
    index = OrfIndex.from_records([PLUS])
    assert index.lookup_span("chr1", 195, 205) == [PLUS]


def test_lookup_span_returns_each_orf_once() -> None:
    """A span covering two exons of one ORF must not double-report it."""
    index = OrfIndex.from_records([PLUS])
    assert index.lookup_span("chr1", 101, 230) == [PLUS]


def test_overlapping_orfs_both_found() -> None:
    """The scan-back must not stop at the first non-matching interval."""
    long_orf = OrfRecord(
        gene_name="LONG",
        tis_id="chr1:1:+:ATG:T3",
        transcript_id="T3",
        chrom="chr1",
        strand="+",
        orf_exons=((0, 500),),
        canonical_orf_exons=((0, 500),),
        unique_intervals=(),
        shared_intervals=((0, 500),),
        canonical_len=166,
        isoform_len=166,
        diff_space="isoform",
        orf_type="extended",
    )
    index = OrfIndex.from_records([PLUS, long_orf])
    assert {r.tis_id for r in index.lookup("chr1", 110)} == {PLUS.tis_id, long_orf.tis_id}


def test_index_deduplicates_shared_exons_between_the_two_orfs() -> None:
    """PLUS's isoform and canonical exons are identical — 2 intervals, not 4."""
    assert OrfIndex.from_records([PLUS]).n_intervals == 2


# ----------------------------------------------------------------------
# Coding offset / residue
# ----------------------------------------------------------------------


def test_plus_strand_offsets_run_ascending() -> None:
    assert coding_offset(PLUS.orf_exons, "+", 101) == 0
    assert coding_offset(PLUS.orf_exons, "+", 130) == 29
    assert coding_offset(PLUS.orf_exons, "+", 201) == 30  # exon 2 continues the frame
    assert coding_offset(PLUS.orf_exons, "+", 165) is None


def test_minus_strand_offsets_start_at_the_highest_position() -> None:
    """On the minus strand mRNA order is reversed, so offset 0 is the max base."""
    assert coding_offset(MINUS.orf_exons, "-", 230) == 0
    assert coding_offset(MINUS.orf_exons, "-", 201) == 29
    assert coding_offset(MINUS.orf_exons, "-", 130) == 30
    assert coding_offset(MINUS.orf_exons, "-", 101) == 59


def test_residue_is_offset_over_three_and_zero_based() -> None:
    residue, frame, gpos = resolve_residue(PLUS, 104, 104)
    assert (residue, frame, gpos) == (1, FRAME_ISOFORM, 104)


def test_truncation_lost_region_resolves_in_canonical_frame() -> None:
    """The lost N-terminus is absent from the isoform, so only canonical numbering exists."""
    truncation = OrfRecord(
        gene_name="TRUNC",
        tis_id="chr2:200:+:ATG:T4",
        transcript_id="T4",
        chrom="chr2",
        strand="+",
        orf_exons=((200, 260),),
        canonical_orf_exons=((100, 260),),
        unique_intervals=((100, 200),),
        shared_intervals=((200, 260),),
        canonical_len=53,
        isoform_len=20,
        diff_space="canonical",
        orf_type="truncated",
    )
    lost_residue, lost_frame, _ = resolve_residue(truncation, 110, 110)
    assert (lost_residue, lost_frame) == (3, FRAME_CANONICAL)

    kept_residue, kept_frame, _ = resolve_residue(truncation, 210, 210)
    assert (kept_residue, kept_frame) == (3, FRAME_ISOFORM)


def test_span_walks_to_the_first_base_inside_the_orf() -> None:
    """A deletion beginning in an intron reports the first translated base."""
    residue, frame, gpos = resolve_residue(PLUS, 195, 205)
    assert (residue, frame, gpos) == (10, FRAME_ISOFORM, 201)


def test_a_minus_strand_span_numbers_from_the_first_translated_base() -> None:
    """Ascending genomic order is mRNA order on the plus strand only.

    Genomic 227-229 map to coding offsets 3, 2, 1, so in translation order the span
    begins at offset **1** — codon 0. Taking the first base that maps while walking
    ascending genomic coordinates would take 227, offset 3, and report codon 1: a
    codon late, the same defect the CDS path fixed by preferring the classifier's
    ``protein_pos``.

    Only reachable on a ``--no-cds`` index, where no coding sequence exists to
    override this number — which is why it outlived the CDS-path fix.
    """
    residue, frame, gpos = resolve_residue(MINUS, 227, 229)
    assert (residue, frame, gpos) == (0, FRAME_ISOFORM, 229)


def test_a_minus_strand_snv_is_unaffected_by_the_span_rule() -> None:
    """One base means first and lowest are the same base; nothing should move."""
    assert resolve_residue(MINUS, 227, 227) == (1, FRAME_ISOFORM, 227)


def test_position_outside_both_orfs_has_no_residue() -> None:
    assert resolve_residue(PLUS, 165, 165) == (None, "", None)


# ----------------------------------------------------------------------
# Region + plotly coordinate
# ----------------------------------------------------------------------


def test_region_reads_the_precomputed_intervals() -> None:
    assert region_for(PLUS, 110, 110) == REGION_UNIQUE
    assert region_for(PLUS, 210, 210) == REGION_SHARED


def test_region_prefers_unique_when_a_span_straddles_the_boundary() -> None:
    straddler = replace(PLUS, unique_intervals=((100, 115),), shared_intervals=((115, 130),))
    assert region_for(straddler, 114, 118) == REGION_UNIQUE


def test_plotly_x_shifts_isoform_frame_only() -> None:
    """With no per-Tid length recorded, a canonical-frame residue passes through."""
    record = replace(PLUS, canonical_len=185, isoform_len=239)
    assert plotly_x(record, 21, FRAME_ISOFORM) == -33
    assert plotly_x(record, 21, FRAME_CANONICAL) == 21


def test_plotly_x_prefers_the_stored_offset() -> None:
    """The index's offset wins over right-alignment — that is the whole point.

    ``canonical_len - isoform_len`` assumes the two proteins share a C-terminus. A
    uORF shares nothing, so only the stored mRNA offset can place it, and the site's
    figure adapter reads the same column to place the bar it sits on.
    """
    record = replace(PLUS, canonical_len=185, isoform_len=17, canonical_x_offset_nt=-184)
    # Right-alignment would say 21 + 168; the mRNA offset says 61.33 residues
    # upstream of the canonical start.
    assert plotly_x(record, 21, FRAME_ISOFORM) == 21 - 184 / 3
    # The canonical-frame shift is independent of the mRNA offset — it depends only
    # on which canonical protein the residue was numbered against.
    assert plotly_x(record, 21, FRAME_CANONICAL) == 21


def test_plotly_x_is_fractional_when_the_orf_reads_out_of_frame() -> None:
    """A uORF residue has no canonical counterpart; rounding would invent one."""
    record = replace(PLUS, canonical_x_offset_nt=-29)
    x = plotly_x(record, 3, FRAME_ISOFORM)
    assert x == 3 - 29 / 3
    assert x != int(x)


def test_plotly_x_falls_back_when_the_index_predates_the_column() -> None:
    """Older indexes carry no offset — right-align rather than fail."""
    record = replace(PLUS, canonical_len=185, isoform_len=239, canonical_x_offset_nt=None)
    assert plotly_x(record, 21, FRAME_ISOFORM) == -33


def test_plotly_x_moves_canonical_frame_onto_the_gene_level_bar() -> None:
    """A canonical-frame residue is numbered against the *per-transcript* canonical.

    ``resolve_residue`` reaches canonical frame only through ``canonical_orf_exons``,
    which describes that Tid's own canonical — but the figure draws one bar per gene,
    of length ``canonical_len``. Modelled on DMD/ENST00000378723.7, where the two are
    3,685 and 635 residues: without the shift a variant in the truncation's lost
    N-terminus lands 3,050 residues from where it belongs.
    """
    record = replace(PLUS, canonical_len=3685, canonical_per_tid_length=635, isoform_len=316)
    assert plotly_x(record, 100, FRAME_CANONICAL) == 100 + 3050
    # The isoform path is unaffected: it reads the stored mRNA offset, which
    # ``derive_x_offsets`` has already expressed against the same bar.
    record = replace(record, canonical_x_offset_nt=-30)
    assert plotly_x(record, 100, FRAME_ISOFORM) == 90


def test_plotly_x_leaves_canonical_frame_alone_when_the_canonicals_agree() -> None:
    """The common case — 4,792 of 6,462 ORFs — must be a no-op."""
    record = replace(PLUS, canonical_len=185, canonical_per_tid_length=185)
    assert plotly_x(record, 21, FRAME_CANONICAL) == 21


def test_plotly_x_leaves_canonical_frame_alone_without_a_per_tid_length() -> None:
    """An index built before the column: unshifted is the only defined answer."""
    record = replace(PLUS, canonical_len=3685, canonical_per_tid_length=None)
    assert plotly_x(record, 100, FRAME_CANONICAL) == 100


def test_from_mapping_reads_the_per_tid_canonical_length() -> None:
    record = OrfRecord.from_mapping(
        {"tis_id": "chr1:1:+:ATG:T1", "canonical_len": 900, "canonical_per_tid_length": 300}
    )
    assert record.canonical_per_tid_length == 300
    assert plotly_x(record, 10, FRAME_CANONICAL) == 610


# ----------------------------------------------------------------------
# CDS columns: optional, and frame-matched
# ----------------------------------------------------------------------


def test_cds_defaults_to_empty_so_an_older_index_still_loads() -> None:
    """The CDS columns only exist when the builder was given a genome."""
    record = OrfRecord.from_mapping(
        {"gene_name": "G", "tis_id": "t", "chrom": "chr1", "strand": "+"}
    )
    assert record.orf_cds == ""
    assert record.canonical_cds == ""
    assert record.cds_for("isoform") == ""


def test_frame_accessors_never_mix_a_cds_with_the_wrong_exons() -> None:
    """Pairing the isoform CDS with canonical exons would shift every residue."""
    record = replace(
        PLUS,
        orf_cds="ATGAAA",
        canonical_cds="ATG",
        canonical_orf_exons=((100, 103),),
        start_codon="GTG",
        canonical_start_codon="ATG",
    )
    assert record.cds_for("isoform") == "ATGAAA"
    assert record.exons_for("isoform") == PLUS.orf_exons
    assert record.start_codon_for("isoform") == "GTG"

    assert record.cds_for("canonical") == "ATG"
    assert record.exons_for("canonical") == ((100, 103),)
    assert record.start_codon_for("canonical") == "ATG"


# ----------------------------------------------------------------------
# Packed storage: the record cache and the column loader
# ----------------------------------------------------------------------


def _many(n: int) -> OrfIndex:
    return OrfIndex.from_records(
        replace(PLUS, tis_id=f"chr1:{i}:+:ATG:T{i}", transcript_id=f"T{i}") for i in range(n)
    )


def test_the_record_cache_drops_the_least_recently_used_not_everything(monkeypatch) -> None:
    index = _many(5)
    monkeypatch.setattr(OrfIndex, "CACHE_SIZE", 3)
    hot = index.record(0)
    index.record(1)
    index.record(2)
    assert index.record(0) is hot  # 0 is now the most recently used
    index.record(3)  # evicts 1, the least recently used
    assert index.record(0) is hot
    assert list(index._cache) == [2, 3, 0]


def test_walking_every_record_leaves_the_query_cache_alone() -> None:
    index = _many(10)
    hot = index.record(4)
    assert [r.tis_id for r in index.records][4] == hot.tis_id
    assert index.records[-1].tis_id == "chr1:9:+:ATG:T9"
    assert list(index._cache) == [4]


def _row(**overrides) -> dict:
    row = {
        "gene_name": "G",
        "tis_id": "chr1:101:+:ATG:T1",
        "transcript_id": "T1",
        "chrom": "chr1",
        "strand": "+",
        "orf_exons": [[100, 130], [200, 230]],
        "canonical_orf_exons": [[100, 130]],
        "unique_genomic_intervals": [[100, 130]],
        "shared_genomic_intervals": [[200, 230]],
        "canonical_len": 20,
        "isoform_len": 20,
        "diff_space": "isoform",
        "orf_type": "extended",
        "start_codon": "ATG",
        "canonical_start_codon": "ATG",
    }
    row.update(overrides)
    return row


def test_a_null_inside_an_interval_pair_is_left_to_the_row_path() -> None:
    """The fast path must not turn a null coordinate into a -2**63 bound."""
    import pytest

    pa = pytest.importorskip("pyarrow")
    from swissisoform.variantquery.load import columns_from_table

    table = pa.Table.from_pylist([_row(orf_exons=[[5, None], [10, 20]])])
    assert columns_from_table(table) is None
    with pytest.raises(TypeError):  # what the row path has always done with it
        OrfIndex.from_records(table.to_pylist())


def test_integer_columns_not_stored_as_integers_coerce_like_the_row_path() -> None:
    import pytest

    pa = pytest.importorskip("pyarrow")
    from swissisoform.variantquery.load import columns_from_table

    rows = [
        _row(canonical_len=3.5, isoform_len="7"),
        _row(tis_id="chr1:101:+:ATG:T2", canonical_len=float("nan"), isoform_len="x"),
    ]
    table = pa.Table.from_pylist(rows)
    fast = OrfIndex(columns_from_table(table))
    slow = OrfIndex.from_records(rows)
    assert list(fast.records) == list(slow.records)
    assert [(r.canonical_len, r.isoform_len) for r in fast.records] == [(3, 7), (None, None)]


def test_the_arrow_path_yields_columns_that_pass_the_check() -> None:
    import pytest

    pa = pytest.importorskip("pyarrow")
    from swissisoform.variantquery.load import columns_from_table

    rows = [
        _row(),
        _row(tis_id="chr1:101:+:ATG:T2", orf_exons=[], unique_intervals=[[1, 2], [3, 4]]),
        _row(tis_id="chr1:101:+:ATG:T3", orf_exons=None),
    ]
    columns = columns_from_table(pa.Table.from_pylist(rows))
    columns.check()
    assert list(OrfIndex(columns).records) == list(OrfIndex.from_records(rows).records)


def test_load_index_refuses_columns_that_fail_the_check(tmp_path, monkeypatch) -> None:
    import pytest

    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    from swissisoform.variantquery import load
    from swissisoform.variantquery.index import OrfColumns

    path = tmp_path / "orf_index.parquet"
    pq.write_table(pa.Table.from_pylist([_row()]), path)
    assert load.load_index(path).columns.n == 1

    def broken(self: OrfColumns) -> None:
        raise ValueError("inconsistent ORF columns: test")

    monkeypatch.setattr(OrfColumns, "check", broken)
    with pytest.raises(ValueError, match="inconsistent"):
        load.load_index(path)
