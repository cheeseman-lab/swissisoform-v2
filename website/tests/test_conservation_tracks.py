"""The conservation lane of the gene view and the region means on the isoform track (#27).

The lane is assembled from each isoform's staged per-residue view, so each residue
must land at the x its isoform's bar puts it: the same offset, or the lane and the
bars disagree about which residue is which.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from swissisoform_site.app import _make_gene_protein_view
from swissisoform_site.plots.conservation import build_conservation_figure
from swissisoform_site.plots.protein import build_gene_protein_figure

CAN_LEN = 100
EXT_TIS, EXT_LEN = "chr1:100:+:CTG:ENST2", 130
#: A truncation whose own canonical (60 aa) is shorter than the gene's (100 aa).
TRUNC_TIS, TRUNC_LEN, TRUNC_CANON_LEN = "chr1:400:+:ATG:ENST3", 40, 60
UORF_TIS, UORF_LEN = "chr1:50:+:ATG:ENST1", 17


class _FakeIndex:
    def __init__(self, records):
        self._records = records

    def by_tis_id(self, tis_id):
        entry = self._records.get(tis_id)
        if entry is None:
            return None
        return SimpleNamespace(
            **{"canonical_len": CAN_LEN, "canonical_per_tid_length": CAN_LEN, **entry}
        )


def _isoform(orf_type, diff_space, isoform_len, diff_end, tis_id):
    return SimpleNamespace(
        orf_type=orf_type,
        diff_space=diff_space,
        diff_end=diff_end,
        isoform_len=isoform_len,
        canonical_len=CAN_LEN,
        start_codon="ATG",
        tis_id=tis_id,
        raw={},
        variants_all=[],
    )


def _gene(*isoforms):
    return SimpleNamespace(canonical_len=CAN_LEN, isoforms=list(isoforms))


EXT = _isoform("extended", "isoform", EXT_LEN, EXT_LEN - CAN_LEN, EXT_TIS)
TRUNC = _isoform("truncated", "canonical", TRUNC_LEN, TRUNC_CANON_LEN - TRUNC_LEN, TRUNC_TIS)
UORF = _isoform("uorf", "isoform", UORF_LEN, UORF_LEN, UORF_TIS)


def _view(frame, n, value=lambda r: float(r)):
    """A staged view whose phyloP at residue r is ``value(r)``: positions are readable."""
    return {
        "status": "ok",
        "frame": frame,
        "tracks": {
            "phylop": [value(r) for r in range(1, n + 1)],
            "phastcons": [0.5] * n,
        },
        "unique": [False] * n,
    }


VIEWS = {
    EXT_TIS: _view("isoform", EXT_LEN, lambda r: 1000.0 + r),
    TRUNC_TIS: _view("canonical", TRUNC_CANON_LEN, lambda r: 2000.0 + r),
    UORF_TIS: _view("isoform", UORF_LEN, lambda r: 3000.0 + r),
}


@pytest.fixture
def staged(monkeypatch):
    index = _FakeIndex({
        EXT_TIS: {"canonical_x_offset_nt": (CAN_LEN - EXT_LEN) * 3},
        TRUNC_TIS: {
            "canonical_per_tid_length": TRUNC_CANON_LEN,
            "canonical_x_offset_nt": (TRUNC_CANON_LEN - TRUNC_LEN) * 3
            + 3 * (CAN_LEN - TRUNC_CANON_LEN),
        },
        UORF_TIS: {"canonical_x_offset_nt": -184},
    })
    monkeypatch.setattr("swissisoform_site.app.load_orf_index", lambda: index)
    views = dict(VIEWS)
    monkeypatch.setattr(
        "swissisoform_site.app.conservation_views_for_isoform",
        lambda _path, tis: {"residues": views[tis], "species_tree": {}} if tis in views else None,
    )
    return views


def _lane(view):
    c = view.conservation
    return dict(zip(c["x"], c["phylop"], strict=True))


def _bar(view, orf_type):
    return next(b for b in view.bars if b["orf_type"] == orf_type)


def test_extension_residues_land_on_their_bar(staged, tmp_path) -> None:
    view = _make_gene_protein_view(_gene(EXT), tmp_path / "views.parquet")
    lane, bar = _lane(view), _bar(view, "extended")
    assert lane[bar["x0"]] == 1001.0  # isoform residue 1, left of the canonical start
    assert bar["x0"] < 0
    assert lane[bar["x1"]] == 1000.0 + EXT_LEN


def test_truncation_on_a_shorter_canonical_lands_on_its_bar(staged, tmp_path) -> None:
    view = _make_gene_protein_view(_gene(TRUNC), tmp_path / "views.parquet")
    lane, bar = _lane(view), _bar(view, "truncated")
    lost = TRUNC_CANON_LEN - TRUNC_LEN
    assert lane[bar["x0"]] == 2000.0 + lost + 1  # first retained residue
    assert lane[bar["x0"] - lost] == 2001.0  # its own canonical's first residue
    assert lane[bar["x1"]] == 2000.0 + TRUNC_CANON_LEN


def test_separate_orfs_are_left_out(staged, tmp_path) -> None:
    assert _make_gene_protein_view(_gene(UORF), tmp_path / "v.parquet").conservation is None
    lane = _lane(_make_gene_protein_view(_gene(UORF, EXT), tmp_path / "v.parquet"))
    assert not any(v >= 3000 for v in lane.values() if v is not None)


def test_the_gene_canonical_wins_where_isoforms_overlap(staged, tmp_path) -> None:
    lane = _lane(_make_gene_protein_view(_gene(TRUNC, EXT), tmp_path / "v.parquet"))
    assert lane[CAN_LEN - 1] == 1000.0 + EXT_LEN  # the extension, on the gene canonical


def test_a_missing_value_stays_a_gap(staged, tmp_path) -> None:
    staged[EXT_TIS] = _view("isoform", EXT_LEN, lambda r: None if r == 50 else 1.0)
    view = _make_gene_protein_view(_gene(EXT), tmp_path / "v.parquet")
    x50 = _bar(view, "extended")["x0"] + 49
    assert _lane(view)[x50] is None
    fig = build_gene_protein_figure(view)
    (bars,) = [t for t in fig["data"] if t["type"] == "bar"]
    assert x50 not in bars["x"] and len(bars["x"]) == EXT_LEN - 1


def test_no_staged_views_means_no_lane(staged, tmp_path) -> None:
    without = _make_gene_protein_view(_gene(EXT))
    assert without.conservation is None
    fig = build_gene_protein_figure(without)
    assert not [t for t in fig["data"] if t["type"] == "bar"]
    with_lane = build_gene_protein_figure(_make_gene_protein_view(_gene(EXT), tmp_path / "v"))
    assert with_lane["layout"]["height"] > fig["layout"]["height"]
    # The lane sits below the bars: the variant rows gene_overlay.js extends do not move.
    assert with_lane["layout"]["meta"] == fig["layout"]["meta"]


def _track_view(**kw):
    return {
        "orf_type": "extended",
        "frame": "isoform",
        "status": "ok",
        "tracks": {"phylop": [2.0, 1.0, -1.5, 3.0, 4.0], "phastcons": [0.9, 0.2, 0.1, 1.0, 1.0]},
        "unique": [True, True, False, False, False],
    } | kw


def _means(fig):
    return [t for t in fig["data"] if t.get("line", {}).get("dash") == "dash"]


def test_region_means_are_drawn_over_their_regions() -> None:
    means = {"phylop": (1.5, 2.25), "phastcons": (0.55, None)}
    fig = build_conservation_figure(_track_view(), means)
    lines = {(t["yaxis"], t["y"][0]): t for t in _means(fig)}
    assert set(lines) == {("y", 1.5), ("y", 2.25), ("y2", 0.55)}  # a None mean is skipped
    assert lines[("y", 1.5)]["x"] == [0.5, 2.5]  # the shaded unique residues
    assert lines[("y", 2.25)]["x"] == [2.5, 5.5]  # the shared rest
    assert lines[("y", 1.5)]["legendgroup"] == "phylop"  # hidden with its track


def test_no_means_or_no_unique_region_draws_no_lines() -> None:
    assert not _means(build_conservation_figure(_track_view()))
    assert not _means(build_conservation_figure(_track_view(unique=None), {"phylop": (1, 2)}))
