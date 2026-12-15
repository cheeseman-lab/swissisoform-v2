"""Tests for the per-isoform conservation figures (per-residue track, species tree)."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("swissisoform_site")  # optional website package; skip if not installed

from swissisoform_site.plots.conservation import (
    FRAME_OUTCOME_STYLE,
    build_conservation_figure,
    build_species_tree_figure,
)

from swissisoform.contract import FRAME_OUTCOMES

SITE = Path(__file__).resolve().parents[1] / "website/src/swissisoform_site"
ISOFORM_PAGE_JS = SITE / "static/js/isoform_page.js"
ISOFORM_PAGE_HTML = SITE / "templates/isoform.html"


def _track_view(**kw):
    view = {
        "tis_id": "t1",
        "orf_type": "extended",
        "frame": "isoform",
        "status": "ok",
        "tracks": {"phylop": [2.0, None, -1.5, 3.0], "phastcons": [0.9, None, 0.1, 1.0]},
        "unique": [True, True, False, False],
    }
    return view | kw


def test_conservation_figure_draws_gaps_and_shades_the_unique_region():
    fig = build_conservation_figure(_track_view())
    phylop = next(t for t in fig["data"] if t["name"] == "phyloP")
    assert phylop["x"] == [1, 2, 3, 4]
    assert phylop["y"] == [2.0, None, -1.5, 3.0]  # the missing residue stays a gap
    assert phylop["marker"]["color"][2] != phylop["marker"]["color"][0]  # phyloP < 0
    phastcons = next(t for t in fig["data"] if t["name"] == "phastCons")
    assert phastcons["connectgaps"] is False and phastcons["yaxis"] == "y2"
    (shade,) = fig["layout"]["shapes"]
    assert (shade["x0"], shade["x1"]) == (0.5, 2.5)
    assert fig["layout"]["annotations"][0]["text"] == "extension"
    title = fig["layout"]["xaxis"]["title"]["text"]
    assert "no phyloP for 1 of 4 residues" in title and "no phastCons for 1 of 4" in title


def test_conservation_figure_truncation_and_not_evaluable():
    trunc = build_conservation_figure(_track_view(orf_type="truncated", frame="canonical"))
    assert trunc["layout"]["xaxis"]["title"]["text"].startswith("Canonical residue")
    assert trunc["layout"]["annotations"][0]["text"] == "lost region"
    no_unique = build_conservation_figure(_track_view(unique=None))
    assert no_unique["layout"]["shapes"] == []
    assert "not derivable" in no_unique["layout"]["xaxis"]["title"]["text"]
    empty = build_conservation_figure({"status": "not_run", "tracks": {}, "unique": None})
    assert empty["data"] == [] and "not_run" in empty["layout"]["annotations"][0]["text"]


def test_page_script_draws_into_the_panel_the_template_renders():
    """``isoform_page.js`` reads the figure JSON and targets divs ``isoform.html`` renders."""
    js = ISOFORM_PAGE_JS.read_text()
    html = ISOFORM_PAGE_HTML.read_text()
    assert 'getElementById("conservation-figures")' in js
    assert 'id="conservation-figures"' in html
    for div in ("graph-conservation", "graph-species-tree"):
        assert f'id="{div}"' in html and f'"{div}":' in html
    # The overlay toggles it once had restyled graphs no page renders any more.
    assert "graph-transcript" not in js and "graph-protein" not in js


def _leaf(outcome, aligned=True, **kw):
    return {"outcome": outcome, "aligned": aligned, "clades": ["primate"]} | kw


def _tree_view(**kw):
    view = {
        "tis_id": "t1",
        "region": "unique",
        "status": "ok",
        "reference": "hg38",
        "tree": {
            "name": "primate",
            "children": [
                {
                    "name": "hominid",
                    "children": [
                        {"name": "hg38", "children": []},
                        {"name": "panTro6", "children": []},
                    ],
                },
                {"name": "rheMac10", "children": []},
                {"name": "mm10", "children": []},
            ],
        },
        "leaves": {
            "panTro6": _leaf("intact", pident=1.0, coverage=1.0, start_codon="ATG"),
            "rheMac10": _leaf("frameshift", pident=0.9, coverage=1.0, n_frameshifts=1),
            "mm10": _leaf("not_aligned", aligned=False, pident=None, coverage=0.0),
        },
    }
    return view | kw


def test_species_tree_figure_colours_each_leaf_by_its_outcome():
    fig = build_species_tree_figure(_tree_view())
    edges, *groups = fig["data"]
    assert edges["mode"] == "lines" and edges["showlegend"] is False
    by_name = {g["name"]: g for g in groups}
    assert set(by_name) == {"reference", "frame intact (1)", "frameshift (1)", "not aligned (1)"}
    # Not aligned is drawn open (not evaluable), never as a broken frame.
    assert by_name["not aligned (1)"]["marker"]["symbol"] == "circle-open"
    assert by_name["frameshift (1)"]["marker"]["symbol"] == "circle"
    assert by_name["reference"]["marker"]["symbol"] == "star"
    # Tips are aligned at the deepest level; rows run top to bottom in tree order.
    xs = {g["text"][0]: (g["x"][0], g["y"][0]) for g in groups}
    assert xs["hg38"] == (2, 0) and xs["panTro6"] == (2, -1) and xs["mm10"] == (2, -3)
    assert "identity n/a" not in by_name["frame intact (1)"]["hovertext"][0]
    assert "frameshift" in by_name["frameshift (1)"]["hovertext"][0]
    assert fig["layout"]["title"]["text"] == "Reading frame over the unique region, per species"


def test_species_tree_figure_says_why_it_is_empty():
    not_scored = build_species_tree_figure(_tree_view(status="no_unique_region", tree=None))
    assert not_scored["data"] == []
    assert "no_unique_region" in not_scored["layout"]["annotations"][0]["text"]
    no_tree = build_species_tree_figure(_tree_view(tree=None))
    assert "No species tree" in no_tree["layout"]["annotations"][0]["text"]


def test_every_outcome_has_a_style():
    assert set(FRAME_OUTCOME_STYLE) == set(FRAME_OUTCOMES)


def test_staged_views_lookup_tells_not_built_from_built(tmp_path):
    """A run with no staged file, or no row for the isoform, is None: never an empty view."""
    import json

    import pandas as pd
    from swissisoform_site.data import _conservation_views_df, conservation_views_for_isoform

    path = tmp_path / "conservation_views.parquet"
    _conservation_views_df.cache_clear()
    assert conservation_views_for_isoform(path, "t1") is None
    residues = _track_view(status="not_run", tracks={"phylop": [], "phastcons": []})
    pd.DataFrame(
        {
            "tis_id": ["t1"],
            "residues": [json.dumps(residues)],
            "species_tree": [json.dumps(_tree_view())],
        }
    ).to_parquet(path, index=False)
    _conservation_views_df.cache_clear()
    got = conservation_views_for_isoform(path, "t1")
    assert got["residues"]["status"] == "not_run"
    assert got["species_tree"]["leaves"]["mm10"]["pident"] is None
    assert conservation_views_for_isoform(path, "t2") is None
    _conservation_views_df.cache_clear()
