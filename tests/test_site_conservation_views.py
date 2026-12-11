"""Tests for the per-isoform conservation views read from a layer store."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from swissisoform.conservation_frame.frame import SpeciesFrameResult, analyze_species
from swissisoform.conservation_frame.tree import parse_newick
from swissisoform.contract import FRAME_OUTCOMES
from swissisoform.layers import LayerStore
from swissisoform.layers.conservation import LAYER, MODULE, TRACKS
from swissisoform.layers.frame import FrameLayer, write_frame_layers
from swissisoform.layers.shapes import OK
from swissisoform.site.conservation_views import (
    frame_outcome,
    isoform_conservation,
    prune_tree,
    residue_conservation,
    species_tree_view,
    write_conservation_views,
)


@pytest.fixture
def bases(tmp_path):
    """chr1 bases 100..111 extracted: phyloP = offset from 100, phastCons 0.5; 103-105 NaN."""
    store = LayerStore(tmp_path / "layers")
    phylop = np.arange(12, dtype=float)
    phylop[3:6] = np.nan
    values = np.column_stack([phylop, np.full(12, 0.5)])
    store.write_genome_track(MODULE, LAYER, "chr1", [(100, 112)], values, TRACKS)
    store.write_status(MODULE, "shard_0", [("chr1", LAYER, OK)])
    return store


def test_codon_means_in_protein_order(bases):
    # Exons 100-106 + 108-112: ten coding bases, three whole codons.
    exons = [(100, 106), (108, 112)]
    plus = residue_conservation(bases, "chr1", "+", exons, unique=[(100, 103)])
    assert plus["status"] == "ok"
    # Codons (offsets): 0,1,2 | 3,4,5 (all NaN) | 8,9,10.
    assert plus["tracks"]["phylop"] == [1.0, None, 9.0]
    assert plus["tracks"]["phastcons"] == [0.5, 0.5, 0.5]  # per track: its own NaNs only
    assert plus["unique"] == [True, False, False]

    minus = residue_conservation(bases, "chr1", "-", exons, unique=[(108, 112)])
    # mRNA order on the minus strand: 11,10,9 | 8,5,4 | 3,2,1; NaNs skipped, not zeroed.
    assert minus["tracks"]["phylop"] == [10.0, 8.0, 1.5]
    assert minus["unique"] == [True, True, False]
    assert residue_conservation(bases, "chr1", "+", exons)["unique"] is None


def test_not_extracted_is_not_zero(bases):
    assert residue_conservation(bases, "chr2", "+", [(100, 106)])["status"] == "not_run"
    assert residue_conservation(bases, "chr1", "+", [])["status"] == "no_skeleton"
    # Bases outside the extracted intervals are gaps.
    out = residue_conservation(bases, "chr1", "+", [(109, 115)])
    assert out["tracks"]["phylop"] == [10.0, None]


def _orf(orf_type, orf_exons, canonical):
    return {
        "tis_id": "t1",
        "chrom": "chr1",
        "strand": "+",
        "orf_type": orf_type,
        "orf_exons": orf_exons,
        "canonical_orf_exons": canonical,
    }


def test_isoform_conservation_picks_the_frame_of_the_unique_region(bases):
    ext = isoform_conservation(bases, _orf("extended", [(100, 109)], [(103, 109)]))
    assert ext["frame"] == "isoform" and ext["unique"] == [True, False, False]
    # A truncation's unique region is canonical sequence: drawn on the canonical ORF.
    trunc = isoform_conservation(bases, _orf("truncated", [(103, 109)], [(100, 109)]))
    assert trunc["frame"] == "canonical"
    assert trunc["tracks"]["phylop"] == [1.0, None, 7.0]
    assert trunc["unique"] == [True, False, False]
    # A separate ORF is unique throughout, with or without a canonical skeleton.
    uorf = isoform_conservation(bases, _orf("uorf", [(100, 106)], None))
    assert uorf["unique"] == [True, True]
    # No canonical skeleton: the unique region cannot be derived, not "all of it".
    assert isoform_conservation(bases, _orf("extended", [(100, 109)], None))["unique"] is None


NEWICK = "((((hg38,panTro6)hominid,(rheMac10,calJac4)simian)primate,mm10)euarchonto,bosTau9)root;"


def _species(name, ref, seq):
    return analyze_species(name, ref, seq)


@pytest.fixture
def frame(tmp_path):
    ref = "ATGAAACCCGGGTAA"
    primate = [
        _species("panTro6", ref, ref),
        _species("rheMac10", ref, "ATGAAAC-CGGGTAA"),  # frameshift
        _species("calJac4", ref, "ATGAAATAAGGGTAA"),  # premature stop
    ]
    mammalian = [
        _species("panTro6", ref, ref),
        _species("mm10", ref, "---------------"),  # not aligned
    ]
    store = LayerStore(tmp_path / "frame")
    write_frame_layers(
        {("tis0", "unique"): (primate, mammalian)},
        store,
        "shard_0",
        site_status={"tis0": OK, "tis1": "no_unique_region", "tis2": OK},
        depth_map={"hg38": 0, "panTro6": 1, "rheMac10": 2, "calJac4": 2, "mm10": 3},
        newick=NEWICK,
    )
    return FrameLayer(store)


def test_species_tree_view(frame):
    view = species_tree_view(frame, "tis0")
    assert view["status"] == "ok" and view["reference"] == "hg38"
    assert {s: leaf["outcome"] for s, leaf in view["leaves"].items()} == {
        "panTro6": "intact",
        "rheMac10": "frameshift",
        "calJac4": "premature_stop",
        "mm10": "not_aligned",
    }
    assert view["leaves"]["panTro6"]["clades"] == ["primate", "mammalian"]
    assert view["leaves"]["mm10"]["pident"] is None  # not aligned: no identity, not 0
    # bosTau9 was not scored: pruned, and the root that only it split off goes too.
    tree = view["tree"]
    assert tree["name"] == "euarchonto"
    assert _leaf_names(tree) == ["hg38", "panTro6", "rheMac10", "calJac4", "mm10"]


def _leaf_names(node):
    if not node["children"]:
        return [node["name"]]
    return [name for child in node["children"] for name in _leaf_names(child)]


def test_species_tree_view_not_scored(frame, tmp_path):
    assert species_tree_view(frame, "tis1")["status"] == "no_unique_region"
    # Scored ``ok`` but no rows for the region: no alignment, as compare reads it.
    no_rows = species_tree_view(frame, "tis2")
    assert no_rows["status"] == "no_alignment" and no_rows["leaves"] == {}
    assert no_rows["tree"] is None
    assert species_tree_view(frame, "tis9")["status"] == "not_run"
    # A run that stored no Newick: leaves, but no tree.
    store = LayerStore(tmp_path / "no_tree")
    ref = "ATGAAACCCGGGTAA"
    write_frame_layers(
        {("tis0", "unique"): ([_species("panTro6", ref, ref)], [])},
        store,
        "shard_0",
        site_status={"tis0": OK},
    )
    view = species_tree_view(FrameLayer(store), "tis0")
    assert view["tree"] is None and view["reference"] is None
    assert view["leaves"]["panTro6"]["outcome"] == "intact"


def test_frame_outcome_order():
    assert frame_outcome(SpeciesFrameResult("a", aligned=False)) == "not_aligned"
    both = SpeciesFrameResult(
        "a", aligned=True, frame_intact=False, premature_stop=True, n_frameshifts=1
    )
    assert frame_outcome(both) == "frameshift"
    start = SpeciesFrameResult(
        "a", aligned=True, start_codon_conserved=False, frame_intact=True, n_frameshifts=0
    )
    assert frame_outcome(start) == "start_lost"
    assert frame_outcome(SpeciesFrameResult("a", aligned=True)) == "not_evaluable"
    assert set(FRAME_OUTCOMES) == {
        "not_aligned",
        "frameshift",
        "premature_stop",
        "start_lost",
        "intact",
        "not_evaluable",
    }


def test_prune_tree_drops_unkept_leaves_and_unary_nodes():
    root = parse_newick("((a,b)x,(c,(d,e)y)z)r;")
    assert prune_tree(root, {"a", "d"}) == {
        "name": "r",
        "children": [{"name": "a", "children": []}, {"name": "d", "children": []}],
    }
    assert prune_tree(root, set()) is None


def test_write_conservation_views(tmp_path):
    """One row per ORF the site shows, both views as strict JSON, from the store alone."""
    root = tmp_path / "layers"
    store = LayerStore(root)
    values = np.column_stack([np.arange(12, dtype=float), np.full(12, 0.5)])
    values[3:6, 0] = np.nan
    store.write_genome_track(MODULE, LAYER, "chr1", [(100, 112)], values, TRACKS)
    store.write_status(MODULE, "shard_0", [("chr1", LAYER, OK)])
    ref = "ATGAAACCCGGGTAA"
    write_frame_layers(
        {("t1", "unique"): ([_species("panTro6", ref, ref)], [_species("mm10", ref, "-" * 15)])},
        store,
        "shard_0",
        site_status={"t1": OK},
        depth_map={"hg38": 0, "panTro6": 1, "mm10": 3},
        newick=NEWICK,
    )
    orfs = pd.DataFrame(
        [
            _orf("extended", [(100, 109)], [(103, 109)]),
            _orf("uorf", [(100, 106)], None) | {"tis_id": "t2"},
            _orf("uorf", [(100, 106)], None) | {"tis_id": "t3"},
        ]
    )
    out = tmp_path / "site" / "conservation_views.parquet"
    assert write_conservation_views(root, orfs, out, tis_ids=["t1", "t2"]) == 2
    df = pd.read_parquet(out).set_index("tis_id")
    assert list(df.index) == ["t1", "t2"]
    t1 = json.loads(df.loc["t1", "residues"])
    assert t1["tracks"]["phylop"] == [1.0, None, 7.0]  # the NaN codon is null, not 0
    tree = json.loads(df.loc["t1", "species_tree"])
    assert tree["orf_type"] == "extended" and tree["reference"] == "hg38"
    assert {s: leaf["outcome"] for s, leaf in tree["leaves"].items()} == {
        "panTro6": "intact",
        "mm10": "not_aligned",
    }
    # Scored by the conservation track, never by the frame module: says so.
    t2 = json.loads(df.loc["t2", "species_tree"])
    assert t2["status"] == "not_run" and t2["tree"] is None
