"""Layer shapes, their storage, the range summary and the catalog's ORF tables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from swissisoform.hashing import protein_hash
from swissisoform.layers import (
    NO_DATA,
    NOT_RUN,
    OK,
    FeatureData,
    Interval,
    LayerStore,
    TrackData,
    aggregate,
)
from swissisoform.workflow.catalog import ORF_COLUMNS, orf_frame, protein_frame


def _features(key: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "key": [key, key],
            "start": [0, 10],
            "end": [5, 20],
            "type": ["domain", "domain"],
            "name": ["A", "B"],
            "score": [1.0, 2.0],
            "attrs": [{"db": "Pfam"}, {"db": "SMART", "ids": [1, 2]}],
        }
    )


def test_interval_rejects_bad_ranges() -> None:
    with pytest.raises(ValueError):
        Interval("protein", "h", 5, 4)
    with pytest.raises(ValueError):
        Interval("protein", "h", 0, 4, strand="+")
    assert Interval("genome", "chr1", 10, 20, "+").clip(15, 30) == Interval(
        "genome", "chr1", 15, 20, "+"
    )


def test_features_round_trip_and_slice(tmp_path: Path) -> None:
    store = LayerStore(tmp_path)
    store.write_rows("domains", "hits", "chunk_0", _features("h1"))
    store.write_status("domains", "chunk_0", [("h1", "hits", OK), ("h2", "hits", NO_DATA)])

    fd = store.features("domains", "hits", "h1", Interval("protein", "h1", 0, 30))
    assert list(fd.features["name"]) == ["A", "B"]
    assert fd.features["attrs"].iloc[1] == {"db": "SMART", "ids": [1, 2]}
    assert fd.status == OK
    assert list(fd.slice(4, 12).features["name"]) == ["A", "B"]  # overlap, bounds kept
    assert list(fd.slice(5, 10).features["name"]) == []


def test_status_keeps_nothing_found_apart_from_never_run(tmp_path: Path) -> None:
    store = LayerStore(tmp_path)
    store.write_rows("domains", "hits", "chunk_0", _features("h1"))
    store.write_status("domains", "chunk_0", [("h1", "hits", OK), ("h2", "hits", NO_DATA)])
    assert store.features("domains", "hits", "h2").status == NO_DATA
    assert store.features("domains", "hits", "h2").features.empty
    assert store.features("domains", "hits", "h3").status == NOT_RUN


def test_parts_from_parallel_units_read_as_one_layer(tmp_path: Path) -> None:
    store = LayerStore(tmp_path)
    store.write_rows("domains", "hits", "chunk_0", _features("h1"))
    store.write_rows("domains", "hits", "chunk_1", _features("h2"))
    assert sorted(store.rows("domains", "hits")["key"].unique()) == ["h1", "h2"]
    assert set(store.rows("domains", "hits", ["h2"])["key"]) == {"h2"}
    assert store.rows("nothing", "here").empty


def test_scalars_round_trip(tmp_path: Path) -> None:
    store = LayerStore(tmp_path)
    df = pd.DataFrame({"key": ["h1", "h2"], "pI": [6.5, 7.25], "label": ["Cytoplasm", None]})
    store.write_rows("localization", "scalars", "chunk_0", df)
    store.write_status("localization", "chunk_0", [("h1", "scalars", OK)])
    s = store.scalars("localization", "scalars", "h1")
    assert s.get("pI") == 6.5 and s.get("label") == "Cytoplasm" and s.status == OK
    assert store.scalars("localization", "scalars", "h9").values.empty


def test_variants_by_genome_interval(tmp_path: Path) -> None:
    store = LayerStore(tmp_path)
    df = pd.DataFrame(
        {
            "key": ["chr1"] * 3,
            "pos": [100, 150, 300],
            "ref": ["A", "C", "G"],
            "alt": ["G", "T", "A"],
            "source": ["clinvar", "gnomad", "clinvar"],
            "variant_id": ["v1", "v2", "v3"],
            "attrs": [{}, {"af": 0.01}, {}],
        }
    )
    store.write_rows("variants", "alleles", "shard_0", df)
    vd = store.variants("variants", "alleles", Interval("genome", "chr1", 120, 301, "+"))
    assert list(vd.variants["variant_id"]) == ["v2", "v3"]
    assert vd.variants["attrs"].iloc[0] == {"af": 0.01}


def test_tracks_round_trip_select_slice_and_summarize(tmp_path: Path) -> None:
    store = LayerStore(tmp_path)
    values = np.array([[1.0, 10.0], [2.0, np.nan], [3.0, 30.0], [np.nan, 40.0]])
    store.write_track("biophysics", "residue", "h1", values, ["hydropathy", "charge"])

    td = store.track("biophysics", "residue", "h1")
    assert td.names == ["hydropathy", "charge"]
    np.testing.assert_array_equal(td.values, values)
    part = td.slice(1, 3)
    assert part.interval.start == 1 and part.values.shape == (2, 2)
    assert part.select("charge").summarize("mean")["charge"] == 30.0
    assert store.track("biophysics", "residue", "h1", 1, 3).values.shape == (2, 2)
    assert store.track("biophysics", "residue", "missing") is None


def test_track_source_reads_data_in_place(tmp_path: Path) -> None:
    def source(key: str):
        return (np.arange(5.0)[:, None], ["llr"]) if key == "h1" else None

    store = LayerStore(tmp_path, track_sources={("esmc", "llr"): source})
    td = store.track("esmc", "llr", "h1", 1, 4)
    assert list(td.column("llr")) == [1.0, 2.0, 3.0] and td.tracks["status"].iloc[0] == OK
    assert store.track("esmc", "llr", "h2") is None


def test_pairs_round_trip(tmp_path: Path) -> None:
    store = LayerStore(tmp_path)
    pae = np.arange(16, dtype=np.float16).reshape(4, 4)
    store.write_pair("fold", "pae", "h1", pae)
    pd_ = store.pair("fold", "pae", "h1")
    assert pd_.block((0, 2), (2, 4)).tolist() == [[2, 3], [6, 7]]
    assert pd_.slice(1, 3).values.shape == (2, 2)
    assert store.pair("fold", "pae", "h2") is None


def test_aggregate_over_a_range() -> None:
    td = TrackData(
        np.array([[1.0], [3.0], [np.nan], [5.0]]),
        pd.DataFrame({"name": ["x"]}),
        Interval("protein", "h", 0, 4),
    )
    assert aggregate(td, 0, 2, "mean")["x"] == 2.0
    assert np.isnan(aggregate(td, 2, 3, "mean")["x"])
    fd = FeatureData(
        _features("h").drop(columns="key"), "domains", OK, Interval("protein", "h", 0, 30)
    )
    assert aggregate(fd, 0, 12, "count") == 2
    assert aggregate(fd, 0, 12, "coverage") == 7  # 0-5 and 10-12
    with pytest.raises(ValueError):
        aggregate(fd, 0, 1, "mean")


def test_catalog_orf_tables(synthetic_genes) -> None:
    orfs = orf_frame(synthetic_genes)
    assert list(orfs.columns) == list(ORF_COLUMNS)
    sites = [s for g in synthetic_genes for s in g.tis_sites]
    assert list(orfs["tis_id"]) == [s.tis_id for s in sites]
    for row, s in zip(orfs.itertuples(), sites):
        assert row.protein_hash == protein_hash(s.isoform_protein)
        assert row.baseline_hash == (
            protein_hash(s.canonical_protein) if s.canonical_protein else None
        )

    prots = protein_frame(synthetic_genes)
    assert prots["protein_hash"].is_unique
    assert set(orfs["protein_hash"]) <= set(prots["protein_hash"])
    assert (prots["length"] == prots["sequence"].str.len()).all()
