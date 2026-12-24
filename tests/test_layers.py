"""Layer shapes, their storage, the range summary and the catalog's ORF tables."""

from __future__ import annotations

import json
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


def test_clinical_variants_are_keyed_by_genome_and_read_back_per_gene(tmp_path: Path) -> None:
    from swissisoform.layers.variants import NO_LOCUS, read_variants, write_variants

    def rec(chrom: str, pos: int, vid: str) -> dict:
        return {"source": "ClinVar", "variant_id": vid, "chrom": chrom, "genomic_pos": pos}

    by_gene = {
        "B": [rec("chr2", 50, "b1")],
        "A": [rec("chr1", 300, "a2"), rec("chr1", 101, "a1")],  # fetch order, not sorted
        "EMPTY": [],
        "LOST": [],
    }
    store = LayerStore(tmp_path)
    write_variants(by_gene, store, "shard_0", {"EMPTY": "chr1"})

    assert read_variants(store, ["A", "B", "EMPTY", "LOST", "NEVER"]) == by_gene
    assert read_variants(store, ["A"]) == {"A": by_gene["A"]}
    vd = store.variants("variants", "alleles", Interval("genome", "chr1", 100, 101))
    assert list(vd.variants["variant_id"]) == ["a1"] and list(vd.variants["gene"]) == ["A"]
    assert store.status("variants", "alleles", "chr1") == OK
    assert store.status("variants", "alleles", NO_LOCUS) == "no_data"
    assert sorted(store.rows("variants", "fetched")["gene"]) == ["A", "B", "EMPTY", "LOST"]


def test_consolidate_refuses_a_layer_that_is_not_declared(tmp_path: Path) -> None:
    from swissisoform.layers.registry import LAYERS, SPECS, check_manifest

    assert len(SPECS) == len(LAYERS)  # no layer declared twice
    ok = {"key": ["h1"], "start": [0], "end": [5], "type": ["motif"], "name": ["m"]}
    store = LayerStore(tmp_path / "unit")
    store.write_rows("motifs", "hits", "chunk_0", pd.DataFrame(ok))
    manifest = store.consolidate(tmp_path / "ok", strict=True)
    assert manifest["motifs/hits"]["key_space"] == "protein"

    store.write_rows("motifs", "extra", "chunk_0", pd.DataFrame(ok))  # undeclared
    store.write_rows("motifs", "flags", "chunk_0", pd.DataFrame(ok))  # declared scalar
    with pytest.raises(ValueError, match="motifs/extra: written but not declared"):
        store.consolidate(tmp_path / "bad", strict=True)
    problems = check_manifest(store.consolidate(tmp_path / "loose"))
    assert "motifs/flags: written as feature, declared scalar" in problems


def test_every_step_runs_registered_modules_that_declare_their_layers() -> None:
    from swissisoform.layers.registry import MODULES
    from swissisoform.workflow.steps import LAYER_MODULES, PROTEIN_STEPS, SHARD_STEPS

    in_steps = {name for names in LAYER_MODULES.values() for name in names}
    assert in_steps | {"sse", "rigid", "massspec"} == set(MODULES)  # these have their own commands
    assert set(PROTEIN_STEPS) | set(SHARD_STEPS) <= set(LAYER_MODULES)
    for name, module in MODULES.items():
        assert module.MODULE_NAME == name and module.LAYERS
        assert {spec.module for spec in module.LAYERS} == {name}
    assert {MODULES[n].UNIT for n in PROTEIN_STEPS} == {"chunk"}
    assert MODULES["variants"].part(3) == "shard_3" and MODULES["motifs"].part(0) == "chunk_0"
    assert MODULES["sse"].part(Path("x/chunk_7.fa")) == "chunk_7"
    assert MODULES["rigid"].part(Path("x/chunk_7.fa")) == "chunk_7"
    assert MODULES["massspec"].part(None) == "collect"


def test_a_skipped_module_writes_nothing(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from swissisoform.layers import LayerModule, LayerSpec

    class Demo(LayerModule):
        MODULE_NAME = "demo"
        UNIT = "shard"
        REQUIRES = ("clinical",)
        LAYERS = (LayerSpec("demo", "rows", "scalar", "genome", "demo"),)

        def write_layers(self, catalog, unit, store, part) -> int:
            store.write_rows("demo", "rows", part, pd.DataFrame({"key": ["chr1"], "n": [unit]}))
            return 1

    assert Demo().run(SimpleNamespace(skip={"clinical"}), 2, tmp_path / "skipped") == 0
    assert (tmp_path / "skipped").is_dir() and not any((tmp_path / "skipped").iterdir())
    assert Demo().run(SimpleNamespace(skip=set()), 2, tmp_path / "ran") == 1
    assert list(LayerStore(tmp_path / "ran").rows("demo", "rows")["n"]) == [2]
    assert (tmp_path / "ran" / "demo" / "rows" / "shard_2.parquet").exists()


def test_a_tool_that_returns_nothing_fails_the_step(tmp_path: Path, monkeypatch) -> None:
    """A failed precompute is an error, not a chunk of ``no_data`` proteins."""
    from types import SimpleNamespace

    import swissisoform.runner as runner
    from swissisoform.layers.registry import MODULES

    (tmp_path / "protein_chunks").mkdir()
    (tmp_path / "protein_chunks" / "chunk_0.fa").write_text(">p1\nMKAAAR\n")
    monkeypatch.setattr(runner, "precompute_protein_tool", lambda name, proteins: {})
    with pytest.raises(RuntimeError, match="interproscan: the tool returned nothing"):
        MODULES["domains"].annotate(SimpleNamespace(root=tmp_path), 0)


def test_rows_where_filters_before_loading(tmp_path: Path) -> None:
    store = LayerStore(tmp_path)
    df = pd.DataFrame({"key": ["k", "k", "j"], "gene": ["A", "B", "A"], "n": [1, 2, 3]})
    store.write_rows("m", "l", "p0", df)
    store.write_rows("m", "l", "p1", pd.DataFrame({"key": ["k"], "gene": [None], "n": [4]}))
    assert sorted(store.rows("m", "l", where={"gene": ["A"]})["n"]) == [1, 3]
    assert list(store.rows("m", "l", ["k"], where={"gene": ["A", "B"]})["n"]) == [1, 2]


def test_tracks_round_trip_select_slice_and_summarize(tmp_path: Path) -> None:
    store = LayerStore(tmp_path)
    values = np.array([[1.0, 10.0], [2.0, np.nan], [3.0, 30.0], [np.nan, 40.0]])
    store.write_tracks("biophysics", "residue", "chunk_0", {"h1": values}, ["hydropathy", "charge"])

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


def test_genome_track_reads_across_intervals_with_gaps(tmp_path: Path) -> None:
    store = LayerStore(tmp_path)
    vals = np.array([[1.0, 0.1], [2.0, 0.2], [3.0, 0.3], [4.0, 0.4], [5.0, 0.5]])
    store.write_genome_track(
        "conservation", "bases", "chr1", [(10, 12), (20, 23)], vals, ["phylop", "phastcons"]
    )
    td = store.genome_track("conservation", "bases", "chr1", 11, 22, "+")
    assert td.interval == Interval("genome", "chr1", 11, 22, "+")
    got = td.column("phylop")
    assert got[0] == 2.0 and np.isnan(got[1:9]).all() and list(got[9:]) == [3.0, 4.0]
    assert store.genome_track("conservation", "bases", "chr2", 0, 5) is None
    with pytest.raises(ValueError):
        store.write_genome_track("c", "b", "chr1", [(0, 5), (3, 8)], np.zeros((10, 1)), ["x"])


def test_genome_track_reads_every_root(tmp_path: Path) -> None:
    # Two shards wrote overlapping stretches of one chromosome: a read spans both.
    a, b = LayerStore(tmp_path / "shard_0"), LayerStore(tmp_path / "shard_1")
    a.write_genome_track(
        "conservation", "bases", "chr1", [(10, 15)], np.arange(10, 15.0)[:, None], ["x"]
    )
    b.write_genome_track(
        "conservation", "bases", "chr1", [(13, 18)], np.arange(13, 18.0)[:, None], ["x"]
    )
    store = LayerStore(tmp_path / "shard_0", extra_roots=[tmp_path / "shard_1"])
    td = store.genome_track("conservation", "bases", "chr1", 9, 19)
    got = td.column("x")
    assert np.isnan(got[0]) and np.isnan(got[-1])
    assert list(got[1:-1]) == list(np.arange(10, 18.0))


def test_scalar_source_reads_in_place(tmp_path: Path) -> None:
    store = LayerStore(
        tmp_path,
        scalar_sources={
            ("fold", "scalars"): lambda k: {"status": "ok", "ptm": 0.5} if k == "h1" else None
        },
    )
    assert store.scalars("fold", "scalars", "h1").get("ptm") == 0.5
    assert store.scalars("fold", "scalars", "h2").status == NOT_RUN


def test_motifs_round_trip_through_layers(tmp_path: Path) -> None:
    from swissisoform.config import PipelineConfig
    from swissisoform.layers.protein import Motifs, write_module_layers
    from swissisoform.modules.motifs import MotifsModule

    seq = "MRSASLPRGGAARGGRGSPTQRGGCAACHSTPQ"
    today = MotifsModule(PipelineConfig()).annotate(seq)
    store = LayerStore(tmp_path)
    write_module_layers("motifs", {"h": today}, store, "chunk_0")
    assert Motifs.from_layers(store, "h", seq) == today


def test_scalar_modules_round_trip_ints_floats_and_nones(tmp_path: Path) -> None:
    from swissisoform.config import PipelineConfig
    from swissisoform.layers.protein import Biophysics, write_module_layers
    from swissisoform.modules.biophysics import BiophysicsModule

    mod = BiophysicsModule(PipelineConfig())
    today = {"long": mod.annotate("MKRSTLLVAAGRPQDEW"), "short": mod.annotate("MK")}
    store = LayerStore(tmp_path)
    write_module_layers("biophysics", today, store, "chunk_0")
    for key, value in today.items():
        back = Biophysics.from_layers(store, key, "")
        assert back == value and list(back) == list(value)
        assert all(type(back[k]) is type(value[k]) for k in value)


def test_targeting_peptide_feature_from_the_cleavage_site(tmp_path: Path) -> None:
    from swissisoform.layers.protein import SignalP, parse_cleavage, write_module_layers

    assert parse_cleavage("CS pos: 20-21. Pr: 0.9241") == (20, 0.9241)
    assert parse_cleavage("CS pos: 23-24") == (23, None)
    assert parse_cleavage(None) is None and parse_cleavage("garbage") is None
    today = {
        "sp": {
            "signalp_prediction": "SP",
            "signalp_probability": 0.97,
            "signalp_cleavage_site": "CS pos: 20-21. Pr: 0.9241",
        },
        "none": {
            "signalp_prediction": "OTHER",
            "signalp_probability": 0.01,
            "signalp_cleavage_site": None,
        },
    }
    store = LayerStore(tmp_path)
    write_module_layers("signalp", today, store, "chunk_0")
    pep = store.features("signalp", "peptide", "sp").features
    assert pep[["start", "end", "type", "score"]].values.tolist() == [[0, 20, "SP", 0.97]]
    assert pep["attrs"].iloc[0] == {"cleavage_probability": 0.9241}
    assert store.features("signalp", "peptide", "none").features.empty
    assert store.status("signalp", "peptide", "none") == OK
    for key, value in today.items():  # the scalar call reads back unchanged
        assert SignalP.from_layers(store, key, "") == value


def test_biophysics_positions_agree_with_its_scalars(tmp_path: Path) -> None:
    from swissisoform.config import PipelineConfig
    from swissisoform.layers.protein import write_module_layers
    from swissisoform.modules.biophysics import BiophysicsModule

    seq = "MSSSSSSQQQQQQQQAGAGAGAGAGAGKRDEWLLIVFPPPPGHN" * 2
    today = BiophysicsModule(PipelineConfig()).annotate(seq)
    store = LayerStore(tmp_path)
    write_module_layers("biophysics", {"h": today}, store, "chunk_0", {"h": seq})
    td = store.track("biophysics", "residue", "h")
    assert td.values.shape == (len(seq), 4)
    assert round(float(np.nanmean(td.column("hydropathy"))), 4) == today["gravy"]
    assert round(float(np.nanmean(td.column("disorder"))), 4) == today["disorder"]
    regions = store.features("biophysics", "regions", "h", Interval("protein", "h", 0, len(seq)))
    lcr = regions.features[regions.features["type"] == "low_complexity"]
    covered = aggregate(
        FeatureData(lcr, "biophysics", OK, regions.interval), 0, len(seq), "coverage"
    )
    assert round(covered / len(seq), 4) == today["fraction_lcr"]
    homo = regions.features[regions.features["type"] == "homopolymer"]
    assert int((homo["end"] - homo["start"]).max()) == today["longest_homopolymer"]


def test_frameshift_events_agree_with_the_count() -> None:
    import random

    from swissisoform.conservation_frame.frame import (
        _count_frameshifts,
        _indel_runs,
        analyze_species,
    )

    rng = random.Random(0)
    for _ in range(300):
        n = rng.randint(1, 40)
        ref = "".join(rng.choice("ACGT--") for _ in range(n))
        tgt = "".join(rng.choice("ACGT--") for _ in range(n))
        runs = _indel_runs(ref, tgt)
        assert sum(length % 3 != 0 for _, _, length in runs) == _count_frameshifts(ref, tgt)
    # the target deletes one base at ref offset 4 and has a stop (TAG) in codon 3
    r = analyze_species("x", "ATGAAACCCGGGTAA", "ATGA-ACCCTAGTAA")
    types = {e["type"]: e for e in r.events}
    assert types["del_frameshift"]["start"] == 4 and types["del_frameshift"]["end"] == 5
    assert r.n_frameshifts == 1


def test_tracks_and_pairs_read_from_every_root(tmp_path: Path) -> None:
    unit = LayerStore(tmp_path / "biophysics_chunk_0")
    unit.write_tracks(
        "biophysics", "residue", "chunk_0", {"h1": np.arange(6.0).reshape(3, 2)}, ["a", "b"]
    )
    unit.write_pair("fold", "pae", "h1", np.eye(3))

    store = LayerStore(tmp_path / "layers", extra_roots=[tmp_path / "biophysics_chunk_0"])
    np.testing.assert_array_equal(
        store.track("biophysics", "residue", "h1").values, np.arange(6.0).reshape(3, 2)
    )
    np.testing.assert_array_equal(store.pair("fold", "pae", "h1").values, np.eye(3))


def test_tracks_keep_integer_columns_and_one_file_per_unit(tmp_path: Path) -> None:
    store = LayerStore(tmp_path)
    tracks = {f"h{i}": np.full((i + 1, 1), i, dtype=np.int32) for i in range(5)}
    store.write_tracks("sae", "feature_idx", "chunk_0", tracks, ["k0"])
    assert [f.name for f in (tmp_path / "sae" / "feature_idx").iterdir()] == ["chunk_0.parquet"]
    td = store.track("sae", "feature_idx", "h3")
    assert td.values.dtype == np.int32 and td.values.tolist() == [[3]] * 4


def test_rows_for_a_key_keep_the_columns_of_parts_without_it(tmp_path: Path) -> None:
    a, b = LayerStore(tmp_path / "a"), LayerStore(tmp_path / "b")
    a.write_rows("m", "scalars", "chunk_0", pd.DataFrame([{"key": "h1", "x": 1}]))
    b.write_rows("m", "scalars", "chunk_1", pd.DataFrame([{"key": "h2", "x": 2, "y": 0.5}]))
    store = LayerStore(tmp_path / "a", extra_roots=[tmp_path / "b"])
    got = store.rows("m", "scalars", ["h1"])
    assert list(got.columns) == ["key", "x", "y"] and got["x"].tolist() == [1]
    assert pd.isna(store.scalars("m", "scalars", "h1").get("y"))


def _units(tmp_path: Path) -> list[Path]:
    """Two units' roots holding every shape: features, scalars, status, tracks, genome, pair."""
    roots = []
    for i, key in enumerate(["h2", "h1"]):
        root = tmp_path / f"unit_{i}"
        u = LayerStore(root)
        u.write_rows(
            "motifs",
            "hits",
            f"chunk_{i}",
            pd.DataFrame(
                [
                    {
                        "key": key,
                        "start": 5,
                        "end": 9,
                        "type": "motif",
                        "name": "b",
                        "score": None,
                        "attrs": {"n": i},
                    },
                    {
                        "key": key,
                        "start": 1,
                        "end": 4,
                        "type": "motif",
                        "name": "a",
                        "score": 0.5,
                        "attrs": {},
                    },
                ]
            ),
        )
        u.write_rows("motifs", "flags", f"chunk_{i}", pd.DataFrame([{"key": key, "RG_rich": i}]))
        u.write_status("motifs", f"chunk_{i}", [(key, "hits", OK), (key, "flags", OK)])
        u.write_tracks(
            "biophysics", "residue", f"chunk_{i}", {key: np.arange(4.0 + i)}, ["hydropathy"]
        )
        u.write_genome_track(
            "conservation",
            "bases",
            "chr1",
            [(10 * i, 10 * i + 6)],
            np.arange(6.0)[:, None] + i,
            ["phylop"],
        )
        u.write_status("conservation", f"shard_{i}", [("chr1", "bases", OK)])
        u.write_pair("fold", "pae", key, np.full((2, 2), float(i)))
        roots.append(root)
    return roots


def test_consolidated_store_reads_what_the_unit_roots_read(tmp_path: Path) -> None:
    roots = _units(tmp_path)
    units = LayerStore(roots[0], extra_roots=roots[1:])
    manifest = units.consolidate(tmp_path / "layers")
    one = LayerStore(tmp_path / "layers")

    for key in ("h1", "h2", "missing"):
        pd.testing.assert_frame_equal(
            one.features("motifs", "hits", key).features,
            units.features("motifs", "hits", key).features,
        )
        assert (
            one.scalars("motifs", "flags", key).values.to_dict()
            == units.scalars("motifs", "flags", key).values.to_dict()
        )
        assert one.status("motifs", "hits", key) == units.status("motifs", "hits", key)
        a, b = one.track("biophysics", "residue", key), units.track("biophysics", "residue", key)
        assert (a is None) == (b is None)
        if a is not None:
            np.testing.assert_array_equal(a.values, b.values)
            np.testing.assert_array_equal(
                one.pair("fold", "pae", key).values, units.pair("fold", "pae", key).values
            )
    np.testing.assert_array_equal(
        one.genome_track("conservation", "bases", "chr1", 0, 20).values,
        units.genome_track("conservation", "bases", "chr1", 0, 20).values,
    )
    assert [f.name for f in (tmp_path / "layers" / "motifs" / "hits").iterdir()] == ["all.parquet"]
    assert manifest == json.loads((tmp_path / "layers" / "layers.json").read_text())
    assert manifest["motifs/hits"] == {
        "shape": "feature",
        "columns": ["start", "end", "type", "name", "score", "attrs"],
        "n_rows": 4,
        "n_keys": 2,
        "key_space": "protein",
        "description": "regex motif matches",
        "units": None,
    }
    assert {k: v["shape"] for k, v in manifest.items()} == {
        "biophysics/residue": "track",
        "conservation/bases": "genome_track",
        "fold/pae": "pair",
        "motifs/flags": "scalar",
        "motifs/hits": "feature",
    }


def test_consolidating_overlapping_genome_units_gives_their_union(tmp_path: Path) -> None:
    a, b = LayerStore(tmp_path / "s0"), LayerStore(tmp_path / "s1")
    a.write_genome_track("c", "bases", "chr1", [(0, 5), (20, 23)], np.arange(8.0)[:, None], ["x"])
    b.write_genome_track("c", "bases", "chr1", [(3, 9)], np.arange(3.0, 9.0)[:, None], ["x"])
    units = LayerStore(tmp_path / "s0", extra_roots=[tmp_path / "s1"])
    units.consolidate(tmp_path / "layers")
    one = LayerStore(tmp_path / "layers").genome_track("c", "bases", "chr1", 0, 25)
    np.testing.assert_array_equal(
        one.values, units.genome_track("c", "bases", "chr1", 0, 25).values
    )
    with np.load(tmp_path / "layers" / "c" / "bases" / "chr1.npz") as z:
        assert z["starts"].tolist() == [0, 20] and z["ends"].tolist() == [9, 23]
