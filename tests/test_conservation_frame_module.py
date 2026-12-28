"""Tests for the ConservationFrameModule SiteModule wrapper."""

from __future__ import annotations

from swissisoform.config import ConservationConfig, PipelineConfig
from swissisoform.conservation_frame.module import (
    ConservationFrameModule,
    _Hal2mafFailed,
    _revcomp_maf,
)
from swissisoform.models import ORFType, TranslationInitiationSite


def _tis(strand: str = "+") -> TranslationInitiationSite:
    return TranslationInitiationSite(
        tis_id="test",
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


class TestNotRun:
    def test_no_config(self):
        cfg = PipelineConfig(conservation=None)
        mod = ConservationFrameModule(cfg)
        out = mod.annotate_site(_tis())
        assert out["summary"]["status"] == "not_run"
        assert out["primate_frac_intact"] is None

    def test_missing_hal(self, tmp_path):
        cfg = PipelineConfig(
            conservation=ConservationConfig(hal_path=tmp_path / "nope.hal"),
        )
        mod = ConservationFrameModule(cfg)
        out = mod.annotate_site(_tis())
        assert out["summary"]["status"] == "not_run"


class TestRequiresSkeleton:
    def test_no_skeleton(self, monkeypatch, tmp_path):
        # Force module to think it's available, then give a TIS with no
        # orf_exons so it short-circuits on skeleton-missing.
        fake_hal = tmp_path / "fake.hal"
        fake_hal.write_bytes(b"")
        cfg = PipelineConfig(conservation=ConservationConfig(hal_path=fake_hal))
        mod = ConservationFrameModule(cfg)
        monkeypatch.setattr(mod, "_available", True)

        out = mod.annotate_site(_tis())
        assert out["summary"]["status"] == "no_skeleton"

    def test_no_unique_region(self, monkeypatch, tmp_path):
        fake_hal = tmp_path / "fake.hal"
        fake_hal.write_bytes(b"")
        cfg = PipelineConfig(conservation=ConservationConfig(hal_path=fake_hal))
        mod = ConservationFrameModule(cfg)
        monkeypatch.setattr(mod, "_available", True)

        site = _tis()
        # Make iso == canonical so unique region is empty
        site.orf_exons = [(1000, 1030)]
        site.canonical_orf_exons = [(1000, 1030)]
        out = mod.annotate_site(site)
        assert out["summary"]["status"] == "no_unique_region"


class TestMetadata:
    def test_module_name(self):
        assert ConservationFrameModule.MODULE_NAME == "conservation_frame"

    def test_scope(self):
        assert ConservationFrameModule.SCOPE == "C"

    def test_output_columns(self):
        cols = ConservationFrameModule.OUTPUT_COLUMNS
        assert "conservation_primate_frac_intact" in cols
        assert "conservation_mammalian_frac_intact" in cols
        assert "conservation_frame_summary" in cols


class TestDeepestIntact:
    """End-to-end: tree supplied via config, alignment faked via monkeypatch."""

    def test_picks_deepest_intact_species(self, monkeypatch, tmp_path):
        newick = "(((hg38,panTro6)hominid,(rheMac10,calJac4)simian)primate,mm10)euarchontoglires;"
        fake_hal = tmp_path / "fake.hal"
        fake_hal.write_bytes(b"")
        cfg = PipelineConfig(
            conservation=ConservationConfig(
                hal_path=fake_hal,
                hal_tree_newick=newick,
                primate_species=["panTro6", "rheMac10", "calJac4"],
                mammalian_species=["panTro6", "rheMac10", "mm10"],
            ),
        )
        mod = ConservationFrameModule(cfg)
        monkeypatch.setattr(mod, "_available", True)

        # Fake alignment: every species has an intact ATG-anchored ORF.
        ref = "ATGAAACCCGGGTAA"

        def fake_fetch(chrom, intervals, strand):
            return ref, {sp: ref for sp in ("panTro6", "rheMac10", "calJac4", "mm10")}

        monkeypatch.setattr(mod, "_fetch_alignment", fake_fetch)

        site = _tis()
        site.orf_exons = [(1000, 1030)]
        site.canonical_orf_exons = [(1050, 1080)]  # disjoint → unique = site.orf_exons
        out = mod.annotate_site(site)

        # Primate list: deepest should be rheMac10 or calJac4 (both depth 2)
        assert out["primate_deepest_species"] in {"rheMac10", "calJac4"}
        assert out["primate_max_depth"] == 2
        # Mammalian list: mm10 is the outgroup (depth 3 in this tree)
        assert out["mammalian_deepest_species"] == "mm10"
        assert out["mammalian_max_depth"] == 3
        assert out["summary"]["tree_loaded"] is True

    def _mod_and_site(self, monkeypatch, tmp_path):
        fake_hal = tmp_path / "fake.hal"
        fake_hal.write_bytes(b"")
        cfg = PipelineConfig(
            conservation=ConservationConfig(
                hal_path=fake_hal,
                primate_species=["panTro6", "rheMac10"],
                mammalian_species=["mm10"],
            ),
        )
        mod = ConservationFrameModule(cfg)
        monkeypatch.setattr(mod, "_available", True)
        ref = "ATGAAACCCGGGTAA"
        monkeypatch.setattr(
            mod,
            "_fetch_alignment",
            lambda chrom, intervals, strand: (
                ref,
                {sp: ref for sp in ("panTro6", "rheMac10", "mm10")},
            ),
        )
        site = _tis()
        site.orf_exons = [(1000, 1030)]
        return mod, site

    def _scored(self, mod, monkeypatch) -> list:
        """Record the intervals each ``_score_region`` call scores."""
        calls, score = [], mod._score_region

        def spy(chrom, intervals, strand, log_key=None):
            calls.append(intervals)
            return score(chrom, intervals, strand, log_key=log_key)

        monkeypatch.setattr(mod, "_score_region", spy)
        return calls

    def test_extension_baseline_is_the_shared_region(self, monkeypatch, tmp_path):
        """Extension: the unique region against the canonical ORF it extends."""
        mod, site = self._mod_and_site(monkeypatch, tmp_path)
        calls = self._scored(mod, monkeypatch)
        site.orf_exons, site.canonical_orf_exons = [(1000, 1060)], [(1030, 1060)]
        out = mod.annotate_site(site)
        assert calls == [[(1000, 1030)], [(1030, 1060)]]
        assert out["primate_frac_intact"] is not None
        assert out["primate_shared_frac_intact"] is not None
        assert out["mammalian_shared_frac_intact"] is not None
        assert out["summary"]["shared_status"] == "ok"
        assert out["summary"]["shared_region_nt"] == 30

    def test_truncation_baseline_is_the_whole_truncated_orf(self, monkeypatch, tmp_path):
        """Truncation: the lost region against the truncated ORF, all of it shared."""
        mod, site = self._mod_and_site(monkeypatch, tmp_path)
        calls = self._scored(mod, monkeypatch)
        site.orf_type = ORFType.TRUNCATED
        site.orf_exons, site.canonical_orf_exons = [(1030, 1060)], [(1000, 1060)]
        out = mod.annotate_site(site)
        assert calls == [[(1000, 1030)], [(1030, 1060)]]
        assert out["summary"]["unique_space"] == "canonical"
        assert out["summary"]["shared_status"] == "ok"

    def test_separate_orf_has_no_baseline(self, monkeypatch, tmp_path):
        mod, site = self._mod_and_site(monkeypatch, tmp_path)
        site.orf_type = ORFType.UORF
        site.canonical_orf_exons = [(1050, 1080)]
        out = mod.annotate_site(site)
        assert out["primate_frac_intact"] is not None
        assert out["primate_shared_frac_intact"] is None
        assert out["summary"]["shared_status"] == "no_shared_region"

    def test_shared_twins_none_without_canonical_exons(self, monkeypatch, tmp_path):
        """No canonical skeleton → shared twins are None, but unique still scores."""
        mod, site = self._mod_and_site(monkeypatch, tmp_path)
        site.canonical_orf_exons = []
        out = mod.annotate_site(site)
        assert out["primate_frac_intact"] is not None
        assert out["primate_shared_frac_intact"] is None
        assert out["summary"]["shared_status"] == "no_skeleton"

    def test_no_tree_leaves_deepest_none(self, monkeypatch, tmp_path):
        fake_hal = tmp_path / "fake.hal"
        fake_hal.write_bytes(b"")
        cfg = PipelineConfig(conservation=ConservationConfig(hal_path=fake_hal))
        mod = ConservationFrameModule(cfg)
        monkeypatch.setattr(mod, "_available", True)

        ref = "ATGAAATAA"
        monkeypatch.setattr(
            mod,
            "_fetch_alignment",
            lambda c, i, s: (ref, {"panTro6": ref}),
        )

        site = _tis()
        site.orf_exons = [(1000, 1009)]
        site.canonical_orf_exons = [(2000, 2009)]
        out = mod.annotate_site(site)
        assert out["primate_deepest_species"] is None
        assert out["primate_max_depth"] is None
        assert out["summary"]["tree_loaded"] is False


class TestRevcomp:
    def test_roundtrip(self):
        assert _revcomp_maf("ATGC") == "GCAT"

    def test_preserves_gaps(self):
        assert _revcomp_maf("AT-GC") == "GC-AT"

    def test_lowercase(self):
        assert _revcomp_maf("atGc") == "gCat"


def test_frame_from_layers_matches_the_module(monkeypatch, tmp_path):
    """Compare's dict, rebuilt from the layers, equals the module's for every outcome."""
    from swissisoform.layers import LayerStore
    from swissisoform.layers.frame import FrameLayer, frame_layers

    newick = "(((hg38,panTro6)hominid,(rheMac10,calJac4)simian)primate,mm10)euarchontoglires;"
    fake_hal = tmp_path / "fake.hal"
    fake_hal.write_bytes(b"")
    cfg = PipelineConfig(
        conservation=ConservationConfig(
            hal_path=fake_hal,
            hal_tree_newick=newick,
            primate_species=["panTro6", "rheMac10", "calJac4"],
            mammalian_species=["panTro6", "rheMac10", "mm10"],
        ),
    )
    mod = ConservationFrameModule(cfg)
    monkeypatch.setattr(mod, "_available", True)
    ref = "ATGAAACCCGGGTAA"
    aligned = {
        "panTro6": ref,
        "rheMac10": "ATGAAAC-CGGGTAA",  # frameshift
        "calJac4": "ATGAAATAAGGGTAA",  # premature stop
        "mm10": "---------------",  # unaligned
    }

    def fake_fetch(chrom, intervals, strand):
        # The shared region of site 2 and the unique region of site 5 have no alignment;
        # hal2maf fails over the shared region of site 6 and the unique region of site 7.
        if intervals in ([(7030, 7060)], [(8000, 8030)]):
            raise _Hal2mafFailed("chr1")
        missing = ([(5030, 5060)], [(6000, 6030)])
        return (None, {}) if intervals in missing else (ref, aligned)

    monkeypatch.setattr(mod, "_fetch_alignment", fake_fetch)
    sites = []
    for i, (orf, canon) in enumerate(
        [
            ([(1000, 1060)], [(1030, 1060)]),  # ok, shared ok
            ([(2000, 2030)], []),  # ok, no canonical skeleton
            ([(5000, 5060)], [(5030, 5060)]),  # ok, shared no_alignment
            ([], [(3050, 3080)]),  # no_skeleton
            ([(4000, 4030)], [(4000, 4030)]),  # no_unique_region
            ([(6000, 6030)], [(6050, 6080)]),  # no_alignment
            ([(7000, 7060)], [(7030, 7060)]),  # ok, shared hal2maf_failed
            ([(8000, 8030)], [(8050, 8080)]),  # hal2maf_failed
        ]
    ):
        s = _tis()
        s.tis_id = f"tis{i}"
        s.orf_exons, s.canonical_orf_exons = orf, canon
        sites.append(s)
    want = frame_layers(mod, sites, LayerStore(tmp_path / "layers"), "shard_0")
    layer = FrameLayer(LayerStore(tmp_path / "layers"))
    for s in sites:
        assert layer.annotate_site(s) == want[s.tis_id], s.tis_id
    assert {w["summary"]["status"] for w in want.values()} == {
        "ok",
        "no_skeleton",
        "no_unique_region",
        "no_alignment",
        "hal2maf_failed",
    }
    assert want["tis6"]["summary"]["shared_status"] == "hal2maf_failed"
    assert want["tis6"]["primate_shared_frac_intact"] is None
    assert want["tis2"]["summary"]["shared_status"] == "no_alignment"
    assert layer.region_status("tis6", "shared") == "hal2maf_failed"
    assert layer.region_status("tis2", "shared") == "no_alignment"


def test_frame_layers_keep_the_species_tree(tmp_path):
    """The run row keeps the Newick the depths came from, beside the HAL and the depths."""
    import json

    import pandas as pd

    from swissisoform.layers import LayerStore
    from swissisoform.layers.frame import MODULE, FrameLayer, frame_layers

    newick = "(((hg38,panTro6)hominid,(rheMac10,calJac4)simian)primate,mm10)euarchontoglires;"
    fake_hal = tmp_path / "fake.hal"
    fake_hal.write_bytes(b"")
    cfg = PipelineConfig(conservation=ConservationConfig(hal_path=fake_hal, hal_tree_newick=newick))
    mod = ConservationFrameModule(cfg)
    assert mod.newick == newick
    store = LayerStore(tmp_path / "with_tree")
    frame_layers(mod, [], store, "shard_0")
    meta = store.scalars(MODULE, "meta", "run").values
    assert sorted(meta.index) == ["depth_map", "hal_path", "newick"]
    assert meta["newick"] == newick
    assert meta["hal_path"] == mod.hal_path
    assert (
        json.loads(meta["depth_map"])
        == mod.depth_map
        == {"hg38": 0, "panTro6": 1, "rheMac10": 2, "calJac4": 2, "mm10": 3}
    )
    assert FrameLayer(store).newick == newick

    # No tree: no Newick, as there are no depths.
    bare = ConservationFrameModule(PipelineConfig(conservation=ConservationConfig()))
    assert bare.newick is None and bare.depth_map == {}
    store = LayerStore(tmp_path / "without_tree")
    frame_layers(bare, [], store, "shard_0")
    assert FrameLayer(store).newick is None

    # A tree the reference genome isn't a leaf of (hal_ref_genome and the HAL
    # disagree on its name) builds no depths, so it keeps no Newick either --
    # otherwise the site draws a tree with no reference while every metric on the
    # same run reports no tree at all.
    mismatched = ConservationFrameModule(
        PipelineConfig(
            conservation=ConservationConfig(
                hal_path=fake_hal, hal_tree_newick=newick, hal_ref_genome="Homo_sapiens"
            )
        )
    )
    assert mismatched.depth_map == {}
    assert mismatched.newick is None
    store = LayerStore(tmp_path / "ref_not_in_tree")
    frame_layers(mismatched, [], store, "shard_0")
    assert FrameLayer(store).newick is None

    # A store written before the Newick was kept reads as no tree.
    old = LayerStore(tmp_path / "old")
    old_meta = pd.DataFrame([{"key": "run", "hal_path": None, "depth_map": "{}"}])
    old.write_rows(MODULE, "meta", "shard_0", old_meta)
    assert FrameLayer(old).newick is None
