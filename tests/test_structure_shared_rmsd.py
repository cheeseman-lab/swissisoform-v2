"""Tests for the P2 shared-region Cα RMSD metric + evidence criterion.

Three layers, no GPU / no real CIFs:

- ``_kabsch_rmsd`` — pure numpy; rigid transforms → 0, internal perturbation → >0.
- ``compare_structures`` shared-region block — the CIF parsers are monkeypatched
  to hand back controlled Cα coordinates so the pairing math + status logic is
  exercised directly.
- ``p2_shared_rmsd.score`` — the full tri-state matrix over a synthetic
  ``structure`` annotation dict.
"""

from __future__ import annotations

import numpy as np
import pytest

from swissisoform.config import ScoringConfig
from swissisoform.evidence import p2_shared_rmsd
from swissisoform.structure import compare as C

# ---------------------------------------------------------------------------
# _kabsch_rmsd
# ---------------------------------------------------------------------------


class TestKabsch:
    def test_identical_is_zero(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(30, 3))
        assert C._kabsch_rmsd(x, x) == pytest.approx(0.0, abs=1e-9)

    def test_rigid_transform_is_zero(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(25, 3))
        theta = 0.9
        rot = np.array(
            [
                [np.cos(theta), -np.sin(theta), 0],
                [np.sin(theta), np.cos(theta), 0],
                [0, 0, 1],
            ]
        )
        y = x @ rot.T + np.array([10.0, -4.0, 7.0])  # rotate + translate
        assert C._kabsch_rmsd(x, y) == pytest.approx(0.0, abs=1e-9)

    def test_internal_perturbation_is_positive(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(20, 3))
        y = x.copy()
        y[0] += np.array([4.0, 0.0, 0.0])  # move one residue — real change
        assert C._kabsch_rmsd(x, y) > 0.5

    def test_shape_mismatch_returns_none(self):
        x = np.zeros((10, 3))
        assert C._kabsch_rmsd(x, x[:5]) is None

    def test_empty_returns_none(self):
        assert C._kabsch_rmsd(np.zeros((0, 3)), np.zeros((0, 3))) is None


# ---------------------------------------------------------------------------
# compare_structures — shared-region block (monkeypatched CIF parsers)
# ---------------------------------------------------------------------------


def _patch_coords(monkeypatch, can_xyz, can_seq, iso_xyz, iso_seq):
    """Make the (lazy) CIF parsers return controlled coords keyed by filename."""

    def fake_load(path):
        # Match the basename, not the full path — pytest tmp dirs derived from a
        # test name like "…canonical_tail" would otherwise collide on "canon".
        from pathlib import Path as _P

        return "canon" if _P(str(path)).name.startswith("canon") else "iso"

    def fake_ca(struct):
        if struct == "canon":
            return np.asarray(can_xyz, dtype=float), can_seq
        return np.asarray(iso_xyz, dtype=float), iso_seq

    monkeypatch.setattr(C, "_try_load_structure", fake_load)
    monkeypatch.setattr(C, "_ca_coords_and_seq", fake_ca)


@pytest.fixture
def cif_paths(tmp_path):
    can = tmp_path / "canon.cif"
    iso = tmp_path / "iso.cif"
    can.write_text("# stub\n")
    iso.write_text("# stub\n")
    return can, iso


class TestCompareStructuresShared:
    def test_extension_identical_shared_is_zero(self, monkeypatch, cif_paths):
        rng = np.random.default_rng(3)
        can = rng.normal(size=(12, 3)) * 5.0
        ext = rng.normal(size=(3, 3)) * 5.0
        iso = np.vstack([ext, can])  # extension: iso = ext + canonical body
        can_seq = "ACDEFGHIKLMN"
        iso_seq = "PQR" + can_seq
        _patch_coords(monkeypatch, can, can_seq, iso, iso_seq)

        out = C.compare_structures(
            cif_paths[0],
            cif_paths[1],
            diff_isoform_start=0,
            diff_isoform_end=3,
            orf_type="extended",
            diff_region_confidence="exact",
        )
        assert out["rmsd_shared_status"] == "ok"
        assert out["rmsd_shared"] == pytest.approx(0.0, abs=1e-6)
        assert out["shared_region_len"] == 12
        assert out["tm_score_shared"] == pytest.approx(1.0, abs=1e-3)

    def test_extension_perturbed_shared_is_positive(self, monkeypatch, cif_paths):
        rng = np.random.default_rng(4)
        can = rng.normal(size=(14, 3)) * 5.0
        ext = rng.normal(size=(2, 3)) * 5.0
        can_pert = can.copy()
        can_pert[0] += np.array([6.0, 0.0, 0.0])  # refolded residue in the shared body
        iso = np.vstack([ext, can_pert])
        can_seq = "ACDEFGHIKLMNPQ"
        iso_seq = "RS" + can_seq
        _patch_coords(monkeypatch, can, can_seq, iso, iso_seq)

        out = C.compare_structures(
            cif_paths[0],
            cif_paths[1],
            diff_isoform_end=2,
            orf_type="extended",
            diff_region_confidence="tail_verified",
        )
        assert out["rmsd_shared_status"] == "ok"
        assert out["rmsd_shared"] > 0.5
        assert out["shared_region_len"] == 14

    def test_truncation_pairs_canonical_tail(self, monkeypatch, cif_paths):
        rng = np.random.default_rng(5)
        can = rng.normal(size=(15, 3)) * 5.0
        iso = can[4:].copy()  # truncation: iso = canonical[4:]
        can_seq = "ACDEFGHIKLMNPQR"
        iso_seq = can_seq[4:]
        _patch_coords(monkeypatch, can, can_seq, iso, iso_seq)

        out = C.compare_structures(
            cif_paths[0],
            cif_paths[1],
            diff_canonical_start=0,
            diff_canonical_end=4,
            orf_type="truncated",
            diff_region_confidence="exact",
        )
        assert out["rmsd_shared_status"] == "ok"
        assert out["rmsd_shared"] == pytest.approx(0.0, abs=1e-6)
        assert out["shared_region_len"] == 11

    def test_initiator_met_truncation_drops_leading_M(self, monkeypatch, cif_paths):
        # Near-cognate truncation: iso = installed-M + canonical[k:]. The leading
        # M substitutes canonical[k - 1] (the shared region opens on it); the rest,
        # iso[1:] == canonical[k:], is byte-identical. The pairing must drop the
        # substituted junction and superpose iso[1:] onto canonical[k:] → RMSD ~0.
        rng = np.random.default_rng(8)
        can = rng.normal(size=(15, 3)) * 5.0
        k = 4
        diff_end = k - 1  # diff_canonical_end = len(can) - len(iso) = 15 - 12 = 3
        m_coord = rng.normal(size=(1, 3)) * 5.0  # installed Met, arbitrary position
        iso = np.vstack([m_coord, can[k:]])  # iso = M + canonical[k:]  (12 residues)
        can_seq = "ACDEFGHIKLMNPQR"
        iso_seq = "M" + can_seq[k:]  # leading M substitutes; downstream identical
        _patch_coords(monkeypatch, can, can_seq, iso, iso_seq)

        out = C.compare_structures(
            cif_paths[0],
            cif_paths[1],
            diff_canonical_start=0,
            diff_canonical_end=diff_end,
            orf_type="truncated",
            diff_region_confidence="initiator_met",  # verified tier
        )
        assert out["rmsd_shared_status"] == "ok"  # tier admitted
        assert out["rmsd_shared"] == pytest.approx(0.0, abs=1e-6)  # M dropped, not off-by-one
        assert out["shared_region_len"] == 11
        assert out["tm_score_shared"] == pytest.approx(1.0, abs=1e-3)

    def test_uorf_has_no_shared_region(self, monkeypatch, cif_paths):
        rng = np.random.default_rng(6)
        can = rng.normal(size=(10, 3))
        iso = rng.normal(size=(8, 3))
        _patch_coords(monkeypatch, can, "ACDEFGHIKL", iso, "ACDEFGHI")
        out = C.compare_structures(
            cif_paths[0],
            cif_paths[1],
            orf_type="uorf",
            diff_region_confidence="exact",
        )
        assert out["rmsd_shared_status"] == "no_shared_region"
        assert out["rmsd_shared"] is None

    def test_unverified_alignment_skipped(self, monkeypatch, cif_paths):
        rng = np.random.default_rng(7)
        can = rng.normal(size=(12, 3))
        iso = np.vstack([rng.normal(size=(3, 3)), can])
        _patch_coords(monkeypatch, can, "ACDEFGHIKLMN", iso, "PQRACDEFGHIKLMN")
        out = C.compare_structures(
            cif_paths[0],
            cif_paths[1],
            diff_isoform_end=3,
            orf_type="extended",
            diff_region_confidence="length_fallback",  # unverified tier
        )
        assert out["rmsd_shared_status"] == "unverified_alignment"
        assert out["rmsd_shared"] is None

    def test_too_short_shared_is_no_region(self, monkeypatch, cif_paths):
        # Only 2 shared residues — fewer than the 3 needed to superpose.
        can = np.zeros((2, 3))
        iso = np.vstack([np.ones((3, 3)), can])
        _patch_coords(monkeypatch, can, "AC", iso, "PQRAC")
        out = C.compare_structures(
            cif_paths[0],
            cif_paths[1],
            diff_isoform_end=3,
            orf_type="extended",
            diff_region_confidence="exact",
        )
        assert out["rmsd_shared_status"] == "no_shared_region"

    def test_missing_files_status_no_cache(self):
        out = C.compare_structures(None, None, orf_type="extended")
        assert out["rmsd_shared"] is None
        assert out["rmsd_shared_status"] == "no_cache"


# ---------------------------------------------------------------------------
# p2_shared_rmsd.score — tri-state matrix
# ---------------------------------------------------------------------------


class _FakeSite:
    def __init__(self, structure_ann):
        self.isoform_annotations = {"structure": structure_ann}


def _struct_ann(**over):
    base = {
        "status": "ok",
        "rmsd_shared_status": "ok",
        "rmsd_shared": 9.0,  # the single fit: context only, never scored
        "rmsd_shared_block_status": "ok",
        "rmsd_shared_block": 3.0,
        "shared_n_blocks": 2,
        "shared_block_frac": 0.8,
        "shared_block_len": 96,
        "shared_block_hits": [
            {"pos": 10, "end": 60, "n": 50, "rmsd": 3.0},
            {"pos": 70, "end": 115, "n": 46, "rmsd": 0.4},
        ],
        "tm_score_shared": 0.6,
        "shared_region_len": 120,
        "plddt_shared_mean_isoform": 0.85,
        "plddt_shared_mean_canonical": 0.82,
    }
    base.update(over)
    return base


class TestF7Score:
    cfg = ScoringConfig()

    def test_missing_annotation_is_none(self):
        site = _FakeSite(None)
        # isoform_annotations has {"structure": None} → _annotation returns None
        r = p2_shared_rmsd.score(site, self.cfg)
        assert r.value is None

    def test_bad_overall_status_is_none(self):
        for st in ("no_cache", "too_long", "failed", "uniform_plddt", "partial"):
            r = p2_shared_rmsd.score(_FakeSite(_struct_ann(status=st)), self.cfg)
            assert r.value is None, st

    def test_no_shared_region_is_none(self):
        r = p2_shared_rmsd.score(
            _FakeSite(
                _struct_ann(rmsd_shared_block_status="no_shared_region", rmsd_shared_block=None)
            ),
            self.cfg,
        )
        assert r.value is None

    def test_unverified_alignment_is_none(self):
        r = p2_shared_rmsd.score(
            _FakeSite(
                _struct_ann(
                    rmsd_shared_block_status="unverified_alignment", rmsd_shared_block=None
                )
            ),
            self.cfg,
        )
        assert r.value is None

    def test_too_short_is_none(self):
        r = p2_shared_rmsd.score(_FakeSite(_struct_ann(shared_region_len=10)), self.cfg)
        assert r.value is None
        assert "too short" in r.reason

    def test_low_coverage_is_none(self):
        ann = _struct_ann(shared_block_len=20, shared_block_frac=0.08, shared_region_len=245)
        r = p2_shared_rmsd.score(_FakeSite(ann), self.cfg)
        assert r.value is None
        assert "need 50%" in r.reason

    def test_a_long_region_with_one_small_block_is_none_not_false(self):
        # 40 aa compared out of 400: the rest may have lost confidence in one fold,
        # which can be the change itself, so a sub-threshold block says nothing.
        ann = _struct_ann(
            shared_block_len=40,
            shared_block_frac=0.10,
            shared_region_len=400,
            rmsd_shared_block=0.5,
        )
        assert p2_shared_rmsd.score(_FakeSite(ann), self.cfg).value is None

    def test_coverage_at_the_fraction_scores(self):
        at = _struct_ann(shared_block_len=60, shared_block_frac=0.5, shared_region_len=120)
        assert p2_shared_rmsd.score(_FakeSite(at), self.cfg).value is True
        low = _struct_ann(
            shared_block_len=60, shared_block_frac=0.5, shared_region_len=120, rmsd_shared_block=0.5
        )
        assert p2_shared_rmsd.score(_FakeSite(low), self.cfg).value is False

    def test_low_mean_plddt_no_longer_gates(self):
        ann = _struct_ann(plddt_shared_mean_isoform=0.55)
        assert p2_shared_rmsd.score(_FakeSite(ann), self.cfg).value is True

    def test_high_confidence_over_threshold_is_true(self):
        r = p2_shared_rmsd.score(_FakeSite(_struct_ann(rmsd_shared_block=3.0)), self.cfg)
        assert r.value is True
        assert "1 of 2 shared rigid block(s) refold" in r.reason
        assert "isoform 10-60 (3.00 Å, 50 aa)" in r.reason
        assert "70-115" not in r.reason  # the block under the cutoff is not named

    def test_every_refolded_block_is_named(self):
        hits = [
            {"pos": 10, "end": 60, "n": 50, "rmsd": 2.6},
            {"pos": 70, "end": 115, "n": 46, "rmsd": 2.1},
            {"pos": 120, "end": 160, "n": 41, "rmsd": 0.4},
        ]
        ann = _struct_ann(rmsd_shared_block=2.6, shared_block_hits=hits, shared_n_blocks=3)
        r = p2_shared_rmsd.score(_FakeSite(ann), self.cfg)
        assert r.value is True and "2 of 3 shared rigid block(s) refold" in r.reason
        assert "isoform 10-60 (2.60 Å" in r.reason and "isoform 70-115 (2.10 Å" in r.reason
        assert "120-160" not in r.reason

    def test_high_confidence_under_threshold_is_false(self):
        hits = [{"pos": 10, "end": 60, "n": 50, "rmsd": 0.8}]
        ann = _struct_ann(rmsd_shared_block=0.8, shared_block_hits=hits)
        r = p2_shared_rmsd.score(_FakeSite(ann), self.cfg)
        assert r.value is False
        assert r.reason.startswith("no shared rigid block refolds: largest Cα RMSD 0.80 Å")

    def test_scores_the_block_rmsd_not_the_single_fit(self):
        ann = _struct_ann(
            rmsd_shared=12.0,
            rmsd_shared_block=0.5,
            shared_block_hits=[{"pos": 10, "end": 60, "n": 50, "rmsd": 0.5}],
        )
        assert p2_shared_rmsd.score(_FakeSite(ann), self.cfg).value is False

    def test_no_pae_or_no_rigid_block_is_none(self):
        for st in ("no_pae", "no_rigid_block"):
            ann = _struct_ann(rmsd_shared_block_status=st, rmsd_shared_block=None)
            r = p2_shared_rmsd.score(_FakeSite(ann), self.cfg)
            assert r.value is None and st in r.reason

    def test_name_is_stable(self):
        r = p2_shared_rmsd.score(_FakeSite(_struct_ann()), self.cfg)
        assert r.name == "P2_shared_structural_change"
