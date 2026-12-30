"""Rigid blocks (``structure.rigid``), their layer, and the per-block shared RMSD."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from swissisoform.layers import NO_DATA, NOT_RUN, OK, LayerStore
from swissisoform.layers.rigid import block_runs, read_rigid, write_rigid
from swissisoform.structure import compare as C
from swissisoform.structure.rigid import _merge_confident, rigid_blocks

# ---------------------------------------------------------------------------
# rigid_blocks: one structure's pLDDT + PAE -> blocks
# ---------------------------------------------------------------------------


def _domains(spans: list[tuple[int, int]], length: int, *, inter: float = 25.0):
    """pLDDT and PAE for rigid domains at *spans*; everything else a disordered linker."""
    plddt = np.full(length, 0.4)
    pae = np.full((length, length), inter)
    for a, b in spans:
        plddt[a:b] = 0.9
        pae[a:b, a:b] = 1.0
    return plddt, pae


def test_three_domains_with_disordered_linkers_give_three_blocks() -> None:
    plddt, pae = _domains([(0, 30), (35, 65), (70, 90)], 90)
    blocks = rigid_blocks(plddt, pae)
    assert blocks == [list(range(0, 30)), list(range(35, 65)), list(range(70, 90))]


def test_domains_with_a_confident_interface_are_one_block() -> None:
    plddt, pae = _domains([(0, 30), (35, 65)], 65)
    pae[0:30, 35:65] = pae[35:65, 0:30] = 3.0  # placement of A against B is confident
    assert rigid_blocks(plddt, pae) == [list(range(0, 30)) + list(range(35, 65))]


def _linked(a: int = 40, linker: int = 20, b: int = 40, *, near: float = 4.0):
    """Domains A and B with a confident linker between them: A-L and L-B low, A-B high."""
    n = a + linker + b
    pae = np.full((n, n), 25.0)
    spans = [(0, a), (a, a + linker), (a + linker, n)]
    for lo, hi in spans:
        pae[lo:hi, lo:hi] = 1.0
    (a0, a1), (l0, l1), (b0, b1) = spans
    pae[a0:a1, l0:l1] = pae[l0:l1, a0:a1] = near
    pae[l0:l1, b0:b1] = pae[b0:b1, l0:l1] = near
    return np.full(n, 0.9), pae, spans


def test_a_linker_confident_about_two_domains_does_not_join_them() -> None:
    """Reviewer's case: A+linker and linker+B pass, but A-B is high, so A and B stay apart."""
    _, pae, spans = _linked()
    communities = [list(range(lo, hi)) for lo, hi in spans]
    groups = _merge_confident(communities, np.maximum(pae, pae.T), 5.0)
    assert len(groups) == 2
    a, b = set(communities[0]), set(communities[2])
    assert not any(a <= set(g) and b <= set(g) for g in groups)


def test_rigid_blocks_never_put_both_domains_in_one_block() -> None:
    plddt, pae, spans = _linked()
    a, b = set(range(*spans[0])), set(range(*spans[2]))
    for blk in rigid_blocks(plddt, pae):
        assert not (a & set(blk) and b & set(blk))


def test_merging_is_checked_against_the_merged_group() -> None:
    """Three mutually confident pieces still merge into one, whatever the order."""
    pae = np.full((90, 90), 3.0)
    communities = [list(range(0, 30)), list(range(30, 60)), list(range(60, 90))]
    assert sorted(map(sorted, _merge_confident(communities, pae, 5.0))) == [list(range(90))]


def test_a_rigid_protein_is_not_split_by_modularity() -> None:
    rng = np.random.default_rng(0)
    pae = rng.uniform(0.5, 3.0, size=(200, 200))  # every pair confident
    assert rigid_blocks(np.full(200, 0.95), pae) == [list(range(200))]


def test_plddt_floor_and_min_block() -> None:
    plddt, pae = _domains([(0, 30), (40, 50)], 60)
    plddt[0:5] = 0.5  # below the floor: out of every block
    assert rigid_blocks(plddt, pae) == [list(range(5, 30))]  # the 10-residue domain is too small


def test_a_chain_of_locally_confident_residues_is_not_a_block() -> None:
    """A band along the PAE diagonal: each residue sure only of its neighbours."""
    n = 60
    i = np.arange(n)
    pae = np.where(np.abs(i[:, None] - i[None, :]) <= 3, 1.0, 25.0)
    assert rigid_blocks(np.full(n, 0.8), pae) == []


def test_no_pae_or_mismatched_shapes_is_none() -> None:
    assert rigid_blocks(np.ones(10), None) is None
    assert rigid_blocks(np.ones(10), np.ones((9, 9))) is None


def test_asymmetric_pae_needs_both_directions() -> None:
    plddt, pae = _domains([(0, 30), (35, 65)], 65)
    pae[0:30, 35:65] = 2.0  # one direction confident, the other not
    assert len(rigid_blocks(plddt, pae)) == 2


# ---------------------------------------------------------------------------
# the rigid layer
# ---------------------------------------------------------------------------


def test_block_runs() -> None:
    assert block_runs([0, 1, 2, 5, 6, 9]) == [(0, 3), (5, 7), (9, 10)]


def test_layer_round_trip(tmp_path: Path) -> None:
    plddt, pae = _domains([(0, 25), (30, 55)], 60)
    pae[0:25, 30:55] = pae[30:55, 0:25] = 2.0  # one block with a gap
    np.save(tmp_path / "pae.npy", pae)
    folds = {
        "h1": {"confidence": {"plddt": plddt.tolist()}, "pae_path": str(tmp_path / "pae.npy")},
        "h2": {"confidence": {"plddt": plddt.tolist()}, "pae_path": None},  # no PAE
    }
    store = LayerStore(tmp_path / "store")
    assert write_rigid(["h1", "h2", "h3"], folds.get, store, "chunk_0") == 2

    store = LayerStore(tmp_path / "store")
    assert read_rigid(store, "h1") == [list(range(0, 25)) + list(range(30, 55))]
    assert store.status("rigid", "blocks", "h1") == OK
    assert read_rigid(store, "h2") is None and store.status("rigid", "blocks", "h2") == NO_DATA
    assert read_rigid(store, "h3") is None and store.status("rigid", "blocks", "h3") == NOT_RUN


# ---------------------------------------------------------------------------
# compare_structures: per-block shared RMSD
# ---------------------------------------------------------------------------


def _rot(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _compare(monkeypatch, tmp_path, can, iso, can_blocks, iso_blocks, ext=0):
    """Extension pairing: iso = ext residues + the canonical body."""
    for name in ("canon.cif", "iso.cif"):
        (tmp_path / name).write_text("# stub\n")
    monkeypatch.setattr(C, "_try_load_structure", lambda p: Path(str(p)).name)
    monkeypatch.setattr(
        C,
        "_ca_coords_and_seq",
        lambda s: (
            np.asarray(can if s == "canon.cif" else iso, float),
            "A" * len(can if s == "canon.cif" else iso),
        ),
    )
    return C.compare_structures(
        tmp_path / "canon.cif",
        tmp_path / "iso.cif",
        diff_isoform_start=0,
        diff_isoform_end=ext,
        orf_type="extended",
        diff_region_confidence="exact",
        canonical_blocks=can_blocks,
        isoform_blocks=iso_blocks,
        min_block=20,
    )


@pytest.fixture
def two_domains():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(30, 3)) * 5.0
    b = rng.normal(size=(30, 3)) * 5.0 + np.array([40.0, 0, 0])
    return a, b


def test_hinge_motion_is_not_a_refold(monkeypatch, tmp_path, two_domains) -> None:
    a, b = two_domains
    can = np.vstack([a, b])
    iso_body = np.vstack([a, (b - b.mean(0)) @ _rot(1.2).T + b.mean(0) + 15.0])  # B swings
    ext = np.zeros((5, 3))
    iso = np.vstack([ext, iso_body])
    blocks_can = [list(range(30)), list(range(30, 60))]
    blocks_iso = [list(range(5, 35)), list(range(35, 65))]
    out = _compare(monkeypatch, tmp_path, can, iso, blocks_can, blocks_iso, ext=5)
    assert out["rmsd_shared"] > 5.0  # the single fit sees the hinge
    assert out["rmsd_shared_block"] == pytest.approx(0.0, abs=1e-6)
    assert out["shared_n_blocks"] == 2 and out["shared_block_len"] == 60
    assert out["rmsd_shared_block_status"] == "ok"
    hits = out["shared_block_hits"]
    assert [(h["pos"], h["end"], h["canonical_pos"], h["canonical_end"]) for h in hits] == [
        (6, 35, 1, 30),
        (36, 65, 31, 60),
    ]


def test_refold_inside_one_block_fires_on_that_block(monkeypatch, tmp_path, two_domains) -> None:
    a, b = two_domains
    can = np.vstack([a, b])
    b2 = b.copy()
    b2[:10] += np.array([0, 8.0, 0])  # part of domain B refolds
    iso = np.vstack([a, b2])
    blocks = [list(range(30)), list(range(30, 60))]
    out = _compare(monkeypatch, tmp_path, can, iso, blocks, blocks)
    rmsds = [h["rmsd"] for h in out["shared_block_hits"]]
    assert rmsds[0] == pytest.approx(0.0, abs=1e-6) and rmsds[1] > 2.0
    assert out["rmsd_shared_block"] == rmsds[1]


def test_domain_confident_in_one_fold_only_drops_out(monkeypatch, tmp_path, two_domains) -> None:
    a, b = two_domains
    can = iso = np.vstack([a, b])
    out = _compare(
        monkeypatch, tmp_path, can, iso, [list(range(30)), list(range(30, 60))], [list(range(30))]
    )
    assert out["shared_n_blocks"] == 1 and out["shared_block_frac"] == pytest.approx(0.5)
    # Each side's own coverage shows where confidence was lost.
    assert out["shared_block_frac_canonical"] == pytest.approx(1.0)
    assert out["shared_block_frac_isoform"] == pytest.approx(0.5)


def test_no_pae_and_no_rigid_block(monkeypatch, tmp_path, two_domains) -> None:
    a, b = two_domains
    can = iso = np.vstack([a, b])
    out = _compare(monkeypatch, tmp_path, can, iso, None, [list(range(30))])
    assert out["rmsd_shared_block_status"] == "no_pae" and out["rmsd_shared_block"] is None
    assert out["rmsd_shared_status"] == "ok"  # the single fit is still reported

    out = _compare(monkeypatch, tmp_path, can, iso, [list(range(10))], [list(range(10))])
    assert out["rmsd_shared_block_status"] == "no_rigid_block"
    assert out["rmsd_shared_block"] is None and out["shared_n_blocks"] == 0


def test_no_shared_region_carries_through(monkeypatch, tmp_path, two_domains) -> None:
    out = C.compare_structures(None, None, orf_type="extended")
    assert out["rmsd_shared_block_status"] == "no_cache"


def test_moving_the_isoform_never_changes_the_residues_compared(
    monkeypatch, tmp_path, two_domains
) -> None:
    """Residue choice comes from each fold's own blocks, never from the comparison."""
    a, b = two_domains
    can = np.vstack([a, b])
    blocks = [list(range(30)), list(range(30, 60))]
    rng = np.random.default_rng(9)
    seen = set()
    for _ in range(5):
        iso = can + rng.normal(scale=3.0, size=can.shape)
        out = _compare(monkeypatch, tmp_path, can, iso, blocks, blocks)
        seen.add(tuple((h["pos"], h["end"], h["n"]) for h in out["shared_block_hits"]))
    assert seen == {((1, 30, 30), (31, 60, 30))}
