"""GPU cache writes are never observable half-finished.

A cache entry counts as done once it exists, so a job killed mid-write must leave
no entry at all, and concurrent GPU chunks appending one manifest must neither
duplicate nor interleave lines.
"""

from __future__ import annotations

import multiprocessing as mp
from pathlib import Path

import numpy as np
import pytest

from swissisoform.io.atomic import append_once, atomic_write
from swissisoform.plm import embed, sae
from swissisoform.structure import fold

H = "a" * 40


class Killed(Exception):
    pass


def test_a_failed_write_leaves_neither_the_file_nor_a_temp(tmp_path: Path) -> None:
    def half_then_die(tmp: Path) -> None:
        tmp.write_text("half")
        raise Killed

    with pytest.raises(Killed):
        atomic_write(tmp_path / "x.json", half_then_die)
    assert list(tmp_path.iterdir()) == []


def test_numpy_writers_land_on_the_named_path(tmp_path: Path) -> None:
    # np.save / savez append .npy / .npz to a name without it; the temp must keep it.
    atomic_write(tmp_path / "a.npz", lambda t: np.savez_compressed(t, x=np.arange(3)))
    atomic_write(tmp_path / "b.npy", lambda t: np.save(t, np.arange(3)))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.npz", "b.npy"]


def test_a_killed_plm_write_leaves_no_cache_entry(tmp_path: Path, monkeypatch) -> None:
    def die(tmp, **payload):
        Path(tmp).write_bytes(b"PK\x03\x04truncated")
        raise Killed

    monkeypatch.setattr(np, "savez_compressed", die)
    with pytest.raises(Killed):
        embed._save_cache(H, tmp_path, llr=np.zeros(4))
    assert embed.load_cache(H, tmp_path) is None
    assert list(tmp_path.iterdir()) == []


def test_plm_and_sae_round_trip(tmp_path: Path) -> None:
    embed._save_cache(H, tmp_path / "plm", llr=np.arange(4.0))
    assert np.array_equal(embed.load_cache(H, tmp_path / "plm")["llr"], np.arange(4.0))
    sae._save_sae_cache(
        H, tmp_path / "sae", idx=np.ones((2, 3)), val=np.ones((2, 3)), recon_loss=0.5
    )
    assert sae.load_sae_cache(H, tmp_path / "sae")["idx"].shape == (2, 3)


def test_a_fold_entry_without_metrics_is_not_cached(tmp_path: Path) -> None:
    base = fold.cache_path(tmp_path, "esmfold2", H)
    base.mkdir(parents=True)
    (base / "confidence.json").write_text('{"plddt": [0.9]}')  # killed before metrics
    assert fold.load_cache(H, tmp_path, "esmfold2") is None


def test_fold_writes_metrics_last(tmp_path: Path, monkeypatch) -> None:
    real = fold.write_json_atomic

    def die_on_metrics(path, payload, **kw):
        if Path(path).name == "metrics.json":
            raise Killed
        real(path, payload, **kw)

    monkeypatch.setattr(fold, "write_json_atomic", die_on_metrics)
    with pytest.raises(Killed):
        fold.write_cache(
            H, cache_dir=tmp_path, backend="esmfold2",
            confidence={"plddt": [0.9]}, metrics={"status": "ok"}, cif_text="data_x\n",
        )
    assert fold.load_cache(H, tmp_path, "esmfold2") is None

    monkeypatch.setattr(fold, "write_json_atomic", real)
    fold.write_cache(
        H, cache_dir=tmp_path, backend="esmfold2",
        confidence={"plddt": [0.9]}, metrics={"status": "ok"}, cif_text="data_x\n",
    )
    entry = fold.load_cache(H, tmp_path, "esmfold2")
    assert entry["metrics"] == {"status": "ok"} and entry["cif_path"].exists()


def test_append_once_skips_a_key_already_there(tmp_path: Path) -> None:
    m = tmp_path / "manifest.tsv"
    append_once(m, "h1", "h1\tAAA")
    append_once(m, "h1", "h1\tAAA")
    append_once(m, "h2", "h2\tCCC")
    assert m.read_text().splitlines() == ["h1\tAAA", "h2\tCCC"]


def _append_many(args: tuple[str, int]) -> None:
    path, offset = args
    for i in range(40):
        k = f"h{(i + offset) % 60:03d}"
        append_once(Path(path), k, f"{k}\t{'X' * 200}")


def test_concurrent_appends_keep_each_key_once(tmp_path: Path) -> None:
    m = tmp_path / "manifest.tsv"
    with mp.get_context("fork").Pool(6) as pool:
        pool.map(_append_many, [(str(m), o) for o in range(0, 60, 10)])
    rows = m.read_text().splitlines()
    keys = [r.split("\t")[0] for r in rows]
    assert len(keys) == len(set(keys)) == 60
    assert all(r.endswith("X" * 200) for r in rows)
