"""GPU results as per-chunk roots of real files: place from the cache, merge, persist back."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from swissisoform.hashing import protein_hash
from swissisoform.plm import embed, sae
from swissisoform.structure import fold
from swissisoform.workflow import gpu
from swissisoform.workflow.cli import main as cli

CACHED, NEW = "MKTAYIAK", "MSTNPKPQ"
H_CACHED, H_NEW = protein_hash(CACHED), protein_hash(NEW)


def _plm_dir(root: Path) -> Path:
    return root / embed.plm_cache_dir().relative_to(gpu.GPU_CACHE)


def _sae_dir(root: Path) -> Path:
    return root / sae.sae_cache_dir().relative_to(gpu.GPU_CACHE)


def _plm(root: Path, h: str, *, complete: bool = True) -> None:
    extra = (
        {"aa_logprobs": np.zeros((3, 20)), "embedding_sae": np.zeros((3, 4))} if complete else {}
    )
    embed._save_cache(h, _plm_dir(root), llr=np.arange(3.0), **extra)


def _cache(root: Path) -> Path:
    """A shared cache holding every kind for CACHED and nothing for NEW."""
    _plm(root, H_CACHED)
    sae._save_sae_cache(
        H_CACHED, _sae_dir(root), idx=np.ones((3, 2)), val=np.ones((3, 2)), recon_loss=0.1
    )
    fold.write_cache(H_CACHED, cache_dir=root / "structure", metrics={"status": "ok", "ptm": 0.5})
    return root


def test_link_takes_the_chunks_entries_and_counts_the_rest(tmp_path: Path) -> None:
    cache = _cache(tmp_path / "cache")
    out = tmp_path / "root"
    n = gpu.link_cached({"a": CACHED, "b": NEW}, out, cache=cache)
    assert n == 3
    assert embed.load_cache(H_CACHED, _plm_dir(out))["llr"].tolist() == [0.0, 1.0, 2.0]
    assert sae.load_sae_cache(H_CACHED, _sae_dir(out)) is not None
    assert fold.load_cache(H_CACHED, out / "structure")["metrics"]["ptm"] == 0.5
    placed, src = _plm_dir(out) / f"{H_CACHED}.npz", _plm_dir(cache) / f"{H_CACHED}.npz"
    assert not placed.is_symlink() and placed.stat().st_ino == src.stat().st_ino  # a hard link
    assert len((out / gpu.LINKED).read_text().splitlines()) == 3
    assert gpu.count_missing({"a": CACHED, "b": NEW}, out) == {"esmc": 1, "sae": 1, "fold": 1}
    assert gpu.count_missing({"a": CACHED}, out) == {"esmc": 0, "sae": 0, "fold": 0}


def test_an_embedding_without_what_plm_cli_requires_counts_as_missing(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    _plm(cache, H_CACHED, complete=False)
    out = tmp_path / "root"
    gpu.link_cached({"a": CACHED}, out, cache=cache, kinds=("esmc",))
    # Linked (a --gpu false run reads it, as before), yet ESMC still has to compute it.
    assert (_plm_dir(out) / f"{H_CACHED}.npz").exists()
    assert gpu.count_missing({"a": CACHED}, out)["esmc"] == 1


def test_a_killed_fold_write_is_neither_linked_nor_merged(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    partial = fold.cache_path(cache / "structure", fold.DEFAULT_BACKEND, H_CACHED)
    partial.mkdir(parents=True)
    (partial / "model.cif").write_text("x")
    out = tmp_path / "root"
    assert gpu.link_cached({"a": CACHED}, out, cache=cache, kinds=("fold",)) == 0
    assert gpu.merge(tmp_path / "merged", {"fold": [cache]}) == 0


def test_merge_overlays_later_roots_and_stays_valid_elsewhere(tmp_path: Path) -> None:
    cache = _cache(tmp_path / "cache")
    cached = tmp_path / "cached"
    gpu.link_cached({"a": CACHED, "b": NEW}, cached, cache=cache)
    step = tmp_path / "esmc_0"  # a GPU step's root: the cache's entries, plus what it computed
    gpu.link_cached({"a": CACHED, "b": NEW}, step, cache=cache, kinds=("esmc",))
    _plm(step, H_NEW)
    _plm(step, H_CACHED)  # recomputed over its placed entry: the step's file wins

    out = tmp_path / "w" / "gpu"
    gpu.merge(out, {"esmc": [cached, step], "sae": [cached], "fold": [cached]})
    assert {p.name for p in _plm_dir(out).iterdir()} == {f"{H_CACHED}.npz", f"{H_NEW}.npz"}
    assert not any(p.is_symlink() for p in out.rglob("*"))
    won = _plm_dir(out) / f"{H_CACHED}.npz"
    assert won.stat().st_ino == (_plm_dir(step) / f"{H_CACHED}.npz").stat().st_ino
    # A merge of merged roots (GPU_ALL over GPU_CHUNK) holds the same files.
    again = tmp_path / "gpu_all"
    gpu.merge(again, {"esmc": [out], "sae": [out], "fold": [out]})
    # ... and stays readable once every root it came from, and the cache, are gone.
    for gone in (cache, cached, step, out):
        shutil.rmtree(gone)
    assert not any(p.is_symlink() for p in again.rglob("*"))
    assert embed.load_cache(H_NEW, _plm_dir(again)) is not None
    assert sae.load_sae_cache(H_CACHED, _sae_dir(again)) is not None
    assert fold.load_cache(H_CACHED, again / "structure")["metrics"]["ptm"] == 0.5


def test_merge_replaces_an_earlier_fold_entry_whole(tmp_path: Path) -> None:
    first, later = tmp_path / "first", tmp_path / "later"
    fold.write_cache(H_CACHED, cache_dir=first / "structure", metrics={"ptm": 0.1}, cif_text="a")
    (fold.cache_path(first / "structure", fold.DEFAULT_BACKEND, H_CACHED) / "pae.npy").write_text(
        ""
    )
    fold.write_cache(H_CACHED, cache_dir=later / "structure", metrics={"ptm": 0.9}, cif_text="b")
    out = tmp_path / "gpu"
    gpu.merge(out, {"fold": [first, later]})
    entry = fold.cache_path(out / "structure", fold.DEFAULT_BACKEND, H_CACHED)
    assert sorted(p.name for p in entry.iterdir()) == ["metrics.json", "model.cif"]
    assert fold.load_cache(H_CACHED, out / "structure")["metrics"]["ptm"] == 0.9


def test_persist_puts_only_computed_entries_into_the_cache(tmp_path: Path) -> None:
    cache = _cache(tmp_path / "cache")
    root = tmp_path / "fold_0"
    gpu.link_cached({"a": CACHED, "b": NEW}, root, cache=cache, kinds=("fold",))
    fold.write_cache(
        H_NEW, cache_dir=root / "structure", metrics={"status": "ok", "ptm": 0.9}, cif_text="cif"
    )
    _plm(root, H_NEW)
    embed.append_manifest(_plm_dir(root), H_NEW, NEW)

    cached_fold = fold.cache_path(cache / "structure", fold.DEFAULT_BACKEND, H_CACHED)
    before = (cached_fold / "metrics.json").stat().st_ino
    assert gpu.persist(root, cache=cache, kinds=("fold",)) == 1
    got = fold.load_cache(H_NEW, cache / "structure")
    assert got["metrics"]["ptm"] == 0.9 and got["cif_path"].read_text() == "cif"
    assert not (_plm_dir(cache) / f"{H_NEW}.npz").exists()  # not a kind asked for

    assert gpu.persist(root, cache=cache, kinds=("esmc",)) == 1
    assert embed.load_cache(H_NEW, _plm_dir(cache)) is not None
    assert (_plm_dir(cache) / "manifest.tsv").read_text() == f"{H_NEW}\t{NEW}\n"
    # The cache's own entries were placed from it, so the cache is unchanged for them.
    assert (cached_fold / "metrics.json").stat().st_ino == before


def test_persist_takes_a_placed_entry_the_step_rewrote(tmp_path: Path) -> None:
    cache = _cache(tmp_path / "cache")
    root = tmp_path / "esmc_0"
    gpu.link_cached({"a": CACHED}, root, cache=cache, kinds=("esmc",))
    assert gpu.persist(root, cache=cache, kinds=("esmc",)) == 0
    _plm(root, H_CACHED)  # recomputed: the writer renames a new file over the placed one
    assert gpu.persist(root, cache=cache, kinds=("esmc",)) == 1
    got = (_plm_dir(cache) / f"{H_CACHED}.npz").stat().st_ino
    assert got == (_plm_dir(root) / f"{H_CACHED}.npz").stat().st_ino


def test_cli_link_writes_the_counts_the_workflow_reads(tmp_path: Path) -> None:
    cache = _cache(tmp_path / "cache")
    fasta = tmp_path / "chunk_0.fa"
    fasta.write_text(f">{H_CACHED}\n{CACHED}\n>{H_NEW}\n{NEW}\n")
    out, missing = tmp_path / "cached_0", tmp_path / "missing_0.json"
    cli(
        [
            "gpu",
            "link",
            "--proteins",
            str(fasta),
            "--out",
            str(out),
            "--missing",
            str(missing),
            "--cache",
            str(cache),
        ]
    )
    assert json.loads(missing.read_text()) == {"esmc": 1, "fold": 1, "sae": 1}
    merged = tmp_path / "gpu_0"
    cli(["gpu", "merge", "--out", str(merged), "--esmc", str(out), "--fold", str(out)])
    assert (_plm_dir(merged) / f"{H_CACHED}.npz").exists()
    assert not (merged / gpu.KINDS["sae"]).exists()


def test_cli_link_without_a_cache_counts_every_protein(tmp_path: Path) -> None:
    _cache(tmp_path / "cache")  # present, and not read
    fasta = tmp_path / "chunk_0.fa"
    fasta.write_text(f">{H_CACHED}\n{CACHED}\n>{H_NEW}\n{NEW}\n")
    out, missing = tmp_path / "cached_0", tmp_path / "missing_0.json"
    cli(
        [
            "gpu",
            "link",
            "--proteins",
            str(fasta),
            "--out",
            str(out),
            "--missing",
            str(missing),
            "--no-cache",
        ]
    )
    assert json.loads(missing.read_text()) == {"esmc": 2, "fold": 2, "sae": 2}
    assert out.is_dir() and not any(out.iterdir())
