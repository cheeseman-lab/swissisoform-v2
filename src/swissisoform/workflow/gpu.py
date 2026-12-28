"""The GPU results as directories the workflow passes between steps.

A GPU root is laid out like the shared cache (``plm_esmc/<size>/<hash>.npz``,
``sae_esmc/<size>/<hash>.npz``, ``structure/<backend>/<hash>/``), so the readers
and writers find it unchanged once ``SWISSISO_GPU_CACHE`` names it
(``paths.GPU_CACHE``). The shared cache stays the store of what was computed
before (the Execution Contract's GPU exception):

* ``link``: place a chunk's entries that the shared cache holds into a root, and
  count what each GPU step would still compute (a step with nothing to do is skipped);
* ``merge``: one root from several, each kind from its own roots, later roots winning;
* ``persist``: put the entries a GPU step computed (not the ones ``link`` placed) into
  the shared cache, so the next campaign links them instead.

Every root holds real files (hard links where it can, else copies), never links to
another root or to the cache, so it stays readable wherever it is staged and after
the directories it came from are gone. The shared cache is optional: a run without
it computes every entry and passes the results as declared outputs alone.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path

from swissisoform.hashing import protein_hash
from swissisoform.io.atomic import append_once, atomic_write
from swissisoform.paths import CACHE, GPU_CACHE
from swissisoform.plm.embed import DEFAULT_MODEL_SIZE, plm_cache_dir
from swissisoform.plm.sae import sae_cache_dir
from swissisoform.structure.fold import DEFAULT_BACKEND, DEFAULT_CACHE_DIR, backend_dir

logger = logging.getLogger(__name__)

#: Kind -> its directory under a root (one subdirectory per model size or backend).
KINDS: dict[str, str] = {
    "esmc": plm_cache_dir().parent.relative_to(GPU_CACHE).as_posix(),
    "sae": sae_cache_dir().parent.relative_to(GPU_CACHE).as_posix(),
    "fold": DEFAULT_CACHE_DIR.relative_to(GPU_CACHE).as_posix(),
}
MANIFEST = "manifest.tsv"
FOLD_DONE = "metrics.json"  # written last: without it a fold entry is a killed write
LINKED = ".linked"  # <path in root>\t<inode> of each entry link placed, for persist to skip


def _entry(kind: str, h: str) -> str:
    return h if kind == "fold" else f"{h}.npz"


def _complete(kind: str, path: Path) -> bool:
    return (path / FOLD_DONE).exists() if kind == "fold" else path.is_file()


def _key_file(kind: str, path: Path) -> Path:
    """The file whose identity stands for an entry: a fold's ``metrics.json``, else itself."""
    return path / FOLD_DONE if kind == "fold" else path


def link_cached(
    proteins: dict[str, str],
    out: Path,
    *,
    cache: Path = CACHE,
    kinds: tuple[str, ...] = tuple(KINDS),
) -> int:
    """Place every entry *cache* holds for *proteins* into *out*, for every size and backend.

    Records each placed entry in ``out/.linked`` so :func:`persist` leaves it out.
    """
    cache, out = Path(cache).resolve(), Path(out)
    hashes = sorted({protein_hash(s) for s in proteins.values() if s})
    placed: list[str] = []
    for kind in kinds:
        base = cache / KINDS[kind]
        for version in sorted(base.iterdir()) if base.is_dir() else []:
            if not version.is_dir():
                continue
            for h in hashes:
                src = version / _entry(kind, h)
                if _complete(kind, src):
                    rel = Path(KINDS[kind]) / version.name / src.name
                    _place_entry(kind, src, out / rel)
                    placed.append(f"{rel.as_posix()}\t{_key_file(kind, out / rel).stat().st_ino}")
    if placed:
        out.mkdir(parents=True, exist_ok=True)
        with open(out / LINKED, "a") as fh:
            fh.write("".join(f"{line}\n" for line in placed))
    return len(placed)


def _plm_complete(path: Path) -> bool:
    """As ``plm.cli`` takes a cached entry: present, with ``aa_logprobs`` and ``embedding_sae``."""
    import numpy as np

    if not path.is_file():
        return False
    try:
        with np.load(path) as npz:
            return {"aa_logprobs", "embedding_sae"} <= set(npz.files)
    except Exception:  # noqa: BLE001  (an unreadable entry is one to recompute)
        return False


def count_missing(
    proteins: dict[str, str],
    root: Path,
    *,
    model_size: str = DEFAULT_MODEL_SIZE,
    backend: str = DEFAULT_BACKEND,
) -> dict[str, int]:
    """How many of *proteins* each GPU step (ESMC, SAE, FOLD) would compute over *root*."""
    root = Path(root)
    plm = root / plm_cache_dir(model_size).relative_to(GPU_CACHE)
    sae = root / sae_cache_dir(model_size).relative_to(GPU_CACHE)
    fold = root / KINDS["fold"] / backend_dir(backend)
    hashes = {protein_hash(s) for s in proteins.values() if s}
    return {
        "esmc": sum(not _plm_complete(plm / f"{h}.npz") for h in hashes),
        "sae": sum(not (sae / f"{h}.npz").is_file() for h in hashes),
        "fold": sum(not (fold / h / FOLD_DONE).exists() for h in hashes),
    }


def merge(out: Path, roots: dict[str, list[Path]]) -> int:
    """Place each kind's complete entries from its *roots* into *out*; a later root's wins."""
    n = 0
    for kind, kind_roots in roots.items():
        for root in kind_roots:
            base = Path(root) / KINDS[kind]
            for version in sorted(base.iterdir()) if base.is_dir() else []:
                if not version.is_dir():
                    continue
                for entry in sorted(os.scandir(version), key=lambda e: e.name):
                    path = Path(entry.path)
                    if entry.name.startswith(".") or entry.name == MANIFEST:
                        continue
                    if not _complete(kind, path):
                        continue
                    _place_entry(kind, path, Path(out) / KINDS[kind] / version.name / entry.name)
                    n += 1
    return n


def _place(src: Path, dest: Path) -> None:
    """Hard-link (or, across filesystems, copy) *src* to *dest*, atomically."""
    dest.parent.mkdir(parents=True, exist_ok=True)

    def write(tmp: Path) -> None:
        try:
            os.link(src, tmp)
        except OSError:
            shutil.copyfile(src, tmp)

    atomic_write(dest, write)


def _place_entry(kind: str, src: Path, dest: Path, *, fresh: bool = True) -> None:
    """*src*'s entry as real files at *dest*.

    A fold entry is a directory: its files go one by one, ``metrics.json`` last, so a
    reader never takes a half-placed entry for a complete one. With *fresh* an earlier
    entry at *dest* is removed first, so none of its files outlive it; only for a
    root this task owns, never the shared cache, where another run may be reading.
    """
    if kind != "fold":
        _place(src, dest)
        return
    if fresh and (dest.is_symlink() or dest.is_file()):
        dest.unlink()
    elif fresh and dest.is_dir():
        shutil.rmtree(dest)
    files = sorted(p for p in src.iterdir() if p.is_file() and p.name != FOLD_DONE)
    for f in [*files, src / FOLD_DONE]:
        _place(f, dest / f.name)


def _linked(root: Path) -> dict[str, int]:
    """``{path in root: inode}`` of the entries :func:`link_cached` placed in *root*."""
    path = root / LINKED
    if not path.exists():
        return {}
    pairs = (line.split("\t") for line in path.read_text().splitlines() if line.strip())
    return {rel: int(ino) for rel, ino in pairs}


def persist(root: Path, *, cache: Path = CACHE, kinds: tuple[str, ...] = tuple(KINDS)) -> int:
    """Put every entry computed under *root* into *cache*.

    An entry :func:`link_cached` placed is left out unless the step rewrote it: the
    writers replace a file, so a rewritten entry has a new inode.
    """
    root, cache = Path(root), Path(cache)
    linked = _linked(root)
    n = 0
    for kind in kinds:
        base = root / KINDS[kind]
        for version in sorted(base.iterdir()) if base.is_dir() else []:
            if version.is_symlink() or not version.is_dir():
                continue
            dest = cache / KINDS[kind] / version.name
            for entry in sorted(version.iterdir()):
                if entry.is_symlink() or entry.name.startswith(".") or entry.name == MANIFEST:
                    continue
                if not _complete(kind, entry):
                    continue
                rel = (Path(KINDS[kind]) / version.name / entry.name).as_posix()
                if linked.get(rel) == _key_file(kind, entry).stat().st_ino:
                    continue
                _place_entry(kind, entry, dest / entry.name, fresh=False)
                n += 1
            manifest = version / MANIFEST
            if manifest.exists():
                for line in manifest.read_text().splitlines():
                    if line.strip():
                        append_once(dest / MANIFEST, line.split("\t", 1)[0], line)
    logger.info("persist %s: %d entries -> %s", root, n, cache)
    return n


def write_missing(counts: dict[str, int], path: Path) -> None:
    """``{kind: n}`` as JSON (the workflow skips a GPU step whose count is 0)."""
    text = json.dumps(counts, sort_keys=True) + "\n"
    atomic_write(Path(path), lambda tmp: tmp.write_text(text))


__all__ = ["KINDS", "count_missing", "link_cached", "merge", "persist", "write_missing"]
