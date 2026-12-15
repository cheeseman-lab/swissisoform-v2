"""The GPU results as directories the workflow passes between steps.

A GPU root is laid out like the shared cache (``plm_esmc/<size>/<hash>.npz``,
``sae_esmc/<size>/<hash>.npz``, ``structure/<backend>/<hash>/``), so the readers
and writers find it unchanged once ``SWISSISO_GPU_CACHE`` names it
(``paths.GPU_CACHE``). The shared cache stays the store of what was computed
before (the Execution Contract's GPU exception):

* ``link``: link a chunk's entries that the shared cache holds into a root, and
  count what each GPU step would still compute (a step with nothing to do is skipped);
* ``merge``: one root from several, each kind from its own roots, later roots winning;
* ``persist``: put the entries a GPU step computed (the root's real files, not its
  links) into the shared cache, so the next campaign links them instead.

Entries are linked by absolute path, so a root stays readable wherever it is staged.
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


def _entry(kind: str, h: str) -> str:
    return h if kind == "fold" else f"{h}.npz"


def _complete(kind: str, path: Path) -> bool:
    return (path / FOLD_DONE).exists() if kind == "fold" else path.is_file()


def _target(path: Path) -> str:
    """Where a link to *path* points: its own target if it is a link, else itself."""
    if path.is_symlink():
        return os.path.join(path.parent, os.readlink(path))
    return str(path)


def _link(target: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink():
        dest.unlink()
    os.symlink(target, dest)


def link_cached(
    proteins: dict[str, str],
    out: Path,
    *,
    cache: Path = CACHE,
    kinds: tuple[str, ...] = tuple(KINDS),
) -> int:
    """Link every entry *cache* holds for *proteins* into *out*, for every size and backend."""
    cache = Path(cache).resolve()
    hashes = sorted({protein_hash(s) for s in proteins.values() if s})
    n = 0
    for kind in kinds:
        base = cache / KINDS[kind]
        for version in sorted(base.iterdir()) if base.is_dir() else []:
            if not version.is_dir():
                continue
            for h in hashes:
                src = version / _entry(kind, h)
                if _complete(kind, src):
                    _link(str(src), Path(out) / KINDS[kind] / version.name / src.name)
                    n += 1
    return n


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
    """Link each kind's entries from its *roots* into *out*; a later root's entry wins."""
    n = 0
    for kind, kind_roots in roots.items():
        for root in kind_roots:
            base = Path(root).resolve() / KINDS[kind]
            for version in sorted(base.iterdir()) if base.is_dir() else []:
                if not version.is_dir():
                    continue
                for entry in os.scandir(version):
                    path = Path(entry.path)
                    if entry.name.startswith(".") or entry.name == MANIFEST:
                        continue
                    if not path.is_symlink() and not _complete(kind, path):
                        continue
                    _link(_target(path), Path(out) / KINDS[kind] / version.name / entry.name)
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


def persist(root: Path, *, cache: Path = CACHE, kinds: tuple[str, ...] = tuple(KINDS)) -> int:
    """Put every entry computed under *root* (a real file, not a link) into *cache*."""
    root, cache = Path(root), Path(cache)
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
                if kind == "fold":
                    if not (entry / FOLD_DONE).exists():
                        continue
                    files = sorted(p for p in entry.iterdir() if p.name != FOLD_DONE)
                    for f in [*files, entry / FOLD_DONE]:
                        _place(f, dest / entry.name / f.name)
                else:
                    _place(entry, dest / entry.name)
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
