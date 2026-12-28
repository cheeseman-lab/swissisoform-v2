"""Primitives shared by the setup-time builders.

Every builder under ``swissisoform.setup`` provisions reference data and stamps
a ``_setup.json`` beside it, so they all need the same three things: the repo
root, a repo-relative path for the sidecar, and a content hash of each input.
Those were copied into each module verbatim — three ``_sha256``, two ``_rel``,
four ``ROOT`` — which is how provenance fields drift apart without anyone
noticing that two sidecars now mean slightly different things.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

from swissisoform.paths import OUTPUT, ROOT

# Provisioning convention: every reference-data directory carries this beside
# its artifacts. `distributions` and `tags.registry` each state the same name
# as part of their own read-side contract — that is deliberate, since a reader
# of those subsystems should not have to import the setup package to learn
# where provenance lives.
SIDECAR_FILE = "_setup.json"

# Bytes hashed per read. Inputs here are genomes and multi-GB parquets, so the
# file is never held whole.
_CHUNK = 1 << 20


def rel_to_root(path: Path) -> str:
    """Repo-relative path when it is inside the repo, else absolute.

    Inputs are routinely outside the tree (a scratch parquet, a ``tmp_path``
    fixture), so a bare ``relative_to`` would fail the build on the provenance
    write rather than on anything that matters.
    """
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def sha256_file(path: Path) -> str:
    """SHA-256 of a file's contents, read in chunks."""
    return _file_digest(path, hashlib.sha256())


def md5_file(path: Path) -> str:
    """MD5 of a file's contents, for checking files against an upstream MD5 manifest."""
    return _file_digest(path, hashlib.md5(usedforsecurity=False))


def _file_digest(path: Path, h: Any) -> str:
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def code_provenance(root: Path = ROOT) -> dict[str, str | bool | None]:
    """``{commit, dirty}`` for the checkout at *root*; ``None``s when it cannot be read.

    ``dirty`` counts tracked changes only: an untracked scratch file does not
    change what ran, an edited prompt or module does. Shared by every artifact
    that stamps the code it was built with (the LLM run stamps, the coreset
    sidecar), so two stamps cannot disagree about what "dirty" means.
    """

    def vcs(*cmd: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", "-C", str(root), *cmd], capture_output=True, text=True, timeout=10
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout if done.returncode == 0 else None

    commit = vcs("rev-parse", "HEAD")
    status = vcs("status", "--porcelain", "--untracked-files=no")
    return {
        "commit": commit.strip() if commit else None,
        "dirty": bool(status.strip()) if status is not None else None,
    }


def resolve_parquet(run: str | None, parquet: Path | None) -> tuple[list[Path], str]:
    """Return ``(files, label)`` for a run name or an explicit parquet path.

    The campaign's merged paired table if it was merged, else its ``{run}_shard_*``
    parts in sorted order: ``pairs.parquet``, or ``all_paired.parquet`` for a run
    written before it (``io.pairs.paired_file``). Read the files through
    ``io.pairs.load_paired``. Shared because the tag builder needs the same lookup
    to read a run's *schema*, and its own copy of this cascade had already
    drifted into a second spelling of the same error.
    """
    from swissisoform.io.pairs import paired_file

    if parquet is not None:
        return [parquet], parquet.parent.name
    run_dir = OUTPUT / (run or "")
    merged = paired_file(run_dir) if run_dir.is_dir() else None
    if merged is not None:
        return [merged], run or ""
    shards = [
        f for d in sorted(OUTPUT.glob(f"{run}_shard_*")) if (f := paired_file(d)) is not None
    ]
    if shards:
        return shards, run or ""
    raise SystemExit(f"no pairs.parquet or all_paired.parquet under {run_dir} or {run}_shard_*/")


__all__ = ["ROOT", "SIDECAR_FILE", "rel_to_root", "resolve_parquet", "sha256_file"]
