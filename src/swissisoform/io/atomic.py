"""Writes that a reader never sees half-finished, and an append-once manifest.

A plain write into the final path leaves a truncated file when the job is killed
mid-write (Slurm timeout, OOM, preemption), and the next reader takes it for a
finished one.
"""

from __future__ import annotations

import fcntl
import os
from collections.abc import Callable
from pathlib import Path


def atomic_write(path: Path, write: Callable[[Path], None]) -> None:
    """Call ``write(tmp)`` on a same-directory temp file, then rename it to *path*.

    The temp name keeps *path*'s suffix, since ``np.save`` / ``np.savez_compressed``
    append ``.npy`` / ``.npz`` to a name without it. It carries the pid, so two
    processes writing one entry never share a temp file; the last rename wins.
    """
    path = Path(path)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def append_once(path: Path, key: str, line: str) -> None:
    r"""Append *line* to *path* unless a line starting with ``key\t`` is there.

    The check and the append happen under one POSIX lock (``lockf``, which NFS
    honours), so concurrent GPU chunks writing one manifest neither duplicate a
    key nor interleave lines.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as fh:
        fcntl.lockf(fh, fcntl.LOCK_EX)
        try:
            fh.seek(0)
            if any(row.split("\t", 1)[0] == key for row in fh if row.strip()):
                return
            fh.seek(0, os.SEEK_END)
            fh.write(line if line.endswith("\n") else line + "\n")
            fh.flush()
        finally:
            fcntl.lockf(fh, fcntl.LOCK_UN)


__all__ = ["append_once", "atomic_write"]
