"""ESMFold2-Fast through ``cf-ef2``, colabfold-cuda's C++/CUDA port, one process per batch.

``cf-ef2 --model=ef2-fast`` (https://github.com/sokrypton/colabfold-cuda) runs the
checkpoint :mod:`swissisoform.structure.esmfold2` runs through the ``esm`` package,
at the same settings (``--passes`` = ``num_loops`` + 1, ``--steps`` =
``num_sampling_steps``, seed 0), about 6x faster (issue #78). Its folds differ from
the package's by sampling noise, so they get their own cache directory
(:func:`~swissisoform.structure.fold.backend_dir`), which names the model and the
pinned colabfold-cuda revision.

ESM-C 6B (5.5 GB) loads once per process, so :func:`fold_batch` folds every
uncached protein in one ``cf-ef2 --batch`` call. No Python GPU stack is needed: the
binary is built by ``scripts/setup/build_cf_ef2.sh`` into
``data/reference/colabfold-cuda/`` (``SWISSISO_CF_EF2`` names another binary,
``SWISSISO_CF_EF2_WEIGHTS`` another weights directory).

Per-residue pLDDT is ``token_plddts`` from ``fold_confidences.json``: the mean of
the residue's per-atom pLDDT, which is how the ``esm`` package pools
``result.plddt``. The CA atom's own pLDDT (its PDB B-factor) reads 0.028 higher on
average. ``model.cif`` carries the residue value in every atom's B-factor, as the
``esm`` package's CIF does.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

from swissisoform.io.atomic import atomic_write
from swissisoform.paths import REFERENCE
from swissisoform.structure.esmfold2 import DEFAULT_NUM_LOOPS, DEFAULT_NUM_SAMPLING_STEPS
from swissisoform.structure.fold import (
    DEFAULT_CACHE_DIR,
    backend_dir,
    cache_path,
    derive_metrics,
    write_cache,
    write_no_fold,
)

logger = logging.getLogger(__name__)

BACKEND = "cfef2"
MODEL = "ef2-fast"
# sokrypton/colabfold-cuda commit the binary is built from (its cpp submodule follows it).
REVISION = "5445ace4ebcb07b622d5c747e81368cd239e695f"
SEED = 0
PASSES = DEFAULT_NUM_LOOPS + 1
STEPS = DEFAULT_NUM_SAMPLING_STEPS

HOME = REFERENCE / "colabfold-cuda"
SOURCE_DIR = HOME / f"colabfold-cuda@{REVISION[:7]}"
BINARY = Path(os.environ.get("SWISSISO_CF_EF2") or SOURCE_DIR / "cf-ef2")
WEIGHTS_DIR = Path(os.environ.get("SWISSISO_CF_EF2_WEIGHTS") or HOME / "weights")

# How the batch reports a line it skipped or whose fold failed (cpp/featurise/standalone.cpp).
_LINE_ERROR = re.compile(r"^Error \(line (\d+), [^)]*\): (.*)$", re.MULTILINE)


def resolve_binary(binary: Path | str | None = None) -> Path:
    """The ``cf-ef2`` executable to run, or a ``FileNotFoundError`` naming the setup step."""
    path = Path(binary) if binary else BINARY
    if not (path.is_file() and os.access(path, os.X_OK)):
        raise FileNotFoundError(
            f"cf-ef2 not found at {path}: build it with `bash scripts/setup/build_cf_ef2.sh`"
            " (or point SWISSISO_CF_EF2 at a built binary)."
        )
    return path


def fold_batch(
    items: list[tuple[str, str]],
    *,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    binary: Path | str | None = None,
    weights_dir: Path | str | None = None,
) -> None:
    """Fold ``(protein_hash, seq)`` pairs in one ``cf-ef2 --batch`` run and cache each.

    A protein the batch reports as failed (``Error (line N, ...)``), or that has no
    output after a clean exit, gets ``status="failed"``. When the process dies before
    reaching every line, the folds it finished are cached, the rest stay uncached (a
    rerun retries them) and a ``RuntimeError`` is raised.

    Raises:
        FileNotFoundError: no ``cf-ef2`` binary (see :func:`resolve_binary`).
        RuntimeError: the process stopped before folding every protein.
    """
    if not items:
        return
    exe = resolve_binary(binary)
    weights = Path(weights_dir) if weights_dir else WEIGHTS_DIR
    root = Path(cache_dir) / backend_dir(BACKEND)
    root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".batch-", dir=root))
    try:
        lines = []
        for h, seq in items:
            (stage / h).mkdir()
            out = shlex.quote(str(stage / h / "fold.cif"))
            lines.append(f"{out} {shlex.quote(f'--sequence={seq}')}\n")
        batch_file = stage / "batch.txt"
        batch_file.write_text("".join(lines))
        cmd = [
            str(exe),
            f"--model={MODEL}",
            f"--seed={SEED}",
            f"--passes={PASSES}",
            f"--steps={STEPS}",
            # FP8 (compute capability 8.9 on, e.g. an L40S) approximates the 16-bit path;
            # without it every card folds as an A100 does. No-op on A100 / A6000.
            "--no-fp8",
            f"--weights-dir={weights}",
            f"--batch={batch_file}",
        ]
        logger.info("cfef2: folding %d proteins in one batch: %s", len(items), shlex.join(cmd))
        # Streamed into the log as it runs: a genome-wide batch folds for hours.
        output: list[str] = []
        with subprocess.Popen(  # noqa: S603 — trusted args
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=stage
        ) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                output.append(line)
                logger.info("cf-ef2: %s", line.rstrip())
        returncode = proc.wait()
        log = "".join(output)
        line_errors = {int(n): msg for n, msg in _LINE_ERROR.findall(log)}

        unfinished: list[str] = []
        for k, (h, seq) in enumerate(items, start=1):
            out = stage / h
            if k in line_errors:
                logger.error("cfef2: line %d hash=%s failed: %s", k, h, line_errors[k])
                write_no_fold(
                    h, cache_dir=cache_dir, backend=BACKEND, length=len(seq), error=line_errors[k]
                )
            elif (out / "fold_summary_confidences.json").exists():
                try:
                    _write_entry(h, seq, out, cache_dir)
                except Exception as exc:  # noqa: BLE001
                    logger.error("cfef2: unreadable output for hash=%s: %s", h, exc)
                    write_no_fold(
                        h,
                        cache_dir=cache_dir,
                        backend=BACKEND,
                        length=len(seq),
                        error=f"unreadable cf-ef2 output: {exc}",
                    )
            elif returncode == 0:
                write_no_fold(
                    h,
                    cache_dir=cache_dir,
                    backend=BACKEND,
                    length=len(seq),
                    error="cf-ef2 exited 0 without writing this protein's output",
                )
            else:
                unfinished.append(h)
    finally:
        shutil.rmtree(stage, ignore_errors=True)

    if unfinished:
        raise RuntimeError(
            f"cf-ef2 exited {returncode} before folding {len(unfinished)} of {len(items)}"
            f" proteins (left uncached): {log[-1500:]}"
        )
    logger.info("cfef2: batch exited %d", returncode)


def _write_entry(h: str, seq: str, out: Path, cache_dir: Path | str) -> None:
    """Turn one fold's ``fold.cif`` + confidence JSONs into a cache entry."""
    import numpy as np

    conf = json.loads((out / "fold_confidences.json").read_text())
    summary = json.loads((out / "fold_summary_confidences.json").read_text())
    plddt = [round(float(v) / 100.0, 4) for v in conf["token_plddts"]]
    if len(plddt) != len(seq):
        raise ValueError(f"{len(plddt)} pLDDT tokens for a {len(seq)}-residue protein")
    pae = np.asarray(conf["pae"], dtype=np.float32)
    if pae.shape != (len(seq), len(seq)):
        raise ValueError(f"PAE shape {pae.shape} for a {len(seq)}-residue protein")
    ptm = float(summary["ptm"]) if summary.get("ptm") is not None else None
    iptm = float(summary["iptm"]) if summary.get("iptm") is not None else None
    cif_text = _cif_with_residue_plddt(out / "fold.cif", plddt)

    base = cache_path(cache_dir, BACKEND, h)
    base.mkdir(parents=True, exist_ok=True)
    pae16 = pae.astype(np.float16)
    atomic_write(base / "pae.npy", lambda tmp: np.save(tmp, pae16))
    metrics = derive_metrics(backend=BACKEND, plddt=plddt, ptm=ptm, status="ok")
    metrics["length"] = len(seq)
    write_cache(
        h,
        cache_dir=cache_dir,
        backend=BACKEND,
        confidence={"plddt": plddt, "ptm": ptm, "iptm": iptm},
        metrics=metrics,
        cif_text=cif_text,
    )


def _cif_with_residue_plddt(cif_path: Path, plddt: list[float]) -> str:
    """``cif_path``'s text with each atom's B-factor set to its residue's pLDDT (0-100)."""
    import numpy as np
    from biotite.structure.io.pdbx import CIFFile

    cif = CIFFile.read(str(cif_path))
    site = cif.block["atom_site"]
    residue = site["label_seq_id"].as_array(int) - 1
    site["B_iso_or_equiv"] = np.char.mod("%.2f", np.asarray(plddt)[residue] * 100.0)
    # cf-ef2 writes label_ names only; the author copies spare every reader biotite's
    # fallback warning, and the esm package's CIF carries them too.
    for name in ("comp_id", "atom_id"):
        if f"auth_{name}" not in site:
            site[f"auth_{name}"] = site[f"label_{name}"]
    text = io.StringIO()
    cif.write(text)
    return text.getvalue()
