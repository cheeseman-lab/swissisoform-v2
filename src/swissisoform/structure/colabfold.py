"""Fold models through colabfold-cuda's C++/CUDA programs, one process per batch.

colabfold-cuda (https://github.com/sokrypton/colabfold-cuda) runs ESMFold2
(``cf-ef2``), AlphaFold 2 (``cf-af2``) and the AlphaFold 3 family, Boltz-2 and
Chai-1 among them (``cf-af3``). The three share a command line and an output
layout, so one runner serves them: :func:`fold_batch` takes the model's name,
:data:`~swissisoform.structure.cfmodels.MODELS` gives its binary and flags. Each
model has its own cache directory, which names the model and the pinned
colabfold-cuda revision (:func:`~swissisoform.structure.fold.backend_dir`).

Every model folds from the sequence alone. ``--search`` (which sends sequences to
api.colabfold.com) is never passed, so the alignment-based models run without an
alignment.

``ef2-fast`` is ESMFold2-Fast, the checkpoint and settings the ``esm`` package
backend ran before it (8 loops, 100 sampling steps, seed 0), about 6x faster
(issue #78); its folds differ from the package's by sampling noise.

A model's weights load once per process, so every uncached protein is folded in one
``--batch`` call (``cf-af2`` has no ``--batch``: one process per protein). No
Python GPU stack is needed: the binaries are built by
``scripts/setup/build_colabfold.sh`` into ``data/reference/colabfold-cuda/``
(``SWISSISO_COLABFOLD`` names another checkout, ``SWISSISO_COLABFOLD_WEIGHTS``
another weights directory).

Per-residue pLDDT is the mean of the residue's per-atom pLDDT (``token_plddts``
where the program writes it, else pooled from ``atom_plddts``), which is how the
``esm`` package pools ``result.plddt``. ``model.cif`` carries the residue value in
every atom's B-factor, as the ``esm`` package's CIF does.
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
from swissisoform.structure.cfmodels import MODELS, REVISION, SEED
from swissisoform.structure.fold import (
    DEFAULT_CACHE_DIR,
    backend_dir,
    cache_path,
    derive_metrics,
    write_cache,
    write_no_fold,
)

logger = logging.getLogger(__name__)

HOME = REFERENCE / "colabfold-cuda"
SOURCE_DIR = Path(os.environ.get("SWISSISO_COLABFOLD") or HOME / f"colabfold-cuda@{REVISION[:7]}")
WEIGHTS_DIR = Path(os.environ.get("SWISSISO_COLABFOLD_WEIGHTS") or HOME / "weights")

# How the batch reports a line it skipped or whose fold failed (cpp/featurise/standalone.cpp).
_LINE_ERROR = re.compile(r"^Error \(line (\d+), [^)]*\): (.*)$", re.MULTILINE)


def resolve_binary(model: str, source_dir: Path | str | None = None) -> Path:
    """The program that runs *model*, or a ``FileNotFoundError`` naming the setup step."""
    spec = MODELS[model]
    path = Path(source_dir or SOURCE_DIR) / spec.binary
    if not (path.is_file() and os.access(path, os.X_OK)):
        raise FileNotFoundError(
            f"{spec.binary} not found at {path}: build it with"
            f" `bash scripts/setup/build_colabfold.sh {spec.port}`"
            " (or point SWISSISO_COLABFOLD at a built checkout)."
        )
    return path


def fold_batch(
    items: list[tuple[str, str]],
    *,
    model: str,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    source_dir: Path | str | None = None,
    weights_dir: Path | str | None = None,
) -> None:
    """Fold ``(protein_hash, seq)`` pairs with *model* in one ``--batch`` run and cache each.

    A protein the batch reports as failed (``Error (line N, ...)``), or that has no
    output after a clean exit, gets ``status="failed"``. When the process dies before
    reaching every line, the folds it finished are cached, the rest stay uncached (a
    rerun retries them) and a ``RuntimeError`` is raised.

    Raises:
        FileNotFoundError: the model's program is not built (see :func:`resolve_binary`).
        RuntimeError: the process stopped before folding every protein.
    """
    if not items:
        return
    spec = MODELS[model]
    exe = resolve_binary(model, source_dir)
    weights = Path(weights_dir) if weights_dir else WEIGHTS_DIR
    root = Path(cache_dir) / backend_dir(model)
    root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".batch-", dir=root))
    try:
        base = [str(exe), *spec.flags, f"--seed={SEED}", f"--weights-dir={weights}"]
        for h, _seq in items:
            (stage / h).mkdir()
        if spec.batch:
            lines = [
                f"{shlex.quote(str(stage / h / 'fold.cif'))} {shlex.quote(f'--sequence={seq}')}\n"
                for h, seq in items
            ]
            batch_file = stage / "batch.txt"
            batch_file.write_text("".join(lines))
            logger.info("%s: folding %d proteins in one batch", model, len(items))
            returncode, log = _run([*base, f"--batch={batch_file}"], stage, spec.binary)
            line_errors = {int(n): msg for n, msg in _LINE_ERROR.findall(log)}
        else:
            logger.info("%s: folding %d proteins, one process each", model, len(items))
            returncode, log, line_errors = 0, "", {}
            for k, (h, seq) in enumerate(items, start=1):
                code, log = _run(
                    [*base, f"--sequence={seq}", f"--out={stage / h / 'fold.cif'}"],
                    stage,
                    spec.binary,
                )
                if code:
                    line_errors[k] = f"{spec.binary} exited {code}: {log[-500:]}"
            # Every protein failing is the environment's fault, not theirs: cache nothing.
            if len(line_errors) == len(items):
                returncode, line_errors = 1, {}

        unfinished: list[str] = []
        for k, (h, seq) in enumerate(items, start=1):
            out = stage / h
            if k in line_errors:
                logger.error("%s: line %d hash=%s failed: %s", model, k, h, line_errors[k])
                write_no_fold(
                    h, cache_dir=cache_dir, backend=model, length=len(seq), error=line_errors[k]
                )
            elif (out / "fold_summary_confidences.json").exists():
                try:
                    _write_entry(h, seq, out, cache_dir, model)
                except Exception as exc:  # noqa: BLE001
                    logger.error("%s: unreadable output for hash=%s: %s", model, h, exc)
                    write_no_fold(
                        h,
                        cache_dir=cache_dir,
                        backend=model,
                        length=len(seq),
                        error=f"unreadable {spec.binary} output: {exc}",
                    )
            elif returncode == 0:
                write_no_fold(
                    h,
                    cache_dir=cache_dir,
                    backend=model,
                    length=len(seq),
                    error=f"{spec.binary} exited 0 without writing this protein's output",
                )
            else:
                unfinished.append(h)
    finally:
        shutil.rmtree(stage, ignore_errors=True)

    if unfinished:
        raise RuntimeError(
            f"{spec.binary} exited {returncode} before folding {len(unfinished)} of {len(items)}"
            f" proteins (left uncached): {log[-1500:]}"
        )
    logger.info("%s: batch exited %d", model, returncode)


def _run(cmd: list[str], cwd: Path, name: str) -> tuple[int, str]:
    """Run *cmd*, streaming its output into the log; returns ``(exit code, output)``."""
    logger.info("%s", shlex.join(cmd))
    # Streamed as it runs: a genome-wide batch folds for hours.
    output: list[str] = []
    with subprocess.Popen(  # noqa: S603 — trusted args
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=cwd
    ) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            output.append(line)
            logger.info("%s: %s", name, line.rstrip())
    return proc.wait(), "".join(output)


def _write_entry(h: str, seq: str, out: Path, cache_dir: Path | str, model: str) -> None:
    """Turn one fold's ``fold.cif`` + confidence JSONs into a cache entry."""
    import numpy as np

    conf = json.loads((out / "fold_confidences.json").read_text())
    summary = json.loads((out / "fold_summary_confidences.json").read_text())
    plddt = _residue_plddt(conf, out / "fold.cif")
    if len(plddt) != len(seq):
        raise ValueError(f"{len(plddt)} pLDDT tokens for a {len(seq)}-residue protein")
    pae = np.asarray(conf["pae"], dtype=np.float32)
    if pae.shape != (len(seq), len(seq)):
        raise ValueError(f"PAE shape {pae.shape} for a {len(seq)}-residue protein")
    ptm = float(summary["ptm"]) if summary.get("ptm") is not None else None
    iptm = float(summary["iptm"]) if summary.get("iptm") is not None else None
    cif_text = _cif_with_residue_plddt(out / "fold.cif", plddt)

    base = cache_path(cache_dir, model, h)
    base.mkdir(parents=True, exist_ok=True)
    pae16 = pae.astype(np.float16)
    atomic_write(base / "pae.npy", lambda tmp: np.save(tmp, pae16))
    metrics = derive_metrics(backend=model, plddt=plddt, ptm=ptm, status="ok")
    metrics["length"] = len(seq)
    write_cache(
        h,
        cache_dir=cache_dir,
        backend=model,
        confidence={"plddt": plddt, "ptm": ptm, "iptm": iptm},
        metrics=metrics,
        cif_text=cif_text,
    )


def _residue_plddt(conf: dict, cif_path: Path) -> list[float]:
    """Per-residue pLDDT (0-1): ``token_plddts``, else the mean of each residue's atoms."""
    import numpy as np

    if "token_plddts" in conf:
        return [round(float(v) / 100.0, 4) for v in conf["token_plddts"]]
    from biotite.structure.io.pdbx import CIFFile

    residue = CIFFile.read(str(cif_path)).block["atom_site"]["label_seq_id"].as_array(int) - 1
    atoms = np.asarray(conf["atom_plddts"], dtype=float)
    if atoms.shape != residue.shape:
        raise ValueError(f"{atoms.size} atom pLDDTs for {residue.size} atoms")
    sums = np.bincount(residue, weights=atoms)
    return [round(float(v) / 100.0, 4) for v in sums / np.bincount(residue)]


def _cif_with_residue_plddt(cif_path: Path, plddt: list[float]) -> str:
    """``cif_path``'s text with each atom's B-factor set to its residue's pLDDT (0-100)."""
    import numpy as np
    from biotite.structure.io.pdbx import CIFFile

    cif = CIFFile.read(str(cif_path))
    site = cif.block["atom_site"]
    residue = site["label_seq_id"].as_array(int) - 1
    site["B_iso_or_equiv"] = np.char.mod("%.2f", np.asarray(plddt)[residue] * 100.0)
    # colabfold-cuda writes label_ names only; the author copies spare every reader biotite's
    # fallback warning, and the esm package's CIF carries them too.
    for name in ("comp_id", "atom_id"):
        if f"auth_{name}" not in site:
            site[f"auth_{name}"] = site[f"label_{name}"]
    text = io.StringIO()
    cif.write(text)
    return text.getvalue()
