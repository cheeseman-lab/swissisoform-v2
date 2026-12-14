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
import threading
import time
from collections.abc import Callable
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

# A run that outlives this is hung: killed, so a stuck binary cannot burn the job's
# whole walltime. Generous — the base covers loading weights before the first fold.
TIMEOUT_BASE_S = 1800
TIMEOUT_PER_PROTEIN_S = 900
# How often, at most, finished folds are moved into the cache while the batch runs.
DRAIN_INTERVAL_S = 5.0
# A staging directory this old belongs to a job that died (no batch runs for days);
# everything it held was cached as it finished, so only the empty shell is swept.
STALE_STAGE_S = 7 * 24 * 3600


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

    Each fold is moved into the cache as the program finishes it, not after the
    batch exits: a job killed outright (Slurm walltime, preemption) takes this
    process with it, and work already folded must survive that.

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
    _sweep_stale_stages(root)
    stage = Path(tempfile.mkdtemp(prefix=".batch-", dir=root))
    cached: set[str] = set()

    def drain() -> None:
        """Cache every fold that has finished since the last call."""
        for h, seq in items:
            if h in cached:
                continue
            out = stage / h
            # The summary JSON is written last, so its presence means the fold's
            # three files are complete (the pass after the exit reads it the same way).
            if not (out / "fold_summary_confidences.json").exists():
                continue
            try:
                _write_entry(h, seq, out, cache_dir, model)
            except Exception as exc:  # noqa: BLE001
                # Half-written, or genuinely unreadable: only the pass after the
                # process exits may call it failed, and it reads this one again.
                logger.debug("%s: hash=%s not readable yet: %s", model, h, exc)
                continue
            cached.add(h)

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
            returncode, log = _run(
                [*base, f"--batch={batch_file}"],
                stage,
                spec.binary,
                timeout=_timeout(len(items)),
                on_output=_throttled(drain, DRAIN_INTERVAL_S),
            )
            line_errors = {int(n): msg for n, msg in _LINE_ERROR.findall(log)}
        else:
            logger.info("%s: folding %d proteins, one process each", model, len(items))
            returncode, log, line_errors = 0, "", {}
            for k, (h, seq) in enumerate(items, start=1):
                code, log = _run(
                    [*base, f"--sequence={seq}", f"--out={stage / h / 'fold.cif'}"],
                    stage,
                    spec.binary,
                    timeout=_timeout(1),
                )
                if code:
                    line_errors[k] = f"{spec.binary} exited {code}: {log[-500:]}"
                drain()
            # Every protein of a batch failing is the environment's fault, not theirs:
            # cache nothing, so a rerun retries them. One protein failing on its own is
            # that protein's failure, and is cached as one (it would otherwise be
            # retried by every campaign, for ever).
            if len(items) > 1 and len(line_errors) == len(items):
                returncode, line_errors = 1, {}

        drain()
        unfinished: list[str] = []
        for k, (h, seq) in enumerate(items, start=1):
            out = stage / h
            if k in line_errors:
                logger.error("%s: line %d hash=%s failed: %s", model, k, h, line_errors[k])
                write_no_fold(
                    h, cache_dir=cache_dir, backend=model, length=len(seq), error=line_errors[k]
                )
            elif h in cached:
                continue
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
        # Nothing folded is thrown away, whatever broke above.
        drain()
        shutil.rmtree(stage, ignore_errors=True)

    if unfinished:
        raise RuntimeError(
            f"{spec.binary} exited {returncode} before folding {len(unfinished)} of {len(items)}"
            f" proteins (left uncached): {log[-1500:]}"
        )
    logger.info("%s: batch exited %d", model, returncode)


def _timeout(n: int) -> float:
    """Seconds to allow a run of *n* proteins before calling the program hung."""
    return TIMEOUT_BASE_S + TIMEOUT_PER_PROTEIN_S * n


def _throttled(fn: Callable[[], None], every: float) -> Callable[[], None]:
    """*fn*, called at most once per *every* seconds (it stats one path per protein)."""
    last = 0.0

    def call() -> None:
        nonlocal last
        now = time.monotonic()
        if now - last >= every:
            last = now
            fn()

    return call


def _sweep_stale_stages(root: Path) -> None:
    """Remove staging directories left behind by jobs that were killed."""
    for d in root.glob(".batch-*"):
        try:
            if time.time() - d.stat().st_mtime > STALE_STAGE_S:
                logger.info("removing a staging directory left by a killed job: %s", d)
                shutil.rmtree(d, ignore_errors=True)
        except OSError:  # vanished under us, or another job's to clean
            continue


def _run(
    cmd: list[str],
    cwd: Path,
    name: str,
    *,
    timeout: float,
    on_output: Callable[[], None] | None = None,
) -> tuple[int, str]:
    """Run *cmd*, streaming its output into the log; returns ``(exit code, output)``.

    *on_output* is called as output arrives, for caching what has finished so far.
    A process still running after *timeout* seconds is killed: a hung binary must
    not take the job's whole walltime with it.
    """
    logger.info("%s", shlex.join(cmd))
    # Streamed as it runs: a genome-wide batch folds for hours.
    output: list[str] = []
    with subprocess.Popen(  # noqa: S603 — trusted args
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=cwd
    ) as proc:
        assert proc.stdout is not None

        def expire() -> None:
            logger.error("%s: no exit after %.0fs; killing it", name, timeout)
            output.append(f"[{name} killed: still running after {timeout:.0f}s]\n")
            proc.kill()

        watchdog = threading.Timer(timeout, expire)
        watchdog.start()
        try:
            for line in proc.stdout:
                output.append(line)
                logger.info("%s: %s", name, line.rstrip())
                if on_output is not None:
                    on_output()
        finally:
            watchdog.cancel()
    return proc.wait(), "".join(output)


def _write_entry(h: str, seq: str, out: Path, cache_dir: Path | str, model: str) -> None:
    """Turn one fold's ``fold.cif`` + confidence JSONs into a cache entry."""
    import numpy as np

    conf = json.loads((out / "fold_confidences.json").read_text())
    summary = json.loads((out / "fold_summary_confidences.json").read_text())
    plddt = _residue_plddt(conf, out / "fold.cif")
    if len(plddt) != len(seq):
        raise ValueError(f"{len(plddt)} pLDDT tokens for a {len(seq)}-residue protein")
    # PAE is optional (``load_cache`` documents ``pae_path`` as such, and the esm
    # backend skipped it the same way): a model that does not write it, or writes it
    # at another granularity, still has a fold worth caching.
    pae = None if conf.get("pae") is None else np.asarray(conf["pae"], dtype=np.float32)
    if pae is not None and pae.shape != (len(seq), len(seq)):
        logger.warning(
            "%s: PAE shape %s for a %d-residue protein (hash=%s); caching the fold without it",
            model,
            pae.shape,
            len(seq),
            h,
        )
        pae = None
    elif pae is None:
        logger.warning("%s: no PAE for hash=%s; caching the fold without it", model, h)
    ptm = float(summary["ptm"]) if summary.get("ptm") is not None else None
    iptm = float(summary["iptm"]) if summary.get("iptm") is not None else None
    cif_text = _cif_with_residue_plddt(out / "fold.cif", plddt)

    base = cache_path(cache_dir, model, h)
    base.mkdir(parents=True, exist_ok=True)
    if pae is not None:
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
    counts = np.bincount(residue)
    # A residue with no atoms would divide to NaN, and a NaN pLDDT caches as a
    # healthy fold whose every threshold silently reads False. Fail the entry instead.
    if not counts.all():
        gaps = np.flatnonzero(counts == 0) + 1
        raise ValueError(
            f"no atoms for {gaps.size} of {counts.size} residues (first: {gaps[0]}):"
            " non-contiguous label_seq_id"
        )
    sums = np.bincount(residue, weights=atoms)
    return [round(float(v) / 100.0, 4) for v in sums / counts]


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
