"""Cache I/O + model dispatch for structure prediction.

Owns the on-disk cache schema (see :mod:`swissisoform.structure`) and
the :func:`precompute_fold` entrypoint. Every fold runs through colabfold-cuda
(:mod:`swissisoform.structure.colabfold`): ``backend=`` names the model
(:data:`swissisoform.structure.cfmodels.MODELS`, ESMFold2-Fast by default) and the
name selects the program that runs it.

The runner is imported lazily, and it needs no Python GPU stack: this module and
the SiteModule that consumes it at pipeline runtime depend on neither.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from swissisoform.hashing import protein_hash
from swissisoform.io.atomic import atomic_write
from swissisoform.paths import GPU_CACHE
from swissisoform.structure.cfmodels import MODELS as COLABFOLD_MODELS
from swissisoform.structure.cfmodels import model_dir

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = GPU_CACHE / "structure"
DEFAULT_BACKEND = "ef2-fast"
BACKENDS = tuple(COLABFOLD_MODELS)
DEFAULT_MAX_SEQ_LEN = 1024


def backend_dir(backend: str) -> str:
    """Cache subdirectory for a backend.

    A colabfold-cuda model's carries its name and the pinned colabfold-cuda revision
    (``colabfold-ef2-fast@5445ace``), so folds from another build never share its
    directory. ``esmfold2`` still names the folds the ``esm`` package wrote
    (``esmfold2@45fe865``): nothing produces them any more, but a campaign configured
    with that backend reads them.
    """
    if backend == "esmfold2":
        from swissisoform.weights import ESMFOLD2_FAST

        return f"esmfold2@{ESMFOLD2_FAST.tag}"
    if backend in COLABFOLD_MODELS:
        return model_dir(backend)
    return backend


def cache_path(cache_dir: Path | str, backend: str, h: str) -> Path:
    """Return the per-protein cache directory for ``hash`` under ``backend``."""
    return Path(cache_dir) / backend_dir(backend) / h


def load_cache(
    h: str,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    backend: str = DEFAULT_BACKEND,
) -> dict[str, Any] | None:
    """Load cached fold results by protein hash.

    Returns a dict with keys ``confidence``, ``metrics``, ``cif_path``,
    ``pae_path`` (each ``None`` if missing). Returns ``None`` if
    ``metrics.json`` does not exist for ``hash`` under ``backend``.

    ``pae_path`` points at the optional ``pae.npy`` (L×L predicted aligned
    error, float16); absent for older cache entries folded before PAE capture,
    and for a model whose output carries no usable PAE (the fold is kept anyway).
    """
    base = cache_path(cache_dir, backend, h)
    metrics_p = base / "metrics.json"
    confidence_p = base / "confidence.json"
    cif_p = base / "model.cif"
    pae_p = base / "pae.npy"
    # metrics.json is written last, so without it the entry is a killed write.
    if not metrics_p.exists():
        return None

    out: dict[str, Any] = {}
    if confidence_p.exists():
        with open(confidence_p) as fh:
            out["confidence"] = json.load(fh)
    if metrics_p.exists():
        with open(metrics_p) as fh:
            out["metrics"] = json.load(fh)
    out["cif_path"] = cif_p if cif_p.exists() else None
    out["pae_path"] = pae_p if pae_p.exists() else None
    out["base_dir"] = base
    return out


def write_cache(
    h: str,
    *,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    backend: str = DEFAULT_BACKEND,
    confidence: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    cif_text: str | None = None,
    cif_src: Path | None = None,
) -> Path:
    """Write a per-protein cache entry. Creates ``base_dir`` if missing.

    Either ``cif_text`` or ``cif_src`` populates ``model.cif`` (text takes
    priority). ``confidence`` and ``metrics`` are JSON-serialised to their
    respective files. Used by both backends + tests.
    """
    base = cache_path(cache_dir, backend, h)
    base.mkdir(parents=True, exist_ok=True)
    if confidence is not None:
        write_json_atomic(base / "confidence.json", confidence, indent=2)
    if cif_text is not None:
        atomic_write(base / "model.cif", lambda tmp: tmp.write_text(cif_text))
    elif cif_src is not None and Path(cif_src).exists():
        cif = Path(cif_src).read_bytes()
        atomic_write(base / "model.cif", lambda tmp: tmp.write_bytes(cif))
    # Last: load_cache counts an entry only once metrics.json exists.
    if metrics is not None:
        write_json_atomic(base / "metrics.json", metrics, indent=2)
    return base


def write_no_fold(
    h: str,
    *,
    cache_dir: Path | str,
    backend: str,
    length: int,
    error: str | None = None,
    status: str = "failed",
) -> None:
    """Cache a protein that has no fold: ``metrics.json`` with ``status`` and the error."""
    metrics = derive_metrics(backend=backend, plddt=None, ptm=None, status=status)
    metrics["length"] = length
    if error is not None:
        metrics["error"] = error[:500]
    write_cache(h, cache_dir=cache_dir, backend=backend, metrics=metrics)


def write_json_atomic(path: Path, payload: Any, **dump_kw: Any) -> None:
    """JSON-dump *payload* to *path* via :func:`~swissisoform.io.atomic.atomic_write`."""

    def _dump(tmp: Path) -> None:
        with open(tmp, "w") as fh:
            json.dump(payload, fh, **dump_kw)

    atomic_write(path, _dump)


def derive_metrics(
    *,
    backend: str,
    plddt: list[float] | None,
    ptm: float | None,
    status: str,
) -> dict[str, Any]:
    """Compute the scalar ``metrics.json`` payload from per-residue pLDDT.

    Pure function — backends call this after parsing their native output.
    """
    import math

    if plddt and status == "ok":
        n = len(plddt)
        mean = sum(plddt) / n
        var = sum((v - mean) ** 2 for v in plddt) / n
        std = math.sqrt(var)
        return {
            "status": status,
            "backend": backend,
            "length": n,
            "plddt_mean": mean,
            "plddt_std": std,
            "ptm": ptm,
        }
    return {
        "status": status,
        "backend": backend,
        "length": len(plddt) if plddt else None,
        "plddt_mean": None,
        "plddt_std": None,
        "ptm": ptm,
    }


def precompute_fold(
    proteins: dict[str, str] | list[str],
    *,
    backend: str = DEFAULT_BACKEND,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    inline: bool = True,
    skip_missing: bool = True,
    **backend_kwargs: Any,
) -> dict[str, dict[str, Any]]:
    """Run (or load cached) structure predictions for a batch of proteins.

    Args:
        proteins: ``{label: seq}`` or list of seqs. Hash-keyed; duplicates dedupe.
        backend: The fold model, one of :data:`BACKENDS` (``"ef2-fast"`` by default).
        cache_dir: Root cache directory (per-backend subdirs underneath).
        max_seq_len: Sequences longer than this skip with ``status="too_long"``.
        inline: When True, fold uncached proteins inline (requires a GPU).
            When False, only returns proteins already in cache — useful from
            CPU pipeline runs that delegate folding to a SLURM job.
        skip_missing: When True, only returns cached entries; missing entries
            are absent. When False, missing entries get ``None``-valued payloads.
        **backend_kwargs: Forwarded to :func:`swissisoform.structure.colabfold.fold_batch`,
            which gets every uncached protein in one call.

    Returns:
        ``{protein_hash: load_cache result}``.
    """
    cache_dir = Path(cache_dir)
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}")

    if isinstance(proteins, list):
        proteins = {f"seq_{i}": s for i, s in enumerate(proteins)}

    hash_to_seq: dict[str, str] = {}
    for _label, seq in proteins.items():
        if not seq:
            continue
        h = protein_hash(seq)
        hash_to_seq.setdefault(h, seq.rstrip("*").upper())

    logger.info(
        "precompute_fold[%s]: %d inputs → %d unique sequences (cache=%s, inline=%s)",
        backend,
        len(proteins),
        len(hash_to_seq),
        cache_dir,
        inline,
    )

    result: dict[str, dict[str, Any]] = {}
    missing: list[tuple[str, str]] = []
    for h, seq in hash_to_seq.items():
        cached = load_cache(h, cache_dir, backend)
        if cached is not None:
            result[h] = cached
        else:
            missing.append((h, seq))

    if missing and inline:
        too_long: list[tuple[str, str]] = []
        runnable: list[tuple[str, str]] = []
        for h, seq in missing:
            if len(seq) > max_seq_len:
                too_long.append((h, seq))
            else:
                runnable.append((h, seq))

        for h, seq in too_long:
            write_no_fold(h, cache_dir=cache_dir, backend=backend, length=len(seq),
                          status="too_long")
            cached = load_cache(h, cache_dir, backend)
            if cached is not None:
                result[h] = cached

        if runnable:
            from swissisoform.structure.colabfold import fold_batch

            # One call folds them all. Environment errors (no binary, a crashed process)
            # propagate: they are not the proteins' failures, so they are not cached as such.
            fold_batch(runnable, model=backend, cache_dir=cache_dir, **backend_kwargs)
            for h, _seq in runnable:
                cached = load_cache(h, cache_dir, backend)
                if cached is not None:
                    result[h] = cached

    if not skip_missing:
        for h, _ in missing:
            result.setdefault(
                h, {"confidence": None, "metrics": None, "cif_path": None, "pae_path": None}
            )

    return result
