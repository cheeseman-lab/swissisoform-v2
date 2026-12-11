"""Cache I/O + backend dispatch for structure prediction.

Owns the on-disk cache schema (see :mod:`swissisoform.structure`) and
the :func:`precompute_fold` entrypoint that fans inputs out to the
backend chosen by ``backend=`` (ESMFold2 by default; ``cf-ef2``, Boltz-2 /
Chai-1 selectable).

The backends themselves live in :mod:`swissisoform.structure.esmfold2`,
:mod:`swissisoform.structure.cfef2`, :mod:`swissisoform.structure.boltz` and
:mod:`swissisoform.structure.chai`.
They are imported lazily so this module — and the SiteModule that consumes
it at pipeline runtime — has no hard dependency on torch / esm / boltz /
chai_lab.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from swissisoform.hashing import protein_hash
from swissisoform.io.atomic import atomic_write
from swissisoform.paths import CACHE

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = CACHE / "structure"
DEFAULT_BACKEND = "esmfold2"
BACKENDS = ("esmfold2", "cfef2", "boltz", "chai")
# Backends that fold a list of proteins in one call (``fold_batch``), not one by one.
BATCH_BACKENDS = ("cfef2",)
DEFAULT_MAX_SEQ_LEN = 1024
FOLD_CONDA_ENV = "swissisoform-v2-fold"




def backend_dir(backend: str) -> str:
    """Cache subdirectory for a backend: ESMFold2's carries its checkpoint revision.

    ``esmfold2@45fe865`` (the esm 3.5 stack) and the older ``esmfold2`` (the June
    checkpoint) hold folds from different weights, so they never share a directory.
    ``cf-ef2``'s carries its model and colabfold-cuda revision (``cfef2-ef2-fast@5445ace``).
    """
    if backend == "esmfold2":
        from swissisoform.weights import ESMFOLD2_FAST

        return f"esmfold2@{ESMFOLD2_FAST.tag}"
    if backend == "cfef2":
        from swissisoform.structure.cfef2 import MODEL, REVISION

        return f"cfef2-{MODEL}@{REVISION[:7]}"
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
    error, float16); absent for older cache entries folded before PAE capture.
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
        backend: ``"esmfold2"`` (default), ``"cfef2"``, ``"boltz"`` or ``"chai"``.
        cache_dir: Root cache directory (per-backend subdirs underneath).
        max_seq_len: Sequences longer than this skip with ``status="too_long"``.
        inline: When True, run uncached proteins inline (requires the GPU env).
            When False, only returns proteins already in cache — useful from
            CPU pipeline runs that delegate folding to a SLURM job.
        skip_missing: When True, only returns cached entries; missing entries
            are absent. When False, missing entries get ``None``-valued payloads.
        **backend_kwargs: Forwarded to the backend-specific ``fold_one`` (``fold_batch``
            for a batch backend, which gets every uncached protein in one call).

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
            try:
                fold_one = _load_backend(backend)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "precompute_fold[%s]: backend import failed (%s); "
                    "skipping %d uncached proteins. Run scripts/slurm/run_fold.sbatch.",
                    backend,
                    exc,
                    len(runnable),
                )
                fold_one = None
            if fold_one is not None and backend in BATCH_BACKENDS:
                # Environment errors (no binary, a crashed process) propagate: they are
                # not the proteins' failures, so they must not be cached as such.
                fold_one(runnable, cache_dir=cache_dir, **backend_kwargs)
                for h, _seq in runnable:
                    cached = load_cache(h, cache_dir, backend)
                    if cached is not None:
                        result[h] = cached
            elif fold_one is not None:
                for h, seq in runnable:
                    try:
                        fold_one(
                            h,
                            seq,
                            cache_dir=cache_dir,
                            **backend_kwargs,
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.error(
                            "precompute_fold[%s]: failed for hash=%s len=%d: %s",
                            backend,
                            h,
                            len(seq),
                            exc,
                        )
                        write_no_fold(h, cache_dir=cache_dir, backend=backend, length=len(seq),
                                      error=str(exc))
                    cached = load_cache(h, cache_dir, backend)
                    if cached is not None:
                        result[h] = cached

    if not skip_missing:
        for h, _ in missing:
            result.setdefault(
                h, {"confidence": None, "metrics": None, "cif_path": None, "pae_path": None}
            )

    return result


def _load_backend(backend: str):
    if backend == "esmfold2":
        from swissisoform.structure.esmfold2 import fold_one as fold_one_esmfold2
        return fold_one_esmfold2
    if backend == "cfef2":
        from swissisoform.structure.cfef2 import fold_batch
        return fold_batch
    if backend == "boltz":
        from swissisoform.structure.boltz import fold_one as fold_one_boltz
        return fold_one_boltz
    if backend == "chai":
        from swissisoform.structure.chai import fold_one as fold_one_chai
        return fold_one_chai
    raise ValueError(f"unknown backend {backend!r}")
