"""The GPU caches read as layers, in place (planned_refactor.md §3.2, "reader only").

The caches are already per ``protein_hash`` and versioned by model revision, so
the store reads them through these sources rather than copying them:

* ``esmc/logp_wt``: (L, 1), log P(wild type) per residue (the cache's ``llr``);
* ``esmc/aa_logprobs``: (L, 20), log P per amino acid, columns ``STANDARD_AA``;
* ``sae/feature_idx`` and ``sae/feature_val``: (L, K) top-k SAE features per residue;
* ``fold/plddt``: (L, 1) per-residue pLDDT, and the ``fold/pae`` pair (L, L).

``fold_scalars`` gives the fold's whole-protein values (status, pTM, mean pLDDT).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from swissisoform.layers.module import LayerSpec
from swissisoform.plm.embed import DEFAULT_CACHE_DIR as PLM_CACHE_DIR
from swissisoform.plm.embed import STANDARD_AA
from swissisoform.plm.embed import load_cache as load_plm
from swissisoform.plm.sae import DEFAULT_SAE_CACHE_DIR, load_sae_cache
from swissisoform.structure.fold import DEFAULT_BACKEND
from swissisoform.structure.fold import DEFAULT_CACHE_DIR as FOLD_CACHE_DIR
from swissisoform.structure.fold import load_cache as load_fold


def _gpu(module: str, name: str, shape: str, description: str) -> LayerSpec:
    return LayerSpec(module, name, shape, "protein", description, stored=False)


#: Layers read in place from the GPU caches: ESMC / SAE / FOLD write them, no layer module does.
GPU_LAYERS = (
    _gpu("esmc", "logp_wt", "track", "ESM-C log P of the wild-type residue"),
    _gpu("esmc", "aa_logprobs", "track", "ESM-C log P of each amino acid"),
    _gpu("sae", "feature_idx", "track", "top-k SAE feature indices"),
    _gpu("sae", "feature_val", "track", "top-k SAE feature activations"),
    _gpu("fold", "plddt", "track", "per-residue pLDDT"),
    _gpu("fold", "pae", "pair", "predicted aligned error"),
    _gpu("fold", "scalars", "scalar", "fold metrics and file paths"),
)


def gpu_sources(
    plm_dir: Path = PLM_CACHE_DIR,
    sae_dir: Path = DEFAULT_SAE_CACHE_DIR,
    fold_dir: Path = FOLD_CACHE_DIR,
    backend: str = DEFAULT_BACKEND,
) -> dict[str, dict]:
    """``track_sources``, ``pair_sources``, ``scalar_sources`` for :class:`LayerStore`."""

    def plm(field: str, names: list[str]):
        def read(h: str):
            c = load_plm(h, plm_dir)
            if c is None or field not in c:
                return None
            v = np.asarray(c[field])
            return (v[:, None] if v.ndim == 1 else v), names

        return read

    def sae(field: str):
        def read(h: str):
            c = load_sae_cache(h, sae_dir)
            if c is None:
                return None
            v = np.asarray(c[field])
            return v, [f"k{i}" for i in range(v.shape[1])]

        return read

    def plddt(h: str):
        c = load_fold(h, fold_dir, backend)
        plddt = ((c or {}).get("confidence") or {}).get("plddt")
        if plddt is None:
            return None
        return np.asarray(plddt, dtype=float)[:, None], ["plddt"]

    def pae(h: str):
        c = load_fold(h, fold_dir, backend)
        if c is None or not c.get("pae_path") or not Path(c["pae_path"]).exists():
            return None
        return np.load(c["pae_path"])

    tracks = {
        ("esmc", "logp_wt"): plm("llr", ["logp_wt"]),
        ("esmc", "aa_logprobs"): plm("aa_logprobs", list(STANDARD_AA)),
        ("sae", "feature_idx"): sae("idx"),
        ("sae", "feature_val"): sae("val"),
        ("fold", "plddt"): plddt,
    }
    return {
        "track_sources": tracks,
        "pair_sources": {("fold", "pae"): pae},
        "scalar_sources": {("fold", "scalars"): lambda h: fold_scalars(h, fold_dir, backend)},
    }


def fold_scalars(
    h: str, fold_dir: Path = FOLD_CACHE_DIR, backend: str = DEFAULT_BACKEND
) -> dict[str, Any] | None:
    """The fold's ``metrics.json`` (status, ptm, plddt_mean, …) plus the CIF and PAE paths."""
    c = load_fold(h, fold_dir, backend)
    if c is None:
        return None
    return {**c.get("metrics", {}), "cif_path": c.get("cif_path"), "pae_path": c.get("pae_path")}


__all__ = ["GPU_LAYERS", "fold_scalars", "gpu_sources"]
