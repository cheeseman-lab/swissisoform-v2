"""Compare-from-layers returns exactly what the site module it replaces returned."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from swissisoform.compare.layered import compare_plm_vep
from swissisoform.config import PipelineConfig
from swissisoform.hashing import protein_hash
from swissisoform.layers import LayerStore
from swissisoform.layers.sources import gpu_sources
from swissisoform.plm.module import PLMVEPModule


def same(a, b) -> bool:
    """Equality that counts NaN == NaN, through dicts and lists."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    return a == b


def _write_llr(cache: Path, seq: str, rng) -> None:
    llr = rng.normal(-1.0, 1.0, len(seq.rstrip("*"))).astype(np.float32)
    np.savez(cache / f"{protein_hash(seq)}.npz", llr=llr)


def test_plm_vep_from_layers_matches_the_module(tmp_path: Path, synthetic_genes) -> None:
    rng = np.random.default_rng(0)
    sites = [s for g in synthetic_genes for s in g.tis_sites]
    for s in sites[:-1]:  # the last site keeps no cache: the no_cache path
        for seq in (s.isoform_protein, s.canonical_protein):
            if seq:
                _write_llr(tmp_path, seq, rng)
    module = PLMVEPModule(PipelineConfig(), cache_dir=tmp_path)
    store = LayerStore(tmp_path / "layers", **gpu_sources(plm_dir=tmp_path))
    run = compare_plm_vep(store, PipelineConfig(), {}).annotate_site
    for s in sites:
        assert run(s) == module.annotate_site(s), s.tis_id


def test_sae_from_layers_matches_the_module(tmp_path: Path, synthetic_genes) -> None:
    from swissisoform.compare.layered import compare_sae
    from swissisoform.plm.sae_module import PIPELINE_KWARGS, SAEFeatureModule

    rng = np.random.default_rng(1)
    sites = [s for g in synthetic_genes for s in g.tis_sites]
    for s in sites[:-1]:
        for seq in (s.isoform_protein, s.canonical_protein):
            if seq:
                L = len(seq.rstrip("*"))
                idx = rng.integers(0, 50, (L, 8)).astype(np.int32)
                val = rng.random((L, 8)).astype(np.float16)
                np.savez(tmp_path / f"{protein_hash(seq)}.npz", idx=idx, val=val, recon_loss=0.1)
    module = SAEFeatureModule(PipelineConfig(), cache_dir=tmp_path, **PIPELINE_KWARGS)
    run = compare_sae(
        LayerStore(tmp_path / "layers", **gpu_sources(sae_dir=tmp_path)), PipelineConfig(), {}
    ).annotate_site
    for s in sites:
        assert run(s) == module.annotate_site(s), s.tis_id


def test_structure_from_layers_matches_the_module(tmp_path: Path, synthetic_genes) -> None:
    from swissisoform.compare.layered import compare_structure
    from swissisoform.structure.fold import cache_path, write_cache
    from swissisoform.structure.module import StructureModule

    rng = np.random.default_rng(2)
    sites = [s for g in synthetic_genes for s in g.tis_sites]
    for i, s in enumerate(sites[:-1]):
        for seq in (s.isoform_protein, s.canonical_protein):
            if not seq:
                continue
            L = len(seq.rstrip("*"))
            status = "failed" if i == 1 else "ok"
            conf = {"plddt": rng.random(L).round(4).tolist()} if status == "ok" else None
            write_cache(
                protein_hash(seq),
                cache_dir=tmp_path,
                confidence=conf,
                metrics={"status": status, "ptm": 0.5, "length": L},
            )
            if status == "ok":
                base = cache_path(tmp_path, "esmfold2", protein_hash(seq))
                np.save(base / "pae.npy", rng.random((L, L)).astype(np.float16))
    module = StructureModule(PipelineConfig(), cache_dir=tmp_path)
    run = compare_structure(
        LayerStore(tmp_path / "layers", **gpu_sources(fold_dir=tmp_path)), PipelineConfig(), {}
    ).annotate_site
    for s in sites:
        assert same(run(s), module.annotate_site(s)), s.tis_id
