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
    for s in sites:
        assert compare_plm_vep(s, store) == module.annotate_site(s), s.tis_id
