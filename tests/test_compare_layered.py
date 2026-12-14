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
                base = cache_path(tmp_path, "ef2-fast", protein_hash(seq))
                np.save(base / "pae.npy", rng.random((L, L)).astype(np.float16))
    module = StructureModule(PipelineConfig(), cache_dir=tmp_path)
    run = compare_structure(
        LayerStore(tmp_path / "layers", **gpu_sources(fold_dir=tmp_path)), PipelineConfig(), {}
    ).annotate_site
    for s in sites:
        assert same(run(s), module.annotate_site(s)), s.tis_id


def test_sse_from_layer_matches_the_module(tmp_path: Path, synthetic_genes, monkeypatch) -> None:
    import swissisoform.layers.sse as sse_layer
    import swissisoform.structure.module as structure_module
    from swissisoform.structure.module import StructureModule

    rng = np.random.default_rng(3)
    proteins = {
        protein_hash(q): q.rstrip("*")
        for g in synthetic_genes
        for s in g.tis_sites
        for q in (s.isoform_protein, s.canonical_protein)
        if q
    }
    # A P-SEA string per CIF; one unreadable structure (None) and one empty assignment.
    assigned = {h: "".join(rng.choice(list("aabbccc"), len(q))) for h, q in proteins.items()}
    hs = sorted(proteins)
    assigned[hs[0]], assigned[hs[1]] = None, ""
    fake = lambda cif: assigned[Path(cif).stem] if cif else None  # noqa: E731
    monkeypatch.setattr(structure_module, "annotate_sse", fake)
    monkeypatch.setattr(sse_layer, "annotate_sse", fake)

    folds = {
        h: {
            "cif_path": f"/nowhere/{h}.cif",
            "confidence": {"plddt": rng.random(len(q)).round(4).tolist()},
            "metrics": {"status": "ok", "ptm": 0.5, "length": len(q)},
        }
        for h, q in proteins.items()
        if h != hs[2]  # one protein without a fold: not_run
    }
    store = LayerStore(tmp_path)
    sse_layer.write_sse(hs, lambda h: (folds.get(h) or {}).get("cif_path"), store, "chunk_0")
    for h in hs:
        want = assigned[h] if h in folds else None
        assert sse_layer.read_sse(store, h) == want, h

    module = StructureModule(PipelineConfig(), load_fold=folds.get)
    layered = StructureModule(
        PipelineConfig(), load_fold=folds.get, load_sse=lambda h: sse_layer.read_sse(store, h)
    )
    for s in (s for g in synthetic_genes for s in g.tis_sites):
        assert same(layered.annotate_site(s), module.annotate_site(s)), s.tis_id


class _Genome:
    """A ``pysam.FastaFile`` stand-in over one random chromosome."""

    def __init__(self, seq: str) -> None:
        self.seq = seq

    def fetch(self, chrom: str, start: int, end: int) -> str:
        if chrom != "chr1" or end > len(self.seq):
            raise ValueError("out of range")
        return self.seq[start:end]


def test_initiation_context_from_layers_matches_the_module(tmp_path: Path) -> None:
    from types import SimpleNamespace

    import pandas as pd

    from swissisoform.assembly import canonical_start_position, extract_kozak_context
    from swissisoform.compare.layered import compare_initiation_context
    from swissisoform.layers.initiation import write_kozak
    from swissisoform.modules.initiation_context import InitiationContextModule

    rng = np.random.default_rng(1)
    genome = _Genome("".join(rng.choice(list("ACGT"), 400)))
    # (strand, position, baseline exons): plus and minus, one without a baseline,
    # one whose start sits at the chromosome's edge (no window).
    cases = [
        ("+", 120, [[60, 90], [110, 200]]),
        ("-", 300, [[200, 260], [280, 330]]),
        ("+", 150, []),
        ("+", 5, [[2, 40]]),
    ]
    orfs = pd.DataFrame(
        [
            {"chrom": "chr1", "strand": st, "position": p, "canonical_orf_exons": ex}
            for st, p, ex in cases
        ]
    )
    store = LayerStore(tmp_path)
    write_kozak(orfs, genome, store, "shard_0")
    impl = compare_initiation_context(LayerStore(tmp_path), PipelineConfig(), {})
    module = InitiationContextModule(PipelineConfig())
    for st, p, ex in cases:
        canon = canonical_start_position([tuple(e) for e in ex], st)
        site = SimpleNamespace(
            chrom="chr1",
            strand=st,
            position=p,
            canonical_orf_exons=ex,
            kozak_context=extract_kozak_context(genome, "chr1", p, st),
            canonical_kozak_context=(
                extract_kozak_context(genome, "chr1", canon, st) if canon is not None else None
            ),
        )
        assert same(impl.annotate_site(site), module.annotate_site(site))
        assert same(impl.annotate_canonical_site(site), module.annotate_canonical_site(site))
