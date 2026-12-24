"""Canonical-vs-isoform logic that reads layers instead of running a module (§3.5).

Each entry computes what a site module used to compute itself, from the layers
of the ORF's protein and its baseline's, and returns the module's dict unchanged
so the paired table keeps its columns. ``LayerCompare`` puts one in the pipeline
where the module used to be.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from swissisoform.clinical.module import ClinicalModule
from swissisoform.config import PipelineConfig
from swissisoform.hashing import protein_hash
from swissisoform.layers import NOT_RUN, OK, LayerStore
from swissisoform.layers.frame import FrameLayer
from swissisoform.layers.initiation import KozakLayer, baseline_start
from swissisoform.layers.rigid import read_rigid
from swissisoform.layers.sse import read_sse
from swissisoform.layers.variants import read_variants
from swissisoform.modules.conservation import ConservationModule
from swissisoform.modules.core_identity import CoreIdentityModule
from swissisoform.modules.initiation_context import kozak_features
from swissisoform.modules.variant_intersection import VariantIntersectionModule
from swissisoform.modules.varianteffect import VariantEffectModule
from swissisoform.plm.module import DEFAULT_CONSERVED_THRESHOLD, plm_vep_metrics
from swissisoform.plm.sae_module import PIPELINE_KWARGS as SAE_PIPELINE_KWARGS
from swissisoform.plm.sae_module import SAEFeatureModule
from swissisoform.structure.module import DEFAULT_BACKEND, StructureModule


def _logp_wt(store: LayerStore, protein: str):
    if not protein:
        return None
    td = store.track("esmc", "logp_wt", protein_hash(protein))
    return None if td is None else td.column("logp_wt")


class _PLMVEP:
    def __init__(self, store: LayerStore) -> None:
        self._store = store

    def annotate_site(self, site: Any) -> dict[str, Any]:
        return plm_vep_metrics(
            site,
            _logp_wt(self._store, site.isoform_protein),
            _logp_wt(self._store, site.canonical_protein),
            DEFAULT_CONSERVED_THRESHOLD,
        )


def compare_plm_vep(store: LayerStore, cfg: PipelineConfig, ctx: dict) -> Any:
    """``plm_vep``: unique vs shared logP(wt) from the ``esmc/logp_wt`` layer."""
    return _PLMVEP(store)


def compare_sae(store: LayerStore, cfg: PipelineConfig, ctx: dict) -> Any:
    """``sae``: features gained, lost and in the unique region, from the ``sae`` layers."""

    def features(h: str) -> dict[str, Any] | None:
        idx = store.track("sae", "feature_idx", h)
        val = store.track("sae", "feature_val", h)
        return None if idx is None or val is None else {"idx": idx.values, "val": val.values}

    return SAEFeatureModule(cfg, load_features=features, **SAE_PIPELINE_KWARGS)


def fold_from_layers(store: LayerStore, h: str) -> dict[str, Any] | None:
    """``structure.fold.load_cache``'s dict, built from the ``fold`` layers."""
    scalars = store.scalars("fold", "scalars", h)
    if scalars.status == NOT_RUN:
        return None
    metrics = dict(scalars.values)
    out: dict[str, Any] = {}
    plddt = store.track("fold", "plddt", h)
    if plddt is not None:
        out["confidence"] = {"plddt": plddt.column("plddt").tolist()}
    out["cif_path"] = metrics.pop("cif_path", None)
    out["pae_path"] = metrics.pop("pae_path", None)
    out["metrics"] = metrics
    return out


def compare_structure(store: LayerStore, cfg: PipelineConfig, ctx: dict) -> Any:
    """``structure``: region pLDDT, TM-score, RMSD, PAE blocks, SSE, from the ``fold`` layers."""
    backend = cfg.structure.backend if cfg.structure else DEFAULT_BACKEND
    return StructureModule(
        cfg,
        backend=backend,
        load_fold=lambda h: fold_from_layers(store, h),
        load_sse=lambda h: read_sse(store, h),
        load_blocks=lambda h: read_rigid(store, h),
    )


def compare_conservation(store: LayerStore, cfg: PipelineConfig, ctx: dict) -> Any:
    """``conservation``: TIS, Kozak and unique/shared region means from ``conservation/bases``."""
    from swissisoform.layers.conservation import LAYER, MODULE

    def bases(track: str, chrom: str, intervals: list[tuple[int, int]]):
        if store.status(MODULE, LAYER, chrom) != OK:
            return None
        parts = [store.genome_track(MODULE, LAYER, chrom, a, b) for a, b in intervals]
        return np.concatenate([np.empty(0)] + [td.column(track) for td in parts if td is not None])

    return ConservationModule(cfg, load_bases=bases)


def compare_core_identity(store: LayerStore, cfg: PipelineConfig, ctx: dict) -> Any:
    """``core_identity``: lengths, differential length, frame, from the ORF and its baseline."""
    return CoreIdentityModule(cfg)


class _Initiation:
    def __init__(self, store: LayerStore) -> None:
        self._kozak = KozakLayer(store)

    def annotate_site(self, site: Any) -> dict[str, Any]:
        got = self._kozak.get(site.chrom, site.strand, site.position)
        return dict(got) if got is not None else kozak_features(None)

    def annotate_canonical_site(self, site: Any) -> dict[str, Any] | None:
        pos = baseline_start(site.canonical_orf_exons, site.strand)
        got = self._kozak.get(site.chrom, site.strand, pos)
        return dict(got) if got and got.get("kozak_context") else None


def compare_initiation_context(store: LayerStore, cfg: PipelineConfig, ctx: dict) -> Any:
    """``initiation_context``: Kozak rows of the ORF's start and its baseline's (the twin)."""
    return _Initiation(store)


def compare_conservation_frame(store: LayerStore, cfg: PipelineConfig, ctx: dict) -> Any:
    """``conservation_frame``: clade aggregates rebuilt from the species and site layers."""
    return FrameLayer(store)


def compare_variant_intersection(store: LayerStore, cfg: PipelineConfig, ctx: dict) -> Any:
    """``variant_intersection``: each variant in the isoform's frame, tagged unique/shared."""
    return VariantIntersectionModule(validator=ctx["validator"])


def compare_varianteffect(store: LayerStore, cfg: PipelineConfig, ctx: dict) -> Any:
    """``varianteffect``: ΔLLR from the ``esmc/aa_logprobs`` layer, plus AlphaMissense."""

    def aa_logprobs(h: str):
        td = store.track("esmc", "aa_logprobs", h)
        return None if td is None else td.values

    return VariantEffectModule(
        cfg,
        alphamissense_db=cfg.clinical.alphamissense_db if cfg.clinical else None,
        load_aa_logprobs=aa_logprobs,
    )


def clinical_from_layers(store: LayerStore, cfg: PipelineConfig, genes: list, validator) -> Any:
    """``ClinicalModule`` with its per-gene cache read from the ``variants`` layer.

    One list of records per gene, shared by the gene's canonical and its ORFs,
    as ``run.py``'s fetch leaves it.
    """
    module = ClinicalModule(cfg, validator=validator)
    module._variant_cache.update(read_variants(store, [g.gene_name for g in genes]))
    return module


#: Site modules compare now computes: name -> factory(store, cfg, ctx) returning an
#: object with ``annotate_site`` (and ``annotate_canonical_site`` for a twin).
COMPARE_SITE: dict[str, Callable[[LayerStore, PipelineConfig], Any]] = {
    "plm_vep": compare_plm_vep,
    "sae": compare_sae,
    "structure": compare_structure,
    "conservation": compare_conservation,
    "conservation_frame": compare_conservation_frame,
    "core_identity": compare_core_identity,
    "initiation_context": compare_initiation_context,
    "variant_intersection": compare_variant_intersection,
    "varianteffect": compare_varianteffect,
}


class LayerCompare:
    """Stands in the pipeline for a site module that compare now computes."""

    def __init__(
        self, name: str, store: LayerStore, cfg: PipelineConfig, ctx: dict | None = None
    ) -> None:
        """Compute *name* from *store*'s layers (*ctx*: shared helpers, e.g. the validator)."""
        self.MODULE_NAME = name
        self._impl = COMPARE_SITE[name](store, cfg, ctx or {})

    def __getattr__(self, attr: str) -> Any:
        """``annotate_site``, and ``annotate_canonical_site`` where the module has a twin.

        The pipeline finds the twin with ``getattr``, so it is forwarded, not defined.
        """
        return getattr(self._impl, attr)


__all__ = [
    "COMPARE_SITE",
    "LayerCompare",
    "compare_plm_vep",
    "compare_sae",
    "clinical_from_layers",
    "compare_conservation",
    "compare_conservation_frame",
    "compare_core_identity",
    "compare_initiation_context",
    "compare_structure",
    "compare_variant_intersection",
    "compare_varianteffect",
    "fold_from_layers",
]
