"""Canonical-vs-isoform logic that reads layers instead of running a module (§3.5).

Each entry computes what a site module used to compute itself, from the layers
of the ORF's protein and its baseline's, and returns the module's dict unchanged
so the paired table keeps its columns. ``LayerCompare`` puts one in the pipeline
where the module used to be.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from swissisoform.config import PipelineConfig
from swissisoform.hashing import protein_hash
from swissisoform.layers import NOT_RUN, LayerStore
from swissisoform.plm.module import DEFAULT_CONSERVED_THRESHOLD, plm_vep_metrics
from swissisoform.plm.sae_module import PIPELINE_KWARGS as SAE_PIPELINE_KWARGS
from swissisoform.plm.sae_module import SAEFeatureModule
from swissisoform.structure.module import StructureModule


def _logp_wt(store: LayerStore, protein: str):
    if not protein:
        return None
    td = store.track("esmc", "logp_wt", protein_hash(protein))
    return None if td is None else td.column("logp_wt")


def compare_plm_vep(store: LayerStore) -> Callable[[Any], dict[str, Any]]:
    """``plm_vep``: unique vs shared logP(wt) from the ``esmc/logp_wt`` layer."""

    def run(site: Any) -> dict[str, Any]:
        return plm_vep_metrics(
            site,
            _logp_wt(store, site.isoform_protein),
            _logp_wt(store, site.canonical_protein),
            DEFAULT_CONSERVED_THRESHOLD,
        )

    return run


def compare_sae(store: LayerStore) -> Callable[[Any], dict[str, Any]]:
    """``sae``: features gained, lost and in the unique region, from the ``sae`` layers."""

    def features(h: str) -> dict[str, Any] | None:
        idx = store.track("sae", "feature_idx", h)
        val = store.track("sae", "feature_val", h)
        return None if idx is None or val is None else {"idx": idx.values, "val": val.values}

    module = SAEFeatureModule(PipelineConfig(), load_features=features, **SAE_PIPELINE_KWARGS)
    return module.annotate_site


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


def compare_structure(store: LayerStore) -> Callable[[Any], dict[str, Any]]:
    """``structure``: region pLDDT, TM-score, RMSD, PAE blocks, SSE, from the ``fold`` layers."""
    module = StructureModule(PipelineConfig(), load_fold=lambda h: fold_from_layers(store, h))
    return module.annotate_site


#: Site modules whose result compare now computes from layers: name -> factory(store).
COMPARE_SITE: dict[str, Callable[[LayerStore], Callable[[Any], dict[str, Any]]]] = {
    "plm_vep": compare_plm_vep,
    "sae": compare_sae,
    "structure": compare_structure,
}


class LayerCompare:
    """Stands in the pipeline for a site module that compare now computes."""

    def __init__(self, name: str, store: LayerStore) -> None:
        """Compute *name* from *store*'s layers."""
        self.MODULE_NAME = name
        self._fn = COMPARE_SITE[name](store)

    def annotate_site(self, site: Any) -> dict[str, Any]:
        """The module's dict for *site*."""
        return self._fn(site)


__all__ = [
    "COMPARE_SITE",
    "LayerCompare",
    "compare_plm_vep",
    "compare_sae",
    "compare_structure",
    "fold_from_layers",
]
