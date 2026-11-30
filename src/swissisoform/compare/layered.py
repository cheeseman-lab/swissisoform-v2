"""Canonical-vs-isoform logic that reads layers instead of running a module (§3.5).

Each entry computes what a site module used to compute itself, from the layers
of the ORF's protein and its baseline's, and returns the module's dict unchanged
so the paired table keeps its columns. ``LayerCompare`` puts one in the pipeline
where the module used to be.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from swissisoform.hashing import protein_hash
from swissisoform.layers import LayerStore
from swissisoform.plm.module import DEFAULT_CONSERVED_THRESHOLD, plm_vep_metrics


def _logp_wt(store: LayerStore, protein: str):
    if not protein:
        return None
    td = store.track("esmc", "logp_wt", protein_hash(protein))
    return None if td is None else td.column("logp_wt")


def compare_plm_vep(site: Any, store: LayerStore) -> dict[str, Any]:
    """``plm_vep``: unique vs shared logP(wt) from the ``esmc/logp_wt`` layer."""
    return plm_vep_metrics(
        site,
        _logp_wt(store, site.isoform_protein),
        _logp_wt(store, site.canonical_protein),
        DEFAULT_CONSERVED_THRESHOLD,
    )


#: Site modules whose result compare now computes from layers.
COMPARE_SITE: dict[str, Callable[[Any, LayerStore], dict[str, Any]]] = {
    "plm_vep": compare_plm_vep,
}


class LayerCompare:
    """Stands in the pipeline for a site module that compare now computes."""

    def __init__(self, name: str, store: LayerStore) -> None:
        """Compute *name* from *store*'s layers."""
        self.MODULE_NAME = name
        self._fn = COMPARE_SITE[name]
        self._store = store

    def annotate_site(self, site: Any) -> dict[str, Any]:
        """The module's dict for *site*."""
        return self._fn(site, self._store)


__all__ = ["COMPARE_SITE", "LayerCompare", "compare_plm_vep"]
