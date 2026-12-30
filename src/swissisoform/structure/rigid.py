"""Rigid blocks of one predicted structure, from its pLDDT and PAE.

A rigid block is a set of residues whose relative placement the model is
confident about: each residue clears a pLDDT floor, and the block is a community
of the graph whose edges join residue pairs with low PAE (Croll's
``pae_to_domains``, networkx variant). Modularity splits even a fully rigid
protein, so communities are merged back by average linkage while their mean
PAE to each other stays below the edge cutoff: blocks stay apart only where the
model is unsure how they are arranged, and a linker confident about two domains
cannot join them. A community can also be a chain of residues each confident only
about its sequence neighbours (a band along the PAE diagonal, typical of long
helices and linkers with middling pLDDT); a block whose mean internal PAE is not
below ``block_pae_max`` is dropped as not rigid. A superposition spanning two
blocks, or across a chain, would measure noise in an arrangement, not a change
of fold.

Computed from one structure alone: comparing two structures' blocks is compare's
job (``structure.compare.shared_block_rmsd``).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

#: Defaults; the workflow takes them from ``StructureConfig``.
PLDDT_MIN = 0.70
PAE_EDGE_MAX = 5.0
MIN_BLOCK = 20
#: Modularity resolution: below 1 favours fewer, larger blocks.
RESOLUTION = 1.0
#: Mean internal PAE (Å) a block must stay below to count as rigid. Block means are
#: bimodal (rigid 0-5 Å, residue chains 12-30 Å; issue #26), and this sits in the gap.
BLOCK_PAE_MAX = 10.0
#: PAE floor for the 1/PAE edge weight, so a zero entry cannot give an infinite weight.
_PAE_FLOOR = 0.1


def rigid_blocks(
    plddt: Any,
    pae: Any,
    *,
    plddt_min: float = PLDDT_MIN,
    edge_max: float = PAE_EDGE_MAX,
    min_block: int = MIN_BLOCK,
    resolution: float = RESOLUTION,
    block_pae_max: float = BLOCK_PAE_MAX,
) -> list[list[int]] | None:
    """The protein's rigid blocks, as sorted 0-based residue indices.

    Args:
        plddt: Per-residue pLDDT, 0-1 scale, length L.
        pae: ``L×L`` PAE matrix (Å). PAE is asymmetric; an edge needs both
            directions below ``edge_max`` (the max of the two is used).
        plddt_min: Residues below this are in no block.
        edge_max: PAE (Å) below which two residues are joined.
        min_block: Blocks smaller than this are dropped.
        resolution: Greedy-modularity resolution.
        block_pae_max: Blocks whose mean internal PAE (Å) is not below this are dropped.

    Returns:
        Blocks ordered by first residue (possibly empty), or ``None`` when PAE
        or pLDDT is missing or their shapes disagree.
    """
    if pae is None or plddt is None:
        return None
    m = np.asarray(pae, dtype=float)
    p = np.asarray(plddt, dtype=float)
    if m.ndim != 2 or m.shape[0] != m.shape[1] or p.shape != (m.shape[0],):
        logger.warning("rigid_blocks: PAE %s does not match pLDDT %s", m.shape, p.shape)
        return None

    import networkx as nx
    from networkx.algorithms.community import greedy_modularity_communities

    keep = np.flatnonzero(p >= plddt_min)
    if len(keep) < min_block:
        return []
    sub = m[np.ix_(keep, keep)]
    sym = np.maximum(sub, sub.T)
    ii, jj = np.nonzero(np.triu(sym < edge_max, k=1))
    weights = 1.0 / np.maximum(sym[ii, jj], _PAE_FLOOR)

    g = nx.Graph()
    g.add_nodes_from(range(len(keep)))
    g.add_weighted_edges_from(zip(ii.tolist(), jj.tolist(), weights.tolist()))
    communities = [
        sorted(c) for c in greedy_modularity_communities(g, weight="weight", resolution=resolution)
    ]
    merged = _merge_confident(communities, sym, edge_max)
    blocks = [
        sorted(int(keep[k]) for k in c)
        for c in merged
        if len(c) >= min_block and sym[np.ix_(c, c)].mean() < block_pae_max
    ]
    return sorted(blocks, key=lambda b: b[0])


def _merge_confident(
    communities: list[list[int]], sym: np.ndarray, edge_max: float
) -> list[list[int]]:
    """Average-linkage merge of communities while their mean PAE stays below *edge_max*.

    Each step joins the two current groups with the lowest mean symmetrised PAE
    between them and recomputes against the merged group, so A and B are never
    joined through a linker confident about each: (A + linker) vs B averages in
    the high A-B PAE.
    """
    groups = [list(c) for c in communities]
    n = len(groups)
    if n < 2:
        return groups
    # Sum of PAE between every pair of groups; a merge adds rows, so means stay exact.
    total = np.array(
        [[sym[np.ix_(groups[a], groups[b])].sum() for b in range(n)] for a in range(n)]
    )
    size = np.array([len(c) for c in groups], dtype=float)
    alive = np.ones(n, dtype=bool)
    while alive.sum() > 1:
        mean = total / np.outer(size, size)
        mean[~alive, :] = np.inf
        mean[:, ~alive] = np.inf
        np.fill_diagonal(mean, np.inf)
        a, b = np.unravel_index(np.argmin(mean), mean.shape)
        if mean[a, b] >= edge_max:
            break
        groups[a].extend(groups[b])
        total[a, :] += total[b, :]
        total[:, a] += total[:, b]
        size[a] += size[b]
        alive[b] = False
    return [groups[k] for k in range(n) if alive[k]]


def rigid_params(structure_cfg: Any | None) -> dict[str, Any]:
    """``rigid_blocks`` keyword arguments from a ``StructureConfig`` (defaults when None)."""
    if structure_cfg is None:
        return {}
    return {
        "plddt_min": structure_cfg.rigid_plddt_min,
        "edge_max": structure_cfg.rigid_pae_edge_max,
        "min_block": structure_cfg.rigid_min_block,
        "resolution": structure_cfg.rigid_resolution,
        "block_pae_max": structure_cfg.rigid_block_pae_max,
    }


__all__ = [
    "BLOCK_PAE_MAX",
    "MIN_BLOCK",
    "PAE_EDGE_MAX",
    "PLDDT_MIN",
    "RESOLUTION",
    "rigid_blocks",
    "rigid_params",
]
