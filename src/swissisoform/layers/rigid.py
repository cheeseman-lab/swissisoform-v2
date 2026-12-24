"""Rigid blocks of each folded protein, as a protein-keyed Feature layer.

One row per contiguous run of one block (``structure.rigid.rigid_blocks``),
keyed by ``protein_hash``; ``start``/``end`` are 0-based half-open residue
positions and ``name`` is ``block<k>``, so a block with gaps is several rows
under one name. Residues below the pLDDT floor or in no block have no row.
Status ``ok`` (zero rows: no block cleared the floor and size), ``no_data`` when
the fold has no PAE, ``not_run`` when the protein has no fold.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import pandas as pd

from swissisoform.layers.module import LayerModule, LayerSpec
from swissisoform.layers.shapes import NO_DATA, OK
from swissisoform.layers.store import LayerStore
from swissisoform.structure.rigid import rigid_blocks, rigid_params

MODULE = "rigid"
LAYER = "blocks"
COLUMNS = ["key", "start", "end", "type", "name", "score", "attrs"]


def block_runs(block: list[int]) -> list[tuple[int, int]]:
    """``(start, end)`` of each contiguous run of a sorted block, 0-based half-open."""
    out: list[tuple[int, int]] = []
    for r in block:
        if out and out[-1][1] == r:
            out[-1] = (out[-1][0], r + 1)
        else:
            out.append((r, r + 1))
    return out


def write_rigid(
    hashes: Iterable[str],
    load_fold: Callable[[str], dict[str, Any] | None],
    store: LayerStore,
    part: str,
    **params: Any,
) -> int:
    """Split and write every folded protein in *hashes*; returns the proteins written.

    ``load_fold`` returns ``fold.load_cache``'s dict; *params* go to ``rigid_blocks``.
    """
    from swissisoform.structure.compare import load_pae

    rows, status = [], []
    for h in hashes:
        fold = load_fold(h)
        plddt = ((fold or {}).get("confidence") or {}).get("plddt")
        if plddt is None:
            continue  # no fold: not_run
        blocks = rigid_blocks(plddt, load_pae(fold.get("pae_path")), **params)
        status.append((h, LAYER, OK if blocks is not None else NO_DATA))
        for k, block in enumerate(blocks or []):
            for a, b in block_runs(block):
                rows.append(
                    {
                        "key": h,
                        "start": a,
                        "end": b,
                        "type": "rigid",
                        "name": f"block{k}",
                        "score": None,
                        "attrs": None,
                    }
                )
    store.write_rows(MODULE, LAYER, part, pd.DataFrame(rows, columns=COLUMNS))
    store.write_status(MODULE, part, status)
    return len(status)


def read_rigid(store: LayerStore, h: str) -> list[list[int]] | None:
    """The protein's blocks, rebuilt from their runs; None unless ``ok``."""
    fd = store.features(MODULE, LAYER, h)
    if fd.status != OK:
        return None
    blocks: dict[str, list[int]] = {}
    for a, b, name in zip(fd.features["start"], fd.features["end"], fd.features["name"]):
        blocks.setdefault(name, []).extend(range(int(a), int(b)))
    return sorted((sorted(b) for b in blocks.values()), key=lambda b: b[0])


class RigidBlocks(LayerModule):
    """Rigid blocks (pLDDT floor + PAE communities) of every folded protein of a FASTA."""

    MODULE_NAME = MODULE
    UNIT = "proteins"
    REQUIRES = ("structure",)
    LAYERS = (
        LayerSpec(
            MODULE,
            LAYER,
            "feature",
            "protein",
            "Rigid blocks of the folded structure: confident residues grouped by low PAE",
        ),
    )

    def write_layers(self, catalog, unit: Path, store: LayerStore, part: str) -> int:
        """Split the FASTA's folded proteins; returns how many."""
        from swissisoform.io.canonical import read_fasta
        from swissisoform.structure.fold import DEFAULT_CACHE_DIR, load_cache
        from swissisoform.structure.module import DEFAULT_BACKEND

        cfg = catalog.config()
        backend = cfg.structure.backend if cfg.structure else DEFAULT_BACKEND
        return write_rigid(
            read_fasta(unit),
            lambda h: load_cache(h, DEFAULT_CACHE_DIR, backend),
            store,
            part,
            **rigid_params(cfg.structure),
        )


__all__ = ["RigidBlocks", "block_runs", "read_rigid", "write_rigid"]
