"""P-SEA secondary structure of each folded protein, as a protein-keyed Feature layer.

One row per run of one P-SEA state (helix ``a``, strand ``b``, coil ``c``), in
order, keyed by ``protein_hash``; ``start``/``end`` are 0-based half-open
positions in the assignment string. Every run is kept, coil and short ones too,
so the string rebuilds exactly and compare applies ``sse.MIN_LENGTH`` itself.
Status ``ok`` (zero rows: an empty assignment), ``no_data`` when the structure
could not be read, ``not_run`` when the protein has no fold.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

import pandas as pd

from swissisoform.layers.module import LayerModule, LayerSpec
from swissisoform.layers.shapes import NO_DATA, OK
from swissisoform.layers.store import LayerStore
from swissisoform.structure.sse import annotate_sse

MODULE = "sse"
LAYER = "elements"
COLUMNS = ["key", "start", "end", "type", "name", "score", "attrs"]
_TYPE = {"a": "helix", "b": "strand", "c": "coil"}
_STATE = {v: k for k, v in _TYPE.items()}


def runs(sse: str) -> list[tuple[int, int, str]]:
    """``(start, end, state)`` for each run of one state, 0-based half-open."""
    out: list[tuple[int, int, str]] = []
    for i, ch in enumerate(sse):
        if out and out[-1][2] == ch:
            out[-1] = (out[-1][0], i + 1, ch)
        else:
            out.append((i, i + 1, ch))
    return out


def write_sse(
    hashes: Iterable[str],
    cif_path: Callable[[str], str | None],
    store: LayerStore,
    part: str,
) -> int:
    """Assign and write every folded protein in *hashes*; returns the proteins written."""
    rows, status = [], []
    for h in hashes:
        cif = cif_path(h)
        if cif is None:
            continue  # no fold: not_run
        sse = annotate_sse(cif)
        status.append((h, LAYER, OK if sse is not None else NO_DATA))
        for a, b, ch in runs(sse or ""):
            rows.append(
                {
                    "key": h,
                    "start": a,
                    "end": b,
                    "type": _TYPE.get(ch, ch),
                    "name": "sse",
                    "score": None,
                    "attrs": None,
                }
            )
    store.write_rows(MODULE, LAYER, part, pd.DataFrame(rows, columns=COLUMNS))
    store.write_status(MODULE, part, status)
    return len(status)


def read_sse(store: LayerStore, h: str) -> str | None:
    """The protein's assignment string, rebuilt from its runs; None unless ``ok``."""
    fd = store.features(MODULE, LAYER, h)
    if fd.status != OK:
        return None
    df = fd.features.sort_values("start")
    runs_ = zip(df["start"], df["end"], df["type"])
    return "".join(_STATE.get(t, t) * (int(b) - int(a)) for a, b, t in runs_)


class SecondaryStructure(LayerModule):
    """P-SEA secondary structure of every folded protein of a FASTA (a FOLD chunk)."""

    MODULE_NAME = MODULE
    UNIT = "proteins"
    REQUIRES = ("structure",)
    LAYERS = (
        LayerSpec(
            MODULE, LAYER, "feature", "protein", "P-SEA helices and strands of the folded structure"
        ),
    )

    def write_layers(self, catalog, unit: Path, store: LayerStore, part: str) -> int:
        """Assign the FASTA's folded proteins; returns how many."""
        from swissisoform.io.canonical import read_fasta
        from swissisoform.structure.fold import DEFAULT_CACHE_DIR, load_cache
        from swissisoform.structure.module import DEFAULT_BACKEND

        cfg = catalog.config()
        backend = cfg.structure.backend if cfg.structure else DEFAULT_BACKEND

        def cif_path(h: str) -> str | None:
            fold = load_cache(h, DEFAULT_CACHE_DIR, backend)
            return None if fold is None else (fold.get("cif_path") or "")

        return write_sse(read_fasta(unit), cif_path, store, part)


__all__ = ["SecondaryStructure", "read_sse", "runs", "write_sse"]
