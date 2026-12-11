"""Per-isoform conservation views for the site, read from a campaign's layer store.

Two JSON-ready dicts, one per isoform, for ``swissisoform_site.plots.conservation``
to draw:

* :func:`isoform_conservation`: PhyloP and PhastCons per residue (the codon's mean)
  over the ORF the unique region lies on, with each residue marked unique or not
  (issue #27). From ``conservation/bases``.
* :func:`species_tree_view`: the species tree pruned to the scored species, each
  leaf with its reading-frame result over the unique region (issue #5). From the
  ``conservationframe`` layers (``FrameLayer``).

:func:`write_conservation_views` writes both for every ORF of a run into one
parquet (``scripts/site/build_conservation_views.py``), which ``prepare_deploy.sh``
stages: the site reads that file, never the store.

A value that could not be read is None, never 0: a residue with no extracted base,
a species that did not align, an ORF the frame module did not score.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from swissisoform.conservation_frame.tree import Node, parse_newick
from swissisoform.contract import FRAME_OUTCOMES, SEPARATE_ORF_TYPES
from swissisoform.coords import (
    iter_coding_positions,
    position_in_intervals,
    unique_shared_intervals,
)
from swissisoform.layers.conservation import LAYER, MODULE, TRACKS
from swissisoform.layers.frame import SPECIES_FIELDS, FrameLayer
from swissisoform.layers.shapes import NOT_RUN, OK
from swissisoform.layers.store import LayerStore


def residue_conservation(
    store: LayerStore,
    chrom: str,
    strand: str,
    exons: Sequence[Sequence[int]] | None,
    unique: Sequence[Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Each track's mean over each codon of an ORF's *exons*, in protein order.

    Args:
        store: The campaign's layer store.
        chrom: Chromosome of the ORF.
        strand: ``+`` or ``-``.
        exons: The ORF's exons (0-based half-open, ascending).
        unique: Genomic unique-region intervals; None when they cannot be derived.

    Returns:
        ``{"status", "tracks": {track: [value | None per residue]}, "unique"}``:
        status ``ok``, ``no_skeleton`` (no exons) or ``not_run`` (the chromosome's
        bases were not extracted); ``unique`` is one bool per residue (a codon with
        any base in the unique region), or None when *unique* is None.
    """
    exons = [(int(a), int(b)) for a, b in (exons if exons is not None else [])]
    if not exons:
        return {"status": "no_skeleton", "tracks": {t: [] for t in TRACKS}, "unique": None}
    if store.status(MODULE, LAYER, chrom) != OK:
        return {"status": NOT_RUN, "tracks": {t: [] for t in TRACKS}, "unique": None}
    lo, hi = min(a for a, _ in exons), max(b for _, b in exons)
    td = store.genome_track(MODULE, LAYER, chrom, lo, hi)
    if td is None:
        return {"status": NOT_RUN, "tracks": {t: [] for t in TRACKS}, "unique": None}
    walk = list(iter_coding_positions(exons, strand))
    n_res = len(walk) // 3
    rows = np.array([gpos - 1 - lo for gpos, _ in walk[: n_res * 3]], dtype=np.int64)
    tracks: dict[str, list[float | None]] = {}
    for t in TRACKS:
        codons = td.column(t)[rows].reshape(n_res, 3)
        tracks[t] = [None if np.isnan(c).all() else round(float(np.nanmean(c)), 4) for c in codons]
    flags = None
    if unique is not None:
        iv = [(int(a), int(b)) for a, b in unique]
        in_unique = [position_in_intervals(gpos, iv) for gpos, _ in walk[: n_res * 3]]
        flags = [any(in_unique[i * 3 : i * 3 + 3]) for i in range(n_res)]
    return {"status": OK, "tracks": tracks, "unique": flags}


def isoform_conservation(store: LayerStore, orf: Mapping[str, Any]) -> dict[str, Any]:
    """Per-residue conservation for one row of the catalog's ``orfs`` table.

    A truncation's unique region is canonical sequence it lacks, so its track is
    drawn over the canonical ORF (``frame = "canonical"``); every other ORF type over
    its own. Without the canonical exons the unique region of a non-separate ORF
    cannot be derived, and ``unique`` is None rather than the whole ORF.
    """
    orf_type = str(orf["orf_type"])
    orf_exons = _intervals(orf.get("orf_exons"))
    canonical = _intervals(orf.get("canonical_orf_exons"))
    separate = orf_type in SEPARATE_ORF_TYPES
    is_trunc = orf_type == "truncated"
    unique = None
    if separate or (orf_exons and canonical):
        unique, _ = unique_shared_intervals(is_trunc, orf_exons, canonical, separate_orf=separate)
    exons = canonical if is_trunc else orf_exons
    out = residue_conservation(store, str(orf["chrom"]), str(orf["strand"]), exons, unique)
    return {
        "tis_id": str(orf["tis_id"]),
        "orf_type": orf_type,
        "frame": "canonical" if is_trunc else "isoform",
        **out,
    }


def frame_outcome(row: Any) -> str:
    """One species' reading-frame result over a region (``contract.FRAME_OUTCOMES``).

    A species that did not align is ``not_aligned``, not a broken frame. Of the
    aligned, a frameshift or premature stop breaks the frame; a changed start codon
    on an unbroken frame is ``start_lost``.
    """
    if not getattr(row, "aligned", None):
        return "not_aligned"
    if (getattr(row, "n_frameshifts", None) or 0) > 0:
        return "frameshift"
    if getattr(row, "premature_stop", None):
        return "premature_stop"
    if getattr(row, "start_codon_conserved", None) is False:
        return "start_lost"
    if getattr(row, "frame_intact", None):
        return "intact"
    return "not_evaluable"


def prune_tree(root: Node, keep: set[str]) -> dict[str, Any] | None:
    """*root* as nested ``{"name", "children"}`` with only the leaves in *keep*.

    Internal nodes left with one child are dropped, so every remaining split is
    between kept species. None when no kept leaf is under *root*.
    """
    if not root.children:
        return {"name": root.name, "children": []} if root.name in keep else None
    children = [c for c in (prune_tree(ch, keep) for ch in root.children) if c is not None]
    if not children:
        return None
    if len(children) == 1:
        return children[0]
    return {"name": root.name, "children": children}


def species_tree_view(frame: FrameLayer, tis_id: str, region: str = "unique") -> dict[str, Any]:
    """The species tree for one ORF, each scored species with its frame result.

    Returns:
        ``{"tis_id", "region", "status", "reference", "tree", "leaves"}``. ``status``
        is the ORF's frame status (``ok`` or why it has no metrics); ``tree`` is the
        pruned tree, None when the run stored no Newick or no species was scored
        for this ORF; ``leaves`` maps each scored
        species to its ``outcome``, ``clades`` and the stored per-species fields.
    """
    status = frame.site_status(tis_id)
    got = frame.species(tis_id, region) if status == OK else None
    if status == OK and got is None:
        status = "no_alignment"  # as FrameLayer.annotate_site reads a scored ORF with no rows
    leaves: dict[str, dict[str, Any]] = {}
    for clade, rows in zip(("primate", "mammalian"), got or ([], [])):
        for r in rows:
            leaf = leaves.get(r.species)
            if leaf is None:
                leaf = leaves[r.species] = {
                    "outcome": frame_outcome(r),
                    "clades": [],
                    **{f: _plain(getattr(r, f)) for f in SPECIES_FIELDS},
                }
            leaf["clades"].append(clade)
    reference = frame.reference
    tree = None
    if frame.newick and leaves:
        tree = prune_tree(parse_newick(frame.newick), set(leaves) | {reference})
    return {
        "tis_id": tis_id,
        "region": region,
        "status": status,
        "reference": reference,
        "tree": tree,
        "leaves": leaves,
    }


def conservation_views(store: LayerStore, orfs: pd.DataFrame) -> pd.DataFrame:
    """Both views for each row of the catalog's ``orfs`` table, as JSON text.

    Returns:
        One row per ORF: ``tis_id``, ``residues`` (:func:`isoform_conservation`)
        and ``species_tree`` (:func:`species_tree_view`, with the ORF's
        ``orf_type`` so the figure can name the region).
    """
    frame = FrameLayer(store)
    rows = []
    for orf in orfs.to_dict("records"):
        tis_id = str(orf["tis_id"])
        tree = {**species_tree_view(frame, tis_id), "orf_type": str(orf["orf_type"])}
        rows.append(
            {
                "tis_id": tis_id,
                "residues": json.dumps(isoform_conservation(store, orf), allow_nan=False),
                "species_tree": json.dumps(tree, allow_nan=False),
            }
        )
    return pd.DataFrame(rows, columns=["tis_id", "residues", "species_tree"])


def write_conservation_views(
    layers: Path, orfs: pd.DataFrame, out: Path, tis_ids: Iterable[str] | None = None
) -> int:
    """Write :func:`conservation_views` of *orfs* (only *tis_ids*, when given) to *out*.

    Args:
        layers: A campaign's published layer store (``<run>/layers``).
        orfs: The catalog's ``orfs.parquet``.
        out: Output parquet path.
        tis_ids: The ORFs the site shows (``all_paired.parquet``'s ``tis_id``).

    Returns:
        The number of ORFs written.
    """
    if tis_ids is not None:
        orfs = orfs[orfs["tis_id"].isin(set(tis_ids))]
    df = conservation_views(LayerStore(layers), orfs)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return len(df)


def _intervals(v: Any) -> list[tuple[int, int]]:
    return [(int(a), int(b)) for a, b in (v if v is not None else [])]


def _plain(v: Any) -> Any:
    """A numpy scalar as its Python value, for JSON."""
    return v.item() if isinstance(v, np.generic) else v


__all__ = [
    "FRAME_OUTCOMES",
    "conservation_views",
    "frame_outcome",
    "isoform_conservation",
    "prune_tree",
    "residue_conservation",
    "species_tree_view",
    "write_conservation_views",
]
