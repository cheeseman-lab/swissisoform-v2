"""Conservation-frame per-species results as layers (§3.4, ``conservationframe``).

The module scores reading-frame integrity per species over a region (an ORF's
unique region, and its baseline's whole ORF) and reports clade aggregates. The
layers keep what it computed per species, keyed ``<tis_id>|<region>``:

* ``species``: one row per species: clade, aligned, start codon, start codon
  conserved, frame intact, premature stop, frameshift count, identity, coverage;
* ``events``: one feature per frameshift or premature stop, ``start``/``end`` in
  nucleotides into the region's reference sequence (5'->3', mRNA orientation);
* ``site`` (status only): each ORF's outcome, ``ok`` or why it has no metrics
  (``not_run``, ``no_skeleton``, ``no_unique_region``, ``no_alignment``);
* ``meta``: one ``run`` row: the HAL (resolved) and the species tree's depths.

Compare rebuilds the module's dict from these (``frame_from_layers``).

Positions are region offsets, not genome coordinates: ``hal2maf`` may skip
intervals and blocks, so an offset maps to the genome only through the
alignment's block coordinates (not kept today).
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from swissisoform.layers.shapes import FEATURE_COLUMNS, OK
from swissisoform.layers.store import LayerStore

MODULE = "conservationframe"
SPECIES_FIELDS = (
    "aligned",
    "start_codon",
    "start_codon_conserved",
    "frame_intact",
    "premature_stop",
    "n_frameshifts",
    "pident",
    "coverage",
)


def write_frame_layers(
    species_log: dict[tuple[str, str], tuple[list, list]],
    store: LayerStore,
    part: str,
    site_status: dict[str, str] | None = None,
    hal_path: str | None = None,
    depth_map: dict[str, int] | None = None,
) -> None:
    """Write the module's ``species_log`` (``(tis_id, region) -> (primate, mammalian)``).

    *site_status* (``tis_id -> summary.status``) and the run's HAL and depth map
    are what compare needs, with the species rows, to rebuild each ORF's dict.
    """
    species, events, status = [], [], []
    status += [(t, "site", st) for t, st in sorted((site_status or {}).items())]
    for (tis_id, region), clades in sorted(species_log.items()):
        key = f"{tis_id}|{region}"
        for clade, results in zip(("primate", "mammalian"), clades):
            for r in results:
                species.append(
                    {
                        "key": key,
                        "clade": clade,
                        "species": r.species,
                        **{f: getattr(r, f) for f in SPECIES_FIELDS},
                    }
                )
                for e in r.events:
                    events.append(
                        {
                            "key": key,
                            "start": e["start"],
                            "end": e["end"],
                            "type": e["type"],
                            "name": r.species,
                            "score": None,
                            "attrs": {"clade": clade, "length": e["length"]},
                        }
                    )
        status += [(key, "species", OK), (key, "events", OK)]
    cols = ["key", "clade", "species", *SPECIES_FIELDS]
    store.write_rows(MODULE, "species", part, pd.DataFrame(species, columns=cols, dtype=object))
    store.write_rows(
        MODULE, "events", part, pd.DataFrame(events, columns=["key", *FEATURE_COLUMNS])
    )
    store.write_status(MODULE, part, status)
    meta = {"key": "run", "hal_path": hal_path, "depth_map": json.dumps(depth_map or {})}
    store.write_rows(MODULE, "meta", part, pd.DataFrame([meta]))


class _Species:
    """A species row, read as the ``SpeciesFrameResult`` fields aggregation uses."""

    def __init__(self, row: dict) -> None:
        self.species = row["species"]
        for f in SPECIES_FIELDS:
            v = row.get(f)
            setattr(self, f, None if v is None or v != v else v)  # NaN -> None


class FrameLayer:
    """``conservation_frame``'s dict per ORF, rebuilt from the layers."""

    def __init__(self, store: LayerStore) -> None:
        """Read the run row and every species row of *store* once."""
        self._store = store
        meta = store.scalars(MODULE, "meta", "run")
        self._hal_path = meta.get("hal_path")
        self._depth_map = json.loads(meta.get("depth_map") or "{}")
        self._regions: dict[str, tuple[list, list]] = {}
        for row in store.rows(MODULE, "species").to_dict("records"):
            primate, mammalian = self._regions.setdefault(row["key"], ([], []))
            (primate if row["clade"] == "primate" else mammalian).append(_Species(row))

    def _metrics(self, tis_id: str, region: str) -> dict[str, Any] | None:
        from swissisoform.conservation_frame.module import region_metrics

        got = self._regions.get(f"{tis_id}|{region}")
        return None if got is None else region_metrics(*got, self._depth_map)

    def annotate_site(self, site: Any) -> dict[str, Any]:
        """The module's dict for *site*."""
        from swissisoform.conservation_frame.module import empty_result, ok_result

        status = self._store.status(MODULE, "site", site.tis_id)
        unique = self._metrics(site.tis_id, "unique") if status == OK else None
        if unique is None:
            return empty_result(status if status != OK else "no_alignment")
        return ok_result(
            site,
            unique,
            self._metrics(site.tis_id, "canonical"),
            self._hal_path,
            bool(self._depth_map),
        )


__all__ = ["MODULE", "SPECIES_FIELDS", "FrameLayer", "write_frame_layers"]
