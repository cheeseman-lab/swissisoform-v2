"""Conservation-frame per-species results as layers (§3.4, ``conservationframe``).

The module scores reading-frame integrity per species over a region (an ORF's
unique region, and its baseline's whole ORF) and reports clade aggregates. The
layers keep what it computed per species, keyed ``<tis_id>|<region>``:

* ``species``: one row per species: clade, aligned, start codon, start codon
  conserved, frame intact, premature stop, frameshift count, identity, coverage;
* ``events``: one feature per frameshift or premature stop, ``start``/``end`` in
  nucleotides into the region's reference sequence (5'->3', mRNA orientation);
* ``site`` (status only): each ORF's outcome, ``ok`` or why it has no metrics
  (``not_run``, ``no_skeleton``, ``no_unique_region``, ``no_alignment``,
  ``hal2maf_failed``); a scored ORF whose shared region could not be fetched has
  ``hal2maf_failed`` as the ``species`` status of ``<tis_id>|shared``;
* ``meta``: one ``run`` row: the HAL (resolved), the species tree (Newick) and its
  depths.

Compare rebuilds the module's dict from these (``frame_from_layers``).

Positions are region offsets, not genome coordinates: ``hal2maf`` may skip
intervals and blocks, so an offset maps to the genome only through the
alignment's block coordinates (not kept today).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

import pandas as pd

from swissisoform.layers.module import LayerModule, LayerSpec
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
    newick: str | None = None,
    failed_shared: Iterable[str] = (),
) -> None:
    """Write the module's ``species_log`` (``(tis_id, region) -> (primate, mammalian)``).

    *site_status* (``tis_id -> summary.status``) and the run's HAL and depth map
    are what compare needs, with the species rows, to rebuild each ORF's dict;
    *newick*, the tree the depths came from, is kept for drawing it.
    *failed_shared* are the ORFs whose shared region's hal2maf call failed.
    """
    from swissisoform.conservation_frame.module import HAL2MAF_FAILED

    species, events, status = [], [], []
    status += [(t, "site", st) for t, st in sorted((site_status or {}).items())]
    status += [(f"{t}|shared", "species", HAL2MAF_FAILED) for t in sorted(failed_shared)]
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
    meta = {
        "key": "run",
        "hal_path": hal_path,
        "depth_map": json.dumps(depth_map or {}),
        "newick": newick,
    }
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
        newick = meta.get("newick")
        self.newick: str | None = newick if isinstance(newick, str) and newick else None
        self._regions: dict[str, tuple[list, list]] = {}
        for row in store.rows(MODULE, "species").to_dict("records"):
            primate, mammalian = self._regions.setdefault(row["key"], ([], []))
            (primate if row["clade"] == "primate" else mammalian).append(_Species(row))

    def species(self, tis_id: str, region: str) -> tuple[list, list] | None:
        """``(primate, mammalian)`` species rows of one ORF's region; None when not scored."""
        return self._regions.get(f"{tis_id}|{region}")

    def site_status(self, tis_id: str) -> str:
        """The ORF's outcome: ``ok``, or why it has no metrics."""
        return self._store.status(MODULE, "site", tis_id)

    def region_status(self, tis_id: str, region: str) -> str:
        """One region's outcome: the ORF's status, or why a scored ORF's region has no rows."""
        from swissisoform.conservation_frame.module import HAL2MAF_FAILED

        status = self.site_status(tis_id)
        if status != OK or self.species(tis_id, region) is not None:
            return status
        key = f"{tis_id}|{region}"
        if self._store.status(MODULE, "species", key) == HAL2MAF_FAILED:
            return HAL2MAF_FAILED
        return "no_alignment"

    @property
    def reference(self) -> str | None:
        """The species the depths are counted from (depth 0); None without a tree."""
        return next((s for s, d in self._depth_map.items() if d == 0), None)

    def _metrics(self, tis_id: str, region: str) -> dict[str, Any] | None:
        from swissisoform.conservation_frame.module import region_metrics

        got = self._regions.get(f"{tis_id}|{region}")
        return None if got is None else region_metrics(*got, self._depth_map)

    def annotate_site(self, site: Any) -> dict[str, Any]:
        """The module's dict for *site*."""
        from swissisoform.conservation_frame.module import (
            HAL2MAF_FAILED,
            empty_result,
            ok_result,
        )

        status = self._store.status(MODULE, "site", site.tis_id)
        unique = self._metrics(site.tis_id, "unique") if status == OK else None
        if unique is None:
            return empty_result(status if status != OK else "no_alignment")
        return ok_result(
            site,
            unique,
            self._metrics(site.tis_id, "shared"),
            self._hal_path,
            bool(self._depth_map),
            shared_failed=self.region_status(site.tis_id, "shared") == HAL2MAF_FAILED,
        )


# More workers than the step's 2 CPUs on purpose: hal2maf calls wait, not compute.
# At 2 CPUs, 1/2/4/8 workers took 81/38/24/20 s on the PR #101 benchmark.
PREFETCH_WORKERS = 8


def frame_layers(module: Any, sites: list, store: LayerStore, part: str) -> dict[str, dict]:
    """Score each site's frame and write the layers; returns the module's dicts by tis_id."""
    module.prefetch(sites, PREFETCH_WORKERS)
    results = {s.tis_id: module.annotate_site(s) for s in sites}
    write_frame_layers(
        module.species_log,
        store,
        part,
        site_status={t: r["summary"]["status"] for t, r in results.items()},
        hal_path=module.hal_path,
        depth_map=module.depth_map,
        newick=module.newick,
        failed_shared=module.failed_shared,
    )
    return results


class ConservationFrame(LayerModule):
    """Primate and mammalian reading-frame integrity of the shard's ORFs."""

    MODULE_NAME = MODULE
    UNIT = "shard"
    REQUIRES = ("conservation_frame",)
    LAYERS = (
        LayerSpec(MODULE, "species", "scalar", "site", "frame integrity per species"),
        LayerSpec(MODULE, "events", "feature", "site", "frameshifts and premature stops"),
        LayerSpec(MODULE, "meta", "scalar", "run", "the HAL, the species tree and its depths"),
    )

    def write_layers(self, catalog, unit: int, store: LayerStore, part: str) -> int:
        """Score the shard's sites; returns how many."""
        from swissisoform.conservation_frame.module import ConservationFrameModule

        module = ConservationFrameModule(catalog.config())
        return len(frame_layers(module, catalog.shard_sites(unit), store, part))


__all__ = [
    "MODULE",
    "SPECIES_FIELDS",
    "ConservationFrame",
    "FrameLayer",
    "frame_layers",
    "write_frame_layers",
]
