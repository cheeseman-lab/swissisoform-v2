"""Conservation-frame per-species results as layers (§3.4, ``conservationframe``).

The module scores reading-frame integrity per species over a region (an ORF's
unique region, and its baseline's whole ORF) and reports clade aggregates. The
layers keep what it computed per species, keyed ``<tis_id>|<region>``:

* ``species``: one row per species: clade, aligned, start codon, start codon
  conserved, frame intact, premature stop, frameshift count, identity, coverage;
* ``events``: one feature per frameshift or premature stop, ``start``/``end`` in
  nucleotides into the region's reference sequence (5'->3', mRNA orientation).

Positions are region offsets, not genome coordinates: ``hal2maf`` may skip
intervals and blocks, so an offset maps to the genome only through the
alignment's block coordinates (not kept today).
"""

from __future__ import annotations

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
    species_log: dict[tuple[str, str], tuple[list, list]], store: LayerStore, part: str
) -> None:
    """Write the module's ``species_log`` (``(tis_id, region) -> (primate, mammalian)``)."""
    species, events, status = [], [], []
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


__all__ = ["MODULE", "SPECIES_FIELDS", "write_frame_layers"]
