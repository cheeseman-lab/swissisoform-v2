"""The one input: ribotish's released start list, as the wide frame assembly reads.

All Ribo-TISH filtering lives in the ribotish repo; swissisoform starts from its
release (``<run>/release/``, documented in ribotish's ``release_format.md`` as the
only interface downstream code reads). Two of its tables are used:

* ``starts.parquet``: one row per start per cell line (pooled), already filtered,
  deduplicated, long-read checked and with one transcript chosen per start;
* ``references.parquet``: each chosen transcript's Annotated start where that start
  is not itself one of the line's starts, so every start can be paired with its own
  transcript's canonical (:func:`swissisoform.assembly._build_canonical_by_tid`).

:func:`load_starts` returns the frame :func:`swissisoform.assembly.assemble_genes`
takes: one row per ``(Symbol, Tid, GenomePos, StartCodon)`` with the shared ORF fields
once, ``present_{line}``, and ``{line}_{metric}`` per line, built by
:func:`swissisoform.combine.combine_filtered_samples`.

Two things are resolved here, before the pivot:

* a start whose transcript has no Annotated row in any line is dropped. These are
  non-coding transcripts (retained intron, lncRNA): with no CDS there is no canonical
  to compare against, and assembly refuses a transcript without one;
* when a transcript's Annotated start is called by Ribo-TISH in one line and imputed
  from the GTF in another, the two rows differ only in the ORF's 3' end (the GTF CDS
  excludes the stop codon) and, rarely, the protein. The imputed row takes the called
  row's ORF fields, so the transcript has one canonical, as ribotish itself prefers.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from swissisoform.combine import SHARED_FIELDS, combine_filtered_samples

logger = logging.getLogger(__name__)

STARTS_FILE = "starts.parquet"
REFERENCES_FILE = "references.parquet"
RELEASE_JSON = "release.json"

#: GENCODE release the start list must be built on; it must match the GTF, genome
#: and protein FASTA assembly reads (``references.GTF`` etc.).
GENCODE_RELEASE = "v50"

#: Per-line columns carried into ``{line}_{metric}``. The first five are what
#: assembly requires per detected line; InitiationEfficiency is ribotish's
#: ``TISCounts / GeneRNASeqCounts`` (null without gene RNA-seq reads).
LINE_METRICS: tuple[str, ...] = (
    "TISCounts",
    "NormTISCounts",
    "TISPvalue",
    "RiboPvalue",
    "FisherQvalue",
    "InitiationEfficiency",
    "Imputed",
    "Role",
)

_REQUIRED: tuple[str, ...] = (
    "line",
    *SHARED_FIELDS,
    "InitSite",
    *(m for m in LINE_METRICS if m != "Role"),
)

_ANNOTATED = "Annotated"


@dataclass
class StartsLoad:
    """The wide frame plus what was dropped and from which release, for the run record."""

    frame: pd.DataFrame
    provenance: dict[str, Any] = field(default_factory=dict)


def load_starts(
    starts_dir: str | Path,
    lines: Iterable[str] | None = None,
    *,
    verify_checksums: bool = True,
) -> StartsLoad:
    """Read a ribotish release and return the wide start frame assembly takes.

    Args:
        starts_dir: The release directory (holds ``release.json``,
            ``starts.parquet`` and ``references.parquet``).
        lines: Cell lines to keep, in output order; None keeps every line the
            release holds, in ``release.json``'s order.
        verify_checksums: Check each table against the md5 in ``release.json``.

    Returns:
        :class:`StartsLoad`: the frame and a provenance record (release identity,
        row counts, the starts dropped for having no canonical).

    Raises:
        ValueError: If the release is not GENCODE :data:`GENCODE_RELEASE`, a table's
            md5 disagrees with ``release.json``, a required column is missing, a
            requested line is not in the release, or ORF fields disagree across
            lines for one start.
    """
    starts_dir = Path(starts_dir)
    release = _read_release(starts_dir)
    if verify_checksums:
        _verify_md5(starts_dir, release, (STARTS_FILE, REFERENCES_FILE))

    starts = pd.read_parquet(starts_dir / STARTS_FILE)
    references = pd.read_parquet(starts_dir / REFERENCES_FILE)
    for name, table in ((STARTS_FILE, starts), (REFERENCES_FILE, references)):
        missing = [c for c in _REQUIRED if c not in table.columns]
        if missing:
            raise ValueError(f"{starts_dir / name} lacks required columns: {missing}")
    # The release's references are pooled already; a selection folder's also hold
    # the replicate tables' references, which pair with replicate_starts instead.
    if "Mode" in references.columns:
        references = references[references["Mode"] == "pooled"]

    available = list(release.get("lines") or pd.unique(starts["line"]))
    chosen = list(available if lines is None else lines)
    unknown = [ln for ln in chosen if ln not in available]
    if unknown:
        raise ValueError(f"lines {unknown} are not in the release (it holds {available})")

    long = pd.concat(
        [starts.assign(Role="start"), references.assign(Role="reference")],
        ignore_index=True,
    )
    long = long[long["line"].isin(chosen)]

    long, no_canonical = _drop_without_canonical(long)
    long, folded = _fold_imputed_into_called(long)

    # A line with both a called and an imputed row for one start now shares a key;
    # the pivot keeps the first, so the called row goes first.
    long = long.sort_values("Imputed", kind="stable")
    per_line = {ln: long[long["line"] == ln] for ln in chosen}
    frame = combine_filtered_samples(per_line, metrics=LINE_METRICS)
    # A chosen line with no rows (e.g. under a gene subset) still gets its columns,
    # so the frame's shape depends on the lines asked for, not on the data.
    for ln in chosen:
        if f"present_{ln}" not in frame.columns:
            frame[f"present_{ln}"] = False
        for metric in LINE_METRICS:
            if f"{ln}_{metric}" not in frame.columns:
                frame[f"{ln}_{metric}"] = pd.NA
    for col in ("AALen", "Start"):
        frame[col] = frame[col].astype(int)

    provenance = {
        "starts_dir": str(starts_dir),
        "run_id": release.get("run_id"),
        "gencode": release.get("gencode"),
        "fork_commit": release.get("fork_commit"),
        "release_commit": release.get("release_commit"),
        "selection": _selection_record(release),
        "md5": {f: (release.get("files") or {}).get(f) for f in (STARTS_FILE, REFERENCES_FILE)},
        "lines": chosen,
        "n_start_rows": int(len(starts[starts["line"].isin(chosen)])),
        "n_reference_rows": int(len(references[references["line"].isin(chosen)])),
        "n_dropped_no_canonical": no_canonical,
        "n_imputed_folded_into_called": folded,
        "n_tis": int(len(frame)),
    }
    logger.info(
        "load_starts: %s, %d lines -> %d starts (+%d references) -> %d TIS "
        "(dropped %d rows on %d transcripts without a canonical; %d imputed canonicals "
        "folded into the called one)",
        starts_dir,
        len(chosen),
        provenance["n_start_rows"],
        provenance["n_reference_rows"],
        len(frame),
        no_canonical["rows"],
        no_canonical["transcripts"],
        folded["rows"],
    )
    return StartsLoad(frame=frame, provenance=provenance)


def _read_release(starts_dir: Path) -> dict[str, Any]:
    path = starts_dir / RELEASE_JSON
    if not path.is_file():
        raise ValueError(
            f"{starts_dir} has no {RELEASE_JSON}: not a ribotish release directory. Link the "
            "release there, or set SWISSISO_STARTS_DIR to it"
        )
    release = json.loads(path.read_text())
    if release.get("gencode") != GENCODE_RELEASE:
        raise ValueError(
            f"{path} is GENCODE {release.get('gencode')!r}; swissisoform's references are "
            f"{GENCODE_RELEASE}, and transcripts, CDS and proteins must come from one release"
        )
    return release


def _verify_md5(starts_dir: Path, release: dict[str, Any], names: Iterable[str]) -> None:
    from swissisoform.setup._common import md5_file

    files = release.get("files") or {}
    for name in names:
        expected = files.get(name)
        if expected is None:
            raise ValueError(f"{RELEASE_JSON} records no md5 for {name}")
        actual = md5_file(starts_dir / name)
        if actual != expected:
            raise ValueError(f"{starts_dir / name}: md5 {actual}, {RELEASE_JSON} says {expected}")


def _selection_record(release: dict[str, Any]) -> dict[str, Any]:
    selection = release.get("selection") or {}
    return {
        "name": selection.get("name"),
        "created": selection.get("created"),
        "md5": (selection.get("selection_file") or {}).get("md5"),
    }


def _drop_without_canonical(long: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop starts on transcripts with no Annotated row in any kept line."""
    with_canonical = set(long.loc[long["RecatTISType"] == _ANNOTATED, "Tid"])
    keep = long["Tid"].isin(with_canonical)
    dropped = long[~keep]
    return long[keep], {
        "rows": int(len(dropped)),
        "transcripts": int(dropped["Tid"].nunique()),
    }


def _fold_imputed_into_called(long: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Give each imputed Annotated row its transcript's called row's ORF fields.

    Matched on ``(Tid, InitSite)``: the same start on the same transcript. Only the
    ORF fields change; the imputed line keeps its own per-line values (no reads, no
    p-values), so it still records that the line has no call there.
    """
    annotated = long["RecatTISType"] == _ANNOTATED
    imputed = long["Imputed"].astype(bool)
    called = long[annotated & ~imputed].drop_duplicates(["Tid", "InitSite"])
    orf_fields = [f for f in SHARED_FIELDS if f not in ("Tid",)]
    lookup = called.set_index(["Tid", "InitSite"])[orf_fields]

    targets = long.index[annotated & imputed]
    keys = pd.MultiIndex.from_frame(long.loc[targets, ["Tid", "InitSite"]])
    has_called = keys.isin(lookup.index)
    rows = targets[has_called]
    if len(rows) == 0:
        return long, {"rows": 0, "protein_changed": 0}

    replacement = lookup.loc[keys[has_called]]
    replacement.index = rows
    protein_changed = int((long.loc[rows, "AASeq"] != replacement["AASeq"]).sum())
    if protein_changed:
        logger.warning(
            "%d imputed canonical rows carry a different protein from their transcript's "
            "called canonical; the called protein is kept",
            protein_changed,
        )
    long = long.copy()
    long.loc[rows, orf_fields] = replacement[orf_fields].to_numpy()
    return long, {"rows": int(len(rows)), "protein_changed": protein_changed}


__all__ = [
    "GENCODE_RELEASE",
    "LINE_METRICS",
    "StartsLoad",
    "load_starts",
]
