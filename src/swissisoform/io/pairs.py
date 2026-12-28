"""``pairs.parquet``: the comparison output, one row per isoform/canonical pair (#81).

The paired frame (``paired_tis_dataframe`` plus compare, scoring and tags) without
what another output already holds:

* protein-module results on either side (``canonical_<m>_*`` / ``isoform_<m>_*``
  for the modules in :data:`PROTEIN_MODULES`): one row per protein in
  ``prot_annot.parquet``, joined on ``protein_hash`` / ``canonical_hash``. The
  motif and domain hit lists are the ``motifs/hits`` and ``domains/hits`` layers;
* ``cmp_<m>_<field>_{canonical,isoform}`` for those modules: copies of the side
  values the comparator diffed;
* the gene's clinical variants and their summaries (:data:`GENE_VARIANT_COLUMNS`):
  the ``variants/alleles`` layer, read back per gene, is the same list.

Everything else stays, compare's per-pair hit lists included. Rows are sorted by
gene and ``tis_id`` and written in small row groups with a page index, so a
reader filtering on one ``tis_id`` decompresses that pair's rows, not every row's.

Readers go through :func:`load_paired` / :func:`load_paired_table`: ``pairs`` with
any protein columns they ask for put back from ``prot_annot`` (each module's dict
there is what compare flattened into the old table, so the values are the same),
under the old column names. A campaign written before ``pairs`` existed is read
from its ``all_paired.parquet``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from swissisoform.io.atomic import atomic_write

#: Protein modules whose per-side results live in ``prot_annot`` (``all_paired``'s names).
PROTEIN_MODULES = (
    "biophysics",
    "localization",
    "targetp",
    "signalp",
    "stability",
    "motifs",
    "interproscan",
)
#: The gene's variant list and its summaries: ``variants/alleles`` holds them.
GENE_VARIANT_COLUMNS = frozenset(
    {"canonical_clinical_hits", "canonical_clinical_summary", "isoform_clinical_summary"}
)
SIDES = ("canonical", "isoform")
#: Each side's key into ``prot_annot``.
HASH_COLUMN = {"canonical": "canonical_hash", "isoform": "protein_hash"}
PAIRS_FILE = "pairs.parquet"
PROT_ANNOT_FILE = "prot_annot.parquet"
#: The one wide table campaigns wrote before ``pairs``; read when ``pairs`` is absent.
LEGACY_FILE = "all_paired.parquet"
SORT_KEYS = ["gene_name", "tis_id"]
#: Rows per row group: one gene's pairs in one or two groups on a genome-wide run.
ROW_GROUP = 256


def protein_module_of(column: str) -> tuple[str, str, str] | None:
    """``(side, module, field)`` for a protein-module side column, else None."""
    for side in SIDES:
        for module in PROTEIN_MODULES:
            prefix = f"{side}_{module}_"
            if column.startswith(prefix):
                return side, module, column[len(prefix) :]
    return None


def side_copy_of(column: str) -> tuple[str, str] | None:
    """``(side column, side)`` a ``cmp_<m>_<field>_{canonical,isoform}`` copies, else None."""
    if not column.startswith("cmp_"):
        return None
    for side in SIDES:
        if column.endswith(f"_{side}"):
            source = f"{side}_{column[len('cmp_') : -len(side) - 1]}"
            if protein_module_of(source) is not None:
                return source, side
    return None


def disposition(column: str) -> str:
    """Where a paired-frame column lives: ``pairs``, ``prot_annot``, ``copy`` or ``variants``."""
    if column in GENE_VARIANT_COLUMNS:
        return "variants"
    if protein_module_of(column) is not None:
        return "prot_annot"
    if side_copy_of(column) is not None:
        return "copy"
    return "pairs"


def pairs_columns(columns: Iterable[str]) -> list[str]:
    """The columns of *columns* that ``pairs`` keeps, in their order."""
    return [c for c in columns if disposition(c) == "pairs"]


def pairs_frame(paired: pd.DataFrame) -> pd.DataFrame:
    """*paired* as ``pairs``: its kept columns, sorted by gene and ``tis_id``."""
    df = paired[pairs_columns(paired.columns)]
    keys = [k for k in SORT_KEYS if k in df.columns]
    return df.sort_values(keys, kind="stable").reset_index(drop=True) if keys else df


def write_pairs(
    paired: pd.DataFrame, path: Path, overrides: dict[str, pa.DataType] | None = None
) -> pa.Table:
    """Write *paired* as ``pairs`` to *path*, atomically; returns the table written.

    *overrides* are ``paired_table``'s type pins (the tag structs), as for ``all_paired``.
    """
    # Imported here: the readers below ship in the website image without io.parquet.
    from swissisoform.io.parquet import paired_table

    table = paired_table(pairs_frame(paired), overrides)
    atomic_write(
        Path(path),
        lambda tmp: pq.write_table(table, tmp, row_group_size=ROW_GROUP, write_page_index=True),
    )
    return table


def paired_file(source: Path | str) -> Path | None:
    """The paired table *source* names, or None when there is none.

    A file is itself; a campaign directory gives its ``pairs.parquet``, else its
    legacy ``all_paired.parquet``.
    """
    source = Path(source)
    if source.is_file():
        return source
    for name in (PAIRS_FILE, LEGACY_FILE):
        if (source / name).is_file():
            return source / name
    return None


def is_legacy(path: Path) -> bool:
    """Whether *path* is a wide ``all_paired``-style table (any name not ``pairs*``)."""
    return not path.name.startswith("pairs")


def prot_annot_for(pairs: Path) -> Path | None:
    """The ``prot_annot.parquet`` that *pairs* joins: beside it, or its campaign's for a shard."""
    beside = pairs.with_name(PROT_ANNOT_FILE)
    if beside.is_file():
        return beside
    shard = re.fullmatch(r"(.+)_shard_\d+", pairs.parent.name)
    if shard:
        campaign = pairs.parent.parent / shard.group(1) / PROT_ANNOT_FILE
        if campaign.is_file():
            return campaign
    return None


def _copies(pairs_names: Iterable[str]) -> dict[str, str]:
    """``{cmp copy column: side column}``, one per ``cmp_<m>_<field>_changed`` in pairs."""
    out: dict[str, str] = {}
    for name in pairs_names:
        if not (name.startswith("cmp_") and name.endswith("_changed")):
            continue
        field = name[len("cmp_") : -len("_changed")]
        for side in SIDES:
            if protein_module_of(f"{side}_{field}") is not None:
                out[f"cmp_{field}_{side}"] = f"{side}_{field}"
    return out


def _module_dicts(prot_annot: Path, modules: Sequence[str]) -> dict[str, dict[str, dict]]:
    """``{protein_hash: {module: its dict}}`` from ``prot_annot``'s JSON columns."""
    present = [m for m in modules if m in pq.read_schema(prot_annot).names]
    df = pd.read_parquet(prot_annot, columns=["protein_hash", *present])
    out: dict[str, dict[str, dict]] = {}
    for row in df.itertuples(index=False):
        h, *texts = row
        out[h] = {m: json.loads(t) for m, t in zip(present, texts) if isinstance(t, str)}
    return out


def _side_columns(
    dicts: dict[str, dict[str, dict]], hashes: dict[str, list], modules: Sequence[str]
) -> dict[str, list]:
    """Each side's ``<side>_<module>_<key>`` columns, in the row order of *hashes*."""
    names: dict[str, None] = {}  # key order as the dicts give it, as compare flattened them
    for module in modules:
        for d in dicts.values():
            for key in d.get(module) or {}:
                names[f"{module}\t{key}"] = None
    cols: dict[str, list] = {}
    for side in SIDES:
        rows = [dicts.get(h, {}) if isinstance(h, str) else {} for h in hashes[side]]
        for mk in names:
            module, key = mk.split("\t")
            cols[f"{side}_{module}_{key}"] = [
                (r.get(module) or {}).get(key) if module in r else None for r in rows
            ]
    return cols


def paired_column_names(source: Path | str) -> list[str]:
    """Every column :func:`load_paired` can give for *source* (for projections and checks)."""
    path = paired_file(source)
    if path is None:
        raise FileNotFoundError(f"no {PAIRS_FILE} or {LEGACY_FILE} at {source}")
    names = pq.read_schema(path).names
    if is_legacy(path):
        return names
    annot = prot_annot_for(path)
    protein: list[str] = []
    if annot is not None:
        dicts = _module_dicts(annot, PROTEIN_MODULES)
        protein = list(_side_columns(dicts, {s: [] for s in SIDES}, PROTEIN_MODULES))
    return [*names, *protein, *_copies(names)]


def load_paired_table(source: Path | str, columns: Iterable[str] | None = None) -> pa.Table:
    """The paired table for *source* as Arrow: ``pairs`` plus the protein columns asked for.

    *columns* None gives every column :func:`paired_column_names` lists. A name no
    output holds raises ``KeyError``. A legacy ``all_paired.parquet`` is read as is.
    """
    path = paired_file(source)
    if path is None:
        raise FileNotFoundError(f"no {PAIRS_FILE} or {LEGACY_FILE} at {source}")
    if is_legacy(path):
        return pq.read_table(path, columns=None if columns is None else list(columns))
    names = pq.read_schema(path).names
    copies = _copies(names)
    want = None if columns is None else list(dict.fromkeys(columns))
    if want is None:
        modules = list(PROTEIN_MODULES)
        read = names
    else:
        protein = [c for c in want if c not in names]
        sources = [copies.get(c, c) for c in protein]
        modules = [
            m
            for m in PROTEIN_MODULES
            if any(protein_module_of(c)[1] == m for c in sources if protein_module_of(c))
        ]
        unknown = [c for c in protein if c not in copies and protein_module_of(c) is None]
        if unknown:
            raise KeyError(f"no such paired column(s): {unknown}")
        read = [c for c in names if c in want or (modules and c in HASH_COLUMN.values())]
    table = pq.read_table(path, columns=read)
    if modules:
        annot = prot_annot_for(path)
        if annot is None:
            raise FileNotFoundError(
                f"protein columns asked for, but no {PROT_ANNOT_FILE} for {path}"
            )
        hashes = {s: table[HASH_COLUMN[s]].to_pylist() for s in SIDES}
        side = _side_columns(_module_dicts(annot, modules), hashes, modules)
        side.update({c: side[src] for c, src in copies.items() if src in side})
        if want is not None:
            missing = [c for c in want if c not in names and c not in side]
            if missing:
                raise KeyError(f"no such paired column(s): {missing}")
            side = {c: side[c] for c in want if c in side}
        extra = pa.Table.from_pandas(pd.DataFrame(side), preserve_index=False) if side else None
        for name in extra.column_names if extra is not None else ():
            table = table.append_column(extra.schema.field(name), extra[name])
    if want is not None:
        table = table.select(want)
    return table


def load_paired(source: Path | str, columns: Iterable[str] | None = None) -> pd.DataFrame:
    """:func:`load_paired_table` as pandas, read as ``pd.read_parquet`` reads a file."""
    return load_paired_table(source, columns).to_pandas()


def paired_schema(source: Path | str) -> pa.Schema:
    """The schema :func:`load_paired_table` gives for *source*, every column included."""
    path = paired_file(source)
    if path is None:
        raise FileNotFoundError(f"no {PAIRS_FILE} or {LEGACY_FILE} at {source}")
    schema = pq.read_schema(path)
    if is_legacy(path):
        return schema
    protein = [c for c in paired_column_names(path) if c not in schema.names]
    if not protein:
        return schema
    extra = load_paired_table(path, protein).schema
    return pa.schema([*schema, *extra])


def num_rows(source: Path | str) -> int:
    """Rows of the paired table for *source*, from the file's footer."""
    path = paired_file(source)
    if path is None:
        raise FileNotFoundError(f"no {PAIRS_FILE} or {LEGACY_FILE} at {source}")
    return pq.ParquetFile(path).metadata.num_rows


__all__ = [
    "GENE_VARIANT_COLUMNS",
    "LEGACY_FILE",
    "PAIRS_FILE",
    "PROT_ANNOT_FILE",
    "load_paired",
    "load_paired_table",
    "num_rows",
    "paired_column_names",
    "paired_file",
    "paired_schema",
    "prot_annot_for",
    "PROTEIN_MODULES",
    "ROW_GROUP",
    "disposition",
    "pairs_columns",
    "pairs_frame",
    "protein_module_of",
    "side_copy_of",
    "write_pairs",
]
