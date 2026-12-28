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
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from swissisoform.io.atomic import atomic_write
from swissisoform.io.parquet import paired_table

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
    table = paired_table(pairs_frame(paired), overrides)
    atomic_write(
        Path(path),
        lambda tmp: pq.write_table(table, tmp, row_group_size=ROW_GROUP, write_page_index=True),
    )
    return table


__all__ = [
    "GENE_VARIANT_COLUMNS",
    "PROTEIN_MODULES",
    "ROW_GROUP",
    "disposition",
    "pairs_columns",
    "pairs_frame",
    "protein_module_of",
    "side_copy_of",
    "write_pairs",
]
