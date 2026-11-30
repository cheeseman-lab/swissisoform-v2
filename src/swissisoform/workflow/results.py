"""Step results: what each module returned, keyed so compare can put it back.

One Parquet per step and unit (shard or protein chunk), one row per stored
annotation:

* ``module``: the module's ``MODULE_NAME``;
* ``side``: where the pipeline stores it: ``protein`` (a protein module's result,
  keyed by ``protein_hash``, or ``<gene>|<protein_hash>`` for a module that also
  reads the gene name), ``site`` (``site.isoform_annotations``, keyed by
  ``tis_id``), ``site_canonical`` (``site.canonical_annotations``), or ``gene``
  (``gene.gene_annotations``, keyed by gene name);
* ``payload``: the module's dict, pickled. Pickle round-trips floats, numpy
  values and nested hits exactly, which the snapshot gate needs. These files are
  per-campaign intermediates, never published, and §3's layers replace them.
"""

from __future__ import annotations

import pickle
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from swissisoform.io.parquet import write_table_atomic

SIDES = ("protein", "site", "site_canonical", "gene")

_SCHEMA = pa.schema(
    [
        ("module", pa.string()),
        ("side", pa.string()),
        ("key", pa.string()),
        ("payload", pa.binary()),
    ]
)

Row = tuple[str, str, str, Any]
ResultKey = tuple[str, str, str]


def write_results(path: Path, rows: Iterable[Row]) -> int:
    """Write ``(module, side, key, value)`` rows; a later duplicate key replaces an earlier one."""
    latest: dict[ResultKey, Any] = {}
    for module, side, key, value in rows:
        if side not in SIDES:
            raise ValueError(f"unknown side {side!r}")
        latest[(module, side, key)] = value
    table = pa.table(
        {
            "module": [k[0] for k in latest],
            "side": [k[1] for k in latest],
            "key": [k[2] for k in latest],
            "payload": [pickle.dumps(v, protocol=pickle.HIGHEST_PROTOCOL) for v in latest.values()],
        },
        schema=_SCHEMA,
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_table_atomic(table, path)
    return len(latest)


def read_results(paths: Iterable[Path], keys: set[str] | None = None) -> dict[ResultKey, Any]:
    """Read result files into ``{(module, side, key): value}``.

    ``keys`` limits the read to those keys (a shard's hashes, tis_ids and gene
    names), so a shard reads only its own rows from campaign-wide protein chunks.
    """
    out: dict[ResultKey, Any] = {}
    filters = [("key", "in", sorted(keys))] if keys is not None else None
    for path in paths:
        if keys is not None and not keys:
            break
        table = pq.read_table(path, filters=filters)
        cols = table.to_pydict()
        for module, side, key, payload in zip(
            cols["module"], cols["side"], cols["key"], cols["payload"], strict=True
        ):
            out[(module, side, key)] = pickle.loads(payload)
    return out


__all__ = ["SIDES", "read_results", "write_results"]
