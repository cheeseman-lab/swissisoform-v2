"""#81 equivalence gate: rebuild every ``all_paired`` column from the new outputs.

    python tests/regression/rebuild_paired.py data/output/<campaign>

Reads the campaign's ``pairs.parquet``, ``prot_annot.parquet`` and ``layers/`` and
rebuilds each ``all_paired.parquet`` column from where ``io/pairs.py`` says it now
lives:

* ``pairs``       the column itself;
* ``prot_annot``  the protein's readable columns (``<m>_<field>``,
                  ``<m>_summary_<k>``), joined on ``protein_hash`` /
                  ``canonical_hash``; motif and domain hits from the
                  ``motifs/hits`` / ``domains/hits`` layers;
* ``copy``        the side column it copies;
* ``variants``    the gene's records from ``variants/alleles`` and their summary.

Then compares cell by cell with ``all_paired``: exact, except that a struct field
one side lacks equals null (layer records carry only their own keys, Parquet
structs every field) and NaN equals None. Also checks that ``pairs`` holds exactly
the kept columns, sorted, in small row groups with a page index, that the two
hashes match the catalog's ``orfs.parquet``, and that ``io.pairs.load_paired`` (what
every reader uses) gives ``all_paired``'s values for every column it serves.
Exits 0 only when nothing differs.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from swissisoform.clinical.module import _EMPTY_SUMMARY, _build_summary
from swissisoform.io.pairs import (
    ROW_GROUP,
    SORT_KEYS,
    disposition,
    pairs_columns,
    protein_module_of,
    side_copy_of,
)
from swissisoform.io.parquet import mapping_of
from swissisoform.layers.protein import ADAPTERS, LAYER_NAME
from swissisoform.layers.store import LayerStore
from swissisoform.layers.variants import read_variants

HIT_MODULES = ("motifs", "interproscan")


def plain(v: Any) -> Any:
    """Parquet / JSON / layer values in one form: dicts, lists, Python scalars, None."""
    if isinstance(v, np.ndarray):
        v = v.tolist()
    if isinstance(v, (list, tuple)):
        m = mapping_of(list(v)) if v and all(isinstance(p, tuple) for p in v) else None
        return plain(m) if m is not None else [plain(x) for x in v]
    if isinstance(v, (dict, Counter)):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and np.isnan(v):
        return None
    return v


def same(a: Any, b: Any) -> bool:
    """Equal after :func:`plain`; a dict key one side lacks reads as None."""
    a, b = plain(a), plain(b)
    if isinstance(a, dict) and isinstance(b, dict):
        return all(same(a.get(k), b.get(k)) for k in a.keys() | b.keys())
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b or (a is not None and b is not None and bool(a) == bool(b) and a == b)
    return a == b


def rebuild(campaign: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """``(all_paired, rebuilt, {column: disposition})``, both indexed by ``tis_id``."""
    ap = pd.read_parquet(campaign / "all_paired.parquet").set_index("tis_id", drop=False)
    pairs = pd.read_parquet(campaign / "pairs.parquet").set_index("tis_id", drop=False)
    prot = pd.read_parquet(campaign / "prot_annot.parquet").set_index("protein_hash")
    store = LayerStore(campaign / "layers")
    pairs = pairs.loc[ap.index]
    where = {c: disposition(c) for c in ap.columns}
    out: dict[str, list] = {}

    hits_cache: dict[tuple[str, str], list] = {}

    def hits(module: str, h: str) -> list:
        if (module, h) not in hits_cache:
            lm = LAYER_NAME.get(module, module)
            got = ADAPTERS[lm].from_layers(store, h, prot.at[h, "sequence"])
            hits_cache[module, h] = got["hits"]
        return hits_cache[module, h]

    for col in ap.columns:
        d = where[col]
        if d == "pairs":
            out[col] = list(pairs[col])
        elif d == "prot_annot":
            side, module, field = protein_module_of(col)
            hashes = pairs["canonical_hash" if side == "canonical" else "protein_hash"]
            if field == "hits" and module in HIT_MODULES:
                out[col] = [hits(module, h) for h in hashes]
            elif field == "summary":
                keys = [c for c in prot.columns if c.startswith(f"{module}_summary_")]
                out[col] = [
                    {k[len(f"{module}_summary_") :]: prot.at[h, k] for k in keys} for h in hashes
                ]
            else:
                name = f"{module}_{field}"
                out[col] = [prot.at[h, name] if name in prot.columns else None for h in hashes]
        elif d == "variants":
            genes = sorted(set(pairs["gene_name"]))
            by_gene = read_variants(store, genes)
            if col == "canonical_clinical_hits":
                out[col] = [by_gene.get(g, []) for g in pairs["gene_name"]]
            else:
                out[col] = [
                    _build_summary(by_gene[g]) if by_gene.get(g) else dict(_EMPTY_SUMMARY)
                    for g in pairs["gene_name"]
                ]
    for col in ap.columns:  # copies last: their sources are rebuilt above
        if where[col] == "copy":
            out[col] = out[side_copy_of(col)[0]]
    return ap, pd.DataFrame(out, index=ap.index)[list(ap.columns)], where


def check_pairs_file(campaign: Path, ap_columns: list[str]) -> list[str]:
    """What is wrong with ``pairs.parquet``'s columns, order and layout."""
    problems = []
    pf = pq.ParquetFile(campaign / "pairs.parquet")
    want = pairs_columns(ap_columns)
    have = pf.schema_arrow.names
    if have != want:
        problems.append(
            f"pairs columns: extra {sorted(set(have) - set(want))}, "
            f"missing {sorted(set(want) - set(have))}"
            + (", order differs" if set(have) == set(want) else "")
        )
    df = pd.read_parquet(campaign / "pairs.parquet", columns=SORT_KEYS)
    if not df.equals(df.sort_values(SORT_KEYS, kind="stable").reset_index(drop=True)):
        problems.append("pairs rows are not sorted by gene_name, tis_id")
    sizes = [pf.metadata.row_group(i).num_rows for i in range(pf.metadata.num_row_groups)]
    if max(sizes, default=0) > ROW_GROUP:
        problems.append(f"pairs row groups up to {max(sizes)} rows (want <= {ROW_GROUP})")
    if pf.metadata.num_row_groups and not pf.metadata.row_group(0).column(0).has_offset_index:
        problems.append("pairs has no page index")
    orfs = campaign / "orfs.parquet"
    if orfs.exists():
        o = pd.read_parquet(orfs, columns=["tis_id", "protein_hash", "baseline_hash"])
        p = pd.read_parquet(
            campaign / "pairs.parquet", columns=["tis_id", "protein_hash", "canonical_hash"]
        )
        m = p.merge(o, on="tis_id", how="left", suffixes=("", "_orfs"))
        n_iso = int((m["protein_hash"] != m["protein_hash_orfs"]).sum())
        n_can = int((m["canonical_hash"] != m["baseline_hash"]).sum())
        if n_iso or n_can:
            problems.append(
                f"hashes disagree with orfs.parquet: {n_iso} protein_hash, {n_can} canonical_hash"
            )
    return problems


def check_loader(campaign: Path, paired: pd.DataFrame, where: dict[str, str]) -> list[str]:
    """Columns where ``load_paired`` disagrees with ``all_paired`` (bar the clinical list)."""
    from swissisoform.io.pairs import load_paired

    served = [c for c in paired.columns if where[c] != "variants"]
    got = load_paired(campaign / "pairs.parquet", served).set_index("tis_id", drop=False)
    got = got.loc[paired.index]
    out = []
    for col in served:
        n = sum(not same(x, y) for x, y in zip(paired[col], got[col]))
        if n:
            out.append(f"load_paired differs on {col}: {n} rows")
    return out


def main() -> int:
    """Rebuild, compare, report; 0 when every column matches."""
    ap_ = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap_.add_argument("campaign", type=Path, help="data/output/<campaign>")
    a = ap_.parse_args()
    paired, rebuilt, where = rebuild(a.campaign)
    bad: dict[str, int] = {}
    for col in paired.columns:
        n = sum(not same(x, y) for x, y in zip(paired[col], rebuilt[col]))
        if n:
            bad[col] = n
            i = next(i for i, (x, y) in enumerate(zip(paired[col], rebuilt[col])) if not same(x, y))
            x, y = plain(paired[col].iloc[i]), plain(rebuilt[col].iloc[i])
            print(f"  DIFF {col} [{where[col]}]: {n} rows; e.g. {paired.index[i]}:")
            print(f"       all_paired {json.dumps(x, default=str)[:300]}")
            print(f"       rebuilt    {json.dumps(y, default=str)[:300]}")
    per = Counter(where.values())
    print(
        f"{len(paired)} rows, {len(paired.columns)} columns rebuilt: "
        + ", ".join(f"{k} {v}" for k, v in sorted(per.items()))
    )
    problems = check_pairs_file(a.campaign, list(paired.columns))
    problems += check_loader(a.campaign, paired, where)
    for p in problems:
        print(f"  PAIRS {p}")
    print("MATCH" if not bad and not problems else f"MISMATCH: {len(bad)} columns differ")
    return 0 if not bad and not problems else 1


if __name__ == "__main__":
    sys.exit(main())
