"""Where layers live on disk, behind readers that return the §3.2 types.

Layout under a store root (``<catalog>/layers/`` or a step's output dir)::

    <module>/<layer>/<part>.parquet   Feature / Variant / Scalar rows, ``key`` + shape columns;
                                      or dense Tracks, ``key`` + one list column per track
    <module>/_status/<part>.parquet   key, layer, status: one row per key a unit evaluated
    <module>/<layer>/<chrom>.npz      per-base genome Track over the intervals a unit extracted
    <module>/<layer>/<key>.npy        Pair (L, L)

A *part* is the unit that wrote it (a protein chunk, a shard), so units running in
parallel never write one file. Status sits in its own table rather than on each
row, because a key with nothing found (``no_data``) has no rows to carry it; a key
absent from the status table reads as ``not_run``. ``attrs`` is stored as JSON
text so heterogeneous per-feature details keep one Parquet schema.

Every reader looks in every root. A part is read once and kept, so a lookup per
key costs no file read after the first. ``consolidate`` writes many units' roots
as one root (one file per layer, sorted by key, and ``layers.json``): the store
a campaign publishes.

Every write goes through ``io.atomic.atomic_write``.
"""

from __future__ import annotations

import bisect
import json
import shutil
from collections.abc import Callable, Iterable
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from swissisoform.io.atomic import atomic_write
from swissisoform.layers.shapes import (
    FEATURE_COLUMNS,
    NOT_RUN,
    OK,
    VARIANT_COLUMNS,
    FeatureData,
    Interval,
    PairData,
    ScalarData,
    TrackData,
    VariantData,
)

STATUS_DIR = "_status"
MANIFEST = "layers.json"
CONSOLIDATED_PART = "all"
#: Schema metadata marking a part as dense tracks (one list column per track).
_TRACK_META = {b"swissisoform_layer": b"track"}
#: Rows per row group of a consolidated part: a key lookup reads one group.
_ROW_GROUP = 4096

# (module, layer) -> reader(key) -> (values (L, n), track names) | None. For data
# that already lives elsewhere (the GPU caches), read in place rather than copied.
TrackSource = Callable[[str], "tuple[np.ndarray, list[str]] | None"]
PairSource = Callable[[str], "np.ndarray | None"]
ScalarSource = Callable[[str], "dict | None"]


def _json(v) -> str | None:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return json.dumps(v, default=str)


def _unjson(v):
    return json.loads(v) if isinstance(v, str) else {}


class LayerStore:
    """Read and write the layers under one root."""

    def __init__(
        self,
        root: Path,
        *,
        track_sources: dict[tuple[str, str], TrackSource] | None = None,
        pair_sources: dict[tuple[str, str], PairSource] | None = None,
        scalar_sources: dict[tuple[str, str], ScalarSource] | None = None,
        extra_roots: Iterable[Path] = (),
    ) -> None:
        """Open the store at *root*; *_sources* read existing data in place.

        *extra_roots* are other units' stores (e.g. each step's output dir), read
        alongside *root*; writes go to *root* only.
        """
        self.root = Path(root)
        self.roots = [self.root, *map(Path, extra_roots)]
        self.track_sources = dict(track_sources or {})
        self.pair_sources = dict(pair_sources or {})
        self.scalar_sources = dict(scalar_sources or {})
        self._genome_cache: dict[tuple[str, str, str], list[dict]] = {}
        self._parts: dict[tuple[str, str], list[Path]] = {}
        self._tables: dict[Path, pa.Table] = {}
        self._keys: dict[Path, frozenset] = {}
        self._groups: dict[Path, tuple[pq.ParquetFile, list[tuple[str, str] | None]]] = {}

    # ── writing ─────────────────────────────────────────────────────────────

    def _parquet(self, path: Path, df: pd.DataFrame) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pandas(df.sort_values("key", kind="stable"), preserve_index=False)
        self._write_table(path, table)

    def _write_table(self, path: Path, table: pa.Table, **kwargs) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(path, lambda tmp: pq.write_table(table, tmp, **kwargs))
        self._parts.pop((path.parent.parent.name, path.parent.name), None)
        self._tables.pop(path, None)
        self._keys.pop(path, None)
        self._groups.pop(path, None)

    def write_rows(self, module: str, layer: str, part: str, rows: pd.DataFrame) -> None:
        """Feature / Variant / Scalar rows for one unit; ``rows`` has a ``key`` column."""
        if "key" not in rows.columns:
            raise ValueError("layer rows need a 'key' column")
        rows = rows.copy()
        if "attrs" in rows.columns:
            rows["attrs"] = rows["attrs"].map(_json)
        self._parquet(self.root / module / layer / f"{part}.parquet", rows)

    def write_status(self, module: str, part: str, status: Iterable[tuple[str, str, str]]) -> None:
        """``(key, layer, status)`` for every key this unit evaluated."""
        df = pd.DataFrame(list(status), columns=["key", "layer", "status"])
        self._parquet(self.root / module / STATUS_DIR / f"{part}.parquet", df)
        self._statuses.cache_clear()

    def write_tracks(
        self,
        module: str,
        layer: str,
        part: str,
        tracks: dict[str, np.ndarray],
        names: list[str],
    ) -> None:
        """Dense tracks for one unit: ``{key: values (L, n)}`` with *names*.

        One file per unit, one row per key and one list column per track, so a
        unit of 1,500 proteins is one file rather than 1,500.
        """
        keys = sorted(tracks)
        arrays = {k: np.asarray(tracks[k]) for k in keys}
        arrays = {k: (v[:, None] if v.ndim == 1 else v) for k, v in arrays.items()}
        for k, v in arrays.items():
            if v.ndim != 2 or v.shape[1] != len(names):
                raise ValueError(f"track {k}: shape {v.shape} for {len(names)} names")
        offsets = np.concatenate([[0], np.cumsum([len(arrays[k]) for k in keys])]).astype("int32")
        columns: dict[str, pa.Array] = {"key": pa.array(keys, type=pa.string())}
        for j, name in enumerate(names):
            flat = np.concatenate([arrays[k][:, j] for k in keys]) if keys else np.empty(0)
            columns[name] = pa.ListArray.from_arrays(offsets, pa.array(flat))
        table = pa.table(columns).replace_schema_metadata(_TRACK_META)
        self._write_table(self.root / module / layer / f"{part}.parquet", table)

    def write_pair(self, module: str, layer: str, key: str, values: np.ndarray) -> None:
        """A residue x residue matrix for one key."""
        path = self.root / module / layer / f"{key}.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(path, lambda tmp: np.save(tmp, np.asarray(values)))

    def write_genome_track(
        self,
        module: str,
        layer: str,
        chrom: str,
        intervals: list[tuple[int, int]],
        values: np.ndarray,
        names: list[str],
    ) -> None:
        """Per-base values over sorted, disjoint *intervals* of one chromosome.

        ``values`` is (total bases, n tracks), the intervals' bases concatenated
        in order; stored with ``starts``, ``ends`` and ``offsets`` (PR #55's flat
        layout) as ``<module>/<layer>/<chrom>.npz``.
        """
        starts = np.array([a for a, _ in intervals], dtype=np.int64)
        ends = np.array([b for _, b in intervals], dtype=np.int64)
        if np.any(starts[1:] < ends[:-1]):
            raise ValueError("genome track intervals must be sorted and disjoint")
        offsets = np.concatenate([[0], np.cumsum(ends - starts)])
        values = np.asarray(values)
        if values.shape[0] != offsets[-1]:
            raise ValueError(f"{values.shape[0]} values for {offsets[-1]} bases")
        path = self.root / module / layer / f"{chrom}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        self._genome_cache.pop((module, layer, chrom), None)
        atomic_write(
            path,
            lambda tmp: np.savez_compressed(
                tmp,
                starts=starts,
                ends=ends,
                offsets=offsets,
                values=values,
                names=np.array(names),
            ),
        )

    # ── reading ─────────────────────────────────────────────────────────────

    def _part_files(self, module: str, layer: str) -> list[Path]:
        """The layer's parts in every root, listed once."""
        got = self._parts.get((module, layer))
        if got is None:
            got = sorted(
                f
                for r in self.roots
                if (r / module / layer).is_dir()
                for f in (r / module / layer).glob("*.parquet")
            )
            self._parts[(module, layer)] = got
        return got

    def _table(self, path: Path) -> pa.Table:
        """One part, read once."""
        got = self._tables.get(path)
        if got is None:
            got = self._tables[path] = pq.read_table(path)
        return got

    def _key_ranges(self, path: Path) -> tuple[pq.ParquetFile, list[tuple[str, str] | None]]:
        """A part's file and each row group's ``(min, max)`` key; None where not recorded."""
        got = self._groups.get(path)
        if got is None:
            pf = pq.ParquetFile(path)
            meta = pf.metadata
            ranges: list[tuple[str, str] | None] = []
            for i in range(meta.num_row_groups):
                rg = meta.row_group(i)
                col = next(
                    (
                        rg.column(j)
                        for j in range(rg.num_columns)
                        if rg.column(j).path_in_schema == "key"
                    ),
                    None,
                )
                st = col.statistics if col is not None else None
                ranges.append((st.min, st.max) if st is not None and st.has_min_max else None)
            got = self._groups[path] = (pf, ranges)
        return got

    def _keyed_groups(self, path: Path, wanted: set[str]) -> pa.Table | None:
        """*wanted*'s rows of a consolidated part, reading only the row groups that hold them.

        A consolidated part is sorted by key in small row groups, so each group's
        key statistics say whether it can hold a key. None when the part is not
        worth it (one row group, or already read whole) and should be read whole.
        """
        if path.stem != CONSOLIDATED_PART or path in self._tables:
            return None
        pf, ranges = self._key_ranges(path)
        if len(ranges) < 2:
            return None
        keys = sorted(wanted)
        groups = [i for i, r in enumerate(ranges) if r is None or _any_in(keys, *r)]
        table = pf.read_row_groups(groups) if groups else pf.schema_arrow.empty_table()
        return table.filter(pc.is_in(table["key"], value_set=pa.array(keys)))

    def _part_keys(self, path: Path) -> frozenset:
        got = self._keys.get(path)
        if got is None:
            got = self._keys[path] = frozenset(self._table(path)["key"].to_pylist())
        return got

    def rows(
        self,
        module: str,
        layer: str,
        keys: Iterable[str] | None = None,
        *,
        where: dict[str, Iterable] | None = None,
    ) -> pd.DataFrame:
        """All rows of a table layer, optionally only for ``keys``; empty when none were written.

        *where* keeps the rows whose column is one of the given values, before the
        rows are loaded (a chromosome's variants for a few genes, say).
        """
        files = self._part_files(module, layer)
        if not files:
            return pd.DataFrame(columns=["key"])
        wanted = None if keys is None else set(keys)
        # Parts are read one by one: a column that is all-null in one unit has the
        # null type there, which a single dataset over every part would refuse. A
        # part without a wanted key still gives its (empty) columns to the result.
        tables = []
        for f in files:
            if wanted is None:
                tables.append(self._table(f))
            elif (keyed := self._keyed_groups(f, wanted)) is not None:
                tables.append(keyed)
            elif wanted & self._part_keys(f):
                t = self._table(f)
                tables.append(t.filter(pc.is_in(t["key"], value_set=pa.array(sorted(wanted)))))
            else:
                tables.append(self._table(f).slice(0, 0))
        table = pa.concat_tables(tables, promote_options="permissive")
        for col, values in (where or {}).items():
            if col not in table.column_names:
                continue
            if pa.types.is_null(table[col].type):  # written, and null in every part read
                table = table.slice(0, 0)
                continue
            wanted_values = pa.array(sorted(set(values)), type=table[col].type)
            table = table.filter(pc.is_in(table[col], value_set=wanted_values))
        df = table.to_pandas(
            integer_object_nulls=True  # an int column with a null stays int, not float
        )
        if "attrs" in df.columns:
            df["attrs"] = df["attrs"].map(_unjson)
        return df.sort_values("key", kind="stable").reset_index(drop=True)

    @cache  # noqa: B019 -- one store per run; status tables are small
    def _statuses(self, module: str) -> dict[tuple[str, str], str]:
        df = self.rows(module, STATUS_DIR)
        return {
            (k, la): s
            for k, la, s in zip(df.get("key", []), df.get("layer", []), df.get("status", []))
        }

    def status(self, module: str, layer: str, key: str) -> str:
        """``ok`` / ``no_data`` / ... as written, ``not_run`` when the key was never evaluated."""
        return self._statuses(module).get((key, layer), NOT_RUN)

    def features(
        self, module: str, layer: str, key: str, interval: Interval | None = None
    ) -> FeatureData:
        """One key's features, within *interval* when given."""
        df = self.rows(module, layer, [key]).drop(columns="key")
        df = df.reindex(
            columns=[*FEATURE_COLUMNS, *[c for c in df.columns if c not in FEATURE_COLUMNS]]
        )
        if interval is None:
            end = int(df["end"].max()) if not df.empty else 0
            interval = Interval("protein", key, 0, end)
        else:
            df = df[(df["start"] < interval.end) & (df["end"] > interval.start)].reset_index(
                drop=True
            )
        return FeatureData(df, module, self.status(module, layer, key), interval)

    def variants(self, module: str, layer: str, interval: Interval) -> VariantData:
        """Variants of a genome-keyed layer (``key`` = chromosome) inside ``interval``."""
        df = self.rows(module, layer, [interval.key]).drop(columns="key")
        df = df.reindex(
            columns=[*VARIANT_COLUMNS, *[c for c in df.columns if c not in VARIANT_COLUMNS]]
        )
        status = self.status(module, layer, interval.key)
        return VariantData(df, module, status, interval).slice(interval.start, interval.end)

    def scalars(self, module: str, layer: str, key: str) -> ScalarData:
        """One key's scalar row (empty when absent)."""
        src = self.scalar_sources.get((module, layer))
        if src is not None:
            got = src(key)
            if got is None:
                return ScalarData(pd.Series(dtype=object), module, NOT_RUN, key)
            return ScalarData(pd.Series(got, dtype=object), module, OK, key)
        df = self.rows(module, layer, [key])
        # Via a dict, not .iloc: a row of int and float columns would come back all float.
        row = df.drop(columns="key").to_dict("records")[0] if not df.empty else {}
        values = pd.Series(row, dtype=object)
        return ScalarData(values, module, self.status(module, layer, key), key)

    def track(
        self,
        module: str,
        layer: str,
        key: str,
        start: int | None = None,
        end: int | None = None,
        units: str | None = None,
    ) -> TrackData | None:
        """A protein-keyed dense track, sliced to ``[start, end)``; None when absent."""
        loaded = self._load_track(module, layer, key)
        if loaded is None:
            return None
        values, names = loaded
        status = OK if (module, layer) in self.track_sources else self.status(module, layer, key)
        tracks = pd.DataFrame({"name": names, "module": module, "units": units, "status": status})
        td = TrackData(values, tracks, Interval("protein", key, 0, values.shape[0]))
        if start is None and end is None:
            return td
        return td.slice(0 if start is None else start, values.shape[0] if end is None else end)

    def _load_track(self, module: str, layer: str, key: str):
        src = self.track_sources.get((module, layer))
        if src is not None:
            return src(key)
        for f in self._part_files(module, layer):
            if key not in self._part_keys(f):
                continue
            t = self._table(f)
            row = t.filter(pc.equal(t["key"], key)).slice(0, 1)
            names = [n for n in t.column_names if n != "key"]
            cols = [row[n].chunk(0).values.to_numpy(zero_copy_only=False) for n in names]
            return np.column_stack(cols), names
        return None

    @cache  # noqa: B019 -- a chromosome's track is read once per store
    def _genome(self, module: str, layer: str, chrom: str) -> list[dict]:
        """The chromosome's file in every root (each unit writes the bases it needed)."""
        cached = self._genome_cache.get((module, layer, chrom))
        if cached is not None:
            return cached
        out = []
        for r in self.roots:
            path = r / module / layer / f"{chrom}.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as z:
                    out.append({k: z[k] for k in ("starts", "ends", "offsets", "values", "names")})
        self._genome_cache[(module, layer, chrom)] = out
        return out

    def genome_track(
        self, module: str, layer: str, chrom: str, start: int, end: int, strand=None
    ) -> TrackData | None:
        """Per-base values over ``[start, end)`` of *chrom*, NaN where not extracted."""
        parts = self._genome(module, layer, chrom)
        if not parts:
            return None
        names = [str(x) for x in parts[0]["names"]]
        out = np.full((end - start, len(names)), np.nan)
        # Units may cover the same bases; their values agree, so later ones just overwrite.
        for g in parts:
            if [str(x) for x in g["names"]] != names:
                raise ValueError(f"{module}/{layer}/{chrom}: track names differ between units")
            i = max(int(np.searchsorted(g["ends"], start, side="right")), 0)
            while i < len(g["starts"]) and g["starts"][i] < end:
                a, b = max(int(g["starts"][i]), start), min(int(g["ends"][i]), end)
                if a < b:
                    o = int(g["offsets"][i]) + a - int(g["starts"][i])
                    out[a - start : b - start] = g["values"][o : o + b - a]
                i += 1
        tracks = pd.DataFrame({"name": names, "module": module, "units": None, "status": OK})
        return TrackData(out, tracks, Interval("genome", chrom, start, end, strand))

    def pair(self, module: str, layer: str, key: str) -> PairData | None:
        """One key's pair matrix; None when absent."""
        src = self.pair_sources.get((module, layer))
        if src is not None:
            values, status = src(key), OK
        else:
            paths = (r / module / layer / f"{key}.npy" for r in self.roots)
            path = next((p for p in paths if p.exists()), None)
            values = np.load(path) if path is not None else None
            status = self.status(module, layer, key)
        if values is None:
            return None
        return PairData(values, layer, module, status, Interval("protein", key, 0, values.shape[0]))

    # ── consolidating ───────────────────────────────────────────────────────

    def layers(self) -> list[tuple[str, str]]:
        """Every ``(module, layer)`` any root holds, status tables included."""
        found = {
            (m.name, la.name)
            for r in self.roots
            if r.is_dir()
            for m in r.iterdir()
            if m.is_dir() and not m.name.startswith(".")
            for la in m.iterdir()
            if la.is_dir()
        }
        return sorted(found)

    def consolidate(self, out: Path, *, strict: bool = False) -> dict:
        """Write every root's layers as one root at *out*; returns its manifest.

        A table or track layer becomes one part sorted by key, in the row order a
        store over these roots reads, with small row groups so one key reads one
        group. A chromosome's per-unit genome tracks become one track over the
        union of their intervals. Pairs are copied. ``layers.json`` lists each
        layer's shape, columns and key count, with its declared key space,
        description and units. *strict* refuses a layer no module declares
        (``layers.registry``), or one declared with another shape.
        """
        from swissisoform.layers.registry import SPECS, check_manifest  # imports this module

        dest = LayerStore(out)
        manifest: dict[str, dict] = {}
        for module, layer in self.layers():
            entry: dict = {}
            files = self._part_files(module, layer)
            if files:
                table = pa.concat_tables(
                    [self._table(f) for f in files], promote_options="permissive"
                )
                order = np.argsort(np.array(table["key"].to_pylist(), dtype=object), kind="stable")
                table = table.take(pa.array(order))
                if all(
                    (self._table(f).schema.metadata or {}).get(b"swissisoform_layer") for f in files
                ):
                    table = table.replace_schema_metadata(_TRACK_META)
                dest._write_table(
                    Path(out) / module / layer / f"{CONSOLIDATED_PART}.parquet",
                    table,
                    row_group_size=_ROW_GROUP,
                )
                entry = {
                    "shape": _shape(table),
                    "columns": [c for c in table.column_names if c != "key"],
                    "n_rows": table.num_rows,
                    "n_keys": len(set(table["key"].to_pylist())),
                }
            chroms = sorted(
                {f.stem for r in self.roots for f in (r / module / layer).glob("*.npz")}
            )
            for chrom in chroms:
                intervals, values, names = _union(self._genome(module, layer, chrom))
                dest.write_genome_track(module, layer, chrom, intervals, values, names)
                entry = {"shape": "genome_track", "columns": names, "n_keys": len(chroms)}
            pairs = sorted(f for r in self.roots for f in (r / module / layer).glob("*.npy"))
            for f in pairs:
                target = Path(out) / module / layer / f.name
                target.parent.mkdir(parents=True, exist_ok=True)
                atomic_write(target, lambda tmp, f=f: shutil.copyfile(f, tmp))
                entry = {"shape": "pair", "columns": [], "n_keys": len({p.name for p in pairs})}
            if entry and layer != STATUS_DIR:
                spec = SPECS.get(f"{module}/{layer}")
                if spec is not None:
                    entry |= {
                        "key_space": spec.key_space,
                        "description": spec.description,
                        "units": spec.units,
                    }
                manifest[f"{module}/{layer}"] = entry
            self._tables.clear()  # one layer in memory at a time
        problems = check_manifest(manifest) if strict else []
        if problems:
            raise ValueError("layers not as their modules declare them: " + "; ".join(problems))
        Path(out).mkdir(parents=True, exist_ok=True)
        text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        atomic_write(Path(out) / MANIFEST, lambda tmp: tmp.write_text(text))
        return manifest


def _any_in(keys: list[str], low: str, high: str) -> bool:
    """Whether sorted *keys* holds one within ``[low, high]``."""
    i = bisect.bisect_left(keys, low)
    return i < len(keys) and keys[i] <= high


def _shape(table: pa.Table) -> str:
    """``track`` / ``feature`` / ``variant`` / ``scalar``, from a part's schema."""
    if (table.schema.metadata or {}).get(b"swissisoform_layer") == b"track":
        return "track"
    cols = set(table.column_names)
    if {"start", "end"} <= cols:
        return "feature"
    if {"pos", "ref", "alt"} <= cols:
        return "variant"
    return "scalar"


def _union(parts: list[dict]) -> tuple[list[tuple[int, int]], np.ndarray, list[str]]:
    """One chromosome's units as sorted, disjoint intervals and their values.

    Units may cover the same bases; their values agree, so a later one overwrites,
    as ``genome_track`` reads them.
    """
    names = [str(x) for x in parts[0]["names"]]
    segments = sorted(
        (int(a), int(b)) for g in parts for a, b in zip(g["starts"], g["ends"]) if a < b
    )
    merged: list[list[int]] = []
    for a, b in segments:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    intervals = [(a, b) for a, b in merged]
    starts = np.array([a for a, _ in intervals], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum([b - a for a, b in intervals])]).astype(np.int64)
    values = np.full((int(offsets[-1]), len(names)), np.nan)
    for g in parts:
        if [str(x) for x in g["names"]] != names:
            raise ValueError("genome track names differ between units")
        for i, (a, b) in enumerate(zip(g["starts"], g["ends"])):
            a, b = int(a), int(b)
            if a >= b:
                continue
            j = int(np.searchsorted(starts, a, side="right")) - 1
            o = int(offsets[j]) + a - int(starts[j])
            src = int(g["offsets"][i])
            values[o : o + b - a] = g["values"][src : src + b - a]
    return intervals, values, names


__all__ = ["CONSOLIDATED_PART", "MANIFEST", "STATUS_DIR", "LayerStore"]
