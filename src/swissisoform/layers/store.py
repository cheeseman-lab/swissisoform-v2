"""Where layers live on disk, behind readers that return the §3.2 types.

Layout under a store root (``<catalog>/layers/`` or a step's output dir)::

    <module>/<layer>/<part>.parquet   Feature / Variant / Scalar rows, ``key`` + shape columns
    <module>/_status/<part>.parquet   key, layer, status: one row per key a unit evaluated
    <module>/<layer>/<key>.npz        dense Track (``values`` (L, n), ``names``)
    <module>/<layer>/<key>.npy        Pair (L, L)

A *part* is the unit that wrote it (a protein chunk, a shard), so units running in
parallel never write one file. Status sits in its own table rather than on each
row, because a key with nothing found (``no_data``) has no rows to carry it; a key
absent from the status table reads as ``not_run``. ``attrs`` is stored as JSON
text so heterogeneous per-feature details keep one Parquet schema.

Every write goes through ``io.atomic.atomic_write``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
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

    # ── writing ─────────────────────────────────────────────────────────────

    def _parquet(self, path: Path, df: pd.DataFrame) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pandas(df.sort_values("key", kind="stable"), preserve_index=False)
        atomic_write(path, lambda tmp: pq.write_table(table, tmp))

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

    def write_track(
        self, module: str, layer: str, key: str, values: np.ndarray, names: list[str]
    ) -> None:
        """A dense track for one key: ``values`` (L, n) with *names*."""
        path = self.root / module / layer / f"{key}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        values = np.asarray(values)
        if values.ndim == 1:
            values = values[:, None]
        atomic_write(
            path, lambda tmp: np.savez_compressed(tmp, values=values, names=np.array(names))
        )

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

    def rows(self, module: str, layer: str, keys: Iterable[str] | None = None) -> pd.DataFrame:
        """All rows of a table layer, optionally only for ``keys``; empty when none were written."""
        files = sorted(
            f
            for r in self.roots
            if (r / module / layer).is_dir()
            for f in (r / module / layer).glob("*.parquet")
        )
        if not files:
            return pd.DataFrame(columns=["key"])
        flt = ds.field("key").isin(list(keys)) if keys is not None else None
        # Parts are read one by one: a column that is all-null in one unit has the
        # null type there, which a single dataset over every part would refuse.
        tables = [ds.dataset(str(f), format="parquet").to_table(filter=flt) for f in files]
        df = pa.concat_tables(tables, promote_options="permissive").to_pandas(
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
        path = self.root / module / layer / f"{key}.npz"
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as z:
            return z["values"], [str(n) for n in z["names"]]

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
            path = self.root / module / layer / f"{key}.npy"
            values = np.load(path) if path.exists() else None
            status = self.status(module, layer, key)
        if values is None:
            return None
        return PairData(values, layer, module, status, Interval("protein", key, 0, values.shape[0]))


__all__ = ["STATUS_DIR", "LayerStore"]
