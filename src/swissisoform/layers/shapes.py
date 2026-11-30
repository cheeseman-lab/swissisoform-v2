"""The shapes every module's output is read as (planned_refactor.md §3.2).

A layer is positional output keyed by a protein (``protein_hash``), a stretch of
genome (chromosome, 0-based half-open, strand) or a site (``tis_id``). Modules
write layers and know nothing about isoforms; aggregation and the
canonical-vs-isoform comparison read them back through these types.

``status`` is kept apart from the data: ``no_data`` (evaluated, nothing found) is
not ``not_run`` (could not evaluate), and neither is an empty frame or a zero.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import pandas as pd

OK = "ok"
NO_DATA = "no_data"
NOT_RUN = "not_run"

Space = Literal["protein", "genome"]

FEATURE_COLUMNS = ("start", "end", "type", "name", "score", "attrs")
VARIANT_COLUMNS = ("pos", "ref", "alt", "source", "variant_id", "attrs")


@dataclass(frozen=True)
class Interval:
    """A range on one protein (``key`` = protein_hash) or chromosome; 0-based, half-open."""

    space: Space
    key: str
    start: int
    end: int
    strand: Literal["+", "-"] | None = None

    def __post_init__(self) -> None:
        """Check the range and that only genome intervals carry a strand."""
        if self.end < self.start:
            raise ValueError(f"interval end {self.end} < start {self.start}")
        if self.space == "protein" and self.strand is not None:
            raise ValueError("a protein interval has no strand")

    @property
    def length(self) -> int:
        """Number of positions."""
        return self.end - self.start

    def clip(self, start: int, end: int) -> Interval:
        """This interval narrowed to ``[start, end)`` (absolute coordinates)."""
        start, end = max(start, self.start), min(end, self.end)
        return replace(self, start=start, end=max(start, end))


def _overlapping(df: pd.DataFrame, start: int, end: int) -> pd.DataFrame:
    if df.empty:
        return df
    return df[(df["start"] < end) & (df["end"] > start)].reset_index(drop=True)


@dataclass(frozen=True)
class TrackData:
    """One value per position: ``values`` is (positions, tracks), NaN where missing."""

    values: np.ndarray
    tracks: pd.DataFrame  # one row per track: name, module, units, status
    interval: Interval

    def __post_init__(self) -> None:
        """Check that values match the interval and the track table."""
        if self.values.ndim != 2:
            raise ValueError("track values must be 2-D (positions, tracks)")
        if self.values.shape[0] != self.interval.length:
            raise ValueError(
                f"{self.values.shape[0]} positions for an interval of {self.interval.length}"
            )
        if self.values.shape[1] != len(self.tracks):
            raise ValueError(f"{self.values.shape[1]} columns for {len(self.tracks)} tracks")

    @property
    def names(self) -> list[str]:
        """Track names, in column order."""
        return list(self.tracks["name"])

    def slice(self, start: int, end: int) -> TrackData:
        """The positions in ``[start, end)``, absolute coordinates."""
        iv = self.interval.clip(start, end)
        a, b = iv.start - self.interval.start, iv.end - self.interval.start
        return TrackData(self.values[a:b], self.tracks, iv)

    def select(self, names: list[str] | str) -> TrackData:
        """Only the named tracks."""
        names = [names] if isinstance(names, str) else list(names)
        idx = [self.names.index(n) for n in names]
        return TrackData(
            self.values[:, idx], self.tracks.iloc[idx].reset_index(drop=True), self.interval
        )

    def column(self, name: str) -> np.ndarray:
        """One track's values."""
        return self.values[:, self.names.index(name)]

    def summarize(self, how: str = "mean") -> pd.Series:
        """One value per track over the whole interval (NaN-aware; NaN when empty)."""
        funcs = {
            "mean": np.nanmean,
            "sum": np.nansum,
            "max": np.nanmax,
            "min": np.nanmin,
            "std": np.nanstd,
        }
        if how not in funcs:
            raise ValueError(f"unknown summary {how!r}")
        out = {}
        for i, name in enumerate(self.names):
            col = self.values[:, i].astype(float)
            out[name] = float(funcs[how](col)) if np.isfinite(col).any() else np.nan
        return pd.Series(out, dtype=float)


@dataclass(frozen=True)
class FeatureData:
    """Intervals on a protein or genome: ``features`` has ``FEATURE_COLUMNS``."""

    features: pd.DataFrame
    module: str
    status: str
    interval: Interval

    def slice(self, start: int, end: int) -> FeatureData:
        """Features overlapping ``[start, end)``; they keep their own bounds."""
        return replace(
            self,
            features=_overlapping(self.features, start, end),
            interval=self.interval.clip(start, end),
        )


@dataclass(frozen=True)
class VariantData:
    """Point events with content: ``variants`` has ``VARIANT_COLUMNS``."""

    variants: pd.DataFrame
    module: str
    status: str
    interval: Interval

    def slice(self, start: int, end: int) -> VariantData:
        """Variants whose ``pos`` lies in ``[start, end)``."""
        v = self.variants
        if not v.empty:
            v = v[(v["pos"] >= start) & (v["pos"] < end)].reset_index(drop=True)
        return replace(self, variants=v, interval=self.interval.clip(start, end))


@dataclass(frozen=True)
class PairData:
    """Residue x residue values, e.g. PAE."""

    values: np.ndarray
    name: str
    module: str
    status: str
    interval: Interval

    def block(self, rows: tuple[int, int], cols: tuple[int, int]) -> np.ndarray:
        """``values[rows, cols]`` for absolute ``(start, end)`` ranges."""
        o = self.interval.start
        return self.values[rows[0] - o : rows[1] - o, cols[0] - o : cols[1] - o]

    def slice(self, start: int, end: int) -> PairData:
        """The square block over ``[start, end)``."""
        iv = self.interval.clip(start, end)
        return replace(self, values=self.block((iv.start, iv.end), (iv.start, iv.end)), interval=iv)


@dataclass(frozen=True)
class ScalarData:
    """Whole-protein or whole-site values, ``name -> value``."""

    values: pd.Series
    module: str
    status: str
    key: str

    def get(self, name: str, default=None):
        """One value, or *default*."""
        return self.values.get(name, default)


__all__ = [
    "FEATURE_COLUMNS",
    "NOT_RUN",
    "NO_DATA",
    "OK",
    "VARIANT_COLUMNS",
    "FeatureData",
    "Interval",
    "PairData",
    "ScalarData",
    "TrackData",
    "VariantData",
]
