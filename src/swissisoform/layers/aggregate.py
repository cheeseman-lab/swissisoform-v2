"""One range summary for every reader: compare, MERGE's prot_annot and the MCP.

``aggregate(layer, start, end, how)`` slices a layer to ``[start, end)`` and
reduces it, so a value computed for the website, a table or a tool call over the
same range is the same number.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from swissisoform.layers.shapes import FeatureData, PairData, TrackData, VariantData

TRACK_HOWS = ("mean", "sum", "max", "min", "std")
FEATURE_HOWS = ("count", "coverage")


def _coverage(features: pd.DataFrame, start: int, end: int) -> int:
    """Positions in ``[start, end)`` covered by at least one feature."""
    covered = np.zeros(max(end - start, 0), dtype=bool)
    for s, e in zip(features["start"], features["end"]):
        covered[max(int(s), start) - start : max(min(int(e), end) - start, 0)] = True
    return int(covered.sum())


def aggregate(layer, start: int, end: int, how: str = "mean"):
    """Summarize ``layer`` over ``[start, end)``.

    Track: a Series (one value per track) for ``how`` in ``TRACK_HOWS``.
    Feature: ``count`` (features overlapping the range) or ``coverage`` (positions covered).
    Variant: ``count``. Pair: the block's ``mean``/``max``/``min``.
    """
    if isinstance(layer, TrackData):
        return layer.slice(start, end).summarize(how)
    if isinstance(layer, FeatureData):
        f = layer.slice(start, end).features
        if how == "count":
            return len(f)
        if how == "coverage":
            return _coverage(f, start, end)
        raise ValueError(f"feature summary must be one of {FEATURE_HOWS}")
    if isinstance(layer, VariantData):
        if how != "count":
            raise ValueError("variant summary is 'count'")
        return len(layer.slice(start, end).variants)
    if isinstance(layer, PairData):
        block = layer.block((start, end), (start, end)).astype(float)
        if not np.isfinite(block).any():
            return np.nan
        return float({"mean": np.nanmean, "max": np.nanmax, "min": np.nanmin}[how](block))
    raise TypeError(f"cannot aggregate {type(layer).__name__}")


__all__ = ["FEATURE_HOWS", "TRACK_HOWS", "aggregate"]
