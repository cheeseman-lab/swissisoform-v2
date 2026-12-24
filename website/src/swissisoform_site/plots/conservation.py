"""Build the per-isoform conservation Plotly figures: the per-residue track and the species tree.

Both draw the JSON-ready views ``swissisoform.site.conservation_views`` reads from a
campaign's layer store; the site itself never opens the store. Anything not
evaluable is drawn as such: a residue with no value is a gap (not 0), a species
that did not align is an open grey marker (not a broken frame), and a view with
no data is an empty figure that says why.
"""

from __future__ import annotations

from typing import Any

from swissisoform.contract import FRAME_OUTCOMES, region_noun

from .protein import (
    _CANON_COLOR,
    _COIL_COLOR,
    _EXT_FILL,
    _FONT_FAMILY,
    _HOVER_FONT_FAMILY,
    _LABEL_COLOR,
    _MOTIF_COLOR,
    _TRUNC_FILL,
)

_NA_COLOR = "#94a3b8"  # slate-400 — not evaluable
_EDGE_COLOR = "#cbd5e1"
_PHASTCONS_COLOR = "#0f766e"  # teal
_ACCEL_COLOR = "#ea580c"  # orange — phyloP < 0 (faster than neutral)

# Frame outcome -> (legend label, colour, marker symbol). Open markers are not
# evaluable; filled ones are a result.
FRAME_OUTCOME_STYLE: dict[str, tuple[str, str, str]] = {
    "intact": ("frame intact", _EXT_FILL, "circle"),
    "start_lost": ("start codon changed", _MOTIF_COLOR, "circle"),
    "frameshift": ("frameshift", _TRUNC_FILL, "circle"),
    "premature_stop": ("premature stop", _COIL_COLOR, "circle"),
    "not_aligned": ("not aligned", _NA_COLOR, "circle-open"),
    "not_evaluable": ("aligned, not evaluable", _NA_COLOR, "diamond-open"),
}

_TREE_ROW_PX = 16
_TREE_LABEL_UNITS = 0.12  # x units per label character, the tree being drawn in edge units


def _base_layout() -> dict[str, Any]:
    return {
        "font": {"family": _FONT_FAMILY, "size": 13, "color": "#1f2937"},
        "hoverlabel": {"font": {"family": _HOVER_FONT_FAMILY, "size": 12}},
    }


def _empty_figure(message: str) -> dict[str, Any]:
    return {
        "data": [],
        "layout": {
            **_base_layout(),
            "xaxis": {"visible": False},
            "yaxis": {"visible": False},
            "annotations": [
                {
                    "text": message,
                    "xref": "paper",
                    "yref": "paper",
                    "x": 0.5,
                    "y": 0.5,
                    "showarrow": False,
                    "font": {"size": 12, "color": _LABEL_COLOR},
                }
            ],
            "height": 120,
            "margin": {"l": 20, "r": 20, "t": 20, "b": 20},
        },
    }


def _runs(flags: list[bool]) -> list[tuple[int, int]]:
    """1-based inclusive ``(first, last)`` residues of each run of True."""
    out, start = [], None
    for i, f in enumerate(flags, start=1):
        if f and start is None:
            start = i
        elif not f and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(flags)))
    return out


def build_conservation_figure(
    view: dict[str, Any], means: dict[str, tuple[Any, Any]] | None = None
) -> dict[str, Any]:
    """Per-residue PhyloP (bars) and PhastCons (line) over one ORF, unique region shaded.

    *view* is ``conservation_views.isoform_conservation``'s dict. Each track is a
    legend entry, so a click on it hides or shows the track. *means* maps ``phylop``
    / ``phastcons`` to the run's ``(unique, shared)`` region means; each is drawn as
    a dashed line over its region's residues, so the plot reads against the numbers
    the evidence cards report. A None mean is not drawn.
    """
    status = view.get("status")
    tracks = view.get("tracks") or {}
    phylop = list(tracks.get("phylop") or [])
    phastcons = list(tracks.get("phastcons") or [])
    if status != "ok" or not phylop:
        return _empty_figure(f"Per-residue conservation not available ({status or 'no data'}).")
    n = len(phylop)
    x = list(range(1, n + 1))
    frame = view.get("frame") or "isoform"
    traces: list[dict[str, Any]] = [
        {
            "type": "bar",
            "name": "phyloP",
            "legendgroup": "phylop",
            "x": x,
            "y": phylop,
            "marker": {
                "color": [_CANON_COLOR if (v or 0) >= 0 else _ACCEL_COLOR for v in phylop],
            },
            "hovertemplate": "residue %{x}<br>phyloP %{y:.2f}<extra></extra>",
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": "phastCons",
            "legendgroup": "phastcons",
            "x": x,
            "y": phastcons,
            "yaxis": "y2",
            "connectgaps": False,
            "line": {"color": _PHASTCONS_COLOR, "width": 1.5},
            "hovertemplate": "residue %{x}<br>phastCons %{y:.2f}<extra></extra>",
        },
    ]
    shapes, annotations = [], []
    unique = view.get("unique")
    noun = region_noun(view.get("orf_type"), default="unique region")
    fill = _TRUNC_FILL if frame == "canonical" else _EXT_FILL
    for a, b in _runs(list(unique)) if unique is not None else []:
        shapes.append(
            {
                "type": "rect",
                "xref": "x",
                "yref": "paper",
                "x0": a - 0.5,
                "x1": b + 0.5,
                "y0": 0,
                "y1": 1,
                "fillcolor": fill,
                "opacity": 0.12,
                "line": {"width": 0},
                "layer": "below",
            }
        )
        annotations.append(
            {
                "text": noun,
                "x": (a + b) / 2,
                "xref": "x",
                "y": 1.0,
                "yref": "paper",
                "yanchor": "bottom",
                "showarrow": False,
                "font": {"size": 11, "color": fill},
            }
        )
    if unique is not None and means:
        shared_runs = _runs([not u for u in unique])
        for track, axis, color, label in (
            ("phylop", "y", _CANON_COLOR, "phyloP"),
            ("phastcons", "y2", _PHASTCONS_COLOR, "phastCons"),
        ):
            pair = means.get(track) or (None, None)
            for region, value, runs in (
                (noun, pair[0], _runs(list(unique))),
                ("shared region", pair[1], shared_runs),
            ):
                if not isinstance(value, int | float) or value != value:  # None or NaN
                    continue
                for a, b in runs:
                    traces.append(
                        {
                            "type": "scatter",
                            "mode": "lines",
                            "x": [a - 0.5, b + 0.5],
                            "y": [value, value],
                            "yaxis": axis,
                            "line": {"color": color, "width": 1.5, "dash": "dash"},
                            "name": f"{label} region mean",
                            "legendgroup": track,  # hidden with its track
                            "showlegend": False,
                            "hovertemplate": f"{region} mean {label} {value:.2f}<extra></extra>",
                        }
                    )
    notes = []
    for label, values in (("phyloP", phylop), ("phastCons", phastcons)):
        n_missing = sum(v is None for v in values)
        if n_missing:
            notes.append(f"no {label} for {n_missing} of {n} residues (gaps)")
    if unique is None:
        notes.append(f"{noun} not derivable")
    axis_title = "Canonical residue" if frame == "canonical" else "Isoform residue"
    return {
        "data": traces,
        "layout": {
            **_base_layout(),
            "showlegend": True,
            "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.08, "x": 0},
            "shapes": shapes,
            "annotations": annotations,
            "bargap": 0,
            "xaxis": {
                "title": {
                    "text": axis_title + (f" · {'; '.join(notes)}" if notes else ""),
                    "font": {"size": 12, "color": "#4b5563"},
                },
                "range": [0.5, n + 0.5],
                "tickfont": {"size": 11, "color": "#6b7280"},
            },
            "yaxis": {"title": {"text": "phyloP"}, "zeroline": True},
            "yaxis2": {
                "title": {"text": "phastCons"},
                "overlaying": "y",
                "side": "right",
                "range": [0, 1],
                "showgrid": False,
            },
            "height": 260,
            "margin": {"l": 60, "r": 60, "t": 50, "b": 50},
        },
    }


def _layout_tree(
    node: dict[str, Any], depth: int, leaves: list[dict[str, Any]], pos: dict[int, tuple]
) -> tuple[float, int]:
    """Place *node*: leaves top to bottom, a parent at its children's mean row.

    Fills ``pos[id(node)] = (depth, row)`` and *leaves* in drawing order; returns
    the node's row and the deepest depth under it.
    """
    children = node.get("children") or []
    if not children:
        row = float(len(leaves))
        leaves.append(node)
        pos[id(node)] = (depth, row)
        return row, depth
    placed = [_layout_tree(c, depth + 1, leaves, pos) for c in children]
    row = sum(r for r, _ in placed) / len(placed)
    pos[id(node)] = (depth, row)
    return row, max(d for _, d in placed)


def _hover(name: str, leaf: dict[str, Any] | None) -> str:
    if leaf is None:
        return f"<b>{name.replace('_', ' ')}</b><br>reference"
    lines = [f"<b>{name.replace('_', ' ')}</b>", FRAME_OUTCOME_STYLE[leaf["outcome"]][0]]
    if leaf.get("aligned"):
        start = leaf.get("start_codon") or "n/a"
        lines.append(f"start codon {start}")
        for key, label in (("pident", "identity"), ("coverage", "coverage")):
            v = leaf.get(key)
            lines.append(f"{label} {v:.0%}" if isinstance(v, int | float) else f"{label} n/a")
        lines.append(f"frameshifts {leaf.get('n_frameshifts') or 0:g}")
    lines.append(" / ".join(leaf.get("clades") or []))
    return "<br>".join(lines)


def build_species_tree_figure(view: dict[str, Any]) -> dict[str, Any]:
    """The species tree, each scored species coloured by its frame result.

    *view* is ``conservation_views.species_tree_view``'s dict. A cladogram: tips
    aligned, internal nodes at their depth from the root (``parse_newick`` drops the
    Newick's branch lengths). The reference is a star.
    """
    status = view.get("status")
    tree = view.get("tree")
    if status != "ok":
        return _empty_figure(f"Reading frame not scored for this ORF ({status}).")
    if tree is None:
        return _empty_figure("No species tree stored for this run.")
    leaves: list[dict[str, Any]] = []
    pos: dict[int, tuple] = {}
    _, max_depth = _layout_tree(tree, 0, leaves, pos)

    def xy(node: dict[str, Any]) -> tuple[float, float]:
        depth, row = pos[id(node)]
        return (max_depth if not node.get("children") else depth), -row

    ex: list[float | None] = []
    ey: list[float | None] = []

    def edges(node: dict[str, Any]) -> None:
        children = node.get("children") or []
        if not children:
            return
        x0, _ = xy(node)
        ys = [xy(c)[1] for c in children]
        ex.extend([x0, x0, None])
        ey.extend([min(ys), max(ys), None])
        for c in children:
            cx, cy = xy(c)
            ex.extend([x0, cx, None])
            ey.extend([cy, cy, None])
            edges(c)

    edges(tree)
    traces: list[dict[str, Any]] = [
        {
            "type": "scatter",
            "mode": "lines",
            "x": ex,
            "y": ey,
            "line": {"color": _EDGE_COLOR, "width": 1.2},
            "hoverinfo": "skip",
            "showlegend": False,
        }
    ]
    info = view.get("leaves") or {}
    groups: dict[str, list[dict[str, Any]]] = {}
    for node in leaves:
        name = node["name"]
        key = info[name]["outcome"] if name in info else "reference"
        groups.setdefault(key, []).append(node)
    for key in ("reference", *FRAME_OUTCOMES):
        nodes = groups.get(key)
        if not nodes:
            continue
        if key == "reference":
            label, color, symbol = "reference", "#1f2937", "star"
        else:
            label, color, symbol = FRAME_OUTCOME_STYLE[key]
        pts = [xy(n) for n in nodes]
        traces.append(
            {
                "type": "scatter",
                "mode": "markers+text",
                "name": f"{label} ({len(nodes)})" if key != "reference" else label,
                "x": [p[0] for p in pts],
                "y": [p[1] for p in pts],
                "text": [n["name"].replace("_", " ") for n in nodes],
                "textposition": "middle right",
                "textfont": {"size": 11, "color": _LABEL_COLOR},
                "marker": {
                    "color": color,
                    "symbol": symbol,
                    "size": 11 if key == "reference" else 9,
                    "line": {"width": 1.5, "color": color},
                },
                "hovertext": [_hover(n["name"], info.get(n["name"])) for n in nodes],
                "hoverinfo": "text",
            }
        )
    longest = max((len(n["name"]) for n in leaves), default=0)
    noun = region_noun(view.get("orf_type")) or f"{view.get('region') or 'unique'} region"
    return {
        "data": traces,
        "layout": {
            **_base_layout(),
            "showlegend": True,
            "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.0, "x": 0},
            "title": {
                "text": f"Reading frame over the {noun}, per species",
                "font": {"size": 13},
            },
            "xaxis": {
                "visible": False,
                "range": [-0.3, max_depth + 0.3 + longest * _TREE_LABEL_UNITS],
            },
            "yaxis": {"visible": False, "range": [-len(leaves) + 0.3, 0.7]},
            "height": int(110 + _TREE_ROW_PX * len(leaves)),
            "margin": {"l": 10, "r": 10, "t": 70, "b": 10},
        },
    }


__all__ = ["FRAME_OUTCOME_STYLE", "build_conservation_figure", "build_species_tree_figure"]
