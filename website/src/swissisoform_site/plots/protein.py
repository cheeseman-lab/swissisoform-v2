"""Build the gene-page protein-track Plotly figure.

One canonical bar, drawn identically on every gene, with one row per isoform
beneath it on the canonical residue axis. Each isoform row carries its own
difference: an extension's gained N-terminus (green), a truncation's lost
N-terminus (red, the canonical residues it lacks) or a separate ORF's whole body
(green), named by the stratum's noun (``contract.region_noun``). Clinical
variants render as dots coloured by significance; motifs as spans; domains as
boxes.
"""

from __future__ import annotations

import math
from typing import Any

from swissisoform.clinical.significance import is_pathogenic
from swissisoform.contract import DEFAULT_REGION_NOUN, region_noun

_CANON_COLOR = "#64748b"  # slate
_ISO_COLOR = "#1f77b4"  # blue
_EXT_FILL = "#2ca02c"  # green (added region)
_TRUNC_FILL = "#d62728"  # red (lost region)
_CHAR_EM = 0.5  # glyph width / font size, rounded up from the ~0.45 measured, for margin sizing
_LABEL_GAP = 6  # px between a left label and the plot
_DOMAIN_FILL = "rgba(44, 160, 44, 0.45)"
_DISORDER_FILL = "rgba(148, 163, 184, 0.55)"  # slate — intrinsically disordered
_COIL_COLOR = "#ea580c"  # orange — coiled-coil
_MOTIF_COLOR = "#9467bd"
_ACCEL_COLOR = "#ea580c"  # orange — phyloP < 0 (faster than neutral)
# The gene view's phyloP lane: values clipped to this range, drawn this tall (y units).
_PHYLOP_CLIP = (-4.0, 8.0)
_PHYLOP_LANE_H = 0.6

_FONT_FAMILY = (
    '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif'
)
_HOVER_FONT_FAMILY = "system-ui, sans-serif"


# Rough number of 9px label characters that span the full residue axis, used to
# fit domain names to their box width. Approximate (plot width is responsive);
# tuned to favour showing full names on reasonably wide boxes.
_AXIS_CHARS = 140

# Variant tracks, one row per consequence type, ordered most→least severe.
# CONSEQ_COLOR / CONSEQ_SHORT are public: the scan results table renders the
# same vocabulary, and two copies would drift the moment a term is added.
_CONSEQ_ORDER = [
    "frameshift_variant",
    "stop_gained",
    "stop_lost",
    "start_lost",
    "splice_donor_variant",
    "splice_acceptor_variant",
    "missense_variant",
    "inframe_deletion",
    "inframe_insertion",
    "synonymous_variant",
]
CONSEQ_COLOR = {
    "frameshift_variant": "#7f1d1d",
    "stop_gained": "#b91c1c",
    "stop_lost": "#b91c1c",
    "start_lost": "#b91c1c",
    "splice_donor_variant": "#c2410c",
    "splice_acceptor_variant": "#c2410c",
    "missense_variant": "#d97706",
    "inframe_deletion": "#7c3aed",
    "inframe_insertion": "#7c3aed",
    "synonymous_variant": "#94a3b8",
}
CONSEQ_SHORT = {
    "frameshift_variant": "frameshift",
    "stop_gained": "stop-gain",
    "stop_lost": "stop-lost",
    "start_lost": "start-lost",
    "splice_donor_variant": "splice",
    "splice_acceptor_variant": "splice",
    "missense_variant": "missense",
    "inframe_deletion": "inframe-del",
    "inframe_insertion": "inframe-ins",
    "synonymous_variant": "synonymous",
}

# Variant-row geometry. Shared with gene_overlay.js through ``layout.meta`` (see
# _variant_rows_meta): the browser inserts rows for consequences only an uploaded
# VCF has, and must space them exactly as the server would have.
_ROW_STEP = 0.26
_ROW_BASE_ABOVE_CANON = 0.3
_ROW_TOP_PAD = 0.22
_Y_HI_PAD = 0.3
# Least headroom above the canonical bar when there are no variant rows above it.
_MIN_ABOVE_CANON = 0.2
_HEIGHT_BASE = 90
_HEIGHT_PER_Y = 118
_ROW_LABEL_MAX = 14
_ROW_LABEL_SIZE = 9
_LABEL_COLOR = "#475569"

#: Marker for a variant from the user's own VCF. Defined here, not in the JS that
#: draws it, so the server stays the single source for how the figure looks.
UPLOADED_MARKER = {
    "size": 11,
    "opacity": 1.0,
    "symbol": "diamond",
    # A dark outline is what separates these from the circles at a glance, since the
    # fill still encodes the consequence.
    "line": {"width": 1.6, "color": "#0f172a"},
}


def build_gene_protein_figure(view: Any, collapse_domains: bool = False) -> dict[str, Any]:
    """Combined gene view: one canonical bar + one bar per isoform, residue axis.

    Lays out a single canonical bar (residues ``1..canonical_len``) with every isoform
    aligned on the shared region beneath it, deduplicated variant rows on top,
    and a deduplicated domain band + disorder / coiled-coil / motif tracks +
    per-cell-line initiation lanes below. All coordinates are in the canonical
    residue frame; the adapter has already mapped each isoform's features into
    it (see ``app._make_gene_protein_view``).

    Args:
        view: duck-typed adapter with ``canonical_len``, ``bars`` (per isoform:
            ``label``/``x0``/``x1``/``is_trunc``/``region``/``diff_x0``/``diff_x1``/
            ``diff_is_lost``/``slug``), ``variants`` (``variant_id``/``pos``/
            ``consequence``/``significance``/``protein_change``/``source``),
            ``domains`` (``name``/``interpro_id``/``x0``/``x1``/``isoforms``),
            ``disorder``/``coiled_coil`` (``x0``/``x1``), ``motifs`` (``name``/
            ``x0``/``x1``), ``cell_lines`` (``sample`` + ``marks`` of
            ``residue``/``log2_ie``/``label``), ``x_left``, and optionally
            ``conservation`` (``x``/``phylop``/``phastcons``, None per gap).
        collapse_domains: when True, merge all domains onto a single lane
            (compact) instead of the greedy per-entry row stack.

    Returns:
        Plotly figure dict.
    """
    can_len = int(getattr(view, "canonical_len", 0) or 0)
    bars = list(getattr(view, "bars", []) or [])
    if can_len <= 0 or not bars:
        return {
            "data": [],
            "layout": {
                "font": {"family": _FONT_FAMILY, "size": 13, "color": "#1f2937"},
                "annotations": [
                    {
                        "text": "No protein length available for this gene.",
                        "showarrow": False,
                        "x": 0.5,
                        "y": 0.5,
                        "xref": "paper",
                        "yref": "paper",
                        "font": {"size": 14, "color": "#666"},
                    }
                ],
            },
        }

    traces: list[dict[str, Any]] = []
    shapes: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []

    x_left = float(getattr(view, "x_left", 0.0) or 0.0)
    # Canonical is drawn at [0, can_len-1] (residue 1 → x=0), so the axis tops out
    # at can_len-1 (or a longer uORF/altORF bar).
    axis_len = max([can_len - 1] + [int(b["x1"]) for b in bars])
    # Pad the left edge so the leftmost initiation dots / extension starts (drawn
    # at x_left) aren't clipped, and anchor the row labels at the padded edge.
    x_left -= max(6, int(0.03 * (axis_len - x_left + 1)))

    label_px = [0.0]  # widest left label, so the margin can be sized to fit it

    def _left_label(
        text: str, y: float, size: int = 10, color: str = _LABEL_COLOR, **extra: Any
    ) -> None:
        """A row label right-anchored just left of the plot (``extra``: click hooks, a name)."""
        label_px[0] = max(label_px[0], len(text) * size * _CHAR_EM)
        annotations.append(
            {
                "x": x_left,
                "y": y,
                "xref": "x",
                "yref": "y",
                "xanchor": "right",
                "xshift": -_LABEL_GAP,
                "text": text,
                "showarrow": False,
                "font": {"size": size, "color": color},
                **extra,
            }
        )

    # ── Bars: canonical on top (y=0), isoforms stacked below ──
    # The canonical bar is the same plain reference on every gene. Each isoform
    # row carries its OWN difference — an extension's gained N-terminus (green),
    # a truncation's lost N-terminus (red: the canonical residues it lacks), a
    # separate ORF's whole body (green) — so rows differ only where isoforms do.
    bar_gap = 0.34
    canon_y = 0.0
    canon = _segment(
        0,
        can_len - 1,
        canon_y,
        _CANON_COLOR,
        "Canonical",
        f"<b>Canonical</b> · {can_len} aa",
        residue_base=0,
        residue_of=can_len,
    )
    canon["showlegend"] = True
    traces.append(canon)
    _left_label("canonical", canon_y)
    legend_shown: set[str] = set()

    def _legend(trace: dict[str, Any], name: str) -> dict[str, Any]:
        trace["name"] = name
        trace["legendgroup"] = name
        trace["showlegend"] = name not in legend_shown
        legend_shown.add(name)
        return trace

    for i, b in enumerate(bars):
        by = -bar_gap * (i + 1)
        b["_y"] = by
        # Rounded, not truncated: an offset bar's ends can be fractional, and int()
        # rounds the two ends of a bar crossing x=0 in opposite directions.
        x0, x1 = _residue_x(b["x0"]), _residue_x(b["x1"])
        label, slug = b["label"], b.get("slug")
        # The bar carries its resolved noun (``_region_noun`` in app.py); the legend
        # only capitalises it.
        region = b.get("region") or region_noun(b.get("orf_type"), default=DEFAULT_REGION_NOUN)
        region_cap = region[:1].upper() + region[1:]
        # Isoform residue 1 sits at x0, so hover numbers the isoform's own residues.
        iso_res = {"residue_base": x0, "residue_of": b.get("aa_len") or x1 - x0 + 1}
        open_hint = "<br><i>click to open</i>" if slug else ""
        d0, d1 = b.get("diff_x0"), b.get("diff_x1")
        if d0 is not None and d1 is not None:
            d0, d1 = _residue_x(d0), _residue_x(d1)
        has_diff = d0 is not None and d1 is not None and d1 >= d0
        lost = bool(b.get("diff_is_lost")) and has_diff

        if lost:
            n_lost = d1 - d0 + 1
            # Drawn up to x0 (not d1) so it meets the blue body flush, the way an
            # extension's green meets x=0; the hover still reports d0..d1.
            seg = _segment(
                d0,
                min(d1 + 1, x1),
                by,
                _TRUNC_FILL,
                "",
                f"<b>{label}</b><br>{region}: canonical residues {d0 + 1}–{d1 + 1}"
                f" ({n_lost} aa){open_hint}",
                slug=slug,
                opacity=0.55,
                residue_base=0,  # canonical residues: the isoform has none here
                residue_word="canonical residue",
                residue_last=d1,
            )
            traces.append(_legend(seg, region_cap))
        elif has_diff:
            # Extensions end their gained region at x=0 (the canonical start) so
            # it sits flush against the shared body; a whole-isoform separate ORF
            # is capped at its own C-terminus.
            g1 = min(d1 + 1, x1)
            # Counted off d0..d1 (inclusive), not the drawn span: a separate ORF's
            # cap at x1 would read one residue short.
            n_gained = d1 - d0 + 1
            seg = _segment(
                d0,
                g1,
                by,
                _EXT_FILL,
                "",
                f"<b>{label}</b><br>{region}: {max(n_gained, 1)} aa{open_hint}",
                slug=slug,
                residue_last=d1,
                **iso_res,
            )
            traces.append(_legend(seg, region_cap))

        # Blue spans what the isoform shares with the canonical.
        shared_x0 = x0 if lost or not has_diff else d1 + 1
        if shared_x0 <= x1:
            seg = _segment(
                shared_x0,
                x1,
                by,
                _ISO_COLOR,
                "",
                f"<b>{label}</b><br>shared with canonical{open_hint}",
                slug=slug,
                **iso_res,
            )
            traces.append(_legend(seg, "Isoform"))

        # A clickable row label: gene.html listens for plotly_clickannotation and
        # reads the slug from ``name``.
        _left_label(
            label,
            by,
            size=9,
            color="#1d4ed8" if slug else _LABEL_COLOR,
            **({"name": slug, "captureevents": True, "hovertext": "open isoform"} if slug else {}),
        )
    lowest_bar = -bar_gap * len(bars)

    # ── Variant rows ABOVE the canonical bar, one row per consequence ──
    # Every row trace and row label is tagged with its consequence (trace ``meta``,
    # annotation ``name``) so gene_overlay.js can re-space them when an uploaded VCF
    # brings a consequence this gene has no row for.
    mut_base = canon_y + _ROW_BASE_ABOVE_CANON
    mut_top = canon_y
    variants = list(getattr(view, "variants", []) or [])
    by_conseq: dict[str, list] = {}
    for v in variants:
        if v.get("pos") is None:
            continue
        by_conseq.setdefault(v.get("consequence") or "other", []).append(v)
    conseqs = sorted(by_conseq, key=_conseq_rank)
    for i, c in enumerate(conseqs):
        ty = mut_base + i * _ROW_STEP
        xs, cols, sizes, opac, hover, links = [], [], [], [], [], []
        for v in by_conseq[c]:
            # Styled by significance only. Whether a variant is in an isoform's
            # differential region depends on the isoform, so the gene view makes
            # no such claim (the isoform pages do).
            is_path = is_pathogenic(v.get("significance"))
            xs.append(v["pos"])
            cols.append("#d62728" if is_path else CONSEQ_COLOR.get(c, "#94a3b8"))
            sizes.append(8 if is_path else 5)
            opac.append(1.0 if is_path else 0.7)
            url = v.get("url")
            hover.append(
                f"{v.get('variant_id', '?')}<br>{v.get('protein_change') or ''}<br>"
                f"{c}<br>{v.get('significance') or '—'} · {v.get('source') or ''}"
                + ("<br><i>click to open the database page ↗</i>" if url else "")
            )
            # A dict, not a bare string, so the click handler can tell an outbound
            # link from an isoform slug (``gene.html``).
            links.append({"href": url} if url else None)
        traces.append(
            {
                "type": "scatter",
                "mode": "markers",
                "x": xs,
                "y": [ty] * len(xs),
                "marker": {"size": sizes, "color": cols, "opacity": opac, "symbol": "circle"},
                "hovertext": hover,
                "hoverinfo": "text",
                "customdata": links,
                "showlegend": False,
                "meta": {"row": c},
            }
        )
        _left_label(_row_label(c), ty, size=_ROW_LABEL_SIZE, name=f"variant-row:{c}")
    if conseqs:
        mut_top = mut_base + (len(conseqs) - 1) * _ROW_STEP + _ROW_TOP_PAD

    # ── Feature tracks BELOW the bars: domains, disorder, coil, motifs ──
    row_h, row_gap = 0.28, 0.05
    y_cur = lowest_bar - 0.24

    domains = list(getattr(view, "domains", []) or [])
    segments = list(getattr(view, "domain_segments", []) or [])
    if domains and collapse_domains and segments:
        # Compact: one lane whose shading tracks how many distinct domains
        # overlap each stretch (hover shows the count), so a many-domain gene
        # stays short but the overlap density is still legible.
        max_depth = max(s["depth"] for s in segments) or 1
        top, bot = y_cur, y_cur - row_h
        legend_shown = False
        for s in segments:
            depth = int(s["depth"])
            alpha = 0.20 + 0.65 * (depth / max_depth)
            fill = f"rgba(44, 160, 44, {alpha:.2f})"
            hover = (
                f"<b>{depth} overlapping domain{'' if depth == 1 else 's'}</b>"
                f"<br>frame residues {int(s['x0'])}–{int(s['x1'])}"
            )
            traces.append(
                _feature_box(
                    s["x0"],
                    s["x1"],
                    top,
                    bot,
                    fill,
                    "Domain (InterPro)",
                    "domain",
                    hover,
                    not legend_shown,
                )
            )
            legend_shown = True
        _left_label("domains (InterPro)", (top + bot) / 2)
        y_cur = bot - 0.13
    elif domains:
        row_ends: list[float] = []
        for d in domains:
            ri = next((i for i, rend in enumerate(row_ends) if d["x0"] > rend + 1), None)
            if ri is None:
                ri = len(row_ends)
                row_ends.append(d["x1"])
            else:
                row_ends[ri] = d["x1"]
            d["_row"] = ri
        n_rows = len(row_ends)
        legend_shown = False
        for d in domains:
            top = y_cur - d["_row"] * (row_h + row_gap)
            bot = top - row_h
            hover = f"<b>{d['name']}</b>"
            if d.get("interpro_id"):
                hover += f"<br>{d['interpro_id']}"
            hover += f"<br>frame residues {int(d['x0'])}–{int(d['x1'])}"
            if d.get("isoforms"):
                n_iso = len(d["isoforms"])
                hover += f"<br>in {n_iso} isoform" + ("" if n_iso == 1 else "s")
            traces.append(
                _feature_box(
                    d["x0"],
                    d["x1"],
                    top,
                    bot,
                    _DOMAIN_FILL,
                    "Domain (InterPro)",
                    "domain",
                    hover,
                    not legend_shown,
                )
            )
            legend_shown = True
            name = d.get("name") or ""
            chars_fit = int((d["x1"] - d["x0"]) / max(axis_len, 1) * _AXIS_CHARS)
            if d.get("interpro_id") and chars_fit >= 3:
                label = name if len(name) <= chars_fit else name[: max(1, chars_fit - 1)] + "…"
                annotations.append(
                    {
                        "x": d["x0"],
                        "y": top - row_h / 2,
                        "xanchor": "left",
                        "xshift": 3,
                        "text": label,
                        "showarrow": False,
                        "font": {"size": 9, "color": "#14532d"},
                    }
                )
        band_bottom = y_cur - (n_rows - 1) * (row_h + row_gap) - row_h
        _left_label("domains (InterPro)", (y_cur + band_bottom) / 2)
        y_cur = band_bottom - 0.13

    disorder = list(getattr(view, "disorder", []) or [])
    if disorder:
        top, bot = y_cur, y_cur - row_h * 0.7
        legend_shown = False
        for seg in disorder:
            hover = f"<b>Disordered region</b><br>frame residues {int(seg['x0'])}–{int(seg['x1'])}"
            traces.append(
                _feature_box(
                    seg["x0"],
                    seg["x1"],
                    top,
                    bot,
                    _DISORDER_FILL,
                    "Disordered (MobiDB)",
                    "disorder",
                    hover,
                    not legend_shown,
                )
            )
            legend_shown = True
        _left_label("disorder (MobiDB-lite)", (top + bot) / 2)
        y_cur = bot - 0.13

    coils = list(getattr(view, "coiled_coil", []) or [])
    if coils:
        cy = y_cur - row_h * 0.35
        legend_shown = False
        for seg in coils:
            cxs = _bar_samples(int(seg["x0"]), int(seg["x1"]))
            chov = f"<b>Coiled-coil</b><br>frame residues {int(seg['x0'])}–{int(seg['x1'])}"
            traces.append(
                {
                    "type": "scatter",
                    "name": "Coiled-coil",
                    "mode": "lines",
                    "x": cxs,
                    "y": [cy] * len(cxs),
                    "line": {"color": _COIL_COLOR, "width": 8},
                    "legendgroup": "coil",
                    "hovertext": [chov] * len(cxs),
                    "hoverinfo": "text",
                    "showlegend": not legend_shown,
                }
            )
            legend_shown = True
        _left_label("coiled-coil (COILS)", cy)
        y_cur = cy - row_h * 0.35 - 0.13

    motifs = list(getattr(view, "motifs", []) or [])
    if motifs:
        motif_y = y_cur - row_h * 0.35
        legend_shown = False
        for m in motifs:
            mxs = _bar_samples(int(m["x0"]), int(m["x1"]))
            traces.append(
                {
                    "type": "scatter",
                    "name": "Motif",
                    "mode": "lines",
                    "x": mxs,
                    "y": [motif_y] * len(mxs),
                    "line": {"color": _MOTIF_COLOR, "width": 6},
                    "legendgroup": "motif",
                    "hovertext": [f"{m.get('name', '?')}"] * len(mxs),
                    "hoverinfo": "text",
                    "showlegend": not legend_shown,
                }
            )
            legend_shown = True
        _left_label("motifs (ELM)", motif_y)
        y_cur = motif_y - row_h * 0.35 - 0.13

    cons = getattr(view, "conservation", None)
    if cons and cons.get("x"):
        lo, hi = _PHYLOP_CLIP
        top, bot = y_cur, y_cur - _PHYLOP_LANE_H
        scale = _PHYLOP_LANE_H / (hi - lo)
        base = bot - lo * scale  # phyloP 0
        xs, heights, colors, hover = [], [], [], []
        for x, p, c in zip(cons["x"], cons["phylop"], cons["phastcons"], strict=True):
            if p is None:  # a gap, never drawn as 0
                continue
            xs.append(x)
            heights.append(min(max(p, lo), hi) * scale)
            colors.append(_CANON_COLOR if p >= 0 else _ACCEL_COLOR)
            pc = f"{c:.2f}" if c is not None else "n/a"
            hover.append(f"frame residue {x}<br>phyloP {p:.2f}<br>phastCons {pc}")
        traces.append(
            {
                "type": "bar",
                "name": "phyloP (241 mammals)",
                "x": xs,
                "y": heights,
                "base": base,
                "width": 1,
                "marker": {"color": colors, "line": {"width": 0}},
                "hovertext": hover,
                "hoverinfo": "text",
                "legendgroup": "phylop",
            }
        )
        shapes.append(
            {
                "type": "line",
                "xref": "x",
                "yref": "y",
                "x0": cons["x"][0] - 0.5,
                "x1": cons["x"][-1] + 0.5,
                "y0": base,
                "y1": base,
                "line": {"color": "#cbd5e1", "width": 1},
                "layer": "below",
            }
        )
        _left_label("conservation (phyloP)", (top + bot) / 2)
        y_cur = bot - 0.13

    # ── Per-cell-line initiation lanes (each isoform's start, dot sized by IE) ──
    y_bottom = y_cur - 0.1
    cell_lines = list(getattr(view, "cell_lines", []) or [])
    if cell_lines:
        lane_base, lane_gap = y_cur - 0.18, 0.32
        all_ie = [m["log2_ie"] for t in cell_lines for m in t["marks"]]
        vmin, vmax = (min(all_ie), max(all_ie)) if all_ie else (-1.0, 0.0)

        def _ie_size(v: float) -> float:
            return 12.0 if vmax <= vmin else 7.0 + (v - vmin) / (vmax - vmin) * 15.0

        for i, t in enumerate(cell_lines):
            ly = lane_base - i * lane_gap
            xs, sizes, colors, hover = [], [], [], []
            for m in t["marks"]:
                xs.append(m["residue"])
                sizes.append(_ie_size(m["log2_ie"]))
                # The canonical start rides along as a slate-gray dot (a within-gene
                # baseline); alternative starts stay blue.
                is_canon = bool(m.get("canonical"))
                colors.append(_CANON_COLOR if is_canon else _ISO_COLOR)
                try:
                    ie = f"{2 ** m['log2_ie']:.3g}"
                except (OverflowError, ValueError):
                    ie = "n/a"
                hover.append(f"<b>{t['sample']}</b><br>{m.get('label', '')}<br>IE {ie}")
            traces.append(
                {
                    "type": "scatter",
                    "mode": "markers",
                    "x": xs,
                    "y": [ly] * len(xs),
                    "marker": {
                        "size": sizes,
                        "color": colors,
                        "opacity": 0.85,
                        "line": {"width": 1, "color": "#fff"},
                    },
                    "hovertext": hover,
                    "hoverinfo": "text",
                    "showlegend": False,
                }
            )
            _left_label(t["sample"].replace("_", " "), ly)
        y_bottom = lane_base - (len(cell_lines) - 1) * lane_gap - 0.3

    y_hi = max(mut_top, canon_y + _MIN_ABOVE_CANON) + _Y_HI_PAD
    y_lo = y_bottom - 0.2
    return {
        "data": traces,
        "layout": {
            "meta": {"variant_rows": _variant_rows_meta(conseqs, mut_base, canon_y, x_left)},
            "font": {"family": _FONT_FAMILY, "size": 13, "color": "#1f2937"},
            "hoverlabel": {"font": {"family": _HOVER_FONT_FAMILY, "size": 12}},
            "showlegend": True,
            "legend": {
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
                "xanchor": "left",
                "x": 0,
                "font": {"size": 11},
            },
            "shapes": shapes,
            "annotations": annotations,
            "xaxis": {
                "title": {
                    "text": "Protein residue (0 = canonical start)",
                    "font": {"size": 12, "color": "#4b5563"},
                },
                "tickfont": {"size": 11, "color": "#6b7280"},
                "range": [x_left, axis_len + 5],
                "zeroline": True,  # solid line at x=0 marks the canonical start
            },
            "yaxis": {"range": [y_lo, y_hi], "showticklabels": False, "zeroline": False},
            "height": int(_HEIGHT_BASE + _HEIGHT_PER_Y * (y_hi - y_lo)),
            # Wide enough for the longest left label ("internal_oof · ATG · 1234 aa").
            "margin": {
                "l": max(120, int(label_px[0]) + _LABEL_GAP + 10),
                "r": 30,
                "t": 40,
                "b": 50,
            },
        },
    }


def _conseq_rank(term: str) -> tuple[int, str]:
    """Row order: most→least severe, unknown terms last and alphabetical."""
    return (_CONSEQ_ORDER.index(term) if term in _CONSEQ_ORDER else 99, term)


def _row_label(term: str) -> str:
    return CONSEQ_SHORT.get(term, term)[:_ROW_LABEL_MAX]


def _variant_rows_meta(
    present: list[str], base: float, canon_y: float, label_x: float
) -> dict[str, Any]:
    """Everything gene_overlay.js needs to add rows the way this module lays them out.

    ``present`` is the rows the server drew, in order. Unknown terms sort after
    ``order`` alphabetically, as :func:`_conseq_rank` does. The y-range top is
    ``max(top_of_rows, canon_y + min_above_canon) + y_hi_pad`` and the height
    ``height_base + height_per_y * (y_hi - y_lo)``; ``y_lo`` does not change. A new
    row's label is an annotation like the others: ``x = label_x``, right-anchored,
    ``label_size`` / ``label_color``, text ``labels[term]`` cut to ``label_max``.
    """
    return {
        "order": list(_CONSEQ_ORDER),
        "present": list(present),
        "base": base,
        "step": _ROW_STEP,
        "top_pad": _ROW_TOP_PAD,
        "canon_y": canon_y,
        "min_above_canon": _MIN_ABOVE_CANON,
        "y_hi_pad": _Y_HI_PAD,
        "height_base": _HEIGHT_BASE,
        "height_per_y": _HEIGHT_PER_Y,
        "label_max": _ROW_LABEL_MAX,
        "label_x": label_x,
        "label_size": _ROW_LABEL_SIZE,
        "label_color": _LABEL_COLOR,
        "labels": dict(CONSEQ_SHORT),
        "colors": dict(CONSEQ_COLOR),
        "fallback_color": "#94a3b8",
        "uploaded_marker": UPLOADED_MARKER,
    }


def _feature_box(
    x0: float,
    x1: float,
    top: float,
    bot: float,
    fill: str,
    name: str,
    group: str,
    hover: str,
    show_legend: bool,
) -> dict[str, Any]:
    """A filled rectangle trace (domain / disorder box) with a hoverable interior."""
    return {
        "type": "scatter",
        "name": name,
        "mode": "lines",
        "fill": "toself",
        "x": [x0, x1, x1, x0, x0],
        "y": [bot, bot, top, top, bot],
        "line": {"color": "rgba(0,0,0,0)"},
        "fillcolor": fill,
        "legendgroup": group,
        # ``hoveron: fills`` makes the whole box interior hoverable (a filled
        # shape otherwise only reacts at its corner vertices), so short boxes
        # still surface their name/accession on hover.
        "text": hover,
        "hoveron": "fills",
        "hoverinfo": "text",
        "showlegend": show_legend,
    }


def _residue_x(x: float) -> int:
    """A display coordinate rounded to the nearest residue, halves rounded up.

    ``floor(x + 0.5)`` rather than ``round``: banker's rounding sends -98.5 and 0.5
    different ways, so a bar's two ends could come out one residue apart.
    """
    return math.floor(float(x) + 0.5)


def _bar_samples(x0: int, x1: int, cap: int = 400) -> list[float]:
    """Evenly sample display coords across ``[x0, x1]`` (endpoints included).

    Plotly fires line-trace hover only at data vertices, so a 2-point bar has no
    hover in its interior. Densifying into collinear points keeps the visual
    identical (a straight line) while making the whole bar hoverable.
    """
    lo, hi = (x0, x1) if x0 <= x1 else (x1, x0)
    n = int(hi - lo)
    if n <= 1:
        return [float(lo), float(hi)]
    step = max(1, n // cap)
    xs = [float(v) for v in range(int(lo), int(hi) + 1, step)]
    if xs[-1] != float(hi):
        xs.append(float(hi))
    return xs


def _segment(
    x0: int,
    x1: int,
    y: float,
    color: str,
    name: str,
    hover: str,
    slug: str | None = None,
    opacity: float = 1.0,
    residue_base: int | None = None,
    residue_of: int | None = None,
    residue_word: str = "residue",
    residue_last: int | None = None,
) -> dict[str, Any]:
    """One bar segment on a row: a thick line densified so its whole length hovers.

    ``hover`` is one string for the segment. With ``residue_base`` the residue
    under the cursor is appended, numbered from ``residue_base`` = residue 1 (and
    "/ N aa" with ``residue_of``). ``residue_last`` caps that number at the region's
    own last residue, for a segment drawn one past it to meet its neighbour.
    ``slug`` rides as ``customdata`` so a click opens that isoform's page
    (``gene.html``).
    """
    xs = _bar_samples(x0, x1)
    of = f" / {residue_of} aa" if residue_of else ""

    def text_at(x: float) -> str:
        if residue_base is None:
            return hover
        xi = int(x) if residue_last is None else min(int(x), residue_last)
        return f"{hover}<br>{residue_word} {xi - residue_base + 1}{of}"

    trace: dict[str, Any] = {
        "type": "scatter",
        "name": name,
        "mode": "lines",
        "x": xs,
        "y": [y] * len(xs),
        "line": {"color": color, "width": 12},
        "opacity": opacity,
        "hovertext": [text_at(x) for x in xs],
        "hoverinfo": "text",
        "showlegend": False,
    }
    if slug:
        trace["customdata"] = [slug] * len(xs)
    return trace
