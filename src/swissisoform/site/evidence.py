"""Build per-gene LLM evidence-record JSON from the paired parquet.

Consumes a paired ``all_paired.parquet`` and emits one ``{gene}.json`` per gene
matching the "Per-gene evidence record" schema in
``docs/site_and_llm_plan.md``. Also exposes the V2 per-criterion config
(``CRITERIA``, ``CRITERIA_METRIC_LABELS``) and the ``slice_criterion`` slicer
that the website and LLM passes consume.

This is pure DataFrame → dict conversion: no LLM calls, no network.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from swissisoform.clinical.significance import clinsig_family, is_pathogenic
from swissisoform.config import CELL_LINES, SCORING_SIDECAR, ScoringConfig

logger = logging.getLogger(__name__)

# The thresholds this process reads. Defaults until a caller points it at a run.
#
# A threshold like p3_min_sse_plddt decides "does this element qualify", and three
# places answer that question: the scorer (writing the verdict into the parquet),
# this module (headline, modal counts, hit ranking, the qualifies_when line the LLM
# is shown) and structure_tools (the number the P model quotes). Reading it from a
# fresh ScoringConfig() here meant those three could only ever agree by accident —
# so a run scored with an override would render a card contradicting its own
# verdict, silently. SCORING_SIDECAR travels with the parquet and settles it.
#
# This module is staged into the website's deploy context
# (website/prepare_deploy.sh), which is why config.py is staged with it.
_ACTIVE_SCORING = ScoringConfig()
_WARNED_MISSING: set[str] = set()


def use_scoring_config(source: Path | str | ScoringConfig | None) -> ScoringConfig:
    """Point this process at the thresholds a particular run was scored with.

    ``source`` may be a run directory, a path to its ``scoring_config.json``, a
    ``ScoringConfig``, or None (reset to defaults). Returns what is now active.

    A run produced before the sidecar existed has none: that keeps the defaults
    and warns once for that path. It does not raise — old outputs must still
    render — but it must not be silent either, since silence is the failure mode
    this whole mechanism exists to remove.
    """
    global _ACTIVE_SCORING
    if source is None:
        _ACTIVE_SCORING = ScoringConfig()
        return _ACTIVE_SCORING
    if isinstance(source, ScoringConfig):
        _ACTIVE_SCORING = source
        return _ACTIVE_SCORING

    path = Path(source)
    if path.is_dir():
        path = path / SCORING_SIDECAR
    if not path.exists():
        key = str(path)
        if key not in _WARNED_MISSING:
            _WARNED_MISSING.add(key)
            logger.warning(
                "no %s at %s; falling back to ScoringConfig defaults. Thresholds "
                "shown may not be the ones this run was scored with.",
                SCORING_SIDECAR,
                path,
            )
        _ACTIVE_SCORING = ScoringConfig()
        return _ACTIVE_SCORING

    payload = json.loads(path.read_text(encoding="utf-8"))
    fields = {f.name for f in dataclasses.fields(ScoringConfig)}
    # Only known fields: a sidecar from a newer/older version must not crash the
    # render. JSON gives the pepquery mod tuples back as lists; nothing in the
    # site layer reads them, so that drift is left alone rather than converted.
    _ACTIVE_SCORING = ScoringConfig(
        **{k: v for k, v in (payload.get("scoring") or payload).items() if k in fields}
    )
    return _ACTIVE_SCORING


def active_scoring() -> ScoringConfig:
    """The thresholds in force for this process."""
    return _ACTIVE_SCORING


# An alternative body for :func:`slice_category`, installed by an experiment that
# wants to ground the LLM in something other than the scored criteria. Stored as a
# *callable this module never constructs*, deliberately: the alternative payloads
# need pandas, the frozen distributions and the tag registry, and this file is
# staged into the website deploy (website/prepare_deploy.sh) with only config.py
# for company — importing any of them here would break the deploy at import time.
_CATEGORY_BODY: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]] | None = None


def use_category_body(
    builder: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]] | None = None,
) -> Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]] | None:
    """Install an alternative body builder for :func:`slice_category`.

    ``None`` (the default) is today's scored-criteria body, byte for byte. The
    builder receives ``(isoform_record, category)`` and returns the dict that
    *replaces* ``{"members": [...]}`` — the identity block above it is fixed, so a
    grounding variant cannot quietly drop ``differential_region_location`` and
    confound itself with a directionality change.

    Returns the previous builder so a caller can restore it in a ``finally``.
    Process-global, like :func:`use_scoring_config` three lines up; set it once per
    run at the same lifetime scope, not per call.
    """
    global _CATEGORY_BODY
    previous, _CATEGORY_BODY = _CATEGORY_BODY, builder
    return previous


def p3_min_sse_length() -> int:
    """Minimum SSE length for P3, from the active config."""
    return _ACTIVE_SCORING.p3_min_sse_length


def p3_min_sse_plddt() -> float:
    """Minimum per-element mean pLDDT for P3, from the active config."""
    return _ACTIVE_SCORING.p3_min_sse_plddt


def label_p2_blocks(hits: Any) -> list[dict[str, Any]]:
    """P2's shared rigid blocks, each with ``refolds``: its RMSD clears the active cutoff.

    The stored hits carry no flag, so a recalibrated ``p2_rmsd_shared_min`` needs
    no rerun; the scorer, the site and the LLM record all apply it here or in the
    scorer, from the same config.
    """
    cutoff = _ACTIVE_SCORING.p2_rmsd_shared_min
    out = []
    for h in [] if hits is None else hits:
        if isinstance(h, dict):
            rmsd = h.get("rmsd")
            out.append({**h, "refolds": rmsd is not None and rmsd >= cutoff})
    return out


# Sentinel headline_col for criteria whose headline is computed, not a column.
_START_SITE_USAGE = "__start_site_usage__"
_N_CELL_LINES_DETECTED = "__n_cell_lines_detected__"
_MASSPEC_VALIDATED = "__massspec_validated__"
_CODING_SELECTION = "__coding_selection__"
_PRIMATE_SIMILARITY = "__primate_similarity__"
_MAMMALIAN_SIMILARITY = "__mammalian_similarity__"
# Composed "Unique region {x}% similar across {clade}" headlines (C1/C2):
# sentinel -> (mean_pident column over the differential region, clade word).
_SIMILARITY_HEADLINES = {
    _PRIMATE_SIMILARITY: ("isoform_conservation_frame_primate_mean_pident", "primates"),
    _MAMMALIAN_SIMILARITY: ("isoform_conservation_frame_mammalian_mean_pident", "mammals"),
}
_GNOMAD_FOLD = "__gnomad_fold__"
_DISEASE_FOLD = "__disease_fold__"
_DIVERGING_DOMAINS = "__diverging_domains__"
_SSE_HEADLINE = "__sse_headline__"
# The P3 thresholds live in the active ScoringConfig — read them through
# p3_min_sse_length() / p3_min_sse_plddt(), never by binding a value at import.
# Every consumer of "does this element qualify" must agree with the verdict, and
# a bound value cannot follow use_scoring_config().
# Fold-change variant-density headlines (M1/M2): "{noun} {fold}x more/less in
# unique region — {call}". low/high = call word for ratio <1 / >1.
_VARIANT_FOLD_HEADLINES = {
    _GNOMAD_FOLD: {
        "col": "isoform_variant_intersection_gnomad_depletion_ratio",
        "noun": "gnomAD variants",
        "low": "constrained",  # <1: fewer population variants than baseline
        "high": "tolerant",  # >1: more population variants
    },
    _DISEASE_FOLD: {
        "col": "isoform_variant_intersection_disease_enrichment_ratio",
        "noun": "Disease variants",
        "low": "depleted",  # <1: fewer disease variants
        "high": "enriched",  # >1: more disease variants
    },
}
# Composed "iso: {a} | canon: {b}" headlines: sentinel -> (isoform_col, canonical_col).
_ISO_CANON_HEADLINES = {
    "__localization_iso_canon__": (
        "isoform_localization_deeploc_prediction",
        "canonical_localization_deeploc_prediction",
    ),
    "__sorting_iso_canon__": (
        "isoform_targetp_targetp_prediction",
        "canonical_targetp_targetp_prediction",
    ),
}

_INITIATION_EFFICIENCY_SAMPLES = CELL_LINES

# A per-sample expression column: ``expr_<sample>_<metric>`` (the TIS) or
# ``canonical_expr_<sample>_<metric>`` (its transcript's canonical start).
_EXPR_COL = re.compile(
    r"^(canonical_expr_|expr_)(.+)_(raw_count|cpm|p_value|initiation_efficiency)$"
)


def expression_samples(raw: Mapping[str, Any]) -> list[str]:
    """The samples a record carries expression columns for.

    Our catalog's panel is ``CELL_LINES``, but a run can carry others (external
    Ribo-TISH evidence, e.g. Ly 2024 HeLa conditions). The panel is read from the
    column names, not their values, so a sample that never called the TIS still
    counts toward the denominator. ``CELL_LINES`` order first, then any others in
    column order; ``CELL_LINES`` when the record has none.
    """
    found: list[str] = []
    for key in raw:
        m = _EXPR_COL.match(str(key))
        if m and m.group(2) not in found:
            found.append(m.group(2))
    if not found:
        return list(CELL_LINES)
    extra = [s for s in found if s not in CELL_LINES]
    for sample in extra:
        _add_expression_labels(sample)
    return [s for s in CELL_LINES if s in found] + extra


def _panel_evidence_cols(cols: list[str], panel: list[str]) -> list[str]:
    """``cols`` with its ``CELL_LINES`` expression columns re-expanded over ``panel``.

    The D1/D2 evidence lists name the six catalog lines; a record with another
    panel gets the same metrics for its own samples, at the position the first of
    them held. Returned unchanged for the catalog panel.
    """
    if panel == list(CELL_LINES):
        return cols
    out: list[str] = []
    seen: set[tuple[str, str]] = set()
    for col in cols:
        m = _EXPR_COL.match(col)
        if m is None or m.group(2) not in CELL_LINES:
            out.append(col)
        elif (m.group(1), m.group(3)) not in seen:
            seen.add((m.group(1), m.group(3)))
            out.extend(f"{m.group(1)}{s}_{m.group(3)}" for s in panel)
    return out


def _count(value: Any) -> int | None:
    """An integer count read back from the parquet, or None when missing.

    pandas returns an int struct field as float64 (``2.0``) once any row holds a
    null in it, so a count can arrive as a whole float; it is displayed as an int.
    """
    if _is_missing(value):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _is_missing(value: Any) -> bool:
    """Return True for None, NaN, pd.NA, and empty numpy arrays."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if value is pd.NA:
        return True
    try:
        if isinstance(value, np.ndarray) and value.size == 0:
            return True
    except Exception:
        pass
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    return False


def _to_native(value: Any) -> Any:
    """Recursively cast numpy/pandas types to JSON-native Python types."""
    if _is_missing(value):
        return None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        v = float(value)
        return None if math.isnan(v) else v
    if isinstance(value, np.ndarray):
        return [_to_native(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {k: _to_native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_native(v) for v in value]
    return value


def _get(row: pd.Series, key: str) -> Any:
    """Get a column value, normalised to a JSON-native type or None."""
    if key not in row.index:
        return None
    return _to_native(row[key])


def _scalar_or_none(row: pd.Series, key: str) -> Any:
    value = _get(row, key)
    return value


# ── Clinical-significance normalisation ───────────────────────────────────
#
# ``clinsig_family`` is defined once in ``swissisoform.clinical.significance``
# (re-exported here for the LLM tool readers and the site); the hit-truncation
# sort below builds on it so every reader agrees on what "pathogenic" means.


def clinsig_rank(hit: dict[str, Any]) -> int:
    """Truncation-sort priority for one variant hit — lower surfaces first.

    Finer-grained than :func:`clinsig_family` because the sort separates a firm
    Pathogenic call from a Likely pathogenic one. Used by
    :func:`slice_criterion` to decide which hits survive the ``MAX_HITS`` cap.
    A "Conflicting classifications of pathogenicity" call is not pathogenic
    here either: it ranks with the other/unknown calls.
    """
    raw = hit.get("clinical_significance")
    family = clinsig_family(raw)
    sig = str(raw or "").lower()
    if family == "pathogenic":
        return 1 if "likely" in sig else 0
    if hit.get("effect_damaging") is True:
        return 2
    if family == "uncertain":
        return 4
    if family == "benign":
        return 5
    return 3  # other / unknown / conflicting


def _diff_space_from_orf_type(orf_type: Any) -> str | None:
    if orf_type is None:
        return None
    s = str(orf_type).strip().lower()
    if not s:
        return None
    return "canonical" if s == "truncated" else "isoform"


def _build_scoring(row: pd.Series) -> dict[str, Any]:
    """Pack the CDLMPS criteria (C+D existence, L+M+P+S functional) + reasons."""
    criteria_raw = _get(row, "isoform_scoring_criteria") or {}
    reasons_raw = _get(row, "isoform_scoring_reasons") or {}

    criteria: dict[str, dict[str, Any]] = {}
    keys = list(criteria_raw.keys()) if isinstance(criteria_raw, dict) else []
    for key in keys:
        value = criteria_raw.get(key) if isinstance(criteria_raw, dict) else None
        reason = reasons_raw.get(key) if isinstance(reasons_raw, dict) else None
        criteria[key] = {
            "value": _to_native(value),
            "reason": _to_native(reason),
        }

    return {
        "existence_score": _scalar_or_none(row, "isoform_scoring_existence_score"),
        "existence_evaluable": _scalar_or_none(row, "isoform_scoring_existence_evaluable"),
        "existence_high_confidence": _scalar_or_none(
            row, "isoform_scoring_existence_high_confidence"
        ),
        "functional_score": _scalar_or_none(row, "isoform_scoring_functional_score"),
        "functional_evaluable": _scalar_or_none(row, "isoform_scoring_functional_evaluable"),
        "functional_high_confidence": _scalar_or_none(
            row, "isoform_scoring_functional_high_confidence"
        ),
        "criteria": criteria,
    }


def _validated_unique_peptide_count(row: pd.Series) -> int | None:
    """Count massspec hits flagged unique_to_isoform AND validated."""
    hits = _get(row, "isoform_massspec_hits")
    if hits is None:
        return None
    if not isinstance(hits, list):
        return None
    return sum(
        1 for h in hits if isinstance(h, dict) and h.get("unique_to_isoform") and h.get("validated")
    )


def _build_key_metrics(row: pd.Series) -> dict[str, Any]:
    return {
        "primate_frac_intact": _scalar_or_none(
            row, "isoform_conservation_frame_primate_frac_intact"
        ),
        "mammalian_frac_intact": _scalar_or_none(
            row, "isoform_conservation_frame_mammalian_frac_intact"
        ),
        "phylop_unique": _scalar_or_none(row, "isoform_conservation_phylop_unique_region_mean"),
        "phylop_shared": _scalar_or_none(row, "isoform_conservation_phylop_shared_region_mean"),
        "phylop_at_tis": _scalar_or_none(row, "isoform_conservation_phylop_at_tis"),
        "plddt_diffregion_mean": _scalar_or_none(row, "isoform_structure_plddt_diffregion_mean"),
        "tm_score": _scalar_or_none(row, "isoform_structure_tm_score"),
        "rmsd_global": _scalar_or_none(row, "isoform_structure_rmsd_global"),
        "localization_canonical": _scalar_or_none(row, "canonical_localization_deeploc_prediction"),
        "localization_isoform": _scalar_or_none(row, "isoform_localization_deeploc_prediction"),
        "n_variants_in_unique": _scalar_or_none(
            row, "isoform_variant_intersection_n_in_unique_region"
        ),
        "n_pathogenic_in_unique": _scalar_or_none(
            row, "isoform_variant_intersection_n_pathogenic_in_unique_region"
        ),
        "n_damaging_in_unique": _scalar_or_none(row, "isoform_varianteffect_n_damaging_in_unique"),
        "mean_delta_llr_unique": _scalar_or_none(
            row, "isoform_varianteffect_mean_delta_llr_unique"
        ),
        "mean_am_pathogenicity_unique": _scalar_or_none(
            row, "isoform_varianteffect_mean_am_pathogenicity_unique"
        ),
        "validated_unique_peptides": _validated_unique_peptide_count(row),
    }


def _build_pathogenic_in_unique(row: pd.Series) -> list[dict[str, Any]]:
    """Filter variant_intersection_hits to pathogenic AND in_isoform_unique."""
    hits = _get(row, "isoform_variant_intersection_hits")
    if not isinstance(hits, list):
        return []
    out: list[dict[str, Any]] = []
    for h in hits:
        if not isinstance(h, dict):
            continue
        if not h.get("in_isoform_unique"):
            continue
        sig = h.get("clinical_significance")
        if sig is None:
            continue
        if not is_pathogenic(sig):
            continue
        out.append(
            {
                "id": h.get("variant_id"),
                "source": h.get("source"),
                "consequence": h.get("consequence"),
                "hgvsp": h.get("hgvsp"),
                "clinical_significance": h.get("clinical_significance"),
                "protein_pos": h.get("protein_pos"),
                "isoform_protein_pos": h.get("isoform_protein_pos"),
            }
        )
    return out


def _build_isoform(row: pd.Series) -> dict[str, Any]:
    orf_type = _scalar_or_none(row, "orf_type")
    diff_space = _scalar_or_none(row, "diff_space")
    if diff_space is None:
        diff_space = _diff_space_from_orf_type(orf_type)

    return {
        "tis_id": _scalar_or_none(row, "tis_id"),
        "orf_type": orf_type,
        "alt_start_codon": _scalar_or_none(row, "start_codon"),
        "isoform_length_aa": _scalar_or_none(row, "isoform_len"),
        "canonical_length_aa": _scalar_or_none(row, "canonical_len"),
        "differential_sequence": _scalar_or_none(row, "differential_sequence"),
        "diff_space": diff_space,
        "kozak_context": _scalar_or_none(row, "kozak_context"),
        "scoring": _build_scoring(row),
        "key_metrics": _build_key_metrics(row),
        "pathogenic_variants_in_unique": _build_pathogenic_in_unique(row),
        # V2: raw columns the per-criterion slicer reaches into; kept under _raw
        # so the existing per-gene JSON files surface identical user-facing keys.
        "_raw": {col: _to_native(row[col]) for col in row.index},
    }


def build_gene_record(gene_name: str, sub: pd.DataFrame) -> dict[str, Any]:
    """Build a single gene's evidence record from its TIS rows."""
    head = sub.iloc[0]
    isoforms = [_build_isoform(row) for _, row in sub.iterrows()]
    isoforms.sort(key=lambda r: (r.get("tis_id") or ""))
    return {
        "gene": {
            "name": gene_name,
            "uniprot_id": _scalar_or_none(head, "generef_uniprot_id"),
            "function": _scalar_or_none(head, "generef_function"),
            "subcellular_location": _scalar_or_none(head, "generef_subcellular_location"),
            "keywords": _scalar_or_none(head, "generef_keywords"),
        },
        "isoforms": isoforms,
    }


def _safe_gene_filename(gene_name: str) -> str:
    assert "/" not in gene_name and " " not in gene_name, (
        f"Unsafe gene name for filename: {gene_name!r}"
    )
    return f"{gene_name}.json"


def write_evidence_records(parquet_path: Path, out_dir: Path) -> dict[str, int]:
    """Write one ``{gene}.json`` evidence record per gene. Returns counts."""
    df = pd.read_parquet(parquet_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    counts = {"genes": 0, "isoforms": 0}
    for gene_name, sub in df.groupby("gene_name", sort=True):
        record = build_gene_record(str(gene_name), sub)
        out_path = out_dir / _safe_gene_filename(str(gene_name))
        out_path.write_text(
            json.dumps(record, indent=2, sort_keys=False, ensure_ascii=False),
            encoding="utf-8",
        )
        counts["genes"] += 1
        counts["isoforms"] += len(record["isoforms"])
    return counts


_VARIANTS_LONG_BASE_COLS = (
    "variant_id",
    "source",
    "chrom",
    "genomic_pos",
    "ref",
    "alt",
    "hgvsp",
    "consequence",
    "clinical_significance",
    "protein_pos",
    "isoform_protein_pos",
    "in_isoform_unique",
    "in_isoform_shared",
    "allele_frequency",
    "aa_ref",
    "aa_alt",
    "isoform_aa_ref",
    "isoform_aa_alt",
    "isoform_consequence",
    # At codon 0 the consequence turns on codon membership, not the amino acid,
    # so the codons are the evidence for a start_lost call.
    "codon_ref",
    "codon_alt",
    "isoform_codon_ref",
    "isoform_codon_alt",
)

# Pulled from the per-hit ``metadata`` sub-dict. ``clinvar_title`` reads
# ``metadata.title`` — renamed so the column is self-describing.
_VARIANTS_LONG_METADATA_COLS = (
    ("hgvsc", "hgvsc"),
    ("rs_id", "rs_id"),
    ("cosmic_sample_count", "cosmic_sample_count"),
    ("clinvar_title", "title"),
)

# Pulled from the matching ``isoform_varianteffect_hits`` entry. The five below
# effect_damaging are what make it readable rather than a bare boolean: plm_status
# explains a null delta_llr (not_missense vs aa_ref_mismatch, otherwise
# indistinguishable from a failure), plm_frame says which protein it was scored
# against, effect_lof separates a frameshift/stop from a damaging missense call,
# and effect_tolerated_in_gnomad distinguishes "predicted benign" from "predicted
# damaging but common in healthy humans", which the AF gate turns to False.
_VARIANTS_LONG_EFFECT_COLS = (
    "am_class",
    "am_pathogenicity",
    "plm_delta_llr",
    "plm_llr_wt",
    "plm_llr_alt",
    "effect_damaging",
    "effect_lof",
    "effect_consequence",
    "effect_tolerated_in_gnomad",
    "plm_frame",
    "plm_status",
)


def write_variants_long(parquet_path: Path, out_path: Path) -> int:
    """Flatten ``isoform_variant_intersection_hits`` + ``isoform_varianteffect_hits``.

    Emits one row per ``(tis_id, variant_id)`` pair. Effect columns are joined
    on ``variant_id`` within each isoform; variants without an effect entry
    have null effect columns. Returns the number of rows written.

    Effect rows with no matching intersection hit are dropped — the table is keyed
    by intersection hits, not by effects.
    """
    df = pd.read_parquet(
        parquet_path,
        columns=[
            "tis_id",
            "gene_name",
            "isoform_variant_intersection_hits",
            "isoform_varianteffect_hits",
        ],
    )

    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        hits = _get(row, "isoform_variant_intersection_hits") or []
        effects = _get(row, "isoform_varianteffect_hits") or []
        if not isinstance(hits, list) or not hits:
            continue
        eff_by_id = {
            e.get("variant_id"): e
            for e in effects
            if isinstance(e, dict) and e.get("variant_id") is not None
        }
        for hit in hits:
            if not isinstance(hit, dict):
                continue
            record: dict[str, Any] = {
                "tis_id": _to_native(row["tis_id"]),
                "gene_name": _to_native(row["gene_name"]),
            }
            for c in _VARIANTS_LONG_BASE_COLS:
                record[c] = _to_native(hit.get(c))
            meta = hit.get("metadata")
            if not isinstance(meta, dict):
                meta = {}
            for out_col, meta_key in _VARIANTS_LONG_METADATA_COLS:
                record[out_col] = _to_native(meta.get(meta_key))
            eff = eff_by_id.get(hit.get("variant_id")) or {}
            for c in _VARIANTS_LONG_EFFECT_COLS:
                record[c] = _to_native(eff.get(c))
            rows.append(record)

    out_df = pd.DataFrame(rows)
    # Nullable boolean, so a hit with no effect record stays NA rather than
    # becoming False — "not scored" and "scored not damaging" are different.
    for col in ("effect_damaging", "effect_lof", "effect_tolerated_in_gnomad"):
        if col in out_df.columns:
            out_df[col] = out_df[col].astype("boolean")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, index=False)
    return len(rows)


def summarise(out_dir: Path) -> None:
    """Print a 5-line spot-check summary."""
    files = sorted(out_dir.glob("*.json"))
    total_genes = len(files)
    total_isoforms = 0
    field_present = 0
    field_total = 0
    best = (-1, None, None)
    worst = (10**9, None, None)
    spec_fields = (
        "primate_frac_intact",
        "phylop_unique",
        "phylop_shared",
        "plddt_diffregion_mean",
        "tm_score",
        "rmsd_global",
        "localization_canonical",
        "localization_isoform",
        "n_variants_in_unique",
        "n_pathogenic_in_unique",
        "n_damaging_in_unique",
        "validated_unique_peptides",
    )
    for fp in files:
        rec = json.loads(fp.read_text(encoding="utf-8"))
        for iso in rec.get("isoforms", []):
            total_isoforms += 1
            km = iso.get("key_metrics") or {}
            for f in spec_fields:
                field_total += 1
                if km.get(f) is not None:
                    field_present += 1
            scoring = iso.get("scoring") or {}
            e_score = scoring.get("existence_score")
            f_score = scoring.get("functional_score")
            total = (e_score or 0) + (f_score or 0)
            if total > best[0]:
                best = (total, rec["gene"]["name"], iso.get("tis_id"))
            if total < worst[0]:
                worst = (total, rec["gene"]["name"], iso.get("tis_id"))
    pct = (100.0 * field_present / field_total) if field_total else 0.0
    print(f"genes: {total_genes}")
    print(f"isoforms (TIS): {total_isoforms}")
    print(f"key_metrics field-fill: {field_present}/{field_total} ({pct:.1f}%)")
    print(f"biggest score (E+F): {best[0]} → {best[1]} / {best[2]}")
    print(f"smallest score (E+F): {worst[0]} → {worst[1]} / {worst[2]}")


# ──────────────────────────────────────────────────────────────────────────
# V2 per-criterion config. Each entry drives
# (a) the slicer (what raw cols to pull) and (b) the UI tile (label, headline).
# Verified against the real cheeseman_13gene parquet column schema.
# ──────────────────────────────────────────────────────────────────────────

CRITERIA: dict[str, dict[str, Any]] = {
    "C1_primate_conservation": {
        "axis": "E",
        "label": "Primate conservation",
        "short_label": "Primates",
        "evidence_cols": [
            "isoform_conservation_frame_primate_mean_pident",
            "isoform_conservation_frame_primate_frac_intact",
            "isoform_conservation_frame_primate_start_codon_conserved",
            "isoform_conservation_frame_primate_n_species_aligned",
            "isoform_conservation_frame_primate_n_species_intact_frame",
            "isoform_conservation_frame_primate_deepest_species",
            "isoform_conservation_frame_primate_max_depth",
            "isoform_conservation_frame_primate_shared_mean_pident",
            "isoform_conservation_frame_primate_shared_n_species_aligned",
        ],
        "headline_col": _PRIMATE_SIMILARITY,
        "interpretation_hint": (
            "Is the alternative reading frame conserved across primates? Score on "
            "mean_pident (mean amino-acid % identity to primate orthologs); "
            "frac_intact and start_codon_conserved are context. For a within-gene "
            "baseline compare mean_pident to shared_mean_pident ONLY — like for "
            "like. frac_intact is the fraction of species whose reading frame "
            "survives intact across the WHOLE queried span, so it is confounded by "
            "span length (a short unique region reads high, a long shared region "
            "reads low for that reason alone). Never compare frac_intact between "
            "regions of different length, and never read such a gap as a "
            "conservation difference."
        ),
    },
    "C2_mammalian_conservation": {
        "axis": "E",
        "label": "Mammalian conservation",
        "short_label": "Mammals",
        "evidence_cols": [
            "isoform_conservation_frame_mammalian_mean_pident",
            "isoform_conservation_frame_mammalian_frac_intact",
            "isoform_conservation_frame_mammalian_start_codon_conserved",
            "isoform_conservation_frame_mammalian_n_species_aligned",
            "isoform_conservation_frame_mammalian_n_species_intact_frame",
            "isoform_conservation_frame_mammalian_deepest_species",
            "isoform_conservation_frame_mammalian_max_depth",
            "isoform_conservation_frame_mammalian_shared_mean_pident",
            "isoform_conservation_frame_mammalian_shared_n_species_aligned",
        ],
        "headline_col": _MAMMALIAN_SIMILARITY,
        "interpretation_hint": (
            "Is the alternative reading frame conserved deeper in mammals? Score on "
            "mean_pident (mean amino-acid % identity to mammalian orthologs); "
            "frac_intact is context. For a within-gene baseline compare mean_pident "
            "to shared_mean_pident ONLY — like for like. frac_intact is the "
            "fraction of species whose reading frame survives intact across the "
            "WHOLE queried span, so it is confounded by span length (a short unique "
            "region reads high, a long canonical ORF reads low for that reason "
            "alone). Never compare frac_intact between regions of different length, "
            "and never read such a gap as a conservation difference."
        ),
    },
    "C3_phylop_coding_selection": {
        "axis": "E",
        "label": "Coding Selection",
        "short_label": "PhyloP",
        "evidence_cols": [
            "isoform_conservation_phylop_unique_region_mean",
            "isoform_conservation_phylop_shared_region_mean",
            "isoform_conservation_phylop_enrichment",
            "isoform_conservation_phylop_at_tis",
            "isoform_conservation_phylop_kozak_mean",
            "isoform_conservation_phastcons_unique_region_mean",
            "isoform_conservation_phastcons_shared_region_mean",
            "isoform_conservation_phastcons_at_tis",
            "isoform_conservation_phastcons_kozak_mean",
        ],
        "headline_col": _CODING_SELECTION,
        "interpretation_hint": (
            "Does the unique coding region show purifying selection by phyloP? The "
            "score is SIGNED, not a magnitude: phyloP measures deviation from "
            "neutral evolution, so positive = conserved, ~0 = neutral, and NEGATIVE "
            "= accelerated. A negative mean is the opposite of constraint and can "
            "never pass — never read a large negative as strong conservation. "
            "The criterion needs the unique-region mean at or above the configured "
            "threshold (2.0), which is deliberately stricter than the ±1.0 band the "
            "headline uses to label selection descriptively: a mean between 1 and 2 "
            "is correctly called purifying on the tile AND correctly scores False "
            "here — below the bar, not a contradiction to explain away. The shared "
            "region and enrichment ratio are context only, not the basis for the call."
        ),
    },
    "D1_multi_cell_line": {
        "axis": "E",
        "label": "Expression Breadth",
        "short_label": "Cell lines",
        "evidence_cols": [
            f"expr_{line}_{metric}"
            for line in CELL_LINES
            for metric in ("initiation_efficiency", "p_value", "cpm")
        ],
        "headline_col": _N_CELL_LINES_DETECTED,  # computed: # cell lines detected
        "interpretation_hint": (
            "Is the TIS reproducibly detected across multiple cell lines? Count "
            "samples with significant p-values."
        ),
    },
    "D2_initiation_efficiency": {
        "axis": "E",
        "label": "Start-Site Usage",
        "short_label": "Init. eff.",
        "evidence_cols": [
            *(f"expr_{line}_initiation_efficiency" for line in CELL_LINES),
            *(f"canonical_expr_{line}_initiation_efficiency" for line in CELL_LINES),
            "ribo_pvalue",
            "tis_pvalue",
            "fisher_qvalue",
        ],
        # Computed headline: the alt/canonical initiation-efficiency RATIO at the
        # cell line with the highest alt efficiency among those carrying a canonical
        # twin; the bare maximum is only the fallback when no line has one. See the
        # ``_START_SITE_USAGE`` branch in ``slice_criterion``.
        "headline_col": _START_SITE_USAGE,
        "interpretation_hint": (
            "How efficiently is this TIS initiated? Each per-cell-line value is the "
            "TIS read counts / gene RNA-seq counts ratio. The headline is NOT one of "
            "those values: it is the alt/canonical RATIO at the cell line with the "
            "highest alt efficiency that also has a canonical twin, so '0.43x vs "
            "canonical' means this start is used less than half as much as the "
            "canonical one — a fold-change, not an efficiency. Only when no cell line "
            "has a canonical twin does the headline fall back to the bare maximum, "
            "labelled 'Max Initiation Efficiency'. Compare the per-cell-line values to "
            "their canonical_ twins for the within-gene baseline."
        ),
    },
    "D3_mass_spec": {
        "axis": "E",
        "label": "Peptide Evidence",
        "short_label": "MS",
        "evidence_cols": [
            "isoform_massspec_summary",
            "cmp_massspec_n_hits_in_diff_region",
        ],
        "evidence_hits_col": "cmp_massspec_hits_in_diff_region",
        "headline_col": _MASSPEC_VALIDATED,
        "interpretation_hint": (
            "Did PepQuery2 match public MS spectra to a peptide that only the isoform "
            "can produce? 'Unique to isoform' is a SET DIFFERENCE over tryptic "
            "peptides — in the isoform's digest, absent from the canonical's — not a "
            "coordinate test against the differential region, so do not claim such a "
            "peptide sits inside that region. On a TRUNCATION the two come apart by "
            "construction: the differential region is the LOST canonical N-terminus, "
            "which the isoform cannot produce a peptide from at all, so the "
            "diff-region hit list is empty while the diagnostic peptide — the novel "
            "junction created by the new start — sits in SHARED-region coordinates. "
            "A validated peptide is positive evidence the isoform exists; its absence "
            "is weak evidence against, since detection depends on the spectra "
            "searched."
        ),
    },
    "P1_structured_extension": {
        "axis": "F",
        "label": "Fold Confidence",
        "short_label": "Folding",
        "evidence_cols": [
            "isoform_structure_status",
            "isoform_structure_plddt_canonical_mean",
            "isoform_structure_plddt_isoform_mean",
            "isoform_structure_plddt_diffregion_mean",
            "isoform_structure_plddt_diffregion_std",
            "isoform_structure_plddt_delta_shared",
            "isoform_structure_ptm_isoform",
            "isoform_structure_ptm_canonical",
            "isoform_structure_pae_diff_vs_diff",
            "isoform_structure_pae_body_vs_body",
            "isoform_structure_pae_diff_vs_body",
            "isoform_structure_pae_status",
            "isoform_structure_extension_contacts",
        ],
        "headline_col": "isoform_structure_plddt_diffregion_mean",
        "interpretation_hint": (
            "Does the unique region fold confidently (ESMFold2 pLDDT)? Higher "
            "diffregion_mean means more structured. Folding only — the biophysical "
            "distinctness signal (GRAVY / fraction_charged / disorder) is scored "
            "separately under S2, so do not weigh it here. "
            "This member also carries the model-confidence metrics for the whole "
            "prediction — global pTM (ptm_isoform / ptm_canonical), pae_status, and the "
            "PAE block means where this record carries them (the tool loop omits them "
            "in favour of querying pae_block directly). Low "
            "pTM / high PAE means the predicted fold and the relative placement of "
            "regions are unreliable, which is the qualifier the Core Fold Perturbation "
            "(shared-region RMSD) member in this same category must be read against."
        ),
    },
    "L1_localization_change": {
        "axis": "F",
        "label": "Compartment",
        "short_label": "Localization",
        "evidence_cols": [
            "cmp_localization_deeploc_prediction_changed",
            "cmp_localization_deeploc_prediction_canonical",
            "cmp_localization_deeploc_prediction_isoform",
            "canonical_localization_deeploc_prediction",
            "isoform_localization_deeploc_prediction",
            "cmp_localization_deeploc_signals_changed",
            "cmp_localization_deeploc_signals_canonical",
            "cmp_localization_deeploc_signals_isoform",
            "cmp_localization_deeploc_membrane_changed",
            "cmp_localization_deeploc_membrane_canonical",
            "cmp_localization_deeploc_membrane_isoform",
            "canonical_localization_deeploc_signals",
            "isoform_localization_deeploc_signals",
            "canonical_localization_deeploc_membrane",
            "isoform_localization_deeploc_membrane",
            # Top-class confidence + per-compartment probability vector — lets a
            # confident call be told from a borderline one, and confidence
            # SHIFTS register even when the argmax label doesn't flip.
            "isoform_localization_deeploc_top_prob",
            "canonical_localization_deeploc_top_prob",
            "isoform_localization_deeploc_prob_cytoplasm",
            "isoform_localization_deeploc_prob_nucleus",
            "isoform_localization_deeploc_prob_extracellular",
            "isoform_localization_deeploc_prob_cell_membrane",
            "isoform_localization_deeploc_prob_mitochondrion",
            "isoform_localization_deeploc_prob_endoplasmic_reticulum",
            "isoform_localization_deeploc_prob_golgi_apparatus",
            "isoform_localization_deeploc_prob_lysosome_vacuole",
            "isoform_localization_deeploc_prob_peroxisome",
            "canonical_localization_deeploc_prob_cytoplasm",
            "canonical_localization_deeploc_prob_nucleus",
            "canonical_localization_deeploc_prob_extracellular",
            "canonical_localization_deeploc_prob_cell_membrane",
            "canonical_localization_deeploc_prob_mitochondrion",
            "canonical_localization_deeploc_prob_endoplasmic_reticulum",
            "canonical_localization_deeploc_prob_golgi_apparatus",
            "canonical_localization_deeploc_prob_lysosome_vacuole",
            "canonical_localization_deeploc_prob_peroxisome",
        ],
        "headline_col": "__localization_iso_canon__",
        "interpretation_hint": (
            "Do the isoform's localization features change vs canonical "
            "(DeepLoc prediction / sorting signals / membrane association)?"
        ),
    },
    "S1_domain_change": {
        "axis": "F",
        "label": "Domain change",
        "short_label": "Domains",
        "evidence_cols": [
            "isoform_interproscan_summary",
            "cmp_interproscan_n_hits_in_diff_region",
        ],
        "evidence_hits_col": "cmp_interproscan_hits_in_diff_region",
        "hits_note": (
            "Every InterProScan hit OVERLAPPING the differential region, on the pane "
            "named by cmp_interproscan_hits_source_pane (the canonical for a truncation, "
            "since the lost region exists only there). This is the broader set, NOT the "
            "one S1 scores — see the interpretation_hint for the three conditions a hit "
            "must meet to be counted."
        ),
        "headline_col": _DIVERGING_DOMAINS,
        "interpretation_hint": (
            "Is a real functional domain GAINED or LOST in the differential region? "
            "Symmetric by direction: on an extension, a domain starting in the added "
            "segment and absent from the canonical is a GAIN; on a truncation, one "
            "starting in the removed segment and absent from the isoform is a LOSS. "
            "The scored count requires all three conditions together — a REAL InterPro "
            "domain (genuine interpro_id, excluding disorder/structural-prediction "
            "databases), STARTING inside the region, and ABSENT from the other form's "
            "domain set. Overlapping the region is not enough, and neither is a domain "
            "present in both forms at shifted coordinates: a truncation renumbers every "
            "downstream domain without changing it. So the hits list is routinely "
            "non-empty while the criterion is False — that is the expected reading of a "
            "boundary-spanning or merely repositioned domain, not a contradiction to "
            "explain away."
        ),
    },
    "L2_targeting_change": {
        "axis": "F",
        "label": "Sorting Signals",
        "short_label": "Targeting",
        "evidence_cols": [
            "cmp_signalp_signalp_prediction_changed",
            "cmp_signalp_signalp_prediction_canonical",
            "cmp_signalp_signalp_prediction_isoform",
            "cmp_signalp_signalp_probability_delta",
            "cmp_signalp_signalp_cleavage_site_changed",
            "cmp_signalp_signalp_cleavage_site_canonical",
            "cmp_signalp_signalp_cleavage_site_isoform",
            "cmp_targetp_targetp_prediction_changed",
            "cmp_targetp_targetp_prediction_canonical",
            "cmp_targetp_targetp_prediction_isoform",
            "cmp_targetp_targetp_probability_delta",
            "cmp_targetp_targetp_sp_prob_delta",
            "cmp_targetp_targetp_mtp_prob_delta",
            "cmp_targetp_targetp_cleavage_site_changed",
            "canonical_signalp_signalp_prediction",
            "isoform_signalp_signalp_prediction",
            "canonical_targetp_targetp_prediction",
            "isoform_targetp_targetp_prediction",
        ],
        "headline_col": "__sorting_iso_canon__",
        "interpretation_hint": (
            "Do N-terminal sorting signals differ between canonical and isoform — a "
            "secretory signal peptide (SignalP) or a mitochondrial/chloroplast "
            "transit peptide (TargetP)?"
        ),
    },
    "M1_pathogenic_variant_enrichment": {
        "axis": "F",
        "label": "Germline Variants",
        "short_label": "Germline",
        "evidence_cols": [
            "isoform_variant_intersection_gnomad_depletion_ratio",
            "isoform_variant_intersection_n_gnomad_in_unique_region",
            "isoform_variant_intersection_n_gnomad_in_shared_region",
            "isoform_variant_intersection_unique_region_nt",
            "isoform_variant_intersection_shared_region_nt",
            "isoform_plm_vep_constraint_delta",
            "isoform_plm_vep_mean_llr_unique_region",
            "isoform_plm_vep_mean_llr_shared_region",
            "isoform_plm_vep_n_constrained_positions_unique",
            "isoform_plm_vep_n_constrained_positions_shared",
            "isoform_plm_vep_status",
        ],
        "evidence_hits_col": "isoform_variant_intersection_hits",
        "headline_col": _GNOMAD_FOLD,
        "interpretation_hint": (
            "Is the unique region under germline constraint? Two independent "
            "signals: (1) gnomad_depletion_ratio < 1 means germline variation "
            "AVOIDS the unique region (density-normalized vs shared core); "
            "(2) ESM-C constraint_delta POSITIVE means the model predicts the "
            "unique region's residues better than the shared core, i.e. finds "
            "them more conserved (it is mean logP(wt) unique minus shared; higher "
            "logP(wt) = better predicted = more conserved). Despite their names, "
            "mean_llr_unique_region / mean_llr_shared_region are those two mean "
            "logP(wt) values, NOT substitution ΔLLRs: unlike plm_delta_llr in the "
            "variant tools, where more negative means more disruptive, a higher "
            "(less negative) mean_llr means more conserved. This measures "
            "tolerance/constraint, not damaging-variant burden. "
            "The two are either-or evidence with OPPOSITE directionality (gnomAD "
            "low = constrained, ESM-C delta high = constrained); either alone "
            "suffices, so they need not agree. "
            "SCORED ONLY ON TRUNCATIONS, where the region is canonical coding "
            "sequence. On an EXTENSION the unique region was 5'UTR/intron and was "
            "never coding, and on a separate ORF there is no shared region at all: "
            "both inputs then contrast quantities that are not comparable, so the "
            "criterion reports NOT EVALUABLE rather than a verdict. The raw values "
            "are still shown; do not read them, or their disagreement, as evidence "
            "about protein constraint there."
        ),
    },
    "M2_clinical_variant_overlap": {
        "axis": "F",
        "label": "Clinical Variants",
        "short_label": "Disease",
        "evidence_cols": [
            "isoform_variant_intersection_disease_enrichment_ratio",
            "isoform_variant_intersection_n_disease_in_unique_region",
            "isoform_variant_intersection_n_disease_in_shared_region",
            "isoform_variant_intersection_n_pathogenic_in_unique_region",
            "isoform_variant_intersection_n_pathogenic_in_shared_region",
            "isoform_variant_intersection_unique_region_nt",
            "isoform_variant_intersection_shared_region_nt",
            "isoform_variant_intersection_n_total",
            "isoform_variant_intersection_n_dropped_outside_coding",
        ],
        "evidence_hits_col": "isoform_variant_intersection_hits",
        "headline_col": _DISEASE_FOLD,
        "interpretation_hint": (
            "Do disease variants (ClinVar + COSMIC) CONCENTRATE in the isoform's "
            "unique coding region? disease_enrichment_ratio > 1 means the unique "
            "region carries a higher disease-variant density than the shared core; "
            "the raw unique/shared disease and pathogenic counts are context."
        ),
    },
    "P3_secondary_structure": {
        "axis": "F",
        "label": "Secondary Structure",
        "short_label": "SSE",
        "evidence_cols": [
            "isoform_structure_sse_status",
            "isoform_structure_plddt_diffregion_mean",
            "isoform_structure_ptm_isoform",
            "isoform_structure_ptm_canonical",
        ],
        # The whole-protein scan, each element region-tagged and at its TRUE
        # length. The window-clipped list this used to point at measured only
        # the portion inside the differential region, so a boundary-crossing
        # element reached the model short — or, when the clipped portion fell
        # below the per-type emission floor, not at all.
        "evidence_hits_col": "isoform_structure_sse_all_elements",
        "headline_col": _SSE_HEADLINE,
        # The gain/loss asymmetry and the residue space are stated as data by
        # _shape_p3_hits, so the hint only carries what the payload cannot.
        "interpretation_hint": (
            "Does the differential region contain actual secondary structure — a "
            "helix or strand — as opposed to coil? Assigned from predicted "
            "coordinates (P-SEA), so BOTH length and confidence are required: a "
            "geometrically clean helix through a disordered stretch is geometry "
            "fitted to a guess, not a finding. "
            "It says nothing about whether the element is INTEGRATED with the rest "
            "of the fold — read the contact and PAE evidence in this category for "
            "that, never infer it from an element's presence. pLDDT is not a proxy "
            "for secondary structure; the highest-confidence stretch of a region is "
            "frequently coil."
        ),
    },
    "P2_shared_structural_change": {
        "axis": "F",
        "label": "Core Fold Perturbation",
        "short_label": "Shared RMSD",
        "evidence_cols": [
            "isoform_structure_rmsd_shared_block",
            "isoform_structure_shared_n_blocks",
            "isoform_structure_shared_block_len",
            "isoform_structure_shared_block_frac",
            "isoform_structure_shared_block_frac_isoform",
            "isoform_structure_shared_block_frac_canonical",
            "isoform_structure_rmsd_shared_block_status",
            "isoform_structure_rmsd_shared",
            "isoform_structure_tm_score_shared",
            "isoform_structure_shared_region_len",
            "isoform_structure_rmsd_shared_status",
            "isoform_structure_plddt_shared_mean_isoform",
            "isoform_structure_plddt_shared_mean_canonical",
            "isoform_structure_rmsd_global",
            "isoform_structure_tm_score",
            "isoform_structure_ptm_isoform",
            "isoform_structure_ptm_canonical",
            "isoform_structure_pae_body_vs_body",
            "isoform_structure_pae_diff_vs_body",
            "isoform_structure_pae_status",
        ],
        # One row per compared block (isoform and canonical ranges, size, RMSD),
        # labelled ``refolds`` against the active cutoff by label_p2_blocks.
        "evidence_hits_col": "isoform_structure_shared_block_hits",
        "headline_col": "isoform_structure_rmsd_shared_block",
        "interpretation_hint": (
            "Does the retained (shared) region fold differently in the isoform vs "
            "the canonical protein? The shared region is identical in sequence. Each "
            "fold is first split, on its own, into rigid blocks: residues with "
            "pLDDT ≥ 0.70 grouped by low PAE, so a block is a set of residues whose "
            "relative placement the model is confident about. Each block both folds "
            "share is Kabsch-superposed on its own, and rmsd_shared_block is the "
            "largest of those per-block RMSDs; the hits list each block, and "
            "refolds=true marks those at or above the cutoff, so name the blocks "
            "that refold rather than the protein as a whole. A high value therefore means a "
            "confidently predicted domain changed shape, not that two domains sit at "
            "a different angle: an arrangement the model is unsure of in either fold "
            "is never compared. shared_n_blocks and shared_block_frac say how much of "
            "the shared region was compared. shared_block_frac_isoform and "
            "shared_block_frac_canonical give each fold's own fraction in a block; a "
            "large gap between them means part of the region is confident in one fold "
            "only, which can itself reflect a change but is not scored by P2. "
            "rmsd_shared is the older single fit over the whole shared region and "
            "mostly reflects domain placement; read it only as context. Always cite "
            "pTM (ptm_isoform / ptm_canonical) alongside any RMSD claim, and never "
            "say the isoform 'remodels' the core on a value that was not scored. "
            "Only scored when both folds have PAE and the compared blocks cover at "
            "least half the shared region (otherwise not evaluable); uORF/altORF isoforms have "
            "no shared region and are not evaluable."
        ),
    },
    # S2/S3 are first-class scored criteria whose evidence is nested (a biophysics
    # property table / SAE feature records) rather than flat columns, so they carry
    # no ``evidence_cols``/``headline_col`` and instead delegate to an
    # ``evidence_builder`` hook (attached after the builders are defined, below).
    # ``omit_if_empty`` reproduces the old descriptive behaviour: when the builder
    # has no data the member is dropped from the category display.
    "S2_biophysics": {
        "axis": "F",
        "label": "Biophysics",
        "short_label": "Biophysics",
        "evidence_cols": [],
        "headline_col": None,
        "omit_if_empty": True,
        "interpretation_hint": (
            "S2 — whole-protein biophysical shift, isoform vs canonical. The scored "
            "value keys off the gravy/fraction_charged/disorder whole-protein deltas "
            "(|isoform − canonical| ≥ cutoff, any one firing → shifted). The "
            "unique/shared/ratio columns are extra region-vs-core context; the scored "
            "call itself is the whole-protein delta."
        ),
    },
    "S3_sae": {
        "axis": "F",
        "label": "SAE features",
        "short_label": "SAE",
        "evidence_cols": [],
        "headline_col": None,
        "omit_if_empty": True,
        "interpretation_hint": (
            "S3 — sparse-autoencoder (ESM-C) interpretability features that differ "
            "between the isoform and canonical protein. The scored value is a "
            "MAGNITUDE check: True when the strongest shared-feature activation "
            "shift, max(|top_gained_delta_max|, |top_lost_delta_max|), meets the "
            "threshold; False when a differential exists but nothing shifted that "
            "strongly. The gained/lost counts are context only — two proteins of "
            "different length always differ in hundreds of features, so their "
            "presence says nothing about magnitude. "
            "Feature labels are auto-generated and provisional, not curated "
            "annotation: many carry no content (hollow labels are withheld, leaving "
            "the feature identified by "
            "index alone), and many others merely describe the feature's own "
            "activation pattern or restate sequence composition already scored by "
            "the whole-protein biophysical shift in this same category. Do NOT name, "
            "quote or interpret a feature label in the reasoning, and do not let a "
            "label move the read — cite the activation-shift magnitude, not the "
            "labels and not the counts."
        ),
    },
}


# ──────────────────────────────────────────────────────────────────────────
# CDLMPS evidence categories — the single source of truth for how the scored
# criteria group into the six category boxes shown on the site. The LLM
# interpretation runs one read per category (see ``slice_category`` + the
# ``category`` pass in ``llm.py``); the website derives its ``CARD_GROUPS`` from
# this list so UI and LLM never drift.
#
# ``members`` are all keys in ``CRITERIA`` — every member (including S2 biophysics
# and S3 SAE) is a first-class scored criterion sliced through ``slice_criterion``.
# All 16 criteria — including P2 and P3 — are covered exactly once; there is no
# LLM-excluded criterion.
CATEGORIES: list[dict[str, Any]] = [
    {
        "letter": "C",
        "name": "Conservation",
        "members": [
            "C1_primate_conservation",
            "C2_mammalian_conservation",
            "C3_phylop_coding_selection",
        ],
    },
    {
        "letter": "D",
        "name": "Detection",
        "members": [
            "D1_multi_cell_line",
            "D2_initiation_efficiency",
            "D3_mass_spec",
        ],
    },
    {
        "letter": "L",
        "name": "Localization",
        "members": ["L1_localization_change", "L2_targeting_change"],
    },
    {
        "letter": "M",
        "name": "Mutation Landscape",
        "members": ["M1_pathogenic_variant_enrichment", "M2_clinical_variant_overlap"],
    },
    {
        "letter": "P",
        "name": "Predicted Structure",
        "members": [
            "P1_structured_extension",
            "P2_shared_structural_change",
            "P3_secondary_structure",
        ],
    },
    {
        "letter": "S",
        "name": "Structural Characteristics",
        "members": ["S1_domain_change", "S2_biophysics", "S3_sae"],
    },
]

# Biophysical properties fed into the biophysics evidence builder — (label, key)
# over the ``cmp_biophysics_<key>_{unique,shared,ratio}`` differential columns.
_BIOPHYSICS_FEATURES: list[tuple[str, str]] = [
    ("Isoelectric point (pI)", "pI"),
    ("Hydropathy (GRAVY)", "gravy"),
    ("Fraction charged", "fraction_charged"),
    ("Disorder fraction", "disorder"),
    ("Disorder-promoting", "fraction_disorder_promoting"),
    ("Low-complexity fraction", "fraction_lcr"),
    ("Prion-like fraction", "prionlike_fraction"),
    ("LLPS score", "llps_score"),
    ("π–π propensity", "pipi_propensity"),
    ("Aromaticity", "aromaticity"),
    ("Instability index", "instability_index"),
    ("Shannon entropy", "shannon_entropy"),
    ("Normalized complexity", "normalized_complexity"),
]


# ──────────────────────────────────────────────────────────────────────────
# Human-readable metric labels + formatters for the expanded evidence tile.
# Keys are raw parquet column names; values describe how to render them.
# ──────────────────────────────────────────────────────────────────────────

CRITERIA_METRIC_LABELS: dict[str, dict[str, str]] = {
    # C1/C2 — conservation_frame primate + mammalian
    "isoform_conservation_frame_primate_frac_intact": {
        "label": "Fraction of primates with intact ORF",
        "format": "percent",
    },
    "isoform_conservation_frame_primate_start_codon_conserved": {
        "label": "Primates with conserved start codon",
        "format": "percent",
    },
    "isoform_conservation_frame_primate_n_species_aligned": {
        "label": "Primate species aligned",
        "format": "int",
    },
    "isoform_conservation_frame_primate_n_species_intact_frame": {
        "label": "Primate species with intact frame",
        "format": "int",
    },
    "isoform_conservation_frame_primate_mean_pident": {
        "label": "Mean % identity to primate orthologs",
        "format": "percent",
    },
    "isoform_conservation_frame_primate_deepest_species": {
        "label": "Deepest primate with intact frame",
        "format": "str",
    },
    "isoform_conservation_frame_primate_max_depth": {
        "label": "Max evolutionary depth (primates)",
        "format": "int",
    },
    "isoform_conservation_frame_mammalian_frac_intact": {
        "label": "Fraction of mammals with intact ORF",
        "format": "percent",
    },
    "isoform_conservation_frame_mammalian_start_codon_conserved": {
        "label": "Mammals with conserved start codon",
        "format": "percent",
    },
    "isoform_conservation_frame_mammalian_n_species_aligned": {
        "label": "Mammalian species aligned",
        "format": "int",
    },
    "isoform_conservation_frame_mammalian_n_species_intact_frame": {
        "label": "Mammalian species with intact frame",
        "format": "int",
    },
    "isoform_conservation_frame_mammalian_mean_pident": {
        "label": "Mean % identity to mammalian orthologs",
        "format": "percent",
    },
    "isoform_conservation_frame_mammalian_deepest_species": {
        "label": "Deepest mammal with intact frame",
        "format": "str",
    },
    "isoform_conservation_frame_mammalian_max_depth": {
        "label": "Max evolutionary depth (mammals)",
        "format": "int",
    },
    # C1/C2 — shared-region (within-gene baseline) twins
    "isoform_conservation_frame_primate_shared_mean_pident": {
        "label": "Shared-region mean % identity to primate orthologs",
        "format": "percent",
    },
    "isoform_conservation_frame_primate_shared_frac_intact": {
        "label": "Shared-region fraction of primates with intact ORF",
        "format": "percent",
    },
    "isoform_conservation_frame_primate_shared_n_species_aligned": {
        "label": "Shared-region primate species aligned",
        "format": "int",
    },
    "isoform_conservation_frame_mammalian_shared_mean_pident": {
        "label": "Shared-region mean % identity to mammalian orthologs",
        "format": "percent",
    },
    "isoform_conservation_frame_mammalian_shared_frac_intact": {
        "label": "Shared-region fraction of mammals with intact ORF",
        "format": "percent",
    },
    "isoform_conservation_frame_mammalian_shared_n_species_aligned": {
        "label": "Shared-region mammalian species aligned",
        "format": "int",
    },
    # C3 — phyloP / phastCons
    "isoform_conservation_phylop_at_tis": {
        "label": "PhyloP score at TIS",
        "format": "float3",
    },
    "isoform_conservation_phylop_unique_region_mean": {
        "label": "PhyloP mean over unique region",
        "format": "float3",
    },
    "isoform_conservation_phylop_shared_region_mean": {
        "label": "PhyloP mean over shared region",
        "format": "float3",
    },
    "isoform_conservation_phylop_enrichment": {
        "label": "PhyloP enrichment (unique vs shared)",
        "format": "float3",
    },
    "isoform_conservation_phylop_kozak_mean": {
        "label": "PhyloP mean over Kozak window",
        "format": "float3",
    },
    "isoform_conservation_phastcons_unique_region_mean": {
        "label": "phastCons mean over unique region",
        "format": "float3",
    },
    "isoform_conservation_phastcons_shared_region_mean": {
        "label": "phastCons mean over shared region",
        "format": "float3",
    },
    "isoform_conservation_phastcons_at_tis": {
        "label": "phastCons at TIS",
        "format": "float3",
    },
    "isoform_conservation_phastcons_kozak_mean": {
        "label": "phastCons mean over Kozak window",
        "format": "float3",
    },
    # D2 — initiation efficiency stats
    "ribo_pvalue": {"label": "Ribo-TISH p-value", "format": "sci"},
    "tis_pvalue": {"label": "TIS detection p-value", "format": "sci"},
    "fisher_qvalue": {"label": "Fisher combined q-value", "format": "sci"},
    # D3 — mass spec
    "isoform_massspec_summary": {"label": "PepQuery2 summary", "format": "json"},
    "cmp_massspec_n_hits_in_diff_region": {
        "label": "MS peptides in diff region",
        "format": "int",
    },
    # P1 — structure pLDDT
    "isoform_structure_status": {"label": "Structure prediction status", "format": "str"},
    "isoform_structure_plddt_canonical_mean": {
        "label": "Mean pLDDT (canonical)",
        "format": "float3",
    },
    "isoform_structure_plddt_isoform_mean": {
        "label": "Mean pLDDT (isoform)",
        "format": "float3",
    },
    "isoform_structure_plddt_diffregion_mean": {
        "label": "Mean pLDDT (differential region)",
        "format": "float3",
    },
    "isoform_structure_plddt_diffregion_std": {
        "label": "pLDDT std (differential region)",
        "format": "float3",
    },
    "isoform_structure_plddt_delta_shared": {
        "label": "Δ pLDDT (isoform vs canonical, shared region)",
        "format": "float3",
    },
    # P — global fold trust (pTM) + PAE region blocks
    "isoform_structure_ptm_isoform": {"label": "pTM (isoform fold)", "format": "float3"},
    "isoform_structure_ptm_canonical": {"label": "pTM (canonical fold)", "format": "float3"},
    "isoform_structure_pae_diff_vs_diff": {
        "label": "Mean PAE within differential region (Å)",
        "format": "float2",
    },
    "isoform_structure_pae_body_vs_body": {
        "label": "Mean PAE within fold body (Å)",
        "format": "float2",
    },
    "isoform_structure_pae_diff_vs_body": {
        "label": "Mean PAE differential↔body (Å; high = dangling)",
        "format": "float2",
    },
    "isoform_structure_pae_status": {"label": "PAE availability", "format": "str"},
    "isoform_structure_extension_contacts": {
        "label": "Extension↔body Cα contacts (<8 Å)",
        "format": "int",
    },
    # P1 — biophysical distinctness (unique vs shared region)
    "cmp_biophysics_gravy_delta": {"label": "Δ GRAVY (isoform − canonical)", "format": "float3"},
    "cmp_biophysics_fraction_charged_delta": {
        "label": "Δ fraction charged (isoform − canonical)",
        "format": "float3",
    },
    "cmp_biophysics_disorder_delta": {
        "label": "Δ disorder (isoform − canonical)",
        "format": "float3",
    },
    "cmp_biophysics_pI_unique": {"label": "pI over unique region", "format": "float3"},
    "cmp_biophysics_pI_shared": {"label": "pI over shared region", "format": "float3"},
    "cmp_biophysics_pI_ratio": {"label": "pI unique/shared ratio", "format": "float3"},
    "cmp_biophysics_gravy_unique": {"label": "GRAVY over unique region", "format": "float3"},
    "cmp_biophysics_gravy_shared": {"label": "GRAVY over shared region", "format": "float3"},
    "cmp_biophysics_gravy_ratio": {"label": "GRAVY unique/shared ratio", "format": "float3"},
    "cmp_biophysics_disorder_unique": {"label": "Disorder over unique region", "format": "float3"},
    "cmp_biophysics_disorder_shared": {"label": "Disorder over shared region", "format": "float3"},
    "cmp_biophysics_disorder_ratio": {"label": "Disorder unique/shared ratio", "format": "float3"},
    "cmp_biophysics_fraction_charged_unique": {
        "label": "Fraction charged over unique region",
        "format": "float3",
    },
    "cmp_biophysics_fraction_charged_shared": {
        "label": "Fraction charged over shared region",
        "format": "float3",
    },
    "cmp_biophysics_fraction_charged_ratio": {
        "label": "Fraction charged unique/shared ratio",
        "format": "float3",
    },
    "cmp_biophysics_fraction_disorder_promoting_unique": {
        "label": "Disorder-promoting fraction over unique region",
        "format": "float3",
    },
    "cmp_biophysics_fraction_disorder_promoting_shared": {
        "label": "Disorder-promoting fraction over shared region",
        "format": "float3",
    },
    "cmp_biophysics_fraction_disorder_promoting_ratio": {
        "label": "Disorder-promoting fraction unique/shared ratio",
        "format": "float3",
    },
    # L1/L2 — localization
    "canonical_localization_deeploc_prediction": {
        "label": "DeepLoc prediction (canonical)",
        "format": "str",
    },
    "isoform_localization_deeploc_prediction": {
        "label": "DeepLoc prediction (isoform)",
        "format": "str",
    },
    "cmp_localization_deeploc_prediction_changed": {
        "label": "Predicted localization changes",
        "format": "bool",
    },
    "cmp_localization_deeploc_prediction_canonical": {
        "label": "Canonical prediction",
        "format": "str",
    },
    "cmp_localization_deeploc_prediction_isoform": {
        "label": "Isoform prediction",
        "format": "str",
    },
    "canonical_localization_deeploc_signals": {
        "label": "DeepLoc signals (canonical)",
        "format": "str",
    },
    "isoform_localization_deeploc_signals": {
        "label": "DeepLoc signals (isoform)",
        "format": "str",
    },
    "canonical_localization_deeploc_membrane": {
        "label": "Membrane state (canonical)",
        "format": "str",
    },
    "isoform_localization_deeploc_membrane": {
        "label": "Membrane state (isoform)",
        "format": "str",
    },
    "cmp_localization_deeploc_signals_changed": {
        "label": "Sorting signals change",
        "format": "bool",
    },
    "cmp_localization_deeploc_signals_canonical": {
        "label": "Canonical sorting signals",
        "format": "str",
    },
    "cmp_localization_deeploc_signals_isoform": {
        "label": "Isoform sorting signals",
        "format": "str",
    },
    "cmp_localization_deeploc_membrane_changed": {
        "label": "Membrane association changes",
        "format": "bool",
    },
    "cmp_localization_deeploc_membrane_canonical": {
        "label": "Canonical membrane state",
        "format": "str",
    },
    "cmp_localization_deeploc_membrane_isoform": {
        "label": "Isoform membrane state",
        "format": "str",
    },
    # L2 — SignalP / TargetP N-terminal sorting signals
    "cmp_signalp_signalp_prediction_changed": {
        "label": "Signal-peptide prediction changes",
        "format": "bool",
    },
    "cmp_signalp_signalp_prediction_canonical": {
        "label": "Canonical SignalP prediction",
        "format": "str",
    },
    "cmp_signalp_signalp_prediction_isoform": {
        "label": "Isoform SignalP prediction",
        "format": "str",
    },
    "cmp_signalp_signalp_probability_delta": {
        "label": "Δ SignalP probability (isoform − canonical)",
        "format": "float3",
    },
    "cmp_signalp_signalp_cleavage_site_changed": {
        "label": "Signal-peptide cleavage site changes",
        "format": "bool",
    },
    "cmp_signalp_signalp_cleavage_site_canonical": {
        "label": "Canonical SignalP cleavage site",
        "format": "str",
    },
    "cmp_signalp_signalp_cleavage_site_isoform": {
        "label": "Isoform SignalP cleavage site",
        "format": "str",
    },
    "canonical_signalp_signalp_prediction": {
        "label": "SignalP prediction (canonical)",
        "format": "str",
    },
    "isoform_signalp_signalp_prediction": {
        "label": "SignalP prediction (isoform)",
        "format": "str",
    },
    "cmp_targetp_targetp_prediction_changed": {
        "label": "Transit-peptide prediction changes",
        "format": "bool",
    },
    "cmp_targetp_targetp_prediction_canonical": {
        "label": "Canonical TargetP prediction",
        "format": "str",
    },
    "cmp_targetp_targetp_prediction_isoform": {
        "label": "Isoform TargetP prediction",
        "format": "str",
    },
    "cmp_targetp_targetp_probability_delta": {
        "label": "Δ TargetP probability (isoform − canonical)",
        "format": "float3",
    },
    "cmp_targetp_targetp_sp_prob_delta": {
        "label": "Δ TargetP signal-peptide prob",
        "format": "float3",
    },
    "cmp_targetp_targetp_mtp_prob_delta": {
        "label": "Δ TargetP mitochondrial-transit prob",
        "format": "float3",
    },
    "cmp_targetp_targetp_cleavage_site_changed": {
        "label": "Transit-peptide cleavage site changes",
        "format": "bool",
    },
    "canonical_targetp_targetp_prediction": {
        "label": "TargetP prediction (canonical)",
        "format": "str",
    },
    "isoform_targetp_targetp_prediction": {
        "label": "TargetP prediction (isoform)",
        "format": "str",
    },
    # S1 — InterProScan domains
    "isoform_interproscan_summary": {"label": "InterProScan summary", "format": "json"},
    "cmp_interproscan_n_hits_in_diff_region": {
        "label": "Domains in diff region",
        "format": "int",
    },
    # M1/M2 — variant intersection + variant effect
    "isoform_variant_intersection_gnomad_depletion_ratio": {
        "label": "gnomAD depletion ratio (unique/shared density)",
        "format": "float3",
    },
    "isoform_variant_intersection_disease_enrichment_ratio": {
        "label": "Disease enrichment ratio (unique/shared density)",
        "format": "float3",
    },
    "isoform_variant_intersection_unique_region_nt": {
        "label": "Unique region length (nt)",
        "format": "int",
    },
    "isoform_variant_intersection_shared_region_nt": {
        "label": "Shared region length (nt)",
        "format": "int",
    },
    "isoform_variant_intersection_n_gnomad_in_unique_region": {
        "label": "gnomAD variants in unique region",
        "format": "int",
    },
    "isoform_variant_intersection_n_gnomad_in_shared_region": {
        "label": "gnomAD variants in shared region",
        "format": "int",
    },
    # M1 — ESM-C (PLM VEP) constraint
    "isoform_plm_vep_status": {"label": "PLM VEP status", "format": "str"},
    "isoform_plm_vep_constraint_delta": {
        "label": "ESM-C constraint delta (unique − shared logP(wt))",
        "format": "float3",
    },
    "isoform_plm_vep_mean_llr_unique_region": {
        "label": "Mean ESM-C logP(wt) over unique region",
        "format": "float3",
    },
    "isoform_plm_vep_mean_llr_shared_region": {
        "label": "Mean ESM-C logP(wt) over shared region",
        "format": "float3",
    },
    "isoform_plm_vep_n_constrained_positions_unique": {
        "label": "ESM-C conserved positions (unique)",
        "format": "int",
    },
    "isoform_plm_vep_n_constrained_positions_shared": {
        "label": "ESM-C conserved positions (shared)",
        "format": "int",
    },
    "isoform_variant_intersection_n_total": {
        "label": "Total clinical variants over isoform",
        "format": "int",
    },
    "isoform_variant_intersection_n_in_unique_region": {
        "label": "Variants in unique region",
        "format": "int",
    },
    "isoform_variant_intersection_n_in_shared_region": {
        "label": "Variants in shared region",
        "format": "int",
    },
    "isoform_variant_intersection_n_disease_in_unique_region": {
        "label": "Disease variants in unique region",
        "format": "int",
    },
    "isoform_variant_intersection_n_disease_in_shared_region": {
        "label": "Disease variants in shared region",
        "format": "int",
    },
    "isoform_variant_intersection_n_pathogenic_in_unique_region": {
        "label": "Pathogenic in unique region",
        "format": "int",
    },
    "isoform_variant_intersection_n_pathogenic_in_shared_region": {
        "label": "Pathogenic in shared region",
        "format": "int",
    },
    "isoform_variant_intersection_n_dropped_outside_coding": {
        "label": "Variants dropped outside coding",
        "format": "int",
    },
    "isoform_varianteffect_n_scorable_in_unique_gnomad": {
        "label": "Scorable germline variants (unique)",
        "format": "int",
    },
    "isoform_varianteffect_n_damaging_in_unique_gnomad": {
        "label": "Damaging germline predictions (AM+PLM)",
        "format": "int",
    },
    "isoform_varianteffect_n_lof_in_unique_gnomad": {
        "label": "LoF germline variants (unique)",
        "format": "int",
    },
    "isoform_varianteffect_mean_delta_llr_unique_gnomad": {
        "label": "Mean ESM-C ΔLLR, germline (unique)",
        "format": "float3",
    },
    "isoform_varianteffect_min_delta_llr_unique_gnomad": {
        "label": "Min ESM-C ΔLLR, germline (unique)",
        "format": "float3",
    },
    "isoform_varianteffect_mean_am_pathogenicity_unique_gnomad": {
        "label": "Mean AlphaMissense pathogenicity, germline (unique)",
        "format": "float3",
    },
    # P2 — shared-region structural change (structure)
    "isoform_structure_rmsd_shared_block": {
        "label": "Largest rigid-block Cα RMSD",
        "format": "angstrom",
    },
    "isoform_structure_shared_n_blocks": {
        "label": "Shared rigid blocks compared",
        "format": "int",
    },
    "isoform_structure_shared_block_len": {
        "label": "Shared residues in compared blocks",
        "format": "int",
    },
    "isoform_structure_shared_block_frac": {
        "label": "Shared region in compared blocks",
        "format": "percent",
    },
    "isoform_structure_shared_block_frac_isoform": {
        "label": "Shared region in a rigid block (isoform fold)",
        "format": "percent",
    },
    "isoform_structure_shared_block_frac_canonical": {
        "label": "Shared region in a rigid block (canonical fold)",
        "format": "percent",
    },
    "isoform_structure_rmsd_shared_block_status": {
        "label": "Rigid-block RMSD status",
        "format": "str",
    },
    "isoform_structure_rmsd_shared": {
        "label": "Single-fit shared-region Cα RMSD (context)",
        "format": "angstrom",
    },
    "isoform_structure_tm_score_shared": {
        "label": "Shared-region TM-score",
        "format": "float3",
    },
    "isoform_structure_shared_region_len": {
        "label": "Shared region length (aa)",
        "format": "int",
    },
    "isoform_structure_rmsd_shared_status": {
        "label": "Shared-region RMSD status",
        "format": "str",
    },
    "isoform_structure_plddt_shared_mean_isoform": {
        "label": "Mean shared-region pLDDT (isoform)",
        "format": "float3",
    },
    "isoform_structure_plddt_shared_mean_canonical": {
        "label": "Mean shared-region pLDDT (canonical)",
        "format": "float3",
    },
    "isoform_structure_rmsd_global": {
        "label": "Global Cα RMSD (tm-align)",
        "format": "angstrom",
    },
    "isoform_structure_tm_score": {
        "label": "Global TM-score",
        "format": "float3",
    },
}


# D1/D2 — per-sample expression columns (generated programmatically). Samples
# outside the catalog panel are added when a record carrying them is read
# (``expression_samples``).
def _add_expression_labels(sample: str) -> None:
    display = sample.replace("_", " ")
    for col, label, fmt in (
        (f"expr_{sample}_initiation_efficiency", "initiation efficiency", "float3"),
        (f"expr_{sample}_p_value", "p-value", "sci"),
        (f"expr_{sample}_cpm", "CPM", "float3"),
        (f"expr_{sample}_raw_count", "raw count", "int"),
        (f"canonical_expr_{sample}_initiation_efficiency", "canonical initiation efficiency",
         "float3"),
    ):  # fmt: skip
        CRITERIA_METRIC_LABELS.setdefault(col, {"label": f"{display}: {label}", "format": fmt})


for _sample in CELL_LINES:
    _add_expression_labels(_sample)

# L1 — DeepLoc per-compartment probabilities + top-class confidence (both sides)
for _side in ("isoform", "canonical"):
    CRITERIA_METRIC_LABELS[f"{_side}_localization_deeploc_top_prob"] = {
        "label": f"DeepLoc top-class probability ({_side})",
        "format": "float3",
    }
    for _compartment, _suffix in (
        ("Cytoplasm", "cytoplasm"),
        ("Nucleus", "nucleus"),
        ("Extracellular", "extracellular"),
        ("Cell membrane", "cell_membrane"),
        ("Mitochondrion", "mitochondrion"),
        ("Endoplasmic reticulum", "endoplasmic_reticulum"),
        ("Golgi apparatus", "golgi_apparatus"),
        ("Lysosome/Vacuole", "lysosome_vacuole"),
        ("Peroxisome", "peroxisome"),
    ):
        CRITERIA_METRIC_LABELS[f"{_side}_localization_deeploc_prob_{_suffix}"] = {
            "label": f"DeepLoc P({_compartment}) ({_side})",
            "format": "float3",
        }


def format_metric(value: Any, fmt: str) -> str:
    """Format a metric value for display per a small spec of format codes.

    Args:
        value: Raw scalar value from the parquet row.
        fmt: One of ``"percent"``, ``"int"``, ``"float3"``, ``"angstrom"``,
            ``"sci"``, ``"bool"``, ``"json"``, or ``"str"`` (default).

    Returns:
        Display string. ``None`` / NaN values render as an em dash.
    """
    if value is None:
        return "—"
    try:
        if isinstance(value, float) and math.isnan(value):
            return "—"
    except (TypeError, ValueError):
        pass
    if fmt == "percent":
        try:
            return f"{float(value) * 100:.1f}%"
        except (TypeError, ValueError):
            return str(value)
    if fmt == "int":
        try:
            return f"{int(value)}"
        except (TypeError, ValueError):
            return str(value)
    if fmt == "float3":
        try:
            return f"{float(value):.3g}"
        except (TypeError, ValueError):
            return str(value)
    if fmt == "angstrom":
        try:
            return f"{float(value):.2f} Å"
        except (TypeError, ValueError):
            return str(value)
    if fmt == "sci":
        try:
            return f"{float(value):.2e}"
        except (TypeError, ValueError):
            return str(value)
    if fmt == "bool":
        if isinstance(value, bool):
            return "Yes" if value else "No"
        return str(value)
    if fmt == "json":
        try:
            s = json.dumps(value, default=str)
        except (TypeError, ValueError):
            s = str(value)
        return s[:120] + ("…" if len(s) > 120 else "")
    return str(value)


def hits_omitted_note(n_total: int) -> str:
    """The note a tool-loop category carries in place of its hit rows.

    Lives here because both payload builders need the identical wording: the
    criteria path (``llm._strip_hits_for_tools``) and the tags path
    (``grounding.hits_for``). Two copies is how the arms end up presenting two
    vocabularies for the same evidence, which is the one thing the judge must
    never be asked to score.
    """
    return (
        f"{n_total} variant records exist for this isoform. Example rows "
        "are deliberately omitted here: query them with the reader tools "
        "so you choose the filter, rather than reasoning from a fixed "
        "sample."
    )


def slice_criterion(isoform_record: dict[str, Any], criterion_id: str) -> dict[str, Any]:
    """Build the per-(isoform, criterion) slice for V2 UI tiles + future LLM passes.

    Args:
        isoform_record: A full per-isoform record (one entry from
            ``build_gene_record(...)["isoforms"]``) with the ``"_raw"`` mirror
            of the parquet row.
        criterion_id: One of the keys in ``CRITERIA``.

    Returns:
        Dict with:
          - ``criterion_id`` and ``axis``, ``label``, ``short_label``, ``interpretation_hint``
          - ``isoform`` identity block (tis_id, gene_name, orf_type, etc.)
          - ``value`` (True/False/None from isoform_scoring_criteria[criterion_id])
          - ``reason`` (string from isoform_scoring_reasons[criterion_id])
          - ``headline`` (the value at headline_col, or None)
          - ``headline_fmt`` (format code for rendering ``headline`` via ``format_metric``)
          - ``evidence`` (dict of {col_name: value} for all evidence_cols)
          - ``hits`` (list of dicts from evidence_hits_col if present, else [])
    """
    if criterion_id not in CRITERIA:
        raise KeyError(f"Unknown criterion: {criterion_id!r}")
    cfg = CRITERIA[criterion_id]
    raw = isoform_record.get("_raw") or {}
    scoring = isoform_record.get("scoring") or {}
    criteria_map = scoring.get("criteria") or {}
    criterion_entry = criteria_map.get(criterion_id, {}) or {}

    iso_block = {
        "tis_id": isoform_record.get("tis_id"),
        "gene_name": (isoform_record.get("gene") or {}).get("name"),
        "orf_type": isoform_record.get("orf_type"),
        "differential_sequence": isoform_record.get("differential_sequence"),
        "diff_space": isoform_record.get("diff_space"),
        "isoform_length_aa": isoform_record.get("isoform_length_aa"),
        "canonical_length_aa": isoform_record.get("canonical_length_aa"),
    }

    # Criteria whose evidence is nested (S2 biophysics table / S3 SAE features)
    # delegate evidence construction to their ``evidence_builder`` hook and skip
    # the flat evidence_cols + headline_col machinery. The return shape is
    # identical to a normal criterion so every downstream consumer is uniform;
    # ``evidence`` is empty (→ omitted by ``slice_category`` when ``omit_if_empty``)
    # when the builder has no data.
    builder = cfg.get("evidence_builder")
    if builder is not None:
        built = builder(isoform_record) or {}
        return {
            "criterion_id": criterion_id,
            "axis": cfg["axis"],
            "label": cfg["label"],
            "short_label": cfg["short_label"],
            "interpretation_hint": cfg["interpretation_hint"],
            "isoform": iso_block,
            "value": criterion_entry.get("value"),
            "reason": criterion_entry.get("reason"),
            "headline": built.get("headline"),
            "headline_fmt": "str",
            "headline_segments": built.get("headline_segments"),
            "evidence": built.get("evidence", {}),
            "hits": [],
            "n_hits_total": 0,
            "n_hits_shown": 0,
        }

    panel = expression_samples(raw)
    evidence = {col: raw.get(col) for col in _panel_evidence_cols(cfg["evidence_cols"], panel)}
    headline_col = cfg.get("headline_col")
    # Styled headline: a list of {"t", "strong"} segments so composed taglines can
    # mute the label parts and bold only the important value(s). None → plain path.
    headline_segments = None
    if headline_col == _START_SITE_USAGE:
        # "alt used {r}× vs canonical": how hard the alternative start is used
        # relative to the canonical start (both = TIS counts / gene RNA-seq
        # counts, normalized per cell line), taken in the cell line where the
        # alt is used most AND a canonical reference is measured. Falls back to
        # the absolute max alt efficiency when no cell line has a canonical ref.
        def _num(x: Any) -> float | None:
            return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)

        max_alt = None  # overall highest alt efficiency (fallback)
        best = None  # (alt_eff, ratio) at highest alt among cells with a canonical ref
        for s in panel:
            a = _num(raw.get(f"expr_{s}_initiation_efficiency"))
            if a is None:
                continue
            if max_alt is None or a > max_alt:
                max_alt = a
            c = _num(raw.get(f"canonical_expr_{s}_initiation_efficiency"))
            if c is not None and c > 0 and (best is None or a > best[0]):
                best = (a, a / c)
        if best is not None:
            headline = f"alt used {best[1]:.2g}× vs canonical"
            headline_segments = [
                {"t": "alt used ", "strong": False},
                {"t": f"{best[1]:.2g}×", "strong": True},
                {"t": " vs canonical", "strong": False},
            ]
        elif max_alt is not None:
            headline = f"Max Initiation Efficiency: {max_alt:.3g}"
            headline_segments = [
                {"t": "Max Initiation Efficiency: ", "strong": False},
                {"t": f"{max_alt:.3g}", "strong": True},
            ]
        else:
            headline = None
        headline_fmt = "str"
    elif headline_col == _SSE_HEADLINE:
        # "2 secondary structures identified in unique region" — a COUNT of the
        # confident elements, which is what P3 scores on. A count rather than the
        # single longest element, because the modal below lists every element
        # with its true span; naming one up here invited the reader to compare
        # two numbers for the same helix (the headline's clipped to the region,
        # the table's not) and read the difference as an error.
        # Reads the SAME source as the P3 scorer: elements touching the unique
        # region at their true length, not the window-clipped diff scan. A
        # different source here would let the tile and the verdict disagree.
        # `or []` would call __bool__ on a numpy object array and raise; the hits
        # branch below avoids the same trap with an explicit None check.
        _all = raw.get("isoform_structure_sse_all_elements")
        els = [
            e
            for e in (_all if _all is not None else [])
            if isinstance(e, dict) and e.get("region") in ("unique", "spans")
        ]
        if not els:
            ok = raw.get("isoform_structure_sse_status") == "ok"
            headline = "No helix or strand in diff region" if ok else None
        else:
            # Must agree with P3, which requires BOTH length and confidence. A
            # headline counting sub-threshold elements reads as a finding while
            # the criterion scores False — the tile and the verdict then tell a
            # reader opposite things.
            ok = [
                e for e in els
                if (e.get("length") or 0) >= p3_min_sse_length()
                and (e.get("plddt_mean") or 0) >= p3_min_sse_plddt()
            ]
            if ok:
                n = len(ok)
                noun = "secondary structure" if n == 1 else "secondary structures"
                tail = f" {noun} identified in unique region"
                headline = f"{n}{tail}"
                # Only the count is bold — it is the whole point of the tile.
                headline_segments = [
                    {"t": str(n), "strong": True},
                    {"t": tail, "strong": False},
                ]
            else:
                # Elements exist but none clear both thresholds, so the count is
                # zero and the tile reads the same as genuinely-empty. The
                # near-miss detail lives in the modal's element listing.
                headline = "No helix or strand in diff region"
        headline_fmt = "str"
    elif headline_col == _CODING_SELECTION:
        # Mean PhyloP over the isoform-unique region + a selection call: PhyloP
        # measures deviation from neutral evolution, so >0 = conserved (purifying
        # selection), ~0 = neutral, <0 = accelerated. Neutral band = ±1.0.
        x = raw.get("isoform_conservation_phylop_unique_region_mean")
        if x is None or (isinstance(x, float) and math.isnan(x)):
            headline = None
        else:
            x = float(x)
            call = "purifying" if x >= 1.0 else "accelerated" if x <= -1.0 else "neutral"
            headline = f"Unique region PhyloP: {x:.2f} — {call} selection"
            headline_segments = [
                {"t": "Unique region PhyloP: ", "strong": False},
                {"t": f"{x:.2f}", "strong": True},
                {"t": " — ", "strong": False},
                {"t": f"{call} selection", "strong": True},
            ]
        headline_fmt = "str"
    elif headline_col == _N_CELL_LINES_DETECTED:
        # "detected in n/m cell lines": n = cell lines with an expression record
        # for this TIS (present per-sample column, mirrors the D1 scorer's
        # ``len(site.expression)``); m = the full cell-line panel.
        n = 0
        for s in panel:
            v = raw.get(f"expr_{s}_p_value")
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                n += 1
        m = len(panel)
        noun = "cell lines" if set(panel) <= set(CELL_LINES) else "samples"
        headline = f"detected in {n}/{m} {noun}"
        headline_segments = [
            {"t": "detected in ", "strong": False},
            {"t": f"{n}/{m}", "strong": True},
            {"t": f" {noun}", "strong": False},
        ]
        headline_fmt = "str"
    elif headline_col == _MASSPEC_VALIDATED:
        # "{v}/{u} isoform-unique peptides validated": v = isoform-unique tryptic
        # peptides matched to public MS spectra by PepQuery2 (the D3 score
        # numerator), u = total isoform-unique peptides searched.
        # ``validated_peptides`` is counted unique-scoped at the source, so v is the
        # same quantity D3 scores rather than a broader count that happens to agree.
        # Unscored (—) until PepQuery has run.
        # The counts are int64 in the parquet, but pandas reads a struct column into
        # one numpy array per field: a null in any row (a gene PepQuery never
        # searched) makes that field float64 for every row, so cast back to int.
        summary = raw.get("isoform_massspec_summary")
        if isinstance(summary, dict) and summary.get("pepquery_run"):
            v = _count(summary.get("validated_peptides")) or 0
            u = _count(summary.get("unique_peptides"))
            if u is None:
                u = _count(summary.get("total_peptides")) or 0
            headline = f"{v}/{u} isoform-unique peptides validated"
            headline_segments = [
                {"t": f"{v}/{u}", "strong": True},
                {"t": " isoform-unique peptides validated", "strong": False},
            ]
        else:
            headline = None
        headline_fmt = "str"
    elif headline_col == _DIVERGING_DOMAINS:
        # Curated count of real domains changed in the differential region — the
        # same value the S1 score uses (>=1 passes). Rendered "n diverging domains".
        n = raw.get("cmp_interproscan_n_real_domains_changed_in_diff_region")
        if n is None or (isinstance(n, float) and math.isnan(n)):
            headline = None
        else:
            n = int(n)
            noun = "domain" if n == 1 else "domains"
            count = "No" if n == 0 else str(n)
            headline = f"{count} diverging {noun}"
            headline_segments = [
                {"t": count, "strong": True},
                {"t": f" diverging {noun}", "strong": False},
            ]
        headline_fmt = "str"
    elif headline_col in _VARIANT_FOLD_HEADLINES:
        # Fold-change of variant density in the unique region vs baseline, shown
        # as "{noun} {fold}x more/less in unique region — {call}". gnomAD
        # (germline): fewer = constrained, more = tolerant. Disease
        # (ClinVar/COSMIC): more = enriched, fewer = depleted. Within 1.1x
        # either way = neutral.
        spec = _VARIANT_FOLD_HEADLINES[headline_col]
        r = raw.get(spec["col"])
        if r is None or (isinstance(r, float) and math.isnan(r)) or float(r) <= 0:
            headline = None
        else:
            r = float(r)
            fold = r if r >= 1 else 1.0 / r
            if fold < 1.1:
                headline = f"{spec['noun']} comparable in unique region — neutral"
                headline_segments = [
                    {"t": f"{spec['noun']} ", "strong": False},
                    {"t": "comparable", "strong": True},
                    {"t": " in unique region — ", "strong": False},
                    {"t": "neutral", "strong": True},
                ]
            else:
                direction = "more" if r > 1 else "less"
                call = spec["high"] if r > 1 else spec["low"]
                headline = f"{spec['noun']} {fold:.2f}× {direction} in unique region — {call}"
                headline_segments = [
                    {"t": f"{spec['noun']} ", "strong": False},
                    {"t": f"{fold:.2f}× {direction}", "strong": True},
                    {"t": " in unique region — ", "strong": False},
                    {"t": call, "strong": True},
                ]
        headline_fmt = "str"
    elif headline_col in _SIMILARITY_HEADLINES:
        # Mean AA % identity of the differential (unique) region to orthologs
        # across the clade. Rendered as "Unique region {x}% similar across {clade}"
        # — neutral wording that fits both extensions (isoform-unique gained
        # region) and truncations (lost canonical region).
        col, clade = _SIMILARITY_HEADLINES[headline_col]
        x = raw.get(col)
        if x is None or (isinstance(x, float) and math.isnan(x)):
            headline = None
        else:
            pct = float(x) * 100
            headline = f"Unique region {pct:.1f}% similar across {clade}"
            headline_segments = [
                {"t": "Unique region ", "strong": False},
                {"t": f"{pct:.1f}%", "strong": True},
                {"t": f" similar across {clade}", "strong": False},
            ]
        headline_fmt = "str"
    elif headline_col in _ISO_CANON_HEADLINES:
        iso_col, canon_col = _ISO_CANON_HEADLINES[headline_col]

        def _pred(x: Any) -> str:
            if x is None or (isinstance(x, float) and math.isnan(x)):
                return "—"
            # DeepLoc joins multiple locations with "|"; render as "a, b" so the
            # "|" reads only as the iso/canon separator.
            return str(x).replace("|", ", ")

        iso_v = _pred(raw.get(iso_col))
        canon_v = _pred(raw.get(canon_col))
        headline = f"iso: {iso_v} | canon: {canon_v}"
        headline_segments = [
            {"t": "iso: ", "strong": False},
            {"t": iso_v, "strong": True},
            {"t": " | canon: ", "strong": False},
            {"t": canon_v, "strong": True},
        ]
        headline_fmt = "str"
    else:
        headline = raw.get(headline_col) if headline_col else None
        headline_fmt = CRITERIA_METRIC_LABELS.get(headline_col, {}).get("format", "str")

    hits: list[dict[str, Any]] = []
    n_hits_total = 0
    hits_col = cfg.get("evidence_hits_col")
    if hits_col:
        raw_hits = raw.get(hits_col)
        if raw_hits is not None:
            try:
                # Handle numpy arrays + lists
                all_hits = [h for h in raw_hits if isinstance(h, dict)]
                n_hits_total = len(all_hits)
                # Cap at MAX_HITS to keep the LLM prompt under the 200k token limit.
                # M1/M2 are unique-region claims, so prioritise unique-region hits
                # first (then pathogenic/damaging within that), ensuring the
                # truncated view always surfaces the region the criterion is about.
                MAX_HITS = 30
                # Criteria whose claim is about the isoform-unique region. P3 is
                # NOT one of them here: it never reaches the model through this
                # list — _shape_p3_hits below discards `hits` and rebuilds from
                # the raw column, with its own cap — so ranking it here would be
                # work thrown away.
                unique_region_criteria = {
                    "M1_pathogenic_variant_enrichment",
                    "M2_clinical_variant_overlap",
                }
                prioritize_unique = criterion_id in unique_region_criteria
                if n_hits_total > MAX_HITS:

                    def _region_rank(h: dict[str, Any]) -> int:
                        """0 = must survive the cap, 1 = droppable first."""
                        if not prioritize_unique:
                            return 1
                        return 0 if h.get("in_isoform_unique") else 1

                    def _priority(h: dict[str, Any]) -> tuple[int, int]:
                        # Region membership leads so the hits the criterion is
                        # about survive truncation; clinical significance is the
                        # secondary sort within each bucket.
                        return (_region_rank(h), clinsig_rank(h))

                    hits = sorted(all_hits, key=_priority)[:MAX_HITS]
                else:
                    hits = all_hits
            except TypeError:
                hits = []

    sliced = {
        "criterion_id": criterion_id,
        "axis": cfg["axis"],
        "label": cfg["label"],
        "short_label": cfg["short_label"],
        "interpretation_hint": cfg["interpretation_hint"],
        "isoform": iso_block,
        "value": criterion_entry.get("value"),
        "reason": criterion_entry.get("reason"),
        "headline": headline,
        "headline_fmt": headline_fmt,
        "headline_segments": headline_segments,
        "evidence": evidence,
        "hits": hits,
        "n_hits_total": n_hits_total,
        "n_hits_shown": len(hits),
    }
    # A criterion whose hits list is broader than what it scores says so here, so
    # the two are not read as the same set (S1: overlap vs starts-in-and-absent).
    if cfg.get("hits_note"):
        sliced["hits_note"] = cfg["hits_note"]
    if criterion_id == "P3_secondary_structure":
        # Replaces `hits` wholesale, so nothing above this line reaches the model
        # for P3 — see _shape_p3_hits.
        return _shape_p3_hits(sliced, raw)
    if criterion_id == "P2_shared_structural_change":
        sliced["hits"] = label_p2_blocks(sliced["hits"])
        sliced["refold_cutoff_angstrom"] = _ACTIVE_SCORING.p2_rmsd_shared_min
    return sliced


# ORF types with no shared region — the whole isoform is the differential.
_SEPARATE_ORFS = frozenset({"uorf", "uoorf", "internal_oof", "3utr_orf", "alt_orf"})
# P3 scores these regions; everything else is retained core.
_P3_SCORED_REGIONS = ("unique", "spans")
# Bound the scored list too — small in practice (max 5 on cheeseman_test).
_P3_MAX_ELEMENTS = 30


def _shape_p3_hits(sliced: dict[str, Any], raw: dict[str, Any]) -> dict[str, Any]:
    """Re-frame P3's element list as what the isoform gains or loses.

    The flat list left three things to infer: which protein the coordinates index
    (canonical for truncations, under an ``isoform_``-prefixed column), that
    ``unique``/``spans`` is the scored set, and that it means "lost" on a
    truncation. Shared elements are ~90% of the payload and are never scored, so
    they collapse to a summary; the full list stays reachable through
    ``secondary_structure`` with explicit bounds.
    """
    orf = str(raw.get("orf_type") or "")
    # Read the FULL element list, not sliced["hits"] — that is capped at MAX_HITS,
    # which would undercount the shared summary on long proteins.
    raw_els = raw.get("isoform_structure_sse_all_elements")
    every = [] if raw_els is None else [e for e in raw_els if isinstance(e, dict)]
    scored = [h for h in every if h.get("region") in _P3_SCORED_REGIONS][:_P3_MAX_ELEMENTS]
    shared = [h for h in every if h.get("region") == "shared"]

    def _bound(key: str) -> int | None:
        v = raw.get(key)
        try:
            return None if v is None else int(v)
        except (TypeError, ValueError):
            return None

    lo, hi = _bound("diff_start"), _bound("diff_end")
    span = f"{lo + 1}-{hi}" if lo is not None and hi is not None else "unknown range"

    if orf == "truncated":
        status, key = "lost", "elements_lost"
        frame = (
            f"This truncation removes canonical residues {span}. The elements below are "
            f"read off the CANONICAL structure and are LOST in the isoform."
        )
    elif orf == "extended":
        status, key = "gained", "elements_gained"
        frame = (
            f"This extension adds isoform residues {span}. The elements below are read "
            f"off the ISOFORM structure and are GAINED relative to the canonical protein."
        )
    elif orf in _SEPARATE_ORFS:
        status, key = "gained", "elements_gained"
        frame = (
            "This is a separate ORF: the entire isoform is the differential region and "
            "there is no shared region. The elements below are read off the ISOFORM "
            "structure."
        )
    else:
        status, key = "present", "elements_in_differential_region"
        frame = f"ORF type {orf!r} has no gain/loss framing; elements are reported as-is."

    out = {k: v for k, v in sliced.items() if k != "hits"}
    out["residue_space"] = raw.get("diff_space")
    out["frame"] = frame
    out["qualifies_when"] = (
        f"length >= {p3_min_sse_length()} aa AND plddt_mean >= {p3_min_sse_plddt()}"
    )
    out[key] = [
        {
            **h,
            "status": status,
            "qualifies": (h.get("length") or 0) >= p3_min_sse_length()
            and (h.get("plddt_mean") or 0) >= p3_min_sse_plddt(),
        }
        for h in scored
    ]
    out["shared_elements_summary"] = {
        "n_helix": sum(1 for h in shared if h.get("type") == "helix"),
        "n_strand": sum(1 for h in shared if h.get("type") == "strand"),
        "longest": max((h.get("length") or 0 for h in shared), default=0),
    }
    out["n_hits_shown"] = len(out[key])
    return out


def _diff_region_location(orf_type: Any) -> str | None:
    """Explicit N-terminal directionality fact for the identity block.

    Alt-TIS isoforms differ ONLY at the N-terminus (the start codon moves; the
    C-terminus and stop are invariant). Stated as a hard input fact so the LLM
    cannot mislabel the differential region as C-terminal from a training prior
    (e.g. CDC34's well-known C-terminal tail). Returns None when there is no
    differential region (annotated) or the orf_type is unknown.
    """
    if orf_type is None:
        return None
    s = str(orf_type).strip().lower()
    if s == "truncated":
        return (
            "N-terminal: the differential region is the N-terminal segment of the "
            "CANONICAL protein that this isoform REMOVES (the alt start codon is "
            "downstream); the shared C-terminal portion is retained unchanged. The "
            "removed region is NOT C-terminal."
        )
    if s == "extended":
        return (
            "N-terminal: the differential region is the N-terminal segment this "
            "isoform ADDS ahead of the canonical start; the canonical protein is "
            "retained unchanged downstream. The added region is NOT C-terminal."
        )
    if s in {"uorf", "uoorf", "internal_oof", "3utr_orf", "alt_orf"}:
        return (
            "Separate ORF: the entire isoform sequence is the differential region "
            "and does not share reading frame with the canonical CDS; there is no "
            "shared region."
        )
    return None


def _iso_identity_block(isoform_record: dict[str, Any]) -> dict[str, Any]:
    """Shared isoform-identity block used by criterion + category slices."""
    return {
        "tis_id": isoform_record.get("tis_id"),
        "gene_name": (isoform_record.get("gene") or {}).get("name"),
        "orf_type": isoform_record.get("orf_type"),
        "differential_region_location": _diff_region_location(isoform_record.get("orf_type")),
        "differential_sequence": isoform_record.get("differential_sequence"),
        "diff_space": isoform_record.get("diff_space"),
        "isoform_length_aa": isoform_record.get("isoform_length_aa"),
        "canonical_length_aa": isoform_record.get("canonical_length_aa"),
    }


def _biophysics_evidence(isoform_record: dict[str, Any]) -> dict[str, Any] | None:
    """S2 biophysics evidence builder — the ``evidence_builder`` hook for CRITERIA.

    Reads the ``cmp_biophysics_<feat>_{unique,shared,ratio}`` differential columns
    (plus the three GRAVY/charge/disorder whole-protein deltas) into a compact
    numeric ``evidence`` dict. Numbers only — no HTML, no UI formatting. The
    surrounding ``slice_criterion`` supplies the criterion identity + scored
    value/reason; this builds only the nested evidence the flat ``evidence_cols``
    model cannot express. Returns ``None`` when no biophysics comparison columns
    are present (→ S2 slice carries empty evidence and is omitted from the
    category display via ``omit_if_empty``).
    """
    raw = isoform_record.get("_raw") or {}
    evidence: dict[str, Any] = {}
    for label, feat in _BIOPHYSICS_FEATURES:
        vals = {
            "unique": _to_native(raw.get(f"cmp_biophysics_{feat}_unique")),
            "shared": _to_native(raw.get(f"cmp_biophysics_{feat}_shared")),
            "ratio": _to_native(raw.get(f"cmp_biophysics_{feat}_ratio")),
            "enriched": _to_native(raw.get(f"cmp_biophysics_{feat}_enriched")),
        }
        if all(v is None for v in (vals["unique"], vals["shared"], vals["ratio"])):
            continue
        evidence[label] = vals
    # The three whole-protein deltas (context alongside the region-vs-core levers).
    for feat in ("gravy_delta", "fraction_charged_delta", "disorder_delta"):
        v = _to_native(raw.get(f"cmp_biophysics_{feat}"))
        if v is not None:
            evidence[feat] = v
    if not evidence:
        return None
    return {"evidence": evidence}


def _strip_hollow_label(rec: dict[str, Any]) -> dict[str, Any]:
    """Drop an SAE feature label (and its description) when it carries no content.

    Roughly half of top SAE features are labelled "Unknown generic feature" by the
    ESM-Atlas dictionary. Handing the model a hollow noun invites it to reason from
    a label that means "we don't know what this is", so the label and its
    auto-generated description are removed and the feature is left identified by
    index + magnitude only. Labels with content are passed through unchanged.
    """
    label = rec.get("label")
    if isinstance(label, str) and "unknown" in label.lower():
        rec = {k: v for k, v in rec.items() if k not in ("label", "description")}
    return rec


def _sae_evidence(isoform_record: dict[str, Any]) -> dict[str, Any] | None:
    """S3 SAE-feature evidence builder — the ``evidence_builder`` hook for CRITERIA.

    Reads the ``isoform_sae_*`` columns: interpretable-feature counts, the top
    gained/lost features, and the isoform-unique-region features (capped). The
    surrounding ``slice_criterion`` supplies the criterion identity + scored
    value/reason; this builds only the nested evidence. Returns ``None`` when the
    SAE step did not run (status != "ok") (→ S3 slice carries empty evidence and
    is omitted from the category display via ``omit_if_empty``).
    """
    raw = isoform_record.get("_raw") or {}
    if raw.get("isoform_sae_status") != "ok":
        return None

    def _records(value: Any, cap: int = 15) -> list[dict[str, Any]]:
        native = _to_native(value)
        if not isinstance(native, list):
            return []
        recs = [_strip_hollow_label(r) for r in native if isinstance(r, dict)]
        return recs[:cap]

    def _top(prefix: str) -> dict[str, Any] | None:
        idx = _to_native(raw.get(f"isoform_sae_top_{prefix}_feature_index"))
        if idx is None:
            return None
        rec = {
            "feature_index": idx,
            "label": _to_native(raw.get(f"isoform_sae_top_{prefix}_feature_label")),
            "delta_max": _to_native(raw.get(f"isoform_sae_top_{prefix}_delta_max")),
        }
        return _strip_hollow_label(rec)

    evidence = {
        "counts": {
            "isoform_only": _to_native(raw.get("isoform_sae_n_isoform_only")),
            "canonical_only": _to_native(raw.get("isoform_sae_n_canonical_only")),
            "shared": _to_native(raw.get("isoform_sae_n_shared")),
        },
        "mean_abs_delta_shared": _to_native(raw.get("isoform_sae_mean_abs_delta_shared")),
        "unique_region_space": _to_native(raw.get("isoform_sae_unique_region_space")),
        "n_unique_region_features": _to_native(raw.get("isoform_sae_n_unique_region_features")),
        "top_gained": _top("gained"),
        "top_lost": _top("lost"),
        "unique_region_features": _records(raw.get("isoform_sae_unique_region_top_features")),
    }
    return {"evidence": evidence}


# Attach the evidence-builder hooks now that the builders are defined. S2/S3 carry
# nested evidence (biophysics property table / SAE feature records) that the flat
# ``evidence_cols`` model cannot express, so ``slice_criterion`` delegates their
# evidence construction to these. Set here (not in the CRITERIA literal) because
# the builders are defined after the dict.
CRITERIA["S2_biophysics"]["evidence_builder"] = _biophysics_evidence
CRITERIA["S3_sae"]["evidence_builder"] = _sae_evidence


def slice_category(isoform_record: dict[str, Any], category: dict[str, Any]) -> dict[str, Any]:
    """Bundle every member of one CDLMPS category into a single LLM-input slice.

    Args:
        isoform_record: A full per-isoform record (as passed to ``slice_criterion``).
        category: One entry from ``CATEGORIES`` (``{letter, name, members}``).

    Returns:
        Dict with the category identity (``letter``, ``name``), the shared isoform
        identity block, and ``members`` — a list of per-member slices. Every member
        is a first-class criterion sliced through ``slice_criterion`` (all tagged
        ``kind="criterion"``); a member whose ``CRITERIA`` entry sets
        ``omit_if_empty`` and produced no evidence (e.g. S2/S3 when biophysics/SAE
        did not run) is dropped from the display.

        Each member's own ``isoform`` block is DROPPED here: the category-level
        block above carries the same identity (plus ``differential_region_location``),
        so keeping the per-member copies repeated it once per member — four
        near-identical blocks in a 3-member category, 5-10% of the payload.
        ``slice_criterion`` still returns the block for standalone callers (the
        website UI tiles, the synthesis pass), which have no outer block to
        inherit from; only the bundled form drops it.
    """
    if _CATEGORY_BODY is not None:
        return {
            "category": category["letter"],
            "name": category["name"],
            "isoform": _iso_identity_block(isoform_record),
            **_CATEGORY_BODY(isoform_record, category),
        }

    members: list[dict[str, Any]] = []
    for member in category["members"]:
        if member not in CRITERIA:  # pragma: no cover - guards a stale CATEGORIES entry
            raise KeyError(f"Unknown category member: {member!r}")
        entry = slice_criterion(isoform_record, member)
        if CRITERIA[member].get("omit_if_empty") and not entry["evidence"]:
            continue
        entry["kind"] = "criterion"
        entry.pop("isoform", None)
        members.append(entry)

    return {
        "category": category["letter"],
        "name": category["name"],
        "isoform": _iso_identity_block(isoform_record),
        "members": members,
    }
