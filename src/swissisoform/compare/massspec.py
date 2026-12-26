"""Mass spec in compare: an ORF's diagnostic, unique and validated peptides (D3).

Moved from the module: the result depends on the ORF (its type, differential
region and canonical), not on the protein alone.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from swissisoform.contract import ORFType
from swissisoform.evidence.d3_mass_spec.massspec import (
    diagnostic_peptides,
    is_searchable,
    tryptic_digest,
)
from swissisoform.models import DifferentialRegion

logger = logging.getLogger(__name__)


class MassSpecCompare:
    """Mass spec for one protein against its ORF: diagnostic, unique, validated peptides.

    The ``massspec`` layers hold each protein's tryptic digest and PepQuery's
    confident PSMs; this keeps the ORF logic. For an isoform: its digest scoped to
    the diagnostic region (``diagnostic_peptides``), each peptide marked unique
    when absent from its canonical's digest and validated when PepQuery's matches
    for the gene are reproduced (``is_reproduced``); a match short of that keeps its
    PSM metrics as a possible match. A canonical (no ``canonical_protein``) gets its
    whole digest with ``unique_to_isoform`` None. Called by the pipeline like a protein module.
    """

    MODULE_NAME: str = "massspec"
    OUTPUT_COLUMNS: list[str] = ["massspec_hits", "massspec_summary"]
    SCOPE: str = "C"

    def __init__(
        self,
        validated_peptides: dict[str, dict[str, dict[str, Any]]]
        | dict[str, set[str]]
        | None = None,
        digest: Callable[[str], list[dict[str, Any]]] = tryptic_digest,
    ) -> None:
        """Hold PepQuery's validated peptides and the source of each protein's digest.

        Args:
            validated_peptides: ``gene_name -> {peptide: {hyperscore, pvalue,
                n_psms, reproduced}}`` for every gene whose peptides were searched (the shape
                :func:`precompute_pepquery` and the ``psms`` layer give). A legacy
                ``gene_name -> set[peptide]`` mapping is also accepted for
                membership-only validation (per-PSM metrics then report as None).
            digest: ``protein -> tryptic peptides``; the workflow reads the
                ``massspec/peptides`` layer, ``run.py`` digests inline.
        """
        self.validated_peptides = validated_peptides or {}
        self._digest = digest

    def annotate(
        self,
        protein: str,
        canonical_protein: str | None = None,
        gene_name: str | None = None,
        orf_type: ORFType | None = None,
        diff_region: DifferentialRegion | None = None,
    ) -> dict[str, Any]:
        """Compute mass spectrometry annotations for a protein.

        When *canonical_protein* is ``None`` (unknown), ``unique_to_isoform``
        is set to ``None`` for every peptide — NOT ``False`` — because we
        cannot tell whether a peptide is unique without the canonical digest.
        Summary ``unique_peptides`` is also ``None`` in that case.

        Args:
            protein: Isoform protein sequence.
            canonical_protein: Canonical protein sequence for uniqueness
                comparison. ``None`` means "unknown" (output will not claim
                uniqueness). Empty string is treated as unknown.
            gene_name: Gene name for PepQuery result lookup. ``None``/empty
                means "unknown" (no validation performed).
            orf_type: ORF type of the isoform. When provided, the isoform digest
                is scoped to the diagnostic region (extension / N-terminal start)
                and Met-excised (NME) variants are emitted. ``None`` (the
                canonical call and legacy callers) digests the whole protein.
            diff_region: Differential-region coordinates, used to scope the
                extension digest. Ignored when ``orf_type`` is ``None``.

        Returns:
            Dict with keys 'hits' (list of peptide dicts) and 'summary' (stats dict).
        """
        isoform_peptides = diagnostic_peptides(
            self._digest(protein) if protein else [], orf_type=orf_type, diff_region=diff_region
        )

        # Normalize missing values — empty string is treated as "unknown"
        canonical_known = bool(canonical_protein)
        gene_known = bool(gene_name)

        if not canonical_known:
            logger.debug(
                "MassSpec.annotate called without canonical_protein — "
                "unique_to_isoform will be None (unknown) for every peptide"
            )

        # pepquery_run is True only when a validated-peptide cache was
        # provided at init *and* contains an entry for this gene.  An
        # empty cache means PepQuery2 was never precomputed — downstream
        # consumers (scoring D3) should treat ``validated_peptides == 0``
        # as "cannot evaluate" rather than "no evidence".
        pepquery_run = gene_known and gene_name in self.validated_peptides

        if not isoform_peptides:
            return {
                "hits": [],
                "summary": {
                    "total_peptides": 0,
                    "unique_peptides": 0 if canonical_known else None,
                    "validated_peptides": 0 if pepquery_run else None,
                    "possible_peptides": 0 if pepquery_run else None,
                    "min_peptide_length": None,
                    "max_peptide_length": None,
                    "pepquery_run": pepquery_run,
                    "best_hyperscore": None,
                    "min_pvalue": None,
                    "total_psms": None,
                },
            }

        # Build canonical peptide set for uniqueness check
        canonical_pep_seqs: set[str] = set()
        if canonical_known:
            canonical_digested = self._digest(canonical_protein)
            canonical_pep_seqs = {p["peptide"] for p in canonical_digested}

        # Get matched peptides for this gene.  Only non-empty when PepQuery2
        # has actually been precomputed for this gene.  New callers pass a
        # ``{peptide: {hyperscore, pvalue, n_psms, reproduced}}`` map; legacy callers (older
        # tests) may pass a bare ``set`` — both support ``in`` membership, and
        # the per-PSM metrics are read only when a dict is present.
        gene_validated: Any = self.validated_peptides.get(gene_name, {}) if gene_known else {}

        # Annotate each peptide
        hits: list[dict[str, Any]] = []
        unique_count = 0
        validated_count = 0
        possible_count = 0

        for pep in isoform_peptides:
            # unique is None (unknown) when canonical is missing — NOT False
            if canonical_known:
                unique = pep["peptide"] not in canonical_pep_seqs
            else:
                unique = None

            # validated is None (unknown) when PepQuery2 was never
            # precomputed for this gene — NOT False.  False would wrongly
            # claim evidence absence when we simply haven't searched.
            matched = pep["peptide"] in gene_validated
            has_metrics = matched and isinstance(gene_validated, dict)
            psm = gene_validated[pep["peptide"]] if has_metrics else None
            if pepquery_run and is_searchable(pep["peptide"]):
                validated = matched if psm is None else psm["reproduced"]
            else:
                validated = None

            if unique is True:
                unique_count += 1
            # Scoped to unique peptides, matching D3's numerator exactly (which
            # requires unique_to_isoform AND validated). Counting every validated
            # peptide let a validated non-unique one — a junction-variant peptide
            # the canonical also produces — inflate the site headline above both
            # the unique total and the score it claims to summarise.
            if unique is True and validated is True:
                validated_count += 1
            elif unique is True and matched:
                possible_count += 1

            # The metrics are kept for a possible match too: best hyperscore,
            # most-significant p-value, and the number of spectra that matched it.
            hits.append(
                {
                    "peptide": pep["peptide"],
                    "pos": pep["pos"],
                    "end": pep["end"],
                    "length": pep["length"],
                    "unique_to_isoform": unique,
                    "validated": validated,
                    "nme": pep.get("nme", False),
                    "pepquery_hyperscore": psm.get("hyperscore") if psm else None,
                    "pepquery_pvalue": psm.get("pvalue") if psm else None,
                    "pepquery_n_psms": psm.get("n_psms") if psm else None,
                }
            )

        lengths = [h["length"] for h in hits]
        # Whole-protein confidence roll-up over the matched peptides.
        psm_scores = [
            h["pepquery_hyperscore"] for h in hits if h["pepquery_hyperscore"] is not None
        ]
        psm_pvals = [h["pepquery_pvalue"] for h in hits if h["pepquery_pvalue"] is not None]
        psm_counts = [h["pepquery_n_psms"] for h in hits if h["pepquery_n_psms"] is not None]
        summary = {
            "total_peptides": len(hits),
            "unique_peptides": unique_count if canonical_known else None,
            # Unique-scoped, so None (unknown) — never 0 — when the canonical is
            # missing and uniqueness itself is unknown, mirroring unique_peptides.
            "validated_peptides": (validated_count if (pepquery_run and canonical_known) else None),
            "possible_peptides": (possible_count if (pepquery_run and canonical_known) else None),
            "min_peptide_length": min(lengths),
            "max_peptide_length": max(lengths),
            "pepquery_run": pepquery_run,
            "best_hyperscore": max(psm_scores) if psm_scores else None,
            "min_pvalue": min(psm_pvals) if psm_pvals else None,
            "total_psms": sum(psm_counts) if psm_counts else None,
        }

        return {"hits": hits, "summary": summary}


__all__ = ["MassSpecCompare"]
