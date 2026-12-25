r"""Module: Variant Intersection — per-TIS isoform-frame variant calling.

Post-processes the raw variant list attached to a TIS by
:class:`swissisoform.clinical.module.ClinicalModule` and:

1. Re-validates each variant in the *isoform*'s reading frame using the
   TIS's ``orf_exons`` (via
   :meth:`ConsequenceValidator.validate_variants_against_orf`). Writes
   ``isoform_protein_pos`` / ``isoform_aa_ref`` / ``isoform_aa_alt`` /
   ``isoform_consequence`` onto its own copy of each hit; clinical's records
   are left as fetched. This is what makes
   extension-unique-region variants (canonical 5'UTR / intron) actually
   callable as isoform missense / nonsense / frameshift — they are dropped
   by the canonical-CDS-only pass.
2. Tags each hit by genomic membership in the **unique** vs **shared**
   region. Unique is defined per ORF type:
   - extension / uORF / altORF: ``isoform_orf \\ canonical_orf`` (new
     sequence introduced by the isoform).
   - truncation: ``canonical_orf \\ isoform_orf`` (sequence lost from
     canonical). The truncation's unique residues live in canonical-protein
     space; ``isoform_protein_pos`` will be ``None`` for them.
   - separate ORF (uORF / uoORF / altORF / internal / 3'UTR ORF with no
     sequence-verified canonical relationship): the whole ``isoform_orf``.
     It shares no reading frame with the canonical CDS, so a nucleotide it
     overlaps is not a shared residue and there is no shared region.
3. Keeps variants in the transcript's 5'UTR (exonic, upstream of its
   annotated start) and classifies what they do to the starts around them:
   a new upstream ATG (frame and outcome relative to the ORF), a −3 / +4
   Kozak change at the ORF's start and its canonical's, and, for a uORF,
   whether its stop now ends before or runs into the main start
   (:mod:`swissisoform.variantclass`). Needs the transcript skeletons and the
   genome; without them these counts are None and 5'UTR variants are dropped.
4. Drops the rest outside every coding region (canonical ORF ∪ isoform ORF;
   only the isoform ORF for a separate ORF): intronic and beyond-transcript
   variants, counted in ``n_dropped_outside_coding``.

Aggregates: total / unique / shared / pathogenic-in-each, plus the 5'UTR counts.
"""

from __future__ import annotations

import logging
from copy import deepcopy
from typing import Any

from swissisoform import variantclass
from swissisoform.clinical.significance import is_pathogenic
from swissisoform.clinical.validate import ConsequenceValidator
from swissisoform.contract import density_ratio
from swissisoform.coords import coding_offset, first_coding_base, position_in_intervals
from swissisoform.models import (
    ORFType,
    TranscriptCoordinates,
    TranslationInitiationSite,
    is_separate_orf,
    region_split,
)
from swissisoform.modules.initiation_context import kozak_features

logger = logging.getLogger(__name__)

#: ORF types whose stop decides whether they reach the main start.
_UORF_TYPES = (ORFType.UORF, ORFType.UOORF)

#: The 5'UTR counts, None when the transcript could not be built.
_UTR_COUNTS = (
    "n_in_5utr",
    "n_start_gain_extension",
    "n_start_gain_uorf",
    "n_start_gain_overlapping_uorf",
    "n_kozak_change",
    "n_canonical_kozak_change",
    "n_uorf_reaches_main",
    "n_uorf_releases_main",
)


def _is_pathogenic(hit: dict[str, Any]) -> bool:
    """Return True for a Pathogenic / Likely pathogenic call (not Conflicting)."""
    return is_pathogenic(hit.get("clinical_significance"))


class VariantIntersectionModule:
    r"""Per-TIS isoform-frame variant calling + genomic membership tagging.

    Construct with an optional :class:`ConsequenceValidator` so the module
    can re-validate each variant against the TIS's ``orf_exons``. Without a
    validator, the module skips the isoform-frame pass and only does
    membership tagging on whatever canonical-frame fields are already on the
    hits (back-compat path used by unit tests).

    Output dict per TIS:

    - ``hits`` — augmented copies, each with both canonical-frame
      (``protein_pos`` / ``aa_ref`` / ``aa_alt``) and isoform-frame
      (``isoform_protein_pos`` / ``isoform_aa_ref`` / ``isoform_aa_alt``)
      fields, plus ``in_isoform_unique`` / ``in_isoform_shared`` / ``in_isoform``.
    - aggregate counts: ``n_total`` / ``n_in_unique_region`` /
      ``n_in_shared_region`` / ``n_pathogenic_in_unique_region`` /
      ``n_pathogenic_in_shared_region`` / ``n_dropped_outside_coding``.
    - ``summary.unique_space`` — ``"isoform"`` for extensions/uORFs,
      ``"canonical"`` for truncations (which protein space the unique region
      lives in).

    Attributes:
        MODULE_NAME: ``"variant_intersection"``.
        OUTPUT_COLUMNS: Columns produced per TIS.
        SCOPE: ``"C"`` (per-candidate).
    """

    MODULE_NAME: str = "variant_intersection"
    OUTPUT_COLUMNS: list[str] = [
        "variant_intersection_hits",
        "variant_intersection_n_total",
        "variant_intersection_n_in_unique_region",
        "variant_intersection_n_in_shared_region",
        "variant_intersection_n_pathogenic_in_unique_region",
        "variant_intersection_n_pathogenic_in_shared_region",
        "variant_intersection_n_disease_in_unique_region",
        "variant_intersection_n_disease_in_shared_region",
        "variant_intersection_n_gnomad_in_unique_region",
        "variant_intersection_n_gnomad_in_shared_region",
        "variant_intersection_n_dropped_outside_coding",
        *(f"variant_intersection_{c}" for c in _UTR_COUNTS),
        "variant_intersection_unique_region_nt",
        "variant_intersection_shared_region_nt",
        "variant_intersection_gnomad_depletion_ratio",
        "variant_intersection_disease_enrichment_ratio",
        "variant_intersection_summary",
    ]
    SCOPE: str = "C"

    def __init__(
        self,
        validator: ConsequenceValidator | None = None,
        skeletons: dict[str, TranscriptCoordinates] | None = None,
    ) -> None:
        """Initialize with an optional ConsequenceValidator for isoform-frame calls.

        Args:
            validator: Reused across TIS sites; its position-map and
                coding-sequence caches dedupe per-ORF work. When ``None``,
                the module skips isoform-frame validation and only does
                genomic-membership tagging.
            skeletons: Transcript exon skeletons by transcript id. With the
                validator's genome they give each site its transcript's mRNA, which
                the 5'UTR calls need; without them those counts are None.
        """
        self._validator = validator
        self._skeletons = skeletons or {}

    def _transcript(self, site: TranslationInitiationSite) -> dict[str, Any] | None:
        """The site's transcript mRNA, position map and start indices; None if unbuildable."""
        sk = self._skeletons.get(site.transcript_id)
        if self._validator is None or sk is None or not sk.exons:
            return None
        key = ("transcript", site.transcript_id)
        mrna = self._validator.build_coding_sequence_from_orf(
            sk.exons, sk.strand, site.chrom, orf_key=key
        )
        if not mrna:
            return None

        def start(exons: Any) -> int | None:
            first = first_coding_base(exons or [], sk.strand)
            return None if first is None else coding_offset(sk.exons, sk.strand, first)

        site_start = start(site.orf_exons)
        if site_start is None:
            return None
        canonical_start = start(site.canonical_orf_exons)
        return {
            "mrna": mrna,
            "pos_map": self._validator.build_position_map_from_orf(
                sk.exons, sk.strand, orf_key=key
            ),
            "strand": sk.strand,
            "site_start": site_start,
            "canonical_start": canonical_start,
            # The annotated 5'UTR ends at the transcript's own start; a transcript
            # without one has only the ORF's.
            "utr_end": canonical_start if canonical_start is not None else site_start,
        }

    @staticmethod
    def _upstream_effects(
        tx: dict[str, Any], hit: dict[str, Any], uorf: bool
    ) -> tuple[variantclass.MrnaEdit | None, dict[str, Any]]:
        """Splice *hit* into the transcript and name what it does to the starts nearby."""
        edit = variantclass.apply_to_mrna(
            pos_map=tx["pos_map"],
            mrna=tx["mrna"],
            strand=tx["strand"],
            genomic_pos=hit["genomic_pos"],
            ref=str(hit.get("ref") or ""),
            alt=str(hit.get("alt") or ""),
        )
        if not isinstance(edit, variantclass.MrnaEdit):
            return None, {}
        mrna, site_start, can = tx["mrna"], tx["site_start"], tx["canonical_start"]
        out: dict[str, Any] = {}
        for field, start in (("kozak_effect", site_start), ("canonical_kozak_effect", can)):
            if start is None or (field == "canonical_kozak_effect" and start == site_start):
                continue
            change = variantclass.kozak_change(mrna, edit, start)
            if change is not None:
                for side in ("ref", "alt"):
                    w = change[f"{side}_window"]
                    change[f"{side}_hamming_full"] = (
                        kozak_features(w)["kozak_hamming_full"] if w else None
                    )
                out[field] = change
        if uorf and can is not None:
            change = variantclass.uorf_stop_change(mrna, edit, site_start, can)
            if change is not None:
                out["uorf_stop_effect"] = change
        return edit, out

    def annotate_site(self, site: TranslationInitiationSite) -> dict[str, Any]:
        """Augment + filter + tag clinical hits for *site*.

        Args:
            site: A TIS whose ``isoform_annotations['clinical']`` has already
                been populated by :class:`ClinicalModule`. The TIS must also
                carry ``orf_exons`` and ``canonical_orf_exons``; missing
                skeleton → ``status='no_skeleton'`` passthrough.

        Returns:
            Dict described in the class docstring.
        """
        clinical = site.isoform_annotations.get("clinical") or {}
        raw_hits = clinical.get("hits") if isinstance(clinical, dict) else None
        # A copy: the per-site revalidation below must not reach clinical's records,
        # which the gene's canonical and its other ORFs share.
        raw_hits = deepcopy(raw_hits) if isinstance(raw_hits, list) else []

        if not site.orf_exons:
            return self._fallback(raw_hits, status="no_skeleton")

        # ORF-type-aware unique region. For truncations the "unique" coding
        # nucleotides live in canonical (the lost N-term); for everything else
        # they live in the isoform.
        is_truncation = site.orf_type == ORFType.TRUNCATED
        unique_space = "canonical" if is_truncation else "isoform"
        separate_orf = is_separate_orf(site)
        # No missing-skeleton guard: an ORF with no canonical counterpart is
        # entirely unique, which is the right answer for scoring. (The parquet
        # writer takes the opposite view — see ``coords.unique_shared_intervals``.)
        unique, shared = region_split(site)

        # Re-validate every variant in the isoform's reading frame, writing
        # isoform_* fields onto each copied dict. Caches by tis_id so calls
        # for multiple variants on the same TIS reuse the position map and
        # coding sequence.
        if self._validator is not None:
            self._validator.validate_variants_against_orf(
                raw_hits,
                orf_exons=site.orf_exons,
                strand=site.strand,
                chrom=site.chrom,
                orf_key=site.tis_id,
                context=site.tis_id,
                field_prefix="isoform",
            )
            # Per-Tid canonical-frame revalidation: rewrites protein_pos /
            # aa_ref / aa_alt to the per-Tid frame (matching site.canonical_protein)
            # whenever this TIS's canonical ORF placed the variant. Clinical's
            # initial validation used the gene-level canonical transcript, which
            # diverges from per-Tid for FZR1-style cases — that mismatch causes
            # varianteffect's aa-ref guard to trip on shared-body hits because
            # the cached protein is per-Tid while protein_pos is gene-level.
            # No-op when per-Tid canonical == gene-level (most genes).
            if site.canonical_orf_exons:
                self._validator.validate_variants_against_orf(
                    raw_hits,
                    orf_exons=site.canonical_orf_exons,
                    strand=site.strand,
                    chrom=site.chrom,
                    orf_key=(site.tis_id, "canonical"),
                    context=f"{site.tis_id}:canonical",
                    field_prefix=None,
                )

        # A separate ORF's variants are only the ones inside it: a canonical-CDS
        # variant elsewhere is neither unique nor shared for this isoform.
        canonical_orf = [] if separate_orf else (site.canonical_orf_exons or [])

        hits_out: list[dict[str, Any]] = []
        n_unique = 0
        n_shared = 0
        n_path_unique = 0
        n_path_shared = 0
        # Source-separated (§3): gnomAD answers "tolerated in healthy humans?",
        # ClinVar/COSMIC answer "disease-associated?" — opposite meanings, so M2
        # (disease burden) should read the disease counts, not the lumped total.
        n_disease_unique = 0
        n_disease_shared = 0
        n_gnomad_unique = 0
        n_gnomad_shared = 0
        n_scored = 0
        n_dropped_outside = 0
        n_unscored = 0
        tx = self._transcript(site)
        uorf = site.orf_type in _UORF_TYPES
        utr = dict.fromkeys(_UTR_COUNTS, 0) if tx is not None else dict.fromkeys(_UTR_COUNTS)
        if tx is not None and not uorf:
            utr["n_uorf_reaches_main"] = utr["n_uorf_releases_main"] = None

        for hit in raw_hits:
            tagged = hit
            pos = hit.get("genomic_pos")
            if not isinstance(pos, int):
                tagged["in_isoform_unique"] = None
                tagged["in_isoform_shared"] = None
                tagged["in_isoform"] = None
                hits_out.append(tagged)
                n_unscored += 1
                continue

            in_unique = position_in_intervals(pos, unique)
            in_shared = position_in_intervals(pos, shared)
            in_isoform_orf = position_in_intervals(pos, site.orf_exons)
            in_canonical_orf = position_in_intervals(pos, canonical_orf)

            edit, effects = self._upstream_effects(tx, hit, uorf) if tx else (None, {})
            coding = in_isoform_orf or in_canonical_orf or in_unique
            in_5utr = not coding and edit is not None and edit.hi <= tx["utr_end"]
            # Intronic and beyond-transcript variants still go: they touch no start.
            if not (coding or in_5utr):
                n_dropped_outside += 1
                continue

            tagged["in_isoform_unique"] = in_unique
            tagged["in_isoform_shared"] = in_shared
            tagged["in_isoform"] = in_isoform_orf
            if tx is not None:
                tagged["in_5utr"] = in_5utr
                tagged.update(effects)
                utr["n_kozak_change"] += "kozak_effect" in effects
                utr["n_canonical_kozak_change"] += "canonical_kozak_effect" in effects
                stop = effects.get("uorf_stop_effect")
                if stop is not None:
                    reached = stop["ref"] != "ends_before_main"
                    utr["n_uorf_reaches_main"] += not reached
                    utr["n_uorf_releases_main"] += reached
            if in_5utr:
                # Relative to the ORF when the new ATG is upstream of it, else to the
                # canonical start it precedes (a uORF's inter-ORF 5'UTR).
                gains = variantclass.start_gains(tx["mrna"], edit, tx["site_start"])
                relative = "orf"
                if not gains and tx["canonical_start"] is not None:
                    gains = variantclass.start_gains(tx["mrna"], edit, tx["canonical_start"])
                    relative = "canonical"
                for g in gains:
                    g["relative_to"] = relative
                tagged["start_gains"] = gains
                # Validation calls any base off the ORF "intronic"; a 5'UTR base isn't.
                # An indel reaching the start keeps its ORF-frame call (start_lost).
                term = variantclass.UTR5_START_GAIN if gains else variantclass.UTR5_VARIANT
                for field in ("consequence", "isoform_consequence"):
                    if tagged.get(field) in (None, "intronic"):
                        tagged[field] = term
                utr["n_in_5utr"] += 1
                for outcome in {g["outcome"] for g in gains}:
                    utr[f"n_start_gain_{outcome}"] += 1
                hits_out.append(tagged)
                continue

            n_scored += 1
            src = str(hit.get("source")).lower()
            is_disease = src in ("clinvar", "cosmic")
            is_gnomad = src == "gnomad"
            if in_unique:
                n_unique += 1
                if _is_pathogenic(hit):
                    n_path_unique += 1
                if is_disease:
                    n_disease_unique += 1
                if is_gnomad:
                    n_gnomad_unique += 1
            if in_shared:
                n_shared += 1
                if _is_pathogenic(hit):
                    n_path_shared += 1
                if is_disease:
                    n_disease_shared += 1
                if is_gnomad:
                    n_gnomad_shared += 1
            hits_out.append(tagged)

        unique_nt = sum(e - s for s, e in unique)
        shared_nt = sum(e - s for s, e in shared)

        # Per-nt density ratios (unique vs shared). <1 gnomAD depletion = germline
        # variation avoids the unique region (constraint); >1 disease enrichment =
        # disease variants concentrate in the unique region. None when any density
        # denominator is zero/missing (no meaningful ratio).
        gnomad_depletion_ratio = density_ratio(
            n_gnomad_unique, unique_nt, n_gnomad_shared, shared_nt
        )
        disease_enrichment_ratio = density_ratio(
            n_disease_unique, unique_nt, n_disease_shared, shared_nt
        )

        return {
            "hits": hits_out,
            "n_total": len(hits_out),
            "n_in_unique_region": n_unique,
            "n_in_shared_region": n_shared,
            "n_pathogenic_in_unique_region": n_path_unique,
            "n_pathogenic_in_shared_region": n_path_shared,
            # Disease (ClinVar+COSMIC) vs tolerance (gnomAD), per region (§3).
            "n_disease_in_unique_region": n_disease_unique,
            "n_disease_in_shared_region": n_disease_shared,
            "n_gnomad_in_unique_region": n_gnomad_unique,
            "n_gnomad_in_shared_region": n_gnomad_shared,
            "n_dropped_outside_coding": n_dropped_outside,
            **utr,
            "unique_region_nt": unique_nt,
            "shared_region_nt": shared_nt,
            "gnomad_depletion_ratio": gnomad_depletion_ratio,
            "disease_enrichment_ratio": disease_enrichment_ratio,
            "summary": {
                "status": "ok",
                "n_scored": n_scored,
                "n_unscored": n_unscored,
                "unique_region_nt": unique_nt,
                "shared_region_nt": shared_nt,
                "gnomad_depletion_ratio": gnomad_depletion_ratio,
                "disease_enrichment_ratio": disease_enrichment_ratio,
                "unique_space": unique_space,
            },
        }

    @staticmethod
    def _fallback(raw_hits: list[dict[str, Any]], *, status: str) -> dict[str, Any]:
        """Return a "no-intersection-computed" result with flags set to None."""
        hits_out: list[dict[str, Any]] = []
        for hit in raw_hits:
            tagged = hit
            tagged["in_isoform_unique"] = None
            tagged["in_isoform_shared"] = None
            tagged["in_isoform"] = None
            hits_out.append(tagged)
        return {
            "hits": hits_out,
            "n_total": len(raw_hits),
            "n_in_unique_region": None,
            "n_in_shared_region": None,
            "n_pathogenic_in_unique_region": None,
            "n_pathogenic_in_shared_region": None,
            "n_dropped_outside_coding": None,
            **dict.fromkeys(_UTR_COUNTS),
            "unique_region_nt": None,
            "shared_region_nt": None,
            "gnomad_depletion_ratio": None,
            "disease_enrichment_ratio": None,
            "summary": {
                "status": status,
                "n_scored": 0,
                "n_unscored": len(raw_hits),
            },
        }
