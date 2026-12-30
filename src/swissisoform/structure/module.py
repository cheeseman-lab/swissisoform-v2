"""Module: Structure — predicted-structure consumer.

SiteModule that looks up cached Boltz-2 / Chai-1 fold results for both
``canonical_protein`` and ``isoform_protein``, slices diff-region pLDDT,
and (when ``tmtools`` + ``biotite`` are available) computes TM-score,
shared-region RMSD, and extension-to-canonical-body contact count.

Activates P1 (structured extension) when ``plddt_diffregion_mean`` exceeds
``ScoringConfig.p1_plddt_threshold`` (default 0.70 on Boltz-2's 0-1 scale;
AlphaFold-style backends emit 0-100 and would use 70.0). Pure lookup + numpy
at pipeline runtime; GPU folding happens out-of-band via
``scripts/slurm/run_fold.sbatch``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from swissisoform.config import PipelineConfig
from swissisoform.models import TranslationInitiationSite
from swissisoform.structure.compare import (
    compare_confidence,
    compare_structures,
    load_pae,
    pae_region_blocks,
)
from swissisoform.structure.fold import (
    DEFAULT_BACKEND,
    DEFAULT_CACHE_DIR,
    load_cache,
    protein_hash,
)
from swissisoform.structure.rigid import MIN_BLOCK, rigid_blocks, rigid_params
from swissisoform.structure.sse import annotate_sse, classify_elements, sse_elements

logger = logging.getLogger(__name__)


class StructureModule:
    """Predicted-structure annotation module (SiteModule)."""

    MODULE_NAME: str = "structure"
    OUTPUT_COLUMNS: list[str] = [
        "structure_status",
        "structure_backend",
        "structure_plddt_canonical_mean",
        "structure_plddt_isoform_mean",
        "structure_plddt_diffregion_mean",
        "structure_plddt_diffregion_std",
        "structure_plddt_delta_shared",
        "structure_plddt_shared_mean_isoform",
        "structure_plddt_shared_mean_canonical",
        "structure_tm_score",
        "structure_rmsd_global",
        "structure_extension_contacts",
        "structure_rmsd_shared",
        "structure_tm_score_shared",
        "structure_shared_region_len",
        "structure_rmsd_shared_status",
        # Shared-region RMSD per rigid block (structure/rigid.py): each block both
        # folds share is superposed on its own, so domains whose arrangement the
        # model is unsure of are never fitted together. The headline is the max
        # over blocks; the hits give each block's range, size and RMSD.
        "structure_rmsd_shared_block",
        "structure_shared_block_len",
        "structure_shared_block_frac",
        "structure_shared_block_frac_isoform",
        "structure_shared_block_frac_canonical",
        "structure_shared_n_blocks",
        "structure_shared_block_hits",
        "structure_rmsd_shared_block_status",
        "structure_ptm_isoform",
        "structure_ptm_canonical",
        "structure_pae_diff_vs_diff",
        "structure_pae_body_vs_body",
        "structure_pae_diff_vs_body",
        "structure_pae_status",
        # Cache addresses. The fold cache is keyed by sha1 of the protein
        # sequence, but the sequences are not carried downstream (the parquet
        # holds only lengths), so anything reading the cache after the pipeline
        # — the P-category LLM readers, ad-hoc analysis — has no way back to a
        # cache entry from a tis_id. Emitting the hashes here is that bridge;
        # combined with ``structure_backend`` they reconstruct the full path via
        # ``fold.cache_path``. Populated from the sequence alone, so they are
        # present even when nothing has been folded yet.
        "structure_canonical_hash",
        "structure_isoform_hash",
        # Secondary structure, derived from the coordinates via P-SEA. One
        # whole-protein scan, each element tagged region=unique/shared/spans and
        # carrying its own plddt_mean — so a geometrically clean helix through a
        # disordered stretch is distinguishable from a real one. P3 scores on the
        # unique/spans subset; the P3 card lists unique vs shared side by side.
        "structure_sse_status",
        "structure_sse_isoform",
        "structure_sse_canonical",
        "structure_sse_all_elements",
    ]
    SCOPE: str = "C"

    def __init__(
        self,
        config: PipelineConfig,
        *,
        cache_dir: Path | str = DEFAULT_CACHE_DIR,
        backend: str = DEFAULT_BACKEND,
        load_fold: Callable[[str], dict[str, Any] | None] | None = None,
        load_sse: Callable[[str], str | None] | None = None,
        load_blocks: Callable[[str], list[list[int]] | None] | None = None,
    ) -> None:
        """Initialize the module.

        Args:
            config: Pipeline configuration.
            cache_dir: Root cache directory (per-backend subdirs underneath).
            backend: Which backend's cache to read (``"ef2-fast"`` default;
                see :func:`swissisoform.structure.fold.backend_dir`).
            load_fold: ``protein_hash -> load_cache``-shaped dict; default the
                fold cache. Compare passes the ``fold`` layers' reader.
            load_sse: ``protein_hash -> P-SEA string``; default assigns it from
                the fold's CIF. Compare passes the ``sse`` layer's reader.
            load_blocks: ``protein_hash -> rigid blocks``; default splits the
                fold's pLDDT and PAE. Compare passes the ``rigid`` layer's reader.
        """
        self.config = config
        self.cache_dir = Path(cache_dir)
        self.backend = backend
        self._load_fold = load_fold or (lambda h: load_cache(h, self.cache_dir, self.backend))
        self._load_sse = load_sse
        self._load_blocks = load_blocks
        self._rigid = rigid_params(config.structure if config else None)

    def _assign(self, protein: str, entry: dict[str, Any] | None) -> str | None:
        if not entry:
            return None
        if self._load_sse is not None:
            return self._load_sse(protein_hash(protein))
        return annotate_sse(entry.get("cif_path"))

    def _blocks(self, protein: str, entry: dict[str, Any] | None) -> list[list[int]] | None:
        if not entry:
            return None
        if self._load_blocks is not None:
            return self._load_blocks(protein_hash(protein))
        plddt = (entry.get("confidence") or {}).get("plddt")
        return rigid_blocks(plddt, load_pae(entry.get("pae_path")), **self._rigid)

    def _load(self, protein: str) -> dict[str, Any] | None:
        if not protein:
            return None
        return self._load_fold(protein_hash(protein))

    @staticmethod
    def _empty(reason: str = "no_cache") -> dict[str, Any]:
        return {
            "status": reason,
            "backend": None,
            "plddt_canonical_mean": None,
            "plddt_isoform_mean": None,
            "plddt_diffregion_mean": None,
            "plddt_diffregion_std": None,
            "plddt_delta_shared": None,
            "plddt_shared_mean_isoform": None,
            "plddt_shared_mean_canonical": None,
            "tm_score": None,
            "rmsd_global": None,
            "extension_contacts": None,
            "rmsd_shared": None,
            "tm_score_shared": None,
            "shared_region_len": None,
            "rmsd_shared_status": reason,
            "rmsd_shared_block": None,
            "shared_block_len": None,
            "shared_block_frac": None,
            "shared_block_frac_isoform": None,
            "shared_block_frac_canonical": None,
            "shared_n_blocks": None,
            "shared_block_hits": [],
            "rmsd_shared_block_status": reason,
            "ptm_isoform": None,
            "ptm_canonical": None,
            "pae_diff_vs_diff": None,
            "pae_body_vs_body": None,
            "pae_diff_vs_body": None,
            "pae_status": reason,
            "canonical_hash": None,
            "isoform_hash": None,
            "sse_status": reason,
            "sse_isoform": None,
            "sse_canonical": None,
            "sse_all_elements": [],
        }

    @staticmethod
    def _hashes(site: TranslationInitiationSite) -> dict[str, Any]:
        """Fold-cache addresses for this site's two proteins.

        Derived from the sequences alone, so they are emitted whether or not a
        fold exists — a hash with no cache entry is the honest way to say "this
        protein was never folded", which a null hash could not distinguish from
        "no sequence".
        """
        return {
            "canonical_hash": (
                protein_hash(site.canonical_protein) if site.canonical_protein else None
            ),
            "isoform_hash": (protein_hash(site.isoform_protein) if site.isoform_protein else None),
        }

    def annotate_site(self, site: TranslationInitiationSite) -> dict[str, Any]:
        """Compute structure-derived comparison metrics for a single TIS."""
        hashes = self._hashes(site)
        can = self._load(site.canonical_protein)
        iso = self._load(site.isoform_protein)
        if can is None and iso is None:
            return {**self._empty("no_cache"), **hashes}

        can_metrics = (can or {}).get("metrics") or {}
        iso_metrics = (iso or {}).get("metrics") or {}
        can_status = can_metrics.get("status")
        iso_status = iso_metrics.get("status")

        # Surface the worst non-ok status if either side failed; otherwise "ok".
        # Order: too_long > failed > uniform_plddt > ok > partial.
        # uniform_plddt = backend only produced complex_plddt (uniform fill),
        # not per-residue. Downstream criteria (P1) should opt out rather
        # than score against the planted scalar.
        if can_status == "too_long" or iso_status == "too_long":
            status = "too_long"
        elif can_status in ("failed", "oom") or iso_status in ("failed", "oom"):
            status = "failed"
        elif can_status == "uniform_plddt" or iso_status == "uniform_plddt":
            status = "uniform_plddt"
        elif can_metrics and iso_metrics:
            status = "ok"
        else:
            status = "partial"

        out = self._empty(status)
        out.update(hashes)
        out["backend"] = self.backend

        can_plddt = (can or {}).get("confidence", {}).get("plddt") if can else None
        iso_plddt = (iso or {}).get("confidence", {}).get("plddt") if iso else None

        dr = site.diff_region
        conf_metrics = compare_confidence(
            can_plddt,
            iso_plddt,
            diff_isoform_start=getattr(dr, "isoform_start", None) if dr else None,
            diff_isoform_end=getattr(dr, "isoform_end", None) if dr else None,
            diff_canonical_start=getattr(dr, "canonical_start", None) if dr else None,
            diff_canonical_end=getattr(dr, "canonical_end", None) if dr else None,
            orf_type=site.orf_type.value if site.orf_type else None,
        )
        for k, v in conf_metrics.items():
            out[k] = v

        # Structural metrics (TM/RMSD/contacts) — lazy, optional.
        struct_metrics = compare_structures(
            (can or {}).get("cif_path"),
            (iso or {}).get("cif_path"),
            diff_isoform_start=getattr(dr, "isoform_start", None) if dr else None,
            diff_isoform_end=getattr(dr, "isoform_end", None) if dr else None,
            diff_canonical_start=getattr(dr, "canonical_start", None) if dr else None,
            diff_canonical_end=getattr(dr, "canonical_end", None) if dr else None,
            orf_type=site.orf_type.value if site.orf_type else None,
            diff_region_confidence=getattr(dr, "confidence", None) if dr else None,
            isoform_blocks=self._blocks(site.isoform_protein, iso),
            canonical_blocks=self._blocks(site.canonical_protein, can),
            min_block=self._rigid.get("min_block", MIN_BLOCK),
        )
        for k, v in struct_metrics.items():
            out[k] = v

        # Global pTM — the single best "is this fold trustworthy at all" scalar,
        # already cached in metrics.json; qualifies every pLDDT/RMSD/PAE claim.
        out["ptm_isoform"] = iso_metrics.get("ptm") if iso_metrics else None
        out["ptm_canonical"] = can_metrics.get("ptm") if can_metrics else None

        # PAE region blocks — how confidently the diff region is positioned
        # relative to the rest of the fold. Computed on whichever structure
        # CONTAINS the diff region (isoform for extensions/uORFs, canonical for
        # truncations), mirroring the pLDDT diff-region logic.
        for k, v in self._pae_blocks(site, can, iso).items():
            out[k] = v

        for k, v in self._sse(site, can, iso).items():
            out[k] = v

        return out

    @staticmethod
    def _diff_side(
        site: TranslationInitiationSite,
        can: dict[str, Any] | None,
        iso: dict[str, Any] | None,
    ) -> tuple[dict[str, Any] | None, int | None, int | None, str]:
        """The structure CONTAINING the differential region, and its bounds.

        Extensions and separate ORFs add sequence that exists only in the isoform
        fold; truncations remove sequence that exists only in the canonical one.
        Every per-region metric — PAE blocks, secondary structure — must be read
        off the right side or it describes the wrong protein.

        Returns ``(entry, start, end, space)`` with 0-based half-open bounds.
        """
        dr = site.diff_region
        orf = site.orf_type.value if site.orf_type else None
        iso_start = getattr(dr, "isoform_start", None) if dr else None
        can_start = getattr(dr, "canonical_start", None) if dr else None
        truncated = (orf == "truncated") or (iso_start is None and can_start is not None)

        if truncated:
            return can, can_start, getattr(dr, "canonical_end", None) if dr else None, "canonical"
        return iso, iso_start, getattr(dr, "isoform_end", None) if dr else None, "isoform"

    def _pae_blocks(
        self,
        site: TranslationInitiationSite,
        can: dict[str, Any] | None,
        iso: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Compute PAE block means over the structure carrying the diff region."""
        entry, start, end, _ = self._diff_side(site, can, iso)
        pae = load_pae((entry or {}).get("pae_path")) if entry else None
        return pae_region_blocks(pae, start, end)

    def _sse(
        self,
        site: TranslationInitiationSite,
        can: dict[str, Any] | None,
        iso: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Secondary structure over the whole protein, tagged by region.

        Derived from coordinates (P-SEA) rather than predicted, so every element
        carries its own mean pLDDT: without that, a geometrically clean helix
        through a disordered stretch reads identically to a real one. P3 scores
        on the ``unique``/``spans`` subset, requiring both length and confidence.

        The protein is scanned ONCE, whole, and each element classified against
        the differential-region bounds. A window-scoped scan (the former
        ``sse_diff_elements``) was wrong twice over: it truncated any element
        crossing the boundary to the part inside, and — because ``sse_elements``
        applies its per-type length floors AFTER clipping — dropped one entirely
        when the clipped remainder fell below the floor. That turned CBX1's 7 aa
        strand into 3 aa and made EIF2B1's 14 aa helix at pLDDT 0.97 vanish, so
        the region read as structureless.
        """
        out: dict[str, Any] = {
            "sse_status": "no_structure",
            "sse_isoform": None,
            "sse_canonical": None,
            "sse_all_elements": [],
        }
        sse_iso = self._assign(site.isoform_protein, iso)
        sse_can = self._assign(site.canonical_protein, can)
        out["sse_isoform"] = sse_iso
        out["sse_canonical"] = sse_can

        entry, start, end, space = self._diff_side(site, can, iso)
        sse = sse_iso if space == "isoform" else sse_can
        if not sse or entry is None:
            return out
        if start is None or end is None:
            out["sse_status"] = "no_diff_region"
            return out

        plddt = (entry.get("confidence") or {}).get("plddt")
        out.update(
            sse_status="ok",
            # diff bounds are 0-based half-open; sse_elements is 1-based inclusive.
            sse_all_elements=classify_elements(
                sse_elements(sse, plddt),
                diff_start=int(start) + 1,
                diff_end=int(end),
            ),
        )
        return out
