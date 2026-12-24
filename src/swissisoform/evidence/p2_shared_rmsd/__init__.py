"""P2 — shared-region structural change. Plumbing: swissisoform.structure.

The shared region is the amino-acid sequence retained in both the isoform and
its canonical protein (canonical body for an extension; post-truncation body for
a truncation). Folded in both contexts it normally comes out nearly identical, so
its Cα backbone RMSD ≈ 0. The rare case where the extension/truncation
*reorganizes* how the retained region folds — an elevated shared-region RMSD — is
the functional signal this criterion scores.

Metric produced by ``StructureModule`` via ``compare_structures``: the shared
region is split into the rigid blocks both folds agree on (pLDDT floor, then PAE
communities, per structure: ``structure.rigid``), each block is Kabsch-superposed
on its own, and the score is the largest per-block RMSD. One rigid fit across
domains whose arrangement the model is unsure of measures that uncertainty, not a
refold. Descriptive companion ``tm_score_shared`` rides along in the reason string.
"""

from __future__ import annotations

from swissisoform.config import ScoringConfig
from swissisoform.evidence.common import CriterionResult, _annotation
from swissisoform.models import TranslationInitiationSite

_NAME = "P2_shared_structural_change"


def score(site: TranslationInitiationSite, cfg: ScoringConfig) -> CriterionResult:
    """P2: the retained (shared) region folds significantly differently.

    ``True`` requires the shared region to be confidently folded in BOTH
    structures (min per-side mean pLDDT >= ``cfg.p2_plddt_min``) AND a shared
    rigid block whose Cα RMSD >= ``cfg.p2_rmsd_shared_min`` (Å). ``False`` when
    every shared block is below threshold. Returns ``None`` (not evaluable) when:

    - the structure module didn't run / cache is cold (``status`` unusable),
    - the backend produced only a uniform pLDDT fill (``uniform_plddt``),
    - there is no shared region (uORF/altORF/internal) or the diff-region
      alignment is unverified (``rmsd_shared_status`` != ``ok``),
    - either fold has no PAE, or no rigid block of ``StructureConfig.rigid_min_block``
      residues is shared (``rmsd_shared_block_status`` != ``ok``),
    - the shared region is shorter than ``cfg.p2_min_shared_len`` (too noisy),
    - the shared region is not confidently folded (low pLDDT).

    A low-confidence floppy loop must not masquerade as a structural change, so
    those cases are ``None`` rather than a misleading ``True``/``False``.
    """
    ann = _annotation(site, "structure")
    if ann is None:
        return CriterionResult(_NAME, None, "structure annotation missing")

    # Overall structure status gates the same failure modes as P1 (uniform_plddt
    # gives a planted scalar pLDDT that would defeat the confidence gate).
    status = ann.get("status")
    if status in ("no_cache", "too_long", "failed", "uniform_plddt", "partial"):
        return CriterionResult(_NAME, None, f"structure status={status}")

    rmsd_status = ann.get("rmsd_shared_block_status")
    rmsd = ann.get("rmsd_shared_block")
    if rmsd_status != "ok" or rmsd is None:
        return CriterionResult(
            _NAME, None, f"shared-region block RMSD not computed (status={rmsd_status})"
        )

    n = ann.get("shared_region_len")
    if n is None or n < cfg.p2_min_shared_len:
        return CriterionResult(
            _NAME, None, f"shared region too short ({n} < {cfg.p2_min_shared_len} aa)"
        )

    plddt_iso = ann.get("plddt_shared_mean_isoform")
    plddt_can = ann.get("plddt_shared_mean_canonical")
    if plddt_iso is None or plddt_can is None:
        return CriterionResult(_NAME, None, "shared-region pLDDT unavailable")
    plddt = min(plddt_iso, plddt_can)
    if plddt < cfg.p2_plddt_min:
        return CriterionResult(
            _NAME,
            None,
            f"shared region not confidently folded "
            f"(min pLDDT {plddt:.2f} < {cfg.p2_plddt_min})",
        )

    tm = ann.get("tm_score_shared")
    tm_str = f"{tm:.2f}" if isinstance(tm, (int, float)) else "n/a"
    hits = ann.get("shared_block_hits") or []
    top = max(hits, key=lambda h: h.get("rmsd") or 0.0, default=None)
    where = f" at isoform {top['pos']}-{top['end']} ({top['n']} aa)" if top else ""
    frac = ann.get("shared_block_frac")
    frac_str = f"{frac:.0%}" if isinstance(frac, (int, float)) else "n/a"
    passed = rmsd >= cfg.p2_rmsd_shared_min
    rel = "≥" if passed else "<"
    return CriterionResult(
        _NAME,
        passed,
        f"largest rigid-block Cα RMSD {rmsd:.2f} Å{where} ({rel} {cfg.p2_rmsd_shared_min} Å "
        f"threshold); {ann.get('shared_n_blocks')} shared block(s) covering {frac_str} of "
        f"{n} aa; TM-score {tm_str}, min shared pLDDT {plddt:.2f}",
    )
