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

    ``True`` requires a shared rigid block whose Cα RMSD >= ``cfg.p2_rmsd_shared_min``
    (Å), with the blocks covering enough of the shared region to speak for it
    (``shared_block_frac >= cfg.p2_block_frac_min``). Block residues already pass
    a per-residue pLDDT floor and confident PAE in both folds, so no mean-pLDDT
    gate is applied. ``False`` when every shared block is below threshold.
    Returns ``None`` (not evaluable) when:

    - the structure module didn't run / cache is cold (``status`` unusable),
    - the backend produced only a uniform pLDDT fill (``uniform_plddt``),
    - there is no shared region (uORF/altORF/internal) or the diff-region
      alignment is unverified (``rmsd_shared_status`` != ``ok``),
    - either fold has no PAE, or no rigid block of ``StructureConfig.rigid_min_block``
      residues is shared (``rmsd_shared_block_status`` != ``ok``),
    - the shared region is shorter than ``cfg.p2_min_shared_len`` (too noisy),
    - the shared blocks cover too little of the shared region (coverage gate).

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

    covered = ann.get("shared_block_len") or 0
    frac = ann.get("shared_block_frac") or 0.0
    if frac < cfg.p2_block_frac_min:
        return CriterionResult(
            _NAME,
            None,
            f"rigid blocks cover {covered} aa ({frac:.0%}) of the {n} aa shared region; "
            f"need {cfg.p2_block_frac_min:.0%}",
        )

    tm = ann.get("tm_score_shared")
    tm_str = f"{tm:.2f}" if isinstance(tm, (int, float)) else "n/a"
    hits = ann.get("shared_block_hits") or []
    refolded = [h for h in hits if (h.get("rmsd") or 0.0) >= cfg.p2_rmsd_shared_min]
    passed = rmsd >= cfg.p2_rmsd_shared_min
    coverage = (
        f"{len(hits)} shared block(s) covering {covered} aa ({frac:.0%} of {n}); TM-score {tm_str}"
    )
    if refolded:
        where = ", ".join(
            f"isoform {h['pos']}-{h['end']} ({h['rmsd']:.2f} Å, {h['n']} aa)" for h in refolded
        )
        return CriterionResult(
            _NAME,
            passed,
            f"{len(refolded)} of {len(hits)} shared rigid block(s) refold "
            f"(Cα RMSD ≥ {cfg.p2_rmsd_shared_min} Å): {where}; {coverage}",
        )
    return CriterionResult(
        _NAME,
        passed,
        f"no shared rigid block refolds: largest Cα RMSD {rmsd:.2f} Å "
        f"(< {cfg.p2_rmsd_shared_min} Å threshold); {coverage}",
    )
