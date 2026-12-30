"""Structure comparison metrics — pLDDT-derived (numpy) + structural (lazy).

Two layers:

- :func:`compare_confidence` — pure pLDDT arithmetic. Diff-region mean,
  shared-region delta, per-region std. Pure-Python / numpy, no heavy
  deps. Always available, always testable.
- :func:`compare_structures` — TM-score, backbone RMSD over shared
  residues, extension↔canonical contact count. Requires ``tmtools`` +
  ``biotite``; imports lazy so the main pipeline env can stay light.
  Each metric returns ``None`` when the dep is missing.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Diff-region confidence tiers whose sequence relationship is verified well
# enough to pair shared-region residues 1:1 for a strict RMSD. "initiator_met"
# is a truncation with a single-residue Met substitution at the start — the
# shared suffix is residue-exact, so it pairs cleanly (the leading M is dropped
# by suffix-alignment below). The fallback tiers ("length_fallback",
# "whole_isoform_fallback") are NOT residue-aligned, so a positional Cα pairing
# over them would be meaningless.
_VERIFIED_DIFF_CONF = {"exact", "tail_verified", "initiator_met"}


def _slice_indices(
    n: int, lo: int | None, hi: int | None
) -> list[int]:
    """0-based half-open slice clamped to [0, n)."""
    if lo is None or hi is None:
        return []
    a = max(0, int(lo))
    b = min(n, int(hi))
    if a >= b:
        return []
    return list(range(a, b))


def _mean(xs: list[float]) -> float | None:
    return (sum(xs) / len(xs)) if xs else None


def _std(xs: list[float]) -> float | None:
    if not xs:
        return None
    import math

    m = sum(xs) / len(xs)
    return math.sqrt(sum((v - m) ** 2 for v in xs) / len(xs))


def compare_confidence(
    canonical_plddt: list[float] | None,
    isoform_plddt: list[float] | None,
    *,
    diff_isoform_start: int | None,
    diff_isoform_end: int | None,
    diff_canonical_start: int | None,
    diff_canonical_end: int | None,
    orf_type: str | None = None,
) -> dict[str, Any]:
    """Compute pLDDT-derived comparison metrics.

    Args:
        canonical_plddt: Per-residue pLDDT over the canonical protein. Scale
            matches the upstream backend — Boltz-2 emits 0-1 (the default in
            this pipeline); AlphaFold-style backends emit 0-100. Returned
            means inherit the input scale.
        isoform_plddt: Per-residue pLDDT over the isoform protein, same scale.
        diff_isoform_start: 0-based half-open diff-region start in isoform coords.
        diff_isoform_end: 0-based half-open diff-region end in isoform coords.
        diff_canonical_start: 0-based half-open diff-region start in canonical coords.
        diff_canonical_end: 0-based half-open diff-region end in canonical coords.
        orf_type: ORFType.value (used to pick which protein space carries
            the unique region for truncations).

    Returns:
        Dict with ``plddt_diffregion_mean``, ``plddt_diffregion_std``,
        ``plddt_canonical_mean``, ``plddt_isoform_mean``,
        ``plddt_delta_shared``. Any field is ``None`` when inputs don't
        support it.
    """
    out: dict[str, Any] = {
        "plddt_canonical_mean": _mean(canonical_plddt or []),
        "plddt_isoform_mean": _mean(isoform_plddt or []),
        "plddt_diffregion_mean": None,
        "plddt_diffregion_std": None,
        "plddt_delta_shared": None,
        "plddt_shared_mean_isoform": None,
        "plddt_shared_mean_canonical": None,
    }

    truncated = (orf_type == "truncated") or (
        diff_isoform_start is None and diff_canonical_start is not None
    )

    if truncated and canonical_plddt:
        idx = _slice_indices(
            len(canonical_plddt), diff_canonical_start, diff_canonical_end
        )
        diff_vals = [canonical_plddt[i] for i in idx]
        out["plddt_diffregion_mean"] = _mean(diff_vals)
        out["plddt_diffregion_std"] = _std(diff_vals)
    elif (not truncated) and isoform_plddt:
        idx = _slice_indices(len(isoform_plddt), diff_isoform_start, diff_isoform_end)
        diff_vals = [isoform_plddt[i] for i in idx]
        out["plddt_diffregion_mean"] = _mean(diff_vals)
        out["plddt_diffregion_std"] = _std(diff_vals)

    # Shared-region delta — extension and truncation differ in which
    # protein space is "complete". Using the isoform protein as anchor is
    # natural for extensions; for truncations it is the canonical.
    if isoform_plddt and canonical_plddt:
        # Shared region shares the C-terminus for both events; take the last `n`
        # of each side so a leading isoform-unique residue (e.g. an initiator-Met
        # substitution on a truncation) is excluded, matching the RMSD pairing.
        if not truncated and diff_isoform_end is not None:
            iso_shared = isoform_plddt[diff_isoform_end:]
            # Pair against canonical shared region (entirety, since
            # extensions don't lose any canonical residues).
            can_shared = canonical_plddt
            n = min(len(iso_shared), len(can_shared))
            if n > 0:
                iso_m = sum(iso_shared[len(iso_shared) - n :]) / n
                can_m = sum(can_shared[len(can_shared) - n :]) / n
                out["plddt_delta_shared"] = iso_m - can_m
                out["plddt_shared_mean_isoform"] = iso_m
                out["plddt_shared_mean_canonical"] = can_m
        elif truncated and diff_canonical_end is not None:
            iso_shared = isoform_plddt
            can_shared = canonical_plddt[diff_canonical_end:]
            n = min(len(iso_shared), len(can_shared))
            if n > 0:
                iso_m = sum(iso_shared[len(iso_shared) - n :]) / n
                can_m = sum(can_shared[len(can_shared) - n :]) / n
                out["plddt_delta_shared"] = iso_m - can_m
                out["plddt_shared_mean_isoform"] = iso_m
                out["plddt_shared_mean_canonical"] = can_m

    return out


def load_pae(path: Path | str | None) -> Any | None:
    """Load an ``L×L`` PAE matrix from ``pae.npy``; ``None`` if absent/unreadable.

    The fold cache stores PAE as float16 for the (few) entries folded with PAE
    capture; older entries have no ``pae.npy`` and this returns ``None``.
    """
    if not path:
        return None
    try:
        import numpy as np

        return np.load(str(path))
    except Exception as exc:  # noqa: BLE001
        logger.debug("failed to load PAE %s: %s", path, exc)
        return None


def pae_region_blocks(
    pae: Any,
    diff_start: int | None,
    diff_end: int | None,
) -> dict[str, Any]:
    """Mean PAE within/between the differential region and the rest of the fold.

    Partitions residues ``[0, L)`` into the differential region
    ``[diff_start, diff_end)`` and the body (everything else) and reports the
    mean PAE per block pair. PAE is asymmetric (``PAE[i, j]`` is the expected
    error at residue ``j`` when the structure is aligned on residue ``i``), so
    the inter-block value averages BOTH off-diagonal rectangles
    (diff→body and body→diff).

    Args:
        pae: ``L×L`` PAE matrix (ndarray/list) for the structure that CONTAINS
            the diff region — isoform fold for extensions/uORFs, canonical fold
            for truncations. ``None`` → ``pae_status='no_pae'``.
        diff_start: 0-based half-open diff-region start in that structure's coords.
        diff_end: 0-based half-open diff-region end.

    Returns:
        ``pae_diff_vs_diff`` (is the added/lost segment internally rigid?),
        ``pae_body_vs_body`` (baseline fold confidence), ``pae_diff_vs_body``
        (the headline — how confidently the diff region is placed relative to
        the fold; high = dangling, low = docked), and ``pae_status`` ∈
        ``ok | no_body | no_diff_region | no_pae``. A uORF/altORF whose diff
        region is the whole isoform has no body → ``no_body`` with only
        ``pae_diff_vs_diff`` filled.
    """
    out: dict[str, Any] = {
        "pae_diff_vs_diff": None,
        "pae_body_vs_body": None,
        "pae_diff_vs_body": None,
        "pae_status": "no_pae",
    }
    if pae is None:
        return out
    try:
        import numpy as np

        m = np.asarray(pae, dtype=float)
    except Exception as exc:  # noqa: BLE001
        logger.debug("PAE not array-like: %s", exc)
        return out
    if m.ndim != 2 or m.shape[0] != m.shape[1] or m.shape[0] == 0:
        return out

    import numpy as np

    length = m.shape[0]
    diff = _slice_indices(length, diff_start, diff_end)
    if not diff:
        out["pae_status"] = "no_diff_region"
        return out
    diff_set = set(diff)
    body = [i for i in range(length) if i not in diff_set]

    d = np.asarray(diff, dtype=int)
    out["pae_diff_vs_diff"] = float(m[np.ix_(d, d)].mean())
    if not body:
        out["pae_status"] = "no_body"
        return out
    b = np.asarray(body, dtype=int)
    out["pae_body_vs_body"] = float(m[np.ix_(b, b)].mean())
    db = m[np.ix_(d, b)]
    bd = m[np.ix_(b, d)]
    out["pae_diff_vs_body"] = float((db.sum() + bd.sum()) / (db.size + bd.size))
    out["pae_status"] = "ok"
    return out


# ---------------------------------------------------------------------------
# Structural metrics (lazy: tmtools, biotite)
# ---------------------------------------------------------------------------


def _try_load_structure(path: Path) -> Any | None:
    """Load a CIF/PDB into a biotite AtomArray; ``None`` if biotite missing."""
    try:
        from biotite.structure.io.pdbx import CIFFile, get_structure
    except Exception:
        return None

    try:
        cif = CIFFile.read(str(path))
        # Boltz / Chai both write a single model; take model 1.
        struct = get_structure(cif, model=1)
        return struct
    except Exception as exc:  # noqa: BLE001
        logger.debug("biotite failed to load %s: %s", path, exc)
        return None


def _ca_coords_and_seq(struct: Any) -> tuple[Any, str] | None:
    """Return (CA xyz array, single-letter sequence) for a chain."""
    try:
        import numpy as np

        ca_mask = (struct.atom_name == "CA") & (struct.element == "C")
        ca = struct[ca_mask]
        if len(ca) == 0:
            return None
        # Single-letter sequence from 3-letter residue names.
        from biotite.sequence import ProteinSequence

        try:
            seq = ProteinSequence(
                ProteinSequence.convert_letter_3to1(r) for r in ca.res_name
            )
            seq_str = str(seq)
        except Exception:
            # Fallback: unknown residues get X.
            seq_str = "".join(
                ProteinSequence.convert_letter_3to1(r) if r in {
                    "ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
                    "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL",
                } else "X"
                for r in ca.res_name
            )
        return np.asarray(ca.coord), seq_str
    except Exception as exc:  # noqa: BLE001
        logger.debug("CA extraction failed: %s", exc)
        return None


def _kabsch_rmsd(p: Any, q: Any) -> float | None:
    """RMSD of two equal-length Cα point sets after optimal (Kabsch) superposition.

    ``p`` and ``q`` are ``(n, 3)`` coordinate arrays whose rows are already in
    1:1 correspondence. Returns the minimum-RMSD over all rigid rotations +
    translations (centroids removed, rotation from the SVD of the covariance),
    or ``None`` when the inputs are malformed / numpy is unavailable.
    """
    try:
        import numpy as np

        P = np.asarray(p, dtype=float)
        Q = np.asarray(q, dtype=float)
        if P.shape != Q.shape or P.ndim != 2 or P.shape[1] != 3 or P.shape[0] == 0:
            return None
        Pc = P - P.mean(axis=0)
        Qc = Q - Q.mean(axis=0)
        h = Pc.T @ Qc
        u, _s, vt = np.linalg.svd(h)
        # Correct for a reflection so R is a proper rotation (det +1).
        d = 1.0 if np.linalg.det(vt.T @ u.T) >= 0 else -1.0
        rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
        p_aligned = (rot @ Pc.T).T
        diff = p_aligned - Qc
        return float(np.sqrt((diff ** 2).sum() / P.shape[0]))
    except Exception as exc:  # noqa: BLE001
        logger.debug("kabsch rmsd failed: %s", exc)
        return None


def shared_block_rmsd(
    iso_xyz: Any,
    can_xyz: Any,
    iso_idx: Any,
    can_idx: Any,
    iso_blocks: list[list[int]],
    can_blocks: list[list[int]],
    *,
    min_block: int,
) -> dict[str, Any]:
    """Cα RMSD of each rigid block the two structures share, each superposed alone.

    The shared region's residues are paired 1:1 (``iso_idx[t]`` ↔ ``can_idx[t]``,
    0-based indices into each full protein). A pair belongs to the block formed
    by its isoform block and its canonical block; every such intersection of at
    least ``min_block`` pairs is superposed on its own. Residues are chosen from
    each structure's own blocks, never from the coordinates being compared.

    Returns:
        ``rmsd_shared_block`` (max over blocks), ``shared_block_len`` (pairs
        compared), ``shared_block_frac`` (of the shared region),
        ``shared_block_frac_isoform`` / ``shared_block_frac_canonical`` (the
        shared region's fraction in any block of that side's fold alone: context
        for a domain confident in one fold only, not used by P2),
        ``shared_n_blocks``, ``shared_block_hits`` (one per block: isoform
        ``pos``/``end`` and canonical ``canonical_pos``/``canonical_end``,
        1-based inclusive, ``n``, ``rmsd``), and ``rmsd_shared_block_status``
        (``ok`` | ``no_rigid_block``).
    """
    import numpy as np

    iso_idx = np.asarray(iso_idx, dtype=int)
    can_idx = np.asarray(can_idx, dtype=int)
    label_iso = {r: k for k, b in enumerate(iso_blocks) for r in b}
    label_can = {r: k for k, b in enumerate(can_blocks) for r in b}
    groups: dict[tuple[int, int], list[int]] = {}
    for t, (i, c) in enumerate(zip(iso_idx.tolist(), can_idx.tolist())):
        if i in label_iso and c in label_can:
            groups.setdefault((label_iso[i], label_can[c]), []).append(t)
    sides = {
        "shared_block_frac_isoform": sum(i in label_iso for i in iso_idx.tolist()) / len(iso_idx),
        "shared_block_frac_canonical": sum(c in label_can for c in can_idx.tolist()) / len(can_idx),
    }

    hits = []
    for ts in groups.values():
        if len(ts) < min_block:
            continue
        rmsd = _kabsch_rmsd(iso_xyz[iso_idx[ts]], can_xyz[can_idx[ts]])
        if rmsd is None:
            continue
        hits.append(
            {
                "pos": int(iso_idx[ts].min()) + 1,
                "end": int(iso_idx[ts].max()) + 1,
                "canonical_pos": int(can_idx[ts].min()) + 1,
                "canonical_end": int(can_idx[ts].max()) + 1,
                "n": len(ts),
                "rmsd": rmsd,
            }
        )
    hits.sort(key=lambda h: h["pos"])
    if not hits:
        return {
            "rmsd_shared_block": None,
            "shared_block_len": None,
            "shared_block_frac": None,
            **sides,
            "shared_n_blocks": 0,
            "shared_block_hits": [],
            "rmsd_shared_block_status": "no_rigid_block",
        }
    n = sum(h["n"] for h in hits)
    return {
        "rmsd_shared_block": max(h["rmsd"] for h in hits),
        "shared_block_len": n,
        "shared_block_frac": n / len(iso_idx),
        **sides,
        "shared_n_blocks": len(hits),
        "shared_block_hits": hits,
        "rmsd_shared_block_status": "ok",
    }


def compare_structures(
    canonical_cif: Path | None,
    isoform_cif: Path | None,
    *,
    diff_isoform_start: int | None = None,
    diff_isoform_end: int | None = None,
    diff_canonical_start: int | None = None,
    diff_canonical_end: int | None = None,
    orf_type: str | None = None,
    diff_region_confidence: str | None = None,
    contact_distance: float = 8.0,
    isoform_blocks: list[list[int]] | None = None,
    canonical_blocks: list[list[int]] | None = None,
    min_block: int = 20,
) -> dict[str, Any]:
    """Compute TM-score, shared-region RMSD, and extension contacts.

    Pure scalars. Returns all-``None`` payload when files missing or deps
    unavailable — caller decides whether that's a soft failure.

    Args:
        canonical_cif: Path to the canonical protein's predicted CIF.
        isoform_cif: Path to the isoform protein's predicted CIF.
        diff_isoform_start: Diff-region start in isoform coords (extension contacts).
        diff_isoform_end: Diff-region end in isoform coords.
        diff_canonical_start: Diff-region start in canonical coords (truncations).
        diff_canonical_end: Diff-region end in canonical coords (truncations).
        orf_type: ``ORFType.value``. Only ``"extended"`` / ``"truncated"`` have a
            shared region; every other type has none → ``rmsd_shared`` undefined.
        diff_region_confidence: ``DifferentialRegion.confidence``. The shared-
            region RMSD is only computed for the residue-verified tiers
            (``exact`` / ``tail_verified``); the fallback tiers aren't aligned.
        contact_distance: Cα-Cα distance threshold (Å) for contacts.
        isoform_blocks: The isoform's rigid blocks (``structure.rigid``), 0-based
            residue indices; ``None`` when it has no PAE.
        canonical_blocks: The canonical's rigid blocks, likewise.
        min_block: Fewest residue pairs a shared block needs to be compared.

    Returns:
        Dict with ``tm_score``, ``rmsd_global``, ``extension_contacts`` and the
        shared-region metrics ``rmsd_shared`` (strict Cα RMSD, Kabsch-superposed
        on the shared residues only), ``tm_score_shared`` (length-normalized
        companion), ``shared_region_len``, and ``rmsd_shared_status``
        (``ok | no_cache | no_shared_region | unverified_alignment``). The
        ``rmsd_global`` is the tm-align global alignment RMSD over BOTH proteins,
        NOT a shared-residue-only RMSD — ``rmsd_shared`` is the strict one.
        The block metrics (``shared_block_rmsd``) carry their own status, which
        adds ``no_pae`` and ``no_rigid_block`` to ``rmsd_shared_status``'s.
    """
    out: dict[str, Any] = {
        "tm_score": None,
        "rmsd_global": None,
        "extension_contacts": None,
        "rmsd_shared": None,
        "tm_score_shared": None,
        "shared_region_len": None,
        "rmsd_shared_status": "no_cache",
        "rmsd_shared_block": None,
        "shared_block_len": None,
        "shared_block_frac": None,
        "shared_block_frac_isoform": None,
        "shared_block_frac_canonical": None,
        "shared_n_blocks": None,
        "shared_block_hits": [],
        "rmsd_shared_block_status": "no_cache",
    }
    if canonical_cif is None or isoform_cif is None:
        return out
    if not Path(canonical_cif).exists() or not Path(isoform_cif).exists():
        return out

    can_struct = _try_load_structure(Path(canonical_cif))
    iso_struct = _try_load_structure(Path(isoform_cif))
    if can_struct is None or iso_struct is None:
        return out

    can_pair = _ca_coords_and_seq(can_struct)
    iso_pair = _ca_coords_and_seq(iso_struct)
    if can_pair is None or iso_pair is None:
        return out
    can_xyz, can_seq = can_pair
    iso_xyz, iso_seq = iso_pair

    # Strict shared-region Cα RMSD: superpose (Kabsch) on the shared residues
    # ONLY, then RMSD over them — isolates whether the retained region physically
    # refolds, independent of the extension/truncation. Paired 1:1 by the diff
    # offsets (extension: iso[delta:] ↔ can[:]; truncation: can[delta:] ↔ iso[:]).
    # A length-normalized TM-score companion exposes the length-dependence of RMSD.
    if orf_type not in ("extended", "truncated"):
        out["rmsd_shared_status"] = "no_shared_region"
    elif diff_region_confidence not in _VERIFIED_DIFF_CONF:
        out["rmsd_shared_status"] = "unverified_alignment"
    else:
        iso_shared = can_shared = None
        iso_shared_seq = can_shared_seq = ""
        iso_off = can_off = 0  # where each shared slice starts in its full protein
        if orf_type == "extended" and diff_isoform_end is not None:
            k = iso_off = int(diff_isoform_end)
            iso_shared, iso_shared_seq = iso_xyz[k:], iso_seq[k:]
            can_shared, can_shared_seq = can_xyz, can_seq
        elif orf_type == "truncated" and diff_canonical_end is not None:
            k = can_off = int(diff_canonical_end)
            can_shared, can_shared_seq = can_xyz[k:], can_seq[k:]
            iso_shared, iso_shared_seq = iso_xyz, iso_seq

        if iso_shared is None or can_shared is None:
            out["rmsd_shared_status"] = "no_shared_region"
        else:
            n = min(len(iso_shared), len(can_shared))
            if diff_region_confidence == "initiator_met":
                # The shared region opens on the installed Met, which substitutes
                # the canonical residue there; pair only the residue-identical rest.
                n -= 1
            if n < 3:  # too few points for a meaningful superposition
                out["rmsd_shared_status"] = "no_shared_region"
            else:
                # Both events share the C-terminus (common stop codon); align by
                # the shared SUFFIX so any leading isoform-unique residue (e.g. an
                # initiator-Met substitution on a truncation) is excluded rather
                # than paired off-by-one. For equal-length shared regions this is
                # identical to a prefix slice.
                io, co = len(iso_shared) - n, len(can_shared) - n
                p_shared = iso_shared[io:]
                q_shared = can_shared[co:]
                rmsd_shared = _kabsch_rmsd(p_shared, q_shared)
                out["shared_region_len"] = int(n)
                out["rmsd_shared"] = rmsd_shared
                out["rmsd_shared_status"] = "ok" if rmsd_shared is not None else "no_cache"
                if rmsd_shared is not None and (isoform_blocks is None or canonical_blocks is None):
                    out["rmsd_shared_block_status"] = "no_pae"
                elif rmsd_shared is not None:
                    import numpy as np

                    out.update(
                        shared_block_rmsd(
                            iso_xyz,
                            can_xyz,
                            np.arange(n) + iso_off + io,
                            np.arange(n) + can_off + co,
                            isoform_blocks,
                            canonical_blocks,
                            min_block=min_block,
                        )
                    )
                try:
                    from tmtools import tm_align

                    ali_s = tm_align(
                        p_shared, q_shared, iso_shared_seq[io:], can_shared_seq[co:]
                    )
                    out["tm_score_shared"] = (
                        float(ali_s.tm_norm_chain1) + float(ali_s.tm_norm_chain2)
                    ) / 2.0
                except Exception as exc:  # noqa: BLE001
                    logger.debug("shared tm_align failed: %s", exc)

    if out["rmsd_shared_status"] != "ok":
        out["rmsd_shared_block_status"] = out["rmsd_shared_status"]

    # TM-score via tmtools (if available).
    try:
        from tmtools import tm_align

        ali = tm_align(can_xyz, iso_xyz, can_seq, iso_seq)
        # tmtools returns tm_norm_chain1, tm_norm_chain2 — average per Zhang.
        tm = (float(ali.tm_norm_chain1) + float(ali.tm_norm_chain2)) / 2.0
        out["tm_score"] = tm
        out["rmsd_global"] = float(ali.rmsd)
    except Exception as exc:  # noqa: BLE001
        logger.debug("tm_align failed: %s", exc)

    # Extension contacts: residues in [diff_isoform_start, diff_isoform_end)
    # whose Cα is within `contact_distance` of any canonical-body Cα in
    # the isoform structure.
    if (
        diff_isoform_start is not None
        and diff_isoform_end is not None
        and iso_xyz is not None
        and len(iso_xyz) >= diff_isoform_end
    ):
        try:
            import numpy as np

            ext_idx = list(range(int(diff_isoform_start), int(diff_isoform_end)))
            body_idx = [i for i in range(len(iso_xyz)) if i not in set(ext_idx)]
            if ext_idx and body_idx:
                ext = iso_xyz[ext_idx]
                body = iso_xyz[body_idx]
                # Pairwise distances, count any within threshold.
                d2 = np.sum((ext[:, None, :] - body[None, :, :]) ** 2, axis=-1)
                n_contacts = int(np.sum(d2 <= contact_distance ** 2))
                out["extension_contacts"] = n_contacts
        except Exception as exc:  # noqa: BLE001
            logger.debug("contact count failed: %s", exc)

    return out
