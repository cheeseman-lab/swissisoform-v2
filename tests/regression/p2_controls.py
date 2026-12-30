"""P2 on real folds: positive and negative controls, and stability across fold sets.

``controls``: provisioned ef2-fast folds of cheeseman_test proteins with two or
more rigid blocks covering at least the coverage gate. Each protein is its own
canonical and isoform (shared region = whole chain); only the "isoform"
coordinates are edited, so the blocks (from pLDDT and PAE) stay the same:

    identity     no change                          -> False at ~0 Å
    arrangement  one block rigidly rotated/moved    -> False (old single fit: high)
    refold       half of one block bent about a hinge inside it -> True, naming it

``foldsets``: cheeseman_test's extended/truncated pairs scored with the two fold
sets #26 compared (the esm package's ESMFold2, ``esmfold2``, and colabfold-cuda's
port, ``ef2-fast``), under P2 as built and under the old single-fit rule.
Counts flips per method, overall and on the smoke genes.

Usage (CPU; reads data/cache/structure):
    python tests/regression/p2_controls.py controls
    python tests/regression/p2_controls.py foldsets [--out <csv>]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from swissisoform.config import PipelineConfig, ScoringConfig
from swissisoform.evidence import p2_shared_rmsd
from swissisoform.paths import DATA_DIR
from swissisoform.structure import compare as C
from swissisoform.structure.compare import load_pae
from swissisoform.structure.fold import DEFAULT_CACHE_DIR, load_cache
from swissisoform.structure.rigid import MIN_BLOCK, rigid_blocks

ANALYSIS = DATA_DIR / "output" / "_analysis" / "iss26"
PRESET = "cheeseman_test"
SMOKE_GENES = ("MAD2L1", "MSRA", "UBE2M")  # presets/cheeseman_smoke.toml, #89's set
FOLD_SETS = ("esmfold2", "ef2-fast")
#: The rule P2 used before #102: one fit over the shared region, gated on mean pLDDT.
OLD_PLDDT_MIN = 0.70


class _Site:
    """What the P2 scorer reads: the structure annotation of one site."""

    def __init__(self, ann: dict[str, Any]):
        self.isoform_annotations = {"structure": ann}


def _rotation(axis: np.ndarray, degrees: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    t = np.radians(degrees)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * (k @ k)


def _score(xyz_can: np.ndarray, xyz_iso: np.ndarray, blocks: list[list[int]]) -> dict[str, Any]:
    """P2 and the old single fit for a protein compared with an edited copy of itself."""
    n = len(xyz_can)
    idx = np.arange(n)
    out = C.shared_block_rmsd(xyz_iso, xyz_can, idx, idx, blocks, blocks, min_block=MIN_BLOCK)
    ann = {
        "status": "ok",
        "rmsd_shared_status": "ok",
        "shared_region_len": n,
        "rmsd_shared": C._kabsch_rmsd(xyz_iso, xyz_can),
        **out,
    }
    res = p2_shared_rmsd.score(_Site(ann), ScoringConfig())
    return {"p2": res.value, "reason": res.reason, "single_fit": ann["rmsd_shared"], **out}


def controls(limit: int = 5) -> bool:
    cache = Path(DEFAULT_CACHE_DIR)
    cfg = ScoringConfig()
    picked = []
    for h in sorted(p.name for p in (cache / "colabfold-ef2-fast@5445ace").iterdir()):
        entry = load_cache(h, cache, "ef2-fast")
        if not entry or not entry.get("pae_path"):
            continue
        plddt = entry["confidence"]["plddt"]
        blocks = rigid_blocks(plddt, load_pae(entry["pae_path"]))
        covered = sum(map(len, blocks or []))
        if blocks and len(blocks) >= 2 and covered / len(plddt) >= cfg.p2_block_frac_min:
            ca = C._ca_coords_and_seq(C._try_load_structure(Path(entry["cif_path"])))
            if ca is not None and len(ca[0]) == len(plddt):
                picked.append((h, np.asarray(ca[0], float), blocks))
        if len(picked) == limit:
            break
    if not picked:
        print("no ef2-fast fold with two rigid blocks over the coverage gate")
        return False

    ok = True
    for h, xyz, blocks in picked:
        print(
            f"\n{h[:10]}  {len(xyz)} aa, blocks {[(b[0] + 1, b[-1] + 1, len(b)) for b in blocks]}"
        )
        big = max(blocks, key=len)
        other = next(b for b in blocks if b is not big)

        moved = xyz.copy()
        centre = xyz[other].mean(axis=0)
        moved[other] = (xyz[other] - centre) @ _rotation(np.array([1.0, 0.5, 0.2]), 60).T
        moved[other] += centre + np.array([15.0, 0.0, 0.0])

        bent = xyz.copy()
        tail = big[len(big) // 2 :]
        hinge = xyz[tail[0]]
        bent[tail] = (xyz[tail] - hinge) @ _rotation(np.array([0.3, 1.0, 0.4]), 40).T + hinge

        cases = [
            ("identity", xyz, False),
            ("arrangement", moved, False),
            ("refold", bent, True),
        ]
        for name, iso, want in cases:
            r = _score(xyz, iso, blocks)
            named = f"isoform {big[0] + 1}-" in r["reason"]
            good = r["p2"] is want and (not want or named)
            ok &= good
            print(
                f"  {name:<11} P2={r['p2']!s:<5} block max {r['rmsd_shared_block'] or 0:5.2f} Å  "
                f"single fit {r['single_fit']:5.2f} Å  {'ok' if good else 'UNEXPECTED'}"
            )
            print(f"              {r['reason']}")
    print("\nCONTROLS PASS" if ok else "\nCONTROLS FAIL")
    return ok


def _old_rule(ann: dict[str, Any], cfg: ScoringConfig) -> bool | None:
    if ann.get("status") != "ok" or ann.get("rmsd_shared_status") != "ok":
        return None
    n, rmsd = ann.get("shared_region_len"), ann.get("rmsd_shared")
    lo = [ann.get("plddt_shared_mean_isoform"), ann.get("plddt_shared_mean_canonical")]
    if n is None or n < cfg.p2_min_shared_len or rmsd is None or None in lo:
        return None
    if min(lo) < OLD_PLDDT_MIN:
        return None
    return rmsd >= cfg.p2_rmsd_shared_min


def _sites() -> tuple[list, PipelineConfig]:
    from swissisoform import runner
    from swissisoform.references import ALL_CELL_LINES, PRESETS

    preset = PRESETS[PRESET]
    spec = runner.RunSpec(
        gene_names=preset["genes"],
        restricted_df=None,
        cell_lines=preset.get("cell_lines", ALL_CELL_LINES),
        min_cell_lines=preset.get("min_cell_lines", 3),
        skip=set(),
        run_name="p2_foldsets",
        fasta_out=ANALYSIS / "p2_foldsets.fa",
    )
    prepared = runner.prepare(spec)
    sites = [s for g in prepared.genes for s in g.tis_sites]
    return sites, prepared.cfg


def foldsets(out: Path) -> bool:
    from swissisoform.structure.module import StructureModule

    sites, pcfg = _sites()
    cfg = ScoringConfig()
    modules = {b: StructureModule(pcfg, backend=b) for b in FOLD_SETS}
    rows = []
    for site in sites:
        orf = site.orf_type.value if site.orf_type else ""
        if orf not in ("extended", "truncated"):
            continue
        row: dict[str, Any] = {"gene": site.gene_name, "tis_id": site.tis_id, "orf_type": orf}
        for b, mod in modules.items():
            ann = mod.annotate_site(site)
            row[f"new_{b}"] = p2_shared_rmsd.score(_Site(ann), cfg).value
            row[f"old_{b}"] = _old_rule(ann, cfg)
            row[f"block_rmsd_{b}"] = ann.get("rmsd_shared_block")
            row[f"block_frac_{b}"] = ann.get("shared_block_frac")
            row[f"single_fit_{b}"] = ann.get("rmsd_shared")
            row[f"blocks_{b}"] = [
                (h["pos"], h["end"], round(h["rmsd"], 2))
                for h in ann.get("shared_block_hits") or []
            ]
        rows.append(row)
    df = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    def report(sub: pd.DataFrame, title: str) -> None:
        print(f"\n== {title}: {len(sub)} extended/truncated pairs")
        for m in ("old", "new"):
            a, b = sub[f"{m}_{FOLD_SETS[0]}"], sub[f"{m}_{FOLD_SETS[1]}"]
            both = a.notna() & b.notna()
            flips = int((both & (a != b)).sum())
            one_sided = int((a.isna() != b.isna()).sum())
            print(
                f"  {m}: scored in both {int(both.sum())}, flips {flips}, "
                f"scored in one fold set only {one_sided}"
            )
            tab = pd.crosstab(
                a.map(str).rename(f"{m} {FOLD_SETS[0]}"), b.map(str).rename(f"{m} {FOLD_SETS[1]}")
            )
            print("    " + tab.to_string().replace("\n", "\n    "))

    report(df, PRESET)
    report(df[df.gene.isin(SMOKE_GENES)], "smoke genes " + ",".join(SMOKE_GENES))
    flips = df[
        df[f"new_{FOLD_SETS[0]}"].notna()
        & df[f"new_{FOLD_SETS[1]}"].notna()
        & (df[f"new_{FOLD_SETS[0]}"] != df[f"new_{FOLD_SETS[1]}"])
    ]
    if len(flips):
        print("\nnew-method flips:")
        cols = ["gene", "tis_id"] + [f"blocks_{b}" for b in FOLD_SETS]
        print(flips[cols].to_string(index=False))
    print(f"\ntable: {out}")
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("cmd", choices=["controls", "foldsets"])
    ap.add_argument(
        "--out",
        type=Path,
        default=ANALYSIS / "p2_foldsets.csv",
    )
    args = ap.parse_args(argv)
    ok = controls() if args.cmd == "controls" else foldsets(args.out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
