#!/usr/bin/env python
"""Collect one campaign into data/output/<campaign>/: prot_annot.parquet and all_paired.parquet.

``prot_annot.parquet`` is the protein chunks' tables concatenated, checked to hold
every catalog protein exactly once (``--prot-annot``), with each protein's mass-spec
digest and PSM evidence from the mass spec layers (``--massspec``). ``all_paired.parquet``
merges the per-shard annotate outputs, as below; a campaign with no shards (a
FASTA-only run) has none.

Concatenates ``<campaign>_shard_<k>/all_paired.parquet`` for **exactly** the
shards ``0..n_shards-1`` named by the campaign's ``split_manifest.txt`` — never a
bare glob, which would sweep in leftovers from a previous split. Gene-sharding is
safe for scoring (every criterion is per-TIS/per-gene; ``min_cell_lines`` reads
``present_*`` columns already present in each row), so no cross-shard recompute
is needed.

Every shard is accounted for against the manifest and its gene list, and the
verdict is written to ``<campaign>/merge_report.tsv``:

    ok           merged, gene membership matches shard_meta.json
    unverified   merged, but the shard predates shard_meta.json
    stale        shard_meta.json disagrees with shards/shard_<k>.txt — NOT merged
    missing      no all_paired.parquet (never ran, or still running)
    unreadable   parquet present but failed to load (truncated mid-write)

The report also carries each shard's GPU-precompute hole rate. Phase C depends on
Phase B with ``afterany``, so a dead GPU chunk still lets annotation run: the
structure/PLM/SAE modules read the cache miss and emit ``status="no_cache"``.
Those fractions are the only way that failure is visible in the merged parquet —
a dead chunk is protein-hash-ordered, so its holes land in a handful of
gene shards and stand out against a campaign-wide baseline of zero.

A merge that is not complete does **not** overwrite ``all_paired.parquet``: it
lands at ``all_paired.partial.parquet`` and the command exits nonzero, so no
downstream stage can mistake a partial catalog for the real one. Refill the
missing shards and re-run, or pass ``--allow-partial`` to promote it deliberately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import pandas as pd

OUTPUT_ROOT = Path("data/output")

# Every GPU-fed module writes this literal when the hash-keyed precompute is
# missing, which is exactly the afterany GPU-hole signature — and distinct from
# its legitimate non-ok statuses (too_long, no_diff_region, uniform_plddt, …).
NO_CACHE = "no_cache"
GPU_STATUS_COLUMNS = {
    "structure": "isoform_structure_status",
    "plm": "isoform_plm_vep_status",
    "sae": "isoform_sae_status",
}

MERGEABLE = ("ok", "unverified")
NEEDS_REFILL = ("stale", "missing", "unreadable")


TAG_VERSION_COLUMN = "isoform_tags_registry_version"
TAG_SHA256_COLUMN = "isoform_tags_registry_sha256"


def read_manifest(path: Path) -> dict[str, str]:
    """Parse the tab-separated key/value ``split_manifest.txt``."""
    out: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if "\t" in line:
            k, v = line.split("\t", 1)
            out[k] = v
    return out


def shard_status(shard_dir: Path, shard_list: Path) -> tuple[str, pd.DataFrame | None]:
    """Classify one shard output and return its frame when it is usable."""
    paired = shard_dir / "all_paired.parquet"
    if not paired.exists():
        return "missing", None
    meta_path = shard_dir / "shard_meta.json"
    status = "unverified"
    if meta_path.exists():
        expected = hashlib.sha1(shard_list.read_bytes()).hexdigest()
        recorded = json.loads(meta_path.read_text()).get("shard_list_sha1")
        if recorded != expected:
            return "stale", None
        status = "ok"
    try:
        df = pd.read_parquet(paired)
    except Exception as exc:  # truncated / half-written parquet
        print(f"  shard {shard_dir.name}: unreadable ({exc})")
        return "unreadable", None
    return status, df


def write_merged(df: pd.DataFrame, target: Path, *, pin_tags: bool = True) -> None:
    """Write the merged frame to *target*, pinned to the types the shards were written with.

    Not a bare ``df.to_parquet``: the shards pin the clinical summaries to map
    types and the tag structs to the registry's fields (``paired_schema``), and
    pandas reads a map back as ``(key, value)`` tuples that inference cannot type
    ("Expected bytes, got a 'int' object" on ``canonical_clinical_summary`` killed
    the first full_catalog_20261009 merge). ``paired_table`` converts the pinned
    columns straight to their declared types and infers the rest from the
    concatenated frame, which reconciles the shards' per-frame types (an int
    column that is float in a shard with a NaN, an all-null column) — in one
    conversion, written atomically.

    The tag pins come from the registry build on disk, so the caller must first
    check that it is the build the shards were tagged with (:func:`tag_drift`):
    against a different build, Arrow silently drops tag fields and null-fills
    others. With *pin_tags* off — shards that predate the hash column, so the
    check cannot run — the tag structs are inferred from the shards themselves,
    which keeps exactly the fields they were tagged with.
    """
    from swissisoform.io.parquet import paired_table, write_table_atomic
    from swissisoform.modules.tags import schema_overrides

    write_table_atomic(paired_table(df, schema_overrides(df) if pin_tags else None), target)


def registry_sha(version: str) -> str | None:
    """Content hash of the registry *version* on disk, or None when it is absent."""
    from swissisoform.tags.registry import TagRegistryError, load

    try:
        return load(version).sha256
    except TagRegistryError:
        return None


def tag_drift(version: str, sha: str) -> str | None:
    """Why the shards' tag build differs from the one on disk, or None if it matches.

    The merged parquet's tag structs are typed from the registry on disk. If that
    version was rebuilt in place after the shards were tagged, its fields differ
    from the shards' and pinning to it would drop and null-fill tags. A registry
    absent from disk is not drift: nothing is pinned, so the structs are inferred.
    """
    on_disk = registry_sha(version)
    if on_disk is None or on_disk == sha:
        return None
    return (
        f"shards were tagged with registry {version} build {sha[:12]}, but {version} "
        f"on disk is build {on_disk[:12]}: it was rebuilt after the campaign was "
        "tagged, and writing against it would drop and null-fill tag fields. Re-fire "
        "the shards under the current build, or restore the build they were tagged with."
    )


def gpu_hole_fractions(df: pd.DataFrame) -> dict[str, float | str]:
    """Fraction of rows whose GPU-fed modules reported a missing precompute."""
    out: dict[str, float | str] = {}
    for label, col in GPU_STATUS_COLUMNS.items():
        out[f"frac_no_cache_{label}"] = (
            round(float((df[col] == NO_CACHE).mean()), 4) if col in df.columns else ""
        )
    return out


def merge_campaign(
    campaign: str,
    output_root: Path = OUTPUT_ROOT,
    allow_partial: bool = False,
    dest: Path | None = None,
) -> tuple[int, pd.DataFrame | None]:
    """Merge one campaign. Returns ``(exit_code, per-shard report)``.

    Reads ``<output_root>/<campaign>/`` (manifest, shard lists) and the shard
    directories beside it; writes to *dest*, by default the campaign directory.
    The Nextflow MERGE task reads staged inputs and writes its own folder.
    """
    src = output_root / campaign
    out = dest if dest is not None else src
    manifest_path = src / "split_manifest.txt"
    if not manifest_path.exists():
        print(f"ERROR: no split_manifest.txt for campaign {campaign} ({manifest_path})")
        return 2, None
    manifest = read_manifest(manifest_path)
    stamped = manifest.get("campaign")
    if stamped and stamped != campaign:
        print(f"ERROR: manifest belongs to campaign {stamped!r}, not {campaign!r}")
        return 2, None
    n_shards = int(manifest["n_shards"])

    rows: list[dict[str, object]] = []
    frames: list[pd.DataFrame] = []
    ok_dirs: list[Path] = []
    expected_genes: set[str] = set()
    merged_genes: set[str] = set()
    gene_origin: dict[str, int] = {}
    duplicates: set[str] = set()

    for k in range(n_shards):
        shard_list = src / "shards" / f"shard_{k}.txt"
        shard_genes = {g for g in shard_list.read_text().split() if g}
        expected_genes |= shard_genes
        shard_dir = output_root / f"{campaign}_shard_{k}"
        status, df = shard_status(shard_dir, shard_list)
        present: set[str] = set()
        row: dict[str, object] = {
            "shard": k,
            "status": status,
            "n_rows": 0,
            "n_genes_expected": len(shard_genes),
            "n_genes_present": 0,
            "n_genes_dropped": "",
            "n_genes_unexpected": "",
            **{f"frac_no_cache_{label}": "" for label in GPU_STATUS_COLUMNS},
        }
        if df is not None:
            frames.append(df)
            ok_dirs.append(shard_dir)
            present = set(df["gene_name"].dropna().unique()) if "gene_name" in df else set()
            merged_genes |= present
            for g in present:
                if g in gene_origin and gene_origin[g] != k:
                    duplicates.add(g)
                gene_origin.setdefault(g, k)
            row.update(
                n_rows=len(df),
                n_genes_present=len(present),
                n_genes_dropped=len(shard_genes - present),
                n_genes_unexpected=len(present - shard_genes),
                **gpu_hole_fractions(df),
            )
        rows.append(row)

    report = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "merge_report.tsv"
    report.to_csv(report_path, sep="\t", index=False)

    counts = report["status"].value_counts().to_dict()
    orphans = sorted(
        d.name for d in output_root.glob(f"{campaign}_shard_*")
        if d.name.rsplit("_shard_", 1)[1].isdigit()
        and int(d.name.rsplit("_shard_", 1)[1]) >= n_shards
    )
    unexpected = merged_genes - expected_genes
    holed = [
        (int(r["shard"]), label)
        for _, r in report.iterrows()
        for label in GPU_STATUS_COLUMNS
        if isinstance(r[f"frac_no_cache_{label}"], float) and r[f"frac_no_cache_{label}"] > 0
    ]

    print(f"campaign {campaign}: {n_shards} shards in manifest")
    for status in (*MERGEABLE, *NEEDS_REFILL):
        if counts.get(status):
            print(f"  {status:<11} {counts[status]}")
    if any(counts.get(s) for s in NEEDS_REFILL):
        bad = report[report["status"].isin(NEEDS_REFILL)]["shard"].tolist()
        print(f"  shards needing a refill: {bad}")
    if orphans:
        print(f"  ORPHAN output dirs beyond shard {n_shards - 1} (stale split): {orphans}")
    if duplicates:
        print(
            f"  DUPLICATE genes merged from >1 shard: {len(duplicates)} "
            f"e.g. {sorted(duplicates)[:5]}"
        )
    if unexpected:
        print(
            f"  UNEXPECTED genes not in any shard list: {len(unexpected)} "
            f"e.g. {sorted(unexpected)[:5]}"
        )
    if holed:
        print(f"  GPU PRECOMPUTE HOLES ({NO_CACHE}) in {len(holed)} shard/module pairs:")
        for k, label in holed[:10]:
            frac = report.loc[report["shard"] == k, f"frac_no_cache_{label}"].iloc[0]
            print(f"    shard {k} {label}: {frac:.1%} of rows")
        if len(holed) > 10:
            print(f"    … and {len(holed) - 10} more (see {report_path})")
        print("    → re-run the GPU array for the affected chunks, delete those shards'")
        print("      all_paired.parquet, resubmit the annotate array, then merge again.")
    print(
        f"  genes: {len(merged_genes)} merged / {len(expected_genes)} expected "
        f"({len(expected_genes - merged_genes)} dropped at collapse or lost with a failed shard)"
    )
    print(f"  per-shard report: {report_path}")

    if not frames:
        print("ERROR: no usable shard outputs — nothing merged")
        return 1, report

    # GPU holes are reported, not fatal: they are refilled by re-running Phase B,
    # and blocking on them would strand catalogs whose proteins legitimately fail
    # to fold. Missing rows, by contrast, cannot be reasoned about downstream.
    complete = not (
        any(counts.get(s) for s in NEEDS_REFILL) or orphans or duplicates or unexpected
    )
    df = pd.concat(frames, ignore_index=True)

    # Tag vocabularies must match across shards. The states/citations columns are
    # structs whose FIELDS are the registry's tag ids, so concatenating two
    # registry versions unions their fields and back-fills the difference with
    # nulls — indistinguishable, downstream, from tags that were genuinely
    # not-evaluable. Never publish that; a mixed campaign has to be re-run.
    #
    # Two ways to get there, and a version count alone only catches the first.
    # A shard that ran without tags at all — no registry on disk (the additive
    # warn-and-skip path), or `--skip-modules tags` on a resubmit — contributes
    # no tag columns, so the concat back-fills its rows with nulls and the
    # campaign still reports exactly one version. Those null rows read
    # downstream as "every tag not-evaluable", which is the same lie by a
    # different route, so an untagged shard is fatal too.
    # Pin the tag structs to the registry on disk only when its build can be
    # checked against the shards' (the sha column); otherwise infer them.
    pin_tags = TAG_SHA256_COLUMN in df.columns
    if TAG_VERSION_COLUMN in df.columns and not pin_tags:
        print(
            "  note: shards carry no tag-registry content hash, so the build cannot be "
            "checked against the registry on disk; tag structs are inferred from the "
            "shards instead of pinned to it."
        )
    if TAG_VERSION_COLUMN in df.columns:
        present = df[TAG_VERSION_COLUMN]
        versions = sorted(set(present.dropna().astype(str)))
        n_untagged = int(present.isna().sum())
        if len(versions) > 1:
            print(
                f"ERROR: shards carry {len(versions)} tag-registry versions "
                f"({', '.join(versions)}). Merging them would union two vocabularies "
                "into one struct and null-fill the difference. Re-run the campaign "
                "under a single --tag-registry."
            )
            return 1, report
        # Same name, different build: a version rebuilt in place between shards
        # keeps its struct fields, so only the content hash can tell.
        if TAG_SHA256_COLUMN in df.columns:
            hashes = sorted(set(df[TAG_SHA256_COLUMN].dropna().astype(str)))
            if len(hashes) > 1:
                print(
                    f"ERROR: shards carry tag registry {', '.join(versions)} under "
                    f"{len(hashes)} different content hashes "
                    f"({', '.join(h[:12] for h in hashes)}). The version was rebuilt "
                    "between shards, so their cutoffs differ. Re-run the campaign "
                    "against one build."
                )
                return 1, report
            if versions and len(hashes) == 1:
                drift = tag_drift(versions[0], hashes[0])
                if drift:
                    print(f"ERROR: {drift}")
                    return 1, report
        if n_untagged:
            print(
                f"ERROR: {n_untagged} of {len(df)} rows carry no tag-registry version "
                f"while the rest carry {versions[0] if versions else '(none)'}. Some "
                "shards ran without the tag layer, and their null tags are "
                "indistinguishable downstream from not-evaluable ones. Re-run those "
                "shards with the registry present, or drop the tag columns entirely."
            )
            return 1, report

    del frames  # concatenated into df; free the per-shard copies before writing
    if complete or allow_partial:
        target = out / "all_paired.parquet"
        write_merged(df, target, pin_tags=pin_tags)
        (out / "all_paired.partial.parquet").unlink(missing_ok=True)  # superseded
        n_gene_files = 0
        for d in ok_dirs:
            for g in d.glob("*_paired.parquet"):
                if g.name == "all_paired.parquet":
                    continue
                shutil.copyfile(g, out / g.name)
                n_gene_files += 1
        print(f"wrote {target} ({len(df)} rows), {n_gene_files} per-gene parquets copied")
        if not complete:
            print("WARNING: published under --allow-partial — this catalog has known gaps")
        return 0, report

    target = out / "all_paired.partial.parquet"
    write_merged(df, target, pin_tags=pin_tags)
    print(
        f"INCOMPLETE: wrote {target} ({len(df)} rows) and left all_paired.parquet untouched.\n"
        "Refill the shards above and re-run this merge, or pass --allow-partial to publish as-is."
    )
    return 1, report


def collect_prot_annot(
    paths: list[Path], catalog_dir: Path, dest: Path, massspec: Path | None = None
) -> int:
    """Concatenate the chunks' prot_annot into ``dest/prot_annot.parquet``; 0 when complete.

    Every protein of the catalog's ``proteins.parquet`` must appear exactly once. Each
    chunk gets its mass-spec columns from the ``massspec`` layers at *massspec*
    (``not_run`` without).
    """
    from swissisoform.layers import LayerStore
    from swissisoform.layers.prot_annot import add_massspec

    store = LayerStore(massspec) if massspec is not None else None
    frames = [add_massspec(pd.read_parquet(p), store) for p in sorted(paths)]
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["protein_hash"])
    want = set(pd.read_parquet(catalog_dir / "proteins.parquet")["protein_hash"])
    have = df["protein_hash"]
    dup = sorted(set(have[have.duplicated()]))
    missing, extra = sorted(want - set(have)), sorted(set(have) - want)
    if dup or missing or extra:
        print(
            f"ERROR: prot_annot: {len(dup)} proteins listed twice, {len(missing)} missing, "
            f"{len(extra)} not in the catalog (e.g. {(dup + missing + extra)[:3]})"
        )
        return 1
    df = df.sort_values("protein_hash", kind="stable").reset_index(drop=True)
    dest.mkdir(parents=True, exist_ok=True)
    tmp = dest / "prot_annot.parquet.tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, dest / "prot_annot.parquet")
    print(f"prot_annot: {len(df)} proteins from {len(frames)} chunks")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--campaign", default=os.environ.get("SWISSISO_CAMPAIGN"),
        help="Campaign name (default: $SWISSISO_CAMPAIGN).",
    )
    ap.add_argument(
        "--output-root", type=Path, default=OUTPUT_ROOT,
        help="Root holding <campaign>/ and <campaign>_shard_<k>/ (default: data/output).",
    )
    ap.add_argument(
        "--allow-partial", action="store_true",
        help="Publish all_paired.parquet even when shards are missing or stale.",
    )
    ap.add_argument(
        "--dest", type=Path, default=None,
        help="Write the merged outputs here instead of <output-root>/<campaign>/.",
    )
    ap.add_argument(
        "--prot-annot", type=Path, nargs="*", default=None,
        help="Every protein chunk's prot_annot table, concatenated into prot_annot.parquet.",
    )
    ap.add_argument(
        "--massspec", type=Path, default=None,
        help="MASSSPEC_COLLECT's layer directory: each protein's digest and PSM evidence.",
    )
    a = ap.parse_args()
    if not a.campaign:
        print("ERROR: --campaign (or SWISSISO_CAMPAIGN) is required")
        return 2
    src = a.output_root / a.campaign
    dest = a.dest if a.dest is not None else src
    code = 0
    if a.prot_annot is not None:
        code = collect_prot_annot(a.prot_annot, src, dest, a.massspec)
    if int(read_manifest(src / "split_manifest.txt")["n_shards"]) == 0:
        return code  # FASTA-only: no start sites, no all_paired
    merged, _ = merge_campaign(a.campaign, a.output_root, a.allow_partial, a.dest)
    return max(code, merged)


if __name__ == "__main__":
    raise SystemExit(main())
