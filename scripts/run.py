"""SwissIsoform v2 — unified end-to-end pipeline driver.

Single unified entry point for the SwissIsoform v2 pipeline.
Runs the full annotation + comparison + scoring pipeline on an
arbitrary gene subset, isoform subset, or the full catalog.

Usage examples:

    # Run the full 13-gene reviewer-picked isoform set
    python scripts/run.py --preset cheeseman13

    # 12 reviewer-picked genes across every cell line in the start list
    python scripts/run.py --genes CBX1 CDC34 ... --run-name 12gene_manual

    # Restrict to specific isoforms in a parquet (join keys:
    # Tid + GenomePos + StartCodon)
    python scripts/run.py --isoforms manual_combined.parquet --run-name 12gene_isoforms

    # Full catalog
    python scripts/run.py --all --run-name full_catalog

    # Start codons from another caller (MAF-like table, io/external_tis.py), with
    # the options run_external_starts.py takes
    python scripts/run.py --external-starts starts.tsv --run-name my_starts \
        --keep-starts hits.csv --transcript-override PSMB2=ENST00000373237.4 \
        --evidence ly2024_evidence.csv

    # Skip GPU-dependent modules cleanly when caches are empty
    python scripts/run.py --genes TP53 --skip-modules plm_vep,structure

The start list is ribotish's release (``--starts-dir``, default
``references.STARTS_DIR``), read by ``swissisoform.io.starts``. ``--external-starts``
replaces it with another caller's starts (``io/external_tis.py``: each placed on its
GENCODE transcript, canonicals imputed, no read evidence) and writes the placement
audit beside the outputs, or into the catalog. Output is written to
data/output/<run_name>/ as per-gene + combined paired parquets.

This is a thin preset/gene-list front-end: it resolves the input mode into a
``RunSpec`` and delegates the Stage 1–7 orchestration to
``swissisoform.runner``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from swissisoform import runner
from swissisoform.references import (
    ALL_CELL_LINES,
    ALL_GENE_MODULES,
    ALL_POST_MODULES,
    ALL_PROTEIN_MODULES,
    ALL_SITE_MODULES,
    GENOME,
    GTF,
    OUT,
    PRESETS,
    PROTEIN,
    ROOT,
    STARTS_DIR,
)
from swissisoform.runner import (
    TAG_REGISTRY_DEFAULT,
    RunSpec,
    load_isoform_picks,
)
from swissisoform.structure.cfmodels import MODELS as FOLD_MODELS
from swissisoform.workflow.catalog import DEFAULT_PEPTIDE_CHUNK_SIZE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("run")

#: The worklist the GPU precompute jobs read when given no FASTA of their own
#: (``run_plm_embed.sbatch``, ``run_fold.sbatch``). Written whole by a run of the
#: start list; a run of another caller's starts keeps its FASTA per-run instead.
SHARED_FASTA = ROOT / "data" / "cache" / "proteins.fa"


# ── CLI ──────────────────────────────────────────────────────────────────


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="SwissIsoform v2 — unified end-to-end pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--preset", choices=sorted(PRESETS),
        help="Named run from presets/<name>.toml (auto-discovered)",
    )
    mode.add_argument("--genes", nargs="+", help="Gene symbols to analyze")
    mode.add_argument("--gene-list", type=Path, help="File with one gene symbol per line")
    mode.add_argument(
        "--isoforms", type=Path,
        help="Parquet/CSV with specific isoforms (join keys: Tid, GenomePos, StartCodon)",
    )
    mode.add_argument("--all", action="store_true", help="Run on the full catalog (every gene)")
    mode.add_argument(
        "--external-starts", type=Path,
        help="MAF-like table of start codons from another caller (io/external_tis.py) "
             "instead of the start list; without --evidence, expression stays None",
    )
    mode.add_argument(
        "--fasta", type=Path,
        help="Proteins only, no start sites (needs --catalog-out): the workflow writes "
             "prot_annot.parquet and no all_paired",
    )

    p.add_argument(
        "--cell-lines", default=",".join(ALL_CELL_LINES),
        help=f"Comma-separated cell lines (default: all = {','.join(ALL_CELL_LINES)})",
    )
    p.add_argument(
        "--starts-dir", type=Path, default=STARTS_DIR,
        help="ribotish release directory holding the start list (default: %(default)s)",
    )

    ext = p.add_argument_group("--external-starts options (as in run_external_starts.py)")
    ext.add_argument(
        "--keep-starts", type=Path, default=None,
        help="CSV of gene,codon_start,codon_end: the starts to keep (default: every start)",
    )
    ext.add_argument(
        "--transcript-override", action="append", default=[], metavar="GENE=TID",
        help="Place GENE's start on this transcript (repeatable)",
    )
    ext.add_argument(
        "--evidence", type=Path, default=None,
        help="CSV of sample,predict_file: Ribo-TISH predict outputs to attach (by site); "
             "its samples become the run's cell lines",
    )

    p.add_argument(
        "--run-name", default=None,
        help="Output subdirectory under data/output/ (default: auto-derived)",
    )

    p.add_argument(
        "--skip-modules", default="",
        help="Comma-separated module names to skip (e.g. 'plm_vep,structure')",
    )
    p.add_argument(
        "--no-gpu", action="store_true",
        help="Convenience flag: skip PLM VEP + Structure (= --skip-modules plm_vep,structure)",
    )

    p.add_argument(
        "--fold-model", choices=tuple(FOLD_MODELS), default=None,
        help="Fold model the structure steps read and write (default: ef2-fast)",
    )

    p.add_argument(
        "--min-cell-lines", type=int, default=None,
        help="ScoringConfig.min_cell_lines (default: the preset's, else 3)",
    )

    p.add_argument(
        "--tag-registry", default=TAG_REGISTRY_DEFAULT,
        help="Frozen tag-registry version to fire (data/reference/tags/<version>/). "
             "Tags are additive: if the version is not built, the run still produces "
             "every other column and warns (default: %(default)s)",
    )

    p.add_argument(
        "--no-spot-check-limit", action="store_true",
        help="Print every TIS in the spot check (default caps at 5 per gene)",
    )
    p.add_argument(
        "--emit-fasta", action="store_true",
        help="Write the proteins FASTA for the selected genes and exit, before "
             "precompute/annotation (seeds the GPU jobs run_plm_embed / run_fold "
             "without a full run)",
    )
    p.add_argument(
        "--catalog-out", type=Path, default=None,
        help="Write the workflow catalog (start frame, gene shards, protein and peptide "
             "chunks; swissisoform.workflow.catalog) to this directory and exit, "
             "before precompute/annotation",
    )
    p.add_argument("--shard-size", type=int, default=100,
                   help="Genes per shard in the catalog (default: %(default)s)")
    p.add_argument("--protein-chunk-size", type=int, default=1500,
                   help="Proteins per protein chunk in the catalog (default: %(default)s)")
    p.add_argument("--peptide-chunk-size", type=int, default=DEFAULT_PEPTIDE_CHUNK_SIZE,
                   help="Peptides per PepQuery chunk in the catalog (default: %(default)s)")
    p.add_argument(
        "--fasta-out", type=Path, default=None,
        help="Path for the deduped proteins FASTA (default data/cache/proteins.fa, the "
             "worklist the GPU jobs read; --external-starts writes its own run directory "
             "instead); set per-run so concurrent runs don't clobber each other",
    )

    return p.parse_args(argv)


def resolve_gene_selection(
    args: argparse.Namespace,
) -> tuple[list[str] | None, pd.DataFrame | None]:
    """Resolve the input mode into (gene_names, isoform_picks).

    gene_names: list of HGNC symbols, or None for --all or isoform picks.
    isoform_picks: normalized picks (load_isoform_picks) for isoform presets and
        --isoforms; runner.prepare restricts the start list to them.
    """
    if args.preset:
        spec = PRESETS[args.preset]
        if "isoforms" in spec:
            return None, load_isoform_picks(spec["isoforms"])
        return spec["genes"], None
    if args.genes:
        return args.genes, None
    if args.gene_list:
        names = [
            line.strip() for line in args.gene_list.read_text().splitlines()
            if line.strip() and not line.startswith("#")
        ]
        return names, None
    if args.isoforms:
        return None, load_isoform_picks(args.isoforms)
    if args.all or args.external_starts:
        return None, None
    if "cheeseman13" in PRESETS:
        logger.info("No input mode specified; defaulting to --preset cheeseman13")
        args.preset = "cheeseman13"
        return resolve_gene_selection(args)
    raise RuntimeError("No input mode specified and no 'cheeseman13' preset available")


def derive_run_name(args: argparse.Namespace, gene_names: list[str] | None) -> str:
    """Auto-derive a run name from the input mode."""
    if args.run_name:
        return args.run_name
    if args.preset:
        return PRESETS[args.preset].get("run_name", args.preset)
    if args.all:
        return "all_samples"
    if args.isoforms:
        return f"{args.isoforms.stem}_e2e"
    if args.external_starts:
        return f"{args.external_starts.stem}_e2e"
    if gene_names is not None:
        n = len(gene_names)
        if n <= 3:
            return "_".join(gene_names) + "_e2e"
        return f"{n}gene_e2e"
    return "e2e"


def external_start_rows(
    args: argparse.Namespace, audit_dir: Path
) -> tuple[pd.DataFrame, list[str], dict] | None:
    """The table's starts as start-list rows, their samples and the options used.

    Writes the placement audit into *audit_dir*. None when no start was kept or placed.
    """
    from swissisoform.io.external_tis import (
        PLACEMENTS_CSV,
        load_external_starts,
        parse_overrides,
        write_placement_audit,
    )

    def _abs(path: Path | None) -> str | None:
        return None if path is None else str(path.resolve())

    overrides = parse_overrides(args.transcript_override)
    rows, notes, samples = load_external_starts(
        args.external_starts, gtf=GTF, genome=GENOME, protein_fasta=PROTEIN,
        keep=args.keep_starts, overrides=overrides, evidence=args.evidence,
    )
    if not notes:
        logger.error("no starts to run in %s", args.external_starts)
        return None
    write_placement_audit(audit_dir, rows, notes)
    if rows.empty:
        logger.error("no start in %s could be placed; see %s",
                     args.external_starts, audit_dir / PLACEMENTS_CSV)
        return None
    logger.info(
        "%d of %d starts placed (+%d imputed canonicals); placements: %s",
        int((~rows["Imputed"]).sum()), len(notes), int(rows["Imputed"].sum()),
        audit_dir / PLACEMENTS_CSV,
    )
    options = {
        "table": _abs(args.external_starts),
        "keep_starts": _abs(args.keep_starts),
        "transcript_overrides": overrides,
        "evidence": _abs(args.evidence),
    }
    return rows, samples, options


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    skip = {m.strip() for m in args.skip_modules.split(",") if m.strip()}
    if args.no_gpu:
        skip |= {"plm_vep", "structure"}
    known_modules = (
        set(ALL_PROTEIN_MODULES) | set(ALL_SITE_MODULES)
        | set(ALL_GENE_MODULES) | set(ALL_POST_MODULES)
    )
    unknown = skip - known_modules
    if unknown:
        logger.error("Unknown module(s) in --skip-modules: %s", sorted(unknown))
        logger.error("Available: %s", sorted(known_modules))
        return 2
    if skip:
        logger.info("Skipping modules: %s", sorted(skip))
    ext_options = [args.keep_starts, args.transcript_override, args.evidence]
    if args.external_starts is None and any(ext_options):
        logger.error("--keep-starts, --transcript-override and --evidence need --external-starts")
        return 2

    if args.fasta is not None:
        if args.catalog_out is None:
            logger.error("--fasta needs --catalog-out (it runs through the workflow)")
            return 2
        from swissisoform.workflow.catalog import write_fasta_catalog

        write_fasta_catalog(
            args.fasta, args.catalog_out, args.run_name or args.fasta.stem, skip,
            protein_chunk_size=args.protein_chunk_size, fold_model=args.fold_model,
        )
        return 0

    preset = PRESETS[args.preset] if args.preset else None
    preset_is_isoform = preset is not None and "isoforms" in preset

    cell_lines = [cl.strip() for cl in args.cell_lines.split(",") if cl.strip()]
    if preset is not None and "cell_lines" in preset:
        cell_lines = preset["cell_lines"]
    elif preset_is_isoform:
        cell_lines = ALL_CELL_LINES

    if args.min_cell_lines is not None:
        min_cl = args.min_cell_lines
    elif preset is not None and "min_cell_lines" in preset:
        min_cl = preset["min_cell_lines"]
    else:
        min_cl = 3

    gene_names, isoform_picks = resolve_gene_selection(args)
    run_name = derive_run_name(args, gene_names)

    if args.fasta_out is None:
        # Another caller's starts are a handful of proteins, not the catalog: writing
        # them to the shared worklist would leave the GPU jobs precomputing those alone
        # (run_external_starts.py keeps its FASTA per-run for the same reason).
        args.fasta_out = (
            OUT / run_name / "proteins.fa" if args.external_starts is not None else SHARED_FASTA
        )

    restricted_df = external = None
    if args.external_starts is not None:
        external = external_start_rows(args, args.catalog_out or OUT / run_name)
        if external is None:
            return 1
        restricted_df, cell_lines, _ = external
        gene_names = sorted(restricted_df["Symbol"].unique())

    spec = RunSpec(
        gene_names=gene_names,
        restricted_df=restricted_df,
        cell_lines=cell_lines,
        min_cell_lines=min_cl,
        skip=skip,
        run_name=run_name,
        fasta_out=args.fasta_out,
        emit_fasta=args.emit_fasta,
        out_dir=None,
        spot_check_limit=None if args.no_spot_check_limit else 5,
        starts_dir=args.starts_dir,
        fold_model=args.fold_model,
        isoform_picks=isoform_picks,
        tag_registry_version=args.tag_registry,
    )
    if args.catalog_out is not None:
        from swissisoform.workflow.catalog import write_catalog

        spec.fasta_out = args.catalog_out / "proteins.fa"
        try:
            prepared = runner.prepare(spec)
        except runner._EmptyGenes:
            return 1
        if external is not None:
            prepared.population["starts"].update(external[2])
        write_catalog(
            args.catalog_out, prepared, spec,
            shard_size=args.shard_size,
            protein_chunk_size=args.protein_chunk_size,
            peptide_chunk_size=args.peptide_chunk_size,
        )
        return 0
    return runner.run(spec)


if __name__ == "__main__":
    sys.exit(main())
