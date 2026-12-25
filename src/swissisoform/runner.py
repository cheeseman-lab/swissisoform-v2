"""SwissIsoform v2 — pipeline orchestration runner.

Extracted from scripts/run.py so that multiple front-ends (run.py preset
driver, cli.py) can reuse the same Stage 1–7 orchestration.  The public API
is the ``RunSpec`` dataclass plus three functions:

    prepare(spec)  -> PreparedRun    # Stages 1–5 (refs, samples, selection,
                                       #             assembly, fasta)
    annotate(prepared, spec) -> df   # Stages 6–7 minus file writing
    run(spec)      -> int            # full orchestration + output writing

Behavior is identical to the original scripts/run.py main(); only the input
plumbing changed from argparse Namespace to RunSpec fields.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from swissisoform.assembly import assemble_genes
from swissisoform.clinical.module import ClinicalModule
from swissisoform.clinical.validate import ConsequenceValidator
from swissisoform.compare.comparator import compare_genes
from swissisoform.config import (
    POPULATION_SIDECAR,
    SCORING_SIDECAR,
    ScoringConfig,
)
from swissisoform.conservation_frame.module import ConservationFrameModule
from swissisoform.evidence.d3_mass_spec import (
    collect_unique_peptides,
    precompute_pepquery,
)
from swissisoform.evidence.l1_localization import LocalizationModule, precompute_deeploc
from swissisoform.evidence.l2_targeting import (
    SignalPModule,
    TargetPModule,
    precompute_signalp,
    precompute_targetp,
)
from swissisoform.evidence.s1_domains import InterProScanModule, precompute_interproscan
from swissisoform.io.parquet import paired_table, paired_tis_dataframe, write_table_atomic
from swissisoform.io.starts import load_starts
from swissisoform.modules.biophysics import BiophysicsModule
from swissisoform.modules.conservation import ConservationModule
from swissisoform.modules.core_identity import CoreIdentityModule
from swissisoform.modules.generef import GeneRefModule
from swissisoform.modules.initiation_context import InitiationContextModule
from swissisoform.modules.motifs import MotifsModule
from swissisoform.modules.scoring import EvidenceScoringModule
from swissisoform.modules.stability import StabilityModule
from swissisoform.modules.tags import TagModule
from swissisoform.modules.tags import schema_overrides as tag_schema_overrides
from swissisoform.modules.variant_intersection import VariantIntersectionModule
from swissisoform.modules.varianteffect import VariantEffectModule
from swissisoform.paths import REFERENCE
from swissisoform.pipeline import AnnotationPipeline, UpstreamReference
from swissisoform.plm.module import PLMVEPModule
from swissisoform.plm.sae_module import PIPELINE_KWARGS as SAE_PIPELINE_KWARGS
from swissisoform.plm.sae_module import SAEFeatureModule
from swissisoform.references import (
    GENOME,
    GTF,
    OUT,
    PROTEIN,
    STARTS_DIR,
    build_config,
)
from swissisoform.structure.fold import DEFAULT_BACKEND
from swissisoform.structure.module import StructureModule
from swissisoform.tags.evaluate import TagEvaluationError
from swissisoform.tags.registry import DEFAULT_VERSION as TAG_REGISTRY_DEFAULT
from swissisoform.tags.registry import TagRegistryError
from swissisoform.tags.registry import load as load_tag_registry

logger = logging.getLogger("run")

GENEREF_JSON = REFERENCE / "generef" / "generef.json"


# ── Data loading ─────────────────────────────────────────────────────────


def load_isoform_picks(source: Path | str | list[dict]) -> pd.DataFrame:
    """Normalize isoform picks from a parquet/CSV path or inline preset entries.

    Inline entries (a preset TOML's ``[[isoforms]]`` array) are dicts with
    ``gene`` / ``tid`` / ``genome_pos`` / ``start_codon``.  File sources may use
    the SwissIso_* column names.  Both are normalized to the join keys
    ``Tid`` / ``GenomePos`` / ``StartCodon`` (plus ``Symbol``).
    """
    if isinstance(source, (str, Path)):
        p = Path(source)
        isos = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    else:
        isos = pd.DataFrame(
            [
                {
                    "Symbol": e.get("gene"),
                    "Tid": e["tid"],
                    "GenomePos": e["genome_pos"],
                    "StartCodon": e["start_codon"],
                }
                for e in source
            ]
        )

    rename_map = {
        "SwissIso_Tid": "Tid",
        "SwissIso_GenomePos": "GenomePos",
        "SwissIso_StartCodon": "StartCodon",
        "Gene": "Symbol",
    }
    for old, new in rename_map.items():
        if old in isos.columns and new not in isos.columns:
            isos = isos.rename(columns={old: new})

    missing = {"Tid", "GenomePos", "StartCodon"} - set(isos.columns)
    if missing:
        raise ValueError(
            f"Isoform picks missing required columns: {sorted(missing)}. Expected "
            f"Tid, GenomePos, StartCodon (or SwissIso_* / inline tid, genome_pos, "
            f"start_codon)."
        )
    return isos


def restrict_to_isoforms(
    df: pd.DataFrame, isos: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """Restrict the start list to specific TIS picks.

    ``isos`` is a normalized picks frame from :func:`load_isoform_picks`.

    Returns (filtered_df, gene_names).  The filter keeps:
      - All Annotated rows for the relevant genes (canonical references)
      - The specific picked TIS rows
    """
    required = ["Tid", "GenomePos", "StartCodon"]

    if "Symbol" in isos.columns and isos["Symbol"].notna().any():
        gene_names = sorted(isos["Symbol"].dropna().unique())
    else:
        merged = df.merge(isos[required], on=required, how="inner")
        gene_names = sorted(merged["Symbol"].unique())

    gene_mask = df["Symbol"].isin(gene_names)
    annotated_mask = gene_mask & (df["RecatTISType"] == "Annotated")

    iso_keys = isos[required].drop_duplicates()
    picked = df.merge(iso_keys, on=required, how="left", indicator=True)
    picked_mask = (picked["_merge"] == "both").to_numpy()

    final_mask = annotated_mask.to_numpy() | picked_mask
    restricted = df[final_mask].copy().reset_index(drop=True)

    n_isos_requested = len(isos)
    n_picked_matched = int(picked_mask.sum())
    n_annotated = int(annotated_mask.sum())
    logger.info(
        "Isoform restriction: %d requested, %d matched, %d canonical Annotated rows "
        "across %d genes (total %d rows)",
        n_isos_requested, n_picked_matched, n_annotated, len(gene_names), len(restricted),
    )
    if n_picked_matched < n_isos_requested:
        logger.warning(
            "%d of %d requested isoforms are not in the start list",
            n_isos_requested - n_picked_matched, n_isos_requested,
        )

    return restricted, gene_names


# ── Precompute ───────────────────────────────────────────────────────────


def collect_all_proteins(genes) -> list[str]:
    """Return every protein sequence (canonical + isoform) across genes."""
    proteins: list[str] = []
    for g in genes:
        if g.canonical_protein:
            proteins.append(g.canonical_protein)
        for s in g.tis_sites:
            if s.isoform_protein:
                proteins.append(s.isoform_protein)
            if s.canonical_protein:
                proteins.append(s.canonical_protein)
    return proteins


def write_proteins_fasta(proteins: list[str], out_path: Path) -> int:
    """Write deduped, sha1-keyed FASTA for GPU precompute jobs."""
    from swissisoform.plm.embed import protein_hash

    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    n = 0
    with open(out_path, "w") as fh:
        for seq in proteins:
            stripped = seq.rstrip("*").upper()
            if not stripped:
                continue
            h = protein_hash(stripped)
            if h in seen:
                continue
            seen.add(h)
            fh.write(f">{h}\n{stripped}\n")
            n += 1
    return n


def _pepquery_reference_db() -> str:
    """The ``-db`` value for PepQuery: a staged local FASTA, else the alias.

    ``swissprot:human`` makes PepQuery download UniProt's human reference
    proteome over FTP, which UniProt has retired — the alias now fails on every
    machine. ``setup_databases.py pepquery-db`` stages the identical file over
    HTTPS; when it is present we hand PepQuery the path and it never touches the
    network.

    Falls back to the alias rather than raising so the pipeline still runs
    wherever FTP happens to work, and so a missing stage degrades to D3
    not-evaluable instead of killing the run.
    """
    from swissisoform.setup.databases import PEPQUERY_DB_FASTA

    if PEPQUERY_DB_FASTA.exists():
        return str(PEPQUERY_DB_FASTA)
    logger.warning(
        "pepquery: %s not staged — falling back to the 'swissprot:human' alias, "
        "which downloads over FTP and will fail (UniProt retired FTP). Run: "
        "python scripts/setup/setup_databases.py pepquery-db",
        PEPQUERY_DB_FASTA,
    )
    return "swissprot:human"


def precompute_protein_tool(name: str, proteins: dict[str, str] | list[str]) -> dict:
    """Run one protein-level external tool; results are keyed by ``protein_hash``.

    One place for each tool's arguments, shared by :func:`run_precompute` and the
    per-step workflow (``swissisoform.workflow``), so the two cannot drift.
    """
    if name == "localization":
        return precompute_deeploc(proteins, model="Fast", device="cpu")
    if name == "signalp":
        return precompute_signalp(proteins)
    if name == "targetp":
        return precompute_targetp(proteins)
    if name == "interproscan":
        return precompute_interproscan(proteins)
    raise ValueError(f"{name!r} has no protein-level precompute")


#: Mass-spec datasets searched, from the local PepQueryDB mirror when staged.
PEPQUERY_DATASETS = (
    "Deep_29_healthy_human_tissues_PXD010154",
    "GTEx_32_Tissues_Proteome_PXD016999",
)


def run_precompute(
    genes,
    all_proteins: list[str],
    skip: set[str],
    scoring: ScoringConfig | None = None,
) -> dict:
    """Run precompute steps.  `skip` controls which precomputes fire.

    The PLM, SAE and structure modules read their GPU caches themselves.
    """
    preds: dict = {}
    scoring = scoring or ScoringConfig()

    if "localization" not in skip:
        deeploc_input = {}
        for gene in genes:
            deeploc_input[f"canonical_{gene.gene_name}"] = gene.canonical_protein
            for site in gene.tis_sites:
                deeploc_input[site.tis_id] = site.isoform_protein
                deeploc_input[f"canonical_{site.tis_id}"] = site.canonical_protein
        preds["deeploc"] = precompute_protein_tool("localization", deeploc_input)
    else:
        preds["deeploc"] = {}

    if "massspec" not in skip:
        unique_peps = collect_unique_peptides(genes)
        preds["pepquery"] = precompute_pepquery(
            unique_peps,
            dataset=",".join(PEPQUERY_DATASETS),
            reference_db=_pepquery_reference_db(),
            fix_mods=scoring.pepquery_fix_mods,
            var_mods=scoring.pepquery_var_mods,
            max_var=scoring.pepquery_max_var,
        )
    else:
        preds["pepquery"] = {}

    for name in ("signalp", "targetp", "interproscan"):
        preds[name] = precompute_protein_tool(name, all_proteins) if name not in skip else {}

    return preds


def _load_generef() -> dict[str, dict] | None:
    """Load the UniProt gene-reference table written by scripts/setup/fetch_generef.py."""
    import json

    if GENEREF_JSON.exists():
        return json.loads(GENEREF_JSON.read_text())
    return None


def _gene_locus(gene, skeletons: dict | None = None) -> tuple[str, int, int] | None:
    """``(chrom, start, end)`` bounding box over a gene's canonical + isoform ORFs.

    Covers the canonical CDS and every isoform ORF — including 5′ extensions —
    so the variant fetch can pull variants by position (flag B), recovering those
    a database attributed to an overlapping gene. With *skeletons*, the box also
    reaches each ORF's transcript 5' end, so its 5'UTR is fetched the same way.
    ``None`` when no genomic intervals or chrom are available (e.g. skeleton not
    loaded).
    """
    chrom: str | None = None
    intervals: list[tuple[int, int]] = list(gene.canonical_orf_exons or [])
    for s in gene.tis_sites:
        if chrom is None:
            chrom = getattr(s, "chrom", None)
        intervals.extend(s.orf_exons or [])
        intervals.extend(s.canonical_orf_exons or [])
        sk = (skeletons or {}).get(s.transcript_id)
        if sk is not None and sk.exons and s.orf_exons:
            # The 5'UTR runs from the transcript's 5' end to the ORF.
            if sk.strand == "+":
                intervals.append((sk.exons[0][0], s.orf_exons[0][0]))
            else:
                intervals.append((s.orf_exons[-1][1], sk.exons[-1][1]))
    if not chrom or not intervals:
        return None
    return chrom, min(a for a, _ in intervals), max(b for _, b in intervals)


def fetch_gene_clinical(
    clinical_mod: ClinicalModule,
    gene_name: str,
    transcript_id: str,
    gene_locus: tuple[str, int, int] | None,
) -> None:
    """Fill *clinical_mod*'s cache with one gene's validated variants."""
    try:
        variants = clinical_mod.fetch_variants(
            gene_name, transcript_id=transcript_id, gene_locus=gene_locus
        )
        clinical_mod._variant_cache[gene_name] = variants
    except Exception as e:  # pragma: no cover
        logger.warning("Clinical fetch failed for %s: %s", gene_name, e)


def fetch_clinical(
    clinical_mod: ClinicalModule, genes: list, skeletons: dict | None = None
) -> None:
    """Fill *clinical_mod*'s per-gene cache with each gene's validated variants."""
    for gene in genes:
        fetch_gene_clinical(
            clinical_mod,
            gene.gene_name,
            gene.canonical_transcript_id,
            _gene_locus(gene, skeletons),
        )


def variant_validator(ref) -> ConsequenceValidator:
    """The consequence validator the variant modules share."""
    return ConsequenceValidator(cds_df=ref.cds_df, genome_fasta=str(GENOME))


def build_pipeline(cfg, preds, ref, genes, skip: set[str]) -> AnnotationPipeline:
    """Build the annotation pipeline, omitting modules in `skip`.

    ``ref`` is read only by the variant modules (clinical, variant_intersection),
    so a pipeline of other modules can be built without loading it.
    """
    validator = None
    if not {"clinical", "variant_intersection"} <= skip:
        validator = variant_validator(ref)

    protein_mods = []
    if "biophysics" not in skip:
        protein_mods.append(BiophysicsModule(cfg))
    if "motifs" not in skip:
        protein_mods.append(MotifsModule(cfg))
    if "stability" not in skip:
        protein_mods.append(StabilityModule(cfg))
    if "massspec" not in skip:
        from swissisoform.compare.massspec import MassSpecCompare

        protein_mods.append(MassSpecCompare(validated_peptides=preds["pepquery"]))
    if "clinical" not in skip:
        clinical_mod = ClinicalModule(cfg, validator=validator)
        fetch_clinical(clinical_mod, genes, getattr(ref, "exon_skeletons", None))
        protein_mods.append(clinical_mod)
    if "localization" not in skip:
        protein_mods.append(LocalizationModule(cfg, predictions=preds["deeploc"]))
    if "signalp" not in skip:
        protein_mods.append(SignalPModule(cfg, predictions=preds["signalp"]))
    if "targetp" not in skip:
        protein_mods.append(TargetPModule(cfg, predictions=preds["targetp"]))
    if "interproscan" not in skip:
        protein_mods.append(InterProScanModule(cfg, predictions=preds["interproscan"]))

    site_mods = []
    if "core_identity" not in skip:
        site_mods.append(CoreIdentityModule(cfg))
    if "initiation_context" not in skip:
        site_mods.append(InitiationContextModule(cfg))
    if "conservation" not in skip:
        site_mods.append(ConservationModule(cfg))
    if "conservation_frame" not in skip:
        site_mods.append(ConservationFrameModule(cfg))
    if "variant_intersection" not in skip:
        site_mods.append(
            VariantIntersectionModule(
                validator=validator, skeletons=getattr(ref, "exon_skeletons", None)
            )
        )
    if "plm_vep" not in skip:
        site_mods.append(PLMVEPModule(cfg))
    if "sae" not in skip:
        # Reads the per-protein 6B SAE caches (sae_esmc/<SIZE>); top_k bounds the
        # list columns flattened into all_paired (full inventory lives in the
        # standalone export). Emits status=no_cache when a protein isn't encoded.
        # min_prevalence=2 drops single-residue (noise) features from the feature
        # universe BEFORE ranking + the top-30 slice, so the stored top-30 is a
        # true top-30 of >=2-AA features (and the counts match what's displayed).
        site_mods.append(
            SAEFeatureModule(cfg, **SAE_PIPELINE_KWARGS)
        )
    if "varianteffect" not in skip:
        site_mods.append(
            VariantEffectModule(
                cfg,
                alphamissense_db=cfg.clinical.alphamissense_db if cfg.clinical else None,
            )
        )
    if "structure" not in skip:
        backend = cfg.structure.backend if cfg.structure else DEFAULT_BACKEND
        site_mods.append(StructureModule(cfg, backend=backend))

    gene_mods = []
    if "generef" not in skip:
        generef_data = _load_generef()
        if generef_data:
            gene_mods.append(GeneRefModule(cfg, gene_annotations=generef_data))
        else:
            logger.info("generef: %s missing — skipping gene-level reference", GENEREF_JSON)

    return AnnotationPipeline(
        protein_modules=protein_mods, site_modules=site_mods, gene_modules=gene_mods
    )


# ── Spot check ───────────────────────────────────────────────────────────


def print_spot_check(genes, limit: int | None = 5) -> None:
    """Print condensed per-gene / per-TIS spot check.  `limit` caps TIS per gene."""
    for gene in sorted(genes, key=lambda g: g.gene_name):
        can = gene.canonical_annotations
        bio = can.get("biophysics", {})
        clin_sum = can.get("clinical", {}).get("summary", {})
        loc = can.get("localization", {})
        n_tis = len(gene.tis_sites)
        print(
            f"\n{gene.gene_name}  ({gene.canonical_transcript_id}, "
            f"{len(gene.canonical_protein.rstrip('*'))} aa, {n_tis} TIS)"
        )
        print(
            f"  bio pI={bio.get('pI', 0):.2f} gravy={bio.get('gravy', 0):.3f}  "
            f"clin={clin_sum.get('total_variants', 0)} vars  "
            f"loc={loc.get('deeploc_prediction')}"
        )

        sites = sorted(gene.tis_sites, key=lambda s: (s.orf_type.value, s.position))
        if limit:
            sites = sites[:limit]
        for site in sites:
            ia = site.isoform_annotations
            isc = ia.get("scoring", {}) or {}
            iplm = ia.get("plm_vep", {}) or {}
            istr = ia.get("structure", {}) or {}
            ilen = len(site.isoform_protein.rstrip("*"))
            kozak = site.kozak_context or "—"
            print(
                f"    TIS {site.tis_id} ({site.orf_type.value}, {ilen} aa, kozak={kozak})"
            )
            print(
                f"      score: "
                f"existence={isc.get('existence_score')}/{isc.get('existence_evaluable')} "
                f"(hi={isc.get('existence_high_confidence')})  "
                f"functional={isc.get('functional_score')}/{isc.get('functional_evaluable')} "
                f"(hi={isc.get('functional_high_confidence')})"
            )
            print(
                f"      plm[{iplm.get('status', '—')}]  "
                f"struct[{istr.get('status', '—')}/{istr.get('backend', '—')}]"
            )
        if limit and n_tis > limit:
            print(f"    ... and {n_tis - limit} more TIS (use --no-spot-check-limit to see all)")


# ── Public API ─────────────────────────────────────────────────────────────


@dataclass
class RunSpec:
    """Declarative specification for a single pipeline run."""

    gene_names: list[str] | None          # None = all genes
    # Rows built outside the start list (run_external_starts.py); bypasses load_starts.
    restricted_df: pd.DataFrame | None
    cell_lines: list[str]
    min_cell_lines: int
    skip: set[str]
    run_name: str
    fasta_out: Path
    emit_fasta: bool = False
    gtf: Path = GTF
    genome: Path = GENOME
    protein_fasta: Path = PROTEIN
    out_dir: Path | None = None            # default OUT / run_name
    spot_check_limit: int | None = 5
    # The ribotish release the start list is read from (io/starts.py).
    starts_dir: Path = STARTS_DIR
    # Specific starts to run (load_isoform_picks); with them, gene_names is derived.
    isoform_picks: pd.DataFrame | None = None
    # Frozen tag-registry version to fire (data/reference/tags/<version>/). The
    # tag columns are additive — a run without the registry built still produces
    # every existing column, it just carries no tags.
    tag_registry_version: str = TAG_REGISTRY_DEFAULT
    # The fold model the structure readers use (structure.fold.BACKENDS); None: the default.
    fold_model: str | None = None


@dataclass
class PreparedRun:
    """Result of Stages 1–5: references + assembled genes + proteins + config."""

    ref: object          # UpstreamReference
    genes: list          # assembled Gene objects
    all_proteins: list[str]
    cfg: object          # PipelineConfig
    n_fasta_written: int = 0
    population: dict = dataclasses.field(default_factory=dict)
    # The start frame the genes were assembled from (the workflow's catalog).
    frame: pd.DataFrame | None = None


class _EmptyGenes(Exception):
    """Internal signal: no genes assembled (run() maps to exit code 1)."""


def prepare(spec: RunSpec) -> PreparedRun:
    """Stages 1–5: load references, samples, gene selection, assembly, fasta."""
    logger.info("Stage 1: loading shared references")
    ref = UpstreamReference.load(
        gtf_path=spec.gtf, genome_fasta=spec.genome, protein_fasta=spec.protein_fasta
    )

    gene_names = spec.gene_names
    if spec.restricted_df is not None:
        final = spec.restricted_df
        population = {"starts": {"source": "restricted_df (rows built outside the start list)"}}
    else:
        logger.info("Stage 2: start list (%s; %s)", spec.starts_dir, ",".join(spec.cell_lines))
        loaded = load_starts(spec.starts_dir, lines=spec.cell_lines)
        final = loaded.frame
        population = {"starts": loaded.provenance}
        if spec.isoform_picks is not None:
            final, gene_names = restrict_to_isoforms(final, spec.isoform_picks)
        elif gene_names is not None:
            final = final[final["Symbol"].isin(gene_names)].copy()

    n_genes_label = f"{len(gene_names)} genes" if gene_names else "ALL genes"
    logger.info("Stage 3: gene selection → %s (run_name=%s)", n_genes_label, spec.run_name)
    population["rows"] = len(final)

    logger.info("Stage 4: assembling gene + TIS domain objects")
    genes = assemble_genes(
        final,
        gene_names=gene_names,
        genome_fasta=spec.genome,
        exon_skeletons=ref.exon_skeletons,
    )
    n_tis = sum(len(g.tis_sites) for g in genes)
    logger.info("Assembled %d genes, %d TIS", len(genes), n_tis)
    if not genes:
        logger.error("No genes assembled — check gene names / isoform file / cell-line filter")
        raise _EmptyGenes

    cfg = build_config(min_cell_lines=spec.min_cell_lines, fold_model=spec.fold_model)
    logger.info("Stage 5: precompute (skip=%s)", sorted(spec.skip) or "none")
    all_proteins = collect_all_proteins(genes)
    n_written = write_proteins_fasta(all_proteins, spec.fasta_out)
    logger.info("proteins.fa: %d unique sequences -> %s", n_written, spec.fasta_out)

    return PreparedRun(
        ref=ref, genes=genes, all_proteins=all_proteins, cfg=cfg,
        n_fasta_written=n_written, population=population, frame=final,
    )


def annotate(prepared: PreparedRun, spec: RunSpec) -> pd.DataFrame:
    """Stages 6–7 minus file writing: precompute, annotate, compare, score."""
    genes = prepared.genes
    cfg = prepared.cfg
    all_proteins = prepared.all_proteins

    preds = run_precompute(genes, all_proteins, spec.skip, scoring=cfg.scoring)
    logger.info(
        "Precompute done: deeploc=%d signalp=%d targetp=%d ips=%d",
        len(preds["deeploc"]), len(preds["signalp"]), len(preds["targetp"]),
        len(preds["interproscan"]),
    )

    logger.info("Stage 6: annotate + compare + score")
    pipeline = build_pipeline(cfg, preds, prepared.ref, genes, spec.skip)
    pipeline.run(genes)
    return finish(genes, cfg, spec)


def finish(genes: list, cfg, spec: RunSpec) -> pd.DataFrame:
    """Compare, score and tag annotated genes into the paired frame.

    Shared by :func:`annotate` and the workflow's compare step, which attaches
    each module's results from disk instead of running the pipeline.
    """
    if "biophysics" not in spec.skip:
        compare_genes(genes, scope_a_modules=[BiophysicsModule(cfg)])
    else:
        compare_genes(genes, scope_a_modules=[])

    scoring_mod = EvidenceScoringModule(cfg)
    all_sites = [site for gene in genes for site in gene.tis_sites]
    scoring_mod.run(all_sites)
    logger.info("Annotation + comparison + scoring complete")

    # Tags run last, over the finished frame: a threshold tag's cutoff was derived
    # from a named parquet column, so it is evaluated against that column rather
    # than against a rebuilt one. `all_sites` is in the same nesting order the
    # frame is built from, which is what aligns the derived tags to their rows.
    paired = paired_tis_dataframe(genes)
    return _attach_tags(paired, all_sites, cfg, spec)


def _attach_tags(
    paired: pd.DataFrame,
    all_sites: list,
    cfg,
    spec: RunSpec,
) -> pd.DataFrame:
    """Add the tag columns, or leave the frame untouched and say why.

    The tag layer is additive, so neither a missing registry nor a tag that
    cannot be evaluated may fail a run that is otherwise complete — the other 533
    columns are correct either way, and a multi-hour run should not be lost to a
    late, optional stage. Both paths log at WARNING, because a parquet silently
    lacking tags is indistinguishable from one whose tags all came out empty.

    **Every** exception is caught, not just ours. Narrowing this to
    ``TagRegistryError``/``TagEvaluationError`` was the same mistake in a smaller
    form: a ``KeyError`` from a transform, or an unknown criterion reaching
    ``score_criterion``, would escape here — after the whole annotation has run
    and before ``run()`` writes any parquet, so the entire run is lost to a bug
    in the optional stage. An unexpected failure is logged at ERROR with its
    traceback, which is where it can be seen, and the run still lands.
    """
    if "tags" in spec.skip:
        logger.info("Tags: skipped (--skip-modules tags)")
        return paired
    try:
        registry = load_tag_registry(spec.tag_registry_version)
        return TagModule(registry, cfg).annotate_frame(paired, all_sites)
    except (TagRegistryError, TagEvaluationError) as exc:
        logger.warning(
            "Tags: %s are absent from this run. %s",
            "/".join(TagModule.OUTPUT_COLUMNS),
            exc,
        )
        return paired
    except Exception:
        logger.exception(
            "Tags: %s are absent from this run — unexpected failure in the "
            "tag layer. This is a bug; the run continues because every other "
            "column is correct.",
            "/".join(TagModule.OUTPUT_COLUMNS),
        )
        return paired


def _write_parquet_atomic(df: pd.DataFrame, path: Path, schema: pa.Schema) -> None:
    """Write a parquet against *schema* that is never observable half-finished.

    A same-directory temp file plus ``os.replace`` means a reader sees either no
    file or the complete one — a plain ``to_parquet`` into the final path leaves
    a truncated file behind when the job is killed mid-write (Slurm timeout, OOM).
    """
    write_table_atomic(pa.Table.from_pandas(df, schema=schema, preserve_index=False), path)


def _write_population_sidecar(
    out_dir: Path, spec: RunSpec, population: dict, cfg: object
) -> Path:
    """Record which TIS population this run was computed over, beside its parquet.

    Scores, percentiles and any reference panel calibrated on a catalog are only
    meaningful against the population it covers: which ribotish release, which
    lines, and what the connector dropped. The parquet itself reveals none of it,
    so the two travel together.
    """
    scoring = getattr(cfg, "scoring", None) or ScoringConfig()
    path = out_dir / POPULATION_SIDECAR
    path.write_text(
        json.dumps(
            {
                "run_name": spec.run_name,
                "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "cell_lines": list(spec.cell_lines or []),
                "min_cell_lines": getattr(scoring, "min_cell_lines", None),
                **population,
            },
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {path} (population this run covers: {population.get('rows')} rows)")
    return path


def _write_scoring_sidecar(out_dir: Path, cfg: object, run_name: str) -> Path:
    """Record the thresholds this run scored with, beside its parquet.

    The verdict columns are only interpretable against the config that produced
    them, and the site layer would otherwise import its own copy — three readers
    of "does this element qualify", agreeing only by accident. Written here so a
    parquet and its thresholds always travel together, including when an older
    parquet is re-rendered after a retune. Read back by
    ``site.evidence.use_scoring_config``.
    """
    scoring = getattr(cfg, "scoring", None) or ScoringConfig()
    path = out_dir / SCORING_SIDECAR
    path.write_text(
        json.dumps(
            {
                "run_name": run_name,
                "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "scoring": dataclasses.asdict(scoring),
            },
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {path} (thresholds this run was scored with)")
    return path


def write_outputs(
    paired: pd.DataFrame, genes: list, cfg, spec: RunSpec, population: dict, out_dir: Path
) -> Path:
    """Write the per-gene parquets, the sidecars, then ``all_paired.parquet``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    all_path = out_dir / "all_paired.parquet"
    # ONE schema for every file this run writes — the combined parquet and each
    # per-gene slice. Per-frame inference breaks on a frame whose rows all hold
    # an empty struct (no clinical hits => by_source == {}, which Parquet cannot
    # represent), and that hazard is not specific to the small slices: a run with
    # no clinical hits anywhere hits it on all_paired too. paired_table also
    # pins the clinical summaries to map types, so the schema no longer depends
    # on which variant sources and consequence terms this frame happened to see
    # — without that, two shards of one campaign disagree on the same column.
    # Built once (paired_table); every per-gene slice is written against its schema.
    table = paired_table(paired, tag_schema_overrides(paired))
    schema = table.schema
    for gene_name, sub in paired.groupby("gene_name"):
        gpath = out_dir / f"{gene_name}_paired.parquet"
        pq.write_table(pa.Table.from_pandas(sub, schema=schema, preserve_index=False), gpath)
        if len(genes) <= 50:
            print(f"  {gene_name}: {len(sub)} rows -> {gpath.name}")
    if len(genes) > 50:
        print(f"  (per-gene parquets written for {len(genes)} genes)")
    _write_scoring_sidecar(out_dir, cfg, spec.run_name)
    _write_population_sidecar(out_dir, spec, population, cfg)
    # all_paired.parquet lands last, and atomically. The sharded genome-wide run
    # treats its existence as "this shard finished", so writing it first (or in
    # place) let a job killed mid-run leave a done-marker over a partial
    # directory or a truncated file — skipped forever on every later resume.
    write_table_atomic(table, all_path)
    print(f"\nwrote {all_path} ({len(paired)} rows, {len(paired.columns)} cols)")
    return all_path


def run(spec: RunSpec) -> int:
    """Full orchestration: Stages 1–7 + output writing.  Returns exit code."""
    t_start = time.perf_counter()

    try:
        prepared = prepare(spec)
    except _EmptyGenes:
        return 1

    if spec.emit_fasta:
        logger.info(
            "--emit-fasta: wrote %d seqs to %s; stopping before precompute/annotate",
            prepared.n_fasta_written, spec.fasta_out,
        )
        return 0

    paired = annotate(prepared, spec)

    print_spot_check(prepared.genes, limit=spec.spot_check_limit)

    out_dir = spec.out_dir or (OUT / spec.run_name)
    write_outputs(paired, prepared.genes, prepared.cfg, spec, prepared.population, out_dir)

    elapsed = time.perf_counter() - t_start
    logger.info("Total wall time: %.1f min", elapsed / 60)
    return 0
