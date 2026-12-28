"""Shared path constants, module lists, preset discovery, and config builder.

Extracted from scripts/run.py so that both scripts/run.py and future
front-ends (runner.py, CLI) can import them without duplicating logic.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

from swissisoform.config import (
    CELL_LINES,
    ClinicalConfig,
    ConservationConfig,
    PipelineConfig,
    ScoringConfig,
    StructureConfig,
)
from swissisoform.paths import OUTPUT, REFERENCE, ROOT

# ── Paths ────────────────────────────────────────────────────────────────

DATA = REFERENCE
OUT = OUTPUT

GTF = DATA / "gencode.v50.primary_assembly.annotation.gtf"
GENOME = DATA / "Gencode_v50_GRCh38.primary_assembly.genome.fa"
PROTEIN = DATA / "gencode.v50.pc_translations.fa"

# The start list: ribotish's release (io/starts.py). Read in place, never copied, so
# the release swissisoform reads is the one ribotish recorded in release.json.
# Link the release here, or point SWISSISO_STARTS_DIR at it.
STARTS_DIR = Path(os.environ.get("SWISSISO_STARTS_DIR") or DATA / "ribotish" / "release")

# Reference DBs (optional — modules degrade gracefully when absent)
GNOMAD_DB = DATA / "gnomad" / "gnomad_v4.1_exome.parquet"
CLINVAR_DB = DATA / "clinvar" / "variant_summary.parquet"
COSMIC_DB = DATA / "cosmic" / "cosmic_variants.parquet"
ALPHAMISSENSE_DB = DATA / "alphamissense" / "AlphaMissense_hg38.tsv.gz"
GENEREF_JSON = DATA / "generef" / "generef.json"
PHYLOP_BW = DATA / "zoonomia" / "cactus241way.phyloP.bw"
PHASTCONS_BW = DATA / "zoonomia" / "hg38.phastCons100way.bw"
HAL_FILE = DATA / "zoonomia" / "241-mammalian-2020v2.hal"
HAL_SIF = DATA / "zoonomia" / "singularity" / "cactus.sif"
# The N-terminal stability ensemble, provisioned like the tag registry: built once
# by scripts/setup/build_stability_model.py and read by hash, never trained per run.
STABILITY_DIR = Path(os.environ.get("SWISSISO_STABILITY_DIR") or DATA / "stability")
STABILITY_VERSION = "v1"

HAL2MAF_BIN = ROOT / "scripts" / "bin" / "hal2maf"
HALSTATS_BIN = ROOT / "scripts" / "bin" / "halStats"

ALL_CELL_LINES = list(CELL_LINES)

# Presets — auto-discovered from presets/*.toml at the repo root. Each TOML is a
# self-contained named run: either `genes = [...]` (+ optional cell_lines) or an
# inline `[[isoforms]]` array of {gene, tid, genome_pos, start_codon} picks, plus
# run_name / min_cell_lines. Drop a new .toml in presets/ to add a named run.
PRESETS_DIR = ROOT / "presets"


def load_presets() -> dict[str, dict]:
    """Load every presets/*.toml into {name: spec}; the preset name is the stem."""
    presets: dict[str, dict] = {}
    if PRESETS_DIR.is_dir():
        for f in sorted(PRESETS_DIR.glob("*.toml")):
            with open(f, "rb") as fh:
                presets[f.stem] = tomllib.load(fh)
    return presets


PRESETS = load_presets()

ALL_PROTEIN_MODULES = [
    "biophysics", "motifs", "massspec", "clinical",
    "localization", "signalp", "targetp", "interproscan", "stability",
]
ALL_SITE_MODULES = [
    "core_identity", "initiation_context", "conservation", "conservation_frame",
    "variant_intersection", "plm_vep", "sae", "varianteffect", "structure",
]
ALL_GENE_MODULES = ["generef"]
# Modules that run after AnnotationPipeline, over the finished paired frame
# rather than over Gene objects. Skippable by the same --skip-modules names.
ALL_POST_MODULES = ["tags"]


# ── Configuration ────────────────────────────────────────────────────────


def build_config(min_cell_lines: int = 3, fold_model: str | None = None) -> PipelineConfig:
    """Build PipelineConfig populated with local DB paths when available.

    Args:
        min_cell_lines: ScoringConfig.min_cell_lines (D1). Default 3; presets
            may override it.
        fold_model: StructureConfig.backend (``structure.fold.BACKENDS``); None
            for the default.
    """
    cfg = PipelineConfig()
    cfg.clinical = ClinicalConfig(
        gnomad_db=GNOMAD_DB if GNOMAD_DB.exists() else None,
        clinvar_db=CLINVAR_DB if CLINVAR_DB.exists() else None,
        cosmic_db=COSMIC_DB if COSMIC_DB.exists() else None,
        alphamissense_db=ALPHAMISSENSE_DB if ALPHAMISSENSE_DB.exists() else None,
    )
    cfg.conservation = ConservationConfig(
        phylop_bigwig=PHYLOP_BW if PHYLOP_BW.exists() else None,
        phastcons_bigwig=PHASTCONS_BW if PHASTCONS_BW.exists() else None,
        hal_path=HAL_FILE if HAL_FILE.exists() else None,
        hal_tree_newick=None,
        hal2maf_binary=str(HAL2MAF_BIN) if HAL_SIF.exists() else "hal2maf",
        halstats_binary=str(HALSTATS_BIN) if HAL_SIF.exists() else "halStats",
        hal_ref_genome="Homo_sapiens",
    )
    # Use ScoringConfig defaults for the high-confidence cutoffs (5/3) and the
    # principled C3/D1 anchors; the 13-gene set validates scoring LOGIC, not
    # calibration, so no per-run override of those thresholds.
    cfg.scoring = ScoringConfig(min_cell_lines=min_cell_lines)
    # Folding backend is config-driven: the GPU fold job, the cache-lookup
    # precompute, and StructureModule all read cfg.structure.backend, so they
    # never disagree on which backend's cache to write/read.
    cfg.structure = StructureConfig(backend=fold_model) if fold_model else StructureConfig()
    return cfg
