"""Pipeline orchestration for SwissIsoform v2.

Wires annotation modules to Gene objects, running ProteinModules symmetrically
on canonical and isoform proteins, SiteModules on each TIS, and gene-level
modules once per gene.

Context-aware dispatch: modules whose ``annotate(protein, ...)`` signature
accepts additional kwargs (``canonical_protein``, ``gene_name``) receive
them automatically.  Modules with the minimal ``annotate(protein)`` signature
are called unchanged.  This preserves the simple ProteinModule protocol for
pure-function modules while letting clinical/massspec get the context they
need — without silently degrading.
"""

from __future__ import annotations

import inspect
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from swissisoform.io.canonical import (
    get_canonical_genome_positions,
    get_protein_products,
    get_start_codons,
    get_utr_lengths,
    load_reference_features,
)
from swissisoform.io.gtf import load_exon_skeletons
from swissisoform.models import Gene, TranscriptCoordinates, TranslationInitiationSite

logger = logging.getLogger(__name__)


class UpstreamReference:
    """Shared GTF + FASTA reference tables for multi-sample upstream runs.

    Loading GENCODE features takes ~30 s; the protein FASTA another ~5 s.
    ``UpstreamReference.load`` does that work once, and each sample run
    reuses the result.
    """

    def __init__(
        self,
        *,
        genome_pos: pd.DataFrame,
        utr_lengths: pd.DataFrame,
        start_codons: pd.DataFrame,
        protein_products: pd.DataFrame,
        cds_df: pd.DataFrame,
        exon_skeletons: dict[str, TranscriptCoordinates] | None = None,
    ) -> None:
        """Hold preloaded reference tables shared across upstream sample runs."""
        self.genome_pos = genome_pos
        self.utr_lengths = utr_lengths
        self.start_codons = start_codons
        self.protein_products = protein_products
        # Raw CDS feature table (chromosome, start, end, strand, gene_id,
        # transcript_id, feature_type) — consumed by ConsequenceValidator
        # to build genomic→coding position maps for variant validation.
        self.cds_df = cds_df
        # Per-transcript exon skeletons (Layer 1 of the ORF-exon infrastructure).
        # Consumed by the assembly layer to populate Gene.canonical_orf_exons
        # and TIS.orf_exons, which in turn unblocks genomic-coordinate modules
        # (conservation region means, clinical variant intersection, etc.).
        self.exon_skeletons = exon_skeletons or {}

    @classmethod
    def load(
        cls,
        *,
        gtf_path: str | Path,
        genome_fasta: str | Path | None,
        protein_fasta: str | Path | None,
    ) -> "UpstreamReference":
        """Build reference tables from GTF + FASTAs."""
        if genome_fasta is None or protein_fasta is None:
            raise ValueError(
                "genome_fasta and protein_fasta are required for canonical "
                "imputation — pass paths to download_references.sh outputs"
            )
        features = load_reference_features(gtf_path)
        return cls(
            genome_pos=get_canonical_genome_positions(features["CDS"]),
            utr_lengths=get_utr_lengths(features["CDS"], features["UTR"]),
            start_codons=get_start_codons(features["start_codon"], genome_fasta),
            protein_products=get_protein_products(protein_fasta),
            cds_df=features["CDS"],
            exon_skeletons=load_exon_skeletons(str(gtf_path)),
        )


@lru_cache(maxsize=None)
def _annotate_param_names(annotate_fn) -> frozenset[str]:
    """Return the parameter names of *annotate_fn* (cached per function)."""
    return frozenset(inspect.signature(annotate_fn).parameters)


def _call_annotate(mod: Any, protein: str, **context: Any) -> dict[str, Any]:
    """Call ``mod.annotate(protein, ...)`` passing only kwargs it accepts.

    This is how the pipeline gets context (gene_name, canonical_protein) to
    modules that need it without breaking the ProteinModule protocol for
    modules that don't.  Modules opt in by declaring kwargs in their
    ``annotate()`` signature.

    Args:
        mod: A ProteinModule instance with an ``annotate`` method.
        protein: The protein sequence to annotate.
        **context: Optional context kwargs. Only those matching parameter
            names on ``mod.annotate`` are forwarded.

    Returns:
        Whatever ``mod.annotate`` returns.
    """
    param_names = _annotate_param_names(mod.annotate)
    supported = {k: v for k, v in context.items() if k in param_names}
    return mod.annotate(protein, **supported)


class AnnotationPipeline:
    """Orchestrate annotation modules over a list of genes.

    The pipeline runs three kinds of modules:
    - ProteinModules: called with `annotate(protein)`, run on both canonical
      and each isoform protein. Must have MODULE_NAME attribute.
    - SiteModules: called with `annotate_site(site)`, run once per TIS.
      Must have MODULE_NAME attribute.
    - GeneModules: called with `annotate_gene(gene)`, run once per gene.
      Must have MODULE_NAME attribute. Results stored in gene.gene_annotations.

    Attributes:
        protein_modules: Modules implementing annotate(protein: str) -> dict.
        site_modules: Modules implementing annotate_site(site: TIS) -> dict.
        gene_modules: Modules implementing annotate_gene(gene: Gene) -> dict.
    """

    def __init__(
        self,
        protein_modules: list[Any] | None = None,
        site_modules: list[Any] | None = None,
        gene_modules: list[Any] | None = None,
    ) -> None:
        """Initialize with optional module lists (defaults to empty lists)."""
        self.protein_modules = protein_modules or []
        self.site_modules = site_modules or []
        self.gene_modules = gene_modules or []

    def run(self, genes: list[Gene]) -> list[Gene]:
        """Run all annotation modules over a list of genes.

        Processing order per gene:
        1. ProteinModules on canonical protein -> gene.canonical_annotations
        2. ProteinModules on each isoform protein -> tis.isoform_annotations
        3. SiteModules on each TIS -> tis.isoform_annotations
        4. GeneModules on the gene -> gene.gene_annotations

        Args:
            genes: List of Gene objects with canonical_protein and tis_sites
                populated. Each TIS should have isoform_protein set.

        Returns:
            The same Gene objects with annotations populated.
        """
        logger.info(
            "Running annotation pipeline: %d genes, %d protein modules, "
            "%d site modules, %d gene modules",
            len(genes),
            len(self.protein_modules),
            len(self.site_modules),
            len(self.gene_modules),
        )

        for gene in genes:
            self._annotate_gene(gene)

        total_tis = sum(len(g.tis_sites) for g in genes)
        logger.info("Annotation complete: %d genes, %d TIS sites", len(genes), total_tis)
        return genes

    def _annotate_gene(self, gene: Gene) -> None:
        """Run all modules for a single gene.

        The canonical protein is annotated with ``gene_name`` as context but
        NOT ``canonical_protein`` — passing the canonical as its own
        comparison would make every massspec peptide "not unique to isoform",
        which is meaningless for canonical.  ``gene_name`` is still passed so
        clinical can look up variants.
        """
        # 1. ProteinModules on canonical protein (once per gene)
        for mod in self.protein_modules:
            name = mod.MODULE_NAME
            gene.canonical_annotations[name] = _call_annotate(
                mod,
                gene.canonical_protein,
                gene_name=gene.gene_name,
            )

        # 2-3. Per-TIS annotations. Each TIS's own canonical (per-Tid, the one its
        # differential region is cut from) is annotated too, once per distinct protein.
        by_protein = {gene.canonical_protein: gene.canonical_annotations}
        for site in gene.tis_sites:
            canonical = by_protein.get(site.canonical_protein)
            if canonical is None:
                canonical = {
                    mod.MODULE_NAME: _call_annotate(
                        mod, site.canonical_protein, gene_name=gene.gene_name
                    )
                    for mod in self.protein_modules
                }
                by_protein[site.canonical_protein] = canonical
            site.canonical_annotations.update(canonical)
            self._annotate_site(site)

        # 4. Gene-level modules
        for mod in self.gene_modules:
            name = mod.MODULE_NAME
            gene.gene_annotations[name] = mod.annotate_gene(gene)

    def _annotate_site(self, site: TranslationInitiationSite) -> None:
        """Run ProteinModules on isoform + SiteModules on a single TIS.

        Isoform annotation passes full context: ``canonical_protein`` (for
        massspec uniqueness) and ``gene_name`` (for clinical variant lookup).
        Modules that don't need these kwargs receive only ``protein``.
        """
        # ProteinModules on isoform protein
        for mod in self.protein_modules:
            name = mod.MODULE_NAME
            site.isoform_annotations[name] = _call_annotate(
                mod,
                site.isoform_protein,
                canonical_protein=site.canonical_protein,
                gene_name=site.gene_name,
                orf_type=site.orf_type,
                diff_region=site.diff_region,
            )

        # SiteModules — annotate the isoform start, and (when the module can)
        # the canonical start too, so canonical_<module>_* twins are emitted
        # symmetrically (e.g. conservation / initiation_context start-site).
        for mod in self.site_modules:
            name = mod.MODULE_NAME
            site.isoform_annotations[name] = mod.annotate_site(site)
            canonical_fn = getattr(mod, "annotate_canonical_site", None)
            if callable(canonical_fn):
                canonical_out = canonical_fn(site)
                if canonical_out is not None:
                    site.canonical_annotations[name] = canonical_out
