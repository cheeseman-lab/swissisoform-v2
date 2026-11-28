"""Load a preset and assemble its genes, the way the runner does.

The export scripts each need a `Gene` list for a named preset before they can
render anything, and reproducing the runner's load path by hand is the part that
drifts: two scripts carried this verbatim, so a change to how a preset resolves
its cell lines or its isoform picks had to be made in both or the two exports
would describe different isoforms under the same preset name.
"""

from __future__ import annotations

from typing import Any

from swissisoform import runner
from swissisoform.assembly import assemble_genes
from swissisoform.io.starts import load_starts
from swissisoform.pipeline import UpstreamReference
from swissisoform.references import (
    ALL_CELL_LINES,
    GENOME,
    GTF,
    PRESETS,
    PROTEIN,
    STARTS_DIR,
)


def assemble_for_preset(preset_name: str) -> tuple[dict[str, Any], list]:
    """Reproduce the runner's load + assemble for *preset_name*.

    Returns:
        ``(spec, genes)`` — the preset's TOML dict and the assembled genes.
    """
    spec = PRESETS[preset_name]
    ref = UpstreamReference.load(gtf_path=GTF, genome_fasta=GENOME, protein_fasta=PROTEIN)
    if "isoforms" in spec:
        starts = load_starts(STARTS_DIR, lines=ALL_CELL_LINES).frame
        final, gene_names = runner.restrict_to_isoforms(
            starts, runner.load_isoform_picks(spec["isoforms"])
        )
    else:
        starts = load_starts(STARTS_DIR, lines=spec.get("cell_lines", ALL_CELL_LINES)).frame
        gene_names = spec["genes"]
        final = starts[starts["Symbol"].isin(gene_names)]
    genes = assemble_genes(
        final, gene_names=gene_names, genome_fasta=GENOME, exon_skeletons=ref.exon_skeletons
    )
    return spec, genes


__all__ = ["assemble_for_preset"]
