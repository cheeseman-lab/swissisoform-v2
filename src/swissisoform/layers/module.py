"""The module contract of planned_refactor.md §3.3: what each module writes.

``LAYERS`` declares every layer of the store: its module, shape, the space its
keys live in, and what it holds. It is the schema a reader (compare, the site,
the MCP server) asks before it reads, and ``LayerStore.consolidate`` checks what
was written against it, so a layer cannot appear, change shape or change key
space without the declaration changing with it. A module takes no canonical
protein, differential region or ORF type: pairing an isoform with its baseline
is compare's job.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Shape = Literal["track", "feature", "variant", "pair", "scalar"]
KeySpace = Literal["protein", "genome", "site", "peptide", "run"]


@dataclass(frozen=True)
class LayerSpec:
    """One layer a module writes: its shape, key space, units and meaning."""

    module: str
    name: str
    shape: Shape
    key_space: KeySpace
    description: str
    columns: tuple[str, ...] = field(default_factory=tuple)  # track names, where fixed
    units: str | None = None
    stored: bool = True  # False: read in place from a GPU cache, never written to the store

    @property
    def id(self) -> str:
        """``<module>/<layer>``, the layer's name in ``layers.json``."""
        return f"{self.module}/{self.name}"


def _protein(module: str, name: str, shape: Shape, description: str, **kw) -> LayerSpec:
    return LayerSpec(module, name, shape, "protein", description, **kw)


LAYERS: tuple[LayerSpec, ...] = (
    # ── protein space: key = protein_hash, positions 0-based residues ─────────
    _protein("biophysics", "scalars", "scalar", "whole-protein properties (pI, GRAVY, ...)"),
    _protein(
        "biophysics",
        "residue",
        "track",
        "per-residue hydropathy, charge, disorder and windowed entropy",
        columns=("hydropathy", "charge", "disorder", "window_entropy"),
    ),
    _protein("biophysics", "regions", "feature", "low-complexity and homopolymer runs"),
    _protein("motifs", "hits", "feature", "regex motif matches"),
    _protein("motifs", "flags", "scalar", "RGG-cluster and RG-rich summary of the motif hits"),
    _protein("domains", "hits", "feature", "InterProScan matches, type = member database"),
    _protein("domains", "summary", "scalar", "InterProScan hit counts and run status"),
    _protein("localization", "scalars", "scalar", "DeepLoc class, signals and probabilities"),
    _protein("signalp", "scalars", "scalar", "SignalP prediction and probabilities"),
    _protein("signalp", "peptide", "feature", "the predicted signal peptide"),
    _protein("targetp", "scalars", "scalar", "TargetP prediction and probabilities"),
    _protein("targetp", "peptide", "feature", "the predicted targeting peptide"),
    _protein("sse", "elements", "feature", "P-SEA helices and strands of the folded structure"),
    _protein("massspec", "peptides", "feature", "tryptic digest with each peptide's evidence"),
    _protein("esmc", "logp_wt", "track", "ESM-C log P of the wild-type residue", stored=False),
    _protein("esmc", "aa_logprobs", "track", "ESM-C log P of each amino acid", stored=False),
    _protein("sae", "feature_idx", "track", "top-k SAE feature indices", stored=False),
    _protein("sae", "feature_val", "track", "top-k SAE feature activations", stored=False),
    _protein("fold", "plddt", "track", "per-residue pLDDT", stored=False),
    _protein("fold", "pae", "pair", "predicted aligned error", stored=False),
    _protein("fold", "scalars", "scalar", "fold metrics and file paths", stored=False),
    # ── genome space: key = chromosome, positions 0-based on the plus strand ──
    LayerSpec(
        "conservation",
        "bases",
        "track",
        "genome",
        "Zoonomia PhyloP and PhastCons over the catalog's ORF exons",
        columns=("phylop", "phastcons"),
    ),
    LayerSpec("initiation", "kozak", "feature", "genome", "Kozak window of every start in use"),
    LayerSpec(
        "variants", "alleles", "variant", "genome", "ClinVar, gnomAD and COSMIC variants per gene"
    ),
    LayerSpec("variants", "fetched", "scalar", "genome", "the genes whose variants were fetched"),
    LayerSpec(
        "alphamissense", "missense", "variant", "genome", "AlphaMissense scores over ORF exons"
    ),
    # ── site space: key = <tis_id>|<region>, positions = nt into the region ───
    LayerSpec("conservationframe", "species", "scalar", "site", "frame integrity per species"),
    LayerSpec("conservationframe", "events", "feature", "site", "frameshifts and premature stops"),
    # ── others ───────────────────────────────────────────────────────────────
    LayerSpec("conservationframe", "meta", "scalar", "run", "the HAL and species-tree depths"),
    LayerSpec("massspec", "psms", "scalar", "peptide", "confident PSMs per peptide"),
    LayerSpec(
        "massspec", "psms_by_dataset", "scalar", "peptide", "confident PSMs per peptide and dataset"
    ),
)

SPECS: dict[str, LayerSpec] = {spec.id: spec for spec in LAYERS}


def check_manifest(manifest: dict[str, dict]) -> list[str]:
    """What a store's manifest holds that ``LAYERS`` does not declare, as messages."""
    problems = []
    for name, entry in sorted(manifest.items()):
        spec = SPECS.get(name)
        if spec is None:
            problems.append(f"{name}: written but not declared")
            continue
        shape = "track" if entry["shape"] == "genome_track" else entry["shape"]
        if shape != spec.shape:
            problems.append(f"{name}: written as {shape}, declared {spec.shape}")
        if (entry["shape"] == "genome_track") != (
            spec.shape == "track" and spec.key_space == "genome"
        ):
            problems.append(f"{name}: track storage does not match key space {spec.key_space}")
    return problems


__all__ = ["LAYERS", "SPECS", "KeySpace", "LayerSpec", "Shape", "check_manifest"]
