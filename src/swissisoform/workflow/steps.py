"""The steps: which modules each runs, over what unit, and how compare reads them back.

Every step writes layers (a store directory at ``--out``). Protein steps call
their modules on each protein of a chunk; shard steps write genome- or
site-keyed layers for the shard's ORFs. ``compare_shard`` builds each module's
dict from the layers (``compare.layered``), runs the mass-spec module on the
campaign's PepQuery results, attaches the catalog's generef, and hands the
genes to ``runner.finish``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from swissisoform.hashing import protein_hash
from swissisoform.io.canonical import read_fasta
from swissisoform.layers.protein import LAYER_NAME
from swissisoform.pipeline import AnnotationPipeline
from swissisoform.references import (
    ALL_GENE_MODULES,
    ALL_PROTEIN_MODULES,
    ALL_SITE_MODULES,
)
from swissisoform.workflow.catalog import Catalog

logger = logging.getLogger(__name__)

#: (module, side, key, value): one protein module's result for one protein.
Row = tuple[str, str, str, Any]

ALL_MODULES = set(ALL_PROTEIN_MODULES) | set(ALL_SITE_MODULES) | set(ALL_GENE_MODULES)

#: Steps run once per protein chunk: modules that read only the sequence.
PROTEIN_STEPS: dict[str, tuple[str, ...]] = {
    "biophysics": ("biophysics",),
    "motifs": ("motifs",),
    "stability": ("stability",),
    "localization": ("localization",),
    "signalp": ("signalp",),
    "targetp": ("targetp",),
    "domains": ("interproscan",),
}

#: Steps run once per gene shard. variant_intersection reads clinical's hits and
#: varianteffect reads variant_intersection's, so the three are one step.
SHARD_STEPS: dict[str, tuple[str, ...]] = {
    "variants": ("clinical",),
    "conservationframe": ("conservation_frame",),
    "initiation": ("initiation_context",),
}

#: Run inside compare. massspec reads the campaign's PepQuery results and needs
#: the isoform's canonical, ORF type and differential region; generef is the
#: catalog's gene table; the rest are computed from layers
#: (``compare.layered.COMPARE_SITE``).
COMPARE_MODULES = (
    "massspec",
    "generef",
    "plm_vep",
    "sae",
    "structure",
    "conservation",
    "core_identity",
    "variant_intersection",
    "varianteffect",
)

#: Step -> the layer modules it runs (``layers.registry.MODULES``), in order.
LAYER_MODULES: dict[str, tuple[str, ...]] = {
    "biophysics": ("biophysics",),
    "motifs": ("motifs",),
    "stability": ("stability",),
    "localization": ("localization",),
    "signalp": ("signalp",),
    "targetp": ("targetp",),
    "domains": ("domains",),
    "variants": ("variants", "alphamissense"),
    "conservationframe": ("conservationframe",),
    "initiation": ("initiation",),
    "conservation": ("conservation",),
}

assert set(ALL_MODULES) == (
    {m for ms in PROTEIN_STEPS.values() for m in ms}
    | {m for ms in SHARD_STEPS.values() for m in ms}
    | set(COMPARE_MODULES)
), "every module belongs to exactly one step"


def active_modules(step: str, skip: set[str]) -> list[str]:
    modules = PROTEIN_STEPS.get(step) or SHARD_STEPS.get(step)
    if modules is None:
        raise ValueError(f"unknown step {step!r}; steps: {sorted(PROTEIN_STEPS | SHARD_STEPS)}")
    return [m for m in modules if m not in skip]


def run_protein_step(step: str, catalog: Catalog, chunk: int) -> list[Row]:
    """Run a protein step's modules on every protein of one chunk."""
    from swissisoform.layers.registry import MODULES

    rows: list[Row] = []
    for name in active_modules(step, catalog.skip):
        results = MODULES[LAYER_NAME.get(name, name)].annotate(catalog, chunk)
        rows.extend((name, "protein", h, value) for h, value in results.items())
    return rows


def run_step(step: str, catalog: Catalog, unit: int, out: Path) -> int:
    """Run one step over one unit (protein chunk or shard) and write its layers to *out*."""
    from swissisoform.layers.registry import MODULES

    if step not in LAYER_MODULES:
        raise ValueError(f"unknown step {step!r}; steps: {sorted(LAYER_MODULES)}")
    n = sum(MODULES[name].run(catalog, unit, out) for name in LAYER_MODULES[step])
    logger.info("step %s unit %d: %d -> %s", step, unit, n, out)
    return n


# ── Compare ──────────────────────────────────────────────────────────────


def run_prot_annot_step(
    catalog: Catalog, chunk: int, layer_dirs: list[Path], massspec: Path | None, out: Path
) -> int:
    """``prot_annot`` for one protein chunk, from its module, SSE, mass-spec and GPU layers."""
    import pandas as pd

    from swissisoform.layers import LayerStore
    from swissisoform.layers.prot_annot import build_prot_annot
    from swissisoform.layers.sources import gpu_sources

    proteins = read_fasta(catalog.root / "protein_chunks" / f"chunk_{chunk}.fa")
    roots = [*layer_dirs, *([massspec] if massspec else [])]
    backend = catalog.config().structure.backend
    store = LayerStore(catalog.root / "layers", extra_roots=roots, **gpu_sources(backend=backend))
    orfs = catalog.orfs() if (catalog.root / "orfs.parquet").exists() else None
    inputs_path = catalog.root / "inputs.parquet"
    inputs = pd.read_parquet(inputs_path) if inputs_path.exists() else None  # FASTA catalog
    table = build_prot_annot(store, proteins, orfs, inputs)
    from swissisoform.io.atomic import atomic_write

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    atomic_write(Path(out), lambda tmp: table.to_parquet(tmp, index=False))
    return len(table)


class _ProtAnnotProtein:
    """A protein module read from ``prot_annot`` (its dict, as its layers gave it)."""

    def __init__(self, name: str, table: Any) -> None:
        self.MODULE_NAME = name
        self._table = table

    def annotate(self, protein: str) -> dict[str, Any]:
        return self._table.module(self.MODULE_NAME, protein_hash(protein))


class _LayerProtein:
    """A protein module read back from its layers (``layers.protein.ADAPTERS``)."""

    def __init__(self, name: str, store: Any) -> None:
        from swissisoform.layers.protein import ADAPTERS, LAYER_NAME

        self.MODULE_NAME = name
        self._adapter = ADAPTERS[LAYER_NAME.get(name, name)]
        self._store = store

    def annotate(self, protein: str) -> dict[str, Any]:
        return self._adapter.from_layers(self._store, protein_hash(protein), protein)


def _massspec_peptides(genes: list, massspec: Path | None) -> dict:
    """The shard's ``validated_peptides``, read from the PSM layer at *massspec*."""
    from swissisoform.evidence.d3_mass_spec import collect_unique_peptides
    from swissisoform.evidence.d3_mass_spec.massspec import _regroup_by_gene

    peptides_by_gene = collect_unique_peptides(genes)
    if not peptides_by_gene or massspec is None:
        return {}
    from swissisoform.layers import LayerStore
    from swissisoform.layers.massspec import read_validated, searched_any

    store = LayerStore(massspec)
    if not searched_any(store):  # nothing searched: not evaluated, not "no evidence"
        return {}
    shard_peptides = sorted({p for peps in peptides_by_gene.values() for p in peps})
    validated = read_validated(store, shard_peptides)
    peptide_to_genes: dict[str, set[str]] = {}
    for gene, peps in peptides_by_gene.items():
        for pep in peps:
            peptide_to_genes.setdefault(pep, set()).add(gene)
    return _regroup_by_gene(validated, peptide_to_genes)


def _massspec_digest(massspec: Path | None) -> Callable[[str], list[dict]]:
    """Each protein's tryptic digest from the ``massspec/peptides`` layer at *massspec*.

    Without a PepQuery stage (massspec searched nothing) the digest is computed inline.
    """
    from swissisoform.evidence.d3_mass_spec.massspec import tryptic_digest

    if massspec is None:
        return tryptic_digest
    from swissisoform.layers import LayerStore
    from swissisoform.layers.massspec import read_digest

    store = LayerStore(massspec)

    def digest(protein: str) -> list[dict]:
        got = read_digest(store, protein_hash(protein))
        if got is None:
            raise ValueError(f"no massspec/peptides digest for {protein_hash(protein)}")
        return got

    return digest


def _prot_annot_digest(table: Any) -> Callable[[str], list[dict]]:
    """Each protein's tryptic digest from ``prot_annot``."""

    def digest(protein: str) -> list[dict]:
        got = table.digest(protein_hash(protein))
        if got is None:
            raise ValueError(f"no mass-spec digest in prot_annot for {protein_hash(protein)}")
        return got

    return digest


def compare_shard(
    catalog: Catalog,
    shard: int,
    layer_dirs: list[Path],
    out_dir: Path,
    massspec: Path | None = None,
    prot_annot: list[Path] | None = None,
) -> Path:
    """Build the shard's modules from every step's layers, then compare, score, tag, write."""
    from swissisoform.compare.layered import LayerCompare, clinical_from_layers
    from swissisoform.compare.massspec import MassSpecCompare
    from swissisoform.layers import LayerStore
    from swissisoform.layers.sources import gpu_sources
    from swissisoform.modules.generef import GeneRefModule
    from swissisoform.runner import finish, variant_validator, write_outputs

    skip = catalog.skip
    cfg = catalog.config()
    spec = catalog.spec(out_dir=out_dir)
    ref = catalog.load_reference()
    genes = catalog.assemble_shard(shard, ref)
    store = LayerStore(
        catalog.root / "layers",
        extra_roots=layer_dirs,
        **gpu_sources(backend=cfg.structure.backend),
    )
    ctx = {}
    if not {"clinical", "variant_intersection"} <= skip:
        ctx["validator"] = variant_validator(ref)
        ctx["skeletons"] = ref.exon_skeletons
    table = None
    if prot_annot:
        from swissisoform.layers.prot_annot import ProtAnnot

        table = ProtAnnot(prot_annot)

    protein_mods: list[Any] = []
    for name in ALL_PROTEIN_MODULES:
        if name in skip:
            continue
        if name == "clinical":
            protein_mods.append(clinical_from_layers(store, cfg, genes, ctx["validator"]))
        elif name == "massspec":
            protein_mods.append(
                MassSpecCompare(
                    validated_peptides=_massspec_peptides(genes, massspec),
                    digest=_prot_annot_digest(table) if table else _massspec_digest(massspec),
                )
            )
        elif table is not None:
            protein_mods.append(_ProtAnnotProtein(name, table))
        else:
            protein_mods.append(_LayerProtein(name, store))
    site_mods = [LayerCompare(n, store, cfg, ctx) for n in ALL_SITE_MODULES if n not in skip]
    # The catalog holds generef only when its reference table existed, as
    # build_pipeline adds the module only then.
    generef = catalog.generef() if "generef" not in skip else None
    gene_mods = [GeneRefModule(cfg, gene_annotations=generef)] if generef is not None else []
    AnnotationPipeline(
        protein_modules=protein_mods, site_modules=site_mods, gene_modules=gene_mods
    ).run(genes)

    paired = finish(genes, cfg, spec)
    _write_shard_meta(catalog, shard, out_dir)
    return write_outputs(paired, genes, cfg, spec, catalog.meta["population"], out_dir)


def _write_shard_meta(catalog: Catalog, shard: int, out_dir: Path) -> None:
    """``shard_meta.json``: which gene list this shard ran, checked by ``collect.py``."""
    import hashlib
    from datetime import datetime, timezone

    from swissisoform.io.atomic import atomic_write

    shard_list = catalog.root / "shards" / f"shard_{shard}.txt"
    meta = {
        "campaign": catalog.meta["run_name"],
        "shard": shard,
        "shard_list_sha1": hashlib.sha1(shard_list.read_bytes(), usedforsecurity=False).hexdigest(),
        "n_genes": len(catalog.shard_genes(shard)),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(meta, indent=2) + "\n"
    atomic_write(out_dir / "shard_meta.json", lambda tmp: tmp.write_text(text))


__all__ = [
    "COMPARE_MODULES",
    "PROTEIN_STEPS",
    "SHARD_STEPS",
    "compare_shard",
    "run_step",
]
