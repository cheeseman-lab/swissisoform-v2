"""The steps: which modules each runs, over what unit, and how compare puts them back.

Each step builds its modules with ``runner.build_pipeline`` (every other module
skipped), so a module is constructed exactly as in a single-process run.
Protein steps call their modules on each protein of a chunk; shard steps run
the pipeline over the shard's genes. ``compare_shard`` then replays every
stored result through an :class:`~swissisoform.pipeline.AnnotationPipeline` of
lookup modules in the original module order, runs the mass-spec module on the
campaign's PepQuery results, and hands the genes to ``runner.finish``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from swissisoform.hashing import protein_hash
from swissisoform.io.canonical import read_fasta
from swissisoform.pipeline import AnnotationPipeline, _call_annotate
from swissisoform.references import (
    ALL_GENE_MODULES,
    ALL_PROTEIN_MODULES,
    ALL_SITE_MODULES,
)
from swissisoform.workflow.catalog import Catalog
from swissisoform.workflow.results import Row, read_results, write_results

logger = logging.getLogger(__name__)

ALL_MODULES = set(ALL_PROTEIN_MODULES) | set(ALL_SITE_MODULES) | set(ALL_GENE_MODULES)

#: Steps run once per protein chunk: modules that read only the sequence.
PROTEIN_STEPS: dict[str, tuple[str, ...]] = {
    "biophysics": ("biophysics",),
    "motifs": ("motifs",),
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

_PRECOMPUTED = {
    "localization": "deeploc",
    "signalp": "signalp",
    "targetp": "targetp",
    "interproscan": "interproscan",
}

assert set(ALL_MODULES) == (
    {m for ms in PROTEIN_STEPS.values() for m in ms}
    | {m for ms in SHARD_STEPS.values() for m in ms}
    | set(COMPARE_MODULES)
), "every module belongs to exactly one step"


def _empty_preds() -> dict[str, dict]:
    return {"deeploc": {}, "pepquery": {}, "signalp": {}, "targetp": {}, "interproscan": {}}


def active_modules(step: str, skip: set[str]) -> list[str]:
    modules = PROTEIN_STEPS.get(step) or SHARD_STEPS.get(step)
    if modules is None:
        raise ValueError(f"unknown step {step!r}; steps: {sorted(PROTEIN_STEPS | SHARD_STEPS)}")
    return [m for m in modules if m not in skip]


def _protein_key(gene_name: str, module: Any, protein: str) -> str:
    """Key for a protein module's result: gene-qualified if it reads the gene name."""
    from swissisoform.pipeline import _annotate_param_names

    h = protein_hash(protein)
    return f"{gene_name}|{h}" if "gene_name" in _annotate_param_names(module.annotate) else h


def run_protein_step(step: str, catalog: Catalog, chunk: int) -> list[Row]:
    """Run a protein step's modules on every protein of one chunk."""
    from swissisoform.runner import build_pipeline, precompute_protein_tool

    names = active_modules(step, catalog.skip)
    if not names:
        return []
    proteins = read_fasta(catalog.root / "protein_chunks" / f"chunk_{chunk}.fa")
    preds = _empty_preds()
    for name in names:
        if name in _PRECOMPUTED:
            preds[_PRECOMPUTED[name]] = precompute_protein_tool(name, dict(proteins))
    pipeline = build_pipeline(
        catalog.config(), preds, ref=None, genes=[], skip=ALL_MODULES - set(names)
    )
    rows: list[Row] = []
    for h, seq in proteins.items():
        for mod in pipeline.protein_modules:
            rows.append((mod.MODULE_NAME, "protein", h, _call_annotate(mod, seq)))
    return rows


def run_shard_step(step: str, catalog: Catalog, shard: int) -> list[Row]:
    """Run a shard step's modules over one shard's genes, as the full pipeline does."""
    from swissisoform.runner import build_pipeline

    names = active_modules(step, catalog.skip)
    if not names:
        return []
    ref = catalog.load_reference()
    genes = catalog.assemble_shard(shard, ref)
    pipeline = build_pipeline(
        catalog.config(), _empty_preds(), ref, genes, skip=ALL_MODULES - set(names)
    )
    pipeline.run(genes)

    rows: list[Row] = []
    for gene in genes:
        for mod in pipeline.protein_modules:
            name = mod.MODULE_NAME
            key = _protein_key(gene.gene_name, mod, gene.canonical_protein)
            rows.append((name, "protein", key, gene.canonical_annotations[name]))
        for mod in pipeline.gene_modules:
            name = mod.MODULE_NAME
            rows.append((name, "gene", gene.gene_name, gene.gene_annotations[name]))
        for site in gene.tis_sites:
            for mod in pipeline.protein_modules:
                name = mod.MODULE_NAME
                key = _protein_key(site.gene_name, mod, site.isoform_protein)
                rows.append((name, "protein", key, site.isoform_annotations[name]))
            for mod in pipeline.site_modules:
                name = mod.MODULE_NAME
                rows.append((name, "site", site.tis_id, site.isoform_annotations[name]))
                if name in site.canonical_annotations:
                    rows.append(
                        (name, "site_canonical", site.tis_id, site.canonical_annotations[name])
                    )
    return rows


#: Steps that write layers (a store directory at ``--out``), not stage-1 results.
LAYER_STEPS = ("variants", "initiation", "conservationframe")

#: A step's results file inside its output directory (generef until it moves to the catalog).
RESULTS_IN_DIR = "results.parquet"


def frame_layers(module: Any, sites: list, out: Path, part: str) -> dict[str, dict]:
    """Score each site's frame and write the layers; returns the module's dicts by tis_id."""
    from swissisoform.layers import LayerStore
    from swissisoform.layers.frame import write_frame_layers

    results = {s.tis_id: module.annotate_site(s) for s in sites}
    write_frame_layers(
        module.species_log,
        LayerStore(out),
        part,
        site_status={t: r["summary"]["status"] for t, r in results.items()},
        hal_path=module.hal_path,
        depth_map=module.depth_map,
    )
    return results


def run_frame_step(catalog: Catalog, shard: int, out: Path) -> int:
    """Primate/mammalian frame integrity of the shard's ORFs, written as layers."""
    from swissisoform.conservation_frame.module import ConservationFrameModule

    Path(out).mkdir(parents=True, exist_ok=True)
    if "conservation_frame" in catalog.skip:
        return 0
    genes = catalog.assemble_shard(shard, catalog.load_reference())
    sites = [s for g in genes for s in g.tis_sites]
    module = ConservationFrameModule(catalog.config())
    return len(frame_layers(module, sites, out, f"shard_{shard}"))


def run_variants_step(catalog: Catalog, shard: int, out: Path) -> int:
    """Fetch and validate each gene's clinical variants and write them as a layer."""
    from swissisoform.clinical.module import ClinicalModule
    from swissisoform.layers import LayerStore
    from swissisoform.layers.variants import write_variants
    from swissisoform.runner import fetch_clinical, variant_validator

    if "clinical" in catalog.skip:
        Path(out).mkdir(parents=True, exist_ok=True)
        return 0
    ref = catalog.load_reference()
    genes = catalog.assemble_shard(shard, ref)
    cfg = catalog.config()
    module = ClinicalModule(cfg, validator=variant_validator(ref))
    fetch_clinical(module, genes)
    store = LayerStore(out)
    write_variants(module._variant_cache, store, f"shard_{shard}")
    am_db = cfg.clinical.alphamissense_db if cfg.clinical else None
    if am_db is not None and "varianteffect" not in catalog.skip:
        from swissisoform.clinical.alphamissense import AlphaMissenseLookup
        from swissisoform.layers.alphamissense import write_alphamissense
        from swissisoform.workflow.catalog import orf_frame

        write_alphamissense(orf_frame(genes), AlphaMissenseLookup(am_db), store, f"shard_{shard}")
    return sum(len(v) for v in module._variant_cache.values())


def run_initiation_step(catalog: Catalog, shard: int, out: Path) -> int:
    """Write the Kozak row of every start the shard's ORFs and baselines use."""
    import pysam

    from swissisoform.layers import LayerStore
    from swissisoform.layers.initiation import write_kozak

    Path(out).mkdir(parents=True, exist_ok=True)
    if "initiation_context" in catalog.skip:
        return 0
    orfs = catalog.orfs()
    orfs = orfs[orfs["gene_name"].isin(catalog.shard_genes(shard))]
    with pysam.FastaFile(catalog.meta["genome"]) as fasta:
        return write_kozak(orfs, fasta, LayerStore(out), f"shard_{shard}")


def run_conservation_step(catalog: Catalog, shard: int, out: Path) -> int:
    """Write per-base PhyloP and PhastCons over the bases the shard's ORFs touch."""
    from swissisoform.layers import LayerStore
    from swissisoform.layers.conservation import write_conservation
    from swissisoform.modules.conservation import ConservationModule

    Path(out).mkdir(parents=True, exist_ok=True)
    if "conservation" in catalog.skip:
        return 0
    mod = ConservationModule(catalog.config())
    if mod._phylop_bw is None or mod._phastcons_bw is None:
        logger.warning("conservation: BigWigs not configured; layer not written")
        return 0
    orfs = catalog.orfs()
    orfs = orfs[orfs["gene_name"].isin(catalog.shard_genes(shard))]
    return write_conservation(
        orfs, mod._phylop_bw, mod._phastcons_bw, LayerStore(out), f"shard_{shard}"
    )


def run_sse_step(catalog: Catalog, proteins: Path, out: Path) -> int:
    """Assign P-SEA secondary structure to every folded protein of a FASTA (a FOLD chunk)."""
    from swissisoform.layers import LayerStore
    from swissisoform.layers.sse import write_sse
    from swissisoform.structure.fold import DEFAULT_CACHE_DIR, load_cache
    from swissisoform.structure.module import DEFAULT_BACKEND

    Path(out).mkdir(parents=True, exist_ok=True)
    if "structure" in catalog.skip:
        return 0
    cfg = catalog.config()
    backend = cfg.structure.backend if cfg.structure else DEFAULT_BACKEND

    def cif_path(h: str) -> str | None:
        fold = load_cache(h, DEFAULT_CACHE_DIR, backend)
        return None if fold is None else (fold.get("cif_path") or "")

    hashes = read_fasta(proteins)
    return write_sse(hashes, cif_path, LayerStore(out), Path(proteins).stem)


def write_protein_layers(step: str, catalog: Catalog, chunk: int, out: Path) -> int:
    """Run a protein step on one chunk and write each module's results as layers."""
    from swissisoform.layers import LayerStore
    from swissisoform.layers.protein import LAYER_NAME, write_module_layers

    store = LayerStore(out)
    Path(out).mkdir(parents=True, exist_ok=True)
    by_module: dict[str, dict[str, dict]] = {}
    for module, _side, key, value in run_protein_step(step, catalog, chunk):
        by_module.setdefault(module, {})[key] = value
    seqs = read_fasta(catalog.root / "protein_chunks" / f"chunk_{chunk}.fa")
    for module, results in by_module.items():
        write_module_layers(
            LAYER_NAME.get(module, module), results, store, f"chunk_{chunk}", dict(seqs)
        )
    return sum(len(r) for r in by_module.values())


def run_step(step: str, catalog: Catalog, unit: int, out: Path) -> int:
    """Run one step over one unit (protein chunk or shard) and write its results."""
    if step == "conservation":
        n = run_conservation_step(catalog, unit, out)
        logger.info("step conservation shard %d: %d bases -> %s", unit, n, out)
        return n
    if step in PROTEIN_STEPS:
        n = write_protein_layers(step, catalog, unit, out)
        logger.info("step %s chunk %d: %d proteins -> %s", step, unit, n, out)
        return n
    if step in LAYER_STEPS:
        layer_step = {
            "initiation": run_initiation_step,
            "conservationframe": run_frame_step,
        }.get(step, run_variants_step)
        n = layer_step(catalog, unit, out)
        logger.info("step %s unit %d: %d layer rows -> %s", step, unit, n, out)
        return n
    if step in PROTEIN_STEPS:
        rows = run_protein_step(step, catalog, unit)
    else:
        rows = run_shard_step(step, catalog, unit)
    n = write_results(out, rows)
    logger.info("step %s unit %d: %d results -> %s", step, unit, n, out)
    return n


# ── Compare ──────────────────────────────────────────────────────────────


class _Missing(KeyError):
    pass


class _Lookup:
    def __init__(self, results: dict, name: str) -> None:
        self.MODULE_NAME = name
        self._results = results

    def _get(self, side: str, key: str) -> Any:
        try:
            return self._results[(self.MODULE_NAME, side, key)]
        except KeyError:
            raise _Missing(f"no {self.MODULE_NAME} result for {side} {key}") from None


class _LayerProtein:
    """A protein module read back from its layers (``layers.protein.ADAPTERS``)."""

    def __init__(self, name: str, store: Any) -> None:
        from swissisoform.layers.protein import ADAPTERS, LAYER_NAME

        self.MODULE_NAME = name
        self._adapter = ADAPTERS[LAYER_NAME.get(name, name)]
        self._store = store

    def annotate(self, protein: str) -> dict[str, Any]:
        return self._adapter.from_layers(self._store, protein_hash(protein), protein)


class _SiteLookup(_Lookup):
    def annotate_site(self, site: Any) -> dict[str, Any]:
        return self._get("site", site.tis_id)

    def annotate_canonical_site(self, site: Any) -> dict[str, Any] | None:
        # The pipeline stores a canonical twin only when the module returned one.
        return self._results.get((self.MODULE_NAME, "site_canonical", site.tis_id))


class _GeneLookup(_Lookup):
    def annotate_gene(self, gene: Any) -> dict[str, Any]:
        return self._get("gene", gene.gene_name)


def _shard_keys(genes: list) -> set[str]:
    keys: set[str] = set()
    for gene in genes:
        keys.add(gene.gene_name)
        proteins = [(gene.gene_name, gene.canonical_protein)]
        proteins += [(s.gene_name, s.isoform_protein) for s in gene.tis_sites]
        for gene_name, seq in proteins:
            h = protein_hash(seq)
            keys.update({h, f"{gene_name}|{h}"})
        keys.update(s.tis_id for s in gene.tis_sites)
    return keys


def _massspec_peptides(genes: list, pepquery: Path | None) -> dict:
    """The shard's ``validated_peptides``, read from the PSM layer at *pepquery*."""
    from swissisoform.evidence.d3_mass_spec import collect_unique_peptides
    from swissisoform.evidence.d3_mass_spec.massspec import _regroup_by_gene

    peptides_by_gene = collect_unique_peptides(genes)
    if not peptides_by_gene or pepquery is None:
        return {}
    from swissisoform.layers import LayerStore
    from swissisoform.layers.massspec import read_validated

    shard_peptides = sorted({p for peps in peptides_by_gene.values() for p in peps})
    validated = read_validated(LayerStore(pepquery), shard_peptides)
    peptide_to_genes: dict[str, set[str]] = {}
    for gene, peps in peptides_by_gene.items():
        for pep in peps:
            peptide_to_genes.setdefault(pep, set()).add(gene)
    return _regroup_by_gene(validated, peptide_to_genes)


def compare_shard(
    catalog: Catalog,
    shard: int,
    result_files: list[Path],
    out_dir: Path,
    pepquery_json: Path | None = None,
) -> Path:
    """Attach every step's results to the shard's genes, then compare, score, tag, write."""
    from swissisoform.compare.layered import COMPARE_SITE, LayerCompare, clinical_from_layers
    from swissisoform.evidence.d3_mass_spec import MassSpecModule
    from swissisoform.layers import LayerStore
    from swissisoform.layers.sources import gpu_sources
    from swissisoform.modules.generef import GeneRefModule
    from swissisoform.runner import finish, variant_validator, write_outputs

    skip = catalog.skip
    cfg = catalog.config()
    spec = catalog.spec(out_dir=out_dir)
    ref = catalog.load_reference()
    genes = catalog.assemble_shard(shard, ref)
    layer_dirs = [Path(f) for f in result_files if Path(f).is_dir()]
    result_paths = [Path(f) for f in result_files if not Path(f).is_dir()]
    result_paths += [d / RESULTS_IN_DIR for d in layer_dirs if (d / RESULTS_IN_DIR).exists()]
    results = read_results(result_paths, keys=_shard_keys(genes))
    store = LayerStore(catalog.root / "layers", extra_roots=layer_dirs, **gpu_sources())
    ctx = {}
    if not {"clinical", "variant_intersection"} <= skip:
        ctx["validator"] = variant_validator(ref)

    protein_mods: list[Any] = []
    for name in ALL_PROTEIN_MODULES:
        if name in skip:
            continue
        if name == "clinical":
            protein_mods.append(clinical_from_layers(store, cfg, genes, ctx["validator"]))
        elif name == "massspec":
            protein_mods.append(
                MassSpecModule(cfg, validated_peptides=_massspec_peptides(genes, pepquery_json))
            )
        else:
            protein_mods.append(_LayerProtein(name, store))
    site_mods = [
        LayerCompare(n, store, cfg, ctx) if n in COMPARE_SITE else _SiteLookup(results, n)
        for n in ALL_SITE_MODULES
        if n not in skip
    ]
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
    """``shard_meta.json``: which gene list this shard ran, checked by ``merge.py``."""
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
