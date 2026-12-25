"""Layer gates on real data: each layer reproduces what its module returns.

    python tests/regression/check_layers.py --catalog <dir> --out <dir> [--only] [checks...]

Always (unless ``--only``): GPU sources, conservation, compare-from-layers,
variants. Opt-in: ``--protein-modules`` (reruns them), ``--initiation``,
``--sse``, ``--conservation-units``, ``--frame`` (HAL), ``--alphamissense``,
``--searches`` / ``--validated`` (mass spec).

Prints one line per check and exits 1 on any mismatch.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from swissisoform.layers import LayerStore
from swissisoform.layers.protein import ADAPTERS, write_module_layers
from swissisoform.layers.sources import gpu_sources
from swissisoform.plm.embed import load_cache as load_plm
from swissisoform.plm.sae import load_sae_cache
from swissisoform.structure.fold import load_cache as load_fold


def same(a, b) -> bool:
    """Deep equality that counts NaN == NaN and compares arrays by value."""
    if isinstance(a, dict) and isinstance(b, dict):
        return list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list | tuple) and isinstance(b, list | tuple):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)
    return type(a) is type(b) and a == b


def read_fasta(path: Path) -> dict[str, str]:
    out, key = {}, None
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            key = line[1:].split()[0]
            out[key] = ""
        elif key:
            out[key] += line.strip()
    return out


def check_protein_modules(catalog: Path, out: Path) -> bool:
    """Each protein module's dict, written as layers and read back, is unchanged."""
    from swissisoform.workflow.catalog import Catalog
    from swissisoform.workflow.steps import PROTEIN_STEPS, run_protein_step

    cat = Catalog.open(catalog)
    seqs: dict[str, str] = {}
    for f in sorted((catalog / "protein_chunks").glob("*.fa")):
        seqs.update(read_fasta(f))
    rows = [
        r
        for step in PROTEIN_STEPS
        for i in range(cat.meta["n_protein_chunks"])
        for r in run_protein_step(step, cat, i)
    ]
    store = LayerStore(out)
    ok = True
    for module, adapter in ADAPTERS.items():
        today = {k: v for m, _side, k, v in rows if m == _result_module(module)}
        write_module_layers(module, today, store, "check", seqs)
        bad = [k for k, v in today.items() if not same(adapter.from_layers(store, k, seqs[k]), v)]
        print(f"{module}: {len(today) - len(bad)}/{len(today)} proteins identical")
        for k in bad[:3]:
            back = adapter.from_layers(store, k, seqs[k])
            print(f"  differs: {k}\n    today:  {today[k]}\n    layers: {back}")
        ok &= not bad and bool(today)
    return ok


def _result_module(module: str) -> str:
    return {"domains": "interproscan"}.get(module, module)


def check_gpu(catalog: Path) -> bool:
    seqs = read_fasta(catalog / "proteins.fa")
    store = LayerStore(Path("/nonexistent"), **gpu_sources())
    ok, n = True, {"esmc": 0, "sae": 0, "fold": 0, "pae": 0}
    for h, seq in seqs.items():
        L = len(seq.rstrip("*"))
        plm, sae, fold = load_plm(h), load_sae_cache(h), load_fold(h)
        if plm is not None:
            a = store.track("esmc", "logp_wt", h)
            b = store.track("esmc", "aa_logprobs", h)
            ok &= a.values.shape == (L, 1) and np.array_equal(a.column("logp_wt"), plm["llr"])
            ok &= b.values.shape == (L, 20) and np.array_equal(b.values, plm["aa_logprobs"])
            n["esmc"] += 1
        if sae is not None:
            ok &= np.array_equal(store.track("sae", "feature_idx", h).values, sae["idx"])
            ok &= store.track("sae", "feature_val", h).values.shape[0] == L
            n["sae"] += 1
        if fold is not None and fold["metrics"].get("status") == "ok":
            p = store.track("fold", "plddt", h)
            ok &= p.values.shape == (L, 1)
            ok &= store.scalars("fold", "scalars", h).get("ptm") == fold["metrics"].get("ptm")
            n["fold"] += 1
            pae = store.pair("fold", "pae", h)
            if pae is not None:
                ok &= pae.values.shape == (L, L)
                n["pae"] += 1
    print(f"gpu sources over {len(seqs)} proteins: {n}; {'all consistent' if ok else 'MISMATCH'}")
    return ok and n["esmc"] > 0 and n["fold"] > 0


def check_conservation(catalog: Path, out: Path) -> bool:
    """The module's exact BigWig means vs compare's, read from the per-base layer."""
    from swissisoform.compare.layered import compare_conservation
    from swissisoform.layers.conservation import write_conservation
    from swissisoform.modules.conservation import ConservationModule
    from swissisoform.workflow.catalog import Catalog, orf_frame

    cat = Catalog.open(catalog)
    ref = cat.load_reference()
    cfg = cat.config()
    mod = ConservationModule(cfg)
    if mod._phylop_bw is None or mod._phastcons_bw is None:
        print("conservation: BigWigs not configured")
        return False
    genes = [g for k in range(cat.meta["n_shards"]) for g in cat.assemble_shard(k, ref)]
    store = LayerStore(out)
    n_bases = write_conservation(orf_frame(genes), mod._phylop_bw, mod._phastcons_bw, store, "all")
    layered = compare_conservation(store, cfg, {})
    sites = [s for g in genes for s in g.tis_sites]
    bad = [
        s.tis_id
        for s in sites
        if not same(layered.annotate_site(s), mod.annotate_site(s))
        or not same(layered.annotate_canonical_site(s), mod.annotate_canonical_site(s))
    ]
    print(f"conservation: {n_bases} bases; {len(sites) - len(bad)}/{len(sites)} sites identical")
    for t in bad[:3]:
        print(f"  differs: {t}")
    return not bad and bool(sites)


def _layer_mean(store, module, layer, track, chrom, intervals) -> float | None:
    total_w, wsum = 0, 0.0
    for start, end in intervals:
        if end <= start:
            continue
        td = store.genome_track(module, layer, chrom, start, end)
        v = td.column(track) if td is not None else np.array([])
        if not np.isfinite(v).any():
            continue
        wsum += float(np.nanmean(v)) * (end - start)
        total_w += end - start
    return wsum / total_w if total_w else None


def _per_base_mean(bw, chrom: str, intervals) -> float | None:
    """``_mean_over_intervals`` with each interval's mean taken over per-base values."""
    total_w, wsum = 0, 0.0
    if chrom not in bw.chroms():
        chrom = chrom[3:] if chrom.startswith("chr") else f"chr{chrom}"
    for start, end in intervals:
        if end <= start or chrom not in bw.chroms():
            continue
        v = np.asarray(bw.values(chrom, start, min(end, bw.chroms()[chrom])), dtype=float)
        if not np.isfinite(v).any():
            continue
        wsum += float(np.nanmean(v)) * (end - start)
        total_w += end - start
    return wsum / total_w if total_w else None


def check_compare(catalog: Path) -> bool:
    """Each site module vs compare's layer-backed replacement, on every real site."""
    from swissisoform.compare.layered import COMPARE_SITE
    from swissisoform.modules.core_identity import CoreIdentityModule
    from swissisoform.modules.variant_intersection import VariantIntersectionModule
    from swissisoform.modules.varianteffect import VariantEffectModule
    from swissisoform.plm.module import PLMVEPModule
    from swissisoform.plm.sae_module import PIPELINE_KWARGS, SAEFeatureModule
    from swissisoform.runner import variant_validator
    from swissisoform.workflow.catalog import Catalog

    cat = Catalog.open(catalog)
    cfg = cat.config()
    ref = cat.load_reference()
    sites = [
        s
        for k in range(cat.meta["n_shards"])
        for g in cat.assemble_shard(k, ref)
        for s in g.tis_sites
    ]
    store = LayerStore(catalog / "layers", **gpu_sources())
    ctx = {"validator": variant_validator(ref)}
    # Without clinical hits on the sites these two run on empty input here;
    # check_variants runs them on real variants.
    modules = {
        "variant_intersection": VariantIntersectionModule(validator=ctx["validator"]),
        "varianteffect": VariantEffectModule(
            cfg, alphamissense_db=cfg.clinical.alphamissense_db if cfg.clinical else None
        ),
        "plm_vep": PLMVEPModule(cfg),
        "sae": SAEFeatureModule(cfg, **PIPELINE_KWARGS),
        "core_identity": CoreIdentityModule(cfg),
    }
    ok = True
    for name, factory in COMPARE_SITE.items():
        if name not in modules:
            continue  # layers in step dirs: --sse, --initiation, --frame, conservation check
        new, old = factory(store, cfg, ctx), modules[name]
        twin = hasattr(old, "annotate_canonical_site")
        bad = [
            s.tis_id
            for s in sites
            if not same(new.annotate_site(s), old.annotate_site(s))
            or (twin and not same(new.annotate_canonical_site(s), old.annotate_canonical_site(s)))
        ]
        print(f"compare {name}: {len(sites) - len(bad)}/{len(sites)} sites identical")
        for t in bad[:3]:
            print(f"  differs: {t}")
        ok &= not bad
    return ok


def check_variants(catalog: Path, out: Path) -> bool:
    """clinical + variant_intersection + varianteffect: run.py's path vs the layer path."""
    from swissisoform.clinical.module import ClinicalModule
    from swissisoform.compare.layered import LayerCompare, clinical_from_layers
    from swissisoform.layers.protein import empty_preds as _empty_preds
    from swissisoform.layers.variants import write_variants
    from swissisoform.pipeline import AnnotationPipeline
    from swissisoform.runner import build_pipeline, fetch_clinical, variant_validator
    from swissisoform.workflow.catalog import Catalog
    from swissisoform.workflow.steps import ALL_MODULES

    cat = Catalog.open(catalog)
    cfg, ref = cat.config(), cat.load_reference()
    names = {"clinical", "variant_intersection", "varianteffect"}
    n_sites = bad = 0
    for k in range(cat.meta["n_shards"]):
        today = cat.assemble_shard(k, ref)
        build_pipeline(cfg, _empty_preds(), ref, today, skip=ALL_MODULES - names).run(today)

        layered = cat.assemble_shard(k, ref)
        store = LayerStore(out / "variants_store", **gpu_sources())
        fetched = ClinicalModule(cfg, validator=variant_validator(ref))
        fetch_clinical(fetched, layered, ref.exon_skeletons)
        write_variants(fetched._variant_cache, store, f"shard_{k}")
        ctx = {"validator": variant_validator(ref), "skeletons": ref.exon_skeletons}
        AnnotationPipeline(
            protein_modules=[clinical_from_layers(store, cfg, layered, ctx["validator"])],
            site_modules=[
                LayerCompare(n, store, cfg, ctx) for n in ("variant_intersection", "varianteffect")
            ],
        ).run(layered)

        for a, b in zip(today, layered):
            if not same(a.canonical_annotations["clinical"], b.canonical_annotations["clinical"]):
                bad += 1
                print(f"  canonical clinical differs: {a.gene_name}")
            for sa, sb in zip(a.tis_sites, b.tis_sites):
                n_sites += 1
                for m in names:
                    if not same(sa.isoform_annotations[m], sb.isoform_annotations[m]):
                        bad += 1
                        print(f"  {m} differs: {sa.tis_id}")
    print(f"variants: {n_sites} sites x 3 modules + canonicals, {bad} differences")
    return bad == 0


def check_massspec(catalog: Path, out: Path, validated_json: Path) -> bool:
    """Mass spec from validated.json and inline digests vs from the psms + peptides layers."""
    import json

    from swissisoform.compare.massspec import MassSpecCompare
    from swissisoform.evidence.d3_mass_spec import collect_unique_peptides
    from swissisoform.evidence.d3_mass_spec.massspec import _regroup_by_gene
    from swissisoform.layers.massspec import write_peptides, write_psms
    from swissisoform.pipeline import AnnotationPipeline
    from swissisoform.workflow.catalog import Catalog
    from swissisoform.workflow.steps import _massspec_digest, _massspec_peptides

    validated = json.loads(validated_json.read_text())
    layer_dir = out / "pepquery"
    write_psms(validated, LayerStore(layer_dir), "collect")
    prots = pd.read_parquet(catalog / "proteins.parquet")
    proteins = dict(zip(prots["protein_hash"], prots["sequence"]))
    write_peptides(proteins, {}, LayerStore(layer_dir), "collect")
    cat = Catalog.open(catalog)
    ref = cat.load_reference()
    n = bad = 0
    for k in range(cat.meta["n_shards"]):
        old, new = cat.assemble_shard(k, ref), cat.assemble_shard(k, ref)
        p2g: dict[str, set[str]] = {}
        for gene, peps in collect_unique_peptides(old).items():
            for pep in peps:
                p2g.setdefault(pep, set()).add(gene)
        by_gene_old = _regroup_by_gene(validated, p2g)
        by_gene_new = _massspec_peptides(new, layer_dir)
        bad += not same(by_gene_old, by_gene_new)
        inline = MassSpecCompare(validated_peptides=by_gene_old)
        layered = MassSpecCompare(by_gene_new, digest=_massspec_digest(layer_dir))
        for genes, mod in ((old, inline), (new, layered)):
            AnnotationPipeline(protein_modules=[mod], site_modules=[]).run(genes)
        for a, b in zip(old, new):
            n += 1
            bad += not same(
                a.canonical_annotations["massspec"], b.canonical_annotations["massspec"]
            )
            for sa, sb in zip(a.tis_sites, b.tis_sites):
                n += 1
                for side in ("isoform_annotations", "canonical_annotations"):
                    bad += not same(getattr(sa, side)["massspec"], getattr(sb, side)["massspec"])
    print(f"massspec: {len(validated)} validated peptides; {n} proteins, {bad} differences")
    return bad == 0 and len(validated) > 0


def check_frame(catalog: Path, out: Path) -> bool:
    """conservationframe: the dict rebuilt from the layers equals the module's for every ORF."""
    from swissisoform.conservation_frame.module import ConservationFrameModule
    from swissisoform.layers.frame import FrameLayer, frame_layers
    from swissisoform.workflow.catalog import Catalog

    cat = Catalog.open(catalog)
    ref = cat.load_reference()
    bad = n = 0
    statuses: dict[str, int] = {}
    for k in range(cat.meta["n_shards"]):
        d = out / f"frame_shard_{k}"
        sites = [s for g in cat.assemble_shard(k, ref) for s in g.tis_sites]
        want = frame_layers(
            ConservationFrameModule(cat.config()), sites, LayerStore(d), f"shard_{k}"
        )
        layer = FrameLayer(LayerStore(d))
        for site in sites:
            n += 1
            st = want[site.tis_id]["summary"]["status"]
            statuses[st] = statuses.get(st, 0) + 1
            bad += not same(layer.annotate_site(site), want[site.tis_id])
    print(f"conservationframe: {n} ORFs {statuses}; rebuilt from layers, {bad} differences")
    return bad == 0 and statuses.get("ok", 0) > 0


def check_massspec_layers(catalog: Path, search_dirs: list[Path], out: Path) -> bool:
    """psms_by_dataset re-merged over datasets == psms; peptides cover every protein."""
    from swissisoform.layers.massspec import METRICS, read_validated
    from swissisoform.workflow import massspec

    d = out / "pepquery_collect"
    n_valid = massspec.collect(search_dirs, d, catalog=catalog)
    store = LayerStore(d)
    merged: dict[str, dict] = {}
    by_ds = store.rows("massspec", "psms_by_dataset")
    for r in by_ds.to_dict("records"):
        m = merged.setdefault(r["key"], {"hyperscore": None, "n_psms": 0, "pvalue": None})
        m["n_psms"] += int(r["n_psms"])
        for k, best in (("hyperscore", max), ("pvalue", min)):
            if r[k] is not None and not pd.isna(r[k]):
                m[k] = float(r[k]) if m[k] is None else best(m[k], float(r[k]))
    psms = read_validated(store)
    ok = merged == {
        p: {k: v[k] for k in ("hyperscore", "n_psms", "pvalue")} for p, v in psms.items()
    }
    pep = store.rows("massspec", "peptides")
    prots = pd.read_parquet(catalog / "proteins.parquet")
    n_prot = prots["protein_hash"].nunique()
    from swissisoform.evidence.d3_mass_spec.massspec import tryptic_digest
    from swissisoform.layers.massspec import read_digest

    bad_digest = [
        h
        for h, seq in zip(prots["protein_hash"], prots["sequence"])
        if read_digest(store, h) != tryptic_digest(seq)
    ]
    searched = set((catalog / "peptides.txt").read_text().split())
    flagged = {n for n, a in zip(pep["name"], pep["attrs"]) if a.get("searched")}
    seen = pep[pep["score"].notna()]["name"].nunique() if not pep.empty else 0
    print(
        f"massspec layers: {n_valid} validated peptides, {by_ds['dataset'].nunique()} datasets; "
        f"re-merged == psms: {ok}; peptides over {pep['key'].nunique()}/{n_prot} proteins, "
        f"{seen} with PSMs; metrics {METRICS}; digest != tryptic_digest for "
        f"{len(bad_digest)}; searched flags {len(flagged)} == catalog peptides in a digest "
        f"{len(searched & set(pep['name']))}"
    )
    return (
        ok
        and pep["key"].nunique() == n_prot
        and not bad_digest
        and flagged == searched & set(pep["name"])
    )


def check_alphamissense(catalog: Path, out: Path) -> bool:
    """The AlphaMissense layer answers every clinical variant's lookup as the table does."""
    from swissisoform.clinical.alphamissense import AlphaMissenseLookup
    from swissisoform.clinical.module import ClinicalModule
    from swissisoform.layers.alphamissense import lookup_from_layer, write_alphamissense
    from swissisoform.runner import fetch_clinical, variant_validator
    from swissisoform.workflow.catalog import Catalog, orf_frame

    cat = Catalog.open(catalog)
    cfg, ref = cat.config(), cat.load_reference()
    am = AlphaMissenseLookup(cfg.clinical.alphamissense_db)
    store = LayerStore(out / "alphamissense_store")
    n_rows = n = scored = bad = 0
    for k in range(cat.meta["n_shards"]):
        genes = cat.assemble_shard(k, ref)
        n_rows += write_alphamissense(orf_frame(genes), am, store, f"shard_{k}")
        clin = ClinicalModule(cfg, validator=variant_validator(ref))
        fetch_clinical(clin, genes, ref.exon_skeletons)
        for gene in genes:
            for site in gene.tis_sites:
                exons = (site.orf_exons or []) + (site.canonical_orf_exons or [])
                for h in clin._variant_cache.get(gene.gene_name, []):
                    pos = h.get("genomic_pos")
                    if not isinstance(pos, int) or not any(a <= pos - 1 < b for a, b in exons):
                        continue
                    args = (h.get("chrom", ""), pos, h.get("ref") or "", h.get("alt") or "")
                    want = am.lookup(*args, transcript_id=site.transcript_id)
                    got = lookup_from_layer(store, *args, transcript_id=site.transcript_id)
                    n += 1
                    scored += want is not None
                    bad += not same(want, got)
    print(
        f"alphamissense: {n_rows} layer rows; {n} variant lookups in ORF exons, "
        f"{scored} scored; {bad} differences"
    )
    return bad == 0 and scored > 0


def check_initiation(catalog: Path, out: Path) -> bool:
    """The Kozak layer gives each ORF's initiation_context and twin as the module does."""
    import pysam

    from swissisoform.compare.layered import compare_initiation_context
    from swissisoform.layers.initiation import write_kozak
    from swissisoform.modules.initiation_context import InitiationContextModule
    from swissisoform.workflow.catalog import Catalog, orf_frame

    cat = Catalog.open(catalog)
    cfg, ref = cat.config(), cat.load_reference()
    store = LayerStore(out / "initiation_store")
    module = InitiationContextModule(cfg)
    n_rows = n = twins = bad = 0
    with pysam.FastaFile(cat.meta["genome"]) as fasta:
        for k in range(cat.meta["n_shards"]):
            genes = cat.assemble_shard(k, ref)
            n_rows += write_kozak(orf_frame(genes), fasta, store, f"shard_{k}")
    impl = compare_initiation_context(LayerStore(out / "initiation_store"), cfg, {})
    for k in range(cat.meta["n_shards"]):
        for gene in cat.assemble_shard(k, ref):
            for site in gene.tis_sites:
                want_twin = module.annotate_canonical_site(site)
                n += 1
                twins += want_twin is not None
                bad += not same(impl.annotate_site(site), module.annotate_site(site))
                bad += not same(impl.annotate_canonical_site(site), want_twin)
    print(f"initiation: {n_rows} starts; {n} ORFs, {twins} with a baseline twin; {bad} differences")
    return bad == 0 and twins > 0


def check_sse(catalog: Path, out: Path) -> bool:
    """The SSE layer gives every ORF's structure dict exactly as P-SEA on the CIFs does."""
    from swissisoform.compare.layered import compare_structure, fold_from_layers
    from swissisoform.layers.registry import MODULES
    from swissisoform.layers.sources import gpu_sources
    from swissisoform.structure.module import StructureModule
    from swissisoform.workflow.catalog import Catalog

    cat = Catalog.open(catalog)
    cfg, ref = cat.config(), cat.load_reference()
    n_folded = MODULES["sse"].run(cat, catalog / "proteins.fa", out / "sse_store")
    store = LayerStore(out / "sse_store", **gpu_sources())
    layered = compare_structure(store, cfg, {})
    module = StructureModule(cfg, load_fold=lambda h: fold_from_layers(store, h))
    n = ok = bad = 0
    for k in range(cat.meta["n_shards"]):
        for gene in cat.assemble_shard(k, ref):
            for site in gene.tis_sites:
                got, want = layered.annotate_site(site), module.annotate_site(site)
                n += 1
                ok += want.get("sse_status") == "ok"
                bad += not same(got, want)
    n_proteins = len(cat.proteins())
    print(
        f"sse: {n_folded}/{n_proteins} proteins folded; {n} ORFs, {ok} with sse_status ok; "
        f"{bad} differences"
    )
    return bad == 0 and ok > 0


def check_conservation_units(catalog: Path, out: Path) -> bool:
    """Per-gene units read back as one layer: region means equal per-base BigWig means."""
    from swissisoform.layers.conservation import LAYER, MODULE, write_conservation
    from swissisoform.models import region_split
    from swissisoform.modules.conservation import ConservationModule
    from swissisoform.workflow.catalog import Catalog

    cat = Catalog.open(catalog)
    mod = ConservationModule(cat.config())
    bws = {"phylop": mod._phylop_bw, "phastcons": mod._phastcons_bw}
    orfs = cat.orfs()
    roots = []
    for i, (gene, rows) in enumerate(orfs.groupby("gene_name", sort=True)):
        roots.append(out / "conservation_units" / f"gene_{i}")
        write_conservation(rows, bws["phylop"], bws["phastcons"], LayerStore(roots[-1]), gene)
    store = LayerStore(roots[0], extra_roots=roots[1:])
    ref = cat.load_reference()
    genes = [g for k in range(cat.meta["n_shards"]) for g in cat.assemble_shard(k, ref)]
    n = same_ = 0
    for site in (s for g in genes for s in g.tis_sites if s.orf_exons):
        for intervals in region_split(site):
            for name, bw in bws.items():
                want = _per_base_mean(bw, site.chrom, intervals)
                got = _layer_mean(store, MODULE, LAYER, name, site.chrom, intervals)
                if want is None and got is None:
                    continue
                n += 1
                same_ += want == got
    print(f"conservation units: {len(roots)} per-gene units; {same_}/{n} region means equal")
    return n > 0 and same_ == n


def check_catalog_tables(catalog: Path) -> bool:
    """The catalog tables' sites and genes (what the genome steps read) equal the assembled ones."""
    from swissisoform.layers.conservation import catalog_regions
    from swissisoform.models import is_separate_orf, region_split
    from swissisoform.workflow.catalog import GENES_PARQUET, Catalog, gene_frame, orf_frame

    cat = Catalog.open(catalog)
    ref = cat.load_reference()
    fields = ("tis_id", "gene_name", "chrom", "strand", "position", "orf_type")
    n = bad = n_genes = bad_genes = 0
    for k in range(cat.meta["n_shards"]):
        genes = cat.assemble_shard(k, ref)
        want = [s for g in genes for s in g.tis_sites]
        got = cat.shard_sites(k)
        bad += len(got) != len(want)
        for a, b in zip(got, want):
            n += 1
            ok = all(getattr(a, f) == getattr(b, f) for f in fields)
            ok &= list(a.orf_exons) == [tuple(e) for e in b.orf_exons]
            ok &= list(a.canonical_orf_exons) == [tuple(e) for e in b.canonical_orf_exons]
            ok &= region_split(a) == region_split(b) and is_separate_orf(a) == is_separate_orf(b)
            bad += not ok
        bad += catalog_regions(cat.shard_orfs(k)) != catalog_regions(orf_frame(genes))
        table = gene_frame(genes, ref.exon_skeletons)
        if (cat.root / GENES_PARQUET).exists():
            bad_genes += not same(
                cat.shard_genes_table(k).to_dict("records"), table.to_dict("records")
            )
        n_genes += len(table)
    print(f"catalog tables: {n} ORFs, {bad} differences; {n_genes} genes, {bad_genes} bad shards")
    return n > 0 and bad == 0 and bad_genes == 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--validated", type=Path, help="a MASSSPEC_COLLECT validated.json")
    ap.add_argument("--frame", action="store_true", help="also rerun conservationframe (HAL)")
    ap.add_argument("--searches", type=Path, nargs="*", help="PepQuery search dirs to collect")
    ap.add_argument("--peptide-catalog", type=Path, help="a catalog with proteins.parquet")
    ap.add_argument("--alphamissense", action="store_true", help="check the AlphaMissense layer")
    ap.add_argument("--initiation", action="store_true", help="check the Kozak layer")
    ap.add_argument("--sse", action="store_true", help="check the SSE layer")
    ap.add_argument(
        "--conservation-units", action="store_true", help="check per-unit conservation layers"
    )
    ap.add_argument(
        "--catalog-tables", action="store_true", help="check the tables the genome steps read"
    )
    ap.add_argument("--only", action="store_true", help="skip the checks that always run")
    ap.add_argument(
        "--protein-modules", action="store_true", help="rerun the protein modules (slow)"
    )
    a = ap.parse_args()
    results = []
    if not a.only:
        results += [
            check_gpu(a.catalog),
            check_conservation(a.catalog, a.out),
            check_compare(a.catalog),
            check_variants(a.catalog, a.out),
        ]
    if a.protein_modules:
        results.append(check_protein_modules(a.catalog, a.out))
    if a.catalog_tables:
        results.append(check_catalog_tables(a.catalog))
    if a.initiation:
        results.append(check_initiation(a.catalog, a.out))
    if a.sse:
        results.append(check_sse(a.catalog, a.out))
    if a.conservation_units:
        results.append(check_conservation_units(a.catalog, a.out))
    if a.alphamissense:
        results.append(check_alphamissense(a.catalog, a.out))
    if a.searches:
        results.append(check_massspec_layers(a.peptide_catalog or a.catalog, a.searches, a.out))
    if a.frame:
        results.append(check_frame(a.catalog, a.out))
    if a.validated:
        results.append(check_massspec(a.catalog, a.out, a.validated))
    print("ALL MATCH" if all(results) else "MISMATCH")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
