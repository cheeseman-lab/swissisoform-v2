"""``swissiso``: run one workflow step (the commands Nextflow's processes call).

The catalog is written by ``scripts/run.py --catalog-out <dir>`` (same input
selection as a normal run).

    swissiso module run <step> --catalog <dir> --unit <k> --out <file.parquet>
    swissiso massspec search --peptides <chunk.txt> --dataset <name> --cpu N --out <dir>
    swissiso massspec collect --searches [<dir>...] --out <layer dir>
    swissiso prot-annot --catalog <dir> --chunk <i> --layers <dir>... [--massspec <dir>]
        --out <file>
    swissiso compare --catalog <dir> --shard <k> --layers <dir>... [--massspec <dir>]
        [--prot-annot <file>...] --out <dir>
    swissiso gpu link --proteins <chunk.fa> --out <root> [--kinds ...] [--missing <file.json>]
        [--cache <dir>]
    swissiso gpu merge --out <root> [--esmc <root>...] [--sae <root>...] [--fold <root>...]
    swissiso gpu persist --root <root> [--kinds ...] [--cache <dir>]
    swissiso steps [--unit protein|shard]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="swissiso", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    module = sub.add_parser("module", help="run one annotation step")
    module_sub = module.add_subparsers(dest="module_cmd", required=True)
    run = module_sub.add_parser("run", help="run a step over one protein chunk or shard")
    run.add_argument("step")
    run.add_argument("--catalog", type=Path, required=True)
    run.add_argument("--unit", type=int, required=True,
                     help="protein chunk index (protein steps) or shard index (shard steps)")
    run.add_argument("--out", type=Path, required=True)

    sse = sub.add_parser("sse", help="P-SEA secondary structure of one FOLD chunk's proteins")
    sse.add_argument("--catalog", type=Path, required=True)
    sse.add_argument("--proteins", type=Path, required=True, help="the chunk's FASTA")
    sse.add_argument("--out", type=Path, required=True)

    rigid = sub.add_parser("rigid", help="PAE rigid blocks of one FOLD chunk's proteins")
    rigid.add_argument("--catalog", type=Path, required=True)
    rigid.add_argument("--proteins", type=Path, required=True, help="the chunk's FASTA")
    rigid.add_argument("--out", type=Path, required=True)

    pq = sub.add_parser("massspec", help="mass spec (PepQuery) search and collect")
    pq_sub = pq.add_subparsers(dest="massspec_cmd", required=True)
    search = pq_sub.add_parser("search")
    search.add_argument("--peptides", type=Path, required=True)
    search.add_argument("--dataset", required=True)
    search.add_argument("--cpu", type=int, default=None)
    search.add_argument("--out", type=Path, required=True)
    coll = pq_sub.add_parser("collect")
    coll.add_argument("--searches", type=Path, nargs="*", default=[],
                      help="every search directory (none: nothing was searched)")
    coll.add_argument("--catalog", type=Path, default=None, help="also write per-protein peptides")
    coll.add_argument("--out", type=Path, required=True)

    pa = sub.add_parser("prot-annot", help="one protein chunk's prot_annot from its layers")
    pa.add_argument("--catalog", type=Path, required=True)
    pa.add_argument("--chunk", type=int, required=True)
    pa.add_argument("--layers", type=Path, nargs="*", default=[],
                    help="the chunk's protein-step directories and every SSE directory")
    pa.add_argument("--massspec", type=Path, default=None)
    pa.add_argument("--out", type=Path, required=True)

    cmp_ = sub.add_parser("compare", help="read a shard's layers; compare, score, write")
    cmp_.add_argument("--catalog", type=Path, required=True)
    cmp_.add_argument("--shard", type=int, required=True)
    cmp_.add_argument("--layers", type=Path, nargs="+", required=True,
                      help="every step's output directory for this shard")
    cmp_.add_argument("--massspec", type=Path, default=None)
    cmp_.add_argument("--prot-annot", type=Path, nargs="*", default=None,
                      help="every protein chunk's prot_annot (protein modules read from it)")
    cmp_.add_argument("--out", type=Path, required=True)

    layers = sub.add_parser("layers", help="the campaign's layer store")
    layers_sub = layers.add_subparsers(dest="layers_cmd", required=True)
    cons = layers_sub.add_parser("consolidate", help="write every unit's layers as one store")
    cons.add_argument("--roots", type=Path, nargs="+", required=True,
                      help="every step's output directory")
    cons.add_argument("--out", type=Path, required=True)

    gpu = sub.add_parser("gpu", help="the GPU results as directories (workflow/gpu.py)")
    gpu_sub = gpu.add_subparsers(dest="gpu_cmd", required=True)
    kinds = ["esmc", "sae", "fold"]
    link = gpu_sub.add_parser("link", help="link a chunk's entries from the shared cache")
    link.add_argument("--proteins", type=Path, required=True, help="the chunk's FASTA")
    link.add_argument("--out", type=Path, required=True)
    link.add_argument("--kinds", nargs="+", choices=kinds, default=kinds)
    link.add_argument("--missing", type=Path, default=None,
                      help="write {kind: proteins its GPU step would compute} here")
    link.add_argument("--model-size", default=None, help="the ESMC / SAE step's (default 6b)")
    link.add_argument("--backend", default=None, help="the FOLD step's (default ef2-fast)")
    link.add_argument("--cache", type=Path, default=None,
                      help="the shared cache (default data/cache)")
    mrg = gpu_sub.add_parser("merge", help="one root from several, later roots winning")
    mrg.add_argument("--out", type=Path, required=True)
    for kind in kinds:
        mrg.add_argument(f"--{kind}", type=Path, nargs="*", default=[])
    per = gpu_sub.add_parser("persist", help="put a root's computed entries into the shared cache")
    per.add_argument("--root", type=Path, required=True)
    per.add_argument("--kinds", nargs="+", choices=kinds, default=kinds)
    per.add_argument("--cache", type=Path, default=None,
                     help="the shared cache (default data/cache)")
    steps = sub.add_parser("steps", help="list step names")
    steps.add_argument("--unit", choices=["protein", "shard"], default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    """Entry point of the ``swissiso`` console script."""
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _parser().parse_args(argv)

    if args.cmd == "steps":
        from swissisoform.workflow.steps import PROTEIN_STEPS, SHARD_STEPS

        names = {"protein": PROTEIN_STEPS, "shard": SHARD_STEPS}.get(args.unit)
        for name in names or (PROTEIN_STEPS | SHARD_STEPS):
            print(name)
        return 0

    if args.cmd == "layers":
        from swissisoform.layers import LayerStore
        store = LayerStore(args.roots[0], extra_roots=args.roots[1:])
        manifest = store.consolidate(args.out, strict=True)
        logging.getLogger(__name__).info("layers: %d roots -> %d layers in %s",
                                         len(args.roots), len(manifest), args.out)
        return 0
    if args.cmd == "gpu":
        from swissisoform.workflow import gpu

        log = logging.getLogger(__name__)
        cache = {"cache": args.cache} if getattr(args, "cache", None) else {}
        if args.gpu_cmd == "link":
            from swissisoform.io.canonical import read_fasta

            proteins = read_fasta(args.proteins)
            args.out.mkdir(parents=True, exist_ok=True)
            n = gpu.link_cached(proteins, args.out, kinds=tuple(args.kinds), **cache)
            log.info("gpu link %s: %d cached entries -> %s", args.proteins.name, n, args.out)
            if args.missing:
                opts = {"model_size": args.model_size, "backend": args.backend}
                counts = gpu.count_missing(
                    proteins, args.out, **{k: v for k, v in opts.items() if v}
                )
                gpu.write_missing(counts, args.missing)
                log.info("gpu link %s: to compute %s", args.proteins.name, counts)
        elif args.gpu_cmd == "merge":
            args.out.mkdir(parents=True, exist_ok=True)
            roots = {k: getattr(args, k) for k in ("esmc", "sae", "fold")}
            n = gpu.merge(args.out, roots)
            log.info("gpu merge: %d entries -> %s", n, args.out)
        else:
            gpu.persist(args.root, kinds=tuple(args.kinds), **cache)
        return 0

    if args.cmd == "module":
        from swissisoform.workflow.catalog import Catalog
        from swissisoform.workflow.steps import run_step

        run_step(args.step, Catalog.open(args.catalog), args.unit, args.out)
        return 0

    if args.cmd == "sse":
        from swissisoform.layers.registry import MODULES
        from swissisoform.workflow.catalog import Catalog

        n = MODULES["sse"].run(Catalog.open(args.catalog), args.proteins, args.out)
        logging.getLogger(__name__).info("sse %s: %d folded proteins", args.proteins.name, n)
        return 0

    if args.cmd == "rigid":
        from swissisoform.layers.registry import MODULES
        from swissisoform.workflow.catalog import Catalog

        n = MODULES["rigid"].run(Catalog.open(args.catalog), args.proteins, args.out)
        logging.getLogger(__name__).info("rigid %s: %d folded proteins", args.proteins.name, n)
        return 0

    if args.cmd == "massspec":
        from swissisoform.workflow import massspec

        if args.massspec_cmd == "search":
            massspec.search(args.peptides, args.dataset, args.out, cpu=args.cpu)
        else:
            massspec.collect(args.searches, args.out, catalog=args.catalog)
        return 0

    if args.cmd == "compare":
        from swissisoform.workflow.catalog import Catalog
        from swissisoform.workflow.steps import compare_shard

        compare_shard(Catalog.open(args.catalog), args.shard, args.layers, args.out,
                      massspec=args.massspec, prot_annot=args.prot_annot)
        return 0

    if args.cmd == "prot-annot":
        from swissisoform.workflow.catalog import Catalog
        from swissisoform.workflow.steps import run_prot_annot_step

        n = run_prot_annot_step(Catalog.open(args.catalog), args.chunk, args.layers,
                                args.massspec, args.out)
        logging.getLogger(__name__).info("prot-annot chunk %d: %d proteins", args.chunk, n)
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
