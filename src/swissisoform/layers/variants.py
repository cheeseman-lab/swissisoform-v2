"""Clinical variants (ClinVar, gnomAD, COSMIC) as a genome-keyed Variant layer.

Variants are fetched per gene and validated against the gene's canonical
transcript (``ClinicalModule.fetch_variants``); the layer holds exactly those
records, before any ORF touches them, keyed by chromosome like every other
genome layer. ``pos`` is 0-based; ``gene`` is the gene the record was fetched
and validated for; ``attrs`` keeps the whole record in its original key order
(with its 1-based ``genomic_pos``), so compare rebuilds the module's cache
identical and every later step (isoform-frame revalidation, region tags, ΔLLR)
runs on the same input as ``run.py``.

``fetched`` lists the genes that were fetched, one row each, so a gene with no
variants is told apart from one never fetched.
"""

from __future__ import annotations

import pandas as pd

from swissisoform.layers.module import LayerModule, LayerSpec
from swissisoform.layers.shapes import NO_DATA, OK
from swissisoform.layers.store import LayerStore

MODULE = "variants"
LAYER = "alleles"
FETCHED = "fetched"
NO_LOCUS = "no_locus"  # key of a fetched gene with neither a locus nor a variant
COLUMNS = ["key", "pos", "ref", "alt", "source", "variant_id", "gene", "attrs"]


def write_variants(
    by_gene: dict[str, list[dict]],
    store: LayerStore,
    part: str,
    chroms: dict[str, str] | None = None,
) -> None:
    """``{gene: fetched variant records}`` for one unit; *chroms* places the empty genes."""
    chroms = chroms or {}
    rows = [
        {
            "key": h["chrom"],
            "pos": h["genomic_pos"] - 1,
            "ref": h.get("ref"),
            "alt": h.get("alt"),
            "source": h.get("source"),
            "variant_id": h.get("variant_id"),
            "gene": gene,
            "attrs": h,
        }
        for gene, hits in by_gene.items()
        for h in hits
    ]
    fetched = [
        {
            "key": hits[0]["chrom"] if hits else chroms.get(gene) or NO_LOCUS,
            "gene": gene,
            "n_variants": len(hits),
        }
        for gene, hits in by_gene.items()
    ]
    store.write_rows(MODULE, LAYER, part, pd.DataFrame(rows, columns=COLUMNS))
    store.write_rows(
        MODULE, FETCHED, part, pd.DataFrame(fetched, columns=["key", "gene", "n_variants"])
    )
    with_data = {r["key"] for r in rows}
    store.write_status(
        MODULE,
        part,
        [
            (c, LAYER, OK if c in with_data else NO_DATA)
            for c in sorted({f["key"] for f in fetched})
        ],
    )


def read_variants(store: LayerStore, genes: list[str]) -> dict[str, list[dict]]:
    """The records per gene, in fetch order; genes never fetched are absent."""
    fetched = store.rows(MODULE, FETCHED, where={"gene": genes})
    out: dict[str, list[dict]] = {g: [] for g in genes if g in set(fetched.get("gene", []))}
    if not out:
        return out
    df = store.rows(MODULE, LAYER, set(fetched["key"]), where={"gene": list(out)})
    for gene, attrs in zip(df["gene"], df["attrs"]) if not df.empty else []:
        out[gene].append(attrs)
    return out


class Variants(LayerModule):
    """Each gene's clinical variants, fetched and validated against its canonical transcript."""

    MODULE_NAME = MODULE
    UNIT = "shard"
    REQUIRES = ("clinical",)
    LAYERS = (
        LayerSpec(
            MODULE, LAYER, "variant", "genome", "ClinVar, gnomAD and COSMIC variants per gene"
        ),
        LayerSpec(MODULE, FETCHED, "scalar", "genome", "the genes whose variants were fetched"),
    )

    def write_layers(self, catalog, unit: int, store: LayerStore, part: str) -> int:
        """Fetch the shard's genes and write their records; returns the record count."""
        from swissisoform.clinical.module import ClinicalModule
        from swissisoform.runner import fetch_gene_clinical, variant_validator

        module = ClinicalModule(catalog.config(), validator=variant_validator(catalog.load_cds()))
        chroms = {}
        for g in catalog.shard_genes_table(unit).itertuples(index=False):
            locus = None
            if not pd.isna(g.locus_chrom):  # a gene without exons has no locus
                locus = (g.locus_chrom, int(g.locus_start), int(g.locus_end))
                chroms[g.gene_name] = g.locus_chrom
            fetch_gene_clinical(module, g.gene_name, g.canonical_transcript_id, locus)
        write_variants(module._variant_cache, store, part, chroms)
        return sum(len(v) for v in module._variant_cache.values())


__all__ = ["FETCHED", "LAYER", "MODULE", "NO_LOCUS", "Variants", "read_variants", "write_variants"]
