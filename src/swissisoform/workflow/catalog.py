"""The catalog: everything a step needs, written once by ``scripts/run.py --catalog-out``.

Layout of ``<dir>/``:

* ``catalog.json``: the run spec (lines, min_cell_lines, skip, run name, tag
  registry, reference paths), the start-list provenance, the shard list and
  counts;
* ``starts.parquet``: the start frame the genes were assembled from, already
  restricted to the run's genes or isoforms;
* ``shards/shard_<k>.txt``: gene symbols, in assembly order, and
  ``split_manifest.txt`` (campaign, n_shards), which ``collect.py`` reads;
* ``proteins.fa``: every protein (gene and site canonicals, isoforms), deduplicated
  by ``protein_hash``, for the GPU steps;
* ``protein_chunks/chunk_<i>.fa``: the proteins the protein modules annotate
  (gene canonicals and isoforms), headers ``>protein_hash``;
* ``peptides.txt`` + ``peptide_chunks/chunk_<i>.txt``: the isoform-unique peptides
  PepQuery searches;
* ``orfs.parquet``: one row per ORF (``ORF_COLUMNS``) with its protein, its
  baseline's protein and their coordinates, the pairing compare reads;
* ``proteins.parquet``: one row per ``protein_hash`` (sequence, length);
* ``genes.parquet``: one row per gene (``GENE_COLUMNS``): its canonical transcript
  and the locus its ORFs span.

The genome-keyed steps read ``orfs.parquet``, ``proteins.parquet`` and
``genes.parquet`` alone (``shard_sites``, ``shard_genes_table``): any source that
writes those three tables feeds them. Compare re-assembles its shard from
``starts.parquet``: assembly is per gene and deterministic, so a shard's genes are
the same objects the full run builds.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from swissisoform.assembly import assemble_genes
from swissisoform.evidence.d3_mass_spec import collect_unique_peptides
from swissisoform.hashing import protein_hash
from swissisoform.io.atomic import atomic_write
from swissisoform.pipeline import UpstreamReference
from swissisoform.references import build_config

logger = logging.getLogger(__name__)

CATALOG_JSON = "catalog.json"
GENEREF_PARQUET = "generef.parquet"
GENES_PARQUET = "genes.parquet"
STARTS_PARQUET = "starts.parquet"

DEFAULT_SHARD_SIZE = 100
DEFAULT_PROTEIN_CHUNK_SIZE = 1500
# Best of 25/50/100/250 in the 2026-12-03 benchmark: fastest wall time, identical PSMs,
# no extra CPU. Keep in step with params.peptide_chunk in workflow/main.nf.
DEFAULT_PEPTIDE_CHUNK_SIZE = 25


def _chunks(items: list, size: int) -> list[list]:
    return [items[i : i + size] for i in range(0, len(items), size)] or [[]]


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, lambda tmp: tmp.write_text(text))


def annotated_proteins(genes: list) -> dict[str, str]:
    """``{protein_hash: sequence}`` for every protein a protein module is called on.

    The pipeline calls protein modules on each gene canonical, each isoform and
    each isoform's own (per-transcript) canonical (``pipeline.AnnotationPipeline``),
    with the sequence exactly as assembled.
    Results are stored by hash, so the sequence must equal its own normalised
    form, or two spellings of one protein could carry different results.
    """
    out: dict[str, str] = {}
    for gene in genes:
        seqs = [gene.canonical_protein] + [
            p for s in gene.tis_sites for p in (s.isoform_protein, s.canonical_protein)
        ]
        for seq in seqs:
            if not seq:
                continue
            if seq != seq.rstrip("*").upper():
                raise ValueError(f"protein for {gene.gene_name} is not normalised: {seq[:20]}…")
            out.setdefault(protein_hash(seq), seq)
    return out


ORF_COLUMNS = (
    "tis_id",
    "gene_name",
    "gene_id",
    "transcript_id",
    "chrom",
    "strand",
    "position",
    "start_codon",
    "orf_type",
    "aa_len",
    "protein_hash",  # the ORF's protein
    "baseline_hash",  # its transcript's canonical (None without one)
    "gene_canonical_hash",
    "gene_canonical_transcript_id",
    "orf_exons",
    "canonical_orf_exons",
    "diff_isoform_start",
    "diff_isoform_end",
    "diff_canonical_start",
    "diff_canonical_end",
    "diff_confidence",
    "kozak_context",
    "canonical_kozak_context",
    "canonical_start_codon",
)


GENE_COLUMNS = (
    "gene_name",
    "gene_id",
    "canonical_transcript_id",
    "locus_chrom",  # the span of the gene's ORFs and their 5'UTRs (None without exons)
    "locus_start",
    "locus_end",
)


def gene_frame(genes: list, skeletons: dict | None = None) -> pd.DataFrame:
    """``genes.parquet``: one row per gene, in assembly order."""
    from swissisoform.runner import _gene_locus

    rows = []
    for gene in genes:
        chrom, start, end = _gene_locus(gene, skeletons) or (None, None, None)
        rows.append(
            {
                "gene_name": gene.gene_name,
                "gene_id": gene.gene_id,
                "canonical_transcript_id": gene.canonical_transcript_id,
                "locus_chrom": chrom,
                "locus_start": start,
                "locus_end": end,
            }
        )
    return pd.DataFrame(rows, columns=list(GENE_COLUMNS)).astype(
        {"locus_start": "Int64", "locus_end": "Int64"}
    )


def _exons(v: Any) -> list[tuple[int, int]]:
    return [] if v is None else [(int(a), int(b)) for a, b in v]


def _int(v: Any) -> int | None:
    return None if v is None or pd.isna(v) else int(v)


def site_from_orf(row: Any, sequences: dict[str, str]) -> Any:
    """The ORF's site, from its ``orfs.parquet`` row and the catalog's sequences.

    It carries what the row holds: identity, the ORF and its baseline (proteins,
    exons, start context) and the differential region's bounds. Expression,
    p-values and the differential region's sequence are not in the catalog.
    """
    from swissisoform.models import DifferentialRegion, ORFType, TranslationInitiationSite

    bounds = {
        f: _int(getattr(row, f"diff_{f}"))
        for f in ("isoform_start", "isoform_end", "canonical_start", "canonical_end")
    }
    diff = None
    if any(v is not None for v in bounds.values()):
        diff = DifferentialRegion(**bounds, confidence=row.diff_confidence)
    return TranslationInitiationSite(
        tis_id=row.tis_id,
        gene_name=row.gene_name,
        transcript_id=row.transcript_id,
        chrom=row.chrom,
        position=int(row.position),
        strand=row.strand,
        start_codon=row.start_codon,
        orf_type=ORFType(row.orf_type),
        gene_id=row.gene_id,
        aa_len=int(row.aa_len),
        isoform_protein=sequences.get(row.protein_hash, ""),
        canonical_protein=sequences.get(row.baseline_hash, ""),
        diff_region=diff,
        kozak_context=row.kozak_context,
        canonical_kozak_context=row.canonical_kozak_context,
        canonical_start_codon=row.canonical_start_codon,
        orf_exons=_exons(row.orf_exons),
        canonical_orf_exons=_exons(row.canonical_orf_exons),
    )


def _hash_or_none(seq: str) -> str | None:
    return protein_hash(seq) if seq else None


def orf_frame(genes: list) -> pd.DataFrame:
    """``orfs.parquet``: one row per ORF, in assembly order."""
    rows = []
    for gene in genes:
        for s in gene.tis_sites:
            d = s.diff_region
            rows.append(
                {
                    "tis_id": s.tis_id,
                    "gene_name": gene.gene_name,
                    "gene_id": gene.gene_id,
                    "transcript_id": s.transcript_id,
                    "chrom": s.chrom,
                    "strand": s.strand,
                    "position": s.position,
                    "start_codon": s.start_codon,
                    "orf_type": s.orf_type.value,
                    "aa_len": s.aa_len,
                    "protein_hash": _hash_or_none(s.isoform_protein),
                    "baseline_hash": _hash_or_none(s.canonical_protein),
                    "gene_canonical_hash": _hash_or_none(gene.canonical_protein),
                    "gene_canonical_transcript_id": gene.canonical_transcript_id,
                    "orf_exons": [list(e) for e in s.orf_exons],
                    "canonical_orf_exons": [list(e) for e in s.canonical_orf_exons],
                    "diff_isoform_start": d.isoform_start if d else None,
                    "diff_isoform_end": d.isoform_end if d else None,
                    "diff_canonical_start": d.canonical_start if d else None,
                    "diff_canonical_end": d.canonical_end if d else None,
                    "diff_confidence": d.confidence if d else None,
                    "kozak_context": s.kozak_context,
                    "canonical_kozak_context": s.canonical_kozak_context,
                    "canonical_start_codon": s.canonical_start_codon,
                }
            )
    return pd.DataFrame(rows, columns=list(ORF_COLUMNS))


def generef_frame(genes: list) -> pd.DataFrame | None:
    """``generef.parquet``: each gene's reference annotation (JSON), None without the table.

    Gene-level context, not a module: compare attaches it as ``generef_*``.
    """
    from swissisoform.config import PipelineConfig
    from swissisoform.modules.generef import GeneRefModule
    from swissisoform.runner import _load_generef

    table = _load_generef()
    if not table:
        return None
    mod = GeneRefModule(PipelineConfig(), gene_annotations=table)
    rows = [
        {"gene_name": g.gene_name, "generef": json.dumps(mod.annotate_by_gene(g.gene_name))}
        for g in genes
    ]
    return pd.DataFrame(rows, columns=["gene_name", "generef"])


def protein_frame(genes: list) -> pd.DataFrame:
    """``proteins.parquet``: every gene canonical, site canonical and isoform, by hash."""
    seqs: dict[str, str] = {}
    for gene in genes:
        for seq in [gene.canonical_protein] + [
            p for s in gene.tis_sites for p in (s.canonical_protein, s.isoform_protein)
        ]:
            if seq:
                seqs.setdefault(protein_hash(seq), seq.rstrip("*").upper())
    return pd.DataFrame(
        [{"protein_hash": h, "sequence": q, "length": len(q)} for h, q in sorted(seqs.items())],
        columns=["protein_hash", "sequence", "length"],
    )


def write_catalog(
    out: Path,
    prepared: Any,
    spec: Any,
    *,
    shard_size: int = DEFAULT_SHARD_SIZE,
    protein_chunk_size: int = DEFAULT_PROTEIN_CHUNK_SIZE,
    peptide_chunk_size: int = DEFAULT_PEPTIDE_CHUNK_SIZE,
) -> Path:
    """Write the catalog for a prepared run (``runner.prepare``'s output)."""
    import pyarrow as pa

    from swissisoform.io.parquet import write_table_atomic
    from swissisoform.runner import write_proteins_fasta

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    genes = prepared.genes

    write_table_atomic(
        pa.Table.from_pandas(prepared.frame, preserve_index=False), out / STARTS_PARQUET
    )

    gene_order = [g.gene_name for g in genes]
    shards = _chunks(gene_order, shard_size)
    for k, names in enumerate(shards):
        _write_text(out / "shards" / f"shard_{k}.txt", "".join(f"{n}\n" for n in names))

    for name, frame in (
        ("orfs.parquet", orf_frame(genes)),
        ("proteins.parquet", protein_frame(genes)),
        (GENES_PARQUET, gene_frame(genes, getattr(prepared.ref, "exon_skeletons", None))),
    ):
        write_table_atomic(pa.Table.from_pandas(frame, preserve_index=False), out / name)

    generef = generef_frame(genes) if "generef" not in spec.skip else None
    if generef is not None:
        write_table_atomic(
            pa.Table.from_pandas(generef, preserve_index=False), out / GENEREF_PARQUET
        )

    n_gpu = write_proteins_fasta(prepared.all_proteins, out / "proteins.fa")
    proteins = annotated_proteins(genes)
    protein_chunks = _chunks(sorted(proteins.items()), protein_chunk_size)
    for i, chunk in enumerate(protein_chunks):
        _write_text(
            out / "protein_chunks" / f"chunk_{i}.fa",
            "".join(f">{h}\n{seq}\n" for h, seq in chunk),
        )

    peptides = sorted({p for peps in collect_unique_peptides(genes).values() for p in peps})
    _write_text(out / "peptides.txt", "".join(f"{p}\n" for p in peptides))
    peptide_chunks = _chunks(peptides, peptide_chunk_size)
    for i, chunk in enumerate(peptide_chunks):
        _write_text(out / "peptide_chunks" / f"chunk_{i}.txt", "".join(f"{p}\n" for p in chunk))

    meta = {
        "run_name": spec.run_name,
        "cell_lines": list(spec.cell_lines),
        "min_cell_lines": spec.min_cell_lines,
        "fold_model": spec.fold_model,
        "skip": sorted(spec.skip),
        "tag_registry_version": spec.tag_registry_version,
        "gtf": str(spec.gtf),
        "genome": str(spec.genome),
        "protein_fasta": str(spec.protein_fasta),
        "population": prepared.population,
        "n_genes": len(genes),
        "n_tis": sum(len(g.tis_sites) for g in genes),
        "n_shards": len(shards),
        "shard_sha1": [
            hashlib.sha1("\n".join(s).encode(), usedforsecurity=False).hexdigest() for s in shards
        ],
        "n_proteins_gpu": n_gpu,
        "n_proteins_annotated": len(proteins),
        "n_protein_chunks": len(protein_chunks),
        "n_peptides": len(peptides),
        "n_peptide_chunks": len(peptide_chunks),
    }
    _write_text(out / CATALOG_JSON, json.dumps(meta, indent=2, default=str) + "\n")
    # What workflow/collect.py reads to account for every shard.
    _write_text(
        out / "split_manifest.txt",
        f"campaign\t{spec.run_name}\nn_shards\t{len(shards)}\nn_genes\t{len(genes)}\n",
    )
    logger.info(
        "catalog %s: %d genes in %d shards, %d proteins in %d chunks, %d peptides in %d chunks",
        out,
        len(genes),
        len(shards),
        len(proteins),
        len(protein_chunks),
        len(peptides),
        len(peptide_chunks),
    )
    return out


def write_fasta_catalog(
    fasta: Path,
    out: Path,
    run_name: str,
    skip: set[str],
    *,
    protein_chunk_size: int = DEFAULT_PROTEIN_CHUNK_SIZE,
    fold_model: str | None = None,
) -> Path:
    """A catalog of proteins only, from *fasta*: no starts, ORFs, shards or peptides.

    The workflow then runs the protein modules, GPU steps and PROT_ANNOT, and COLLECT
    publishes ``prot_annot.parquet`` alone. ``inputs.parquet`` maps each FASTA label to
    its protein; identical sequences are annotated once.
    """
    import pyarrow as pa

    from swissisoform.io.canonical import read_fasta
    from swissisoform.io.parquet import write_table_atomic

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    labels = {label: seq.rstrip("*").upper() for label, seq in read_fasta(Path(fasta)).items()}
    labels = {label: seq for label, seq in labels.items() if seq}
    proteins = {protein_hash(seq): seq for seq in labels.values()}
    frame = pd.DataFrame(
        [{"protein_hash": h, "sequence": s, "length": len(s)} for h, s in sorted(proteins.items())],
        columns=["protein_hash", "sequence", "length"],
    )
    inputs = pd.DataFrame(
        [{"label": label, "protein_hash": protein_hash(s)} for label, s in labels.items()],
        columns=["label", "protein_hash"],
    )
    for name, table in (("proteins.parquet", frame), ("inputs.parquet", inputs)):
        write_table_atomic(pa.Table.from_pandas(table, preserve_index=False), out / name)
    _write_text(out / "proteins.fa", "".join(f">{h}\n{s}\n" for h, s in sorted(proteins.items())))
    protein_chunks = _chunks(sorted(proteins.items()), protein_chunk_size)
    for i, chunk in enumerate(protein_chunks):
        _write_text(
            out / "protein_chunks" / f"chunk_{i}.fa",
            "".join(f">{h}\n{seq}\n" for h, seq in chunk),
        )
    _write_text(out / "peptides.txt", "")
    meta = {
        "run_name": run_name,
        "input_fasta": str(Path(fasta).resolve()),
        "cell_lines": [],
        "min_cell_lines": 1,
        "fold_model": fold_model,
        "skip": sorted(skip),
        "n_genes": 0,
        "n_tis": 0,
        "n_shards": 0,
        "n_proteins_gpu": len(proteins),
        "n_proteins_annotated": len(proteins),
        "n_protein_chunks": len(protein_chunks),
        "n_peptides": 0,
        "n_peptide_chunks": 0,
    }
    _write_text(out / CATALOG_JSON, json.dumps(meta, indent=2, default=str) + "\n")
    _write_text(out / "split_manifest.txt", f"campaign\t{run_name}\nn_shards\t0\nn_genes\t0\n")
    logger.info(
        "catalog %s: %d FASTA proteins in %d chunks", out, len(proteins), len(protein_chunks)
    )
    return out


@dataclass
class Catalog:
    """A written catalog, read back by the steps."""

    root: Path
    meta: dict[str, Any]

    @classmethod
    def open(cls, root: Path | str) -> Catalog:
        """Read ``<root>/catalog.json``."""
        root = Path(root)
        return cls(root=root, meta=json.loads((root / CATALOG_JSON).read_text()))

    @property
    def skip(self) -> set[str]:
        """Modules the run skips."""
        return set(self.meta["skip"])

    def shard_genes(self, k: int) -> list[str]:
        """Gene symbols of shard *k*, in assembly order."""
        text = (self.root / "shards" / f"shard_{k}.txt").read_text()
        return [line for line in text.splitlines() if line]

    def spec(self, out_dir: Path | None = None) -> Any:
        """The run's :class:`~swissisoform.runner.RunSpec`, for compare and write."""
        from swissisoform.runner import RunSpec

        return RunSpec(
            gene_names=None,
            restricted_df=None,
            cell_lines=self.meta["cell_lines"],
            min_cell_lines=self.meta["min_cell_lines"],
            fold_model=self.meta.get("fold_model"),
            skip=self.skip,
            run_name=self.meta["run_name"],
            fasta_out=Path("/dev/null"),
            gtf=Path(self.meta["gtf"]),
            genome=Path(self.meta["genome"]),
            protein_fasta=Path(self.meta["protein_fasta"]),
            out_dir=out_dir,
            tag_registry_version=self.meta["tag_registry_version"],
        )

    def load_reference(self) -> UpstreamReference:
        """GTF, genome and protein references, as ``runner.prepare`` loads them."""
        return UpstreamReference.load(
            gtf_path=self.meta["gtf"],
            genome_fasta=self.meta["genome"],
            protein_fasta=self.meta["protein_fasta"],
        )

    def load_cds(self) -> Any:
        """The GTF's CDS features alone (``.cds_df``), all the variant validator reads."""
        from types import SimpleNamespace

        from swissisoform.io.canonical import load_transcript_annotations

        cds = load_transcript_annotations(str(self.meta["gtf"]), feature_type="CDS")
        return SimpleNamespace(cds_df=cds)

    def assemble_shard(self, k: int, ref: UpstreamReference) -> list:
        """The shard's genes, assembled exactly as ``runner.prepare`` does."""
        frame = pd.read_parquet(self.root / STARTS_PARQUET)
        names = self.shard_genes(k)
        genes = assemble_genes(
            frame[frame["Symbol"].isin(names)],
            gene_names=names,
            genome_fasta=self.meta["genome"],
            exon_skeletons=ref.exon_skeletons,
        )
        got = [g.gene_name for g in genes]
        if got != names:
            raise ValueError(f"shard {k} assembled {got[:5]}…, catalog lists {names[:5]}…")
        return genes

    def config(self) -> Any:
        """The run's ``PipelineConfig``."""
        return build_config(
            min_cell_lines=self.meta["min_cell_lines"], fold_model=self.meta.get("fold_model")
        )

    def orfs(self) -> pd.DataFrame:
        """``orfs.parquet``: one row per ORF."""
        return pd.read_parquet(self.root / "orfs.parquet")

    def proteins(self) -> pd.DataFrame:
        """``proteins.parquet``: one row per protein_hash."""
        return pd.read_parquet(self.root / "proteins.parquet")

    def shard_orfs(self, k: int) -> pd.DataFrame:
        """Shard *k*'s rows of ``orfs.parquet``, in catalog order."""
        orfs = self.orfs()
        return orfs[orfs["gene_name"].isin(self.shard_genes(k))].reset_index(drop=True)

    def shard_sites(self, k: int) -> list:
        """Shard *k*'s ORFs as sites (``site_from_orf``), in catalog order."""
        prots = self.proteins()
        sequences = dict(zip(prots["protein_hash"], prots["sequence"]))
        return [site_from_orf(r, sequences) for r in self.shard_orfs(k).itertuples(index=False)]

    def shard_genes_table(self, k: int) -> pd.DataFrame:
        """Shard *k*'s rows of ``genes.parquet``, in shard order."""
        genes = pd.read_parquet(self.root / GENES_PARQUET).set_index("gene_name", drop=False)
        return genes.loc[self.shard_genes(k)].reset_index(drop=True)

    def generef(self) -> dict[str, dict] | None:
        """``gene_name -> generef dict``; None when the catalog has no generef table."""
        path = self.root / GENEREF_PARQUET
        if not path.exists():
            return None
        df = pd.read_parquet(path)
        return {g: json.loads(v) for g, v in zip(df["gene_name"], df["generef"])}


__all__ = [
    "CATALOG_JSON",
    "Catalog",
    "GENE_COLUMNS",
    "ORF_COLUMNS",
    "gene_frame",
    "site_from_orf",
    "annotated_proteins",
    "write_fasta_catalog",
    "orf_frame",
    "protein_frame",
    "write_catalog",
]
