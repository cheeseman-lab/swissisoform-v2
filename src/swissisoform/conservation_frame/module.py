"""Module: Conservation Path 1/2 — primate + mammalian reading-frame integrity.

Implements paths 1 (primate radiation) and 2 (mammalian clades) from
``docs/reviews/conservation_path12_spec.md``. For each TIS, extracts a MAF
over the *unique* genomic region from the Zoonomia HAL, then scores each
species for:

- start codon conservation
- frameshift-free indel pattern
- absence of premature stop codons
- amino-acid percent identity vs. hg38

Complements the BigWig-backed Path 3 SiteModule
(:mod:`swissisoform.modules.conservation`). The two live as separate
SiteModules because their failure modes and data dependencies are
independent: Path 3 only needs the ~13 GB BigWig pair; Path 1/2 needs the
200–600 GB HAL + ``hal2maf``.

When the HAL or the binary isn't available the module emits
``status="not_run"`` for every output rather than crashing.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from swissisoform.config import PipelineConfig
from swissisoform.conservation_frame import (
    MAMMALIAN_SPECIES,
    PRIMATE_SPECIES,
    aggregate_species_results,
    analyze_species,
    parse_maf,
)
from swissisoform.conservation_frame.hal import (
    extract_maf,
    extract_maf_batch,
    extract_tree,
    hal2maf_available,
)
from swissisoform.conservation_frame.maf import concat_species_rows
from swissisoform.conservation_frame.tree import depth_from_reference
from swissisoform.models import TranslationInitiationSite

logger = logging.getLogger(__name__)

# The 14 per-region frame metrics (7 primate + 7 mammalian). Each is emitted
# once for the unique region and once — as a ``{clade}_shared_*`` twin — for the
# shared region, its baseline at the same locus.
_METRIC_FIELDS: tuple[str, ...] = (
    "primate_n_species_aligned",
    "primate_n_species_intact_frame",
    "primate_frac_intact",
    "primate_start_codon_conserved",
    "primate_mean_pident",
    "primate_deepest_species",
    "primate_max_depth",
    "mammalian_n_species_aligned",
    "mammalian_n_species_intact_frame",
    "mammalian_frac_intact",
    "mammalian_start_codon_conserved",
    "mammalian_mean_pident",
    "mammalian_deepest_species",
    "mammalian_max_depth",
)


HAL2MAF_FAILED = "hal2maf_failed"


class _Hal2mafFailed(Exception):
    """A hal2maf call over one of a region's intervals failed: the region is not evaluable."""


def _shared_key(field: str) -> str:
    """``primate_frac_intact`` → ``primate_shared_frac_intact`` (clade-prefixed)."""
    clade, rest = field.split("_", 1)
    return f"{clade}_shared_{rest}"


def deepest_intact(results: list[Any], depth_map: dict[str, int]) -> tuple[str | None, int | None]:
    """``(species, depth)`` of the deepest aligned, intact-frame species in *depth_map*.

    Species without a depth are ignored (their position is unknown). ``(None,
    None)`` when the map is empty (no tree loaded) or no species qualifies.
    """
    if not depth_map:
        return None, None
    best_name: str | None = None
    best_depth: int | None = None
    for res in results:
        if not (res.aligned and res.frame_intact):
            continue
        depth = depth_map.get(res.species)
        if depth is None:
            continue
        if best_depth is None or depth > best_depth:
            best_depth = depth
            best_name = res.species
    return best_name, best_depth


def region_metrics(
    primate_results: list[Any], mammalian_results: list[Any], depth_map: dict[str, int]
) -> dict[str, Any]:
    """The 14 ``primate_*`` / ``mammalian_*`` metrics of one scored region."""
    out: dict[str, Any] = {}
    for clade, results in (("primate", primate_results), ("mammalian", mammalian_results)):
        agg = aggregate_species_results(results)
        deepest = deepest_intact(results, depth_map)
        out.update(
            {
                f"{clade}_n_species_aligned": agg["n_species_aligned"],
                f"{clade}_n_species_intact_frame": agg["n_species_intact_frame"],
                f"{clade}_frac_intact": agg["frac_intact"],
                f"{clade}_start_codon_conserved": agg["start_codon_conserved"],
                f"{clade}_mean_pident": agg["mean_pident"],
                f"{clade}_deepest_species": deepest[0],
                f"{clade}_max_depth": deepest[1],
            }
        )
    return {f: out[f] for f in _METRIC_FIELDS}


def empty_result(status: str) -> dict[str, Any]:
    """Every metric ``None``, with a reason code."""
    out: dict[str, Any] = {f: None for f in _METRIC_FIELDS}
    out.update({_shared_key(f): None for f in _METRIC_FIELDS})
    out["summary"] = {"status": status}
    return out


def ok_result(
    site: TranslationInitiationSite,
    unique_metrics: dict[str, Any],
    shared_metrics: dict[str, Any] | None,
    hal_path: str,
    tree_loaded: bool,
    shared_failed: bool = False,
) -> dict[str, Any]:
    """The module's dict for a site whose unique region aligned.

    *shared_failed* says a hal2maf call over the shared region failed, so its
    metrics are None because they could not be computed, not for want of alignment.
    """
    from swissisoform.models import ORFType, is_separate_orf, region_split

    unique, shared = region_split(site)
    result: dict[str, Any] = dict(unique_metrics)
    for field in _METRIC_FIELDS:
        result[_shared_key(field)] = shared_metrics.get(field) if shared_metrics else None
    if shared_metrics:
        shared_status = "ok"
    elif shared_failed:
        shared_status = HAL2MAF_FAILED
    elif shared:
        shared_status = "no_alignment"
    elif not site.canonical_orf_exons and not is_separate_orf(site):
        shared_status = "no_skeleton"
    else:
        shared_status = "no_shared_region"  # a separate ORF shares no frame with the canonical
    result["summary"] = {
        "status": "ok",
        "unique_space": "canonical" if site.orf_type == ORFType.TRUNCATED else "isoform",
        "unique_region_nt": sum(e - s for s, e in unique),
        "shared_status": shared_status,
        "shared_region_nt": sum(e - s for s, e in shared),
        "hal_path": hal_path,
        "tree_loaded": tree_loaded,
    }
    return result


class ConservationFrameModule:
    """Path 1/2 SiteModule: primate + mammalian frame integrity per TIS.

    Consumes ``site.orf_exons`` and ``site.canonical_orf_exons`` produced by
    the assembly Layer-2 walker. The *unique* genomic region feeds the
    primate/mammalian aggregates; the *shared* region (``region_split``: the
    canonical ORF for an extension, the whole truncated ORF for a truncation,
    none for a separate ORF) is scored the same way into ``{clade}_shared_*``
    as its baseline at the same locus.

    Attributes:
        MODULE_NAME: ``"conservation_frame"``.
        OUTPUT_COLUMNS: Prefixed column names produced per TIS.
        SCOPE: ``"C"`` (per-candidate).
    """

    MODULE_NAME: str = "conservation_frame"
    OUTPUT_COLUMNS: list[str] = [
        *(f"conservation_{f}" for f in _METRIC_FIELDS),
        *(f"conservation_{_shared_key(f)}" for f in _METRIC_FIELDS),
        "conservation_frame_summary",
    ]
    SCOPE: str = "C"

    def __init__(self, config: PipelineConfig) -> None:
        """Resolve HAL + species lists from *config*.

        Missing HAL / missing binary is not an error: :meth:`annotate_site`
        then returns a ``not_run`` block for every TIS. This matches the
        pipeline's ability to run end-to-end on machines without the HAL.
        """
        self._config = config
        cfg = config.conservation

        self._hal_path: Path | None = None
        self._ref_genome: str = "hg38"
        self._hal_timeout: float = 300.0
        self._binary: str = "hal2maf"
        self._halstats_binary: str = "halStats"
        self._tree_newick: str | None = None
        self._primate_species: list[str] = list(PRIMATE_SPECIES)
        self._mammalian_species: list[str] = list(MAMMALIAN_SPECIES)

        if cfg is not None:
            if cfg.hal_path is not None:
                p = Path(cfg.hal_path)
                self._hal_path = p if p.exists() else None
                if cfg.hal_path and self._hal_path is None:
                    logger.warning("Zoonomia HAL file not found: %s", cfg.hal_path)
            self._ref_genome = cfg.hal_ref_genome
            self._binary = cfg.hal2maf_binary
            self._hal_timeout = float(cfg.hal_timeout)
            self._halstats_binary = cfg.halstats_binary
            self._tree_newick = cfg.hal_tree_newick
            if cfg.primate_species is not None:
                self._primate_species = list(cfg.primate_species)
            if cfg.mammalian_species is not None:
                self._mammalian_species = list(cfg.mammalian_species)

        # Restrict hal2maf to the genomes we actually score (ref + primates +
        # mammals) instead of all 241 — benchmarked ~8x faster per query (4s
        # warm vs 33s) and keeps every query well under the timeout.
        self._target_genomes: list[str] = list(
            dict.fromkeys([self._ref_genome, *self._primate_species, *self._mammalian_species])
        )

        self._available = self._hal_path is not None and hal2maf_available(self._binary)
        self.species_log: dict[tuple[str, str], tuple[list, list]] = {}
        self._newick: str | None = None
        self._depth_map: dict[str, int] = self._load_depth_map()
        # hal2maf text per interval, for this instance (one step) only. Only
        # successful calls are kept: a failed one is retried when next needed.
        self._maf_text: dict[tuple[str, int, int], str] = {}
        # Sites whose shared region could not be fetched (their unique region was).
        self.failed_shared: set[str] = set()

        if not self._available:
            logger.info(
                "ConservationFrameModule inactive — hal_path=%s, binary_on_path=%s",
                self._hal_path,
                hal2maf_available(self._binary),
            )

    def _load_depth_map(self) -> dict[str, int]:
        """Pull the Cactus species tree and build ``{species: depth_from_ref}``.

        Priority: explicit ``cfg.hal_tree_newick`` > ``halStats --tree`` on
        the HAL > empty dict. Failing to build a depth map isn't fatal; the
        module still returns frame metrics but emits ``None`` for the
        deepest-species fields.
        """
        newick = self._tree_newick
        if newick is None and self._hal_path is not None:
            newick = extract_tree(self._hal_path, halstats_binary=self._halstats_binary)
        if not newick:
            return {}
        try:
            depth_map = depth_from_reference(newick, self._ref_genome)
        except ValueError as exc:
            logger.warning("Failed to parse Cactus species tree: %s", exc)
            return {}
        if not depth_map:
            # depth_from_reference returns {} *without raising* when the reference
            # genome isn't a leaf of the tree (hal_ref_genome and the HAL disagree
            # on its name). Leave the Newick unset so every consumer agrees there
            # is no tree: the meta layer, summary.tree_loaded, and the site's tree
            # figure, which would otherwise draw 241 leaves with no reference.
            logger.warning(
                "Cactus species tree has no leaf %r — ignoring the tree", self._ref_genome
            )
            return {}
        self._newick = newick
        return depth_map

    # ------------------------------------------------------------------
    # Public API: annotate_site(site) -> dict
    # ------------------------------------------------------------------

    def annotate_site(self, site: TranslationInitiationSite) -> dict[str, Any]:
        """Extract MAF and score frame integrity for *site*.

        Returns a dict with ``primate_*`` and ``mammalian_*`` aggregates plus
        a ``summary`` sub-dict. ``summary.status`` is one of:

        - ``"ok"`` — HAL queried and at least one species aligned over the
          unique region.
        - ``"not_run"`` — HAL or binary unavailable.
        - ``"no_skeleton"`` — ``site.orf_exons`` empty (no Layer-2 data).
        - ``"no_unique_region"`` — isoform and canonical ORF exons coincide.
        - ``"no_alignment"`` — HAL queried successfully but no block covered
          the reference region.
        - ``"hal2maf_failed"`` — a hal2maf call over one of the unique region's
          intervals failed or timed out, so the region could not be scored.
          A failure over the shared region leaves the site ``ok`` with
          ``summary.shared_status = "hal2maf_failed"``.
        """
        if not self._available:
            return self._empty_result(status="not_run")

        if not site.orf_exons:
            return self._empty_result(status="no_skeleton")

        from swissisoform.models import region_split

        # ORF-type-aware unique region, from the one split every module uses.
        # Truncations lose canonical N-terminal sequence, so their unique region
        # is ``canonical \ isoform`` (the lost intervals); a separate ORF's is its
        # whole ORF, including nucleotides it shares with canonical CDS in
        # another frame.
        unique, shared = region_split(site)
        if not unique:
            return self._empty_result(status="no_unique_region")

        # ``start_codon_conserved`` reports cross-ortholog conservation of the
        # first codon of each scored region. For the unique region the
        # interpretation differs by ORF type (alt-start gain vs lost-canonical-
        # start defence); the data extraction is symmetric.
        try:
            unique_metrics = self._score_region(
                site.chrom, unique, site.strand, log_key=(site.tis_id, "unique")
            )
        except _Hal2mafFailed:
            return self._empty_result(status=HAL2MAF_FAILED)
        if unique_metrics is None:
            return self._empty_result(status="no_alignment")

        # Shared-region baseline: the coding sequence both forms keep, scored the
        # same way, so the unique region reads against real coding sequence here.
        shared_metrics: dict[str, Any] | None = None
        shared_failed = False
        if shared:
            try:
                shared_metrics = self._score_region(
                    site.chrom, shared, site.strand, log_key=(site.tis_id, "shared")
                )
            except _Hal2mafFailed:
                shared_failed = True
                self.failed_shared.add(site.tis_id)

        return ok_result(
            site,
            unique_metrics,
            shared_metrics,
            self.hal_path,
            bool(self._depth_map),
            shared_failed=shared_failed,
        )

    def prefetch(self, sites: list[TranslationInitiationSite], workers: int) -> None:
        """Run the hal2maf calls the sites will need, *workers* at a time.

        Fills the per-interval text memo, so a later :meth:`annotate_site` pass
        reads it instead of waiting on a subprocess; results are unchanged. An
        interval whose call failed stays out of the memo, so scoring retries it.
        """
        if not self._available or workers < 2:
            return
        from swissisoform.models import region_split

        keys: dict[tuple[str, int, int], None] = {}
        for site in sites:
            if not site.orf_exons:
                continue
            unique, shared = region_split(site)
            if not unique:
                continue
            for start, end in [*unique, *shared]:
                key = (site.chrom, start, end)
                if key not in self._maf_text:
                    keys[key] = None
        if len(keys) < 2:
            return

        key_list = list(keys)
        # One batch per worker: each runs its intervals inside a single container.
        n_chunks = min(workers, len(key_list))
        chunks = [key_list[i::n_chunks] for i in range(n_chunks)]

        def fetch(chunk: list[tuple[str, int, int]]) -> list[str | None]:
            return extract_maf_batch(
                self._hal_path,
                [(chrom, start, end - start) for chrom, start, end in chunk],
                ref_genome=self._ref_genome,
                hal2maf_binary=self._binary,
                timeout=self._hal_timeout,
                target_genomes=self._target_genomes,
            )

        with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
            for chunk, texts in zip(chunks, pool.map(fetch, chunks)):
                for key, text in zip(chunk, texts):
                    if text is not None:
                        self._maf_text[key] = text

    @property
    def hal_path(self) -> str | None:
        """The HAL, resolved so the value does not depend on which checkout ran it."""
        return str(Path(self._hal_path).resolve()) if self._hal_path is not None else None

    @property
    def depth_map(self) -> dict[str, int]:
        """``{species: depth from the reference}`` from the Cactus tree (empty without one)."""
        return dict(self._depth_map)

    @property
    def newick(self) -> str | None:
        """The Cactus species tree the depths came from (None without one)."""
        return self._newick

    def _score_region(
        self,
        chrom: str,
        intervals: list[tuple[int, int]],
        strand: str,
        log_key: tuple[str, str] | None = None,
    ) -> dict[str, Any] | None:
        """Fetch the MAF over *intervals* and score frame integrity.

        Returns the 14 ``primate_*`` / ``mammalian_*`` metrics, or ``None`` when
        no alignment block covered the region.
        """
        ref_seq, per_species_seqs = self._fetch_alignment(chrom, intervals, strand)
        if ref_seq is None:
            return None

        primate_results = [
            analyze_species(sp, ref_seq, per_species_seqs.get(sp, "-" * len(ref_seq)))
            for sp in self._primate_species
        ]
        mammalian_results = [
            analyze_species(sp, ref_seq, per_species_seqs.get(sp, "-" * len(ref_seq)))
            for sp in self._mammalian_species
        ]

        if log_key is not None:
            # Kept for the conservationframe layers (species table, events).
            self.species_log[log_key] = (primate_results, mammalian_results)
        return region_metrics(primate_results, mammalian_results, self._depth_map)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _fetch_alignment(
        self,
        chrom: str,
        intervals: list[tuple[int, int]],
        strand: str,
    ) -> tuple[str | None, dict[str, str]]:
        """Call ``hal2maf`` per interval, concatenate per-species aligned rows.

        Intervals are concatenated in ascending genomic order, building the
        plus-strand sequence. For minus-strand genes a single full-sequence
        reverse-complement at the end reorients everything 5'→3' in the mRNA.

        Returns ``(ref_seq, {species: seq})``. ``ref_seq`` is ``None`` when
        no MAF blocks contained the reference genome.

        Raises:
            _Hal2mafFailed: an interval's hal2maf call failed even on a retry. A
                region missing an interval would score a shorter sequence as if
                it were the whole region, so it is not scored at all.
        """
        all_species: set[str] = set()
        per_interval_rows: list[tuple[str, dict[str, str]]] = []

        ordered = sorted(intervals)
        for start, end in ordered:
            if end <= start:
                continue
            key = (chrom, start, end)
            maf_text = self._maf_text.get(key)
            if maf_text is None:
                maf_text = extract_maf(
                    self._hal_path,
                    chrom,
                    start,
                    end - start,
                    ref_genome=self._ref_genome,
                    hal2maf_binary=self._binary,
                    timeout=self._hal_timeout,
                    target_genomes=self._target_genomes,
                )
                if maf_text is None:
                    raise _Hal2mafFailed(f"{chrom}:{start}-{end}")
                self._maf_text[key] = maf_text
            if not maf_text:
                continue
            blocks = parse_maf(maf_text)
            if not blocks:
                continue
            rows_for_interval: dict[str, str] = {}
            # Collect every species that appears in at least one block.
            for block in blocks:
                all_species.update(block.rows)
            for species in all_species:
                extracted = concat_species_rows(blocks, species, self._ref_genome)
                if extracted is None:
                    continue
                _, sp_seq = extracted
                rows_for_interval[species] = sp_seq
            # Also stash the reference sequence for this interval.
            ref_extracted = concat_species_rows(blocks, self._ref_genome, self._ref_genome)
            ref_seq_interval = ref_extracted[0] if ref_extracted is not None else ""
            per_interval_rows.append((ref_seq_interval, rows_for_interval))

        if not per_interval_rows:
            return None, {}

        # Pad missing species per interval with '-' of the reference width.
        ref_parts: list[str] = []
        species_parts: dict[str, list[str]] = {sp: [] for sp in all_species}
        for ref_seq_interval, rows in per_interval_rows:
            width = len(ref_seq_interval)
            ref_parts.append(ref_seq_interval)
            for sp in all_species:
                species_parts[sp].append(rows.get(sp, "-" * width))

        ref_seq = "".join(ref_parts)
        per_species_seqs = {sp: "".join(parts) for sp, parts in species_parts.items()}

        if strand == "-":
            ref_seq = _revcomp_maf(ref_seq)
            per_species_seqs = {sp: _revcomp_maf(seq) for sp, seq in per_species_seqs.items()}

        return ref_seq, per_species_seqs

    @staticmethod
    def _empty_result(*, status: str) -> dict[str, Any]:
        """Shape an output dict with every metric ``None`` and a reason code."""
        return empty_result(status)


_COMPLEMENT = str.maketrans("ACGTNacgtn-", "TGCANtgcan-")


def _revcomp_maf(seq: str) -> str:
    """Reverse-complement a MAF-aligned sequence, preserving gap characters."""
    return seq.translate(_COMPLEMENT)[::-1]
