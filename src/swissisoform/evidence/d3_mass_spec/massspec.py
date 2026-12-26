"""Module: Mass Spectrometry Validation — in-silico tryptic digest and peptide validation.

Performs in-silico tryptic digestion of isoform proteins to identify unique peptides,
optionally cross-referencing with pre-computed PepQuery2 validation results.

``precompute_pepquery`` runs the PepQuery2 standalone jar (staged by
``scripts/setup/setup_databases.py pepquery``, see :mod:`.libraries`) over a
batch of candidate peptides via ``java -jar``.  MS/MS spectra are searched
against a local mirror of the PepQueryDB indexed libraries via ``-ms`` when it
has been staged (``setup_databases.py pepquery-spectra``), else fetched from
PepQueryDB on demand via ``-b``.  The returned dict feeds ``MassSpecModule`` at
init.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from swissisoform.contract import ORFType, diff_region_rule
from swissisoform.evidence.d3_mass_spec.libraries import (
    PEPQUERY_JAR,
    PEPQUERY_SPECTRA_DIR,
    search_settings,
)
from swissisoform.models import DifferentialRegion
from swissisoform.paths import SCRATCH

logger = logging.getLogger(__name__)

# Second residues that trigger N-terminal Met excision (NME): when residue 2 is
# small, the initiator Met is cleaved co-translationally and the new N-terminus
# is acetylated. For these the diagnostic N-terminal peptide also exists in a
# Met-excised form, which we emit alongside the Met-retained form.
NME_SUBSTRATES: frozenset[str] = frozenset("ACGPSTV")


# All transient pipeline scratch lives under one cache root (never the repo root
# or system /tmp — shared HPC). With ``-b`` PepQuery downloads spectra here; with a
# local ``-ms`` mirror it only writes small result tables.
_SCRATCH_ROOT = SCRATCH


def _local_library(dataset: str) -> Path | None:
    """The dataset's local spectra library, or None when it has not been staged."""
    d = PEPQUERY_SPECTRA_DIR / dataset
    return d if d.is_dir() and next(d.glob("*.mgf.gz"), None) else None


def tryptic_digest(
    protein: str,
    *,
    missed_cleavages: int = 1,
    min_length: int = 7,
    max_length: int = 30,
) -> list[dict[str, Any]]:
    """In-silico tryptic digestion returning peptides with positions.

    Trypsin cleaves after K or R, except when followed by P.

    Args:
        protein: Protein sequence, optionally ending with '*'.
        missed_cleavages: Maximum number of missed cleavages (0 and 1).
        min_length: Minimum peptide length to keep.
        max_length: Maximum peptide length to keep.

    Returns:
        List of dicts with keys: peptide, pos, end, length.
    """
    seq = protein.rstrip("*").upper()
    if not seq:
        return []

    # Find cleavage sites: positions where seq[i] in (K, R) and seq[i+1] != P
    cleavage_sites: list[int] = []
    for i in range(len(seq)):
        if seq[i] in ("K", "R"):
            if i + 1 < len(seq) and seq[i + 1] == "P":
                continue  # KP/RP exception
            cleavage_sites.append(i)

    # Build site boundaries: start positions of each fragment
    sites = [0] + [s + 1 for s in cleavage_sites] + [len(seq)]

    # Generate peptides for each missed cleavage count
    seen: set[tuple[str, int]] = set()
    peptides: list[dict[str, Any]] = []

    for mc in range(missed_cleavages + 1):
        for i in range(len(sites) - 1 - mc):
            start = sites[i]
            end = sites[i + 1 + mc]
            pep = seq[start:end]
            pep_len = len(pep)
            if pep_len < min_length or pep_len > max_length:
                continue
            key = (pep, start)
            if key in seen:
                continue
            seen.add(key)
            peptides.append(
                {
                    "peptide": pep,
                    "pos": start,
                    "end": end,
                    "length": pep_len,
                }
            )

    return peptides


def diagnostic_peptides(
    digest: list[dict[str, Any]],
    *,
    orf_type: ORFType | None = None,
    diff_region: DifferentialRegion | None = None,
) -> list[dict[str, Any]]:
    """The protein's tryptic peptides (*digest*) scoped to its diagnostic region, plus NME variants.

    Restricts the full digest to the peptides that discriminate the isoform from
    its canonical, per the ORF type's differential-region rule:

    - **Extensions** (isoform-space diff region): peptides overlapping the
      N-terminal extension ``isoform[isoform_start:isoform_end]`` — including the
      peptide spanning the extension→shared-core junction.
    - **Truncations** (canonical-space diff region, not indexable on the isoform):
      only the N-terminal peptide(s) (``pos == 0``) — the new start through the
      first tryptic cleavage, plus its missed-cleavage variants.
    - **Whole-isoform-unique** ORFs (uORF / altORF / internal-OOF / 3'UTR) and
      **Annotated / unknown** (``orf_type is None``): the full digest.

    For any classified isoform (``orf_type is not None``), each kept N-terminal
    peptide (``pos == 0``) whose second residue is an NME substrate also gets a
    Met-excised variant emitted (leading ``M`` dropped, ``pos=1``, ``nme=True``)
    so the mature Met-excised proteoform is searchable. Every dict carries an
    ``nme`` flag (``False`` on the Met-retained forms).
    """
    full = digest

    if orf_type is None:
        kept = full
    else:
        rule = diff_region_rule(orf_type)
        if rule.whole_isoform or rule.space == "none":
            kept = full
        elif rule.space == "isoform":  # extension
            if (
                diff_region is None
                or diff_region.isoform_start is None
                or diff_region.isoform_end is None
            ):
                kept = full
            else:
                a, b = diff_region.isoform_start, diff_region.isoform_end
                kept = [p for p in full if p["pos"] < b and p["end"] > a]
        elif rule.space == "canonical":  # truncation
            kept = [p for p in full if p["pos"] == 0]
        else:  # pragma: no cover — defensive
            kept = full

    apply_nme = orf_type is not None
    out: list[dict[str, Any]] = []
    for p in kept:
        out.append({**p, "nme": False})
        if (
            apply_nme
            and p["pos"] == 0
            and len(p["peptide"]) >= 2
            and p["peptide"][1] in NME_SUBSTRATES
        ):
            out.append(
                {
                    "peptide": p["peptide"][1:],
                    "pos": 1,
                    "end": p["end"],
                    "length": p["length"] - 1,
                    "nme": True,
                }
            )
    return out


# ---------------------------------------------------------------------------
# PepQuery2 precompute
# ---------------------------------------------------------------------------


def is_searchable(peptide: str) -> bool:
    """Whether PepQuery can score *peptide*: its null is shuffles of the peptide itself.

    A run of one residue before the C-terminus (``GGGGGGGGR``) has no shuffle, and
    PepQuery exits on it, losing every other peptide in the batch.
    """
    return len(set(peptide[:-1])) > 1


def collect_unique_peptides(
    genes: list[Any],
    *,
    min_length: int = 7,
    max_length: int = 30,
    missed_cleavages: int = 1,
) -> dict[str, set[str]]:
    """Build ``{gene_name: {peptide, ...}}`` for all isoform-unique peptides.

    For each TIS in each gene, take the isoform's diagnostic peptides (scoped to
    the differential region + NME variants via :func:`diagnostic_peptides`), then
    set-difference against the TIS's own ``canonical_protein`` full digest,
    leaving out those PepQuery cannot score (:func:`is_searchable`).
    The result feeds :func:`precompute_pepquery`.
    """
    out: dict[str, set[str]] = {}
    for gene in genes:
        for site in gene.tis_sites:
            if not site.isoform_protein or not site.canonical_protein:
                continue
            iso = {
                p["peptide"]
                for p in diagnostic_peptides(
                    tryptic_digest(
                        site.isoform_protein,
                        missed_cleavages=missed_cleavages,
                        min_length=min_length,
                        max_length=max_length,
                    ),
                    orf_type=site.orf_type,
                    diff_region=site.diff_region,
                )
            }
            can = {
                p["peptide"]
                for p in tryptic_digest(
                    site.canonical_protein,
                    missed_cleavages=missed_cleavages,
                    min_length=min_length,
                    max_length=max_length,
                )
            }
            unique = {p for p in iso - can if is_searchable(p)}
            if unique:
                out.setdefault(gene.gene_name, set()).update(unique)
    return out


def _to_float(value: Any) -> float | None:
    """Best-effort float; ``None`` for missing/NaN/unparseable."""
    try:
        import pandas as pd

        if value is None or pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


# When a dataset's matches of one peptide count as evidence (:func:`is_reproduced`). Chosen
# 2026-12-25 on known, isoform-unique and shuffled peptides; with these, per library, 18-28%
# of known peptides pass and 0-0.4% of shuffled ones (PepQuery's own label: 28-50%, 5-13%).
REPRODUCED_MIN_RUNS = 2
REPRODUCED_MIN_SCORE = 30.0
REPRODUCED_PPM_SPAN = 3.0


def _parse_pepquery_output(outdir: Path) -> dict[str, dict[str, Any]]:
    """Return each matched peptide's PSM metrics from PepQuery2 output.

    PepQuery2 writes one ``psm_rank.txt`` **per searched dataset** under
    ``<outdir>/<dataset_name>/psm_rank.txt`` (alongside ``psm.txt``,
    ``psm_rank.mgf``, ``detail.txt``, ``ptm.txt``, etc.).  There is also
    a sibling ``<outdir>/database/`` directory holding the built FMIndex,
    which we skip.  A peptide is matched when at least one of its PSMs has
    ``confident == "Yes"``, and counts as evidence only when ``reproduced``.

    Globs every matching file so comma-separated ``-b`` runs (which
    produce one subdir per dataset) aggregate cleanly.

    Returns:
        ``{peptide: {"hyperscore": float|None, "pvalue": float|None,
        "n_psms": int, "reproduced": bool}}`` for every matched peptide. Aggregated across that
        peptide's confident PSMs: ``hyperscore`` = best (max) match score,
        ``pvalue`` = smallest (most significant) p-value, ``n_psms`` = number of
        confident spectrum matches, ``reproduced`` = :func:`is_reproduced` in any
        one dataset.
    """
    rank_files = [
        p for p in outdir.glob("*/psm_rank.txt") if p.parent.name != "database"
    ]
    if not rank_files:
        logger.warning(
            "pepquery: no psm_rank.txt under %s/*/ — no peptides validated", outdir
        )
        return {}
    return parse_psm_rank_files(rank_files)


def _confident_psms(rank_file: Path):
    """Yield one dict (peptide, score, pvalue, run, ppm) per confident PSM in ``psm_rank.txt``."""
    import pandas as pd

    try:
        df = pd.read_csv(rank_file, sep="\t")
    except Exception as exc:  # noqa: BLE001
        logger.warning("pepquery: could not parse %s: %s", rank_file, exc)
        return
    if "peptide" not in df.columns:
        logger.warning("pepquery: %s missing 'peptide' column", rank_file)
        return
    if "confident" in df.columns:
        hit = df[df["confident"].astype(str).str.lower() == "yes"]
    elif "rank" in df.columns:
        hit = df[df["rank"] == 1]
    else:
        hit = df
    for _, row in hit.iterrows():
        title = row.get("spectrum_title")
        yield {
            "peptide": str(row["peptide"]),
            "score": _to_float(row.get("score")),
            "pvalue": _to_float(row.get("pvalue")),
            # Spectrum titles are <run>:<scan>:<charge>.
            "run": title.rsplit(":", 2)[0] if isinstance(title, str) else None,
            "ppm": _to_float(row.get("tol_ppm")),
        }


def is_reproduced(psms: list[dict[str, Any]]) -> bool:
    """Whether one dataset's PSMs of a peptide are the same molecule seen in separate runs.

    PepQuery's own ``confident`` is per spectrum and uncorrected for the hundreds of
    spectra each peptide is tried against, so a shuffled peptide gets one about as
    often as an isoform-unique peptide does. A real peptide comes back run after run
    with the same mass error; chance matches scatter over the search tolerance.
    """
    good = [
        p for p in psms
        if p["run"] and p["ppm"] is not None and (p["score"] or 0) >= REPRODUCED_MIN_SCORE
    ]
    return any(
        len({q["run"] for q in good if 0 <= q["ppm"] - p["ppm"] <= REPRODUCED_PPM_SPAN})
        >= REPRODUCED_MIN_RUNS
        for p in good
    )


def _best(values, pick) -> float | None:
    return pick((v for v in values if v is not None), default=None)


def merge_datasets(per_dataset: list[dict[str, Any]]) -> dict[str, Any]:
    """One peptide's metrics over datasets: best score and p-value, all PSMs, any reproduced."""
    return {
        "hyperscore": _best((m["hyperscore"] for m in per_dataset), max),
        "pvalue": _best((m["pvalue"] for m in per_dataset), min),
        "n_psms": sum(m["n_psms"] for m in per_dataset),
        "reproduced": any(m["reproduced"] for m in per_dataset),
    }


def parse_psm_rank_files(rank_files: list[Path]) -> dict[str, dict[str, Any]]:
    """Aggregate confident PSMs over ``psm_rank.txt`` files, as :func:`_parse_pepquery_output`.

    The aggregation does not depend on file order or grouping, so searches split by
    peptide chunk and dataset give the same result as one search over everything.
    """
    per_peptide: dict[str, list[dict[str, Any]]] = {}
    for (pep, _), m in parse_psm_rank_by_dataset(rank_files).items():
        per_peptide.setdefault(pep, []).append(m)
    return {pep: merge_datasets(ms) for pep, ms in per_peptide.items()}


def parse_psm_rank_by_dataset(rank_files: list[Path]) -> dict[tuple[str, str], dict[str, Any]]:
    """As :func:`parse_psm_rank_files`, kept apart per dataset: ``{(peptide, dataset): metrics}``.

    PepQuery writes ``<out>/<dataset>/psm_rank.txt``, so the dataset is the file's
    directory name.
    """
    psms: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rank_file in rank_files:
        for psm in _confident_psms(rank_file):
            psms.setdefault((psm["peptide"], Path(rank_file).parent.name), []).append(psm)
    return {
        key: {
            "hyperscore": _best((p["score"] for p in ps), max),
            "pvalue": _best((p["pvalue"] for p in ps), min),
            "n_psms": len(ps),
            "reproduced": is_reproduced(ps),
        }
        for key, ps in psms.items()
    }


def pepquery_command(
    peptides_file: Path,
    dataset: str,
    out: Path,
    *,
    reference_db: str,
    fix_mods: str,
    var_mods: str,
    max_var: int,
    cpu: int | None = None,
    memory_gb: int | None = None,
    jar: Path = PEPQUERY_JAR,
    java_bin: str = "java",
) -> list[str]:
    """The PepQuery search of one peptide file against one dataset: its one definition.

    Results land in ``<out>/<dataset>/``. The dataset is read from its local library
    (``-ms``) when staged, else downloaded by PepQuery (``-b``); both use the settings
    in :data:`~swissisoform.evidence.d3_mass_spec.libraries.LIBRARIES`, with the
    high-confidence filter (``-hc``) on. ``-cpu`` and the heap are set when given:
    Java and PepQuery otherwise size themselves to the whole node, not the job.
    A search that runs out of memory must fail: PepQuery's worker threads would
    otherwise die one by one and leave a result file with peptides missing.
    """
    parameter_set, fix, var, n_var = search_settings(dataset, fix_mods, var_mods, max_var)
    library = _local_library(dataset)
    source = ["-ms", str(library), "-o", str(out / dataset)] if library else [
        "-b", dataset, "-o", str(out)
    ]
    heap = [f"-Xmx{memory_gb}g"] if memory_gb else []
    cmd = [java_bin, *heap, "-XX:+ExitOnOutOfMemoryError", "-jar", str(jar), *source]
    cmd += ["-db", reference_db, "-hc", "-i", str(peptides_file), "-p", parameter_set]
    cmd += ["-fixMod", fix, "-varMod", var, "-maxVar", str(n_var)]
    if cpu is not None:
        cmd += ["-cpu", str(cpu)]
    return cmd


def precompute_pepquery(
    peptides_by_gene: dict[str, set[str]],
    *,
    datasets: tuple[str, ...],
    reference_db: str,
    fix_mods: str,
    var_mods: str,
    max_var: int,
    jar_path: Path = PEPQUERY_JAR,
    java_bin: str = "java",
) -> dict[str, dict[str, dict[str, Any]]]:
    """Run PepQuery2 over all unique peptides, one batched search per dataset.

    Pools every peptide across genes into a single flat input file, searches each
    dataset (:func:`pepquery_command`), and re-keys the validated set back to genes.

    Args:
        peptides_by_gene: ``{gene: {peptide, ...}}`` — build with
            :func:`collect_unique_peptides`.
        datasets: Spectra libraries to search (names in ``LIBRARIES``).
        reference_db: ``-db`` reference proteome: a FASTA path or a PepQuery alias.
        fix_mods: PepQuery2 ``-fixMod`` ids (comma-separated), e.g. ``"1"``
            (Carbamidomethyl C). A dataset's label is added to these.
        var_mods: PepQuery2 ``-varMod`` ids (comma-separated), e.g. ``"2,5"``
            (Oxidation M + Acetyl peptide N-term).
        max_var: PepQuery2 ``-maxVar`` — max variable modifications per peptide.
        jar_path: The PepQuery jar. Defaults to the one staged by
            ``scripts/setup/setup_databases.py pepquery``.
        java_bin: ``java`` binary (>= 11).  Defaults to system PATH.

    Returns:
        ``{gene: {validated_peptide: {hyperscore, pvalue, n_psms}}}``.  Empty
        dict (with WARN) when the conda env is missing or the subprocess fails —
        callers hand this into ``MassSpecModule`` which gracefully degrades
        ``pepquery_run`` to False.
    """
    if not peptides_by_gene:
        logger.info("precompute_pepquery: no peptides to validate")
        return {}

    # Deduplicate peptides while remembering which gene(s) each came from.
    peptide_to_genes: dict[str, set[str]] = {}
    for gene, peps in peptides_by_gene.items():
        for pep in peps:
            peptide_to_genes.setdefault(pep, set()).add(gene)

    peptides_sorted = sorted(peptide_to_genes)
    logger.info(
        "precompute_pepquery: %d unique peptides across %d genes "
        "(datasets=%s, db=%s)",
        len(peptides_sorted),
        len(peptides_by_gene),
        ",".join(datasets),
        reference_db,
    )

    jar = Path(jar_path)
    if not jar.exists():
        logger.warning(
            "precompute_pepquery: jar not found at %s — run "
            "`python scripts/setup/setup_databases.py pepquery` first",
            jar,
        )
        return {}

    if shutil.which(java_bin) is None:
        logger.warning(
            "precompute_pepquery: %r not on PATH — install openjdk >= 11",
            java_bin,
        )
        return {}

    _SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    tmpdir = Path(tempfile.mkdtemp(prefix="pepquery_", dir=_SCRATCH_ROOT))
    try:
        peptides_file = tmpdir / "peptides.txt"
        outdir = tmpdir / "out"
        outdir.mkdir()
        with open(peptides_file, "w") as fh:
            fh.write("\n".join(peptides_sorted) + "\n")

        cmds = [
            pepquery_command(
                peptides_file, dataset, outdir, reference_db=reference_db, fix_mods=fix_mods,
                var_mods=var_mods, max_var=max_var, jar=jar, java_bin=java_bin,
            )
            for dataset in datasets
        ]
        for cmd in cmds:
            logger.info("precompute_pepquery: %s", " ".join(cmd))
            try:
                proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
                if proc.stdout:
                    logger.info("pepquery stdout (tail):\n%s", proc.stdout[-1000:])
                if proc.stderr:
                    logger.info("pepquery stderr (tail):\n%s", proc.stderr[-1000:])
            except subprocess.CalledProcessError as exc:
                logger.error(
                    "precompute_pepquery: pepquery exited %d. stderr=%s",
                    exc.returncode,
                    (exc.stderr or "")[-1000:],
                )
                return {}

        validated_peptides = _parse_pepquery_output(outdir)
        logger.info(
            "precompute_pepquery: %d / %d peptides validated",
            len(validated_peptides),
            len(peptides_sorted),
        )

        return _regroup_by_gene(validated_peptides, peptide_to_genes)
    finally:
        # Always remove the scratch tree — even on exception or early return.
        # Leaving it (especially under the old ``dir="."`` repo root) is how
        # orphaned multi-hundred-MB ``pepquery_*`` dirs accumulated.
        shutil.rmtree(tmpdir, ignore_errors=True)


def _regroup_by_gene(
    validated: dict[str, dict[str, Any]], peptide_to_genes: dict[str, set[str]]
) -> dict[str, dict[str, dict[str, Any]]]:
    """Map ``validated`` peptides back to ``{gene: {peptide: psm_metrics}}``.

    Every gene that had peptides submitted to PepQuery2 is present in the
    output — with an empty dict if none of its peptides matched a confident
    spectrum. This lets :class:`MassSpecModule` distinguish "PepQuery ran but
    found no MS evidence" (the gene IS in the dict, validated count is 0)
    from "PepQuery never queried this gene" (the gene is NOT in the dict).
    Without this guarantee, queried-but-unvalidated genes look identical to
    unqueried ones and D3 incorrectly reports ``None`` instead of ``False``.
    """
    out: dict[str, dict[str, dict[str, Any]]] = {}
    # Initialize every queried gene with an empty dict so it shows up in the
    # output even when PepQuery validated zero of its peptides.
    for genes in peptide_to_genes.values():
        for gene in genes:
            out.setdefault(gene, {})
    for pep, metrics in validated.items():
        for gene in peptide_to_genes.get(pep, ()):
            out[gene][pep] = metrics
    return out


