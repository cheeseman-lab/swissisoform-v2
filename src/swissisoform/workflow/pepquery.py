"""PepQuery as its own stage: one search per peptide chunk and dataset, then one collect.

``search`` runs the same command ``precompute_pepquery`` builds (same flags via
:func:`~swissisoform.evidence.d3_mass_spec.massspec.pepquery_search_flags`), with
``-cpu`` set and PepQuery's full log kept. It has no result cache: the stage is
computed fresh for each campaign. ``collect`` aggregates every search's
``psm_rank.txt`` into ``{peptide: {hyperscore, pvalue, n_psms}}``, which is the
same aggregation one pooled search gives.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path

from swissisoform.config import ScoringConfig
from swissisoform.evidence.d3_mass_spec.massspec import (
    DEFAULT_PEPQUERY_JAR,
    _pepquery_local_library_dirs,
    parse_psm_rank_files,
    pepquery_search_flags,
)
from swissisoform.io.atomic import atomic_write

logger = logging.getLogger(__name__)

LOG_NAME = "pepquery.log"


def search(
    peptides: Path,
    dataset: str,
    out: Path,
    *,
    cpu: int | None = None,
    java_bin: str = "java",
    scoring: ScoringConfig | None = None,
) -> Path:
    """Search one peptide file against one dataset; output under ``<out>/<dataset>/``."""
    from swissisoform.runner import _pepquery_reference_db

    scoring = scoring or ScoringConfig()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if not Path(peptides).read_text().strip():
        logger.info("pepquery search: %s is empty, nothing to search", peptides)
        return out
    if not DEFAULT_PEPQUERY_JAR.exists():
        raise FileNotFoundError(f"PepQuery jar not found at {DEFAULT_PEPQUERY_JAR}")
    if shutil.which(java_bin) is None:
        raise FileNotFoundError(f"{java_bin!r} not on PATH (PepQuery needs java >= 11)")

    flags = pepquery_search_flags(
        Path(peptides),
        _pepquery_reference_db(),
        fix_mods=scoring.pepquery_fix_mods,
        var_mods=scoring.pepquery_var_mods,
        max_var=scoring.pepquery_max_var,
        cpu=cpu,
    )
    local = _pepquery_local_library_dirs(dataset)
    if local:
        (library,) = local
        source = ["-ms", str(library), "-o", str(out / library.name)]
    else:
        source = ["-b", dataset, "-o", str(out)]
    cmd = [java_bin, "-jar", str(DEFAULT_PEPQUERY_JAR), *source, *flags]
    logger.info("pepquery search: %s", " ".join(cmd))
    with open(out / LOG_NAME, "w") as log:
        log.write(" ".join(cmd) + "\n")
        log.flush()
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    return out


def collect(search_dirs: list[Path], out: Path) -> int:
    """Aggregate every search's confident PSMs into one ``{peptide: metrics}`` JSON."""
    rank_files = sorted(
        p
        for d in search_dirs
        for p in Path(d).glob("*/psm_rank.txt")
        if p.parent.name != "database"
    )
    validated = parse_psm_rank_files(rank_files) if rank_files else {}
    text = json.dumps(validated, sort_keys=True) + "\n"
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(out, lambda tmp: tmp.write_text(text))
    logger.info(
        "pepquery collect: %d psm_rank files -> %d validated peptides -> %s",
        len(rank_files), len(validated), out,
    )
    return len(validated)


__all__ = ["collect", "search"]
