"""Mass spec as its own stage (PepQuery): a search per peptide chunk and dataset, then one collect.

``search`` runs the same command ``precompute_pepquery`` builds (built by
:func:`~swissisoform.evidence.d3_mass_spec.massspec.pepquery_command`), with
``-cpu`` set and PepQuery's full log kept. It has no result cache: the stage is
computed fresh for each campaign. ``collect`` aggregates every search's
``psm_rank.txt`` into ``{peptide: {hyperscore, pvalue, n_psms}}``, which is the
same aggregation one pooled search gives.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

from swissisoform.config import ScoringConfig
from swissisoform.evidence.d3_mass_spec.libraries import PEPQUERY_JAR
from swissisoform.evidence.d3_mass_spec.massspec import pepquery_command
from swissisoform.layers import LayerStore
from swissisoform.layers.massspec import MassSpec

logger = logging.getLogger(__name__)

LOG_NAME = "pepquery.log"


def search(
    peptides: Path,
    dataset: str,
    out: Path,
    *,
    cpu: int | None = None,
    memory_gb: int | None = None,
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
    if not PEPQUERY_JAR.exists():
        raise FileNotFoundError(f"PepQuery jar not found at {PEPQUERY_JAR}")
    if shutil.which(java_bin) is None:
        raise FileNotFoundError(f"{java_bin!r} not on PATH (PepQuery needs java >= 11)")

    cmd = pepquery_command(
        Path(peptides),
        dataset,
        out,
        reference_db=_pepquery_reference_db(),
        fix_mods=scoring.pepquery_fix_mods,
        var_mods=scoring.pepquery_var_mods,
        max_var=scoring.pepquery_max_var,
        cpu=cpu,
        memory_gb=memory_gb,
        java_bin=java_bin,
    )
    logger.info("pepquery search: %s", " ".join(cmd))
    with open(out / LOG_NAME, "w") as log:
        log.write(" ".join(cmd) + "\n")
        log.flush()
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    return out


def collect(search_dirs: list[Path], out: Path, catalog: Path | None = None) -> int:
    """Aggregate every search's confident PSMs into the ``massspec`` layers at *out*.

    ``psms`` (merged over datasets, what compare reads) and ``psms_by_dataset``;
    with *catalog*, also ``peptides`` for every catalog protein.
    """
    from swissisoform.workflow.catalog import Catalog

    Path(out).mkdir(parents=True, exist_ok=True)
    module = MassSpec()
    cat = Catalog.open(catalog) if catalog is not None else None
    n = module.write_layers(cat, search_dirs, LayerStore(out), module.part(None))
    logger.info("massspec collect: %d validated peptides -> %s", n, out)
    return n


__all__ = ["collect", "search"]
