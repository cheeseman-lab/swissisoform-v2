"""``hal2maf`` subprocess wrapper.

Each call invokes ``hal2maf`` for one genomic interval and returns the MAF
text, or ``None`` when the binary / HAL / query is unavailable. Graceful
degradation is deliberate: the Zoonomia HAL is 200–600 GB, so the module
must work on machines that don't have it and simply report
``status="not_run"``.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)


def hal2maf_available(hal2maf_binary: str = "hal2maf") -> bool:
    """Return True if *hal2maf_binary* is resolvable on ``PATH``."""
    return shutil.which(hal2maf_binary) is not None


def extract_tree(
    hal_path: str | Path,
    *,
    halstats_binary: str = "halStats",
    timeout: float = 60.0,
) -> str | None:
    """Run ``halStats --tree`` and return the Newick string.

    The HAL carries the Cactus species tree alongside the alignment; pulling
    it lets us rank species by phylogenetic depth from ``hg38`` without
    hand-maintaining clade tables. Returns ``None`` and logs a warning on
    any failure (missing binary, missing HAL, non-zero exit), so callers
    can fall back to a default depth map.

    Args:
        hal_path: Path to the Zoonomia HAL file.
        halstats_binary: Binary to invoke (default ``"halStats"``).
        timeout: Seconds before we abandon the subprocess.

    Returns:
        Newick tree string on success; ``None`` otherwise.
    """
    hal_path = Path(hal_path)
    if not hal_path.exists():
        logger.warning("HAL file not found: %s", hal_path)
        return None
    if shutil.which(halstats_binary) is None:
        logger.warning("halStats binary not on PATH (%s)", halstats_binary)
        return None

    cmd = [halstats_binary, "--tree", str(hal_path)]
    try:
        completed = subprocess.run(  # noqa: S603 — constrained inputs
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("halStats --tree failed: %s", exc)
        return None
    if completed.returncode != 0:
        logger.warning(
            "halStats --tree exit=%d stderr=%s",
            completed.returncode,
            completed.stderr.strip()[:200],
        )
        return None
    tree = completed.stdout.strip()
    return tree or None


def _hal2maf_cmd(
    hal_path: Path,
    chrom: str,
    start: int,
    length: int,
    ref_genome: str,
    hal2maf_binary: str,
    target_genomes: list[str] | None,
) -> list[str]:
    """The ``hal2maf`` argv for one interval."""
    # hal2maf v2.2 in the cactus v2.9.9 container takes space-separated
    # options only (``--refGenome X``, not ``--refGenome=X``); pass args
    # as separate list items.
    cmd = [
        hal2maf_binary,
        str(hal_path),
        "/dev/stdout",
        "--refGenome",
        ref_genome,
        "--refSequence",
        chrom,
        "--start",
        str(start),
        "--length",
        str(length),
        "--onlyOrthologs",
    ]
    if target_genomes:
        cmd += ["--targetGenomes", ",".join(target_genomes)]
    return cmd


def extract_maf(
    hal_path: str | Path,
    chrom: str,
    start: int,
    length: int,
    *,
    ref_genome: str = "Homo_sapiens",
    hal2maf_binary: str = "hal2maf",
    timeout: float = 600.0,
    target_genomes: list[str] | None = None,
) -> str | None:
    """Run ``hal2maf`` for a single interval and return the MAF text.

    First-touch of a new chromosome in the 241-way Zoonomia HAL loads
    per-sequence HDF5 metadata and can take ~90-120 s on networked
    storage; subsequent queries on the same chromosome complete in ~5-10 s
    once the kernel page cache is warm. The default timeout is generous
    to accommodate the cold path; raise it further for larger intervals.

    Args:
        hal_path: Path to the Zoonomia HAL file.
        chrom: Reference chromosome name (e.g. ``chr1``).
        start: 0-based start (plus strand).
        length: Number of reference bases to extract.
        ref_genome: Reference genome name in the HAL (default
            ``Homo_sapiens`` for the 241-mammal Cactus).
        hal2maf_binary: Binary to invoke.
        timeout: Seconds before we abandon the subprocess.
        target_genomes: If given, restrict the alignment to these genome
            names via ``--targetGenomes``. Projecting to a scored subset
            (~42 genomes) instead of all 241 is ~8x faster per query
            (benchmarked 4s warm vs 33s) and keeps queries under the timeout.

    Returns:
        Raw MAF text on success; ``None`` when the binary is missing, the
        HAL file doesn't exist, the subprocess fails, or the interval is
        empty. All failure modes log at ``warning`` level but never raise.
    """
    if length <= 0:
        return None
    hal_path = Path(hal_path)
    if not hal_path.exists():
        logger.warning("HAL file not found: %s", hal_path)
        return None
    if not hal2maf_available(hal2maf_binary):
        logger.warning("hal2maf binary not on PATH (%s)", hal2maf_binary)
        return None

    cmd = _hal2maf_cmd(hal_path, chrom, start, length, ref_genome, hal2maf_binary, target_genomes)
    try:
        completed = subprocess.run(  # noqa: S603 — inputs are constrained above
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("hal2maf failed for %s:%d+%d: %s", chrom, start, length, exc)
        return None
    if completed.returncode != 0:
        logger.warning(
            "hal2maf exit=%d for %s:%d+%d stderr=%s",
            completed.returncode,
            chrom,
            start,
            length,
            completed.stderr.strip()[:200],
        )
        return None
    return completed.stdout


def batch_wrapper(hal2maf_binary: str) -> Path | None:
    """The ``hal2maf-batch`` script beside *hal2maf_binary*, or ``None``."""
    sibling = Path(hal2maf_binary).with_name("hal2maf-batch")
    if sibling.parent == Path(".") or not sibling.is_file():
        return None
    return sibling


def extract_maf_batch(
    hal_path: str | Path,
    intervals: list[tuple[str, int, int]],
    *,
    ref_genome: str = "Homo_sapiens",
    hal2maf_binary: str = "hal2maf",
    timeout: float = 600.0,
    target_genomes: list[str] | None = None,
) -> list[str | None]:
    """Run ``extract_maf`` for each ``(chrom, start, length)`` in one container.

    Every interval gets the argv :func:`extract_maf` would give it, run by the
    ``hal2maf-batch`` wrapper inside a single ``singularity exec``, so the
    container starts once per batch instead of once per interval. When the
    batch wrapper is absent or fails to start, each interval goes through
    :func:`extract_maf`. *timeout* applies per interval.
    """

    def per_call() -> list[str | None]:
        return [
            extract_maf(
                hal_path,
                chrom,
                start,
                length,
                ref_genome=ref_genome,
                hal2maf_binary=hal2maf_binary,
                timeout=timeout,
                target_genomes=target_genomes,
            )
            for chrom, start, length in intervals
        ]

    wrapper = batch_wrapper(hal2maf_binary)
    hal_path = Path(hal_path)
    if (
        wrapper is None
        or len(intervals) < 2
        or any(length <= 0 for _, _, length in intervals)
        or not hal_path.exists()
        or not hal2maf_available(hal2maf_binary)
    ):
        return per_call()

    lines = [
        "\t".join(
            _hal2maf_cmd(
                hal_path, chrom, start, length, ref_genome, hal2maf_binary, target_genomes
            )[1:]
        )
        for chrom, start, length in intervals
    ]
    if any(("\n" in line) for line in lines):
        return per_call()
    with tempfile.TemporaryDirectory(prefix="hal2maf_batch_") as tmp:
        try:
            completed = subprocess.run(  # noqa: S603 — inputs are constrained above
                [str(wrapper), tmp],
                input="\n".join(lines) + "\n",
                capture_output=True,
                text=True,
                timeout=timeout * len(intervals),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            logger.warning("hal2maf batch of %d timed out: %s", len(intervals), exc)
            return [None] * len(intervals)
        except OSError as exc:
            logger.warning("hal2maf batch failed to start (%s); running per interval", exc)
            return per_call()
        if completed.returncode != 0:
            logger.warning(
                "hal2maf batch exit=%d stderr=%s; running per interval",
                completed.returncode,
                completed.stderr.strip()[:200],
            )
            return per_call()
        out: list[str | None] = []
        for i, (chrom, start, length) in enumerate(intervals):
            rc_file = Path(tmp) / f"{i}.rc"
            rc = int(rc_file.read_text().strip()) if rc_file.exists() else -1
            if rc != 0:
                err = Path(tmp) / f"{i}.err"
                logger.warning(
                    "hal2maf exit=%d for %s:%d+%d stderr=%s",
                    rc,
                    chrom,
                    start,
                    length,
                    err.read_text().strip()[:200] if err.exists() else "",
                )
                out.append(None)
                continue
            with open(Path(tmp) / f"{i}.maf") as fh:
                out.append(fh.read())
        return out
