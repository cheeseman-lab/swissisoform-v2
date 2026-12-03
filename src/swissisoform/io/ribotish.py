"""Ribo-TISH's ``GenomePos`` format (``chrom:lo-hi:strand``).

Reading and filtering Ribo-TISH output moved to the ribotish repo; the start list
arrives through ``io/starts.py``. The position format is still Ribo-TISH's.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def parse_genome_pos(genome_pos: str) -> tuple[str, int, int, str]:
    """Parse a Ribo-TISH GenomePos string into components.

    Args:
        genome_pos: Genome position string in the format
            ``"chr1:944693-959240:-"``.

    Returns:
        Tuple of (chromosome, start, end, strand).

    Raises:
        ValueError: If the string cannot be parsed.
    """
    try:
        chrom, coords, strand = genome_pos.rsplit(":", maxsplit=2)
        start_str, end_str = coords.split("-")
        return chrom, int(start_str), int(end_str), strand
    except (ValueError, AttributeError) as exc:
        raise ValueError(
            f"Cannot parse GenomePos '{genome_pos}'; expected format 'chr:start-end:strand'"
        ) from exc
