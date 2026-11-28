"""Spliced-mRNA reconstruction, kept for external start sites.

Source-transcript resolution moved to ribotish with the rest of the start
filtering (``io/starts.py``). What stays is :mod:`~swissisoform.sourceresolve.mrna`,
which ``io/external_tis.py`` uses to place starts that ribotish never saw.
"""

from swissisoform.sourceresolve.mrna import (
    TisWindow,
    build_transcript_mrna,
    extract_tis_window,
    start_codon_index,
)

__all__ = [
    "TisWindow",
    "build_transcript_mrna",
    "extract_tis_window",
    "start_codon_index",
]
