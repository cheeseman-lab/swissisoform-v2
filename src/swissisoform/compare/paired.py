"""Paired comparison engine for canonical vs. isoform analysis.

Compares a scalar measurement between the isoform-unique and shared regions.
"""

from __future__ import annotations


class PairedComparison:
    """Static methods for canonical-vs-isoform paired comparisons."""

    @staticmethod
    def compare_scalar_regions(unique_value: float, shared_value: float) -> dict:
        """Compare scalar measurements between unique and shared regions.

        Args:
            unique_value: Measurement in the isoform-unique region.
            shared_value: Measurement in the shared region.

        Returns:
            Dict with 'unique', 'shared', 'ratio', and 'enriched' keys.
            ``ratio`` is ``None`` when ``shared_value`` is zero (no
            JSON-representable quotient).

        ``enriched`` is only a meaningful "unique > shared" boolean for
        non-negative metrics (counts, fractions, lengths, magnitudes). For
        metrics that can cross zero (gravy hydropathy, Top-IDP disorder), a
        ratio doesn't preserve the sign-relationship — e.g. unique=+0.2 /
        shared=-0.3 yields a negative ratio that is neither "depleted" nor
        "enriched". In those cases ``enriched`` is ``None`` (and ``ratio``
        is still emitted as a number for the curious, just not flagged).
        """
        ratio: float | None
        if shared_value == 0:
            # A zero shared denominator has no JSON-representable ratio
            # (``inf`` breaks the Flask viewer); report it as ``None``.
            ratio = None
        else:
            ratio = unique_value / shared_value
        # Sign-aware: only call it "enriched" when both inputs are non-negative
        # AND the shared denominator is non-zero (no inf comparisons).
        if unique_value < 0 or shared_value <= 0:
            enriched: bool | None = None
        else:
            enriched = ratio > 1.0
        return {
            "unique": unique_value,
            "shared": shared_value,
            "ratio": ratio,
            "enriched": enriched,
        }
