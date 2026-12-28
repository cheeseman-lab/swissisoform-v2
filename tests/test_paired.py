"""Tests for the PairedComparison engine."""

from __future__ import annotations

from swissisoform.compare.paired import PairedComparison


class TestCompareScalarRegions:
    """Tests for compare_scalar_regions."""

    def test_enriched(self) -> None:
        result = PairedComparison.compare_scalar_regions(10.0, 5.0)
        assert result["ratio"] == 2.0
        assert result["enriched"] is True

    def test_depleted(self) -> None:
        result = PairedComparison.compare_scalar_regions(3.0, 10.0)
        assert result["ratio"] == 0.3
        assert result["enriched"] is False

    def test_equal(self) -> None:
        result = PairedComparison.compare_scalar_regions(5.0, 5.0)
        assert result["ratio"] == 1.0
        assert result["enriched"] is False

    def test_zero_shared_nonzero_unique(self) -> None:
        """shared=0 makes the ratio undefined for "enrichment" purposes → None."""
        result = PairedComparison.compare_scalar_regions(5.0, 0.0)
        assert result["ratio"] is None
        assert result["enriched"] is None

    def test_zero_both(self) -> None:
        """Both zero → ratio undefined (None), and enrichment can't be called → None."""
        result = PairedComparison.compare_scalar_regions(0.0, 0.0)
        assert result["ratio"] is None
        assert result["enriched"] is None

    def test_sign_changing_negative_unique_returns_none(self) -> None:
        """Negative unique (e.g. gravy in the extension) → enrichment undefined."""
        result = PairedComparison.compare_scalar_regions(-0.2, 0.3)
        assert result["enriched"] is None

    def test_sign_changing_negative_shared_returns_none(self) -> None:
        """Negative shared (e.g. disorder Top-IDP scale) → enrichment undefined."""
        result = PairedComparison.compare_scalar_regions(0.4, -0.1)
        assert result["enriched"] is None

    def test_values_preserved(self) -> None:
        result = PairedComparison.compare_scalar_regions(7.5, 2.5)
        assert result["unique"] == 7.5
        assert result["shared"] == 2.5
