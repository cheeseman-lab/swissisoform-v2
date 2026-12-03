"""Ribo-TISH's GenomePos format."""

from __future__ import annotations

import pytest

from swissisoform.io.ribotish import parse_genome_pos

# ---------------------------------------------------------------------------
# parse_genome_pos
# ---------------------------------------------------------------------------


class TestParseGenomePos:
    """Tests for parse_genome_pos helper."""

    def test_forward_strand(self):
        chrom, start, end, strand = parse_genome_pos("chr1:100-200:+")
        assert chrom == "chr1"
        assert start == 100
        assert end == 200
        assert strand == "+"

    def test_reverse_strand(self):
        chrom, start, end, strand = parse_genome_pos("chr1:944693-959240:-")
        assert chrom == "chr1"
        assert start == 944693
        assert end == 959240
        assert strand == "-"

    def test_chrX(self):
        chrom, start, end, strand = parse_genome_pos("chrX:5000-6000:+")
        assert chrom == "chrX"

    def test_invalid_format_raises(self):
        with pytest.raises((ValueError, IndexError)):
            parse_genome_pos("bad_string")
