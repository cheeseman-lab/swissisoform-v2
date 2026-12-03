"""The ribotish start-list connector (``io/starts.py``) on a two-gene release cut.

``tests/fixtures/starts/`` is SH3BP4 + GSTT2 cut from the v50 release
(``release.json["fixture_of"]`` names the source), chosen because together they
hold every case the connector resolves:

* ``ENST00000484097.1`` (SH3BP4): a start on a non-coding transcript with no
  Annotated row anywhere — dropped;
* ``ENST00000392011.7`` (SH3BP4): its canonical is called in U2OS (a
  ``references.parquet`` row) and imputed in CM, the two differing only in the
  ORF's 3' end — folded into one;
* ``ENST00000634759.1`` (GSTT2): canonical called in four lines, imputed in CM
  with a different protein (244 vs 195 aa) — the called one is kept;
* ``chr2:235035002:+:ATG`` and ``chr22:23980197:+:ATG``: one start chosen on
  different transcripts in different lines — separate rows, as before.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from swissisoform.assembly import assemble_genes
from swissisoform.io.starts import LINE_METRICS, load_starts

FIXTURE = Path(__file__).parent / "fixtures" / "starts"
KEY = ["Symbol", "Tid", "GenomePos", "StartCodon"]


@pytest.fixture(scope="module")
def loaded():
    return load_starts(FIXTURE)


def _row(frame, tid, genome_pos):
    rows = frame[(frame["Tid"] == tid) & (frame["GenomePos"] == genome_pos)]
    assert len(rows) == 1, rows
    return rows.iloc[0]


def test_one_row_per_start_and_every_line_has_its_columns(loaded) -> None:
    frame = loaded.frame
    assert not frame.duplicated(KEY).any()
    for line in json.loads((FIXTURE / "release.json").read_text())["lines"]:
        assert f"present_{line}" in frame.columns
        for metric in LINE_METRICS:
            assert f"{line}_{metric}" in frame.columns


def test_a_transcript_without_a_canonical_is_dropped(loaded) -> None:
    assert "ENST00000484097.1" not in set(loaded.frame["Tid"])
    assert loaded.provenance["n_dropped_no_canonical"] == {"rows": 1, "transcripts": 1}


def test_an_imputed_canonical_folds_into_the_called_one(loaded) -> None:
    frame = loaded.frame
    canon = frame[(frame["Tid"] == "ENST00000392011.7") & (frame["RecatTISType"] == "Annotated")]
    assert len(canon) == 1
    row = canon.iloc[0]
    assert row["GenomePos"] == "chr2:235035002-235053816:+"  # the called span
    assert row["present_U2OS"] and row["present_CM"]
    assert row["U2OS_Role"] == "reference" and row["CM_Role"] == "start"
    assert not row["U2OS_Imputed"] and row["CM_Imputed"]
    assert row["CM_TISCounts"] == 0  # the imputed line keeps its own (empty) reads


def test_the_called_protein_wins_over_a_different_imputed_one(loaded) -> None:
    frame = loaded.frame
    canon = frame[(frame["Tid"] == "ENST00000634759.1") & (frame["RecatTISType"] == "Annotated")]
    assert len(canon) == 1
    assert canon.iloc[0]["AALen"] == 195
    assert loaded.provenance["n_imputed_folded_into_called"]["protein_changed"] == 1


def test_one_start_on_two_transcripts_stays_two_rows(loaded) -> None:
    frame = loaded.frame
    on_site = frame[frame["GenomePos"].str.startswith("chr2:235035002-")]
    assert set(on_site["Tid"]) == {"ENST00000344528.9", "ENST00000392011.7"}


def test_initiation_efficiency_is_ribotish_s(loaded) -> None:
    row = _row(loaded.frame, "ENST00000392011.7", "chr2:234952075-234995351:+")
    assert row["CM_InitiationEfficiency"] == pytest.approx(0.044355, rel=1e-4)


def test_a_line_subset_keeps_only_those_lines(loaded) -> None:
    sub = load_starts(FIXTURE, lines=["HeLa", "U2OS"]).frame
    assert {c for c in sub.columns if c.startswith("present_")} == {"present_HeLa", "present_U2OS"}
    assert sub[["present_HeLa", "present_U2OS"]].any(axis=1).all()


def test_the_frame_assembles(loaded) -> None:
    genes = assemble_genes(loaded.frame)
    assert {g.gene_name for g in genes} == {"SH3BP4", "GSTT2"}
    tis = {s.transcript_id for g in genes for s in g.tis_sites}
    assert "ENST00000484097.1" not in tis


def test_provenance_names_the_release(loaded) -> None:
    prov = loaded.provenance
    assert prov["gencode"] == "v50"
    assert prov["md5"]["starts.parquet"]
    assert prov["selection"]["name"] == "swissisoform"


def _copy(tmp_path: Path) -> Path:
    out = tmp_path / "release"
    shutil.copytree(FIXTURE, out)
    return out


def test_another_gencode_release_is_refused(tmp_path: Path) -> None:
    out = _copy(tmp_path)
    release = json.loads((out / "release.json").read_text())
    release["gencode"] = "v49"
    (out / "release.json").write_text(json.dumps(release))
    with pytest.raises(ValueError, match="GENCODE"):
        load_starts(out)


def test_a_table_that_changed_after_release_is_refused(tmp_path: Path) -> None:
    out = _copy(tmp_path)
    release = json.loads((out / "release.json").read_text())
    release["files"]["starts.parquet"] = "0" * 32
    (out / "release.json").write_text(json.dumps(release))
    with pytest.raises(ValueError, match="md5"):
        load_starts(out)


def test_an_unknown_line_is_refused() -> None:
    with pytest.raises(ValueError, match="not in the release"):
        load_starts(FIXTURE, lines=["HeLa", "Jurkat"])
