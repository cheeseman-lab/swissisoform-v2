"""Provenance for the TIS population a run was computed over.

Scores and percentiles only mean something against the population behind them,
and that population is set by which ribotish release was read, which lines, and
what the connector dropped — none of which the parquet reveals. These tests pin
the record ``runner._write_population_sidecar`` writes from ``prepare``'s dict.
"""

from __future__ import annotations

import json
from pathlib import Path

from swissisoform.config import POPULATION_SIDECAR, ScoringConfig
from swissisoform.runner import RunSpec, _write_population_sidecar

STARTS_PROVENANCE = {
    "starts_dir": "/release",
    "run_id": "v50",
    "gencode": "v50",
    "fork_commit": "abc",
    "release_commit": "def",
    "selection": {"name": "swissisoform", "created": "2026-11-16", "md5": "960c"},
    "md5": {"starts.parquet": "34c3", "references.parquet": "0cd6"},
    "lines": ["HeLa", "K562"],
    "n_start_rows": 10,
    "n_reference_rows": 2,
    "n_dropped_no_canonical": {"rows": 3, "transcripts": 1},
    "n_imputed_folded_into_called": {"rows": 1, "protein_changed": 0},
    "n_tis": 7,
}


def spec(**kw) -> RunSpec:
    base = dict(
        gene_names=None, restricted_df=None, cell_lines=["HeLa", "K562"],
        min_cell_lines=1, skip=set(), run_name="probe", fasta_out=Path("/dev/null"),
    )
    base.update(kw)
    return RunSpec(**base)


def read_sidecar(tmp_path: Path, population: dict, cfg: object = None) -> dict:
    _write_population_sidecar(tmp_path, spec(), population, cfg)
    return json.loads((tmp_path / POPULATION_SIDECAR).read_text())


def test_records_which_release_was_read(tmp_path: Path) -> None:
    got = read_sidecar(tmp_path, {"starts": STARTS_PROVENANCE, "rows": 7})
    starts = got["starts"]
    assert starts["run_id"] == "v50" and starts["gencode"] == "v50"
    assert starts["md5"]["starts.parquet"] == "34c3"
    assert starts["selection"]["name"] == "swissisoform"


def test_records_what_the_connector_dropped(tmp_path: Path) -> None:
    got = read_sidecar(tmp_path, {"starts": STARTS_PROVENANCE, "rows": 7})
    assert got["starts"]["n_dropped_no_canonical"] == {"rows": 3, "transcripts": 1}


def test_external_rows_say_where_they_came_from(tmp_path: Path) -> None:
    source = {"source": "restricted_df (rows built outside the start list)"}
    got = read_sidecar(tmp_path, {"starts": source, "rows": 4})
    assert "outside the start list" in got["starts"]["source"]


def test_min_cell_lines_comes_from_the_run_config(tmp_path: Path) -> None:
    class Cfg:
        scoring = ScoringConfig()

    got = read_sidecar(tmp_path, {"starts": STARTS_PROVENANCE, "rows": 7}, Cfg())
    assert got["min_cell_lines"] == Cfg.scoring.min_cell_lines


def test_sidecar_is_valid_json_with_a_stable_shape(tmp_path: Path) -> None:
    got = read_sidecar(tmp_path, {"starts": STARTS_PROVENANCE, "rows": 7})
    for key in ("run_name", "written_utc", "cell_lines", "min_cell_lines", "starts", "rows"):
        assert key in got, f"missing {key}"
