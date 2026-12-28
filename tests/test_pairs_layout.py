"""#81: which paired columns ``pairs`` keeps, how it is written, and keyed layer reads."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from swissisoform.io import pairs as P
from swissisoform.layers import LayerStore
from swissisoform.layers import store as store_mod


@pytest.mark.parametrize(
    ("column", "where"),
    [
        # Protein-module results on either side live in prot_annot.
        ("canonical_biophysics_pI", "prot_annot"),
        ("isoform_localization_deeploc_prob_nucleus", "prot_annot"),
        ("isoform_motifs_hits", "prot_annot"),
        ("canonical_interproscan_summary", "prot_annot"),
        ("isoform_stability_psi", "prot_annot"),
        # The comparator's copies of those side values.
        ("cmp_localization_deeploc_prediction_canonical", "copy"),
        ("cmp_stability_nterm_isoform", "copy"),
        # The gene's variant list and its summaries.
        ("canonical_clinical_hits", "variants"),
        ("isoform_clinical_summary", "variants"),
        # Everything about the pair stays: compare, site modules, the canonical start site.
        ("cmp_localization_deeploc_prediction_changed", "pairs"),
        ("cmp_biophysics_gravy_delta", "pairs"),
        ("cmp_biophysics_gravy_ratio", "pairs"),
        ("cmp_motifs_hits_in_diff_region", "pairs"),
        ("isoform_variant_intersection_hits", "pairs"),
        ("isoform_structure_sse_all_elements", "pairs"),
        ("canonical_massspec_hits", "pairs"),
        ("canonical_expr_HeLa_cpm", "pairs"),
        ("canonical_initiation_context_kozak_context", "pairs"),
        ("canonical_conservation_phylop_tis", "pairs"),
        ("canonical_per_tid_length", "pairs"),
        ("canonical_hash", "pairs"),
        ("orf_exons", "pairs"),
        ("isoform_tags_states", "pairs"),
    ],
)
def test_disposition(column: str, where: str) -> None:
    assert P.disposition(column) == where


def test_a_copy_names_the_side_column_it_copies() -> None:
    assert P.side_copy_of("cmp_targetp_targetp_prediction_isoform") == (
        "isoform_targetp_targetp_prediction",
        "isoform",
    )
    assert P.side_copy_of("cmp_structure_tm_score_isoform") is None  # not a protein module


def test_pairs_is_sorted_in_small_row_groups_with_a_page_index(tmp_path: Path) -> None:
    n = P.ROW_GROUP * 2 + 10
    rng = np.random.default_rng(0)
    order = rng.permutation(n)
    paired = pd.DataFrame(
        {
            "gene_name": [f"G{i // 7:04d}" for i in order],
            "tis_id": [f"t{i:05d}" for i in order],
            "protein_hash": [f"h{i}" for i in order],
            "canonical_biophysics_pI": rng.random(n),
            "cmp_biophysics_pI_delta": rng.random(n),
            "canonical_clinical_hits": [[{"variant_id": "v"}]] * n,
            "isoform_variant_intersection_hits": [[{"variant_id": "v", "pos": 1}]] * n,
        }
    )
    P.write_pairs(paired, tmp_path / "pairs.parquet")
    pf = pq.ParquetFile(tmp_path / "pairs.parquet")
    assert pf.schema_arrow.names == [
        "gene_name",
        "tis_id",
        "protein_hash",
        "cmp_biophysics_pI_delta",
        "isoform_variant_intersection_hits",
    ]
    assert pf.metadata.num_row_groups == 3
    assert all(
        pf.metadata.row_group(i).num_rows <= P.ROW_GROUP for i in range(pf.metadata.num_row_groups)
    )
    assert pf.metadata.row_group(0).column(0).has_offset_index
    back = pd.read_parquet(tmp_path / "pairs.parquet")
    assert list(back["tis_id"]) == sorted(back["tis_id"])
    want = paired.set_index("tis_id").loc[back["tis_id"], "cmp_biophysics_pI_delta"]
    assert np.array_equal(back["cmp_biophysics_pI_delta"].to_numpy(), want.to_numpy())


def test_keyed_rows_read_only_the_row_groups_that_hold_the_keys(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(store_mod, "_ROW_GROUP", 10)
    unit = LayerStore(tmp_path / "unit")
    keys = [f"k{i:03d}" for i in range(95)]
    rows = pd.DataFrame(
        {
            "key": [k for k in keys for _ in range(2)],
            "start": list(range(190)),
            "end": list(range(1, 191)),
            "type": "x",
            "name": "n",
            "score": None,
            "attrs": [{"i": i} for i in range(190)],
        }
    )
    unit.write_rows("m", "hits", "u0", rows.sample(frac=1, random_state=0))
    unit.consolidate(tmp_path / "all")
    whole = LayerStore(tmp_path / "all")
    keyed = LayerStore(tmp_path / "all")
    whole._table(next((tmp_path / "all" / "m" / "hits").glob("*.parquet")))  # forces whole reads
    reads = []
    real = pq.ParquetFile.read_row_groups

    def spy(self, groups, *a, **kw):
        reads.append(list(groups))
        return real(self, groups, *a, **kw)

    monkeypatch.setattr(pq.ParquetFile, "read_row_groups", spy)
    for wanted in (["k000"], ["k042", "k043", "k090"], ["absent"], keys):
        a = keyed.rows("m", "hits", wanted).reset_index(drop=True)
        b = whole.rows("m", "hits", wanted).reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b)
    # Key kNNN is rows 2N and 2N+1 of the sorted part, so group 2N // 10; an absent
    # key reads nothing, and every key reads every group.
    assert reads == [[0], [8, 18], list(range(19))]


def _campaign(tmp_path: Path) -> tuple[Path, pd.DataFrame]:
    """A campaign dir with pairs + prot_annot, and the wide frame they came from."""
    import json

    tmp_path.mkdir(parents=True, exist_ok=True)

    mods = {
        "h0": {
            "biophysics": {"pI": 5.5, "gravy": -0.1},
            "motifs": {"hits": [{"name": "A", "pos": 3, "end": 6}], "summary": {"A": 1}},
            "localization": {"deeploc_prediction": "Cytoplasm"},
        },
        "h1": {
            "biophysics": {"pI": 6.5, "gravy": 0.2},
            "motifs": {"hits": [], "summary": {"A": 0}},
            "localization": {"deeploc_prediction": "Nucleus"},
        },
        "h2": {
            "biophysics": {"pI": 7.5, "gravy": None},
            "motifs": {"hits": [{"name": "A", "pos": 1, "end": 4}], "summary": {"A": 1}},
            "localization": {"deeploc_prediction": "Cytoplasm"},
        },
    }
    rows = []
    for tis, h in (("t1", "h1"), ("t2", "h2")):
        row = {"gene_name": "G", "tis_id": tis, "protein_hash": h, "canonical_hash": "h0"}
        for side, key in (("canonical", "h0"), ("isoform", h)):
            for m, d in mods[key].items():
                for k, v in d.items():
                    row[f"{side}_{m}_{k}"] = v
        can, iso = (
            row["canonical_localization_deeploc_prediction"],
            row["isoform_localization_deeploc_prediction"],
        )
        row["cmp_localization_deeploc_prediction_changed"] = can != iso
        row["cmp_localization_deeploc_prediction_canonical"] = can
        row["cmp_localization_deeploc_prediction_isoform"] = iso
        row["cmp_biophysics_pI_delta"] = (
            row["isoform_biophysics_pI"] - row["canonical_biophysics_pI"]
        )
        rows.append(row)
    wide = pd.DataFrame(rows)
    P.write_pairs(wide, tmp_path / P.PAIRS_FILE)
    pd.DataFrame(
        {
            "protein_hash": list(mods),
            **{
                m: [json.dumps(mods[h][m]) for h in mods]
                for m in ("biophysics", "motifs", "localization")
            },
        }
    ).to_parquet(tmp_path / P.PROT_ANNOT_FILE)
    return tmp_path, wide


def test_load_paired_gives_back_every_wide_column(tmp_path: Path) -> None:
    campaign, wide = _campaign(tmp_path)
    got = P.load_paired(campaign)
    assert set(got.columns) == set(wide.columns)
    assert set(P.paired_column_names(campaign)) == set(wide.columns)
    for col in wide.columns:
        for x, y in zip(got[col], wide[col]):
            x = x.tolist() if isinstance(x, np.ndarray) else x
            if isinstance(x, list):
                x = [dict(e) for e in x]
            assert x == y or (pd.isna(x) and pd.isna(y)), (col, x, y)


def test_load_paired_projects(tmp_path: Path) -> None:
    campaign, wide = _campaign(tmp_path)
    cols = ["tis_id", "isoform_biophysics_pI", "cmp_localization_deeploc_prediction_canonical"]
    got = P.load_paired(campaign, cols)
    assert list(got.columns) == cols
    assert list(got["isoform_biophysics_pI"]) == [6.5, 7.5]
    assert list(got["cmp_localization_deeploc_prediction_canonical"]) == ["Cytoplasm"] * 2
    assert list(P.load_paired(campaign, ["gene_name"]).columns) == ["gene_name"]
    with pytest.raises(KeyError):
        P.load_paired(campaign, ["canonical_clinical_hits"])


def test_a_campaign_without_pairs_is_read_from_all_paired(tmp_path: Path) -> None:
    pd.DataFrame({"tis_id": ["t1"], "canonical_clinical_hits": [[{"v": 1}]]}).to_parquet(
        tmp_path / P.LEGACY_FILE
    )
    assert P.paired_file(tmp_path) == tmp_path / P.LEGACY_FILE
    assert list(P.load_paired(tmp_path).columns) == ["tis_id", "canonical_clinical_hits"]


def test_a_shard_joins_its_campaigns_prot_annot(tmp_path: Path) -> None:
    campaign, _ = _campaign(tmp_path / "out" / "camp")
    shard = tmp_path / "out" / "camp_shard_0"
    shard.mkdir()
    (campaign / P.PAIRS_FILE).rename(shard / P.PAIRS_FILE)
    assert P.prot_annot_for(shard / P.PAIRS_FILE) == campaign / P.PROT_ANNOT_FILE
    assert list(P.load_paired(shard, ["isoform_biophysics_pI"])["isoform_biophysics_pI"]) == [
        6.5,
        7.5,
    ]
