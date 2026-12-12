"""The colabfold-cuda fold backends, against a fake program that writes its three files per line.

The fake mimics the binary's batch contract (``<out> --sequence=<SEQ>`` lines; per
fold ``fold.cif``, ``fold_confidences.json``, ``fold_summary_confidences.json``;
``Error (line N, <out>): ...`` for a line it gives up on). Env vars steer it:
``FAKE_FAIL`` / ``FAKE_SILENT`` (a sequence to report as failed / to skip quietly),
``FAKE_DIE_AFTER`` (stop with exit 1 after N folds); every call is logged to
``FAKE_CALLS``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from swissisoform.hashing import protein_hash
from swissisoform.structure import cli, colabfold
from swissisoform.structure.compare import compare_structures
from swissisoform.structure.fold import backend_dir, cache_path, load_cache, precompute_fold
from swissisoform.structure.sse import annotate_sse

FAKE = r"""
import json, os, shlex, sys

args = sys.argv[1:]
with open(os.environ["FAKE_CALLS"], "a") as fh:
    fh.write(" ".join(args) + "\n")
batch = next((a.split("=", 1)[1] for a in args if a.startswith("--batch=")), None)
if batch:
    lines = [shlex.split(t) for t in open(batch) if t.strip()]
else:  # one fold: --sequence=<SEQ> --out=<path>
    one = {a.split("=", 1)[0]: a for a in args}
    if one["--sequence"].split("=", 1)[1] == os.environ.get("FAKE_FAIL"):
        print("Error: cannot featurise", file=sys.stderr)
        sys.exit(1)
    lines = [[one["--out"].split("=", 1)[1], one["--sequence"]]]
die_after = int(os.environ.get("FAKE_DIE_AFTER", "-1"))
for k, words in enumerate(lines, start=1):
    if k - 1 == die_after:
        print("Error: the fold stopped before every line of the batch was folded", file=sys.stderr)
        sys.exit(1)
    out, seq = words[0], words[1].split("=", 1)[1]
    if seq == os.environ.get("FAKE_FAIL"):
        print(f"Error (line {k}, {out}): cannot featurise {seq}")
        continue
    if seq == os.environ.get("FAKE_SILENT"):
        continue
    n = len(seq)
    tok = [50.0 + i for i in range(n)]
    rows = []
    for i in range(n):
        for j, (name, el) in enumerate((("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O"))):
            b = tok[i] + (5.0 if name == "CA" else -5.0 / 3)
            x, y, z = 3.8 * i + 0.5 * j, 1.0 * (i % 2) + 0.3 * j, 0.2 * j
            rows.append(f"ATOM {len(rows) + 1} {el} {name} . GLY A 1 {i + 1} ? "
                        f"{x:.3f} {y:.3f} {z:.3f} 1.00 {b:.2f} {i + 1} A 1")
    head = ["data_fold", "#", "loop_"] + ["_atom_site." + c for c in (
        "group_PDB id type_symbol label_atom_id label_alt_id label_comp_id label_asym_id "
        "label_entity_id label_seq_id pdbx_PDB_ins_code Cartn_x Cartn_y Cartn_z occupancy "
        "B_iso_or_equiv auth_seq_id auth_asym_id pdbx_PDB_model_num").split()]
    open(out, "w").write("\n".join(head + rows + ["#"]) + "\n")
    stem = out[:-4]
    pae = [[round(abs(i - j) * 1.5 + 0.25, 2) for j in range(n)] for i in range(n)]
    conf = {"pae": pae, "token_plddts": tok}
    if os.environ.get("FAKE_ATOM_PLDDT"):
        conf = {"pae": pae, "atom_plddts": [float(r.split()[14]) for r in rows]}
    json.dump(conf, open(stem + "_confidences.json", "w"))
    json.dump({"ptm": 0.4321, "iptm": None, "mean_plddt": 60.0},
              open(stem + "_summary_confidences.json", "w"))
    print(f"folded {out}")
"""

SEQS = {"a": "MAEGSAAVKL", "b": "MKTAYIAKQRQISFVKSHFSRQ", "c": "MGGRGSYGGG"}


@pytest.fixture
def fake(tmp_path: Path, monkeypatch) -> Path:
    src = tmp_path / "src"
    src.mkdir()
    for name in ("cf-ef2", "cf-af3", "cf-af2"):
        exe = src / name
        exe.write_text(f"#!{sys.executable}\n{FAKE}")
        exe.chmod(0o755)
    monkeypatch.setenv("FAKE_CALLS", str(tmp_path / "calls.log"))
    return src


def _calls(tmp_path: Path) -> list[str]:
    log = tmp_path / "calls.log"
    return log.read_text().splitlines() if log.exists() else []


def _fold(
    tmp_path: Path, src: Path, seqs: dict[str, str] = SEQS, backend: str = "ef2-fast"
) -> dict:
    return precompute_fold(
        seqs,
        backend=backend,
        cache_dir=tmp_path / "cache",
        source_dir=src,
        weights_dir=tmp_path / "weights",
    )


def test_cache_dir_names_the_model_and_revision():
    assert backend_dir("ef2-fast") == "colabfold-ef2-fast@5445ace"
    assert backend_dir("boltz2") == "colabfold-boltz2@5445ace"
    assert backend_dir("ef2-fast") != backend_dir("esmfold2")


def test_entries_have_the_esm_backend_format(tmp_path, fake):
    res = _fold(tmp_path, fake)
    assert len(res) == 3
    seq = SEQS["b"]
    n = len(seq)
    entry = load_cache(protein_hash(seq), tmp_path / "cache", "ef2-fast")
    root = tmp_path / "cache" / "colabfold-ef2-fast@5445ace"
    assert entry["base_dir"] == root / protein_hash(seq)

    conf = entry["confidence"]
    assert conf["plddt"] == pytest.approx([(50.0 + i) / 100 for i in range(n)])
    assert conf["ptm"] == 0.4321 and conf["iptm"] is None
    m = entry["metrics"]
    assert m["status"] == "ok" and m["backend"] == "ef2-fast" and m["length"] == n
    assert m["plddt_mean"] == pytest.approx(np.mean(conf["plddt"]))

    pae = np.load(entry["pae_path"])
    assert pae.shape == (n, n) and pae.dtype == np.float16
    assert float(pae[0, 3]) == pytest.approx(4.75, abs=1e-2)

    # Every atom's B-factor is its residue's pLDDT (the per-atom CA value is not kept).
    from biotite.structure.io.pdbx import CIFFile, get_structure

    atoms = get_structure(CIFFile.read(str(entry["cif_path"])), model=1, extra_fields=["b_factor"])
    assert np.allclose(atoms.b_factor, 50.0 + atoms.res_id - 1)

    # The readers take the entry as they take an esm-package one.
    assert annotate_sse(entry["cif_path"]) is not None
    other = load_cache(protein_hash(SEQS["a"]), tmp_path / "cache", "ef2-fast")
    pytest.importorskip("tmtools")
    cmp = compare_structures(other["cif_path"], entry["cif_path"], orf_type="extended")
    assert cmp["tm_score"] is not None


def test_one_batch_call_with_the_esm_settings(tmp_path, fake):
    _fold(tmp_path, fake)
    calls = _calls(tmp_path)
    assert len(calls) == 1
    for flag in (
        "--model=ef2-fast",
        "--seed=0",
        "--passes=9",
        "--steps=100",
        "--no-fp8",
        f"--weights-dir={tmp_path / 'weights'}",
    ):
        assert flag in calls[0].split()
    # Cached now: a rerun starts no process. The batch's staging dir is gone.
    _fold(tmp_path, fake)
    assert len(_calls(tmp_path)) == 1
    assert not list((tmp_path / "cache" / backend_dir("ef2-fast")).glob(".batch-*"))


def test_a_reported_failure_is_cached_as_failed(tmp_path, fake, monkeypatch):
    monkeypatch.setenv("FAKE_FAIL", SEQS["b"])
    res = _fold(tmp_path, fake)
    bad = res[protein_hash(SEQS["b"])]["metrics"]
    assert bad["status"] == "failed" and "cannot featurise" in bad["error"]
    assert res[protein_hash(SEQS["a"])]["metrics"]["status"] == "ok"


def test_a_missing_output_is_failed_not_folded(tmp_path, fake, monkeypatch):
    monkeypatch.setenv("FAKE_SILENT", SEQS["c"])
    res = _fold(tmp_path, fake)
    m = res[protein_hash(SEQS["c"])]["metrics"]
    assert m["status"] == "failed" and m["plddt_mean"] is None
    assert res[protein_hash(SEQS["c"])]["cif_path"] is None


def test_a_dead_process_caches_what_finished_and_raises(tmp_path, fake, monkeypatch):
    monkeypatch.setenv("FAKE_DIE_AFTER", "1")
    with pytest.raises(RuntimeError, match="left uncached"):
        _fold(tmp_path, fake)
    cache = tmp_path / "cache"
    assert load_cache(protein_hash(SEQS["a"]), cache, "ef2-fast")["metrics"]["status"] == "ok"
    assert load_cache(protein_hash(SEQS["b"]), cache, "ef2-fast") is None
    assert load_cache(protein_hash(SEQS["c"]), cache, "ef2-fast") is None


def test_too_long_never_reaches_the_binary(tmp_path, fake):
    res = precompute_fold(
        {"x": "M" * 40}, backend="ef2-fast", cache_dir=tmp_path, max_seq_len=20, source_dir=fake
    )
    assert res[protein_hash("M" * 40)]["metrics"]["status"] == "too_long"
    assert _calls(tmp_path) == []


def test_a_missing_binary_names_the_setup_step(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_colabfold.sh ef2"):
        _fold(tmp_path, tmp_path / "no-such-checkout")
    assert not any(
        cache_path(tmp_path / "cache", "ef2-fast", protein_hash(s)).exists() for s in SEQS.values()
    )


def test_cli_reports_a_missing_binary(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(colabfold, "SOURCE_DIR", tmp_path / "no-such-checkout")
    fasta = tmp_path / "p.fa"
    fasta.write_text(">a\nMAEGSAAVKL\n")
    rc = cli.main([str(fasta), "--backend", "ef2-fast", "--cache-dir", str(tmp_path / "cache")])
    assert rc == 2
    assert "build_colabfold.sh" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("model", "binary", "flag"),
    [
        ("boltz2", "cf-af3", "--model=boltz2"),
        ("chai1", "cf-af3", "--model=chai1"),
    ],
)
def test_the_model_selects_its_binary(tmp_path, fake, model, binary, flag):
    for other in {"cf-ef2", "cf-af3", "cf-af2"} - {binary}:
        (fake / other).unlink()
    res = _fold(tmp_path, fake, backend=model)
    assert all(e["metrics"]["status"] == "ok" for e in res.values())
    words = _calls(tmp_path)[0].split()
    assert "--seed=0" in words and "--search" not in words
    assert flag is None or flag in words
    entry = load_cache(protein_hash(SEQS["a"]), tmp_path / "cache", model)
    assert entry["base_dir"].parent.name == f"colabfold-{model}@5445ace"
    assert entry["metrics"]["backend"] == model


def test_residue_plddt_is_pooled_from_atoms_without_token_values(tmp_path, fake, monkeypatch):
    monkeypatch.setenv("FAKE_ATOM_PLDDT", "1")
    seq = SEQS["a"]
    _fold(tmp_path, fake, {"a": seq}, backend="boltz2")
    entry = load_cache(protein_hash(seq), tmp_path / "cache", "boltz2")
    # The fake's four atoms per residue average to the token value: 50 + i.
    expected = [(50.0 + i) / 100 for i in range(len(seq))]
    assert entry["confidence"]["plddt"] == pytest.approx(expected)


def test_a_model_without_batch_runs_one_process_per_protein(tmp_path, fake, monkeypatch):
    monkeypatch.setenv("FAKE_FAIL", SEQS["b"])
    res = _fold(tmp_path, fake, backend="af2")
    calls = _calls(tmp_path)
    assert len(calls) == len(SEQS) and not any("--batch=" in c for c in calls)
    status = {k: res[protein_hash(s)]["metrics"]["status"] for k, s in SEQS.items()}
    assert status == {"a": "ok", "b": "failed", "c": "ok"}


def test_every_process_failing_caches_nothing(tmp_path, fake, monkeypatch):
    monkeypatch.setenv("FAKE_FAIL", SEQS["a"])
    with pytest.raises(RuntimeError):
        _fold(tmp_path, fake, {"a": SEQS["a"]}, backend="af2")
    assert load_cache(protein_hash(SEQS["a"]), tmp_path / "cache", "af2") is None


def test_a_campaign_fold_model_reaches_every_reader_config() -> None:
    from swissisoform.references import build_config
    from swissisoform.structure.fold import DEFAULT_BACKEND

    assert build_config().structure.backend == DEFAULT_BACKEND
    assert build_config(fold_model="boltz2").structure.backend == "boltz2"
