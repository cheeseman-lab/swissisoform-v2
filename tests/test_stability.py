"""Stability module: the NumPy forward pass, and its parity with the trained model."""

from __future__ import annotations

import numpy as np
import pytest

from swissisoform.modules.stability import (
    NTERM_LEN,
    StabilityModule,
    forward,
    model_dir,
    tokenise,
)
from swissisoform.references import build_config

SEQS = [
    "MASTVRGQLLLSKEWQAPNTRHVYDFGKAM",
    "MRKLAAALLLLSKEWQAPNTRHVYDFGKAM",
    "MSSSSSSSSSSSSSSSSSSSSSSAAA",
    "MDEQLYKCPVWRTTGHIFNMLSAQW",
]

has_model = pytest.mark.skipif(
    not (model_dir() / "model.npz").exists(),
    reason="the stability ensemble is not provisioned (scripts/setup/build_stability_model.py)",
)


@pytest.fixture(scope="module")
def module() -> StabilityModule:
    return StabilityModule(build_config())


def test_tokenise_rejects_short_and_nonstandard():
    assert tokenise("MAST") is None
    assert tokenise("MASTVRGQLLLSKEWQAPNTRHX") is None  # X is not one of the 20
    tokens = tokenise(SEQS[0])
    assert tokens.shape == (1, NTERM_LEN)
    assert tokens.max() < 20


def test_missing_model_scores_none(tmp_path, monkeypatch):
    """An absent ensemble is 'not evaluable', not a crash."""
    monkeypatch.setattr("swissisoform.references.STABILITY_DIR", tmp_path)
    mod = StabilityModule(build_config())
    assert mod.available is False
    assert mod.annotate(SEQS[0]) == {"psi": None, "psi_spread": None, "nterm": None}


@has_model
def test_annotate_shape_and_range(module):
    out = module.annotate(SEQS[0])
    assert set(out) == {"psi", "psi_spread", "nterm"}
    assert 0.0 < out["psi"] < 7.0
    assert out["psi_spread"] >= 0.0
    assert out["nterm"] == SEQS[0][:NTERM_LEN]


@has_model
def test_short_sequence_is_not_evaluable(module):
    assert module.annotate("MASTVRG")["psi"] is None


@has_model
def test_trailing_stop_is_stripped(module):
    assert module.annotate(SEQS[0] + "*") == module.annotate(SEQS[0])


@has_model
def test_only_the_first_23_residues_matter(module):
    """The assay measured 23-mers; anything downstream must not move the score."""
    head = SEQS[0][:NTERM_LEN]
    assert module.annotate(head + "WWWWWWWWWW") == module.annotate(head + "AAAAAAAAAA")


@has_model
def test_n_end_rule_direction(module):
    """Residue 1 moves the prediction the way the N-end rule says it should.

    Not a tuned threshold: arginine is a primary type-1 destabilising residue and
    serine is stabilising, which is the most robust single fact in the assay. If
    this flips, the shipped weights are not the model that was evaluated.
    """
    body = SEQS[0][1:NTERM_LEN]
    assert module.annotate("R" + body)["psi"] < module.annotate("S" + body)["psi"]


@has_model
def test_matches_torch(module):
    """The NumPy forward pass reproduces the PyTorch model the weights came from.

    Inference is reimplemented in NumPy to keep torch out of the annotation
    environment, so nothing but this test stops the two from drifting apart.
    Skipped where torch is absent; run it in the ``[esm]`` environment.
    """
    torch = pytest.importorskip("torch")
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "setup"))
    from build_stability_model import Arch, PSITransformer

    manifest = module.manifest
    arch = Arch(d_model=manifest["d_model"], layers=manifest["layers"], heads=manifest["heads"])
    tokens = np.concatenate([tokenise(s) for s in SEQS])

    for i, weights in enumerate(module._members):
        model = PSITransformer(arch)
        model.load_state_dict({k: torch.tensor(v) for k, v in weights.items()})
        model.eval()
        with torch.inference_mode():
            expected = model(torch.tensor(tokens, dtype=torch.long)).numpy()
        got = forward(weights, tokens, manifest["heads"], manifest["layers"])
        assert np.allclose(got, expected, atol=1e-4), f"member {i} diverges from torch"


@has_model
def test_round_trips_through_layers(module, tmp_path):
    from swissisoform.layers.protein import Stability, write_module_layers
    from swissisoform.layers.shapes import NO_DATA, OK
    from swissisoform.layers.store import LayerStore

    today = {"scored": module.annotate(SEQS[0]), "short": module.annotate("MK")}
    store = LayerStore(tmp_path)
    write_module_layers("stability", today, store, "chunk_0")
    for key, value in today.items():
        assert Stability.from_layers(store, key, "") == value
    assert store.status("stability", "scalars", "scored") == OK
    assert store.status("stability", "scalars", "short") == NO_DATA


@has_model
def test_compare_reports_the_isoform_minus_canonical_delta(module):
    from swissisoform.compare.comparator import _scalar_deltas

    canonical, isoform = module.annotate(SEQS[0]), module.annotate(SEQS[1])
    deltas = _scalar_deltas(canonical, isoform)
    assert deltas["psi_delta"] == pytest.approx(isoform["psi"] - canonical["psi"])
