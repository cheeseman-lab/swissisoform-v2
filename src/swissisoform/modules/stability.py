"""Module: Stability — predicted N-terminal protein stability index (PSI).

The Global Protein Stability assay of Timms et al. (2019) measured a Protein
Stability Index, 1 (degraded) to 6 (stable), for 48,251 human N-terminal
23-mers. The index is driven by the N-degron pathways: residue 1 decides most of
it, and specific internal residues modulate it. An alternative translation
initiation site produces a different N-terminus, so it produces a different PSI,
and that is the quantity this module predicts for every protein in the catalog.

Inference is a small transformer encoder over the first 23 residues, run as
plain NumPy. The trained weights are provisioned reference data (see
``scripts/setup/build_stability_model.py``); the forward pass here reproduces
the PyTorch model used to train them, which
``tests/test_stability.py::test_matches_torch`` holds it to.

NumPy rather than torch on purpose: the model is 617k parameters over 23
tokens, and the annotation environment should not carry a 2 GB GPU framework to
multiply matrices this small.

Reported per protein:

``stability_psi``
    The ensemble mean, in PSI units (1-6).
``stability_psi_spread``
    Standard deviation across the ensemble's members. Members differ only by
    training seed, so this is the model's own disagreement about a sequence, and
    it rises on N-termini unlike anything in the training data. Use it to
    discount a prediction, not as a confidence interval.
``stability_nterm``
    The 23 residues actually scored, so a row can be traced back.

The initiator methionine is already installed upstream
(``assembly.install_initiator_met``), matching the convention of the training
data, so residue 1 here is M for every protein and the N-end rule signal the
model relies on comes from the sequence as the pipeline presents it. A
prediction is therefore about the proteoform *before* any N-terminal processing
(methionine excision, acetylation), which the assay also does not resolve.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

from swissisoform.config import PipelineConfig

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX: dict[str, int] = {a: i for i, a in enumerate(AA)}

#: Residues the assay measured, and so the only ones the model reads.
NTERM_LEN = 23

#: PSI's measured range (Timms et al. 2019); predictions are not clipped to it.
PSI_MIN = 1.0
PSI_MAX = 6.0

_LAYER_NORM_EPS = 1e-5

# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------


def model_dir(config: PipelineConfig | None = None, version: str | None = None) -> Path:
    """Where the provisioned ensemble lives."""
    from swissisoform import references

    root = references.STABILITY_DIR
    return root / (version or references.STABILITY_VERSION)


def load_ensemble(directory: Path) -> tuple[list[dict[str, np.ndarray]], dict[str, Any]]:
    """Read ``model.npz`` + ``manifest.json``: one weight dict per ensemble member."""
    manifest = json.loads((directory / "manifest.json").read_text())
    blob = np.load(directory / "model.npz")
    members = []
    for i in range(manifest["members"]):
        prefix = f"m{i}/"
        members.append({k[len(prefix) :]: blob[k] for k in blob.files if k.startswith(prefix)})
    return members, manifest


# ---------------------------------------------------------------------------
# Forward pass (mirrors arch.PSITransformer with pooling="cls")
# ---------------------------------------------------------------------------


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + _LAYER_NORM_EPS) * weight + bias


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - x.max(axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=-1, keepdims=True)


#: Exact GELU, the erf form ``torch.nn.GELU`` uses by default -- not the tanh
#: approximation, which differs by ~1e-3 and would show up as a prediction drift
#: against the trained model.
_ERF = np.vectorize(math.erf, otypes=[np.float64])


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + _ERF(x / math.sqrt(2.0)))


def _attention(h: np.ndarray, w: dict[str, np.ndarray], prefix: str, heads: int) -> np.ndarray:
    """Multi-head self-attention, no mask (every position is real)."""
    n, length, d = h.shape
    head_dim = d // heads
    qkv = h @ w[f"{prefix}self_attn.in_proj_weight"].T + w[f"{prefix}self_attn.in_proj_bias"]
    q, k, v = np.split(qkv, 3, axis=-1)
    # (batch, heads, length, head_dim)
    shape = (n, length, heads, head_dim)
    q = q.reshape(shape).transpose(0, 2, 1, 3)
    k = k.reshape(shape).transpose(0, 2, 1, 3)
    v = v.reshape(shape).transpose(0, 2, 1, 3)
    scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(head_dim)
    context = _softmax(scores) @ v
    merged = context.transpose(0, 2, 1, 3).reshape(n, length, d)
    return (
        merged @ w[f"{prefix}self_attn.out_proj.weight"].T + w[f"{prefix}self_attn.out_proj.bias"]
    )


def forward(weights: dict[str, np.ndarray], tokens: np.ndarray, heads: int, layers: int):
    """Predicted PSI for a batch of tokenised N-termini, shape ``(batch, 23)``."""
    h = weights["residue.weight"][tokens]
    cls = np.broadcast_to(weights["cls"], (len(tokens), 1, h.shape[-1]))
    h = np.concatenate([cls, h], axis=1)
    h = h + weights["position.weight"][: h.shape[1]]

    for i in range(layers):
        p = f"encoder.layers.{i}."
        # norm_first: the residual stream stays un-normalised.
        h = h + _attention(
            _layer_norm(h, weights[f"{p}norm1.weight"], weights[f"{p}norm1.bias"]),
            weights,
            p,
            heads,
        )
        inner = _layer_norm(h, weights[f"{p}norm2.weight"], weights[f"{p}norm2.bias"])
        inner = np.maximum(
            inner @ weights[f"{p}linear1.weight"].T + weights[f"{p}linear1.bias"], 0.0
        )
        h = h + inner @ weights[f"{p}linear2.weight"].T + weights[f"{p}linear2.bias"]

    pooled = h[:, 0]  # the CLS position
    pooled = _layer_norm(pooled, weights["head.0.weight"], weights["head.0.bias"])
    pooled = _gelu(pooled @ weights["head.1.weight"].T + weights["head.1.bias"])
    return (pooled @ weights["head.4.weight"].T + weights["head.4.bias"]).squeeze(-1)


def tokenise(nterm: str) -> np.ndarray | None:
    """The 23 residues as indices, or None if any is not one of the standard 20."""
    if len(nterm) < NTERM_LEN:
        return None
    try:
        return np.array([[AA_INDEX[c] for c in nterm[:NTERM_LEN]]])
    except KeyError:
        return None


# ---------------------------------------------------------------------------
# Module class
# ---------------------------------------------------------------------------


class StabilityModule:
    """Stability module: ``annotate(protein) -> dict``.

    Attributes:
        MODULE_NAME: Unique module identifier.
        OUTPUT_COLUMNS: Column names produced (prefixed with MODULE_NAME_).
        SCOPE: Module scope ('C' for per-site classification).
    """

    MODULE_NAME: str = "stability"
    OUTPUT_COLUMNS: list[str] = [
        "stability_psi",
        "stability_psi_spread",
        "stability_nterm",
    ]
    SCOPE: str = "C"

    # Declared to the comparator (see compare.comparator._Predictor). ``nterm``
    # is the one categorical call; ``psi``/``psi_spread`` are scalars, read
    # through their deltas, and must not be flagged — None on both sides is the
    # model not having run, which the value-driven branch would call "no change".
    CATEGORICAL_FIELDS: tuple[str, ...] = ("nterm",)
    # Filled whenever the ensemble scored, None in every path that did not: no
    # model provisioned, a sequence under NTERM_LEN, or a non-standard residue.
    RAN_FIELD: str = "nterm"

    _ANNOTATION_KEYS: list[str] = ["psi", "psi_spread", "nterm"]

    def __init__(self, config: PipelineConfig, version: str | None = None) -> None:
        """Initialize and load the provisioned ensemble.

        Args:
            config: Pipeline configuration (no stability-specific settings).
            version: Model version to load, defaulting to
                ``references.STABILITY_VERSION``.

        A missing or unreadable model is not an error: every protein then scores
        ``None``, the same as any other predictor that did not run.
        """
        self._config = config
        self._members: list[dict[str, np.ndarray]] = []
        self._manifest: dict[str, Any] = {}
        directory = model_dir(config, version)
        try:
            self._members, self._manifest = load_ensemble(directory)
        except (OSError, KeyError, ValueError) as exc:  # noqa: BLE001
            logger.warning(
                "stability: no model at %s (%s); every protein scores None. "
                "Build it with scripts/setup/build_stability_model.py",
                directory,
                type(exc).__name__,
            )

    @property
    def available(self) -> bool:
        """Whether the ensemble loaded."""
        return bool(self._members)

    @property
    def manifest(self) -> dict[str, Any]:
        """The loaded model's manifest (version, training data, held-out metrics)."""
        return dict(self._manifest)

    # --------------------------------------------------------------------- #
    # annotate(protein) -> dict
    # --------------------------------------------------------------------- #

    def annotate(self, protein: str) -> dict[str, Any]:
        """Predict the N-terminal stability index for a raw protein sequence.

        Args:
            protein: Raw amino-acid sequence (may contain a trailing ``*``).

        Returns:
            Dict with the ensemble mean PSI, the spread across its members, and
            the 23 residues scored. All ``None`` when the model is unavailable,
            the sequence is shorter than 23 residues, or it contains a residue
            outside the standard 20 (the assay measured none such).
        """
        blank = {key: None for key in self._ANNOTATION_KEYS}
        if not self._members:
            return blank

        nterm = protein.upper().rstrip("*")[:NTERM_LEN]
        tokens = tokenise(nterm)
        if tokens is None:
            return blank

        heads = self._manifest["heads"]
        layers = self._manifest["layers"]
        values = np.array([float(forward(w, tokens, heads, layers)[0]) for w in self._members])
        return {
            "psi": round(float(values.mean()), 4),
            "psi_spread": round(float(values.std()), 4),
            "nterm": nterm,
        }
