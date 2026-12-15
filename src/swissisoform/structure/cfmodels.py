"""The fold models colabfold-cuda runs, and which of its binaries runs each.

colabfold-cuda (https://github.com/sokrypton/colabfold-cuda) ports several fold
models to C++/CUDA behind three programs with one command line and one output
layout. A model's name here is its fold backend name: choosing ``boltz2`` selects
``cf-af3 --model=boltz2``. :mod:`swissisoform.structure.colabfold` runs them.

Every model folds from the sequence alone: no alignment is searched, so no
sequence leaves the machine.
"""

from __future__ import annotations

from dataclasses import dataclass

# sokrypton/colabfold-cuda commit the binaries are built from (its cpp submodule follows it).
REVISION = "5445ace4ebcb07b622d5c747e81368cd239e695f"
SEED = 0


@dataclass(frozen=True)
class Model:
    """One fold model: the binary that runs it and the flags that fix its settings."""

    binary: str
    port: str
    flags: tuple[str, ...]
    # False: the program has no --batch, so each protein is a process of its own.
    batch: bool = True
    # The name fetch-weights knows the model by, where it is not the model's name here.
    weights: str | None = None


MODELS: dict[str, Model] = {
    # ESMFold2-Fast at the esm package backend's settings: --passes = its 8 loops + 1,
    # --steps = its 100 sampling steps. FP8 (compute capability 8.9 on, e.g. an L40S)
    # approximates the 16-bit path; without it every card folds as an A100 does.
    "ef2-fast": Model(
        "cf-ef2", "ef2", ("--model=ef2-fast", "--passes=9", "--steps=100", "--no-fp8")
    ),
    "boltz2": Model("cf-af3", "af3", ("--model=boltz2",)),
    "chai1": Model("cf-af3", "af3", ("--model=chai1",)),
    "protenix2": Model("cf-af3", "af3", ("--model=protenix2",)),
    "af2": Model(
        "cf-af2", "af2", ("--model=model_1_ptm",), batch=False, weights="model_1_ptm"
    ),
}


def model_dir(model: str) -> str:
    """Cache subdirectory of a colabfold-cuda model: its name and the pinned revision."""
    return f"colabfold-{model}@{REVISION[:7]}"
