"""Every layer module, and so every layer the store may hold."""

from __future__ import annotations

from swissisoform.layers.alphamissense import AlphaMissense
from swissisoform.layers.conservation import Conservation
from swissisoform.layers.frame import ConservationFrame
from swissisoform.layers.initiation import Initiation
from swissisoform.layers.massspec import MassSpec
from swissisoform.layers.module import LayerModule, LayerSpec
from swissisoform.layers.protein import PROTEIN_MODULES
from swissisoform.layers.rigid import RigidBlocks
from swissisoform.layers.sources import GPU_LAYERS
from swissisoform.layers.sse import SecondaryStructure
from swissisoform.layers.variants import Variants

MODULES: dict[str, LayerModule] = {
    m.MODULE_NAME: m
    for m in (
        *PROTEIN_MODULES,
        SecondaryStructure(),
        RigidBlocks(),
        MassSpec(),
        Conservation(),
        Initiation(),
        Variants(),
        AlphaMissense(),
        ConservationFrame(),
    )
}

LAYERS: tuple[LayerSpec, ...] = (*(s for m in MODULES.values() for s in m.LAYERS), *GPU_LAYERS)
SPECS: dict[str, LayerSpec] = {spec.id: spec for spec in LAYERS}
assert len(SPECS) == len(LAYERS), "a layer is declared twice"


def check_manifest(manifest: dict[str, dict]) -> list[str]:
    """What a store's manifest holds that no module declares, as messages."""
    problems = []
    for name, entry in sorted(manifest.items()):
        spec = SPECS.get(name)
        if spec is None:
            problems.append(f"{name}: written but not declared")
            continue
        shape = "track" if entry["shape"] == "genome_track" else entry["shape"]
        if shape != spec.shape:
            problems.append(f"{name}: written as {shape}, declared {spec.shape}")
        if (entry["shape"] == "genome_track") != (
            spec.shape == "track" and spec.key_space == "genome"
        ):
            problems.append(f"{name}: track storage does not match key space {spec.key_space}")
    return problems


__all__ = ["LAYERS", "MODULES", "SPECS", "check_manifest"]
