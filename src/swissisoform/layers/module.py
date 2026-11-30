"""The module contract of planned_refactor.md §3.3.

A layer module declares what it writes (``LAYERS``) and writes it for one unit of
the catalog. It takes no canonical protein, differential region or ORF type:
pairing an isoform with its baseline is compare's job.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar, Literal, Protocol, runtime_checkable

from swissisoform.layers.store import LayerStore

Shape = Literal["track", "feature", "variant", "pair", "scalar"]
KeySpace = Literal["protein", "genome", "site"]


@dataclass(frozen=True)
class LayerSpec:
    """One layer a module writes: its shape, the columns or tracks, units and meaning."""

    name: str
    shape: Shape
    description: str
    columns: tuple[str, ...] = field(default_factory=tuple)  # track names, or extra columns
    units: str | None = None


@runtime_checkable
class LayerModule(Protocol):
    """A module that writes layers for one catalog unit."""

    MODULE_NAME: ClassVar[str]
    KEY_SPACE: ClassVar[KeySpace]
    LAYERS: ClassVar[tuple[LayerSpec, ...]]

    def write_layers(self, unit: dict[str, str], store: LayerStore, part: str) -> None:
        """Write this module's layers for ``unit`` (key -> sequence, or catalog rows)."""
        ...


__all__ = ["KeySpace", "LayerModule", "LayerSpec", "Shape"]
