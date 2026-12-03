"""The module contract of planned_refactor.md §3.3.

A layer module declares what it writes (``LAYERS``) and writes it for one unit of
the catalog (``write_layers``). Every module is run the same way
(``run(catalog, unit, out)``), so the workflow needs to know only a module's
name and its unit, and one module can be replaced without touching another. It
takes no canonical protein, differential region or ORF type: pairing an isoform
with its baseline is compare's job.

``layers.registry`` lists the modules; ``LayerStore.consolidate`` checks what
was written against their declarations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal

from swissisoform.layers.store import LayerStore

Shape = Literal["track", "feature", "variant", "pair", "scalar"]
KeySpace = Literal["protein", "genome", "site", "peptide", "run"]
#: What one call covers: a protein chunk, a gene shard, a FASTA of proteins (a
#: fold chunk), or the whole campaign.
Unit = Literal["chunk", "shard", "proteins", "campaign"]


@dataclass(frozen=True)
class LayerSpec:
    """One layer a module writes: its shape, key space, units and meaning."""

    module: str
    name: str
    shape: Shape
    key_space: KeySpace
    description: str
    columns: tuple[str, ...] = field(default_factory=tuple)  # track names, where fixed
    units: str | None = None
    stored: bool = True  # False: read in place from a GPU cache, never written to the store

    @property
    def id(self) -> str:
        """``<module>/<layer>``, the layer's name in ``layers.json``."""
        return f"{self.module}/{self.name}"


class LayerModule:
    """A module that writes layers for one catalog unit."""

    MODULE_NAME: ClassVar[str]
    UNIT: ClassVar[Unit]
    #: Pipeline modules this one stands for: skipped when the catalog skips any.
    REQUIRES: ClassVar[tuple[str, ...]] = ()
    LAYERS: ClassVar[tuple[LayerSpec, ...]]

    def part(self, unit: Any) -> str:
        """The part name of *unit*'s rows in the store."""
        if self.UNIT == "proteins":
            return Path(unit).stem
        return "collect" if self.UNIT == "campaign" else f"{self.UNIT}_{unit}"

    def write_layers(self, catalog: Any, unit: Any, store: LayerStore, part: str) -> int:
        """Write this module's layers for *unit*; returns how much it wrote."""
        raise NotImplementedError

    def run(self, catalog: Any, unit: Any, out: Path) -> int:
        """Write *unit*'s layers to a store at *out* (nothing when the catalog skips the module)."""
        Path(out).mkdir(parents=True, exist_ok=True)
        if set(self.REQUIRES) & set(catalog.skip):
            return 0
        return self.write_layers(catalog, unit, LayerStore(out), self.part(unit))


__all__ = ["KeySpace", "LayerModule", "LayerSpec", "Shape", "Unit"]
