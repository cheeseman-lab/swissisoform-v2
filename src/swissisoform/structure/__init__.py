"""Structure prediction subpackage.

Houses the colabfold-cuda fold runner (ESMFold2-Fast by default; Boltz-2, Chai-1,
Protenix-2, AlphaFold 2 selectable) + structure comparison.

Pattern: precompute (GPU, expensive) writes per-protein cache directories
keyed by sha1(stop-stripped, uppercased seq). The pipeline-side
``StructureModule`` does cache lookups + diff-region pLDDT slicing +
optional TM-score/RMSD/contacts (lazy imports, degrade gracefully).

Cache layout::

    data/cache/structure/<backend dir>/<hash>/   # fold.backend_dir: colabfold-ef2-fast@5445ace, ...
        model.cif         # top-rank predicted structure
        confidence.json   # {"plddt": [...L floats 0-1], "ptm": float, "iptm": float | None}
        metrics.json      # {"status": "ok"|"too_long"|"failed"|"oom",
                          #  "backend": str, "length": int,
                          #  "plddt_mean": float, "plddt_std": float, "ptm": float}
"""

from swissisoform.structure.fold import (
    DEFAULT_CACHE_DIR,
    DEFAULT_MAX_SEQ_LEN,
    cache_path,
    load_cache,
    precompute_fold,
    protein_hash,
    write_cache,
)

__all__ = [
    "DEFAULT_CACHE_DIR",
    "DEFAULT_MAX_SEQ_LEN",
    "cache_path",
    "load_cache",
    "precompute_fold",
    "protein_hash",
    "write_cache",
]
