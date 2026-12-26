"""The spectra libraries D3 searches, and the settings each one needs.

PepQuery sets a dataset's enzyme, tolerances and labels itself only when it
downloads the dataset (``-b``). Searched from a local copy (``-ms``) it applies its
generic defaults, so a TMT-labelled library matches almost nothing. Each library
therefore names its PepQuery parameter set (``-p``) and its label modifications.
"""

from __future__ import annotations

from dataclasses import dataclass

from swissisoform.paths import REFERENCE

PEPQUERY_DIR = REFERENCE / "pepquery"
PEPQUERY_VERSION = "2.0.5-fast1"
PEPQUERY_JAR = PEPQUERY_DIR / f"pepquery-{PEPQUERY_VERSION}" / f"pepquery-{PEPQUERY_VERSION}.jar"
PEPQUERY_SPECTRA_DIR = PEPQUERY_DIR / "spectra"


@dataclass(frozen=True)
class SpectraLibrary:
    """One spectra library and how to search it.

    Attributes:
        name: PepQueryDB dataset name, or ours for a library we index.
        parameter_set: PepQuery parameter set (``-p``): enzyme and mass tolerances.
        label_fix: Label modifications every peptide carries (TMT on lysine).
        label_var: The label's N-terminal modification. Variable, not fixed: an
            acetylated N-terminus cannot carry the label, so the two are alternatives.
    """

    name: str
    parameter_set: str
    label_fix: str = ""
    label_var: str = ""


_TMT = {"label_fix": "11", "label_var": "12"}

LIBRARIES: dict[str, SpectraLibrary] = {
    lib.name: lib
    for lib in (
        SpectraLibrary("Deep_29_healthy_human_tissues_PXD010154", "MS1_H_MS2_H_LF"),
        SpectraLibrary("GTEx_32_Tissues_Proteome_PXD016999", "TMT10_11_MS2_L", **_TMT),
        SpectraLibrary("CCLE_proteome_MSV000085836", "TMT10_11_MS2_L", **_TMT),
        SpectraLibrary("Deep_6_human_cell_lines_MSV000086944", "MS1_H_MS2_L_LF"),
    )
}


def search_settings(
    dataset: str, fix_mods: str, var_mods: str, max_var: int
) -> tuple[str, str, str, int]:
    """``(parameter set, -fixMod, -varMod, -maxVar)`` for one library.

    The run's own modifications plus the library's label. The N-terminal label takes
    one of the variable modifications, so ``-maxVar`` grows by one with it.
    """
    if dataset not in LIBRARIES:
        raise ValueError(
            f"no search settings for spectra library {dataset!r}: add it to LIBRARIES "
            f"(known: {', '.join(LIBRARIES)})"
        )
    lib = LIBRARIES[dataset]
    fix = ",".join(m for m in (fix_mods, lib.label_fix) if m)
    var = ",".join(m for m in (var_mods, lib.label_var) if m)
    return lib.parameter_set, fix, var, max_var + bool(lib.label_var)


__all__ = [
    "LIBRARIES",
    "PEPQUERY_DIR",
    "PEPQUERY_JAR",
    "PEPQUERY_SPECTRA_DIR",
    "PEPQUERY_VERSION",
    "SpectraLibrary",
    "search_settings",
]
