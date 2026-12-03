"""The GPU models: which Biohub checkpoint, at which revision, and where it lives locally.

Each model is pinned to a Hugging Face revision and mirrored on disk under
``UPSTREAM_DIR`` (``data/reference/esm/hf-<name>@<rev7>``, each with a
``REVISION`` file; ``SWISSISO_ESM_UPSTREAM`` overrides the directory). Loaders
read the local mirror when it is present and fall back to the pinned Hub
revision, never to the moving ``main``: Biohub has changed these repos in place
(2026-10-30, 2026-11-06), which broke loading.

A cache built from a model carries the model's tag in its directory name
(``plm_esmc/6B@9460559``), so outputs of two revisions never mix and an older
cache stays readable for comparison.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from swissisoform.references import DATA

UPSTREAM_DIR = Path(os.environ.get("SWISSISO_ESM_UPSTREAM", DATA / "esm"))


@dataclass(frozen=True)
class Weights:
    """One pinned checkpoint."""

    repo: str
    revision: str
    local_name: str

    @property
    def tag(self) -> str:
        """Short revision, used in local and cache directory names."""
        return self.revision[:7]

    @property
    def local_dir(self) -> Path:
        """The local mirror, ``UPSTREAM_DIR/<local_name>``."""
        return UPSTREAM_DIR / self.local_name

    def source(self) -> tuple[str, str | None]:
        """``(path_or_repo, revision)`` to load from: the local mirror if complete, else the Hub."""
        if (self.local_dir / "config.json").exists():
            return str(self.local_dir), None
        return self.repo, self.revision

    def file(self, filename: str) -> Path:
        """One file of the checkpoint: the local mirror's copy, else the pinned Hub revision's."""
        local = self.local_dir / filename
        if local.exists():
            return local
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(self.repo, filename, revision=self.revision))


ESMC_300M = Weights(
    "biohub/ESMC-300M", "96a2d8d61654ac0c08881be44da6c867686449b9", "hf-ESMC-300M@96a2d8d"
)
ESMC_600M = Weights(
    "biohub/ESMC-600M", "5e366569e675ad5ae3512f66bf0b53ffe80ee83e", "hf-ESMC-600M@5e36656"
)
ESMC_6B = Weights(
    "biohub/ESMC-6B", "94605596759c3216963f6b7e5ff7adc1994c95f0", "hf-ESMC-6B@9460559"
)
ESMC_600M_SAE = Weights(
    "biohub/ESMC-600M-sae-k64-codebook16384",
    "8e903f96b76d6856041f4e8bcacb3c58a9c4da60",
    "hf-ESMC-600M-sae@8e903f9",
)
ESMC_6B_SAE = Weights(
    "biohub/ESMC-6B-sae-layer60-k64-codebook16384",
    "29119e12de8cfe11a1da9810329538aa0559044b",
    "hf-ESMC-6B-sae-layer60@29119e1",
)
ESMFOLD2_FAST = Weights(
    "biohub/ESMFold2-Fast", "45fe8656f5b3ef493c17fcf9abe9a2968902e712", "hf-ESMFold2-Fast@45fe865"
)
# The chemical component dictionary ESMFold2 builds its inputs from. esm reads
# ``ccd.pkl`` from ``biohub/ESMFold2@main`` unless told otherwise.
ESMFOLD2_CCD = Weights(
    "biohub/ESMFold2", "69869f737beffec5294845ede23db5fc0b4f509e", "hf-ESMFold2@69869f7"
)

__all__ = [
    "ESMC_300M",
    "ESMC_600M",
    "ESMC_600M_SAE",
    "ESMC_6B",
    "ESMC_6B_SAE",
    "ESMFOLD2_CCD",
    "ESMFOLD2_FAST",
    "UPSTREAM_DIR",
    "Weights",
]
