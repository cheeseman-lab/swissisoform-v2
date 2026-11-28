"""What the browser needs to run the VCF scan itself (issue #33, step 2).

The scan is the same Python the server runs — ``variantquery`` + ``variantclass``
+ ``scanview`` — executed in a Web Worker under Pyodide, so a VCF never leaves the
user's machine. Three downloads, all served by this site, version-keyed and cached
as immutable:

* the scan package, a zip of exactly :data:`SCANNER_MODULES`, built here from the
  modules this process imports (so it is whatever the image ships, never a copy
  that can drift); its version is a hash of its bytes;
* the ORF index, as the packed binary ``variantquery.portable`` file (``data.py``);
* the Pyodide runtime, at a pinned version, staged into the image by
  ``prepare_deploy.sh`` (:func:`stage_pyodide`). Self-hosted rather than loaded
  from a CDN because it reads the whole VCF: "the file never leaves the machine"
  must not depend on a third party serving the code that reads it.

Pyodide 314 refuses to boot in a classic worker, so ``scan_worker.js`` is a module
worker that imports ``pyodide.mjs``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import shutil
import sys
import urllib.request
import zipfile
from functools import lru_cache
from pathlib import Path

#: Pinned Pyodide release. Its interpreter must run the scan modules: they need
#: Python >= 3.11 and nothing outside the standard library.
PYODIDE_VERSION = "314.0.7"
#: Where :func:`stage_pyodide` fetches the release from, at deploy time only.
PYODIDE_SOURCE = f"https://cdn.jsdelivr.net/pyodide/v{PYODIDE_VERSION}/full/"

#: The core files the scan loads, with their SHA-256. The scan uses no Pyodide
#: package, so nothing else is shipped; a file outside this set is never served.
PYODIDE_FILES = {
    "pyodide.mjs": "6f1d60f7bf529beb300f0f47983c921d3982363640ba20af0e38efdddbc66109",
    "pyodide.asm.mjs": "f7cdc8ece80678ceb712f8e65ebe6d3a83203a180c399865f49612a051693635",
    "pyodide.asm.wasm": "cc36e3cab04fdfc9a63ff13eb52eae2b911bf46c025cc7b281f394bd3de1d5e6",
    "python_stdlib.zip": "fa1957e5777068fc4f7437f96d860ae2fbe9c19732ba06c84e004ec16dd7dd7a",
    "pyodide-lock.json": "5dc2fc119108bc148c7457dc86e7675b5c87e1cafd420b9c34c1eaef7b36c010",
}

#: Served types. ``.mjs`` must be JavaScript or the module import is refused, and
#: ``mimetypes`` does not know it on every Python this runs under.
PYODIDE_CONTENT_TYPES = {
    ".mjs": "text/javascript",
    ".wasm": "application/wasm",
    ".zip": "application/zip",
    ".json": "application/json",
}

#: The scan's import closure. Every module here must import only the standard
#: library and each other — ``tests/test_browserscan.py`` imports the zip alone,
#: in a fresh interpreter, to prove it.
SCANNER_MODULES = (
    "swissisoform",
    "swissisoform.contract",
    "swissisoform.coords",
    "swissisoform.variantclass",
    "swissisoform.variantquery",
    "swissisoform.variantquery.consequence",
    "swissisoform.variantquery.frame",
    "swissisoform.variantquery.index",
    "swissisoform.variantquery.portable",
    "swissisoform.variantquery.scan",
    "swissisoform.variantquery.spec",
    "swissisoform.variantquery.vcf",
    "swissisoform_site",
    "swissisoform_site.scanview",
)


def _archive_name(module: str, origin: Path) -> str:
    parts = module.split(".")
    if origin.name == "__init__.py":
        return "/".join(parts) + "/__init__.py"
    return "/".join(parts) + ".py"


@lru_cache(maxsize=1)
def scanner_archive() -> tuple[str, bytes]:
    """``(version, zip bytes)`` of :data:`SCANNER_MODULES`, built once per worker.

    Entries are written in a fixed order with a fixed timestamp, so the bytes —
    and the version, the first 16 hex of their SHA-256 — change only when the
    code does.
    """
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for module in SCANNER_MODULES:
            spec = importlib.util.find_spec(module)
            if spec is None or spec.origin is None:
                raise RuntimeError(f"scan module {module} is not importable here")
            origin = Path(spec.origin)
            info = zipfile.ZipInfo(_archive_name(module, origin), date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, origin.read_bytes())
    data = buffer.getvalue()
    return hashlib.sha256(data).hexdigest()[:16], data


def pyodide_dir(data_root: Path) -> Path:
    """Where the pinned Pyodide release is staged under the site's data dir."""
    return data_root / "pyodide" / PYODIDE_VERSION


def pyodide_staged(data_root: Path) -> bool:
    """Whether every file in :data:`PYODIDE_FILES` is present (not re-hashed)."""
    root = pyodide_dir(data_root)
    return all((root / name).is_file() for name in PYODIDE_FILES)


def stage_pyodide(data_root: Path, source: str = PYODIDE_SOURCE) -> Path:
    """Download the pinned Pyodide files into :func:`pyodide_dir` and verify them.

    A file already present with the pinned hash is kept, so re-staging is cheap. A
    download whose hash differs is deleted and raises: the image must never ship a
    runtime other than the one pinned here.
    """
    # Deploy-time only, run from the repo: the image does not ship swissisoform.setup.
    from swissisoform.setup._common import sha256_file

    root = pyodide_dir(data_root)
    root.mkdir(parents=True, exist_ok=True)
    for name, expected in PYODIDE_FILES.items():
        target = root / name
        if target.is_file() and sha256_file(target) == expected:
            continue
        partial = target.with_name(name + ".part")
        with urllib.request.urlopen(source + name) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
        actual = sha256_file(partial)
        if actual != expected:
            partial.unlink()
            raise RuntimeError(f"{source}{name}: sha256 {actual}, pinned {expected}")
        partial.replace(target)
    return root


if __name__ == "__main__":
    # prepare_deploy.sh: python -m swissisoform_site.browserscan <data dir>
    if len(sys.argv) != 2:
        sys.exit("usage: python -m swissisoform_site.browserscan <data dir>")
    print(stage_pyodide(Path(sys.argv[1])))
