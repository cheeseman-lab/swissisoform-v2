"""The browser scan's downloads: the scan package zip and how pages point at it.

The decisive test runs the zip the way Pyodide does — alone on ``sys.path``, in a
fresh interpreter with no site-packages — and scans a VCF with it. If a module
were missing from :data:`SCANNER_MODULES`, or any of them imported pandas,
Biopython or pyarrow, the browser would fail; this fails first.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from swissisoform_site.browserscan import (
    PYODIDE_FILES,
    PYODIDE_VERSION,
    SCANNER_MODULES,
    pyodide_dir,
    scanner_archive,
    stage_pyodide,
)

WEBSITE_ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = WEBSITE_ROOT.parent / "data" / "output" / "cheeseman_test"
STAGED_FILES = ("all_paired.parquet", "variants_long.parquet", "orf_index.parquet")
needs_run = pytest.mark.skipif(
    not all((RUN_DIR / f).is_file() for f in STAGED_FILES),
    reason="needs the cheeseman_test run with orf_index.parquet built",
)

VCF = (
    "##fileformat=VCFv4.2\n"
    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
    "chr17\t48071500\t.\tA\tG\t.\tPASS\t.\n"
    "chr17\t48071501\t.\tA\tG\t.\tLowQual\t.\n"
)

_RUN_FROM_ZIP = """
import json, sys
sys.path[:] = [sys.argv[1]] + [p for p in sys.path if "site-packages" not in p]
from swissisoform_site.scanview import load_portable_index, scan_file_json
body = json.loads(scan_file_json(sys.argv[3], load_portable_index(sys.argv[2])))
heavy = {"pandas", "numpy", "Bio", "pyarrow", "pysam", "flask"}
loaded = sorted(heavy & {m.split(".")[0] for m in sys.modules})
outside = sorted(
    m.__file__ for m in list(sys.modules.values())
    if getattr(m, "__file__", None) and m.__name__.split(".")[0].startswith("swissisoform")
    and not m.__file__.startswith(sys.argv[1])
)
print(json.dumps({"body": body, "heavy": loaded, "outside": outside}))
"""


def test_the_archive_holds_exactly_the_scan_modules() -> None:
    _version, data = scanner_archive()
    names = set(zipfile.ZipFile(io.BytesIO(data)).namelist())
    assert len(names) == len(SCANNER_MODULES)
    assert "swissisoform/variantclass.py" in names
    assert "swissisoform_site/scanview.py" in names
    assert not any("validate" in n or n.endswith("app.py") for n in names)


def test_the_version_is_a_hash_of_stable_bytes() -> None:
    first = scanner_archive()
    scanner_archive.cache_clear()
    assert scanner_archive() == first
    assert len(first[0]) == 16


@needs_run
def test_the_archive_alone_runs_a_scan_with_no_heavy_dependency(tmp_path) -> None:
    from swissisoform.variantquery.load import load_index
    from swissisoform.variantquery.portable import to_portable

    archive = tmp_path / "scanner.zip"
    archive.write_bytes(scanner_archive()[1])
    index = tmp_path / "index.bin.gz"
    index.write_bytes(to_portable(load_index(RUN_DIR / "orf_index.parquet")))
    vcf = tmp_path / "mine.vcf"
    vcf.write_text(VCF)

    done = subprocess.run(
        [sys.executable, "-I", "-S", "-c", _RUN_FROM_ZIP, str(archive), str(index), str(vcf)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)
    assert out["heavy"] == [], out["heavy"]
    assert out["outside"] == [], "imported swissisoform code from outside the zip"
    body = out["body"]
    assert body["counts"]["lines"] == 2
    assert body["counts"]["skipped_non_pass"] == 1
    assert {g["gene"] for g in body["genes"]} == {"CBX1"}
    assert all(h["x"] is not None for h in body["hits"])


@pytest.fixture
def client(tmp_path, monkeypatch):
    staged = tmp_path / "data"
    staged.mkdir()
    for name in STAGED_FILES:
        shutil.copy(RUN_DIR / name, staged / name)
    (staged / "llm").mkdir()
    # Stand-in bytes: the route serves what is staged and does not re-hash it.
    runtime = pyodide_dir(staged)
    runtime.mkdir(parents=True)
    for name in PYODIDE_FILES:
        (runtime / name).write_bytes(name.encode())
    monkeypatch.setenv("SWISSISOFORM_DATA_DIR", str(staged))
    monkeypatch.setenv("SWISSISOFORM_THROTTLE_DIR", str(tmp_path / "throttle"))

    from swissisoform_site import data as site_data
    from swissisoform_site.app import create_app

    for cached in (
        site_data.load_all,
        site_data.load_orf_index,
        site_data.orf_index_version,
        site_data.portable_orf_index,
        site_data.orf_index_fingerprint,
    ):
        cached.cache_clear()
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client
    for cached in (
        site_data.load_all,
        site_data.load_orf_index,
        site_data.orf_index_version,
        site_data.portable_orf_index,
        site_data.orf_index_fingerprint,
    ):
        cached.cache_clear()


@needs_run
def test_the_scanner_is_served_by_version_and_immutable(client) -> None:
    version, data = scanner_archive()
    response = client.get(f"/api/variants/scanner/{version}.zip")
    assert response.status_code == 200
    assert response.data == data
    assert response.headers["Content-Type"] == "application/zip"
    assert "immutable" in response.headers["Cache-Control"]
    assert client.get("/api/variants/scanner/0000000000000000.zip").status_code == 404


@needs_run
def test_the_drop_zone_names_all_three_downloads(client) -> None:
    from swissisoform_site.data import orf_index_fingerprint

    page = client.get("/").data.decode()
    assert f'data-pyodide="/api/variants/pyodide/{PYODIDE_VERSION}/"' in page
    assert f'data-scanner="/api/variants/scanner/{scanner_archive()[0]}.zip"' in page
    from swissisoform.variantquery.portable import PORTABLE_FORMAT

    expected = f"/api/variants/index/{orf_index_fingerprint()}/f{PORTABLE_FORMAT}.bin.gz"
    assert f'data-index="{expected}"' in page
    assert 'data-worker="/static/js/scan_worker.js"' in page
    assert "the file is not uploaded" in page


@needs_run
def test_the_runtime_is_served_from_this_site_by_pinned_version(client) -> None:
    base = f"/api/variants/pyodide/{PYODIDE_VERSION}/"
    entry = client.get(base + "pyodide.mjs")
    assert entry.status_code == 200
    assert entry.data == b"pyodide.mjs"
    # A module import is refused unless the type is JavaScript.
    assert entry.headers["Content-Type"].startswith("text/javascript")
    assert "immutable" in entry.headers["Cache-Control"]
    wasm = client.get(base + "pyodide.asm.wasm")
    assert wasm.headers["Content-Type"] == "application/wasm"
    # Only the pinned files, under the pinned version.
    assert client.get(base + "app.py").status_code == 404
    assert client.get(base + "..%2Fapp.py").status_code == 404
    assert client.get("/api/variants/pyodide/0.0.1/pyodide.mjs").status_code == 404


@needs_run
def test_without_a_staged_runtime_the_drop_zone_gets_no_runtime_url(client, tmp_path) -> None:
    shutil.rmtree(tmp_path / "data" / "pyodide")
    assert 'data-pyodide=""' in client.get("/").data.decode()


def _release(tmp_path: Path, corrupt: str | None = None) -> tuple[str, dict[str, str]]:
    """A local stand-in for the release (``file://`` URL) and its pinned hashes."""
    source = tmp_path / "release"
    source.mkdir()
    pinned = {}
    for name in PYODIDE_FILES:
        body = name.encode()
        (source / name).write_bytes(b"tampered" if name == corrupt else body)
        pinned[name] = hashlib.sha256(body).hexdigest()
    return source.as_uri() + "/", pinned


def test_staging_keeps_only_files_matching_the_pinned_hashes(tmp_path, monkeypatch) -> None:
    from swissisoform_site import browserscan

    url, pinned = _release(tmp_path)
    monkeypatch.setattr(browserscan, "PYODIDE_FILES", pinned)
    root = stage_pyodide(tmp_path / "data", source=url)
    assert sorted(p.name for p in root.iterdir()) == sorted(pinned)


def test_staging_refuses_a_file_that_differs_from_the_pin(tmp_path, monkeypatch) -> None:
    from swissisoform_site import browserscan

    url, pinned = _release(tmp_path, corrupt="pyodide.mjs")
    monkeypatch.setattr(browserscan, "PYODIDE_FILES", pinned)
    with pytest.raises(RuntimeError, match="pyodide.mjs"):
        stage_pyodide(tmp_path / "data", source=url)
    root = pyodide_dir(tmp_path / "data")
    assert not (root / "pyodide.mjs").exists()
    assert not (root / "pyodide.mjs.part").exists()
