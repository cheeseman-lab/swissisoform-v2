"""``extract_maf_batch``, the real ``hal2maf-batch`` loop and the frame module's memo.

A fake ``singularity`` runs the wrapper's in-container loop on the host, and a
fake ``hal2maf`` answers by ``--start``: 13 fails, 666 hangs the first time it
runs, anything else prints one line naming its interval.
"""

from __future__ import annotations

import os
import shutil
import stat
import time
from pathlib import Path

import pytest

from swissisoform import paths
from swissisoform.config import ConservationConfig, PipelineConfig
from swissisoform.conservation_frame import hal
from swissisoform.conservation_frame import module as frame_module
from swissisoform.conservation_frame.module import ConservationFrameModule, _Hal2mafFailed

REPO = Path(__file__).resolve().parents[1]

FAKE_HAL2MAF = r"""#!/usr/bin/env bash
chrom= start= length=
while (($#)); do
    case "$1" in
        --refSequence) chrom=$2; shift ;;
        --start) start=$2; shift ;;
        --length) length=$2; shift ;;
    esac
    shift
done
echo "${FAKE_IN_CONTAINER:-direct} ${start}" >> "${FAKE_DIR}/calls"
if [[ ${start} == 13 ]]; then echo "boom" >&2; exit 3; fi
if [[ ${start} == 666 && ! -e ${FAKE_DIR}/hung_once ]]; then
    touch "${FAKE_DIR}/hung_once"
    echo $$ > "${FAKE_DIR}/hung.pid"
    exec sleep 30
fi
echo "MAF ${chrom} ${start} ${length}"
"""

# Args: exec --bind /lab:/lab SIF bash -c LOOP _ OUTDIR TIMEOUT
FAKE_SINGULARITY = r"""#!/usr/bin/env bash
[[ -n ${FAKE_SKIP:-} ]] && exit 0
shift 4
FAKE_IN_CONTAINER=batch "$@"
[[ -n ${FAKE_LINGER:-} ]] && exec sleep 60
exit 0
"""


def _exe(path: Path, text: str) -> Path:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """A bin dir with fake hal2maf + the real hal2maf-batch, and a fake singularity on PATH."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    binary = _exe(bin_dir / "hal2maf", FAKE_HAL2MAF)
    shutil.copy(REPO / "scripts" / "bin" / "hal2maf-batch", bin_dir / "hal2maf-batch")
    sing_dir = tmp_path / "sing"
    sing_dir.mkdir()
    _exe(sing_dir / "singularity", FAKE_SINGULARITY)
    data = tmp_path / "data"
    sif = data / "reference" / "zoonomia" / "singularity" / "cactus.sif"
    sif.parent.mkdir(parents=True)
    sif.write_bytes(b"")
    hal_file = tmp_path / "fake.hal"
    hal_file.write_bytes(b"")
    monkeypatch.setenv("PATH", f"{bin_dir}:{sing_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("SWISSISO_DATA", str(data))
    monkeypatch.setenv("FAKE_DIR", str(tmp_path))
    monkeypatch.setattr(paths, "SCRATCH", tmp_path / "scratch")
    return tmp_path, hal_file, str(binary)


def _calls(tmp_path: Path) -> list[str]:
    log = tmp_path / "calls"
    return log.read_text().split("\n")[:-1] if log.exists() else []


def _dead(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def _batch(hal_file, binary, starts, *, timeout=30.0, lengths=None):
    lengths = lengths or [10] * len(starts)
    intervals = [("chr1", s, n) for s, n in zip(starts, lengths)]
    return hal.extract_maf_batch(hal_file, intervals, hal2maf_binary=binary, timeout=timeout)


def test_one_container_keeps_order(fake):
    tmp_path, hal_file, binary = fake
    out = _batch(hal_file, binary, [5, 1, 4, 2, 3])
    assert out == [f"MAF chr1 {s} 10\n" for s in (5, 1, 4, 2, 3)]
    assert _calls(tmp_path) == [f"batch {s}" for s in (5, 1, 4, 2, 3)]
    assert not list((tmp_path / "scratch").iterdir())


def test_a_failed_or_hung_call_loses_only_its_interval(fake):
    tmp_path, hal_file, binary = fake
    started = time.monotonic()
    out = _batch(hal_file, binary, [1, 666, 13, 2], timeout=1.0)
    assert time.monotonic() - started < 20
    assert out == ["MAF chr1 1 10\n", None, None, "MAF chr1 2 10\n"]
    # Failures are returned, not retried here: the caller decides.
    assert _calls(tmp_path) == ["batch 1", "batch 666", "batch 13", "batch 2"]
    assert _dead(int((tmp_path / "hung.pid").read_text()))


def test_a_batch_past_its_deadline_is_killed_and_keeps_what_finished(fake, monkeypatch):
    tmp_path, hal_file, binary = fake
    monkeypatch.setattr(hal, "_batch_deadline", lambda timeout, n: 3.0)
    out = _batch(hal_file, binary, [1, 666, 2], timeout=100.0)
    assert out == [f"MAF chr1 {s} 10\n" for s in (1, 666, 2)]
    # 1 finished in the batch; the hung 666 and the never-started 2 ran per interval.
    assert _calls(tmp_path) == ["batch 1", "batch 666", "direct 666", "direct 2"]
    assert _dead(int((tmp_path / "hung.pid").read_text()))


def test_a_batch_that_writes_no_status_runs_per_interval(fake, monkeypatch):
    tmp_path, hal_file, binary = fake
    monkeypatch.setenv("FAKE_SKIP", "1")
    out = _batch(hal_file, binary, [1, 2, 3])
    assert out == [f"MAF chr1 {s} 10\n" for s in (1, 2, 3)]
    assert _calls(tmp_path) == ["direct 1", "direct 2", "direct 3"]


def test_a_lingering_container_is_killed(fake, monkeypatch):
    tmp_path, hal_file, binary = fake
    monkeypatch.setenv("FAKE_LINGER", "1")
    monkeypatch.setattr(hal, "_batch_deadline", lambda timeout, n: 3.0)
    started = time.monotonic()
    out = _batch(hal_file, binary, [1, 2])
    assert time.monotonic() - started < 20
    assert out == ["MAF chr1 1 10\n", "MAF chr1 2 10\n"]
    assert _calls(tmp_path) == ["batch 1", "batch 2"]


def test_a_zero_length_interval_stays_out_of_the_batch(fake):
    tmp_path, hal_file, binary = fake
    out = _batch(hal_file, binary, [1, 5, 2], lengths=[10, 0, 10])
    assert out == ["MAF chr1 1 10\n", None, "MAF chr1 2 10\n"]
    assert _calls(tmp_path) == ["batch 1", "batch 2"]


def _frame_module(tmp_path, monkeypatch) -> ConservationFrameModule:
    hal_file = tmp_path / "fake.hal"
    hal_file.write_bytes(b"")
    mod = ConservationFrameModule(
        PipelineConfig(conservation=ConservationConfig(hal_path=hal_file))
    )
    monkeypatch.setattr(mod, "_available", True)
    return mod


def test_prefetch_keeps_failed_calls_out_of_the_memo(tmp_path, monkeypatch):
    mod = _frame_module(tmp_path, monkeypatch)
    monkeypatch.setattr("swissisoform.models.region_split", lambda site: ([(0, 10), (20, 30)], []))
    monkeypatch.setattr(
        frame_module,
        "extract_maf_batch",
        lambda hal_path, intervals, **kw: [None if s == 20 else "text" for _, s, _ in intervals],
    )

    class Site:
        chrom = "chr1"
        orf_exons = [(0, 30)]

    mod.prefetch([Site()], workers=2)
    assert mod._maf_text == {("chr1", 0, 10): "text"}


def test_scoring_retries_a_failed_interval_and_refuses_the_region(tmp_path, monkeypatch):
    mod = _frame_module(tmp_path, monkeypatch)
    mod._maf_text[("chr1", 0, 10)] = ""
    calls = []

    def fake_extract(hal_path, chrom, start, length, **kw):
        calls.append(start)
        return None

    monkeypatch.setattr(frame_module, "extract_maf", fake_extract)
    for _ in range(2):
        with pytest.raises(_Hal2mafFailed):
            mod._fetch_alignment("chr1", [(0, 10), (20, 30)], "+")
    assert calls == [20, 20]
    assert ("chr1", 20, 30) not in mod._maf_text


def test_a_region_missing_an_interval_is_not_scored(tmp_path, monkeypatch):
    """One failed interval of a two-exon unique region: not evaluable, not a shorter region."""
    mod = _frame_module(tmp_path, monkeypatch)
    monkeypatch.setattr("swissisoform.models.region_split", lambda site: ([(0, 9), (20, 29)], []))
    block = "a score=0\ns hg38.chr1 0 9 + 1000 ATGAAATAA\ns panTro6.chr1 0 9 + 1000 ATGAAATAA\n"
    monkeypatch.setattr(
        frame_module,
        "extract_maf",
        lambda hal_path, chrom, start, length, **kw: block if start == 0 else None,
    )

    class Site:
        tis_id = "t"
        chrom = "chr1"
        strand = "+"
        orf_exons = [(0, 29)]

    out = mod.annotate_site(Site())
    assert out["summary"]["status"] == "hal2maf_failed"
    assert out["primate_frac_intact"] is None
    assert ("t", "unique") not in mod.species_log
