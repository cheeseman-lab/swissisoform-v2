"""Index raw MS/MS runs into the mass-binned library PepQuery searches with ``-ms``.

``convert`` reads one run's MGF on stdin (ThermoRawFileParser ``-s -f=0``) and writes
its spectra grouped by precursor mass, one gzip member per bin. ``merge`` joins every
run's members into ``<round(mass*10)>.mgf.gz``, the layout of PepQueryDB's libraries.
A spectrum without a precursor charge is written as 2+ and 3+, as PepQuery's own
indexer does.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

PROTON = 1.007276466
CHARGES_IF_UNKNOWN = (2, 3)


def mass_bin(mz: float, charge: int) -> int:
    """PepQuery's bin of a precursor: its neutral mass in tenths of a dalton."""
    return math.floor((mz - PROTON) * charge * 10 + 0.5)


def binned_spectra(lines: Iterator[str], run: str) -> Iterator[tuple[int, str]]:
    """``(bin, MGF block)`` for each spectrum, titled ``<run>:<scan>:<charge>``."""
    head: dict[str, str] = {}
    peaks: list[str] = []
    for line in lines:
        if line[:1].isdigit():
            mz, intensity = line.split()[:2]
            peaks.append(f"{float(mz):.4f} {float(intensity):.2f}\n")
        elif line.startswith("BEGIN IONS"):
            head, peaks = {}, []
        elif line.startswith("END IONS"):
            if not peaks:
                continue
            charge = head.get("CHARGE", "").strip("+ ")
            for z in (int(charge),) if charge else CHARGES_IF_UNKNOWN:
                block = (
                    f"BEGIN IONS\nTITLE={run}:{head['SCANS']}:{z}\nPEPMASS={head['PEPMASS']}\n"
                    f"RTINSECONDS={head.get('RTINSECONDS', '0')}\nCHARGE={z}+\n"
                    f"SCANS={head['SCANS']}\n{''.join(peaks)}END IONS\n"
                )
                yield mass_bin(float(head["PEPMASS"].split()[0]), z), block
        elif "=" in line:
            key, _, value = line.strip().partition("=")
            head[key] = value


def convert(run: str, out: Path) -> int:
    """Write *run*'s spectra to ``<out>/<run>.bins`` and their index beside it."""
    bins: dict[int, list[str]] = defaultdict(list)
    n = 0
    for b, block in binned_spectra(sys.stdin, run):
        bins[b].append(block)
        n += 1
    if not n:
        raise SystemExit(f"{run}: no MS2 spectra on stdin")
    index, pos = {}, 0
    with open(out / f"{run}.bins", "wb") as fh:
        for b in sorted(bins):
            data = gzip.compress("".join(bins[b]).encode(), 6, mtime=0)
            fh.write(data)
            index[b] = [pos, len(data)]
            pos += len(data)
    # Written last: a run without its index did not finish.
    (out / f"{run}.json").write_text(json.dumps({"n_spectra": n, "bins": index}))
    return n


def merge(runs: Path, out: Path, expected: int) -> None:
    """Join every run in *runs* into the library at *out*, which must not exist yet."""
    indexes = {p.stem: json.loads(p.read_text()) for p in sorted(runs.glob("*.json"))}
    if len(indexes) != expected:
        raise SystemExit(f"{runs}: {len(indexes)} finished runs, expected {expected}")
    out.mkdir(parents=True)
    where = defaultdict(list)
    for run, idx in indexes.items():
        for b, span in idx["bins"].items():
            where[b].append((run, *span))
    handles = {run: open(runs / f"{run}.bins", "rb") for run in indexes}
    try:
        for b, spans in where.items():
            with open(out / f"{b}.mgf.gz", "wb") as fh:
                for run, start, size in spans:
                    handles[run].seek(start)
                    fh.write(handles[run].read(size))
    finally:
        for fh in handles.values():
            fh.close()
    total = sum(i["n_spectra"] for i in indexes.values())
    lines = [f"total_ms_file={len(indexes)}", *(f"ms_file={r}" for r in indexes)]
    (out / "summary.txt").write_text("\n".join([*lines, f"total_msms_spectra={total}"]) + "\n")
    print(f"{out}: {total} spectra, {len(where)} bins, {len(indexes)} runs")


def main() -> None:
    """Parse the command line."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--run", required=True)
    c.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("merge")
    m.add_argument("--runs", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--expected", type=int, required=True, help="runs the dataset has")
    args = ap.parse_args()
    if args.cmd == "convert":
        print(f"{args.run}: {convert(args.run, args.out)} spectra", file=sys.stderr)
    else:
        merge(args.runs, args.out, args.expected)


if __name__ == "__main__":
    main()
