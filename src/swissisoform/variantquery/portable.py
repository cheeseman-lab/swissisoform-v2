"""The ORF index as a compact binary file, readable with the standard library alone.

The browser scan (issue #33, step 2) runs this package under Pyodide, where
pyarrow would cost tens of MB to download, so the index it scans against is served
in this form instead of as ``orf_index.parquet``. It is the packed
:class:`~swissisoform.variantquery.index.OrfColumns` written out as they sit in
memory, so :func:`from_portable` rebuilds the same :class:`OrfIndex` the server
builds from the parquet with one ``array.frombytes`` per integer column — no
per-number Python objects at any point, which is what keeps the tab's peak memory
near the size of the data.

Layout (the whole file gzip-compressed, ``mtime=0`` so the bytes depend only on
the index and stay cacheable under a version-keyed URL)::

    b"SWISSORF"                      magic
    uint32 little-endian             length of the header
    header (UTF-8 JSON)              {"format": 2, "version", "n",
                                      "strings": {field: [str, …]},
                                      "blobs": {name: [offset, length]}}
    blobs, back to back              int64 little-endian arrays (ints, interval
                                     bounds and offsets, sequence-pool bounds and
                                     ids) and the UTF-8 sequence pool

Blob names are ``ints.<field>``, ``bounds.<field>``, ``offsets.<field>``,
``cds_ids.<field>``, ``cds_bounds`` and ``cds_pool``.
"""

from __future__ import annotations

import gzip
import io
import json
import struct
import sys
import zlib
from array import array
from typing import Any, BinaryIO

from swissisoform.variantquery.index import (
    CDS_FIELDS,
    INT_FIELDS,
    INTERVAL_FIELDS,
    STRING_FIELDS,
    OrfColumns,
    OrfIndex,
    interned,
)

#: Bump when the layout above changes; :func:`from_portable` refuses other values.
PORTABLE_FORMAT = 2

MAGIC = b"SWISSORF"

#: Bytes decompressed per read (see :func:`_read_exactly`).
_READ_CHUNK = 1 << 20


def _le_bytes(values: array) -> bytes:
    if sys.byteorder == "little":
        return values.tobytes()
    swapped = array(values.typecode, values)
    swapped.byteswap()
    return swapped.tobytes()


def _from_le(data: bytes | bytearray) -> array:
    values = array("q")
    values.frombytes(data)
    if sys.byteorder != "little":
        values.byteswap()
    return values


def to_portable(index: OrfIndex) -> bytes:
    """Serialise ``index`` (see the module docstring)."""
    columns = index.columns
    blobs: list[tuple[str, bytes]] = []
    for field in INT_FIELDS:
        blobs.append((f"ints.{field}", _le_bytes(columns.ints[field])))
    for field in INTERVAL_FIELDS:
        blobs.append((f"bounds.{field}", _le_bytes(columns.bounds[field])))
        blobs.append((f"offsets.{field}", _le_bytes(columns.offsets[field])))
    for field in CDS_FIELDS:
        blobs.append((f"cds_ids.{field}", _le_bytes(columns.cds_ids[field])))
    blobs.append(("cds_bounds", _le_bytes(columns.cds_bounds)))
    # cds_bounds are character offsets written over UTF-8 bytes: they agree only
    # because the pool is ASCII. check() refuses a pool where they would not.
    blobs.append(("cds_pool", columns.cds_pool.encode("utf-8")))

    table: dict[str, list[int]] = {}
    position = 0
    for name, data in blobs:
        table[name] = [position, len(data)]
        position += len(data)
    header = json.dumps(
        {
            "format": PORTABLE_FORMAT,
            "version": index.version,
            "n": columns.n,
            "strings": {field: columns.strings[field] for field in STRING_FIELDS},
            "blobs": table,
        },
        separators=(",", ":"),
    ).encode("utf-8")
    body = b"".join([MAGIC, struct.pack("<I", len(header)), header] + [d for _, d in blobs])
    return gzip.compress(body, compresslevel=6, mtime=0)


def _blob_names() -> list[str]:
    """Every blob :func:`from_portable` reads, as :func:`to_portable` names them."""
    names = [f"ints.{field}" for field in INT_FIELDS]
    for field in INTERVAL_FIELDS:
        names += [f"bounds.{field}", f"offsets.{field}"]
    names += [f"cds_ids.{field}" for field in CDS_FIELDS]
    return names + ["cds_bounds", "cds_pool"]


def _read_exactly(stream: BinaryIO, length: int, what: str) -> bytearray:
    """``length`` bytes into one buffer, so a large blob is never held twice.

    Read a chunk at a time: gzip decompresses each read into a temporary of the
    size asked for, so one whole-blob read would hold the blob twice anyway.
    """
    buffer = bytearray(length)
    view = memoryview(buffer)
    filled = 0
    while filled < length:
        got = stream.readinto(view[filled : filled + _READ_CHUNK])
        if not got:
            raise ValueError(f"{what} lies outside the file")
        filled += got
    return buffer


def _stated_size(raw: BinaryIO) -> int | None:
    """The uncompressed size from the gzip trailer, to bound every extent read.

    Without it a corrupt length would allocate its buffer before the stream ran
    short. ``None`` when the source cannot seek; the reads still stop at the end.
    """
    if not raw.seekable():
        return None
    start = raw.tell()
    raw.seek(0, io.SEEK_END)
    if raw.tell() - start < 4:
        raw.seek(start)
        return 0
    raw.seek(-4, io.SEEK_END)
    (size,) = struct.unpack("<I", raw.read(4))
    raw.seek(start)
    return size


def from_portable(source: bytes | BinaryIO) -> OrfIndex:
    """Rebuild the :class:`OrfIndex` from :func:`to_portable` output.

    ``source`` is the file's bytes or a binary file object. Either way it is
    decompressed as a stream, one blob at a time, each converted before the next
    is read: the decompressed file is never whole in memory, which is what sets the
    browser tab's peak while the index loads.

    Raises:
        ValueError: If the bytes are not this format, a format this code does not
            know, or a file whose parts disagree (checked here, so a bad file fails
            at load rather than on whichever query first reaches the damage).
    """
    raw = io.BytesIO(source) if isinstance(source, (bytes, bytearray, memoryview)) else source
    stream = gzip.GzipFile(fileobj=raw, mode="rb")
    try:
        return _read_portable(stream, _stated_size(raw))
    # EOFError: a truncated download; zlib.error: a corrupt stream behind a valid
    # header; OSError: a bad header or checksum.
    except (OSError, EOFError, zlib.error) as exc:
        raise ValueError(f"not a portable ORF index: {exc}") from exc


def _read_portable(stream: BinaryIO, size: int | None) -> OrfIndex:
    def within(end: int, what: str) -> None:
        if size is not None and end > size:
            raise ValueError(f"{what} lies outside the file")

    if stream.read(len(MAGIC)) != MAGIC:
        raise ValueError("not a portable ORF index: bad magic")
    # Any malformed layout is the one documented error, not whatever the parse hit.
    malformed = (KeyError, TypeError, ValueError, IndexError, struct.error)
    try:
        (header_len,) = struct.unpack("<I", stream.read(4))
        base = len(MAGIC) + 4 + header_len
        within(base, "the header")
        header = json.loads(_read_exactly(stream, header_len, "the header"))
        format_ = header.get("format")
    except (*malformed, AttributeError) as exc:
        raise ValueError(f"not a portable ORF index: {exc!r}") from exc
    if format_ != PORTABLE_FORMAT:
        raise ValueError(f"unknown portable ORF index format: {format_!r}")

    try:
        # A stream reads forward only, so blobs are read in file order; the writer
        # lays them out back to back, and one that overlaps another is refused.
        table = {name: header["blobs"][name] for name in _blob_names()}
        for name, (offset, length) in table.items():
            if not (isinstance(offset, int) and isinstance(length, int)):
                raise ValueError(f"blob {name} has a non-integer extent")
            if offset < 0 or length < 0:
                raise ValueError(f"blob {name} lies outside the file")
            within(base + offset + length, f"blob {name}")
        parts: dict[str, Any] = {}
        position = 0
        for name, (offset, length) in sorted(table.items(), key=lambda item: tuple(item[1])):
            if offset < position:
                raise ValueError(f"blob {name} overlaps the blob before it")
            if offset > position:
                _read_exactly(stream, offset - position, f"the gap before blob {name}")
            data = _read_exactly(stream, length, f"blob {name}")
            parts[name] = str(data, "utf-8") if name == "cds_pool" else _from_le(data)
            del data
            position = offset + length

        columns = OrfColumns(
            strings={field: interned(header["strings"][field]) for field in STRING_FIELDS},
            ints={field: parts[f"ints.{field}"] for field in INT_FIELDS},
            bounds={field: parts[f"bounds.{field}"] for field in INTERVAL_FIELDS},
            offsets={field: parts[f"offsets.{field}"] for field in INTERVAL_FIELDS},
            cds_pool=parts["cds_pool"],
            cds_bounds=parts["cds_bounds"],
            cds_ids={field: parts[f"cds_ids.{field}"] for field in CDS_FIELDS},
        )
        if header["n"] != columns.n:
            raise ValueError(f"header says {header['n']} ORFs, the columns hold {columns.n}")
        columns.check()
    except malformed as exc:
        raise ValueError(f"not a portable ORF index: {exc!r}") from exc
    return OrfIndex(columns, version=str(header.get("version") or ""))
