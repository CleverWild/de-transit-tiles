"""The file format of the tiles: named arrays, packed small, gzipped as a whole.

After gunzip:  b"TT01" | uint32 header length | JSON header | array bytes, one after another.
The header has "a": [[name, kind, number of values, number of bytes], …] and any other keys.
Kinds:
  v   signed integers as zigzag varints
  d   the same, but each value is the difference to the one before (the first to 0)
  b   bytes as they are
  s   UTF-8 strings joined by "\\n"
Files are deterministic: the same content gives the same bytes.
"""
import gzip
import json
import struct

import numpy as np

MAGIC = b"TT01"


def varints(values):
    a = np.asarray(values, dtype=np.int64)
    u = ((a << 1) ^ (a >> 63)).astype(np.uint64)
    size = np.ones(len(u), dtype=np.int64)
    for k in range(1, 10):
        more = u >= np.uint64(1) << np.uint64(7 * k)
        if not more.any():
            break
        size += more
    at = np.cumsum(size) - size
    out = np.zeros(int(size.sum()), dtype=np.uint8)
    for k in range(int(size.max()) if len(u) else 0):
        m = size > k
        out[at[m] + k] = ((u[m] >> np.uint64(7 * k)) & np.uint64(127)).astype(np.uint8) | ((size[m] > k + 1) * 128).astype(np.uint8)
    return out.tobytes()


def unvarints(data):
    b = np.frombuffer(data, dtype=np.uint8)
    if not len(b):
        return np.zeros(0, dtype=np.int64)
    last = np.flatnonzero(b < 128)
    first = np.concatenate([[0], last[:-1] + 1])
    shift = (np.arange(len(b)) - np.repeat(first, last - first + 1)) * 7
    u = np.add.reduceat((b & 127).astype(np.uint64) << shift.astype(np.uint64), first)
    return (u >> np.uint64(1)).astype(np.int64) ^ -(u & np.uint64(1)).astype(np.int64)


def pack(arrays, **meta):
    """arrays: {name: (kind, values)}"""
    head, blobs = [], []
    for name, (kind, v) in arrays.items():
        if kind == "s":
            v = [x.replace("\n", " ") for x in v]
            blob, n = "\n".join(v).encode(), len(v)
        elif kind == "b":
            blob = np.asarray(v, dtype=np.uint8).tobytes()
            n = len(blob)
        else:
            v = np.asarray(v, dtype=np.int64)
            n, blob = len(v), varints(np.diff(v, prepend=0) if kind == "d" else v)
        head.append([name, kind, n, len(blob)])
        blobs.append(blob)
    h = json.dumps({"a": head, **meta}, separators=(",", ":"), ensure_ascii=False).encode()
    return gzip.compress(MAGIC + struct.pack("<I", len(h)) + h + b"".join(blobs), 9, mtime=0)


def unpack(data):
    """({name: array or list of strings}, meta)"""
    data = gzip.decompress(data)
    if data[:4] != MAGIC:
        raise ValueError("not a tile")
    n = struct.unpack("<I", data[4:8])[0]
    meta = json.loads(data[8:8 + n])
    at, out = 8 + n, {}
    for name, kind, count, size in meta.pop("a"):
        blob = data[at:at + size]
        at += size
        if kind == "s":
            out[name] = blob.decode().split("\n") if count else []
        elif kind == "b":
            out[name] = np.frombuffer(blob, dtype=np.uint8)
        else:
            v = unvarints(blob)
            out[name] = np.cumsum(v) if kind == "d" else v
    return out, meta


def join(parts, **meta):
    """One file with the arrays of several, without touching their values."""
    heads, blobs, rest = [], [], {}
    for p in parts:
        p = gzip.decompress(p)
        n = struct.unpack("<I", p[4:8])[0]
        h = json.loads(p[8:8 + n])
        heads += h.pop("a")
        rest.update(h)
        blobs.append(p[8 + n:])
    h = json.dumps({"a": heads, **rest, **meta}, separators=(",", ":"), ensure_ascii=False).encode()
    return gzip.compress(MAGIC + struct.pack("<I", len(h)) + h + b"".join(blobs), 9, mtime=0)
