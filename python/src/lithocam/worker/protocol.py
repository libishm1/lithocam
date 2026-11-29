# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The lithocam worker protocol, version 1: JSON frames over a byte stream (the worker's stdin and stdout).

A frame is one line of UTF-8 JSON ending in a newline. A frame may carry a binary attachment: its header has
"blob": {"n": length, "sha256": hex digest, "codec": "pickle5"}, and the n raw bytes follow the newline. The reader
checks the length and the digest; a mismatch is a ProtocolError.

Pickle is used only between lithocam processes of the same user, started by the pool (lithocam.worker.pool): it
round-trips move lists, arrays and plans exactly (types and bits). Never unpickle a blob from another source.

Requests carry "id" and "type"; replies carry the request's "id" and type "result", "error" or "progress".
Types: hello (sent by the worker when it starts), load_station, generate, plan_band, check_many, check_swept_many,
status, cancel, shutdown, debug_sleep (tests). docs: outputs/2026-11-16/speed3/DESIGN.md section 5.
"""
from __future__ import annotations

import hashlib
import json
import pickle
from typing import Optional, Tuple

PROTOCOL = 1
CODEC = "pickle5"
MAX_HEADER = 1 << 20          # a header line longer than this is a broken stream


class ProtocolError(Exception):
    """A malformed frame, a bad digest or a version mismatch."""


def pack(obj) -> bytes:
    return pickle.dumps(obj, protocol=5)


def unpack(data: bytes):
    return pickle.loads(data)


def encode(header: dict, blob: Optional[bytes] = None) -> bytes:
    """One frame as bytes: the JSON header line and the attachment."""
    h = dict(header)
    if blob is not None:
        h["blob"] = {"n": len(blob), "sha256": hashlib.sha256(blob).hexdigest(), "codec": CODEC}
    line = json.dumps(h, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"
    return line if blob is None else line + blob


def write_frame(stream, header: dict, blob: Optional[bytes] = None) -> None:
    """Write one frame and flush. The caller serialises writers (one lock per stream)."""
    stream.write(encode(header, blob))
    stream.flush()


def _read_exact(stream, n: int) -> bytes:
    parts, got = [], 0
    while got < n:
        b = stream.read(n - got)
        if not b:
            raise EOFError("stream ended inside an attachment ({} of {} bytes)".format(got, n))
        parts.append(b)
        got += len(b)
    return b"".join(parts)


def read_frame(stream) -> Tuple[dict, Optional[bytes]]:
    """(header, attachment or None). EOFError at the end of the stream; ProtocolError on a broken frame."""
    line = stream.readline(MAX_HEADER + 1)
    if not line:
        raise EOFError("end of stream")
    if not line.endswith(b"\n"):
        raise ProtocolError("header line without a newline ({} bytes)".format(len(line)))
    try:
        header = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ProtocolError("header is not JSON: {} ({!r})".format(e, line[:120])) from None
    if not isinstance(header, dict):
        raise ProtocolError("header is not an object")
    b = header.get("blob")
    if b is None:
        return header, None
    if not isinstance(b, dict) or b.get("codec") != CODEC or not isinstance(b.get("n"), int) or b["n"] < 0:
        raise ProtocolError("bad attachment description {!r}".format(b))
    data = _read_exact(stream, b["n"])
    if hashlib.sha256(data).hexdigest() != b.get("sha256"):
        raise ProtocolError("attachment digest mismatch ({} bytes)".format(b["n"]))
    return header, data


def check_hello(header: dict) -> None:
    """Raise ProtocolError unless `header` is a hello of this protocol version."""
    if header.get("type") != "hello":
        raise ProtocolError("expected hello, got {!r}".format(header.get("type")))
    if header.get("protocol") != PROTOCOL:
        raise ProtocolError("version mismatch: worker speaks protocol {!r}, this studio {}".format(
            header.get("protocol"), PROTOCOL))
