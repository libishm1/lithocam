# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The B-rep worker process: one backend, one request at a time, JSON lines over stdio.

    python -m lithocam.brep.worker [--backend occ]

Protocol (version 1), one JSON object per line, UTF-8:

- On start the worker writes a hello line: {"hello": "lithocam.brep", "protocol": 1, "ok": true,
  "type": "BackendInfo", "data": {...}}. When the backend cannot load: {"hello": ..., "ok": false, "kind":
  "unavailable", "fail": "<reason>"} and exit status 2.
- Request: {"id": <int>, "op": "<call>", "args": {<keyword arguments of the call>}}.
- Response: {"id": <same>, "ok": true, "type": "<result class>", "data": {...}} or {"id": <same>, "ok": false,
  "kind": "<input|kernel|...>", "fail": "<reason>", "op": "<call>"}. numpy arrays travel as
  {"__nd__": "<dtype>", "shape": [...], "b64": "<raw bytes, base64>"} (lithocam.brep.results).
- {"id": n, "op": "shutdown"} answers {"id": n, "ok": true, "type": "shutdown"} and exits 0. End of input exits 0.

The kernel may print to standard output. The worker moves file descriptor 1 onto standard error before loading the
backend and writes the protocol on a private copy of the original descriptor, so stray prints never corrupt it.

Test calls exist only when LITHOCAM_BREP_TEST_OPS=1: "_crash" (the process exits at once with status 3),
"_sleep" (args: seconds), "_print" (writes to standard output from Python and from the C runtime).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

PROTOCOL = 1


def _protocol_stream():
    """A writer on the original stdout; fd 1 and sys.stdout then point at stderr."""
    sys.stdout.flush()
    fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return os.fdopen(fd, "w", encoding="utf-8", newline="\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lithocam.brep.worker")
    ap.add_argument("--backend", default="occ")
    a = ap.parse_args(argv)
    out = _protocol_stream()

    def send(obj):
        out.write(json.dumps(obj, separators=(",", ":"), allow_nan=True) + "\n")
        out.flush()

    from .api import DirectBRep, load_backend  # noqa: PLC0415
    from .results import encode  # noqa: PLC0415
    hello = {"hello": "lithocam.brep", "protocol": PROTOCOL}
    try:
        b = DirectBRep(load_backend(a.backend))
    except Exception as e:  # noqa: BLE001 - reported to the caller as a typed failure
        send(dict(hello, ok=False, kind="unavailable",
                  fail="backend {!r} cannot load: {}: {}".format(a.backend, type(e).__name__, e)))
        return 2
    send(dict(hello, **encode(b.info())))
    tests = os.environ.get("LITHOCAM_BREP_TEST_OPS") == "1"
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            rid, op, args = req.get("id"), req["op"], req.get("args") or {}
            if not isinstance(args, dict):
                raise ValueError("args must be an object")
        except (ValueError, KeyError, AttributeError) as e:
            send({"id": None, "ok": False, "kind": "protocol", "fail": "bad request line: {}".format(e)})
            continue
        if op == "shutdown":
            send({"id": rid, "ok": True, "type": "shutdown"})
            return 0
        if tests and op == "_crash":
            os._exit(3)
        if tests and op == "_sleep":
            time.sleep(float(args.get("seconds", 1.0)))
            send({"id": rid, "ok": True, "type": "slept"})
            continue
        if tests and op == "_print":
            print("noise from Python on stdout")
            os.write(1, b"noise on file descriptor 1\n")
            send({"id": rid, "ok": True, "type": "printed"})
            continue
        try:
            res = encode(b.dispatch(op, args))
        except Exception as e:  # noqa: BLE001 - an encoding error is still a typed answer
            res = {"ok": False, "kind": "protocol", "fail": "cannot encode the result: {}".format(e), "op": op}
        send(dict(res, id=rid))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
