# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""WorkerBRep: the B-rep interface served by a worker process (lithocam.brep.worker).

- Started on the first call, then kept: the kernel's import cost is paid once per session.
- One request at a time (a lock); each waits at most `timeout` seconds (settable per client and per call with
  `with b.deadline(seconds):`).
- A timeout stops the worker and returns Fail(kind="timeout"). A worker that dies returns Fail(kind="crash"). In both
  cases the caller keeps running and the next call starts a new worker. Document handles carry the worker's
  generation ("w2:d1"); a handle from a stopped worker returns Fail(kind="input") instead of naming another document.
- `shutdown()` asks the worker to exit, then stops it if it does not. It runs at interpreter exit as well.

The interpreter: `python` when given; else this one when it can import the backend's package; else the one named by
LITHOCAM_MODEL_PYTHON (the separate modelling environment of docs/PART_MODELLING.md). With none,
every call returns Fail(kind="unavailable") with the reason.
"""
from __future__ import annotations

import atexit
import collections
import contextlib
import importlib.util
import json
import os
import queue
import subprocess
import sys
import threading
import time
import weakref
from pathlib import Path
from typing import Optional

from .api import BRep
from .results import Fail, decode

SRC = str(Path(__file__).resolve().parents[2])          # the folder holding the lithocam package
BACKEND_MODULE = {"occ": "OCP"}
PATH_ARGS = {"open": "path", "write_step": "path"}
_LIVE = weakref.WeakSet()


def find_python(backend: str = "occ", python: Optional[str] = None) -> Optional[str]:
    """The interpreter for the worker, or None (see the module text)."""
    if python:
        return python
    mod = BACKEND_MODULE.get(backend, "")
    if mod and importlib.util.find_spec(mod) is not None:
        return sys.executable
    env = os.environ.get("LITHOCAM_MODEL_PYTHON", "")
    if env and Path(env).exists():
        return env
    return None


class WorkerBRep(BRep):
    def __init__(self, backend: str = "occ", python: Optional[str] = None, timeout: float = 120.0,
                 start_timeout: float = 120.0, env: Optional[dict] = None):
        self.backend = backend
        self.python = python
        self.timeout = float(timeout)
        self.start_timeout = float(start_timeout)
        self.env = dict(env or {})
        self.proc: Optional[subprocess.Popen] = None
        self.generation = 0
        self.hello = None
        self._lines: "queue.Queue[Optional[str]]" = queue.Queue()
        self._stderr = collections.deque(maxlen=60)
        self._lock = threading.RLock()
        self._id = 0
        _LIVE.add(self)

    # ---- process
    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    @property
    def pid(self) -> Optional[int]:
        return self.proc.pid if self.running else None

    def stderr_tail(self, n: int = 10) -> str:
        return "\n".join(list(self._stderr)[-n:])

    def _start(self):
        py = find_python(self.backend, self.python)
        if py is None:
            return Fail("no Python with the '{}' backend's package ({}): install the optional extra in a separate "
                        "environment and set LITHOCAM_MODEL_PYTHON to its interpreter (docs/BREP_WORKER.md)".format(
                            self.backend, BACKEND_MODULE.get(self.backend, "?")), "unavailable", "start")
        env = dict(os.environ)
        env.update(self.env)
        env["PYTHONPATH"] = SRC + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["PYTHONIOENCODING"] = "utf-8"
        try:
            proc = subprocess.Popen([py, "-u", "-m", "lithocam.brep.worker", "--backend", self.backend],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
                                    cwd=SRC)
        except OSError as e:
            return Fail("cannot start the worker with {}: {}".format(py, e), "unavailable", "start")
        self.proc = proc
        self.generation += 1
        self._lines = q = queue.Queue()
        threading.Thread(target=_pump, args=(proc.stdout, q), daemon=True).start()
        threading.Thread(target=_drain, args=(proc.stderr, self._stderr), daemon=True).start()
        line = self._next_line(self.start_timeout)
        if line is None or line is _TIMEOUT:
            why = "did not answer within {:g} s".format(self.start_timeout) if line is _TIMEOUT else \
                "exited with status {}".format(self._exit_code())
            self._kill()
            return Fail("the worker {} at start; stderr: {}".format(why, self.stderr_tail(5) or "(empty)"),
                        "unavailable", "start")
        try:
            msg = json.loads(line)
        except ValueError:
            self._kill()
            return Fail("the worker's first line is not the protocol hello: {!r}".format(line[:200]), "protocol",
                        "start")
        if not msg.get("ok"):
            self._kill()
            return Fail(str(msg.get("fail", "the worker refused to start")), msg.get("kind", "unavailable"), "start")
        self.hello = decode(msg)
        return None

    def _exit_code(self):
        try:
            return self.proc.wait(timeout=5) if self.proc is not None else None
        except subprocess.TimeoutExpired:
            return None

    def _next_line(self, timeout: float):
        try:
            return self._lines.get(timeout=timeout)
        except queue.Empty:
            return _TIMEOUT

    def _kill(self):
        p, self.proc = self.proc, None
        if p is None:
            return
        with contextlib.suppress(OSError):
            p.kill()
        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
            p.wait(timeout=10)
        for s in (p.stdin, p.stdout, p.stderr):
            with contextlib.suppress(OSError, ValueError):
                s.close()

    def shutdown(self, wait: float = 10.0):
        with self._lock:
            p = self.proc
            if p is None:
                return
            if p.poll() is None:
                with contextlib.suppress(OSError, ValueError):
                    p.stdin.write(b'{"id":0,"op":"shutdown"}\n')
                    p.stdin.flush()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    p.wait(timeout=wait)
            self._kill()

    @contextlib.contextmanager
    def deadline(self, seconds: float):
        """Within the block, each request waits at most `seconds`."""
        old, self.timeout = self.timeout, float(seconds)
        try:
            yield self
        finally:
            self.timeout = old

    # ---- requests
    def _call(self, op: str, **args):
        with self._lock:
            return self._request(op, args, self.timeout)

    def raw(self, op: str, timeout: Optional[float] = None, **args):
        """Send any op name (the worker's test calls among them). For tests and diagnosis."""
        with self._lock:
            return self._request(op, args, self.timeout if timeout is None else float(timeout))

    def _request(self, op, args, timeout):
        if not self.running:
            if self.proc is not None:
                self._kill()
            f = self._start()
            if f is not None:
                return f
        stale: list = []
        args = self._local_handles(args, stale)
        if stale:
            return Fail("document {!r} belongs to a worker that has stopped (a crash, a timeout or a shutdown); "
                        "open it again".format(stale[0]), "input", op)
        if op in PATH_ARGS and args.get(PATH_ARGS[op]):
            args[PATH_ARGS[op]] = str(Path(args[PATH_ARGS[op]]).resolve())
        self._id += 1
        rid = self._id
        try:
            line = json.dumps({"id": rid, "op": op, "args": args}, separators=(",", ":"))
        except (TypeError, ValueError) as e:
            return Fail("arguments of {!r} are not plain data: {}".format(op, e), "input", op)
        try:
            self.proc.stdin.write(line.encode("utf-8") + b"\n")
            self.proc.stdin.flush()
        except (OSError, ValueError):
            return self._crashed(op)
        t_end = time.monotonic() + timeout
        while True:
            left = t_end - time.monotonic()
            got = self._next_line(max(left, 0.0)) if left > 0 else _TIMEOUT
            if got is _TIMEOUT:
                self._kill()
                return Fail("'{}' took longer than {:g} s; the worker was stopped and starts again on the next call "
                            "(open documents are gone)".format(op, timeout), "timeout", op)
            if got is None:
                return self._crashed(op)
            try:
                msg = json.loads(got)
            except ValueError:
                continue                                  # not protocol (the worker keeps fd 1 clean; be lenient)
            if msg.get("id") != rid:
                continue
            res = decode(msg) if ("data" in msg or not msg.get("ok")) else msg     # test calls answer a bare dict
            if hasattr(res, "doc") and isinstance(getattr(res, "doc"), str) and not isinstance(res, Fail):
                res.doc = "w{}:{}".format(self.generation, res.doc)
            return res

    def _local_handles(self, v, stale, key=""):
        """The arguments with this worker's handles ("w2:d1") turned into its local ones ("d1"), wherever they sit
        (a "doc" argument, a list of documents, a curve record naming an edge). Handles of an older worker go to
        `stale`."""
        if isinstance(v, dict):
            return {k: self._local_handles(x, stale, k) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [self._local_handles(x, stale, key) for x in v]
        if isinstance(v, str) and key.startswith("doc"):
            gen, _, local = v.partition(":")
            if not local or gen != "w{}".format(self.generation):
                stale.append(v)
                return v
            return local
        return v

    def _crashed(self, op):
        code = self._exit_code()
        tail = self.stderr_tail(5)
        self._kill()
        return Fail("the worker process exited (status {}) during '{}'; the caller is unaffected and the next call "
                    "starts a new worker{}".format(code, op, "; stderr: " + tail if tail else ""), "crash", op)


_TIMEOUT = object()


def _pump(stream, q):
    try:
        for raw in iter(stream.readline, b""):
            q.put(raw.decode("utf-8", "replace").rstrip("\r\n"))
    except (OSError, ValueError):
        pass
    q.put(None)


def _drain(stream, dq):
    try:
        for raw in iter(stream.readline, b""):
            dq.append(raw.decode("utf-8", "replace").rstrip("\r\n"))
    except (OSError, ValueError):
        pass


@atexit.register
def _shutdown_all():
    for w in list(_LIVE):
        with contextlib.suppress(Exception):
            w.shutdown(wait=2.0)
