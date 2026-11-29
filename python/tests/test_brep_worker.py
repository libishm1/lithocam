# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The B-rep worker process: protocol, crash, timeout, restart, shutdown (lithocam.brep.worker, .client).

Each test starts its own worker (at most one at a time) with the test calls enabled, and stops it at the end.
"""
import json
import subprocess
import sys

import pytest

from brep_support import STEP_FILES, WORKER_PY, need_worker, ok
from lithocam.brep import Fail
from lithocam.brep.client import SRC, WorkerBRep
from lithocam.brep.results import DocInfo

TEST_ENV = {"LITHOCAM_BREP_TEST_OPS": "1"}


@pytest.fixture
def worker():
    need_worker()
    w = WorkerBRep(timeout=120.0, env=TEST_ENV)
    assert not isinstance(w.info(), Fail)
    yield w
    w.shutdown()
    assert not w.running


def test_noise_on_stdout_does_not_break_the_protocol(worker):
    r = worker.raw("_print")
    assert r == {"id": r["id"], "ok": True, "type": "printed"}
    d = ok(worker.open(str(STEP_FILES[0])))
    assert isinstance(d, DocInfo) and d.doc.startswith("w1:")


def test_crash_returns_a_typed_failure_and_the_next_call_restarts(worker):
    d = ok(worker.open(str(STEP_FILES[0])))
    pid = worker.pid
    f = worker.raw("_crash")
    assert isinstance(f, Fail) and f.kind == "crash" and "status 3" in f.reason
    assert not worker.running
    stale = worker.face(d.doc, 0)
    assert isinstance(stale, Fail) and stale.kind == "input" and "open it again" in stale.reason
    d2 = ok(worker.open(str(STEP_FILES[0])))
    assert d2.doc.startswith("w2:") and worker.pid != pid and ok(worker.face(d2.doc, 0)).kind


def test_timeout_stops_the_worker_and_the_caller_goes_on(worker):
    ok(worker.info())
    with worker.deadline(0.5):
        f = worker.raw("_sleep", seconds=30)
    assert isinstance(f, Fail) and f.kind == "timeout" and not worker.running
    assert worker.timeout == 120.0
    assert ok(worker.info()).backend == "occ" and worker.running


def test_shutdown_is_clean_and_repeatable(worker):
    ok(worker.info())
    p = worker.proc
    worker.shutdown()
    assert p.poll() == 0                          # exited by the protocol, not killed
    worker.shutdown()
    assert ok(worker.info()).backend == "occ"     # a call after shutdown starts a new worker


def test_unavailable_interpreters_are_typed_failures(tmp_path):
    w = WorkerBRep(python=str(tmp_path / "no_python.exe"))
    f = w.info()
    assert isinstance(f, Fail) and f.kind == "unavailable"
    plain = sys.executable
    if subprocess.run([plain, "-c", "import OCP"], capture_output=True).returncode != 0:
        f = WorkerBRep(python=plain).info()
        assert isinstance(f, Fail) and f.kind == "unavailable" and "OCP" in f.reason


def test_protocol_by_hand():
    """The documented framing: hello line, request, response, a bad line, shutdown."""
    need_worker()
    import os
    env = dict(os.environ, PYTHONPATH=SRC, PYTHONIOENCODING="utf-8")
    p = subprocess.Popen([WORKER_PY, "-u", "-m", "lithocam.brep.worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, env=env, cwd=SRC)
    try:
        req = [{"id": 1, "op": "make", "args": {"kind": "box", "params": {"size": [1, 2, 3]}}},
               {"id": 2, "op": "mass", "args": {"doc": "d1"}}, "not json", {"id": 4, "op": "nope", "args": {}},
               {"id": 5, "op": "shutdown"}]
        text = "\n".join(r if isinstance(r, str) else json.dumps(r) for r in req) + "\n"
        out, _ = p.communicate(text.encode(), timeout=120)
    finally:
        if p.poll() is None:
            p.kill()
    lines = [json.loads(x) for x in out.decode().splitlines() if x.strip()]
    assert lines[0]["hello"] == "lithocam.brep" and lines[0]["protocol"] == 1 and lines[0]["ok"]
    by = {m.get("id"): m for m in lines[1:]}
    assert by[1]["type"] == "DocInfo" and by[1]["data"]["faces"] == 6
    assert by[2]["type"] == "MassProps" and by[2]["data"]["volume"] == pytest.approx(6.0)
    assert by[None]["kind"] == "protocol"
    assert by[4]["ok"] is False and by[4]["kind"] == "input"
    assert by[5] == {"id": 5, "ok": True, "type": "shutdown"} and p.returncode == 0
