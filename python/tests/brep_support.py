# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Shared fixtures of the lithocam.brep tests.

The B-rep backend needs OCP. Two ways to reach it, and each test that takes `iface` runs once per way it can:

- "direct": OCP imports in this Python;
- "worker": a worker process in this Python, or in the one LITHOCAM_MODEL_PYTHON names (a separate modelling
  environment, docs/BREP_WORKER.md).

With neither, those tests skip with the reason. Tests of plain data (results, protocol framing) run everywhere.
"""
import importlib.util
from pathlib import Path

import pytest

from lithocam.brep import DirectBRep, Fail, load_backend
from lithocam.brep.client import WorkerBRep, find_python

STEP_DIR = Path(__file__).resolve().parent / "data" / "step"
STEP_FILES = sorted(STEP_DIR.glob("*.step"))
HAVE_DIRECT = importlib.util.find_spec("OCP") is not None
WORKER_PY = find_python("occ")
WORKER_TIMEOUT_S = 240.0


def _skip_reason(mode):
    if mode == "direct" and not HAVE_DIRECT:
        return "OCP (OpenCascade) is not installed in this Python"
    if mode == "worker" and WORKER_PY is None:
        return "no Python with OCP for the worker (install OCP here or set LITHOCAM_MODEL_PYTHON)"
    return None


@pytest.fixture(scope="module", params=["direct", "worker"])
def iface(request):
    why = _skip_reason(request.param)
    if why:
        pytest.skip(why)
    if request.param == "direct":
        yield DirectBRep(load_backend("occ"))
        return
    w = WorkerBRep(timeout=WORKER_TIMEOUT_S)
    info = w.info()
    if isinstance(info, Fail):
        pytest.skip("the worker does not start: {}".format(info))
    yield w
    w.shutdown()


def need_worker():
    if WORKER_PY is None:
        pytest.skip(_skip_reason("worker"))


def ok(r):
    """The result, or a test failure that names the Fail."""
    assert not isinstance(r, Fail), str(r)
    return r
