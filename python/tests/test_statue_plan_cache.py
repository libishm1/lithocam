# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Pass plans shared between processes as files (studio.statue_ops._shared, LITHOCAM_PLAN_CACHE; 2026-11-22): a
plan read back equals the plan computed bit for bit (arrays, dtypes, pass order, families, gaps), a second process
reads instead of computing, the leftover of a chain is shared the same way, a lock left by a dead process is taken
over, a damaged file is computed again, a change of the cutter's geometry is another file, and "0" turns the files
off."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("lithocam.studio.core")

from lithocam import statue as S  # noqa: E402
from lithocam.studio import cam, statue_ops as O  # noqa: E402
from lithocam.studio.core import lc  # noqa: E402

from test_statue import mushroom  # noqa: E402
from test_statue_studio import FIN, TOOLS_CSV, _write_stl  # noqa: E402

P_FIN = {k: v for k, v in FIN.items() if k != "tool"}


@pytest.fixture()
def case(tmp_path, monkeypatch):
    V, F = mushroom()
    _write_stl(tmp_path / "part.stl", V, F)
    (tmp_path / "tools.csv").write_text(TOOLS_CSV)
    tools = {t.id: t for t in lc.read_tool_library(str(tmp_path / "tools.csv")).tools}
    tris = cam.load_stl(tmp_path / "part.stl")
    cache = tmp_path / "plans"
    monkeypatch.setenv("LITHOCAM_PLAN_CACHE", str(cache))
    monkeypatch.setattr(O, "_CACHE", {})
    monkeypatch.setattr(O, "_plan_state", {})
    for k in O.PLAN_CACHE_COUNTS:
        monkeypatch.setitem(O.PLAN_CACHE_COUNTS, k, 0)
    return tris, tools, cache


def _same(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        for nm in ("tips", "axes", "centres"):
            u, v = getattr(x, nm), getattr(y, nm)
            assert u.dtype == v.dtype == np.float64 and u.tobytes() == v.tobytes()
        assert x.family == y.family and x.closed == y.closed
        assert (x.gap is None) == (y.gap is None)
        if x.gap is not None:
            assert np.asarray(x.gap).tobytes() == np.asarray(y.gap).tobytes()


def _passes(kind, tris, tool, p):
    return O._passes(kind, tris, tool, O._with_defaults(kind, dict(p)))


def test_a_plan_read_back_is_the_plan_computed(case):
    tris, tools, cache = case
    first = _passes("statue_finish5", tris, tools["B6"], P_FIN)
    rep1 = dict(O.REPORTS["_plan"]["statue_finish5"])
    assert O.PLAN_CACHE_COUNTS["made"] == 1 and O.PLAN_CACHE_COUNTS["hits"] == 0
    assert len(list(cache.glob("*.npz"))) == 1 and not list(cache.glob("*.lock"))
    O._CACHE.clear()                                   # as another process: nothing in memory
    again = _passes("statue_finish5", tris, tools["B6"], P_FIN)
    assert O.PLAN_CACHE_COUNTS["hits"] == 1 and O.PLAN_CACHE_COUNTS["made"] == 1
    assert len(first) >= 2
    _same(first, again)
    assert json.dumps(O.REPORTS["_plan"]["statue_finish5"], sort_keys=True, default=float) == \
        json.dumps(rep1, sort_keys=True, default=float)
    # and the moves a step makes from it are the same
    m1 = O.statue_finish5(tris, None, tools["B6"], None, **P_FIN)
    O._CACHE.clear()
    m2 = O.statue_finish5(tris, None, tools["B6"], None, **P_FIN)
    assert len(m1) == len(m2) and all(a[0] == b[0] and np.asarray(a[1]).tobytes() == np.asarray(b[1]).tobytes() and
                                      np.asarray(a[2]).tobytes() == np.asarray(b[2]).tobytes() for a, b in zip(m1, m2))


def test_the_files_off_gives_the_same_plan(case, monkeypatch):
    tris, tools, cache = case
    with_files = _passes("statue_finish5", tris, tools["B6"], P_FIN)
    monkeypatch.setenv("LITHOCAM_PLAN_CACHE", "0")
    monkeypatch.setattr(O, "_plan_state", {})
    O._CACHE.clear()
    off = _passes("statue_finish5", tris, tools["B6"], P_FIN)
    assert O.PLAN_CACHE_COUNTS["off"] >= 1
    _same(with_files, off)


def test_rest_step_reads_the_leftover_and_the_earlier_passes(case):
    """A rest step after a ball: its own plan, the ball's plan and the chain's leftover are three files; a second
    process generating the rest step computes nothing."""
    tris, tools, cache = case
    prev = [{"kind": "statue_finish5", "tool": O.tool_spec(tools["B6"]), "params": dict(P_FIN)}]
    p = dict(P_FIN, previous=json.dumps(prev), leftover_tol=0.2, mode="rest", stepover=2.0, step=2.0)
    a = _passes("statue_rest", tris, tools["TB1"], p)
    made = O.PLAN_CACHE_COUNTS["made"]
    assert made == 3 and len(list(cache.glob("*.npz"))) == 3
    rep_a = dict(O.REPORTS["_plan"]["statue_rest"])
    O._CACHE.clear()
    b = _passes("statue_rest", tris, tools["TB1"], p)
    assert O.PLAN_CACHE_COUNTS["made"] == made and O.PLAN_CACHE_COUNTS["hits"] == 1     # the rest plan alone is read
    _same(a, b)
    assert O.REPORTS["_plan"]["statue_rest"]["left_before_cm2"] == rep_a["left_before_cm2"]
    # the leftover itself, read from its file by a process that needs it
    O._CACHE.clear()
    g1 = O._leftover_gap(tris, prev, O._with_defaults("statue_rest", dict(p)))
    assert O.PLAN_CACHE_COUNTS["made"] == made
    monkeypatch_off = os.environ["LITHOCAM_PLAN_CACHE"]
    os.environ["LITHOCAM_PLAN_CACHE"] = "0"
    try:
        O._plan_state.clear()
        O._CACHE.clear()
        g0 = O._leftover_gap(tris, prev, O._with_defaults("statue_rest", dict(p)))
    finally:
        os.environ["LITHOCAM_PLAN_CACHE"] = monkeypatch_off
        O._plan_state.clear()
    assert g0.dtype == g1.dtype and g0.tobytes() == g1.tobytes()


def test_another_cutter_geometry_is_another_file(case):
    tris, tools, cache = case
    _passes("statue_finish5", tris, tools["B6"], P_FIN)
    O._CACHE.clear()
    _passes("statue_finish5", tris, tools["B6"], dict(P_FIN, extension="10,30"))     # a longer holder stack
    assert O.PLAN_CACHE_COUNTS["made"] == 2 and len(list(cache.glob("*.npz"))) == 2


def test_a_dead_makers_lock_is_taken_over_and_a_damaged_file_is_made_again(case):
    tris, tools, cache = case
    calls = []

    def fn():
        calls.append(1)
        return np.arange(5.0)
    dump, load = (lambda v: {"v": v}), (lambda z: z["v"].copy())
    f = cache / (O._key("plan", "k1", O._code_stamp()) + ".npz")
    cache.mkdir(parents=True, exist_ok=True)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    f.with_suffix(".lock").write_text(str(dead.pid))                   # a maker that died
    assert np.array_equal(O._shared("k1", fn, dump, load), np.arange(5.0)) and len(calls) == 1
    assert f.is_file() and not f.with_suffix(".lock").exists()
    assert np.array_equal(O._shared("k1", fn, dump, load), np.arange(5.0)) and len(calls) == 1    # read
    f.write_bytes(b"not an npz")
    assert np.array_equal(O._shared("k1", fn, dump, load), np.arange(5.0)) and len(calls) == 2    # made again
    assert np.array_equal(O._shared("k1", fn, dump, load), np.arange(5.0)) and len(calls) == 2


CHILD = """
import json, sys, time
import numpy as np
from lithocam.studio import cam, statue_ops as O
from lithocam.studio.core import lc
tools = {t.id: t for t in lc.read_tool_library(sys.argv[2]).tools}
tris = cam.load_stl(sys.argv[1])
p = json.loads(sys.argv[3])
t0 = time.perf_counter()
ps = O._passes("statue_finish5", tris, tools["B6"], O._with_defaults("statue_finish5", p))
import hashlib
h = hashlib.sha1(b"".join(q.tips.tobytes() + q.axes.tobytes() for q in ps)).hexdigest()
print(json.dumps({"hash": h, "counts": O.PLAN_CACHE_COUNTS, "n": len(ps)}))
"""


def test_two_processes_at_once_compute_the_plan_once(case, tmp_path):
    tris, tools, cache = case
    env = dict(os.environ, LITHOCAM_PLAN_CACHE=str(cache))
    args = [sys.executable, "-c", CHILD, str(tmp_path / "part.stl"), str(tmp_path / "tools.csv"), json.dumps(P_FIN)]
    procs = [subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
             for _ in range(2)]
    outs = [json.loads(pr.communicate(timeout=600)[0].strip().splitlines()[-1]) for pr in procs]
    assert outs[0]["hash"] == outs[1]["hash"] and outs[0]["n"] >= 2
    assert sum(o["counts"]["made"] for o in outs) == 1 and sum(o["counts"]["hits"] for o in outs) == 1
    here = _passes("statue_finish5", tris, tools["B6"], P_FIN)                 # this process reads the same plan
    import hashlib
    assert hashlib.sha1(b"".join(q.tips.tobytes() + q.axes.tobytes() for q in here)).hexdigest() == outs[0]["hash"]
    assert not list(Path(cache).glob("*.lock"))
