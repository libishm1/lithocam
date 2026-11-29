# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""SP3c (outputs/2026-11-16/speed3c): every new fast path equals the path it replaces, bit for bit, and its switch
restores the old path. The fused ladder step (lc.ladder_relax) against the numpy step, then the whole ladder."""
import math

import numpy as np
import pytest

pytest.importorskip("lithocam.studio.core")

from lithocam.studio import planner  # noqa: E402
from lithocam.studio.core import lc  # noqa: E402

needs_relax = pytest.mark.skipif(not hasattr(lc, "ladder_relax"), reason="core without ladder_relax")


def _np_step(cost, Qa, Qb, Ea, Eb, nc, max_step, ext_max_step, ext_weight):
    """planner._solve_layers' forward step as written before SP3c (the numpy edge weights)."""
    d = Qb[None, :, :] - Qa[:, None, :]
    step = np.abs(d).max(axis=2)
    if Ea is not None and Eb is not None:
        de = Eb[None, :] - Ea[:, None]
        w = np.where((step <= max_step) & (np.abs(de) <= ext_max_step + 1e-12),
                     np.sum(d * d, axis=2) + ext_weight * de * de, np.inf)
    else:
        w = np.where(step <= max_step, np.sum(d * d, axis=2), np.inf)
    tot = cost[:, None] + w
    if nc is not None:
        tot = tot + nc[None, :]
    arg = np.argmin(tot, axis=0)
    return tot[arg, np.arange(len(Qb))], arg


@needs_relax
def test_ladder_relax_bitwise():
    rng = np.random.default_rng(31)
    for trial in range(120):
        na, nb = int(rng.integers(1, 260)), int(rng.integers(1, 260))
        Qa = rng.normal(0, 1.5, (na, 6))
        Qb = Qa[rng.integers(0, na, nb)] + rng.normal(0, 0.3, (nb, 6))
        cost = rng.uniform(0, 4, na)
        if trial % 5 == 0:
            cost[rng.random(na) < 0.3] = np.inf              # nodes no earlier run reaches
        if trial % 7 == 0:
            cost = np.round(cost, 1)                         # ties: the first minimum wins
            Qb = np.round(Qb, 1)
            Qa = np.round(Qa, 1)
        if trial % 11 == 0:
            cost[int(rng.integers(0, na))] = np.nan          # numpy's argmin takes the first NaN
        if trial % 13 == 0:
            Qa[int(rng.integers(0, na)), 2] = np.nan         # a NaN joint: the edge is +inf
        ext = trial % 2 == 0
        Ea = rng.normal(0, 1, na) if ext else None
        Eb = rng.normal(0, 1, nb) if ext else None
        nc = rng.uniform(0, 0.5, nb) if trial % 3 == 0 else None
        args = (math.radians(25), 0.8 if ext else math.inf, 0.7)
        ref_new, ref_arg = _np_step(cost, Qa, Qb, Ea, Eb, nc, *args)
        for th in (1, 4):
            new, arg = lc.ladder_relax(cost, Qa, Qb, Ea, Eb, nc, *args, th)
            new, arg = np.asarray(new), np.asarray(arg)
            assert arg.dtype == ref_arg.dtype and np.array_equal(arg, ref_arg), (trial, th)
            assert new.tobytes() == ref_new.tobytes(), (trial, th)


class _Backend:
    """IK: four configurations per pose; collisions: a fixed function of the joints and the table angle."""
    checks_collision = True

    def __init__(self, table=False):
        self.table_axis = table
        self.e1 = 0.3

    @staticmethod
    def _hit(q, e):
        return math.sin(13.0 * float(np.sum(q)) + 3.0 * e) > 0.6

    def ik(self, T, seed=None):
        b = np.asarray(T)[0, :3]
        base = np.r_[b, b * 0.5]
        return [base, base + 0.05, base - 0.07, base + np.r_[0.4, 0, 0, 0, 0, 0]]

    def in_collision(self, q, e1=None):
        return self._hit(q, self.e1 if e1 is None else e1)

    def in_collision_many(self, Q, e1=None):
        E = np.full(len(Q), self.e1) if e1 is None else np.asarray(e1, float)
        return np.array([self._hit(q, e) for q, e in zip(Q, E)], bool)


def _rungs(rng, n=80, c=3):
    out, x = [], rng.normal(size=3)
    for k in range(n):
        x = x + rng.normal(scale=0.03 if k % 29 else 0.6, size=3)     # some jumps: runs break
        r = []
        for j in range(c):
            T = np.eye(4)
            T[0, :3] = x + 0.02 * j
            r.append(T)
        out.append(r)
    return out


@needs_relax
@pytest.mark.parametrize("table", [False, True])
@pytest.mark.parametrize("node_cost", [False, True])
def test_ladder_fused_equals_numpy_step(monkeypatch, table, node_cost):
    rng = np.random.default_rng(8)
    nc = (lambda Q: 0.3 * np.maximum(0.0, 0.2 - np.abs(np.sin(Q[:, 4]))) ** 2) if node_cost else None
    for trial in range(5):
        rungs = _rungs(rng)
        ext = [list(rng.uniform(-0.2, 0.2, size=3)) for _ in rungs] if table else None
        res, cnt = {}, {}
        for flag in ("0", "1"):
            monkeypatch.setenv("LITHOCAM_LADDER_FUSED", flag)
            planner.COUNTS.clear()
            r = planner.ladder(rungs, _Backend(table), seed=np.zeros(6), max_step=0.3, ext=ext,
                               ext_seed=0.0 if table else None, ext_max_step=0.5 if table else math.inf,
                               node_cost=nc)
            res[flag] = (np.asarray(r.joints).tobytes(), r.rungs, r.choice, r.missing, r.breaks, r.nodes,
                         r.collisions_rejected, r.ext, r.max_step, r.max_ext_step, r.node)
            cnt[flag] = dict(planner.COUNTS)
        assert res["0"] == res["1"], trial
        assert cnt["0"] == cnt["1"], trial
        assert cnt["1"].get("collision_hits", 0) > 0          # the lazy re-solves ran (memo resume)


def test_ladder_fused_switch(monkeypatch):
    monkeypatch.setenv("LITHOCAM_LADDER_FUSED", "0")
    assert planner._relax_kernel() == (None, None)
    monkeypatch.setenv("LITHOCAM_LADDER_FUSED", "1")
    assert (planner._relax_kernel()[0] is not None) == hasattr(lc, "ladder_relax")


def test_link_note_has_no_measured_seconds():
    """The link planner's wall time goes to Expansion.stats, not into the message (owner decision, SP3c)."""
    from types import SimpleNamespace
    from lithocam.studio import program
    msgs, recs = [], []
    links = SimpleNamespace(planned=0, plan_s=0.0, msgs=msgs, recs=recs)
    res = SimpleNamespace(tier=2, engine="rrtc", waypoints=[1, 2, 3], motion_s=1.25, plan_s=0.0123)
    program._Links.note(links, res, "step 3: rest: link 4 -> 9")
    assert msgs == ["step 3: rest: link 4 -> 9: link replanned, tier 2 (rrtc), 3 waypoints, 1.2 s of motion"]
    assert links.planned == 1 and links.plan_s == 0.0123
    assert "planning" not in recs[0].data["text"]


# ---------------------------------------------------------------------------------------------- rate check
def _wrist_records(speeds):
    """Records of the UR10e wrist line (test_ratecheck) as several linear runs, one per speed (a speed change
    splits a run), each run from the line's start: runs inside the limits, near them and far above them."""
    from lithocam import ratecheck as rc
    from lithocam.post import Rec
    from lithocam.studio.kinematics import load_urdf
    rb = load_urdf(rc.CELLS / "ur10e.urdf")
    qa = np.array([0.0, -1.2, 1.5, -1.87, 0.10, 0.0])
    qb = np.array([0.35, -1.2, 1.5, -1.87, -0.10, 0.0])
    Q = qa + np.linspace(0, 1, 40)[:, None] * (qb - qa)
    Q[:, 5] += 2.0 * np.sin(np.linspace(0, 6 * np.pi, 40))    # the flange turns while the TCP moves: fast joint 6
    recs = []
    for v in speeds:
        recs.append(Rec("movej", {"q": Q[0].tolist(), "pose": rb.tcp(Q[0]).tolist()}))
        recs += [Rec("movel", {"q": q.tolist(), "pose": rb.tcp(q).tolist(), "v": float(v)}) for q in Q[1:]]
        recs.append(Rec("comment", {"text": "next"}))
    return recs


def test_rate_precheck_equals_full_check(monkeypatch):
    from lithocam import estimate as EST
    from lithocam import ratecheck as rc
    lim = rc.robot_limits("ur10e")
    recs = _wrist_records([1.0, 5.0, 10.0, 20.0, 40.0, 100.0])
    calls = {}
    real = rc.slow_down

    def counting(*a, **k):
        calls[flag] = calls.get(flag, 0) + 1
        return real(*a, **k)
    monkeypatch.setattr(rc, "slow_down", counting)
    out = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("LITHOCAM_RATE_PRECHECK", flag)
        new, reps = rc.check_records(recs, lim, EST.Limits(linear_accel=0.5))
        out[flag] = (repr([(r.kind, r.data) for r in new]),
                     [(k, r.t.tobytes(), r.converged, r.sweeps, [s.text() for s in r.spans]) for k, r in reps])
    assert out["0"] == out["1"]
    assert out["1"][1] and calls["1"] < calls["0"]          # some runs slowed, some skipped by the pre-check


def test_linear_runs_without_rotation_limit_equal(monkeypatch):
    from lithocam import estimate as EST
    recs = _wrist_records([10.0, 40.0])
    res = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("LITHOCAM_RATE_PRECHECK", flag)
        res[flag] = [(i, t.tobytes(), v) for i, t, v in EST.linear_runs(recs, EST.Limits(linear_accel=0.5))]
    assert res["0"] == res["1"]
    lim = EST.Limits(linear_accel=0.5, rot_speed=0.5)        # with a rotation limit the angle is computed
    monkeypatch.setenv("LITHOCAM_RATE_PRECHECK", "1")
    with_rot = [(i, t.tobytes(), v) for i, t, v in EST.linear_runs(recs, lim)]
    monkeypatch.setenv("LITHOCAM_RATE_PRECHECK", "0")
    assert with_rot == [(i, t.tobytes(), v) for i, t, v in EST.linear_runs(recs, lim)]


# ---------------------------------------------------------------------------------------------- deferred cell
@pytest.mark.parametrize("workers", [1, 2])
def test_deferred_cell_equals_cell_built_first(monkeypatch, workers):
    pytest.importorskip("tesseract_robotics")
    from test_speed3b import NAMES, _relief_session, _summary
    from lithocam.studio import program, sidestate
    from lithocam.worker import pool as wpool
    s = _relief_session(("face", "rough_plane"))
    pr, tools = s._prog(s.station.programs[0].name), s._tool_map()
    monkeypatch.setenv("LITHOCAM_WORKERS", str(workers))
    out, info = {}, {}
    for mode in ("built", "deferred"):
        sidestate.reset()
        be = planner.make_backend(s.station, program.CELLS) if mode == "built" else \
            planner.deferred_backend(s.station, program.CELLS)
        if mode == "deferred":
            assert isinstance(be, planner.DeferredBackend) and be._be is None
        ex = program.expand(s.station, s.robot, pr, tools, s.part, None, backend=be)
        out[mode] = _summary(ex, s.station)
        info[mode] = getattr(ex, "parallel_info", None)
        assert ex.collisions
    wpool.shutdown_pool()
    for k, name in enumerate(NAMES):
        assert out["deferred"][k] == out["built"][k], name
    if workers > 1:
        assert info["deferred"]["stats"].get("cell_deferred") == 1


def test_deferred_cell_switch(monkeypatch):
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import program
    from test_speed3b import _relief_session
    s = _relief_session(("face",))
    monkeypatch.setenv("LITHOCAM_DEFER_CELL", "0")
    assert isinstance(planner.deferred_backend(s.station, program.CELLS), planner.CellBackend)


# ---------------------------------------------------------------------------------------------- worker priority
@pytest.mark.skipif(not hasattr(__import__("os"), "add_dll_directory"), reason="Windows priority classes")
@pytest.mark.parametrize("prio,expect", [("below", 0x4000), ("normal", 0x20)])
def test_worker_priority_class(monkeypatch, prio, expect):
    import ctypes
    from lithocam.worker import pool as wpool
    monkeypatch.setenv("LITHOCAM_WORKER_PRIORITY", prio)
    wpool.shutdown_pool()
    p = wpool.get_pool(1)
    try:
        assert wpool.worker_priority() == prio
        p.submit("echo", {"x": 1}).result(timeout=60)
        w = p._workers[0]
        k32 = ctypes.windll.kernel32
        if prio == "normal":            # "normal" lowers nothing: the worker keeps the class of this process, which
            import os                   # is below normal on a hosted CI runner (seen on GitHub Actions, 2026-11-29)
            me = k32.OpenProcess(0x1000, False, os.getpid())
            assert me
            try:
                expect = k32.GetPriorityClass(me)
            finally:
                k32.CloseHandle(me)
        for pid in {w.proc.pid, w.pid}:                      # the launcher and the interpreter it started
            h = k32.OpenProcess(0x1000, False, int(pid))      # PROCESS_QUERY_LIMITED_INFORMATION
            assert h
            try:
                assert k32.GetPriorityClass(h) == expect, pid
            finally:
                k32.CloseHandle(h)
    finally:
        wpool.shutdown_pool()


# ---------------------------------------------------------------------------------------------- pose reads
def test_pose_fast_reads_equal(monkeypatch):
    from lithocam import estimate as EST
    from lithocam import post
    recs = _wrist_records([5.0, 40.0])
    recs.insert(3, post.Rec("movel", {"q": recs[2].data["q"], "pose": np.asarray(recs[2].data["pose"]), "v": 5.0}))   # an array pose: the old read
    out = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("LITHOCAM_POSE_FAST", flag)
        ap = post.approximate(recs, 0.5)
        out[flag] = (repr([(r.kind, r.data) for r in ap]), repr(post.blend_radii(recs, 0.0005)),
                     repr([(i, t.tobytes(), v) for i, t, v in EST.linear_runs(recs)]),
                     post.write(ap, "urscript", blend_mm=0.5))
    assert out["0"] == out["1"]
    assert post._xyz([[1, 2, 3, 4.5], [0, 1, 0, -2], [0, 0, 1, 7], [0, 0, 0, 1]]).tolist() == [4.5, -2.0, 7.0]
