# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""SP3b and M3.2 (docs: outputs/2026-11-16/speed3b/DESIGN.md): the ladder's batched collision checks equal the
node-by-node loop; the link chain's pose-0 state decides the whole chain; a speculative 3-axis plan is taken only
where it equals the serial plan; report dicts written in a worker reach the parent exactly (studio.sidestate); a
generator exception in a worker is a GEN_FAILED error on its step; the default worker count; the pool restarts
when a LITHOCAM_* switch changes."""
import copy
import math

import numpy as np
import pytest

pytest.importorskip("lithocam.studio.core")

from lithocam.studio import planner, program, sidestate  # noqa: E402


# ---------------------------------------------------------------------------------------------- side state
def _restore(st: dict):
    import importlib
    for k, v in st.items():
        m, n = k.split(".")
        d = getattr(importlib.import_module("lithocam.studio." + m), n)
        d.clear()
        d.update(copy.deepcopy(v))


def test_side_state_is_carried_exactly_or_not_at_all():
    from lithocam.studio import draw_ops, statue_ops
    keep = sidestate.state()

    def call():                                          # the write patterns of statue_ops and draw_ops
        statue_ops.REPORTS.setdefault("_plan", {})["statue_finish5"] = {"passes": 3}
        rep = dict(statue_ops.REPORTS.get("_plan", {}).get("statue_finish5", {}), moves=10)
        statue_ops.REPORTS["statue_finish5[e1]"] = rep
        statue_ops._LAST_STEP["key"] = "statue_finish5[e1]"
        draw_ops.REPORTS["pen"] = dict(draw_ops.REPORTS.get("pen", {}), strokes=4)
    try:
        sidestate.reset()
        side = {}
        with sidestate.capture(side):                    # the worker: from the import-time dicts
            call()
        assert "log" in side and not side.get("inexact")
        sidestate.reset()                                # the parent: earlier steps left other entries
        statue_ops.REPORTS["_plan"] = {"statue_rough": {"x": 1}}
        statue_ops.REPORTS["statue_rough[0]"] = {"a": 1}
        statue_ops._LAST_STEP["key"] = "statue_rough[0]"
        pre = sidestate.state()
        call()
        serial = sidestate.snapshot()
        _restore(pre)
        assert sidestate.apply(side) and sidestate.snapshot() == serial
        _restore(pre)
        draw_ops.REPORTS["pen"] = {"dots": 2}            # the merge would read another value: nothing applied
        before = sidestate.snapshot()
        assert not sidestate.apply(side) and sidestate.snapshot() == before
        s2 = {}
        with sidestate.capture(s2):                      # a write the recorder cannot see: not carried
            statue_ops.REPORTS["k"] = {"l": [1]}
            statue_ops.REPORTS["k"]["l"].append(2)
        assert s2.get("inexact") and not sidestate.apply(s2)
    finally:
        _restore(keep)


# ---------------------------------------------------------------------------------------------- M3.2
class _FakeBackend:
    """IK: three configurations per pose (row 0 of the pose holds a base vector); collisions: a fixed function of
    the joints (and the table angle), the same in the single and the batch call."""
    checks_collision = True

    def __init__(self, table=False, batch=True):
        self.table_axis = table
        self.e1 = 0.3
        self.single = self.many = 0
        if not batch:
            self.in_collision_many = None

    @staticmethod
    def _hit(q, e):
        return math.sin(17.0 * float(np.sum(q)) + 3.0 * e) > 0.55

    def ik(self, T, seed=None):
        b = np.asarray(T)[0, :3]
        base = np.r_[b, b * 0.5]
        return [base, base + 0.05, base - 0.07]

    def in_collision(self, q, e1=None):
        self.single += 1
        return self._hit(q, self.e1 if e1 is None else e1)

    def in_collision_many(self, Q, e1=None):
        self.many += 1
        E = np.full(len(Q), self.e1) if e1 is None else np.asarray(e1, float)
        return np.array([self._hit(q, e) for q, e in zip(Q, E)], bool)


def _rungs(rng, n=60, c=3):
    out = []
    x = rng.normal(size=3)
    for _ in range(n):
        x = x + rng.normal(scale=0.03, size=3)
        r = []
        for k in range(c):
            T = np.eye(4)
            T[0, :3] = x + 0.02 * k
            r.append(T)
        out.append(r)
    return out


@pytest.mark.parametrize("table", [False, True])
def test_ladder_batched_checks_equal_the_loop(monkeypatch, table):
    rng = np.random.default_rng(5)
    for trial in range(6):
        rungs = _rungs(rng)
        ext = [list(rng.uniform(-0.2, 0.2, size=3)) for _ in rungs] if table else None
        res, cnt = {}, {}
        for flag in ("0", "1"):
            monkeypatch.setenv("LITHOCAM_LADDER_BATCH", flag)
            be = _FakeBackend(table)
            planner.COUNTS.clear()
            r = planner.ladder(rungs, be, seed=np.zeros(6), max_step=0.3, ext=ext, ext_seed=0.0 if table else None)
            res[flag] = (np.asarray(r.joints).tobytes(), r.rungs, r.choice, r.missing, r.breaks, r.nodes,
                         r.collisions_rejected, r.ext, r.max_step)
            cnt[flag] = dict(planner.COUNTS)
            if flag == "1":
                assert be.many >= 1 and be.single == 0
            else:
                assert be.many == 0 and be.single >= 1
        assert res["0"] == res["1"], trial
        assert cnt["0"] == cnt["1"], trial


def test_collides_many_without_a_batch_form_checks_row_by_row():
    be = _FakeBackend(table=True, batch=False)
    Q = np.random.default_rng(1).normal(size=(9, 6))
    E = np.linspace(-0.2, 0.2, 9)
    got = planner.collides_many(be, Q, E)
    assert got.tolist() == [planner.collides(be, q, e) for q, e in zip(Q, E)]


# ---------------------------------------------------------------------------------------------- chain anchor
def test_chain_pose0_state_decides_the_whole_chain():
    from lithocam.studio import analytic_ik
    robot = program.load_robot("ur10e")
    ik = analytic_ik.for_robot(robot)
    rng = np.random.default_rng(3)
    q0 = np.radians([10, -80, 90, -100, -90, 20])
    path = q0 + np.cumsum(rng.normal(scale=0.02, size=(150, 6)), axis=0)
    T = ik.fk(path)
    tr = {}
    ref, fref = ik.chain(T, q0, trace=tr)
    assert ik.chain_first(tr, q0)[0].tobytes() == tr["first"][0].tobytes()
    same = differ = 0
    for k in range(60):
        seed = q0 + rng.normal(scale=0.6 if k % 2 else 2.5, size=6)
        out, f = ik.chain(T, seed)
        a = ik.chain_first(tr, seed)
        anchor_equal = a[0].tobytes() == tr["first"][0].tobytes() and a[1] == tr["first"][1] and a[2] == tr["first"][2]
        if anchor_equal:
            same += 1
            assert out.tobytes() == ref.tobytes() and f.tobytes() == fref.tobytes()
        else:
            differ += 1
    assert same and differ                                # both cases were exercised


# ---------------------------------------------------------------------------------------------- expand
def _relief_session(steps=("face", "rough_plane", "steep_shallow")):
    """The KR120 temple relief at stride 16 with only `steps` (one band: movej home, then the 3-axis steps)."""
    from pathlib import Path
    from lithocam.studio import api
    root = Path(__file__).resolve().parents[2]
    s = api.Session.open(root / "examples" / "studio" / "temple_relief_kr120.lcs.json")
    s.load_part(s.station.part_path, keep_stock=True, stride=16)
    old = s.station.programs[0].steps
    keep = [x for x in old if x.kind in ("comment", "set_tool", "movej", "setup", "speed") or x.kind in steps]
    for x in keep:
        if x.kind in ("rough_plane", "steep_shallow"):
            x.params = dict(x.params, stepover=40.0 if x.kind == "rough_plane" else 20.0)
    s.station.programs[0].steps = keep
    return s


def _summary(ex, station):
    from lithocam import post
    dialect = program.ROBOTS[station.robot][2]
    opt = dict(program.post_options(station.robot, dialect), allow_unknown_payload=True,   # a comparison, not a
               **({"max_lines": 0} if dialect in ("krl", "rapid") else {}))                # cell program (D10)
    q = ex.joints()
    ok = np.concatenate([g.ok for g in ex.segments])
    feed = np.concatenate([g.feed for g in ex.segments])
    return (q.tobytes(), ok.tobytes(), feed.tobytes(), repr([(r.kind, r.data) for r in ex.records]),
            post.write(ex.records, dialect, **opt), list(ex.messages), list(ex.errors),
            repr([i.to_dict() for i in ex.issues]), sidestate.snapshot(wall_clock=False))


NAMES = ["joints", "ok", "feed", "records", "posted text", "messages", "errors", "typed issues",
         "report dicts (without measured seconds)"]


@pytest.mark.parametrize("collisions", [False, True])
def test_speculative_plans_equal_serial(monkeypatch, collisions):
    from lithocam.studio.planner import make_backend
    from lithocam.worker import pool as wpool
    if collisions:
        pytest.importorskip("tesseract_robotics")
    s = _relief_session()
    pr, tools = s._prog(s.station.programs[0].name), s._tool_map()
    out, info = {}, {}
    sidestate.reset()
    for w in (1, 2, 4):
        monkeypatch.setenv("LITHOCAM_WORKERS", str(w))
        sidestate.reset()
        be = make_backend(s.station, program.CELLS) if collisions else None
        ex = program.expand(s.station, s.robot, pr, tools, s.part, None, backend=be)
        out[w] = _summary(ex, s.station)
        info[w] = getattr(ex, "parallel_info", None)
    wpool.shutdown_pool()
    for w in (2, 4):
        assert info[w]["stats"].get("spec_submitted", 0) >= 1, info[w]
        for k, name in enumerate(NAMES):
            assert out[w][k] == out[1][k], "{} differ with {} workers".format(name, w)


def test_a_wrong_guess_is_refused_and_planned_here(monkeypatch):
    """Every step's guess replaced by a far pose: anchors differ, the parent plans, the result is the serial one."""
    from lithocam.studio import parallel
    from lithocam.worker import pool as wpool
    s = _relief_session(("face", "rough_plane"))
    pr, tools = s._prog(s.station.programs[0].name), s._tool_map()
    monkeypatch.setenv("LITHOCAM_WORKERS", "1")
    sidestate.reset()
    ref = _summary(program.expand(s.station, s.robot, pr, tools, s.part, None), s.station)
    real_scan = parallel.scan

    def far_scan(*a, **k):
        jobs, bands = real_scan(*a, **k)
        for j in jobs.values():
            j.q_guess = np.asarray(j.q_guess, float) + np.radians([170, 0, 0, 170, 0, 170])
        return jobs, bands
    monkeypatch.setattr(parallel, "scan", far_scan)
    monkeypatch.setenv("LITHOCAM_WORKERS", "2")
    sidestate.reset()
    ex = program.expand(s.station, s.robot, pr, tools, s.part, None)
    wpool.shutdown_pool()
    st = ex.parallel_info["stats"]
    assert st.get("spec_used", 0) == 0
    assert _summary(ex, s.station) == ref


def test_generator_exception_in_a_worker_is_gen_failed(tmp_path, monkeypatch):
    """A raster step whose boundary lies outside the part raises in the generator (cam.boundary_rect), in a worker
    as in the parent: the same GEN_FAILED error on the same step, and posting is refused."""
    from lithocam.studio import api
    from lithocam.worker import pool as wpool
    from test_post_gate import _dome_session
    s = _dome_session(tmp_path)
    s.station.programs[0].steps[2].params["boundary"] = "5000,5000,5100,5100"
    pr, tools = s._prog("Main"), s._tool_map()
    got = {}
    for w in (1, 2):
        monkeypatch.setenv("LITHOCAM_WORKERS", str(w))
        ex = program.expand(s.station, s.robot, pr, tools, s.part, None)
        got[w] = [(i.code, i.severity, i.step, i.message) for i in ex.issues if i.code == "GEN_FAILED"]
        if w == 2:
            assert ex.parallel_info["stats"].get("moves_worker_error") == 1, ex.parallel_info
    assert got[1] == got[2] and len(got[1]) == 1
    code, sev, step, msg = got[2][0]
    assert sev == "error" and step == 2 and "the boundary lies outside the part" in msg
    r = s.simulate("Main")                               # the studio's path, still with 2 workers
    assert not r.ok and msg in r.errors
    with pytest.raises(api.ApiError, match="boundary lies outside the part"):
        s.post("Main", "urscript", result=r)
    wpool.shutdown_pool()


def test_statue_reports_written_in_workers_reach_the_parent(monkeypatch, tmp_path):
    """Two roughing bands planned in workers (plan_band): statue_ops.REPORTS and _LAST_STEP equal the serial run."""
    from lithocam.studio import statue_ops
    from lithocam.worker import pool as wpool
    from test_statue_studio import TOOLS_CSV, _station, _write_stl, mushroom
    from lithocam.studio import cam
    from lithocam.studio.core import lc
    V, F = mushroom()
    _write_stl(tmp_path / "part.stl", V, F)
    (tmp_path / "tools.csv").write_text(TOOLS_CSV)
    tools = {t.id: t for t in lc.read_tool_library(str(tmp_path / "tools.csv")).tools}
    tris = cam.load_stl(tmp_path / "part.stl")
    part = (tris, cam.trimesh(tris))
    st = _station("irb6700", [2.0, 0.0, 0.9], {"diameter": 0.12, "height": 0.02, "driven": "e1"}, tmp_path)
    # two table-indexed top-down roughing setups (both in HOME's wrist configuration code 6; the tilt-90 setup hits
    # known gap C in a single program, tracked by strict xfails in test_rough_close and test_statue_studio)
    setups = "0,0; 90,0"
    steps = []
    for k, (tb, tl) in enumerate(statue_ops.parse_setups(setups)):
        steps += [program.Step("movej", {"joints": [0, 0, 0, 0, 30, 0]}), program.Step("setup", {"yaw": tb}),
                  program.Step("statue_rough", {"tool": "R8", "setups": setups, "index": k, "stepdown": 10.0,
                                                "stepover": 6.0, "allowance": 1.0, "stock_cell": 3.0,
                                                "facing_deg": 180.0, "feed": 1000.0, "rpm": 6000.0, "spins": 4,
                                                "tolerance": 0.05,
                                                # the station's table disc (dev/statue-fast: inside it no TCP goes
                                                # under its top; test_statue_studio has the same fix)
                                                "table_radius": 60.0, "table_height": 20.0})]
    steps.append(program.Step("movej", {"joints": [0, 0, 0, 0, 30, 0]}))
    pr = program.Program("R", steps)
    out, info = {}, {}
    for w in (1, 2):
        monkeypatch.setenv("LITHOCAM_WORKERS", str(w))
        sidestate.reset()
        ex = program.expand(st, program.load_robot("irb6700"), pr, tools, part)
        assert not ex.errors, ex.errors
        out[w] = _summary(ex, st)
        info[w] = getattr(ex, "parallel_info", None)
    wpool.shutdown_pool()
    assert info[2]["stats"].get("plan_worker", 0) == 2 and info[2]["stats"].get("moves_worker", 0) == 2, info[2]
    assert "statue_rough[1]" in sidestate.state()["statue_ops.REPORTS"]      # the 2-worker run's, applied here
    for k, name in enumerate(NAMES):
        assert out[2][k] == out[1][k], "{} differ with 2 workers".format(name)


# ---------------------------------------------------------------------------------------------- pool
def test_default_worker_count_rule(monkeypatch):
    from lithocam.worker import pool as wpool
    from lithocam.worker import sysmem
    monkeypatch.delenv("LITHOCAM_WORKER_DEFAULT", raising=False)
    monkeypatch.setattr(sysmem, "physical_cores", lambda: 8)
    monkeypatch.setattr(sysmem, "available_mb", lambda: 64000.0)
    assert wpool.default_workers() == 4                          # half the physical cores
    monkeypatch.setattr(sysmem, "physical_cores", lambda: 1)
    assert wpool.default_workers() == 1
    monkeypatch.setattr(sysmem, "physical_cores", lambda: 24)
    assert wpool.default_workers() == 8                          # never more than 8
    monkeypatch.setattr(sysmem, "available_mb", lambda: wpool.DEFAULT_RESERVE_MB + 2.5 * wpool.EST_CELL_MB)
    assert wpool.default_workers() == 2                          # what the memory holds
    monkeypatch.setattr(sysmem, "available_mb", lambda: 100.0)
    assert wpool.default_workers() == 1
    monkeypatch.setenv("LITHOCAM_WORKER_DEFAULT", "sp3")
    monkeypatch.setattr(wpool.os, "cpu_count", lambda: 6)
    assert wpool.default_workers() == 4                          # the SP3 rule: logical - 2
    monkeypatch.setenv("LITHOCAM_WORKERS", "3")
    assert wpool.workers_setting() == 3                          # the override


def test_pool_restarts_when_a_switch_changes(monkeypatch):
    from lithocam.worker import pool as wpool
    wpool.shutdown_pool()
    monkeypatch.setenv("LITHOCAM_SPEC", "1")
    p1 = wpool.get_pool(2)
    assert wpool.get_pool(2) is p1
    monkeypatch.setenv("LITHOCAM_SPEC", "0")
    p2 = wpool.get_pool(2)
    assert p2 is not p1 and p1._closed
    wpool.shutdown_pool()


def test_cancel_job_queued_and_running():
    import time
    from lithocam.worker.pool import JobCancelled, Pool
    p = Pool(1)
    try:
        f1 = p.submit("debug_sleep", {"seconds": 20.0})
        f2 = p.submit("debug_sleep", {"seconds": 20.0})
        assert p.cancel_job(f2) == "queued"
        t = time.time() + 30
        while time.time() < t and not any(w.job is not None for w in p.workers()):
            time.sleep(0.05)
        assert p.cancel_job(f1) == "running"
        with pytest.raises(JobCancelled):
            f1.result(30)
        with pytest.raises(JobCancelled):
            f2.result(1)
        assert p.submit("echo", {"text": "x"}).result(30)[0]["echo"] == "x"   # the same worker serves on
        assert p.stats["kills"] == 0
    finally:
        p.shutdown()
