"""Positioner fix 14 (audit handoffs/positioner_round13_audit.md): a part of held motions leaves the positioner where
its ramp put it; a two-axis link checks the held E1 too; a movec at a part start is always refused; the join to the
next part is planned with the mounted tool's TCP; the link's axis values are real numbers with or without collision
checks; a one-axis guard checks its cell's held value; a checker refuses a value that is not real (R11)."""
import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("tesseract_robotics")

from lithocam import linkplan, post  # noqa: E402
from lithocam.planning import checkers  # noqa: E402
from lithocam.studio import planner, positioner_plan as pp, program  # noqa: E402
from test_positioner_fix10 import Q0, _fixed, _table_probe, _two_axis  # noqa: E402
from test_positioner_fix11 import CLEAR, HIT, Q1, _probe_at  # noqa: E402
from test_positioner_fix12 import _guards, _robot  # noqa: E402
from test_positioner_fix13 import QA, QB, _station  # noqa: E402

NAN = float("nan")


@pytest.fixture(scope="module")
def pb():
    be = _two_axis()
    _probe_at(be, Q1, HIT)
    return be


def _scene(es, eg, e1=0.0):
    return linkplan.LinkScene(work=np.eye(4), floor_mm=None, top_mm=2000.0, e_start=es, e_goal=eg, e1_driven=True,
                              e1_hold=e1)


def _parts(qs, kinds, tool=None):
    """Fake parts: part k posts one motion at qs[k]: "hold" (bare "axes": "hold"), "movej" or "movec" (table angle 0).
    `tool`: the TCP of a "tool" record part 1 posts first."""
    got = []

    def fn(st_k, robot, prog, tools, part, q0, mfp, progress, be, leftover, cancel, mode):
        k = len(got)
        got.append(None if q0 is None else list(q0))
        kd = kinds[k]
        if kd == "hold":
            m = post.Rec("movej", {"q": list(qs[k]), "axes": "hold"})
        elif kd == "movec":
            m = post.Rec("movec", {"q": list(qs[k]), "q_via": list(QB), "e1": 0.0, "e1_via": 0.0})
        else:
            m = post.Rec("movej", {"q": list(qs[k]), "e1": 0.0})
        recs = [post.Rec("start", {"name": "p"})]
        if tool is not None and k == 0:
            recs.append(post.Rec("tool", {"id": "T", "tcp": np.asarray(tool).tolist()}))
        recs += [m, post.Rec("end")]
        return program.Expansion(segments=[SimpleNamespace(ok=np.array([True]), q=np.zeros((1, 6)))],
                                 records=recs, messages=[], key="j{}".format(k), collisions=True)
    return fn


def _expand(st, fn, n, robot=None):
    return pp.expand_per_setup(st, robot or program.load_robot("kr120"),
                               program.Program("P", [program.Step("setup", {"yaw": 0.0})] * n), {}, None, fn)


# ------------------------------------------------------------------------------------------------ item 1
@pytest.mark.parametrize("tilts", [(0.0, 20.0, 0.0), (0.0, 20.0, 40.0)])
def test_a_held_middle_part_leaves_e1_where_its_ramp_put_it(tmp_path, tilts):
    ex = _expand(_station(tmp_path, tilts), _parts([QA, QA, QA], ("movej", "hold", "movej")), 3)
    assert not ex.errors, ex.errors
    e1 = [r.data["e1"] for r in pp.hold_axes(ex.records) if r.kind in pp.MOTIONS]
    steps = np.abs(np.diff(e1))
    assert steps.max() <= 5.0 + 1e-9, e1                       # every E1 change is a swept ramp step
    assert e1[-1] == tilts[2] and 20.0 in e1, e1


# ------------------------------------------------------------------------------------------------ item 2
def test_a_two_axis_link_checks_the_held_e1_too(pb):
    robot = _robot()
    pb.e12 = CLEAR                                             # (E1 0, E2 -1): clear
    assert linkplan.plan_link(robot, pb, Q1, Q1, _scene(-1.0, -1.0)).ok
    assert linkplan.verify_link(robot, pb, [Q1, Q1], [-1.0, -1.0], _scene(-1.0, -1.0))["ok"] is True
    for e1 in (math.radians(45.0), None, NAN, True, float(np.nextafter(0.0, 1.0))):
        r = linkplan.plan_link(robot, pb, Q1, Q1, _scene(-1.0, -1.0, e1))
        assert not r.ok and r.checks.get("positioner_moves") and "E1" in r.reason, (e1, r.reason)
        v = linkplan.verify_link(robot, pb, [Q1, Q1], [-1.0, -1.0], _scene(-1.0, -1.0, e1))
        assert v["ok"] is False and "E1" in v["refused"], (e1, v)
    pb.e12 = (0.0, 0.0)


def test_scene_from_station_carries_the_posted_e1(tmp_path):
    st = _station(tmp_path, [45.0])
    st.positioner["tilt_deg"] = 45.0
    eff = pp.effective_station(st)
    assert linkplan.scene_from_station(eff).e1_hold == math.radians(45.0)
    assert linkplan.scene_from_station(st).e1_hold is None                      # not a derived station: not stated
    bad = dataclasses.replace(eff, positioner=dict(eff.positioner, fixed_tilt_deg=True))
    assert math.isnan(linkplan.scene_from_station(bad).e1_hold)                 # refused, never cast


# ------------------------------------------------------------------------------------------------ item 3
def test_a_movec_at_a_part_start_is_refused_also_at_the_last_pose(tmp_path):
    ex = _expand(_station(tmp_path, [0.0, 0.0]), _parts([QA, QA], ("movej", "movec")), 2)      # kills F13_13_movec
    assert any("arm move before setup part 2" in e and "movec" in e for e in ex.errors), ex.errors


def test_an_unknown_positioner_pose_before_a_part_is_refused(tmp_path):
    ex = _expand(_station(tmp_path, [0.0, 0.0]), _parts([QA, QB], ("hold", "movej")), 2)       # kills F13_14_lasta
    assert any("positioner pose the part before left is not known" in e for e in ex.errors), ex.errors


# ------------------------------------------------------------------------------------------------ item 4
def test_the_join_is_planned_with_the_mounted_tools_tcp(tmp_path, monkeypatch):
    T = np.eye(4)
    T[2, 3] = 0.5
    seen = []
    real = linkplan.plan_link

    def spy(robot_, be, qa, qb, scene, *a, **kw):
        seen.append(np.array(robot_.tcp_offset))
        return real(robot_, be, qa, qb, scene, *a, **kw)
    monkeypatch.setattr(linkplan, "plan_link", spy)
    robot = program.load_robot("kr120")
    robot.tcp_offset = np.eye(4)
    _expand(_station(tmp_path, [0.0, 0.0]), _parts([QA, QB], ("movej", "movej"), tool=T), 2, robot)
    assert len(seen) == 1 and np.array_equal(seen[0], T), seen
    assert np.array_equal(robot.tcp_offset, np.eye(4))                           # the caller's robot is not changed


def test_join_tcp_follows_the_part_backends_cutter():
    st = SimpleNamespace(tool_tcp=lambda t: np.diag([1.0, 1.0, 1.0, 2.0]) if t == "tool S1" else None)
    robot = SimpleNamespace(tcp_offset=np.eye(4) * 3)
    be = SimpleNamespace(cutter_state=lambda: ("S1", 0.0, (), False))
    tcp, why = pp._join_tcp(st, be, {"S1": "tool S1"}, [], robot)
    assert not why and tcp[3, 3] == 2.0
    tcp, why = pp._join_tcp(st, be, {}, [], robot)
    assert tcp is None and "not in the tool library" in why
    tcp, why = pp._join_tcp(st, SimpleNamespace(_tool_mode="wire", cutter_state=be.cutter_state), {}, [], robot)
    assert not why and np.array_equal(tcp, np.eye(4))
    tcp, why = pp._join_tcp(st, SimpleNamespace(cutter_state=lambda: None), {}, [], robot)
    assert not why and np.array_equal(tcp, robot.tcp_offset)


# ------------------------------------------------------------------------------------------------ item 5
def test_link_axis_values_are_real_with_or_without_collision_checks(pb):
    robot = _robot()
    pb.e12 = CLEAR
    for be in (None, pb):
        for es, eg in ((False, False), (NAN, NAN), ("0", "0")):
            r = linkplan.plan_link(robot, be, Q1, Q1, _scene(es, eg))
            assert not r.ok and r.checks.get("positioner_moves"), (be, es, r.reason)
        for E in ([False, False], [NAN, NAN], np.array([True, True])):
            v = linkplan.verify_link(robot, be, [Q1, Q1], E, _scene(-1.0, -1.0))
            assert v["ok"] is False and "refused" in v["refused"], (be, E, v)
    assert linkplan.plan_link(robot, None, Q1, Q1, _scene(-1.0, -1.0)).ok
    pb.e12 = (0.0, 0.0)


def test_a_one_axis_guard_checks_its_cells_held_value():
    tb = _table_probe()
    t = planner.TesseractBackend(tb.cell)
    for g in _guards(t, []):
        g.yaw0 = 0.0
        for bad in (np.array([NAN]), np.array([True]), np.array([0.0, 0.0])):
            tb.cell.ext_values = bad
            a, why = g._held_angle()
            assert a is None and why, (type(g).__name__, bad)
        tb.cell.ext_values = np.zeros(1)
        assert g._held_angle() == (0.0, None)


def test_r11_a_value_that_is_not_real_is_refused_and_never_cached():
    cb = checkers.CheckerBackend(checkers.BackendChecker(_fixed(), work=np.eye(4)))
    for bad in (True, "bad", [0.0, False]):
        v = cb.verdict(Q0, bad)
        assert not v.ok and "refused" in v.source, (bad, v)
    assert not cb._cache, cb._cache
