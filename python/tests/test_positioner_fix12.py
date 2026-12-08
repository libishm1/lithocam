"""Positioner fix 12 (audit handoffs/positioner_fix10_11_audit.md): linkplan refuses a link that moves a two-axis positioner;
BackendChecker refuses axis values on two axes; the guards check their tilt (real_check, exact E1, also with no value given),
work without __init__ and keep _placed_yaw when place_part fails; PooledBackend, the worker scene and TesseractBackend pass
real (E1, E2) values; CheckerBackend takes its axes from the checker it wraps and passes e by keyword; _arm_swept never
copies one angle to every axis."""
import math
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("tesseract_robotics")

from lithocam import linkplan  # noqa: E402
from lithocam.planning import checkers  # noqa: E402
from lithocam.studio import parallel, planner, program, stock_guard as SG  # noqa: E402
from lithocam.studio.statue_ops import CutterGuard  # noqa: E402
from lithocam.worker import tasks  # noqa: E402
from test_positioner_fix10 import PI, Q0, _fixed, _table_probe, _two_axis  # noqa: E402
from test_positioner_fix11 import CLEAR, HIT, Q1, QQ, _chk, _probe_at  # noqa: E402


@pytest.fixture(scope="module")
def pb():
    be = _two_axis()
    _probe_at(be, Q1, HIT)
    return be


@pytest.fixture(scope="module")
def tb():
    return _table_probe()


@pytest.fixture(scope="module")
def late():
    be = _fixed()
    be.cell.add_rotary_table("turntable_e1", (0.0, 0.0, 0.0), -PI, PI)     # flags say none, the cell has one
    return be


def _robot():
    r = program.load_robot("kr120")
    r.tcp_offset = np.eye(4)
    return r


def _scene(es, eg, driven):        # fix 14: the scene states the E1 it posts (0, the held E1 of CLEAR and HIT)
    return linkplan.LinkScene(work=np.eye(4), floor_mm=None, top_mm=2000.0, e_start=es, e_goal=eg, e1_driven=driven,
                              e1_hold=0.0)


# ------------------------------------------------------------------------------------------------ item 1
def test_a_link_that_moves_a_two_axis_positioner_is_refused(pb):
    pb.e12 = CLEAR                                              # held pair clear, the probe at HIT on the way
    robot = _robot()
    for driven in (True, False):
        r = linkplan.plan_link(robot, pb, Q1, Q1, _scene(-1.0, 1.0, driven))
        assert not r.ok and "moves a 2-axis positioner" in r.reason, (driven, r.reason)
    v = linkplan.verify_link(robot, pb, [Q1, Q1], [-1.0, 1.0], _scene(-1.0, 1.0, True))
    assert v["ok"] is False and "moves a 2-axis positioner" in v["refused"]
    held = linkplan.plan_link(robot, pb, Q1, Q1, _scene(-1.0, -1.0, True))   # a held positioner: the held pair
    assert held.ok, held.reason                                  # (fix 13: the link's angle is the held E2)
    pb.e12 = HIT
    assert not linkplan.plan_link(robot, pb, Q1, Q1, _scene(1.0, 1.0, True)).ok
    pb.e12 = (0.0, 0.0)


def test_backend_checker_refuses_axis_values_on_two_axes(pb, late):
    pb.e12 = CLEAR
    bc = checkers.BackendChecker(pb)
    assert bc.check(Q1) and not bc.check(Q1, ea=HIT) and not bc.check(Q1, ea=CLEAR)
    for ea, eb in ((CLEAR, HIT), (None, HIT), (HIT, None)):
        v = bc.check(Q1, Q1, ea, eb)
        assert not v and "refused" in v.source, (ea, eb, v)
    v = checkers.BackendChecker(late).check(Q0, Q0, 0.3, 0.3)                # P15: stale flags in a segment
    assert not v and "refused" in v.source
    pb.e12 = (0.0, 0.0)


def test_swept_many_and_contact_detail_refuse_stale_flags(late):
    late.cell.last_refusal = None
    Q2 = np.array([Q0, Q0])
    assert list(late._swept_many(Q2, Q2)) == [True, True] and "another scene" in late.cell.last_refusal   # P07
    c = linkplan.contact_detail(late, Q0, 0.3)                                                          # P10
    assert c is not None and "another scene" in c.get("error", ""), c


# ------------------------------------------------------------------------------------------------ item 2
def _guards(inner, seen):
    arm = SimpleNamespace(dof=6)
    sg = SG.StockGuard(inner, arm, np.eye(4), np.eye(4), 0.0, SimpleNamespace(cell=6.0), [], {})
    sg._arm_swept = lambda *a: False
    cg = CutterGuard(inner, arm, np.eye(4), np.eye(4), 0.0, SimpleNamespace(field=SimpleNamespace(cell=1.0)),
                     SimpleNamespace(centre_offset=lambda: 0.0, r=1.0))
    for g in (sg, cg):
        g.joint_moves_hit = lambda A, B, EA, EB: seen.append(("swept", list(EA))) or np.zeros(len(A), bool)
        g.hits = lambda Q, E: seen.append(("hits", list(np.ravel(E)))) or np.zeros(len(Q), bool)
    return sg, cg


def _refused(pb, call):
    pb.cell.last_refusal = None
    out = call()
    return bool(np.all(out)) and bool(pb.cell.last_refusal)


def test_the_guard_tilt_is_checked_exactly_and_with_no_value_given(pb):
    seen = []
    for g in _guards(pb, seen):
        name = type(g).__name__
        pb.e12 = (0.0, -1.0)
        for t in (float("nan"), True, float("inf"), "0", 1e-6):          # P20: tilt + 1e-6 is another tilt
            g.tilt = t
            assert _refused(pb, lambda: g.in_collision(Q1, CLEAR)), (name, t)
        g.tilt = 0.0
        assert g.in_collision(Q1, CLEAR) is False and g.in_collision(Q1) is False, name
        pb.e12 = (0.5, -1.0)                                     # the held E1 is not the guard's tilt: no value given
        for call in (lambda: g.in_collision(Q1), lambda: g.in_collision_swept(Q1, Q1),
                     lambda: g.in_collision_many(QQ), lambda: g.in_collision_swept_many(QQ, QQ)):
            assert _refused(pb, call), name
        g.tilt = None                                            # E1 must equal the tilt exactly (no tolerance)
        for e1 in (np.nextafter(0.5, 1.0), np.nextafter(0.5, 0.0), 0.5 + 1e-9, 0.5 - 1e-9):
            assert _refused(pb, lambda: g.in_collision(Q1, (e1, -1.0))), (name, e1)
        pb.cell.last_refusal = None
        assert g.in_collision(Q1, (0.5, -1.0)) is False and pb.cell.last_refusal is None, name
        pb.e12 = (float("nan"), -1.0)                            # P21: no E1 the frames hold
        assert _refused(pb, lambda: g.in_collision(Q1, (0.0, -1.0))), name
        assert "no E1 the guard's frames hold" in pb.cell.last_refusal, pb.cell.last_refusal
        assert _refused(pb, lambda: g.in_collision(Q1, -1.0)), name      # one angle is not a two-axis pose
        assert "takes (E1, E2) pairs" in pb.cell.last_refusal, pb.cell.last_refusal   # refused by the guard itself
    pb.e12 = (0.0, 0.0)


def test_a_guard_made_without_init_works_or_refuses_cleanly(pb):
    pb.e12 = CLEAR
    for cls in (SG.StockGuard, CutterGuard):
        g = object.__new__(cls)
        g.__dict__.update(inner=pb, robot=SimpleNamespace(dof=6))
        g.hits = lambda Q, E: np.zeros(len(Q), bool)
        assert g._angle_now() == -1.0 and g.in_collision(Q1) is False, cls.__name__
        f = object.__new__(cls)
        f.__dict__.update(inner=_fixed(), robot=SimpleNamespace(dof=6))
        with pytest.raises(ValueError, match="without __init__"):
            f._angle_now()
    pb.e12 = (0.0, 0.0)


def test_place_part_failing_leaves_the_guard_angle(pb):
    for g in _guards(pb, []):
        before = g._placed_yaw
        with pytest.raises(ValueError, match="two-axis positioner"):
            g.place_part(np.eye(4), 0.77)
        assert g._placed_yaw == before, type(g).__name__


def test_contact_detail_reads_a_pair_through_the_guard(pb):
    seen = []
    cg = _guards(pb, seen)[1]
    linkplan.contact_detail(cg, Q1, CLEAR)                                               # P11
    assert ("hits", [-1.0]) in seen, seen


# ------------------------------------------------------------------------------------------------ item 3
def test_pooled_rows_and_scene_are_checked(pb, tb, monkeypatch):
    sent = []
    run = SimpleNamespace(key="k", pool=SimpleNamespace(cell_ready_idle=lambda key: 1), stats=Counter(),
                          _submit_chunk=lambda kind, obj: sent.append(obj) or obj,
                          _chunk_result=lambda obj: None)
    monkeypatch.setattr(parallel, "CHUNK_MIN", 4)
    Q8 = np.tile(Q0, (8, 1))
    assert parallel.PooledBackend(tb, run).in_collision_many(Q8, [True] * 8).tolist() == [True] * 8   # never cast
    assert sent == []
    assert parallel.PooledBackend(pb, run).in_collision_many(np.tile(Q1, (8, 1)), np.zeros((8, 3))).tolist() == \
        [True] * 8 and sent == []                                                        # P17: bad rows, unsplit
    pb.e12 = (0.0, True)
    assert parallel.PooledBackend(pb, run)._scene() is None                              # P16: a bad held pair
    pb.e12 = (0.0, 0.0)


def test_the_worker_scene_refuses_an_angle_that_is_not_a_real_number(tb):
    c1 = SimpleNamespace(cell=lambda: tb)
    for x in (True, float("nan"), float("inf"), "0.5", [0.1]):
        with pytest.raises(ValueError, match="worker scene refused"):
            tasks._scene(c1, {"e1": x})
    assert tasks._scene(c1, {"e1": 0.25}).e1 == 0.25
    tb.e1 = 0.0


def test_a_tesseract_backend_around_a_two_axis_cell_takes_the_pair(pb, tb):
    t = planner.TesseractBackend(pb.cell)
    assert planner.ext_axes(t) == (2, None)
    assert t.in_collision(Q1, HIT) is True and t.in_collision(Q1, CLEAR) is False
    assert t.in_collision_swept(Q1, Q1, CLEAR, CLEAR) is False and t.in_collision_swept(Q1, Q1, HIT, HIT) is True
    assert t.in_collision(Q1, 1.0) is True and "external joint" in pb.cell.last_refusal      # one angle: refused
    assert planner.collides(t, Q1, HIT) is True and planner.collides(t, Q1, CLEAR) is False
    t._tool_mode = "spindle"
    pb.cell.ext_values = np.array(CLEAR)
    assert parallel.PooledBackend(t, None)._scene()["e12"] == list(CLEAR)
    t1 = planner.TesseractBackend(tb.cell)
    t1._tool_mode = "spindle"
    tb.cell.ext_values = np.array([0.4])
    assert parallel.PooledBackend(t1, None)._scene()["e1"] == 0.4
    tb.cell.ext_values = np.array([0.0])


def test_the_table_warning_takes_the_axes_from_the_cell(pb, tb):
    assert program.table_joint_missing("e1", planner.TesseractBackend(tb.cell)) is False                  # P18
    assert program.table_joint_missing("e1", tb) is False and program.table_joint_missing("e1", pb) is True
    assert program.table_joint_missing("e1", _fixed()) is True and program.table_joint_missing("operator", pb) is False


# ------------------------------------------------------------------------------------------------ item 4
def test_checker_backend_takes_its_axes_from_the_checker(pb, tb):
    fixed = _fixed().cell
    for cell, n in ((pb.cell, 2), (tb.cell, 1), (fixed, 0)):
        assert planner.ext_axes(checkers.CheckerBackend(checkers.CellChecker(cell))) == (n, None)
    duck = SimpleNamespace(check=lambda q, e=None: checkers.OK)          # states none: e is a table angle
    assert planner.ext_axes(checkers.CheckerBackend(duck)) == (1, None)
    mixed = checkers.CheckerBackend(checkers.Composite(checkers.CellChecker(pb.cell), checkers.CellChecker(tb.cell)))
    n, why = planner.ext_axes(mixed)
    assert n is None and "different axis counts" in why
    cb = checkers.CheckerBackend(checkers.CellChecker(pb.cell))
    assert cb.in_collision(Q1, HIT) is True and cb.in_collision(Q1, CLEAR) is False       # a pair, by keyword
    assert cb.in_collision_swept(Q1, Q1, CLEAR, CLEAR) is False and cb.in_collision_swept(Q1, Q1, HIT, HIT) is True
    ct = checkers.CheckerBackend(checkers.CellChecker(tb.cell))
    assert ct.in_collision(Q0, 0.0) is True and ct.in_collision(Q0, PI) is False         # e is not read as qb
    assert ct.in_collision(Q0, 1.0) is False and ct.in_collision(Q0, True) is True         # True never shares 1.0's entry
    sc = checkers.CheckerBackend(checkers.Composite(checkers.CellChecker(tb.cell), duck))
    assert sc.in_collision(Q0, 0.0) is True and sc.in_collision(Q0, PI) is False


def test_arm_swept_never_copies_one_angle_to_every_axis(pb):
    c = object.__new__(linkplan._Checker)
    c.backend, c.opt = pb, linkplan.LinkOptions()
    assert linkplan._Checker._arm_swept(c, Q1, Q1, 0.3) is None          # one angle on two axes: the backend decides
    assert linkplan._Checker._arm_swept(c, Q1, Q1, HIT) is True
    assert linkplan._Checker._arm_swept(c, Q1, Q1, CLEAR) is False
