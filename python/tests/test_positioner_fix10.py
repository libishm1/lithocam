"""Positioner fix 10 (audit handoffs/positioner_fix9_audit.md): collides, collides_swept and collides_many decide "has axes"
from the cell that runs the check (cell.ext_joints), never from cached wrapper flags; stock_guard.cell_gaps takes one row of
external-axis values per joint row on a two-axis cell; the guards drop the angles on a fixed cell and forward them on a
driven table; CellBackend._no_axes takes an empty array of at most one axis (single) or two (batch); coordinated_path refuses
tool poses that are not a sequence with a reason."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("tesseract_robotics")

from lithocam.robot import TIP  # noqa: E402
from lithocam.studio import planner, positioner_plan as pp, program, stock_guard as SG  # noqa: E402
from lithocam.studio.statue_ops import CutterGuard  # noqa: E402
from test_positioner_fix8_backend import Q0, _two_axis  # noqa: E402
from test_positioner_plan import _backend, _station  # noqa: E402

Q2 = np.tile(Q0, (2, 1))
PI = math.pi
HIT2, CLEAR2 = (0.0, 0.0), (0.5, 0.0)          # the positioner probe touches the arm at HIT2, not at CLEAR2 (E2 turns
#                                                about an axis through the tip at Q0, so E1 moves the probe away)


def _probe(be, link, ext, name):
    """A 0.25 m box on `link` around the robot tip at Q0 with the external axes at `ext`: the arm touches it there only."""
    c = be.cell
    c.in_collision(Q0, ext=list(ext))                          # makes the state solver
    s = c._solver.getState(c.joint_names + c.ext_joints, np.concatenate([Q0, ext]))
    T_link = np.asarray(s.link_transforms[link].matrix())
    p = np.asarray(s.link_transforms[TIP].matrix())[:, 3]
    c.add_box_obstacle(name, (0.25, 0.25, 0.25), tuple((np.linalg.inv(T_link) @ p)[:3]), 0.0, parent=link)
    return be


def _fixed():
    be = planner.CellBackend("kr120", program.CELLS, None, "", np.eye(4), None)
    be.set_tool_mode("spindle")
    return be


def _table_probe():
    be = planner.CellBackend("kr120", program.CELLS, None, "", np.eye(4), {"diameter": 0.8, "height": 0.04, "driven": "e1"})
    be.set_tool_mode("spindle")
    return _probe(be, "turntable_e1_link", [0.0], "turntable_probe")


@pytest.fixture(scope="module")
def tb():
    return _table_probe()


@pytest.fixture(scope="module")
def pb():
    be = _two_axis()
    return _probe(be, be.positioner_info["turn_link"], list(HIT2), "positioner_probe")


def test_the_probe_scenes_depend_on_the_axes(tb, pb):
    assert tb.cell.in_collision(Q0, ext=[0.0]) is True and tb.cell.in_collision(Q0, ext=[PI]) is False
    assert pb.cell.in_collision(Q0, ext=list(HIT2)) is True and pb.cell.in_collision(Q0, ext=list(CLEAR2)) is False


# ------------------------------------------------------------------------------------------------ item 1
def test_a_tesseract_backend_around_a_cell_with_a_table_gets_the_angles(tb):
    t = planner.TesseractBackend(tb.cell)                       # no table_axis, no positioner_axes: the cell decides
    assert planner.ext_axes(t) == (1, None)
    for held, e, want in ((PI, 0.0, True), (0.0, PI, False)):   # the held angle is the other one: dropping shows
        tb.cell.ext_values = np.array([held])
        assert planner.collides(t, Q0, e) is want, (held, e)
        tb.cell.ext_values = np.array([held])
        assert planner.collides_swept(t, Q0, Q0, e, e) is want, (held, e)
        tb.cell.ext_values = np.array([held])
        assert list(planner.collides_many(t, Q2, np.array([e, e]))) == [want, want], (held, e)


def test_axes_added_after_the_backend_was_made_are_never_dropped():
    be = _fixed()
    be.cell.add_rotary_table("turntable_e1", (0.0, 0.0, 0.0), -PI, PI)
    assert be.table_axis is False and be.cell.ext_joints == ["turntable_e1"]
    assert be.cell.in_collision_swept(Q0, Q0, ext_a=[0.5], ext_b=[0.8]) is False      # the scene itself is clear
    for call in (lambda: planner.collides_swept(be, Q0, Q0, 0.5, 0.8), lambda: planner.collides_swept(be, Q0, Q0),
                 lambda: planner.collides(be, Q0, 0.5), lambda: planner.collides(be, Q0)):
        be.cell.last_refusal = None
        assert call() is True and "another scene" in be.cell.last_refusal
    assert list(planner.collides_many(be, Q2, np.array([0.5, 0.8]))) == [True, True]
    assert list(planner.collides_many(be, Q2)) == [True, True] and "another scene" in be.cell.last_refusal


def test_a_flag_that_disagrees_with_the_cell_is_refused(tb):
    tb.table_axis = False                                       # a stale flag over a cell with a table joint
    try:
        tb.cell.last_refusal = None
        assert planner.collides_swept(tb, Q0, Q0, PI, PI) is True and "another scene" in tb.cell.last_refusal
        assert planner.collides(tb, Q0, PI) is True
        assert list(planner.collides_many(tb, Q2, np.array([PI, PI]))) == [True, True]
    finally:
        tb.table_axis = True
    assert planner.collides_swept(tb, Q0, Q0, PI, PI) is False and planner.collides(tb, Q0, PI) is False


def test_without_a_cell_the_flags_decide_and_are_refused_when_they_disagree():
    class Rec:
        def __init__(self, **kw):
            self.__dict__.update(kw)
            self.calls = []

        def in_collision(self, q, e1=None):
            self.calls.append(e1)
            return False

        def in_collision_swept(self, qa, qb, ea=None, eb=None):
            self.calls.append((ea, eb))
            return False
    for kw in ({"table_axis": True, "positioner_axes": 2}, {"table_axis": "yes"}, {"positioner_axes": True},
               {"positioner_axes": -1}, {"positioner_axes": 2.0}, {"table_axis": 1}):
        b = Rec(**kw)
        assert planner.collides_swept(b, Q0, Q0, 0.3, 0.4) is True and planner.collides(b, Q0, 0.3) is True, kw
        assert list(planner.collides_many(b, Q2, np.array([0.3, 0.4]))) == [True, True], kw
        assert b.calls == [] and b.last_refusal, kw
    b = Rec(positioner_axes=2)
    assert planner.collides(b, Q0, (0.3, 0.4)) is False and planner.collides_many(b, Q2, np.zeros((2, 2))).tolist() == [False] * 2
    assert b.calls[0] == (0.3, 0.4) and list(b.calls[1]) == [0.0, 0.0] and list(b.calls[2]) == [0.0, 0.0]


def test_a_two_axis_positioner_gets_its_pair_in_collides_and_collides_many(pb):
    assert planner.ext_axes(pb) == (2, None)
    for held, e, want in ((CLEAR2, HIT2, True), (HIT2, CLEAR2, False)):
        pb.e12 = held                                           # the held pair is the other one: dropping shows
        assert planner.collides(pb, Q0, e) is want, (held, e)
        assert list(planner.collides_many(pb, Q2, np.array([e, e]))) == [want, want], (held, e)
        assert planner.collides_swept(pb, Q0, Q0, e, e) is want, (held, e)
    pb.e12 = (0.0, 0.0)


# ------------------------------------------------------------------------------------------------ item 2
def test_cell_gaps_on_a_two_axis_cell_takes_one_pair_per_row(pb):
    c = _two_axis().cell
    d, _, _ = SG.cell_gaps(c, Q0, np.zeros((1, 2)))             # a fresh cell (no state solver yet): no AttributeError
    assert d.shape == (1,)
    c = pb.cell
    rows = np.array([HIT2, CLEAR2])
    d, bl, ob = SG.cell_gaps(c, Q2, rows)                      # (n, 2) rows: no TypeError
    assert np.isfinite(d[0]) and ob[0] == "positioner_probe" and np.isinf(d[1]), (d, ob)
    for k in range(2):                                          # each row to E1 and E2 in the cell's joint order
        c.ext_values = rows[k].copy()
        assert SG.cell_gaps(c, Q0)[0][0] == d[k] and SG.cell_gaps(c, Q0, rows[k:k + 1])[0][0] == d[k]
    assert np.isfinite(SG.cell_gaps(c, Q0, [CLEAR2[::-1]])[0][0])      # E1 and E2 swapped: the probe is at the arm
    for E in (np.zeros(2), np.zeros((2, 1)), np.zeros((2, 3)), np.zeros((1, 2)), [[0.0, True], [0.0, 0.0]],
              [[0.0, float("nan")], [0.0, 0.0]]):
        with pytest.raises(ValueError, match="cell_gaps refused"):
            SG.cell_gaps(c, Q2, E)                              # a value per row copied to both axes: refused


def test_cell_gaps_on_a_table_cell_uses_each_row_and_a_fixed_cell_ignores_angles(tb):
    d, _, ob = SG.cell_gaps(tb.cell, Q2, np.array([0.0, PI]))
    assert np.isfinite(d[0]) and ob[0] == "turntable_probe" and np.isinf(d[1]), (d, ob)
    fresh = _table_probe().cell                                 # a fresh table cell holding no valid angle
    fresh._mgr = None
    fresh.ext_values = np.array([float("nan")])
    d2, _, _ = SG.cell_gaps(fresh, Q2, np.array([0.0, PI]))     # the first check takes E's first row, not the store
    assert np.array_equal(np.isfinite(d2), [True, False])
    fresh.ext_values = np.array([float("nan")])                 # (the first check stored E's first row)
    with pytest.raises(ValueError, match="cell_gaps refused"):
        SG.cell_gaps(fresh, Q2)                                 # no E and no valid stored angle: refused
    fx = _fixed().cell
    assert fx._mgr is None
    a = SG.cell_gaps(fx, Q2, np.array([0.3, 0.4]))[0]           # a fresh fixed cell: the angles are not the scene's
    assert np.array_equal(a, SG.cell_gaps(fx, Q2)[0])
    fy = _fixed().cell
    with pytest.raises(ValueError, match="cell_gaps refused: the first check"):
        SG.cell_gaps(fy, np.full((1, 6), np.nan))               # a refused first check: a reason, never AttributeError


# ------------------------------------------------------------------------------------------------ item 3
def _guards(inner):
    arm = SimpleNamespace(dof=6)
    sg = SG.StockGuard(inner, arm, np.eye(4), np.eye(4), 0.0, SimpleNamespace(cell=6.0), [], {})
    sg._arm_swept = lambda *a: False
    cg = CutterGuard(inner, arm, np.eye(4), np.eye(4), 0.0, SimpleNamespace(field=SimpleNamespace(cell=1.0)),
                     SimpleNamespace(centre_offset=lambda: 0.0, r=1.0))
    for g in (sg, cg):                                          # the guards' own cutter / stone checks pass: the inner cell decides
        g.joint_moves_hit = lambda A, B, EA, EB: np.zeros(len(A), bool)
    return sg, cg


def test_the_guards_drop_the_angles_on_a_fixed_cell():
    be = _fixed()
    for g in _guards(be):
        be.cell.last_refusal = None
        assert g.in_collision_swept(Q0, Q0, 0.3, 0.4) is False and be.cell.last_refusal is None, type(g).__name__
        assert list(g.in_collision_swept_many(Q2, Q2, [0.3, 0.3], [0.4, 0.4])) == [False, False], type(g).__name__
        assert be.cell.last_refusal is None


def test_the_guards_forward_the_angles_on_a_driven_table(tb):
    for g in _guards(tb):
        for held, e, want in ((PI, 0.0, True), (0.0, PI, False)):
            tb.e1 = held                                        # the held angle is the other one: dropping shows
            assert g.in_collision_swept(Q0, Q0, e, e) is want, (type(g).__name__, held, e)
            assert list(g.in_collision_swept_many(Q2, Q2, [e, e], [e, e])) == [want, want], (type(g).__name__, held, e)
    tb.e1 = 0.0


# ------------------------------------------------------------------------------------------------ item 4
def test_a_backend_with_no_axis_takes_empty_arrays_as_the_cell_does():
    be = _fixed()
    c = be.cell
    for e in (np.zeros((0, 0)), np.zeros((0, 2)), np.zeros((2, 0)), np.zeros((0, 0, 0))):
        assert c.in_collision(Q0, ext=e) is True                # the cell refuses more than one axis
        c.last_refusal = None
        assert be.in_collision(Q0, e) is True and "shape" in c.last_refusal, e.shape
        assert be.in_collision_swept(Q0, Q0, e, None) is True and be.in_collision_swept(Q0, Q0, None, e) is True, e.shape
    for e in (np.zeros(0), [], ()):
        assert be.in_collision(Q0, e) is False and be.in_collision_swept(Q0, Q0, e, e) is False
    for e in (np.zeros((0, 0)), np.zeros((0, 2)), np.zeros((2, 0)), np.zeros(0)):   # a batch: up to two axes, as _ext_rows
        assert list(c.in_collision_many(Q2, ext=e)) == [False, False], e.shape
        assert list(be.in_collision_many(Q2, e)) == [False, False] and list(be._swept_many(Q2, Q2, e, e)) == [False, False]
    e = np.zeros((0, 0, 0))
    assert list(c.in_collision_many(Q2, ext=e)) == [True, True]
    c.last_refusal = None
    assert list(be.in_collision_many(Q2, e)) == [True, True] and "shape" in c.last_refusal
    assert list(be._swept_many(Q2, Q2, e, None)) == [True, True] and list(be._swept_many(Q2, Q2, None, e)) == [True, True]


# ------------------------------------------------------------------------------------------------ item 5
def test_coordinated_path_refuses_tool_poses_that_are_not_a_sequence():
    st, be = _station("DKP750-2 HW"), _backend()
    for tg in (None, 5.0, np.eye(4), "poses", iter([np.eye(4)]), {"a": np.eye(4)}):
        r = pp.coordinated_path(be, st, tg, [0.0], [0.0])
        assert r["ok"] is False and r["recs"] == [] and r["index"] == 0 and "tool poses" in r["reason"], (tg, r)
