"""Positioner fix 9 (audit handoffs/positioner_fix8_audit.md): a cell or CellBackend with no external axis refuses any axis
value given anyway (never dropped), rot_axis refuses a zero axis, solve_target checks its seed, coordinated_path refuses E1 /
E2 values that are not a sequence with a reason, and CellBackend checks the shape of Q before any axis value."""
import numpy as np
import pytest

pytest.importorskip("tesseract_robotics")

from lithocam import positioner as pz  # noqa: E402
from lithocam.studio import planner, positioner_plan as pp, program  # noqa: E402
from test_positioner_fix8_backend import Q0, _table, _two_axis  # noqa: E402
from test_positioner_plan import _backend, _station, _tool_pose  # noqa: E402

Q2 = np.tile(Q0, (2, 1))
GIVEN = ([1.0, 2.0], 0.3, [0.0], np.zeros(2), [True, "bad"], "bad", True, float("nan"), np.zeros((1, 2)))


@pytest.fixture(scope="module")
def be0():
    be = planner.CellBackend("kr120", program.CELLS, None, "", np.eye(4), None)
    be.set_tool_mode("spindle")
    return be


def test_a_cell_with_no_external_axis_refuses_axis_values_given_anyway(be0):
    c = be0.cell
    assert c.in_collision(Q0) is False and c.in_collision(Q0, ext=[]) is False                    # None or empty: checked
    assert c.in_collision_swept(Q0, Q0) is False and c.in_collision_swept(Q0, Q0, ext_a=[], ext_b=[]) is False
    for e in GIVEN:
        c.last_refusal = None
        assert c.in_collision(Q0, ext=e) is True and c.last_refusal, e
        assert c.in_collision_swept(Q0, Q0, ext_a=e, ext_b=None) is True, e
        assert c.in_collision_swept(Q0, Q0, ext_a=None, ext_b=e) is True, e


def test_a_backend_with_no_external_axis_refuses_axis_values_given_anyway(be0):
    assert be0.in_collision(Q0) is False and be0.in_collision_swept(Q0, Q0) is False
    assert list(be0.in_collision_many(Q2)) == [False, False] and list(be0._swept_many(Q2, Q2)) == [False, False]
    assert be0.in_collision(Q0, []) is False and list(be0.in_collision_many(Q2, [])) == [False, False]
    for e in GIVEN:
        be0.cell.last_refusal = None
        assert be0.in_collision(Q0, e) is True and be0.cell.last_refusal, e
        assert be0.in_collision_swept(Q0, Q0, e, None) is True and be0.in_collision_swept(Q0, Q0, None, e) is True, e
        assert list(be0.in_collision_many(Q2, e)) == [True, True], e
        assert list(be0._swept_many(Q2, Q2, e, None)) == [True, True] and list(be0._swept_many(Q2, Q2, None, e)) == [True, True], e
    # callers with no axes ask without them (as collides()): the guards' swept path keeps a fixed-table angle to itself
    assert planner.collides(be0, Q0, 0.3) is False and planner.collides_swept(be0, Q0, Q0, 0.3, 0.4) is False
    assert list(planner.collides_many(be0, Q2, np.array([0.3, 0.4]))) == [False, False]


def test_collides_swept_passes_the_axis_values_to_a_backend_with_axes():
    class Rec:
        def __init__(self, **kw):
            self.__dict__.update(kw)
            self.calls = []

        def in_collision_swept(self, qa, qb, ea=None, eb=None):
            self.calls.append((ea, eb))
            return False
    for kw, want in (({"table_axis": True}, (0.3, 0.4)), ({"positioner_axes": 2}, (0.3, 0.4)), ({}, (None, None))):
        b = Rec(**kw)
        planner.collides_swept(b, Q0, Q0, 0.3, 0.4)
        assert b.calls == [want], kw


def test_rot_axis_refuses_a_zero_axis():
    for axis in ([0, 0, 0], [0.0, 0.0, 1e-13], np.zeros(3)):
        with pytest.raises(pz.PositionerRangeError, match="no direction"):
            pz.rot_axis(axis, 10.0)
    assert np.allclose(pz.rot_axis([0, 0, 1e-6], 90)[:3, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12)


def test_solve_target_refuses_a_seed_that_is_not_real_numbers():
    st, be = _station("DKP750-2 HW"), _backend()
    T = _tool_pose()
    ok = pp.solve_target(be, st, T, 0.0, 0.0)
    assert ok["ok"] and pp.solve_target(be, st, T, 0.0, 0.0, seed=ok["q"])["ok"]
    for seed in ([True] * 6, ["0"] * 6, [float("nan")] * 6, np.zeros(5), np.zeros((1, 6)), 0.0):
        r = pp.solve_target(be, st, T, 0.0, 0.0, seed=seed)
        assert r["ok"] is False and r["q"] is None and "seed" in r["reason"], (seed, r)


def test_coordinated_path_refuses_angles_that_are_not_a_sequence():
    st, be = _station("DKP750-2 HW"), _backend()
    tg = [_tool_pose(0.0, 0.0, 0.75), _tool_pose(0.05, 0.0, 0.75)]
    for e1, e2, name in ((None, [0.0, 30.0], "E1"), (5.0, [0.0, 30.0], "E1"), ([0.0, 1.0], None, "E2"),
                         ([0.0, 1.0], "03", "E2"), (np.float64(1.0), [0.0, 3.0], "E1"), ([0.0, 1.0], np.zeros((2, 1)), "E2")):
        r = pp.coordinated_path(be, st, tg, e1, e2)
        assert r["ok"] is False and r["recs"] == [] and "the {} values".format(name) in r["reason"], (e1, e2, r)


def test_a_scalar_joint_batch_fails_the_same_whatever_the_axis_values(be0):
    for be, es in ((_two_axis(), ("bad", (0.0, 0.0), None)), (_table(), ("bad", 0.1, None)), (be0, ("bad", [1.0], None))):
        for e in es:
            with pytest.raises(ValueError, match="collision check refused: the joint rows"):
                be.in_collision_many(0.0, e)
            with pytest.raises(ValueError, match="collision check refused: the joint rows A"):
                be._swept_many(0.0, 0.0, e, e)
        assert list(be.in_collision_many(np.zeros((2, 5)), "bad")) == [True, True]          # a wrong joint count: refused
