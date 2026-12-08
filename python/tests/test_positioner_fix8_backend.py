"""Positioner fix 8 (audit handoffs/positioner_fix7_audit.md, items 1 and 3): CellBackend checks every joint and axis value with
positioner.real_check before any cast (bools, strings and NaN in q, Q, e1, ea, eb, e12 refuse, never answer clear), and the
batched Cell checks refuse a wrong joint count, unpaired QA / QB rows and a reshaped ext with the reason (P7_11)."""
import numpy as np
import pytest

pytest.importorskip("tesseract_robotics")

from lithocam import robot  # noqa: E402
from lithocam.studio import planner, program  # noqa: E402

Q0 = np.radians([0, -90, 90, 0, 0, 0])                 # the arm folded up: clear of the positioner (EXAMPLE pose)
BAD_PAIRS = (["0.0", "0.0"], [True, False], [0.0, True], (0.0, None), np.array(["0", "0"]), (0.0,), (0.0, 0.0, 0.0))


def _two_axis():
    be = planner.CellBackend("kr120", program.CELLS, None, "", np.eye(4), None,
                             positioner={"model": "DKP750-2 HW", "driven": "e1e2"})
    be.set_tool_mode("spindle")
    return be


def _table():
    be = planner.CellBackend("kr120", program.CELLS, None, "", np.eye(4), {"diameter": 0.8, "height": 0.04, "driven": "e1"})
    be.set_tool_mode("spindle")
    return be


def test_the_two_axis_backend_refuses_axis_values_that_are_not_real_numbers():
    be = _two_axis()
    Q = np.tile(Q0, (2, 1))
    assert be.in_collision(Q0, (0.0, 0.0)) is False and be.in_collision_swept(Q0, Q0, (0.0, 0.0), (0.0, 0.1)) is False
    assert list(be.in_collision_many(Q, (0.0, 0.0))) == [False, False]
    assert list(be._swept_many(Q, Q, (0.0, 0.0), (0.0, 0.1))) == [False, False]
    for e in BAD_PAIRS:
        be.cell.last_refusal = None
        assert be.in_collision(Q0, e) is True and be.cell.last_refusal, e
        assert be.in_collision_swept(Q0, Q0, e, (0.0, 0.0)) is True, e
        assert be.in_collision_swept(Q0, Q0, (0.0, 0.0), e) is True, e
        assert list(be.in_collision_many(Q, e)) == [True, True], e
        assert list(be._swept_many(Q, Q, e, (0.0, 0.0))) == [True, True], e
        assert list(be._swept_many(Q, Q, (0.0, 0.0), e)) == [True, True], e
    # one pair per row: a reshaped set of rows is refused, never reshaped to (n, 2)
    for E in (np.zeros((1, 4)), np.zeros((4, 1)), np.zeros((1, 2, 2)), np.zeros(4), np.zeros((3, 2))):
        assert list(be.in_collision_many(Q, E)) == [True, True], E.shape
        assert "E1/E2 rows" in be.cell.last_refusal, be.cell.last_refusal      # refused by the backend, with its reason
        assert list(be._swept_many(Q, Q, E, None)) == [True, True], E.shape
        assert "E1/E2 rows" in be.cell.last_refusal, be.cell.last_refusal
    # the held pair e12 (e = None) is checked too
    for held in ((0.0, True), ("0", 0.0), (float("nan"), 0.0), (0.0,)):
        be.e12 = held
        assert be.in_collision(Q0) is True and be.in_collision_swept(Q0, Q0) is True, held
        assert list(be.in_collision_many(Q)) == [True, True] and list(be._swept_many(Q, Q)) == [True, True], held
    be.e12 = (0.0, 0.0)
    assert be.in_collision(Q0) is False
    # joint rows: a bool or a string in Q refuses every row, never cast
    for Qb in ([list(Q0), list(Q0[:5]) + [True]], [list(Q0), list(Q0[:5]) + ["0"]], np.array([[True] * 6] * 2)):
        assert list(be.in_collision_many(Qb, (0.0, 0.0))) == [True, True]
        assert list(be._swept_many(Qb, Q, (0.0, 0.0), (0.0, 0.0))) == [True, True]


def test_the_table_backend_refuses_table_angles_that_are_not_real_numbers():
    be = _table()
    Q = np.tile(Q0, (2, 1))
    assert list(be.in_collision_many(Q, 0.1)) == [False, False] and list(be._swept_many(Q, Q, 0.0, [0.1, 0.2])) == [False, False]
    for e in ("0.1", True, [0.0, True], ["0", "0"], np.zeros((2, 2)), np.zeros(3)):
        assert list(be.in_collision_many(Q, e)) == [True, True], e
        assert list(be._swept_many(Q, Q, e, 0.0)) == [True, True], e
        assert list(be._swept_many(Q, Q, 0.0, e)) == [True, True], e
    for e in ("0.1", True, None):
        assert be.in_collision(Q0, e if e is not None else float("nan")) is True
    be.e1 = True                                         # a held angle that is a bool: refused, never 1 rad
    assert list(be.in_collision_many(Q)) == [True, True] and list(be._swept_many(Q, Q)) == [True, True]


def test_batched_cell_checks_refuse_wrong_shapes_with_the_reason():
    c = _two_axis().cell
    Q = np.tile(Q0, (2, 1))
    assert list(c.in_collision_many(Q, ext=np.zeros((2, 2)))) == [False, False]
    # a wrong joint count: refused, never a ValueError from a reshape
    for Qb, n in ((np.tile(Q0[:5], (2, 1)), 2), (Q0[:5], 1), (np.zeros((2, 3, 2)), 2), (np.zeros(12), 1)):
        c.last_refusal = None
        assert list(c.in_collision_many(Qb, ext=np.zeros((2, 2)))) == [True] * n, Qb.shape
        assert "joint" in c.last_refusal, c.last_refusal
        assert list(c.in_collision_swept_many(Qb, Qb, ext_a=np.zeros((2, 2)), ext_b=np.zeros((2, 2)))) == [True] * n, Qb.shape
    with pytest.raises(ValueError, match="collision check refused"):     # a scalar has no rows to answer: no answer is clear
        c.in_collision_many(0.0, ext=np.zeros((1, 2)))
    # unpaired swept rows: refused, never a dropped row and never an IndexError
    Q3 = np.tile(Q0, (3, 1))
    assert list(c.in_collision_swept_many(Q, Q3, ext_a=np.zeros((2, 2)), ext_b=np.zeros((2, 2)))) == [True, True]
    assert "pair" in c.last_refusal
    assert list(c.in_collision_swept_many(Q3, Q, ext_a=np.zeros((3, 2)), ext_b=np.zeros((3, 2)))) == [True, True, True]
    # P7_11: ext with a third axis, or reshaped rows, is refused (never reshaped to (n, 2))
    for E in (np.zeros((1, 2, 2)), np.zeros((1, 4)), np.zeros((4, 1)), np.zeros(4)):
        c.last_refusal = None
        assert list(c.in_collision_many(Q, ext=E)) == [True, True], E.shape
        assert "ext" in c.last_refusal, c.last_refusal
        assert list(c.in_collision_swept_many(Q, Q, ext_a=E, ext_b=np.zeros((2, 2)))) == [True, True], E.shape
        assert list(c.in_collision_swept_many(Q, Q, ext_a=np.zeros((2, 2)), ext_b=E)) == [True, True], E.shape
    # rows that are not all sequences count as rows
    assert list(robot._refused_batch(["bad", list(Q0)], "test")) == [True, True]
    assert list(robot._refused_batch(list(Q0), "test")) == [True]


def test_a_cell_with_no_external_joints_refuses_axis_values_in_a_batch():
    be = planner.CellBackend("kr120", program.CELLS, None, "", np.eye(4), None)
    be.set_tool_mode("spindle")
    c = be.cell
    Q = np.tile(Q0, (2, 1))
    assert list(c.in_collision_many(Q)) == [False, False] and list(c.in_collision_many(Q, ext=np.zeros((2, 0)))) == [False, False]
    assert list(c.in_collision_many(Q, ext=[1.0, 2.0, 3.0])) == [True, True] and "ext" in c.last_refusal
    assert list(c.in_collision_swept_many(Q, Q, ext_a=[1.0, 2.0], ext_b=None)) == [True, True]
