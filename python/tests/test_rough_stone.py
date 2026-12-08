# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The stone present at a roughing step's two ends (studio.statue_ops, O61, planner round 11): the chain keeps the
stock before each setup; the guard reads the cutting part as a covered cylinder (a flat bottom at the tip, not a
tool radius under it); a pose it passes holds no point of the cylinder in the modelled stone; the first and last
sample of a step that fail are marked not reached; a retract of 0 from a slot is refused by the move after it."""
import math

import numpy as np
import pytest

from lithocam import statue as S
from lithocam.studio import statue_ops as SO, stock_guard as SG

from test_rough_floor import BLANK, CELL, FLUTE, RHO, STEPDOWN, STEPOVER, _Tool, _pocket_part
from test_rough_ends import STICKOUT

CUT = ("feed", "plunge")


def _chain(monkeypatch, text):
    monkeypatch.setattr(S, "cutter_from_tool", lambda tool, spindle=None, extension=(): S.Cutter(
        "flat", RHO, RHO, FLUTE, RHO, STICKOUT))
    V, F = _pocket_part()
    stock = dict(zip(("xmin", "ymin", "zmin"), BLANK[0]), **dict(zip(("xmax", "ymax", "zmax"), BLANK[1])))
    return SO._rough_chain(V[F], _Tool(), stock, SO.parse_setups(text), STEPDOWN, STEPOVER, 3.0, CELL, "", 0.0,
                           40.0, 20.0, CELL, 180.0)


def test_the_chain_keeps_the_stock_before_each_setup(monkeypatch):
    """Before setup 0: the blank; before setup 1: the stock of the chain of setup 0 alone; after the last: the
    chain's stock. Bit for bit, and the chain's own stock is not changed by the reading."""
    monkeypatch.setattr(SO, "_CACHE", {})
    two = _chain(monkeypatch, "30,0; 120,60")
    one = _chain(monkeypatch, "30,0")
    final = two["stock"].sdf.tobytes()
    from lithocam.sdfstock import SdfStock
    blank = SdfStock.from_box(BLANK[0], BLANK[1], CELL)
    assert SO.rough_stock_at(two, 0).tobytes() == blank.sdf.tobytes()
    assert SO.rough_stock_at(two, 1).tobytes() == one["stock"].sdf.tobytes()
    assert SO.rough_stock_at(two, 2).tobytes() == final
    assert two["stock"].sdf.tobytes() == final
    assert not np.array_equal(SO.rough_stock_at(two, 1), SO.rough_stock_at(two, 2))   # setup 1 cuts


# ------------------------------------------------------------------------------------------------ the guard
GRID_LO, GRID_N, GRID_CELL = np.array([-42.0, -42.0, -12.0]), (15, 15, 17), 6.0


def _slab_model():
    """Stone where z <= 0 (nodes), air elsewhere, on a 6 mm grid over x, y in [-42, 42], z in [-12, 84] (mm)."""
    z = GRID_LO[2] + GRID_CELL * np.arange(GRID_N[2])
    sdf = np.where(z[None, None, :] <= 1e-9, -1.0, 100.0) * np.ones(GRID_N)
    return SG.StockModel(sdf.astype(np.float32), GRID_LO, GRID_CELL, 3.0, "a slab (test)")


def _guard(model, stack=(), cut_clearance=0.0):
    return SO.RoughStoneGuard(None, None, np.eye(4), np.eye(4), 0.0, model, list(stack), {"shank": 0.0}, None,
                              RHO, FLUTE, cut_clearance)


# ------------------------------------------------------------------------------------------------ cutting part clearance
class _HalfSpace:
    """Stone where z <= 0, read exactly: the lower bound of the distance to it is z (a test model, no grid)."""
    source, cell = "z <= 0 (test)", GRID_CELL

    def lower_bound(self, P):
        return np.asarray(P, float)[..., 2]


class _St:
    def __init__(self, v):
        self.rough_cutter_clearance = v


def test_the_cutting_part_keeps_the_station_clearance():
    """O61 clearance at 2 mm (owner, 2026-11-30): a pose whose cutting part the guard reads 1.5 mm from the stone is
    refused, one it reads 2.5 mm from the stone passes; at 0 mm (no value, today's reading) both pass. The gap is the
    guard's own lower bound (its lattice cover and motion growth included), so the clearance is added to it exactly."""
    up = np.array([[0.0, 0.0, 1.0]])
    g0 = _guard(_HalfSpace())
    base = g0.cutter_margins([[0.0, 0.0, 50.0]], up)[0] - 50.0      # the margin is the tip height plus this
    g2 = _guard(_HalfSpace(), cut_clearance=SO.cutter_clearance(_St(2.0))[0])
    for gap, ok2 in ((1.5, False), (2.5, True)):
        tip = np.array([[0.0, 0.0, gap - base]])
        assert g0.cutter_margins(tip, up)[0] == pytest.approx(gap)
        assert g2.cutter_margins(tip, up)[0] == pytest.approx(gap - 2.0)
        assert not g0._hits_at(tip, up)[0]
        assert g2._hits_at(tip, up)[0] == (not ok2), gap
    # the same 2 mm on the slab model takes exactly 2 mm off every margin
    m, tips = _slab_model(), np.array([[0.0, 0.0, 14.0], [3.0, -2.0, 20.0]])
    A = np.array([[0.0, 0.0, 1.0], [0.3, 0.1, 1.0]])
    assert np.allclose(_guard(m).cutter_margins(tips, A) - _guard(m, cut_clearance=2.0).cutter_margins(tips, A), 2.0)


def test_the_cutting_part_clearance_comes_from_the_station():
    assert SO.cutter_clearance(_St(None)) == (0.0, "")                       # not set: 0 mm, the caller warns
    assert SO.cutter_clearance(_St(2)) == (2.0, "")
    assert SO.cutter_clearance(_St({"mm": 2.0, "note": "EXAMPLE"})) == (2.0, "EXAMPLE")
    assert SO.cutter_clearance(object()) == (0.0, "")                        # a station from before the field
    for bad in (-1.0, float("nan"), float("inf"), True, "2", {"note": "x"}, {"mm": 2.0, "margin": 1.0}, [2.0]):
        with pytest.raises(ValueError, match="rough_cutter_clearance"):
            SO.cutter_clearance(_St(bad))
    with pytest.raises(ValueError, match="clearance"):
        _guard(_slab_model(), cut_clearance=-0.5)


def test_the_cutting_part_is_read_at_its_flat_bottom():
    m = _slab_model()
    g = _guard(m)
    up = np.array([[0.0, 0.0, 1.0]])
    assert g.cutter_margins([[0.0, 0.0, 1.0]], up)[0] < 0          # the bottom in the stone's skin: refused
    assert g.cutter_margins([[0.0, 0.0, 14.0]], up)[0] >= 0        # 14 mm over the slab: clear
    # a chain of balls on the axis (studio.stock_guard.StockGuard's bodies) reads the same bottom a radius lower;
    # the guard then reads the body again as its exact cylinder (O72), which clears it as well
    chain = SG.StockGuard(None, None, np.eye(4), np.eye(4), 0.0, m, [("flutes", "shank", RHO, 0.0, FLUTE)],
                          {"shank": 0.0})
    z14 = np.array([[0.0, 0.0, 14.0]])
    assert chain.body_gaps(z14, up, refine=False)[0, 0] < 0
    assert not chain._hits_at(z14, up)[0]
    assert not g._hits_at(np.array([[0.0, 0.0, 14.0]]), up)[0]


def test_a_pose_the_guard_passes_holds_no_point_of_the_cutter_in_the_stone():
    """Random tips and tool axes over the slab: where the guard passes, every point of the cylinder (radius, flute
    length; a dense sample) lies outside the modelled stone (the balls of half a cell diagonal about the stone nodes
    reach z = h). Some poses pass and some are refused."""
    m = _slab_model()
    g = _guard(m)
    rng = np.random.default_rng(7)
    tips = np.c_[rng.uniform(-5, 5, (400, 2)), rng.uniform(0.0, 30.0, 400)]
    A = np.c_[rng.normal(size=(400, 2)) * 0.4, np.ones(400)]
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    ok = g.cutter_margins(tips, A) >= 0
    assert 20 < ok.sum() < 380
    ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    loc = np.array([[r * math.cos(a), r * math.sin(a), t] for r in np.linspace(0, RHO, 6) for a in ang
                    for t in np.linspace(0, FLUTE, 31)])
    for tip, a in zip(tips[ok], A[ok]):
        R = S.frame_z(a)
        P = tip + loc @ R
        assert P[:, 2].min() >= m.h - 1e-6


def test_the_side_of_the_cutter_against_a_wall():
    x = GRID_LO[0] + GRID_CELL * np.arange(GRID_N[0])
    sdf = (np.where(x[:, None, None] <= 1e-9, -1.0, 100.0) * np.ones(GRID_N)).astype(np.float32)
    g = _guard(SG.StockModel(sdf, GRID_LO, GRID_CELL, 3.0, "a wall (test)"))
    up = np.array([[0.0, 0.0, 1.0]])
    assert g.cutter_margins([[RHO + 1.0, 0.0, 30.0]], up)[0] < 0     # beside the wall, in its skin
    assert g.cutter_margins([[RHO + 15.0, 0.0, 30.0]], up)[0] >= 0


class _Fake:
    """A guard that answers from a set of joint rows (first joint value) and never meets the arm."""

    def __init__(self, bad):
        self.bad = set(bad)

    def hits(self, Q, E):
        return np.array([float(q[0]) in self.bad for q in np.asarray(Q, float)])

    def _arm_swept(self, qa, qb, ea, eb):
        return False

    # the cut samples (O71): clear here (tests/test_rough_cut_arm.py checks them)
    class robot:
        @staticmethod
        def tcp_many(Q):
            return np.asarray(Q, float)

    def _part_poses_many(self, T, E):
        return np.asarray(T, float)[:, :3], np.asarray(T, float)[:, :3]

    def gaps_at(self, tips, axes):
        n = len(tips)
        return np.full(n, np.inf), np.full(n, np.inf), np.zeros(n, int)

    def arm_gaps(self, Q, E):
        n = len(Q)
        return np.full(n, np.inf), np.full(n, np.inf), [""] * n


def test_the_ends_that_meet_the_stone_are_marked_not_reached():
    kinds = ["rapid", "rapid", "plunge", "feed", "feed", "rapid", "rapid"]
    qs = [np.full(6, float(k)) for k in range(len(kinds))]
    e = np.zeros(len(kinds))
    oks = [True] * len(kinds)
    rep = SO.rough_end_check(_Fake({0.0}), _Fake({6.0}), kinds, qs, oks, e, CUT)
    assert oks == [False, True, True, True, True, True, False]
    assert rep["leadin_start"] == 1 and rep["retract_end"] == 1
    oks = [True] * len(kinds)                         # the stone before is not asked about the retract, nor after it
    SO.rough_end_check(_Fake({6.0}), _Fake({0.0}), kinds, qs, oks, e, CUT)    # about the lead-in
    assert all(oks)


# ------------------------------------------------------------------------------------------------ in the program
pytest.importorskip("lithocam.studio.core")
from lithocam.studio import program  # noqa: E402

from cable_example import EXAMPLE_CABLE, example_cable  # noqa: E402,F401
from test_statue_studio import _station, cell  # noqa: E402,F401


def _program(setups):
    steps = [program.Step("movej", {"joints": [0, 0, 0, 0, 30, 0]})]
    for k, (tb, tl, *_o) in enumerate(SO.parse_setups(setups)):
        steps += [program.Step("setup", {"yaw": tb}),
                  program.Step("statue_rough", {"tool": "R8", "setups": setups, "index": k, "stepdown": 10.0,
                                                "stepover": 6.0, "allowance": 1.0, "stock_cell": 3.0,
                                                "facing_deg": 180.0, "feed": 1000.0, "rpm": 6000.0, "spins": 4,
                                                "tolerance": 0.05, "table_radius": 60.0, "table_height": 20.0}),
                  program.Step("movej", {"joints": [0, 0, 0, 0, 30, 0]})]
    return program.Program("R", steps)


def test_a_retract_of_0_from_a_slot_is_refused_by_the_move_after_it(cell):
    """With the setup's own retract the move home (step 4) is checked against the stone the setup leaves and
    passes; with retract=0 the tool would leave its last cut sideways through the stone: the move home is refused
    and not posted clean. At 6a9299d (no stone check) the same move was posted with no error. The links between cuts
    inside the setup are refused in this small cell with or without the check (the cutter's start in the part's
    convex cover): not this test's question."""
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import planner
    tmp, tools, part = cell
    st = _station("irb6700", [2.0, 0.0, 0.9], {"diameter": 0.12, "height": 0.02, "driven": "e1"}, tmp)
    robot = program.load_robot("irb6700")

    def home(ex):
        return ([e for e in ex.errors if e.startswith("step 4")],
                sum(int((~s.ok).sum()) for s in ex.segments if s.step == 3))
    ex = program.expand(st, robot, _program("0,0"), tools, part, backend=planner.make_backend(st, program.CELLS))
    assert any("stone present (the stock before roughing setup 1 of 1" in m for m in ex.messages), ex.messages
    assert any("sets no rough_cutter_clearance" in m for m in ex.messages), ex.messages      # not set: warned
    assert home(ex) == ([], 0)
    ex0 = program.expand(st, robot, _program("0,0,retract=0"), tools, part,
                         backend=planner.make_backend(st, program.CELLS))
    errs, bad = home(ex0)
    # step 4 refuses both the controlled unwind (its start collides with the stone) and the fallback link
    assert errs and bad > 0, (errs, bad)
    assert any("link refused" in e and "cutting part against stone" in e for e in errs), errs
    assert all("link refused" in e or "unwind collides" in e for e in errs), errs


def test_a_bad_cutting_part_clearance_refuses_the_roughing_step(cell):
    """The station value reaches the guard (stated in the step's messages); a value that is not a number of mm
    refuses the step with the field's name in the error, nothing is assumed."""
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import planner
    tmp, tools, part = cell
    st = _station("irb6700", [2.0, 0.0, 0.9], {"diameter": 0.12, "height": 0.02, "driven": "e1"}, tmp)
    robot = program.load_robot("irb6700")
    st.rough_cutter_clearance = {"mm": 2.0, "note": "EXAMPLE test"}
    ex = program.expand(st, robot, _program("0,0"), tools, part, backend=planner.make_backend(st, program.CELLS))
    assert any("cutting part clearance 2 mm (EXAMPLE test)" in m for m in ex.messages), ex.messages
    st.rough_cutter_clearance = "two"
    ex = program.expand(st, robot, _program("0,0"), tools, part, backend=planner.make_backend(st, program.CELLS))
    assert any("rough_cutter_clearance" in e for e in ex.errors), ex.errors
