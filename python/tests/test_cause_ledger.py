# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""One first cause per left-out cut sample of a statue step (studio.causes, planner round 10): the ledger sums to
the left-out total, one small case per cause, and the cable counter of studio.posture no longer holds the cuts the
stone guard stops. A small step on an IRB 6700 with the closed form and a cell that collides only where a test says."""
import math
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
from lithocam.sdfstock import SdfStock  # noqa: E402
from lithocam.studio import analytic_ik, causes, cell_limits, planner, posture, program, statue_ops  # noqa: E402
from lithocam.studio import stock_guard as SG  # noqa: E402
from needs_core import needs_core  # noqa: E402

SPINS = [2 * math.pi * k / 8 for k in range(8)]


class _Cell:
    """The closed form of the robot; in contact where `hit(q)` says (default: nowhere)."""

    def __init__(self, robot, hit=None):
        self.robot = robot
        self.analytic = analytic_ik.AnalyticIK(robot)
        self.limits = np.c_[robot.lower, robot.upper]
        self.hit = hit

    def ik(self, T, seed=None):
        return self.analytic.branches(T, seed)

    def in_collision(self, q, ext=None):
        return bool(self.hit(np.asarray(q, float))) if self.hit is not None else False


def _work():
    w = np.eye(4)
    w[:3, 3] = [1.6, 0.0, 0.6]
    return w


def _pass(xs, y=0.0):
    """One pass on a vertical tool axis through the points x (mm), with its approach, entry and retract."""
    a = np.array([0.0, 0.0, 1.0])
    mv = [("rapid", np.array([xs[0], y, 40.0]), a, {"e1": 0.0}), ("rapid", np.array([xs[0], y, 2.0]), a, {"e1": 0.0}),
          ("plunge", np.array([xs[0], y, 0.0]), a, {"e1": 0.0})]
    mv += [("feed", np.array([x, y, 0.0]), a, {"e1": 0.0}) for x in xs[1:]]
    mv.append(("rapid", np.array([xs[-1], y, 15.0]), a, {"e1": 0.0}))
    return mv


def _solve(robot, backend, moves, wrist=None):
    """solve_e1_cl in one arm configuration (inside a wrist turn limit when given): the step's own report."""
    home = np.asarray(program.HOME["irb6700"], float)
    rep = {}
    cfg = posture.wrist_settings(wrist) if wrist else None
    guard = backend if isinstance(backend, SG.StockGuard) else None
    with posture.wrist_scope(robot, backend if guard is None else guard.inner, cfg) as (rw, bw):
        be = bw
        if guard is not None:                 # the stone guard over the wrist-limited view, as studio.program has it
            be = SG.StockGuard(bw, rw, guard.work, guard.F, guard.yaw0, guard.model, guard.stack, guard.clearance,
                               guard.caps_in)
            be.engage, be.engage_why = guard.engage, guard.engage_why       # the engagement rule as the guard has it
            if "engaged" in guard.__dict__:
                be.engaged = guard.engaged
        # no table offsets: this cell has no table axis, so the stone guard reads every pose at the table angle 0
        statue_ops.solve_e1_cl(rw, be, _work(), np.eye(4), moves, home, SPINS, np.zeros(len(moves)), 0.0,
                               posture=posture.settings({"table_deg": []}), report_out=rep)
    return rep


def _sums(rep):
    led = rep["left_out_causes"]
    assert led["total"] == rep["reach_dropped_points"]
    assert sum(led["causes"].values()) + int(led.get("not_classified", 0)) == led["total"]
    assert set(led["causes"]) <= set(causes.CAUSES)
    return led


@pytest.fixture(scope="module")
def robot():
    return program.load_robot("irb6700")


@needs_core
def test_nothing_left_out_gives_an_empty_ledger_that_sums(robot):
    rep = _solve(robot, planner.TesseractBackend(_Cell(robot)), _pass([0.0, 5.0, 10.0, 15.0]))
    assert _sums(rep) == {"total": 0, "causes": {}}


@needs_core
def test_out_of_reach_is_a_joint_limit(robot):
    rep = _solve(robot, planner.TesseractBackend(_Cell(robot)), _pass([0.0, 5.0, 10.0, 9000.0, 9005.0, 9010.0]))
    led = _sums(rep)
    assert led["total"] == 3 and led["causes"] == {"joint_limit": 3}


@needs_core
def test_a_turn_window_is_the_twist_and_an_axis_5_window_is_the_cap(robot):
    be = planner.TesseractBackend(_Cell(robot))
    mv = _pass([0.0, 5.0, 10.0, 15.0], y=150.0)        # off the robot's x axis: axis 6 follows joint 1, a few degrees
    led = _sums(_solve(robot, be, mv, {"axis4_deg": 2, "axis6_deg": 2}))
    assert led["total"] > 0 and set(led["causes"]) == {"wrist_twist"}
    led = _sums(_solve(robot, be, mv, {"axis5_deg": [-1.0, 1.0]}))
    assert led["total"] == 4 and led["causes"] == {"axis5_cap": 4}
    # the cable rule of the cell: a flat measured limit of 1 degree is a twist, never the cap
    rule = cell_limits.CableRule("flat", flat=1.0)
    led = _sums(_solve(robot, be, mv, {"cable_rule": rule}))
    assert led["total"] > 0 and set(led["causes"]) == {"wrist_twist"}


def _stone_guard(robot, backend, lo, hi, stack, caps=None, need=None, engage_free=True):
    st = SdfStock.from_box(lo, hi, 6.0)
    model = SG.StockModel(st.sdf, st.origin, st.cell, st.band)
    g = SG.StockGuard(backend, robot, _work(), np.eye(4), 0.0, model, stack, need or {"shank": 0.0, "arm": 0.0}, caps)
    g.caps_in = caps
    if engage_free:
        # these cases name the body and arm causes: the cutting part is taken as meeting no stone over its limit
        # (the engagement rule has its own tests, test_stone_engagement; with no limit set it refuses every cut,
        # as the first case below checks)
        g.engaged = lambda tips, axes: np.zeros(len(np.asarray(tips, float).reshape(-1, 3)), bool)
    return g


@needs_core
def test_a_tool_body_in_the_stone_is_named_by_its_class_and_is_not_cable(robot):
    be = planner.TesseractBackend(_Cell(robot))
    xs = [0.0, 5.0, 10.0, 15.0, 100.0, 105.0, 110.0, 115.0]
    # a stone block over the last four cuts, where the shank (40 to 80 mm above the tip) passes
    sg = _stone_guard(robot, be, [80.0, -40.0, 30.0], [140.0, 40.0, 90.0], [("shank", "shank", 5.0, 40.0, 80.0)])
    rep = _solve(robot, sg, _pass(xs))
    led = _sums(rep)
    assert led["causes"] == {"tool_body_stone_shank": 4}
    # with a wrist window that no solution passes the stone-stopped cuts are not counted as the cable's
    rep = _solve(robot, sg, _pass(xs), {"axis5_deg": [-1.0, 1.0]})
    led = _sums(rep)
    assert led["causes"] == {"tool_body_stone_shank": 4, "axis5_cap": 4}
    assert rep["wrist_out_of_reach_stone_stopped"] == 4 and rep["wrist_out_of_reach_samples"] == 4
    assert causes.cable_count(led) == 4
    # the same guard with no engagement limit for the tool (no job data; O69): every cut is refused, and the
    # engagement rule is the first cause of each
    sg0 = _stone_guard(robot, be, [80.0, -40.0, 30.0], [140.0, 40.0, 90.0], [("shank", "shank", 5.0, 40.0, 80.0)],
                       engage_free=False)
    rep = _solve(robot, sg0, _pass(xs))
    led = _sums(rep)
    assert led["causes"] == {"stone_engagement": len(xs)} and rep["engage_unset"]
    assert rep["engage_refused"] == rep["engage_checked"] == 4          # the four cuts the shank leaves clear


@needs_core
def test_an_arm_link_in_the_stone_and_a_contact_in_the_cell(robot):
    be = planner.TesseractBackend(_Cell(robot))
    xs = [0.0, 5.0, 10.0, 15.0, 100.0, 105.0, 110.0, 115.0]
    last = robot.active[-1].child
    # no tool body; the last link as a ball of 30 mm at the flange, a stone block at the last four cuts
    sg = _stone_guard(robot, be, [80.0, -40.0, -60.0], [140.0, 40.0, 60.0], [],
                      caps=[(last, np.zeros(3), np.zeros(3), 30.0)])
    led = _sums(_solve(robot, sg, _pass(xs)))
    assert led["causes"] == {"arm_stone": 4}
    # a cell in contact wherever the tool tip is beyond x = 60 mm of the part
    work = _work()
    hit = lambda q: float(robot.tcp(q)[0, 3]) > work[0, 3] + 0.06        # noqa: E731
    led = _sums(_solve(robot, planner.TesseractBackend(_Cell(robot, hit)), _pass(xs)))
    assert led["causes"] == {"cell_contact": 4}


def test_a_free_sample_is_a_link_and_a_table_angle_outside_its_window_is_the_table(robot):
    be = planner.TesseractBackend(_Cell(robot))
    mv = _pass([0.0, 5.0, 10.0])
    cut = [k for k, m in enumerate(mv) if m[0] in posture.CUT_KINDS]
    e = np.zeros(len(mv))
    got = causes.first_causes(robot, be, _work(), np.eye(4), 0.0, SPINS, mv, e, cut)
    assert [causes.CAUSES[c] for c in got] == ["link"] * 3
    e[cut[1]] = 50.0
    got = causes.first_causes(robot, be, _work(), np.eye(4), 0.0, SPINS, mv, e, cut, table_window=(-10.0, 10.0))
    assert [causes.CAUSES[c] for c in got] == ["link", "table_allowance", "link"]
    # a backend without a closed form: the causes are not known (never guessed)
    assert causes.first_causes(robot, SimpleNamespace(), _work(), np.eye(4), 0.0, SPINS, mv, e, cut) is None


def test_ledgers_add_and_the_roughing_record_takes_every_sample():
    a = causes.ledger([causes.CAUSES.index("joint_limit")] * 2 + [causes.CAUSES.index("axis5_cap")])
    b = causes.ledger([causes.CAUSES.index("axis5_cap")] * 4)
    t = causes.add(causes.add(None, a), b)
    assert t == {"total": 7, "causes": {"joint_limit": 2, "axis5_cap": 5}}
    assert causes.cable_count(t) == 5
    assert causes.as_rough_record(t) == {"total": 7, "causes": {"rough_record": 7}}
    assert causes.ledger([3, 4], refused_by_rough=True)["causes"] == {"rough_record": 2}
    t = causes.add(t, {"total": 3, "causes": {}, "not_classified": 3})
    assert t["total"] == 10 and t["not_classified"] == 3
    text = "\n".join(causes.lines(t))
    assert "left-out cut samples: 10" in text and "axis 5 cap: 5" in text and "cause not known" in text


def test_the_ledger_travels_with_the_result_file(tmp_path):
    from lithocam.studio import result
    st = program.Station(programs=[])
    prog = program.Program("P", [program.Step("movej", {})])
    seg = program.Segment(0, "x", np.zeros((2, 6)), np.zeros(2, bool), np.ones(2, bool), np.zeros((2, 3)))
    led = {"total": 5, "causes": {"axis5_cap": 2, "tool_body_stone_shank": 3}}
    ex = program.Expansion([seg], [], [], key="k", collisions=True, left_out_causes=led)
    back = result.load(result.save(tmp_path / "r.lcr.npz", st, prog, ex))
    assert back.header["left_out_causes"] == led and back.expansion.left_out_causes == led


@needs_core
def test_a_cut_the_tool_cannot_retract_from_is_left_out_too(robot):
    """split_unfollowed: after the last cut the arm follows, the retract along the tool axis is in contact for the
    cuts at 10 and 15 mm; they are left out too and the retract is made from the cut at 5 mm."""
    work = _work()

    def hit(q):
        t = robot.tcp(q)[:3, 3]
        return t[2] > work[2, 3] + 0.010 and work[0, 3] + 0.008 < t[0] < work[0, 3] + 0.017
    rep = _solve(robot, planner.TesseractBackend(_Cell(robot, hit)), _pass([0.0, 5.0, 10.0, 15.0, 9000.0, 9005.0]))
    led = _sums(rep)
    assert rep["reach_retract_back"] == 2
    assert led["causes"] == {"joint_limit": 2, "link": 2}
