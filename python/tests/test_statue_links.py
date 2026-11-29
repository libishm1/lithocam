# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Links of the statue loop (2026-11-16): a spindle TCP inside the turntable disc never goes under the table top
(the 5 mm through-cut margin of a bed does not apply there; outside the disc and for a wire step it stands); tier 3
plans again with continuously checked edges when the tree's discretely checked path grazes an obstacle between its
samples."""
import numpy as np
import pytest

from lithocam.studio import program
from needs_core import needs_core  # noqa: E402

DISC = {"diameter": 0.8, "height": 0.04, "driven": "e1"}


def _station(turntable):
    s = program.Station(robot="ur10e")
    s.stock = {"xmin": 0.0, "xmax": 100.0, "ymin": 0.0, "ymax": 100.0, "zmin": 0.0, "zmax": 50.0}
    s.turntable = turntable
    return s


def test_under_the_table_top_inside_the_disc_only():
    """A spindle TCP under the top of a turntable disc (inside its radius) is refused with no through-cut margin;
    outside the disc (a side roughing pass) and on a bed the 5 mm margin stands."""
    bed, table = _station(None), _station(DISC)
    assert program.table_disc(bed) is None and program.table_disc(table) == (400.0, 0.0)
    P = np.array([[100.0, 0.0, -2.7], [500.0, 0.0, -2.7], [100.0, 0.0, 0.5]])
    assert program.under_table(table, P).tolist() == [True, False, False]
    assert not program.under_table(bed, P).any()


def test_links_below_the_table_top_are_an_error_on_a_turntable():
    """A non-cutting TCP 2.7 mm under the table top 100 mm from the axis: accepted on a bed (inside the 5 mm
    through-cut margin), an error over a turntable (the first fast loop posted such a link); 500 mm out, beside the
    0.8 m disc, it stays accepted."""
    W = np.eye(4)
    for x, tt, bad in ((0.1, None, False), (0.1, DISC, True), (0.5, DISC, False)):
        seg = program.Segment(0, "link", np.zeros((3, 6)), np.zeros(3, bool), np.ones(3, bool),
                              np.array([[x, 0.0, 0.02], [x, 0.0, -0.0027], [x, 0.0, 0.02]]))
        s = _station(tt)
        s.work_frame = lambda: W
        msg = program._links_below_stock(s, [seg])
        assert bool(msg) == bad, msg


def test_link_planner_scene_carries_the_disc():
    from lithocam import linkplan
    sc = linkplan.scene_from_station(_station(DISC))
    assert sc.table_disc == (400.0, 0.0) and sc.floor_mm == -program.BELOW_STOCK_MM
    assert linkplan.scene_from_station(_station(None)).table_disc is None


pytest.importorskip("tesseract_robotics", reason="tesseract-robotics not installed")


def test_tier3_plans_again_with_continuous_edges_when_the_tree_grazes():
    """A backend whose discrete check misses a thin fin (it reports every single pose free) while its continuous
    check sees it: the tree's straight path is refused by the verification, then the continuously checked tree
    goes round. Before 2026-11-16 the link was refused (all 70 refusals of the statue loop ended so)."""
    from lithocam import linkplan
    from lithocam.robot import Cell
    from lithocam.studio import planner
    W = program.transform([0.8, 0.0, 0.0], [0, 0, 0])
    cell = Cell("ur10e")
    cell.set_wire_tool(False)
    cell.add_box_obstacle("fin", (0.5, 0.004, 0.35), (0.8, 0.0, 0.175))      # 4 mm thin: between 2 deg samples

    class Blind(planner.TesseractBackend):
        def in_collision(self, q, e1=None):
            return False

    robot = program.load_robot("ur10e")
    robot.tcp_offset = np.eye(4)
    qa, ok = program.solve_start(robot, program.down_pose(W, [-50, -300, 80]), program.HOME["ur10e"])
    qb, ok2 = program.solve_start(robot, program.down_pose(W, [-50, 300, 80]), qa)
    assert ok and ok2
    scene = linkplan.LinkScene(work=W, floor_mm=-5.0, top_mm=350.0)
    be = Blind(cell, wraps=False)
    res = linkplan.plan_link(robot, be, qa, qb, scene, options=linkplan.LinkOptions(tiers=(3,), seed=0, budget_s=60))
    assert res.ok, res.reason
    assert res.engine == "rrtc swept"
    real = planner.TesseractBackend(cell, wraps=False)
    assert linkplan.verify_link(robot, real, res.samples, res.samples_e, scene)["ok"]


@needs_core
def test_cutter_guard_sees_the_ball_and_the_shank_the_cell_does_not_hold():
    """statue_ops.CutterGuard: a link pose with the ball in the part collides; the joint motion over a ridge
    between two clear poses collides (swept, sampled at 1 mm); the inner backend's answers stay in force."""
    from types import SimpleNamespace
    from lithocam import statue as S
    from lithocam.studio import statue_ops as O
    from test_statue import grid_block

    def top(X, Y):
        return np.where(np.abs(X - 30.0) < 3.0, 10.0, 0.0)
    V, F = grid_block(61, 61, (60.0, 60.0), 20.0, top)
    model = S.make_model(V, F, table_radius=0.0, field_cell=1.0, field_max=20.0)
    cut = S.Cutter("ball", 3.0, 3.0, 10.0, 3.0, 25.0)

    class Robot:                       # q[:3] is the tip in metres, the tool points down (axis +z)
        dof = 6

        def tcp_many(self, Q):
            T = np.tile(np.diag([1.0, -1.0, -1.0, 1.0]), (len(Q), 1, 1))
            T[:, :3, 3] = np.asarray(Q)[:, :3]
            return T

    inner = SimpleNamespace(checks_collision=True, table_axis=True, in_collision=lambda q, e=None: False,
                            in_collision_swept=lambda qa, qb, ea=None, eb=None: False, name="fake")
    g = O.CutterGuard(inner, Robot(), np.eye(4), np.eye(4), 0.0, model, cut)
    q = lambda x, y, z: np.array([x / 1000, y / 1000, z / 1000, 0, 0, 0])   # noqa: E731
    assert not g.in_collision(q(10, 30, 21), 0.0)              # the ball 1 mm above the flat top
    assert g.in_collision(q(10, 30, 18), 0.0)                  # 2 mm into it
    assert g.in_collision(q(30, 30, 25), 0.0)                  # the tip 5 mm into the 30 mm high ridge
    assert not g.extra_swept(q(10, 30, 25), q(20, 30, 25), 0.0, 0.0)
    assert g.extra_swept(q(10, 30, 25), q(50, 30, 25), 0.0, 0.0)          # over the ridge
    assert g.in_collision_swept(q(10, 30, 25), q(50, 30, 25), 0.0, 0.0)
    assert g.name == "fake" and g.table_axis and g.checks_collision     # the rest is the inner backend's


class _TipRobot:
    """q[:3] is the tip in metres, the tool points down (axis +z in the part); solve_pose reads the tip back."""
    dof = 6
    lower = np.full(6, -10.0)
    upper = np.full(6, 10.0)

    def tcp_many(self, Q):
        T = np.tile(np.diag([1.0, -1.0, -1.0, 1.0]), (len(Q), 1, 1))
        T[:, :3, 3] = np.asarray(Q)[:, :3]
        return T

    def tcp(self, q):
        return self.tcp_many([q])[0]

    def solve_pose(self, T, q0):
        return np.r_[np.asarray(T)[:3, 3], np.zeros(3)], True


def _fake_inner(hit=lambda q: False):
    from types import SimpleNamespace
    return SimpleNamespace(checks_collision=True, table_axis=True, in_collision=lambda q, e=None: bool(hit(q)),
                           in_collision_swept=lambda qa, qb, ea=None, eb=None: bool(hit(qa) or hit(qb)),
                           name="fake")


def _q(x, y, z):
    return np.array([x / 1000, y / 1000, z / 1000, 0, 0, 0])


@needs_core
def test_cutter_guard_cutting_part_exact_and_rigid_bodies_left_to_the_cell():
    """With the cell holding the cutter's rigid bodies (body=False) the guard checks the ball and the flutes exactly
    and leaves the shank to the cell; without them (body=True, the earlier behaviour) it checks the shank on the
    field. link_guard chooses the mode from backend.holds_cutter_body()."""
    from lithocam import statue as S
    from lithocam.studio import statue_ops as O
    from test_statue import grid_block

    def top(X, Y):
        return np.where(np.abs(X - 30.0) < 3.0, 25.0, 0.0)      # a 45 mm high ridge between x 27 and 33
    V, F = grid_block(61, 61, (60.0, 60.0), 20.0, top)
    model = S.make_model(V, F, table_radius=0.0, field_cell=1.0, field_max=20.0)
    shank = S.Cutter("ball", 3.0, 3.0, 10.0, 5.0, 25.0)         # ball and flutes r 3, shank r 5 from 10 mm up
    wide = S.Cutter("ball", 3.0, 5.0, 10.0, 5.0, 25.0)          # flutes r 5 above a 3 mm ball
    tip = _q(23, 30, 21)          # ball centre 4 mm from the ridge face: the ball and r 3 flutes clear by 1 mm
    cell = O.CutterGuard(_fake_inner(), _TipRobot(), np.eye(4), np.eye(4), 0.0, model, shank, body=False)
    field = O.CutterGuard(_fake_inner(), _TipRobot(), np.eye(4), np.eye(4), 0.0, model, shank, body=True)
    assert not cell.in_collision(tip, 0.0)                     # the shank in the ridge is the cell's to see
    assert field.in_collision(tip, 0.0)                        # without cutter bodies in the cell: seen here
    flutes = O.CutterGuard(_fake_inner(), _TipRobot(), np.eye(4), np.eye(4), 0.0, model, wide, body=False)
    pen = flutes.cutting_pen(*flutes._part_poses([tip], [0.0]))
    assert 0.6 < pen[0] < 1.0 and flutes.in_collision(tip, 0.0)      # the ridge face leans 1 mm over its height
    assert cell.cutting_pen(*cell._part_poses([_q(10, 30, 18)], [0.0]))[0] == pytest.approx(2.0, abs=0.05)   # tip 2 mm in
    assert np.isneginf(cell.cutting_pen(*cell._part_poses([_q(10, 30, 60)], [0.0]))[0])    # far: not queried
    # property: the field prefilter never hides a contact; with it, every pose gets the exact answer of querying
    # every sphere (random tips around the ridge, random tilts)
    rng = np.random.default_rng(7)
    tips = np.c_[rng.uniform(5, 55, 400), rng.uniform(5, 55, 400), rng.uniform(15, 60, 400)]
    axes = rng.normal(size=(400, 3)) * [0.4, 0.4, 0.0] + [0.0, 0.0, 1.0]
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    got = flutes.cutting_pen(tips, axes)
    t = np.linspace(wide.r, wide.flute, int(np.ceil((wide.flute - wide.r) / O.CutterGuard.CUTTING_STEP_MM)) + 1)
    rad = np.array([wide.r] + [max(wide.radius_at(x), wide.r) for x in t[1:]])
    d, *_ = model.query.closest((tips[:, None, :] + axes[:, None, :] * t[None, :, None]).reshape(-1, 3),
                                float(rad.max()) + 1.0)
    want = np.where(np.isfinite(d.reshape(400, len(t))), rad[None, :] - d.reshape(400, len(t)), -np.inf).max(axis=1)
    assert ((got > 0) == (want > 0)).all() and np.allclose(got[want > -1.0], want[want > -1.0])
    assert (want > 0).sum() > 20                                # the sample reaches the part
    # link_guard: the mode follows the cell
    O._LAST_STEP["guard"] = {"model": "m", "mesh": "x", "args": [], "cutter": O._cutter_data(shank)}
    O._CACHE["m"] = model
    try:
        holds = _fake_inner()
        holds.holds_cutter_body = lambda: True
        assert O.link_guard(holds, _TipRobot(), np.eye(4), np.eye(4), 0.0).body is False
        assert O.link_guard(_fake_inner(), _TipRobot(), np.eye(4), np.eye(4), 0.0).body is True
    finally:
        O._LAST_STEP.pop("guard", None)
        O._CACHE.pop("m", None)


@needs_core
def test_link_ends_solved_again_or_lifted_before_the_link_is_planned():
    """statue_ops.fix_link_ends: a retract end whose joints were only held (not reached) is solved again from its
    cut; an entry end with the ball in the part is put back above the cut; a retract end whose cutter meets the
    cell is lifted along the axis; the span between changed ends is planned again (its samples marked); a clear
    end is left as it is; an end that nothing frees is counted, unchanged."""
    from lithocam import statue as S
    from lithocam.studio import statue_ops as O
    from test_statue import grid_block

    V, F = grid_block(61, 61, (60.0, 60.0), 20.0, lambda X, Y: np.zeros_like(X))
    model = S.make_model(V, F, table_radius=0.0, field_cell=1.0, field_max=20.0)
    cut = S.Cutter("ball", 3.0, 3.0, 10.0, 3.0, 25.0)
    a = np.array([0.0, 0.0, 1.0])
    mv = lambda k, x, z: (k, np.array([x, 30.0, z]), a, {"e1": 0.0})      # noqa: E731
    moves = [mv("feed", 8, 20), mv("feed", 10, 20), mv("rapid", 10, 25), mv("rapid", 30, 40), mv("rapid", 50, 22),
             mv("plunge", 50, 20), mv("feed", 52, 20)]
    qs = [_q(8, 30, 20), _q(10, 30, 20), _q(10, 30, 20), _q(30, 30, 40), _q(50, 30, 18), _q(50, 30, 20),
          _q(52, 30, 20)]
    oks = [True, True, False, True, True, True, True]          # the retract end held at the cut's joints
    g = O.CutterGuard(_fake_inner(), _TipRobot(), np.eye(4), np.eye(4), 0.0, model, cut, body=False)
    spins = [0.0] * len(moves)
    changed, rep, _ = O.fix_link_ends(_TipRobot(), g, np.eye(4), np.eye(4), 0.0, moves, qs, oks, spins,
                                   np.zeros(len(moves)), np.radians(10.0))
    assert changed == [2, 4] and rep["ends_held"] == 1 and rep["ends_contact"] == 1 and rep["ends_fixed"] == 2
    assert np.allclose(qs[2], _q(10, 30, 25)) and np.allclose(qs[4], _q(50, 30, 22))
    assert oks[2] and not oks[3] and not oks[4]                # the span is planned again between the new ends
    # a cell that refuses the retract below 40 mm: the end is lifted along the axis until the cell is free
    oks2 = [True, True, True, True, True, True, True]
    qs2 = [_q(8, 30, 20), _q(10, 30, 20), _q(10, 30, 25), _q(30, 30, 40), _q(50, 30, 22), _q(50, 30, 20),
           _q(52, 30, 20)]
    m2 = list(moves)
    m2[4] = mv("rapid", 50, 22)
    tall = O.CutterGuard(_fake_inner(lambda q: abs(q[0] - 0.010) < 1e-9 and 0.0201 < q[2] < 0.0395), _TipRobot(),
                         np.eye(4), np.eye(4), 0.0, model, cut, body=False)
    changed, rep, _ = O.fix_link_ends(_TipRobot(), tall, np.eye(4), np.eye(4), 0.0, m2, qs2, oks2, [0.0] * 7,
                                   np.zeros(7), np.radians(10.0))
    assert changed == [2] and rep["ends_contact"] == 1 and qs2[2][2] >= 0.0395 and m2[2][1][2] >= 39.5
    # nothing frees it: counted, left unchanged
    stuck = O.CutterGuard(_fake_inner(lambda q: abs(q[0] - 0.010) < 1e-9 and q[2] > 0.0201), _TipRobot(),
                          np.eye(4), np.eye(4), 0.0, model, cut, body=False)
    qs3 = [np.array(x) for x in qs2]
    changed, rep, _ = O.fix_link_ends(_TipRobot(), stuck, np.eye(4), np.eye(4), 0.0, list(m2), qs3, [True] * 7,
                                   [0.0] * 7, np.zeros(7), np.radians(10.0))
    assert changed == [] and rep["ends_unfixed"] == 1 and np.allclose(qs3[2], qs2[2])


@needs_core
def test_flute_contacts_split_the_pass():
    """statue.split_flute_contacts: a pass along the floor beside a ridge whose middle points tilt their axis toward
    the ridge (the ball on the floor, the flutes in the ridge) loses those points and splits in two; a pass clear of
    it is kept as it is; a V tool is not checked (it cuts with its flank)."""
    from lithocam import statue as S
    from test_statue import grid_block

    def top(X, Y):
        return np.where(np.abs(X - 30.0) < 3.0, 25.0, 0.0)
    V, F = grid_block(61, 61, (60.0, 60.0), 20.0, top)
    model = S.make_model(V, F, table_radius=0.0, field_cell=1.0, field_max=20.0)
    cut = S.Cutter("ball", 3.0, 3.0, 10.0, 3.0, 25.0)
    ys = np.arange(10.0, 52.0, 2.0)
    tilt = (ys >= 25) & (ys <= 35)
    A = np.where(tilt[:, None], [np.sin(np.radians(30)), 0.0, np.cos(np.radians(30))], [0.0, 0.0, 1.0])
    C = np.c_[np.full(len(ys), 22.0), ys, np.full(len(ys), 23.0)]           # ball centres 3 mm above the floor
    p = S.Pass(C - 3.0 * A, A, C, "x")
    assert S.flute_pen(model, cut, p.tips[~tilt], p.axes[~tilt]).max() < 0      # vertical: the flutes clear
    out, rep = S.split_flute_contacts(model, cut, [p], 0.05)
    assert rep["flute_points_dropped"] == int(tilt.sum()) and len(out) == 2
    assert sum(len(q.tips) for q in out) == int((~tilt).sum()) and rep["flute_pen_max_mm"] > 1.0
    clear = S.Pass(p.tips[~tilt], p.axes[~tilt], p.centres[~tilt], "x")
    out2, rep2 = S.split_flute_contacts(model, cut, [clear], 0.05)
    assert out2[0] is clear and rep2["flute_points_dropped"] == 0
    v = S.Cutter("cone", 0.2, 3.0, 10.0, 3.0, 25.0, half_angle=np.radians(30))
    out3, rep3 = S.split_flute_contacts(model, v, [p], 0.05)
    assert out3[0] is p and rep3["flute_points_checked"] == 0
