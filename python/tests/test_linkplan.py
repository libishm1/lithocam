# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam.linkplan: tiered link planning between cuts, every accepted link verified.

Synthetic cells (UR10e in Tesseract, the wire bow's collision geometry off, the TCP at tool0):
  a fin between two down-pointing poses (the direct joint move sweeps through it; the pattern lifts over it;
  RRT-Connect goes around or over it), a tall part (the default 50 mm clearance over a low stock top is not enough;
  the safe height follows the part), a table index on a fixed table (the held configuration must clear the turning
  part), a table driven as E1 (the angle turns with the link). Every accepted link is checked again independently
  (verify_link), no sample goes under the stock bottom, planning time is recorded, a seed gives the same plan."""
import math

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("tesseract_robotics", reason="tesseract-robotics not installed")
from lithocam import linkplan  # noqa: E402
from lithocam.robot import Cell  # noqa: E402
from lithocam.studio import planner, program  # noqa: E402

W = program.transform([0.8, 0.0, 0.0], [0, 0, 0])      # work frame: 0.8 m in front of the UR10e base


def _robot():
    r = program.load_robot("ur10e")
    r.tcp_offset = np.eye(4)
    return r


def _cell():
    c = Cell("ur10e")
    c.set_wire_tool(False)
    return c


def _q(robot, p_mm, seed=None):
    q, ok = program.solve_start(robot, program.down_pose(W, p_mm), program.HOME["ur10e"] if seed is None else seed)
    assert ok
    return q


def _fin():
    """A fin 350 mm high across the work frame's y = 0 plane, between two down poses at y = -300 and +300 mm."""
    cell = _cell()
    cell.add_box_obstacle("fin", (0.5, 0.04, 0.35), (0.8, 0.0, 0.175))
    robot = _robot()
    qa = _q(robot, [-50, -300, 80])
    qb = _q(robot, [-50, 300, 80], qa)
    scene = linkplan.LinkScene(work=W, floor_mm=-5.0, top_mm=350.0)
    return robot, planner.TesseractBackend(cell, wraps=False), qa, qb, scene


def _independent_check(robot, be, res, scene):
    """The accepted link's samples checked again with a fresh checker: limits, guard, continuous collision."""
    out = linkplan.verify_link(robot, be, res.samples, res.samples_e, scene)
    assert out["ok"], out
    z = linkplan._Checker(robot, be, scene, linkplan.LinkOptions()).z_mm(res.samples)
    if scene.floor_mm is not None:
        assert z.min() >= scene.floor_mm - 1e-9                       # never under the stock bottom / table
    assert np.allclose(res.samples[0], res.waypoints[0]) and np.allclose(res.samples[-1], res.waypoints[-1])
    assert res.plan_s > 0 and all(a["seconds"] >= 0 for a in res.attempts)
    assert res.motion_s > 0 and len(res.times) == len(res.waypoints)


def test_direct_link_through_a_fin_is_refused_and_the_pattern_lifts_over_it():
    robot, be, qa, qb, scene = _fin()
    res = linkplan.plan_link(robot, be, qa, qb, scene)
    assert res.ok and res.tier == 2 and res.engine == "pattern"
    assert not res.attempts[0]["ok"] and "contact" in res.attempts[0]["reason"]
    # the across runs at the safe height: top 350 + clearance 50 mm in the work frame
    z = linkplan._Checker(robot, be, scene, linkplan.LinkOptions()).z_mm(res.waypoints)
    assert z.max() == pytest.approx(400.0, abs=1e-6)
    assert res.kinds[0] == "start" and set(res.kinds[1:]) <= {"movel", "movej"}
    _independent_check(robot, be, res, scene)
    recs = res.records(robot, 100.0)
    assert len(recs) == len(res.waypoints) - 1 and np.allclose(recs[-1].data["q"], qb)


@pytest.mark.parametrize("seed", [0, 1, 7])
def test_rrt_connect_finds_a_verified_way_around_when_tier_2_is_off(seed):
    robot, be, qa, qb, scene = _fin()
    res = linkplan.plan_link(robot, be, qa, qb, scene, options=linkplan.LinkOptions(tiers=(1, 3), seed=seed))
    assert res.ok and res.tier == 3 and res.engine == "rrtc"
    assert all(k == "movej" for k in res.kinds[1:])
    _independent_check(robot, be, res, scene)


def test_rrt_connect_is_deterministic_with_a_seed():
    robot, be, qa, qb, scene = _fin()
    opt = linkplan.LinkOptions(tiers=(3,), seed=11)
    a = linkplan.plan_link(robot, be, qa, qb, scene, options=opt)
    b = linkplan.plan_link(robot, be, qa, qb, scene, options=opt)
    assert a.ok and b.ok
    assert a.waypoints.shape == b.waypoints.shape and np.array_equal(a.waypoints, b.waypoints)


def test_tall_part_raises_the_safe_height():
    """A 600 mm part between the poses on a 40 mm stock: the pattern goes over the part, not over the stock."""
    cell = _cell()
    cell.add_box_obstacle("statue", (0.12, 0.12, 0.6), (0.8, 0.0, 0.3))
    robot = _robot()
    qa = _q(robot, [0, -250, 60])
    qb = _q(robot, [0, 250, 60], qa)
    be = planner.TesseractBackend(cell, wraps=False)
    st = program.Station(robot="ur10e", work_xyz=[0.8, 0.0, 0.0])
    st.stock = {"xmin": -300, "xmax": 300, "ymin": -300, "ymax": 300, "zmin": 0, "zmax": 40}
    part = np.array([[[-60, -60, 0], [60, -60, 0], [0, 60, 600]]], dtype=float)     # one triangle up to 600 mm
    low = linkplan.scene_from_station(st)
    assert low.top_mm == 40.0 and low.floor_mm == -program.BELOW_STOCK_MM
    r_low = linkplan.plan_link(robot, be, qa, qb, low, options=linkplan.LinkOptions(tiers=(1, 2)))
    assert not r_low.ok and "pattern" in r_low.reason                 # over the stock only: through the part
    with pytest.raises(ValueError):
        r_low.records(robot)                                          # a refused link is never posted
    res = linkplan.plan_link(robot, be, qa, qb, st, part=(part, None), options=linkplan.LinkOptions(tiers=(1, 2)))
    assert res.ok and res.tier == 2
    scene = linkplan.scene_from_station(st, part=(part, None))
    assert scene.top_mm == 600.0
    _independent_check(robot, be, res, scene)


class _TableBackend(planner.TesseractBackend):
    """A fixed (operator-turned) table: the part is a box off the table axis, turned by place_part."""

    def __init__(self, cell, offset):
        super().__init__(cell, wraps=False)
        self.offset = np.asarray(offset, float)
        self.placed = []

    def place_part(self, work, yaw):
        from tesseract_robotics.tesseract_environment import ChangeJointOriginCommand
        from lithocam.robot import _iso
        T = np.asarray(work, float) @ planner.rot_z4(yaw)
        T[:3, 3] += T[:3, :3] @ self.offset
        self.cell.env.applyCommand(ChangeJointOriginCommand("part_joint", _iso(T)))
        self.cell._mgr = None
        self.placed.append(float(yaw))


def test_table_index_on_a_fixed_table_holds_clear_of_the_turning_part():
    """The tool waits beside a part block standing off the table axis; turning the table 90 deg swings the block
    into the tool. Tier 1 (hold at the start) is refused, tier 2 lifts above the part before the index."""
    cell = _cell()
    cell.add_box_obstacle("part", (0.12, 0.30, 0.25), (0.0, 0.0, 0.0))
    robot = _robot()
    be = _TableBackend(cell, [0.2, 0.0, 0.125])       # block centre 200 mm off the axis (far side), 250 mm high
    qa = _q(robot, [-20, -200, 100])                 # where the block will be after the turn
    qb = _q(robot, [0, -200, 300], qa)               # above the block after the turn
    scene = linkplan.LinkScene(work=W, floor_mm=-5.0, top_mm=250.0, e_start=0.0, e_goal=math.radians(-90))
    chk = linkplan._Checker(robot, be, scene, linkplan.LinkOptions())
    assert chk.free(qa, 0.0) and not chk.free(qa, math.radians(-90))     # the turn would hit the waiting tool
    res = linkplan.plan_link(robot, be, qa, qb, scene)
    assert res.ok and res.tier == 2, res.reason
    assert "table index" in res.attempts[0]["reason"]
    assert res.index_at is not None and 0 < res.index_at < len(res.waypoints) - 1
    assert res.e1 is None                            # a fixed table posts no angle per move
    held = res.waypoints[res.index_at]
    for e in np.linspace(0.0, math.radians(-90), 19):
        assert chk.free(held, e)
    # the motion after the index is checked with the part at the goal angle
    after = res.samples_e[-1]
    assert after == pytest.approx(math.radians(-90))
    assert be.placed[-1] == pytest.approx(math.radians(-90))           # the backend is left at the goal angle


def test_table_driven_as_e1_turns_during_the_link_and_only_then():
    cell = _cell()
    link = cell.add_rotary_table("turntable_e1", tuple(W[:3, 3]), -2 * math.pi, 2 * math.pi, 1.0, disc=(0.6, 0.04))
    cell.add_box_obstacle("part", (0.1, 0.1, 0.2), (0.0, 0.15, 0.1), parent=link)
    cell.allow_collision("part", link, "stands on the table")
    be = planner.TesseractBackend(cell, wraps=False)
    be.table_axis = True
    robot = _robot()
    qa = _q(robot, [-150, -250, 300])
    qb = _q(robot, [-150, 250, 300], qa)
    e0, e1 = 0.0, math.radians(60)
    driven = linkplan.LinkScene(work=W, floor_mm=-5.0, top_mm=200.0, e_start=e0, e_goal=e1, e1_driven=True)
    res = linkplan.plan_link(robot, be, qa, qb, driven)
    assert res.ok, res.reason
    assert res.e1 is not None and res.e1[0] == pytest.approx(e0) and res.e1[-1] == pytest.approx(e1)
    assert np.all(np.abs(np.diff(res.samples_e)) <= math.radians(2) + 1e-9)
    assert all("e1" in r.data for r in res.records(robot))
    _independent_check(robot, be, res, driven)
    fixed = linkplan.LinkScene(work=W, floor_mm=-5.0, top_mm=200.0, e_start=e0, e_goal=e0)
    r2 = linkplan.plan_link(robot, be, qa, qb, fixed)
    assert r2.ok and np.all(r2.samples_e == e0) and r2.e1 is None


def test_rrt_connect_plans_the_table_as_a_seventh_coordinate():
    cell = _cell()
    link = cell.add_rotary_table("turntable_e1", tuple(W[:3, 3]), -2 * math.pi, 2 * math.pi, 1.0, disc=(0.6, 0.04))
    cell.add_box_obstacle("fin", (0.5, 0.04, 0.35), (0.0, 0.0, 0.175), parent=link)
    cell.allow_collision("fin", link, "stands on the table")
    be = planner.TesseractBackend(cell, wraps=False)
    be.table_axis = True
    robot = _robot()
    qa = _q(robot, [-50, -300, 80])
    qb = _q(robot, [-50, 300, 80], qa)
    scene = linkplan.LinkScene(work=W, floor_mm=-5.0, top_mm=350.0, e_start=0.0, e_goal=math.radians(20),
                               e1_driven=True, e1_limits=(-math.pi, math.pi))
    res = linkplan.plan_link(robot, be, qa, qb, scene, options=linkplan.LinkOptions(tiers=(1, 3), seed=3))
    assert res.ok and res.tier == 3 and res.engine == "rrtc", res.reason
    assert np.all(np.abs(np.diff(res.samples_e)) <= math.radians(2) + 1e-9)
    assert res.samples_e[0] == pytest.approx(0.0) and res.samples_e[-1] == pytest.approx(math.radians(20))
    _independent_check(robot, be, res, scene)


def test_arm_only_continuous_check_agrees_with_the_cell():
    """With the table standing still, linkplan casts only the arm's links; the cell casts the table and the part
    too. Both must give the same answer (contacts included)."""
    cell = _cell()
    link = cell.add_rotary_table("turntable_e1", tuple(W[:3, 3]), -2 * math.pi, 2 * math.pi, 1.0, disc=(0.6, 0.04))
    cell.add_box_obstacle("fin", (0.5, 0.04, 0.35), (0.0, 0.0, 0.175), parent=link)
    cell.allow_collision("fin", link, "stands on the table")
    be = planner.TesseractBackend(cell, wraps=False)
    be.table_axis = True
    robot = _robot()
    qa = _q(robot, [-50, -300, 80])
    qb = _q(robot, [-50, 300, 80], qa)
    scene = linkplan.LinkScene(work=W, floor_mm=None, top_mm=350.0, e1_driven=True)
    chk = linkplan._Checker(robot, be, scene, linkplan.LinkOptions())
    Q, _ = chk.densify([qa, qb], [0.0, 0.0])
    rng = np.random.default_rng(5)
    hits = 0
    for k in range(1, len(Q)):
        e = float(rng.uniform(-0.5, 0.5))
        fast = chk._arm_swept(Q[k - 1], Q[k], e)
        assert fast is not None
        assert fast == cell.in_collision_swept(Q[k - 1], Q[k], ext_a=[e], ext_b=[e])
        hits += fast
    assert hits > 0                                    # the comparison covered contacts, not only free motion


def test_failures_are_reported_never_accepted():
    robot, be, qa, qb, scene = _fin()
    inside = _q(robot, [-50, 0, 150], qa)                       # tool0 inside the fin
    res = linkplan.plan_link(robot, be, qa, inside, scene)
    assert not res.ok and res.tier == 0 and "collision" in res.reason
    low = linkplan.LinkScene(work=W, floor_mm=200.0, top_mm=350.0)      # a floor above the start: refused
    r2 = linkplan.plan_link(robot, be, qa, qb, low)
    assert not r2.ok and "under the stock bottom" in r2.reason
    r3 = linkplan.plan_link(robot, be, qa, qb, scene, options=linkplan.LinkOptions(tiers=(1,)))
    assert not r3.ok and r3.attempts and "tier 1" in r3.reason


def test_guard_without_a_collision_backend():
    """No collision backend: the guard and the limits still refuse a link under the stock."""
    robot = _robot()
    qa = _q(robot, [-50, -300, 20])
    qb = _q(robot, [-50, 300, 20], qa)
    scene = linkplan.LinkScene(work=W, floor_mm=-5.0, top_mm=50.0)
    res = linkplan.plan_link(robot, None, qa, qb, scene)
    assert res.ok and res.checks["collision_checked"] is False
    z = linkplan._Checker(robot, None, scene, linkplan.LinkOptions()).z_mm(res.samples)
    assert z.min() >= -5.0


def test_goal_as_a_pose_and_a_straight_line_first():
    robot = _robot()
    cell = _cell()
    be = planner.TesseractBackend(cell, wraps=False)
    qa = _q(robot, [-100, -100, 100])
    goal = program.down_pose(W, [100, 100, 100])
    scene = linkplan.LinkScene(work=W, floor_mm=-5.0, top_mm=60.0)
    res = linkplan.plan_link(robot, be, qa, goal, scene, options=linkplan.LinkOptions(linear=True))
    assert res.ok and res.tier == 1 and res.engine == "linear" and res.kinds == ["start", "movel"]
    assert np.allclose(robot.tcp(res.waypoints[-1]), goal, atol=1e-6)
    tcp = np.array([robot.tcp(q)[:3, 3] for q in res.samples])
    a, b = tcp[0], tcp[-1]
    d = np.linalg.norm(np.cross(tcp - a, b - a), axis=1) / np.linalg.norm(b - a)
    assert d.max() < 1e-6                                       # the samples lie on the straight line
    _independent_check(robot, be, res, scene)


@pytest.mark.skipif(not linkplan.ompl_available(), reason="the tesseract-robotics wheel has no OMPL planner")
def test_ompl_engine_result_is_verified_like_the_others():
    # The wheel's OMPL takes no seed (see the linkplan module text), so a run can return a path that the
    # verification refuses (seen 2026-11-28: samples under the stock bottom). Such a refusal is the verification
    # at work. Up to five runs: every failed run must be a refusal by the verification, and one run must pass
    # the independent check.
    robot, be, qa, qb, scene = _fin()
    for _ in range(5):
        res = linkplan.plan_link(robot, be, qa, qb, scene,
                                 options=linkplan.LinkOptions(tiers=(1, 3), engine="ompl"))
        if res.ok:
            break
        assert "refused by the verification" in res.reason, res.reason
    assert res.ok and res.tier == 3 and res.engine in ("ompl", "ompl+trajopt"), res.reason
    _independent_check(robot, be, res, scene)


def test_timing_follows_the_timelaw():
    from lithocam import timelaw
    robot, be, qa, qb, scene = _fin()
    scene.vmax = linkplan.urdf_velocity_limits("ur10e")
    assert scene.vmax is not None and len(scene.vmax) == 6
    res = linkplan.plan_link(robot, be, qa, qb, scene, options=linkplan.LinkOptions(tiers=(1, 3), seed=2))
    assert res.ok
    v, a = scene.vmax, scene.vmax / linkplan.ACC_TIME_S
    want = timelaw.path_times(res.waypoints, v, a)[-1]
    assert res.motion_s == pytest.approx(want, rel=1e-9)
    q = linkplan.plan_link(robot, be, qa, qb, scene,
                           options=linkplan.LinkOptions(tiers=(1, 3), seed=2, law="quintic"))
    assert q.motion_s > res.motion_s                       # the quintic is slower at the same limits
