# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam.linkplan: a refused link says why, typed (start invalid, goal invalid, timeout, iteration limit, other),
with the body pair and the depth when an end is in collision; other postures of an end are tried before it is
refused (plan_link `alternates`), and what was tried is recorded (2026-12-02, PLANNER_MATH.md section 5)."""
import math

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("tesseract_robotics", reason="tesseract-robotics not installed")
from lithocam import linkplan  # noqa: E402
from lithocam.robot import Cell  # noqa: E402
from lithocam.studio import planner, program  # noqa: E402

W = program.transform([0.8, 0.0, 0.0], [0, 0, 0])


def _setup():
    cell = Cell("ur10e")
    cell.set_wire_tool(False)
    cell.add_box_obstacle("fin", (0.5, 0.04, 0.35), (0.8, 0.0, 0.175))
    robot = program.load_robot("ur10e")
    robot.tcp_offset = np.eye(4)

    def q(p, seed=None):
        r, ok = program.solve_start(robot, program.down_pose(W, p), program.HOME["ur10e"] if seed is None else seed)
        assert ok
        return r
    qa = q([-50, -300, 80])
    qb = q([-50, 300, 80], qa)
    inside = q([-50, 0, 150], qa)
    scene = linkplan.LinkScene(work=W, floor_mm=-5.0, top_mm=350.0)
    return robot, planner.TesseractBackend(cell, wraps=False), qa, qb, inside, scene


def test_goal_in_collision_is_typed_with_its_pair_and_depth():
    robot, be, qa, qb, inside, scene = _setup()
    res = linkplan.plan_link(robot, be, qa, inside, scene)
    assert not res.ok and res.failure == linkplan.FAIL_GOAL
    c = res.contact
    assert c is not None and "fin" in (c["a"], c["b"]) and c["depth_mm"] > 0
    assert "fin" in res.reason and "mm inside" in res.reason
    row = res.typed()
    assert row["failure"] == "goal invalid" and row["contact"]["depth_mm"] == c["depth_mm"]


def test_start_in_collision_is_typed():
    robot, be, qa, qb, inside, scene = _setup()
    res = linkplan.plan_link(robot, be, inside, qb, scene)
    assert not res.ok and res.failure == linkplan.FAIL_START and res.contact and res.contact["depth_mm"] > 0


def test_no_path_is_typed_iteration_limit_or_other():
    robot, be, qa, qb, inside, scene = _setup()
    r1 = linkplan.plan_link(robot, be, qa, qb, scene, options=linkplan.LinkOptions(tiers=(1,)))
    assert not r1.ok and r1.failure == linkplan.FAIL_OTHER and r1.reason.startswith("other: ")
    assert r1.contact is None
    r3 = linkplan.plan_link(robot, be, qa, qb, scene,
                            options=linkplan.LinkOptions(tiers=(3,), tier3_budget="extends", rrt_max_extends=2))
    assert not r3.ok and r3.failure == linkplan.FAIL_ITERATIONS


def test_failure_of_reads_the_search_stop_rule():
    assert linkplan.failure_of([{"tier": 3, "t3": {"stop": "deadline"}}]) == linkplan.FAIL_TIMEOUT
    assert linkplan.failure_of([{"tier": 3, "t3": {"stop": "nodes"}}]) == linkplan.FAIL_ITERATIONS
    assert linkplan.failure_of([{"tier": 3, "t3": {"stop": "found", "stop_swept": "extends"}}]) == \
        linkplan.FAIL_ITERATIONS
    assert linkplan.failure_of([{"tier": 1}]) == linkplan.FAIL_OTHER


def test_other_postures_are_tried_before_an_end_is_refused():
    robot, be, qa, qb, inside, scene = _setup()
    seen = []

    def alts(end, q, e):
        seen.append(end)
        return [(inside, "still inside"), (qb, "clear")]
    res = linkplan.plan_link(robot, be, qa, inside, scene, alternates=alts)
    assert seen == ["goal"]                              # only the invalid end asks for alternates
    assert res.ok and res.used["goal"][0] == "clear"
    assert np.allclose(res.waypoints[-1], qb) and np.allclose(res.waypoints[0], qa)
    assert [t["ok"] for t in res.tried] == [False, True] and res.tried[0]["contact"]["depth_mm"] > 0

    res2 = linkplan.plan_link(robot, be, qa, inside, scene, alternates=lambda end, q, e: [(inside, "same")])
    assert not res2.ok and res2.failure == linkplan.FAIL_GOAL and len(res2.tried) == 1
    assert "1 other postures tried, none valid" in res2.reason
    assert res2.typed()["tried"][0]["label"] == "same"


def test_the_step_message_and_the_record_carry_the_typed_failure():
    from types import SimpleNamespace
    robot, be, qa, qb, inside, scene = _setup()
    res = linkplan.plan_link(robot, be, inside, qb, scene)
    lk = SimpleNamespace(refused=0, errors=[], t3=[])
    program._Links.refuse(lk, "step 6: move to home", res.reason, res)
    assert lk.refused == 1
    assert lk.errors[0].startswith("step 6: move to home: link refused (not posted): start invalid: the start "
                                   "configuration is in collision (")
    row = lk.t3[0]
    assert row["refusal"] and row["failure"] == "start invalid" and row["what"] == "step 6: move to home"
    assert row["contact"]["depth_mm"] > 0 and "fin" in (row["contact"]["a"], row["contact"]["b"])
    r1 = linkplan.plan_link(robot, be, qa, qb, scene, options=linkplan.LinkOptions(tiers=(1,)))
    program._Links.refuse(lk, "step 7: link 3 -> 9", r1.reason, r1)
    assert lk.errors[1].count("other: ") == 1                       # the type is not written twice


def test_contact_detail_reads_a_stone_guard_layer_first():
    """A guard layer (duck-typed StockGuard: tool bodies, cutting part, robot links against the stone) names the
    deepest of its pairs before the cell below it is asked."""
    class _Stone:
        table_axis = False
        stack = [("spindle", "spindle", 50.0, 100.0, 300.0)]
        cut_clearance = 2.0
        arm = object()

        def __init__(self, robot, inner):
            self.robot, self.inner = robot, inner

        def _angle_now(self):
            return 0.0

        def _part_poses_many(self, T, E):
            return np.zeros((len(T), 3)), np.tile([0.0, 0.0, 1.0], (len(T), 1))

        def gaps_at(self, tips, axes):
            return np.array([3.0]), np.array([8.0]), np.array([0])        # tool bodies clear

        def cutter_margins(self, tips, axes):
            return np.array([-0.5])                                      # 1.5 mm gap, 2 mm clearance

        def arm_gaps(self, Q, E):
            return np.array([-8.1]), np.array([1.9]), ["link_4"]           # 8.1 mm inside a 10 mm clearance
    robot, be, qa, qb, inside, scene = _setup()
    c = linkplan.contact_detail(_Stone(robot, be), qa)
    assert c["a"] == "link_4" and c["b"] == "stone" and math.isclose(c["depth_mm"], 8.1)
    assert math.isclose(c["clearance_mm"], 10.0) and c["source"] == "_Stone"
    assert "link_4 against stone: 8.1 mm inside the 10.0 mm clearance" in linkplan.contact_text(c)
    assert linkplan.contact_detail(be, qa) is None                        # the cell: nothing in contact at qa


def test_a_touch_tolerance_contact_does_not_read_as_a_negative_depth():
    """S4 2026-12-07 (relief_quickstart): a pair 0.2 mm apart with a 0 mm clearance is a contact by the touch tolerance
    (robot.TOUCH_TOL_MM); its text read "-0.2 mm inside the 0.0 mm clearance, gap 0.2 mm"."""
    from lithocam.robot import TOUCH_TOL_MM
    c = {"a": "B6 holder", "b": "stone", "depth_mm": -0.2, "gap_mm": 0.2, "clearance_mm": 0.0, "source": "x"}
    t = linkplan.contact_text(c)
    assert "inside" not in t and "-0.2" not in t, t
    assert t == (" (B6 holder against stone: gap 0.20 mm, not more than the 0.0 mm clearance plus the {:g} mm touch "
                 "tolerance: a contact)".format(TOUCH_TOL_MM))
    assert "0.5 mm inside the 2.0 mm clearance, gap 1.5 mm" in linkplan.contact_text(
        dict(c, depth_mm=0.5, gap_mm=1.5, clearance_mm=2.0))
