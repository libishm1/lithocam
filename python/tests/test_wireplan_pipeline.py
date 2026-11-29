# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The wire pipeline (lithocam.wireplan.pipeline) end to end on a box part with a toy cell: groups, order, leads,
table angle, roll and slide, swept frame verdicts, a JSON plan and a text summary."""
import json
import math

import pytest

np = pytest.importorskip("numpy")

from lithocam import offcut  # noqa: E402
from lithocam.wireplan.groups import GroupRules, adjacency_from_json  # noqa: E402
from lithocam.wireplan.leads import LeadRules  # noqa: E402
from lithocam.wireplan.order import OrderRules  # noqa: E402
from lithocam.wireplan._common import cylinder_sdf  # noqa: E402
from lithocam.wireplan.pipeline import CellData, ChordRules, Params, run  # noqa: E402
from lithocam.wireplan.reach import Bow, ReachRules  # noqa: E402
from lithocam.wireplan.sweep import SweepRules  # noqa: E402
from lithocam.wireplan.table import ComfortPose, TableAxis  # noqa: E402
from wireplan_shapes import prism  # noqa: E402


def _rotvec(R):
    a = math.acos(min(1.0, max(-1.0, (np.trace(R) - 1) / 2)))
    if a < 1e-9:
        return np.zeros(3)
    return a / (2 * math.sin(a)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def _box(lo, hi):
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)


def _toy_cell(reach_m):
    def ik(T, seed=None):
        return [] if np.linalg.norm(T[:3, 3]) > reach_m else [np.r_[T[:3, 3], _rotvec(T[:3, :3])]]
    work = np.eye(4)
    work[:3, 3] = [0.8, 0.0, 0.2]
    bodies = {"beam": _box([-0.3, -0.02, 0.0], [0.3, 0.02, 0.04]),
              "arm_a": _box([-0.32, -0.02, 0.0], [-0.28, 0.02, 0.25]),
              "arm_b": _box([0.28, -0.02, 0.0], [0.32, 0.02, 0.25])}
    return CellData(ik=ik, in_collision=None, work=work, units=1e-3,
                    bow=Bow(span=(-0.28, 0.28), depth=0.26, end_margins=(0.01, 0.01), wire_radius=0.0035),
                    bodies=bodies, wrist=(3, 4, 5), table_axis=TableAxis((0, 0, 0), (0, 0, 1)),
                    comfort_poses=[ComfortPose("vertical wire, from the side", (0, 0, 1), (-1, 0, 0)),
                                   ComfortPose("horizontal wire, from above", (0, 1, 0), (0, 0, 1))],
                    table_candidates_deg=list(range(-180, 180, 30)), table_window_deg=30.0, table_top=0.0,
                    fixture_sdf=cylinder_sdf([0, 0, -200.0], [0, 0, 1], 20.0, 200.0), fixture_frame="table",   # a post
                    name="toy")


PARAMS = Params(GroupRules(1.0, 0.05, 0.0),
                OrderRules(cell=10.0, wire_radius=3.5, remove_freed=True, require_stable=False, max_trials=30,
                           parallel_tol_deg=1.0),
                ReachRules(rolls_deg=[-30.0, 0.0, 30.0], slide_step=0.05, max_roll_step_deg=30.0,
                           max_slide_step=0.05, max_joint_step=0.6),
                LeadRules(clearance=20.0, step=5.0, tol=0.5),
                SweepRules(max_step=20.0, clearance=5.0, grid_step=10.0, min_grid_step=1.25),
                ChordRules(sag_tol=1.0, step=1.0))
STOCK = {"xmin": -100, "xmax": 100, "ymin": -100, "ymax": 100, "zmin": 0, "zmax": 300}
SUPPORT = offcut.Support(table_z=0.0, clamp=([-20, -20, 0], [20, 20, 10]))


def test_pipeline_on_a_box_part():
    rep, adj = prism(4, radius=70.0, height=200.0, z0=50.0)
    plan = run(rep, adjacency_from_json(adj), STOCK, SUPPORT, _toy_cell(1.3), PARAMS)
    assert plan.order.refusal is None and plan.order.order == [1, 0, 2] and plan.order.release == 2
    assert set(plan.plans) == {0, 1, 2}
    for gid, p in plan.plans.items():
        assert p.table_deg is not None and p.comfort_pose is not None
        assert p.leads["lead_in"] is not None and p.reach.counts()["chosen"] == len(p.rulings)
        assert p.rulings[0]["kind"] == "lead_in" and p.rulings[-1]["kind"] == "lead_out"
        assert p.sweep is not None
        assert all(r["roll_deg"] is not None and r["slide"] is not None for r in p.rulings)
    assert plan.plans[0].leads["closed"]
    assert plan.plans[0].sweep["clear"] and plan.plans[1].sweep["clear"]   # the profile loop and the top
    # the post under the stock meets the frame of the bottom (release) cut
    assert "frame_hits_fixture" in [r.code for r in plan.plans[2].refusals]
    # the plan as a whole is refused: the loop's roll and slide choice breaks at its corners (joint_jump), the bottom
    # cut's frame meets the post (frame_hits_fixture), and the toy gives no part mesh (sag_not_checked)
    assert {"joint_jump", "frame_hits_fixture", "sag_not_checked"} <= {r.code for r in plan.refusals}
    assert plan.table_check is None
    doc = json.loads(json.dumps(plan.to_dict()))
    assert doc["order"]["order"] == [1, 0, 2] and doc["reach_totals"]["rulings"] == sum(
        len(p.rulings) for p in plan.plans.values())
    text = plan.summary()
    assert "cut order: G1 -> G0 -> G2" in text and "part released by G2" in text
    assert "table constant in every cut: yes" in text


def test_pipeline_reports_slide_gain_and_refusals():
    """A short-reach toy cell: some rulings only with slide, some not at all; the plan says which and refuses."""
    rep, adj = prism(4, radius=70.0, height=200.0, z0=50.0)
    plan = run(rep, adjacency_from_json(adj), STOCK, SUPPORT, _toy_cell(0.84), PARAMS)
    t = plan.reach_totals()
    assert t["with_slide"] > t["without_slide"]
    assert t["chosen"] >= t["chosen_without_slide"]
    codes = {r.code for r in plan.refusals}
    assert "unreachable" in codes
    assert "reachable" in plan.summary()


def test_a_table_disc_under_the_stock_refuses_the_profile_loop():
    """The stock stands on a disc wider than it: the vertical wire of the side loop runs through the stock's full
    height, so its lead and the wire itself reach into the table."""
    rep, adj = prism(4, radius=70.0, height=200.0, z0=50.0)
    cell = _toy_cell(1.3)
    cell.fixture_sdf = cylinder_sdf([0, 0, -40.0], [0, 0, 1], 160.0, 40.0)
    plan = run(rep, adjacency_from_json(adj), STOCK, SUPPORT, cell, PARAMS)
    codes = {r.code for r in plan.plans[0].refusals}
    assert {"lead_hits_fixture", "wire_hits_fixture"} <= codes
