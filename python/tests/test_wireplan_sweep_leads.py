# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Swept volume of the bow frame (lithocam.wireplan.sweep, lithocam.wireplan.hull) and the leads
(lithocam.wireplan.leads): the hull contains every sampled frame pose and the motion between samples within the stated
bound, the rotational volume contains the stock, a frame that hits a stock corner unless a rough cut removes it, a
frame that reaches the part, and leads clear of stock and part."""
import math

import pytest

np = pytest.importorskip("numpy")

from lithocam.wireplan._common import box_sdf, rot_axis  # noqa: E402
from lithocam.wireplan.hull import convex_hull, hull_vs_sdf  # noqa: E402
from lithocam.wireplan.leads import LeadRules, leads, line_hull_distance  # noqa: E402
from lithocam.wireplan.sweep import (SweepRules, bodies_from_parts, rotational_volume, rough_cut_needed,  # noqa: E402
                                     sample_sweep, sweep_check)


def _box_pts(lo, hi):
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)


def _pose(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def test_hull_contains_every_sampled_pose_and_the_motion_between():
    bodies = {"arm": _box_pts([-20, -10, 0], [20, 10, 250]), "beam": _box_pts([-300, -15, 0], [300, 15, 30])}
    poses = [_pose(rot_axis([0, 0, 1], math.radians(a)) @ rot_axis([1, 0, 0], math.radians(a / 3)),
                   [400 * math.cos(math.radians(a)), 400 * math.sin(math.radians(a)), 100 + a])
             for a in (0.0, 25.0, 50.0, 80.0)]
    sw = sample_sweep(poses, bodies, max_step=15.0)
    assert sw.delta > 0 and sw.delta < 1.0
    for name, P in sw.points.items():
        whole = convex_hull(P.reshape(-1, 3))
        assert whole.contains(P.reshape(-1, 3), 1e-6).all()               # every sampled pose inside
        for i in range(1, len(sw.poses)):
            seg = convex_hull(P[i - 1:i + 1].reshape(-1, 3))
            assert seg.contains(P[i - 1:i + 1].reshape(-1, 3), 1e-6).all()
            # the motion between the two samples (finely interpolated) stays within delta of the segment hull
            A, B = sw.poses[i - 1], sw.poses[i]
            M = B[:3, :3] @ A[:3, :3].T
            ang = math.acos(min(1.0, max(-1.0, (np.trace(M) - 1) / 2)))
            ax = np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])
            ax = ax / np.linalg.norm(ax) if np.linalg.norm(ax) > 1e-12 else np.array([0, 0, 1.0])
            for t in np.linspace(0, 1, 21):
                Rt = rot_axis(ax, ang * t) @ A[:3, :3]
                ct = A[:3, 3] + t * (B[:3, 3] - A[:3, 3])
                Q = bodies[name] @ Rt.T + ct
                assert float(seg.outside_by(Q).max()) <= sw.delta + 1e-6
    # every step moves no body point more than max_step
    allp = np.vstack(list(bodies.values()))
    for i in range(1, len(sw.poses)):
        A, B = sw.poses[i - 1], sw.poses[i]
        mv = np.linalg.norm((allp @ B[:3, :3].T + B[:3, 3]) - (allp @ A[:3, :3].T + A[:3, 3]), axis=1)
        assert mv.max() <= 15.0 + 1e-6


def test_rotational_volume_contains_the_stock_and_its_distance_is_exact():
    lo, hi = np.array([-100.0, -60.0, 0.0]), np.array([100.0, 60.0, 300.0])
    vol = rotational_volume(_box_pts(lo, hi), [0, 0, 0], [0, 0, 1], 0.0)
    assert vol.radius == pytest.approx(math.hypot(100, 60)) and vol.height == pytest.approx(300.0)
    assert np.all(vol.sdf(_box_pts(lo, hi)) <= 1e-9)
    r = vol.radius
    assert vol.sdf([[r + 10, 0, 150]])[0] == pytest.approx(10.0)        # beside the cylinder
    assert vol.sdf([[0, 0, 300 + r + 7]])[0] == pytest.approx(7.0)      # above the dome
    assert vol.sdf([[0, 0, -5]])[0] == pytest.approx(5.0)               # under the bottom
    assert vol.sdf([[0, 0, 100]])[0] == pytest.approx(-100.0)           # inside: the bottom is nearest


def test_hull_vs_sdf_clear_contact_and_proof_margin():
    h = convex_hull(_box_pts([0, 0, 0], [10, 10, 10]))
    assert hull_vs_sdf(h, box_sdf([20, 0, 0], [30, 10, 10]), 5.0, 2.0, 0.5).verdict == "clear"      # gap 10
    assert hull_vs_sdf(h, box_sdf([13, 0, 0], [30, 10, 10]), 5.0, 2.0, 0.5).verdict == "contact"    # gap 3
    with pytest.raises(ValueError):
        hull_vs_sdf(h, box_sdf([20, 0, 0], [30, 10, 10]), 5.0, 0.0, 0.5)


STOCK_LO, STOCK_HI = np.array([0.0, 0.0, 0.0]), np.array([200.0, 200.0, 200.0])
PART_LO, PART_HI = np.array([60.0, 60.0, 0.0]), np.array([140.0, 140.0, 140.0])
RULES = SweepRules(max_step=10.0, clearance=2.0, grid_step=8.0, min_grid_step=2.0)


def _frame_past_corner(z):
    """A 40 x 40 x 40 frame body moving along +y at height z, x 170..210: it cuts through the stock's top corner
    edge region (x > 170, z > 160 is stock, outside the part) when z < 200."""
    body = {"block": _box_pts([-20, -20, -20], [20, 20, 20])}
    poses = [_pose(np.eye(3), [190.0, y, z]) for y in np.linspace(-60, 260, 9)]
    return sample_sweep(poses, body, RULES.max_step)


def test_frame_hits_a_stock_corner_unless_a_rough_cut_removes_it():
    sw = _frame_past_corner(190.0)
    stone = box_sdf(STOCK_LO, STOCK_HI)
    part = box_sdf(PART_LO, PART_HI)
    v = sweep_check(sw, None, stone, None, RULES)
    assert not v.clear and v.bodies[0].segments_hit
    rc = rough_cut_needed(sw, stone, part, RULES)
    assert rc.needed and not rc.hits_part
    assert rc.region_lo[0] >= 165.0 and rc.region_lo[2] >= 165.0         # the corner: x and z near the top edge
    assert rc.region_hi[0] <= 200.0 + RULES.clearance + 1e-6 and rc.region_hi[2] <= 200.0 + RULES.clearance + 1e-6
    # after a rough cut that takes away x > 160, z > 160 the frame passes
    corner = box_sdf([160.0, -10.0, 160.0], [210.0, 210.0, 210.0])

    def roughed(P):
        return np.maximum(stone(P), -corner(P))
    assert sweep_check(sw, None, roughed, None, RULES).clear
    rc2 = rough_cut_needed(sw, roughed, part, RULES)
    assert not rc2.needed and not rc2.hits_part


def test_frame_that_reaches_the_part_needs_more_than_a_rough_cut():
    body = {"block": _box_pts([-20, -20, -20], [20, 20, 20])}
    poses = [_pose(np.eye(3), [150.0, y, 120.0]) for y in np.linspace(-60, 260, 9)]
    sw = sample_sweep(poses, body, RULES.max_step)
    rc = rough_cut_needed(sw, box_sdf(STOCK_LO, STOCK_HI), box_sdf(PART_LO, PART_HI), RULES)
    assert rc.hits_part and not rc.needed


def test_rotational_volume_gives_the_fast_answer_far_from_the_stock():
    sw = _frame_past_corner(400.0)                                        # high above
    vol = rotational_volume(_box_pts(STOCK_LO - 100, STOCK_HI - 100), [0, 0, 0], [0, 0, 1], -100.0)
    v = sweep_check(sw, vol, box_sdf(STOCK_LO - 100, STOCK_HI - 100), None, RULES)
    assert v.clear and v.bodies[0].rot_volume == "clear" and v.bodies[0].whole_cut == "skipped"


def test_bodies_from_cell_parts():
    parts = [("plate", "box", (0.1, 0.1, 0.02), (0, 0, 0.01), (0, 0, 0)),
             ("pulley", "cylinder", (0.04, 0.02), (0.2, 0, 0.21), (math.pi / 2, 0, 0))]
    b = bodies_from_parts(parts, 1000.0, 24)
    assert b["plate"].shape == (8, 3) and np.allclose(b["plate"].max(0), [50, 50, 20])
    P = b["pulley"]
    assert P.shape == (48, 3)
    assert np.allclose(np.hypot(P[:, 0] - 200, P[:, 2] - 210), 40.0)    # the rim in the x-z plane (axis along y)


def test_leads_of_a_closed_loop_and_an_open_sweep_are_clear():
    from lithocam.wireplan.groups import GroupRules, adjacency_from_json, group_faces
    from wireplan_shapes import prism
    rep, adj = prism(4, radius=70.0, height=200.0, z0=50.0)
    gs = group_faces(rep, adjacency_from_json(adj), GroupRules(1.0, 0.05, 0.0)).groups
    stock = _box_pts([-100, -100, 0], [100, 100, 300])
    rules = LeadRules(clearance=20.0, step=5.0, tol=0.5)
    loop = [g for g in gs if g.closed][0]
    res = leads(loop.R, loop.N, stock, loop.R.reshape(-1, 3), 3.5, rules, closed=True)
    assert res.refusal is None and res.lead_out is res.lead_in
    L = res.lead_in
    d = L.ruling[1] - L.ruling[0]
    c = L.ruling.mean(axis=0) + L.normal * 3.5
    assert line_hull_distance(c, d, stock) == pytest.approx(20.0 + 3.5, abs=1e-6)   # just clear, by bisection
    assert abs(L.direction @ (d / np.linalg.norm(d))) < 1e-9                         # in the plane, across the wire
    top = [g for g in gs if g.faces == [4]][0]
    r2 = leads(top.R, top.N, stock, top.R.reshape(-1, 3), 3.5, rules, closed=False)
    assert r2.refusal is None and r2.lead_in is not None and r2.lead_out is not None
    assert r2.lead_in.direction @ r2.lead_out.direction < 0                          # out the other side


def test_a_lead_into_the_part_is_refused():
    """The floor of a notch (z = 50, x from 10 to 90) next to a wall of the part (x < 0, up to z = 150): the lead-in
    backs along -x into the wall."""
    R = np.array([[[x, 0.0, 50.0], [x, 100.0, 50.0]] for x in (10.0, 50.0, 90.0)])
    N = np.tile([0, 0, 1.0], (3, 1))
    # point samples find a crossing only when they are denser than twice (wire radius - tol): 1 mm here
    wall = np.array([[0.0, y, z] for y in np.linspace(0, 100, 11) for z in np.linspace(0, 150, 151)])
    stock = _box_pts([-100, -10, 0], [100, 110, 200])
    res = leads(R, N, stock, wall, 3.5, LeadRules(clearance=10.0, step=2.0, tol=0.1))
    assert res.refusal is not None and res.refusal.code == "lead_gouges_part"
    # with the part sampled by a signed distance function instead of points: the same answer
    res2 = leads(R, N, stock, None, 3.5, LeadRules(clearance=10.0, step=2.0, tol=0.1),
                 part_sdf=box_sdf([-100, 0, 0], [0, 100, 150]))
    assert res2.refusal is not None and res2.refusal.code == "lead_gouges_part"


def test_mesh_sdf_is_exact_on_a_box():
    from lithocam.wireplan._common import mesh_sdf
    V = _box_pts([0, 0, 0], [100, 60, 40])
    # the 12 triangles of the box (corner index = 4 x + 2 y + z), outward
    F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    rng = np.random.default_rng(3)
    P = rng.uniform([-30, -30, -30], [130, 90, 70], size=(400, 3))
    assert np.allclose(mesh_sdf(V, F)(P), box_sdf([0, 0, 0], [100, 60, 40])(P), atol=1e-9)


def test_surface_points_lie_on_the_body():
    from lithocam.wireplan.sweep import surface_points
    P = surface_points(_box_pts([0, 0, 0], [100, 20, 10]), 5.0)
    d = box_sdf([0, 0, 0], [100, 20, 10])(P)
    assert np.allclose(d, 0.0, atol=1e-9) and len(P) > 100


def test_pose_filter_rejects_poses_before_ik():
    from lithocam.wireplan.reach import Bow, ReachRules, group_reach
    calls = []

    def ik(T, seed=None):
        calls.append(1)
        return [np.zeros(6)]
    R = np.array([[[400.0, y, 0], [600.0, y, 0]] for y in (0.0, 50.0)])
    N = np.tile([0, 0, 1.0], (2, 1))
    bow = Bow(span=(-0.3, 0.3), depth=0.25, end_margins=(0.02, 0.02), wire_radius=0.0035)
    rr = ReachRules(rolls_deg=[0.0, 30.0], slide_step=0.1, max_roll_step_deg=30.0, max_slide_step=0.1,
                    max_joint_step=1.0)
    res = group_reach(R, N, ik, None, np.eye(4), 1e-3, bow, rr,
                      pose_filter=lambda T: (T[:3, 3] + T[:3, 2] * 0.25)[1] < 0.025)     # the wire line's y
    assert res.rulings[0].with_slide and not res.rulings[1].with_slide
    assert "frame meets the stone" in res.rulings[1].reason
    assert len(calls) == len(rr.rolls_deg) * 3                        # only ruling 0's poses reached the IK
