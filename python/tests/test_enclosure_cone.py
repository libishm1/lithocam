# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Cell enclosure bodies, zones and the tool-direction cone (studio.enclosure, owner plan 2026-12-05). The 13 test
cases of research/reports/Robot cell enclosures and tool limits.md, the owner's rule-off decisions and the checks
the planted faults (private/enclosure_scratch/plant.py) must break. Every enclosure value here is EXAMPLE data."""
import copy
import dataclasses
import math

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import cellscene, post  # noqa: E402
from lithocam.studio import cam, enclosure, link_limits as LL, program, upright  # noqa: E402
from lithocam.studio.kinematics import axis_angle  # noqa: E402
from cable_example import example_cable  # noqa: E402

DOWN = np.array([0.0, 0.0, -1.0])
HOME = np.asarray(program.HOME["ur10e"], float)
W = "EXAMPLE"


def cone(deg, axis=(0.0, 0.0, -1.0), name="cone 'Tool down'", source="cell cone"):
    return upright.Cone(tuple(float(x) for x in axis), float(deg), name, source)


def _robot(tcp=None):
    r = program.load_robot("ur10e")
    if tcp is not None:
        r.tcp_offset = np.asarray(tcp, float)
    return r


def _tcp(mm):
    T = np.eye(4)
    T[2, 3] = mm / 1000.0
    return T


def _recs(tcp, *moves):
    """tool record, then (kind, q[, pose]) motions."""
    out = [post.Rec("tool", {"id": "T", "tcp": np.asarray(tcp, float).tolist()})]
    for m in moves:
        d = {"q": np.asarray(m[1], float).tolist()}
        if len(m) > 2 and m[2] is not None:
            d["pose"] = np.asarray(m[2], float).tolist()
        out.append(post.Rec(m[0], d))
    return out


def _seg(Q, step=0):
    Q = np.asarray(Q, float)
    return program.Segment(step, "t", Q, np.zeros(len(Q), bool), np.ones(len(Q), bool), np.zeros((len(Q), 3)))


@pytest.fixture(scope="module")
def part():
    n, size, h = 12, 60.0, 12.0
    xs = np.linspace(-size / 2, size / 2, n + 1)
    Z = lambda x, y: h * max(0.0, 1 - (x * x + y * y) / (size / 2) ** 2)   # noqa: E731
    tris = []
    for i in range(n):
        for j in range(n):
            a, b = (xs[i], xs[j], Z(xs[i], xs[j])), (xs[i + 1], xs[j], Z(xs[i + 1], xs[j]))
            c, d = (xs[i + 1], xs[j + 1], Z(xs[i + 1], xs[j + 1])), (xs[i], xs[j + 1], Z(xs[i], xs[j + 1]))
            tris += [(a, b, c), (a, c, d)]
    t = np.array(tris, dtype=float)
    return t, cam.trimesh(t)


@pytest.fixture(scope="module")
def tools():
    return {t.id: t for t in list(lc.stone_tool_library().tools) + list(lc.wood_tool_library().tools)}


def _backend(st):
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import planner
    be = planner.make_backend(st, program.CELLS)
    if be is None:
        pytest.skip("collision checks need tesseract-robotics")
    be.set_tool_mode("spindle")                  # a fresh cell has the spindle and the wire bow on together
    errs, _ = cellscene.prepare(be, st)
    assert errs == [], errs
    return be


def _box(name, typ, centre_mm, size_mm, clearance=0.0, source=W):
    return {"name": name, "type": typ, "shape": "box", "size_mm": list(size_mm),
            "origin": {"xyz": list(centre_mm), "rpy": [0, 0, 0]}, "clearance_mm": clearance, "source": source}


# ------------------------------------------------------------------ the bounds, for any cone axis
def test_cone_bounds_hold_for_any_axis():
    """The joint bound (t0 + t1 + L) / 2 with the cone's weights bounds the angle to any axis on every straight joint
    move; a move joint_moves proves stays inside the cone; the linear (SLERP) maximum and its place are exact."""
    rng = np.random.default_rng(21)
    r = _robot(_tcp(200.0))
    lo, hi = np.maximum(r.lower, -math.pi), np.minimum(r.upper, math.pi)
    t = np.linspace(0, 1, 400)
    proven = 0
    for k in range(60):
        ax = rng.normal(size=3)
        ax /= np.linalg.norm(ax)
        lim = float(rng.uniform(40, 90))
        c = cone(lim, ax)
        w = upright.axis_weights(r, ax)
        qa = rng.uniform(lo, hi)
        qb = np.clip(qa + rng.normal(0, 0.7, r.dof), lo, hi)
        a = upright.angles_deg(r.tcp_many(qa + (qb - qa) * t[:, None])[:, :3, :3], ax)
        L = math.degrees(float(np.abs(qb - qa) @ w))
        assert a.max() <= (a[0] + a[-1] + L) / 2 + 1e-7, k
        bad, worst, pv, which, where = upright.joint_moves_detail(r, qa[None], qb[None], cones=(c,))
        if pv[0]:
            proven += 1
            assert a.max() <= lim + upright.TOL_DEG, k
        if a.max() > lim + 1e-6:
            assert bad[0], k
        if bad[0] and not np.isnan(where[0]):
            q_ = qa + (qb - qa) * where[0]
            assert upright.angles_deg(r.tcp(q_)[:3, :3], ax) > lim, k
    assert 0 < proven < 60
    # a first joint about the vertical turns a tilted tool about it: it counts for a horizontal cone axis, not for
    # the rule's straight down
    qa = HOME + np.array([0.0, 0.0, 0.0, 0.0, 0.6, 0.0])
    qb = qa + np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    ax = np.array([1.0, 0.0, 0.0])
    w = upright.axis_weights(r, ax)
    assert w[0] == 1.0 and upright.axis_weights(r)[0] == 0.0
    a = upright.angles_deg(r.tcp_many(qa + (qb - qa) * t[:, None])[:, :3, :3], ax)
    assert a.max() <= (a[0] + a[-1] + math.degrees(float(np.abs(qb - qa) @ w))) / 2 + 1e-7
    assert a.max() > (a[0] + a[-1]) / 2 + 5.0
    for _ in range(200):
        ax = rng.normal(size=3)
        ax /= np.linalg.norm(ax)
        Ra = axis_angle(rng.normal(size=3), rng.uniform(0, math.pi))
        Rb = axis_angle(rng.normal(size=3), rng.uniform(0, 2.5)) @ Ra
        A, B = np.eye(4), np.eye(4)
        A[:3, :3], B[:3, :3] = Ra, Rb
        ts = np.linspace(0, 1, 2001)
        dense = [float(upright.angles_deg(program.interp_pose(A, B, s)[:3, :3], ax)) for s in ts]
        ex, at = upright.linear_move_argmax(Ra, Rb, ax)
        assert dense[int(np.argmax(dense))] - 1e-9 <= ex <= max(dense) + 0.05
        assert abs(at - ts[int(np.argmax(dense))]) < 0.01 or abs(max(dense) - min(dense[0], dense[-1])) < 0.05
        # the axis-free call is the rule's straight down, bit for bit
        assert upright.linear_move_max(Ra, Rb) == upright.linear_move_argmax(Ra, Rb, None)[0]


# ------------------------------------------------------------------ case 1: SLERP arc leaves the cone
def _down_pose(xyz, spin_deg=0.0, tilt=None):
    T = np.eye(4)
    R = np.diag([1.0, -1.0, -1.0]) @ axis_angle([0.0, 0.0, 1.0], math.radians(spin_deg))
    if tilt is not None:
        R = tilt @ R
    T[:3, :3] = R
    T[:3, 3] = xyz
    return T


def test_slerp_link_inside_at_both_ends_leaves_the_cone_mid_move():
    """Case 1: a linear move whose ends are inside a 30 deg cone but whose uniform turn leaves it: a cone violation
    with its place along the move (SLERP certificate); the rule alone passes it."""
    r = _robot(_tcp(150.0))
    # the turn axis n is 18 deg from down and the tool axis 16 deg from n: the tool axis circles n between 2 and 34
    # deg from down; the ends sit 70 deg either side of the farthest point (27.7 deg from down), the turn of 140 deg
    # passes it
    Rmax = axis_angle([1.0, 0.0, 0.0], math.radians(34.0)) @ np.diag([1.0, -1.0, -1.0])
    n = axis_angle([1.0, 0.0, 0.0], math.radians(18.0)) @ DOWN
    Ra = axis_angle(n, math.radians(-70.0)) @ Rmax
    Rb = axis_angle(n, math.radians(140.0)) @ Ra
    assert upright.angles_deg(Ra) < 28 and upright.angles_deg(Rb) < 28
    assert upright.linear_move_max(Ra, Rb, DOWN) == pytest.approx(34.0, abs=1e-6)
    A, B = np.eye(4), np.eye(4)
    A[:3, :3], A[:3, 3] = Ra, [0.55, 0.15, 0.25]
    B[:3, :3], B[:3, 3] = Rb, [0.55, 0.20, 0.25]
    qa, oka = r.solve_pose(A, HOME)
    qb, okb = r.solve_pose(B, qa)
    assert oka and okb
    recs = _recs(r.tcp_offset, ("movej", qa), ("movel", qb, B))
    c30 = cone(30.0)
    sc = upright.scan_records(r, recs, cones=(upright.RULE, c30))
    assert len(sc["bad"]) == 1 and sc["bad"][0]["index"] == 2
    b = sc["bad"][0]
    assert b["cone"] == c30 and b["cert"].startswith("SLERP") and 0.02 < b["t"] < 0.98 and b["deg"] > 30
    assert "cell limit 30 deg (cone 'Tool down')" in upright.describe(b)
    assert upright.scan_records(r, recs, cones=(upright.RULE,))["bad"] == []


# ------------------------------------------------------------------ cases 2 and 3: joint transit vs Cartesian route
KR_A = [13.66, -38.2, 72.1, -22.64, 111.58, -144.56]       # test_tool_upright: a KR120 joint move that flips the
KR_B = [-27.41, -43.17, 136.55, 114.42, 90.0, -277.1]      # tool, while a straight Cartesian route does not


def test_wrist_flip_transit_is_located_and_a_cartesian_route_passes(tools):
    """Case 2: a joint move between two downward poses with a wrist flip: the joint-sum bound fails and the halving
    finds a sample beyond the cone. Case 3: a transit whose joint move leaves the cell cone is replaced by the linear
    retract, move and plunge, which keeps it (SLERP certificate on every leg)."""
    r = _robot(_tcp(150.0))
    A = _down_pose([0.55, 0.15, 0.25])
    qa, ok = r.solve_pose(A, HOME)
    assert ok
    seed = qa.copy()
    seed[3], seed[4], seed[5] = qa[3] + math.pi, -qa[4], qa[5] + math.pi
    qb, ok = r.solve_pose(A, seed)                  # the same pose on the other wrist
    assert ok and np.allclose(r.tcp(qb), A, atol=1e-6) and np.sign(math.sin(qb[4])) != np.sign(math.sin(qa[4]))
    c30 = cone(30.0)
    bad, worst, pv, which, where = upright.joint_moves_detail(r, qa[None], qb[None], cones=(upright.RULE, c30))
    assert bad[0] and not pv[0] and 0 < where[0] < 1
    assert upright.angles_deg(r.tcp(qa + (qb - qa) * where[0])[:3, :3]) > 30.0
    # case 3: the cone 5 deg wider than the two tilted ends
    st = program.Station(robot="kr120", work_xyz=[1.6, 0.0, 0.3])
    k = program.load_robot("kr120")
    k.tcp_offset = st.tool_tcp(tools["W7"])
    ka, kb = np.radians(KR_A), np.radians(KR_B)
    ends = [float(upright.angles_deg(k.tcp(q)[:3, :3])) for q in (ka, kb)]
    c = cone(min(89.0, max(ends) + 5.0))
    assert upright.joint_moves(k, ka[None], kb[None], cones=(upright.RULE, c))[0][0]
    with upright.using((upright.RULE, c)):
        route, why = upright.linear_route(k, ka, kb, st.work_frame(), 300.0, 30.0)
        assert route is not None, why
        recs = _recs(k.tcp_offset, ("movej", ka), *[(kd, q, P) for kd, q, P in route["recs"]])
        sc = upright.scan_records(k, recs)
    assert sc["bad"] == [] and all(kd == "movel" for kd, _, _ in route["recs"])


# ------------------------------------------------------------------ cases 4 and 5: bodies in the collision cell
FENCE_PANEL = {"name": "panel", "type": "fence", "shape": "fence", "footprint_mm": [[300, 0], [950, 0]],
               "height_mm": 600, "base_z_mm": 450, "panel_thickness_mm": 5, "clearance_mm": 0, "source": W}


def test_thin_panel_between_two_samples_is_caught_by_the_swept_check():
    """Case 4: a 5 mm fence panel crossed between two samples of joint 1: neither sample touches it, the swept
    check of the cell does; the body report names the pair, certificate "swept"."""
    st = program.Station(robot="ur10e", enclosure={"bodies": [copy.deepcopy(FENCE_PANEL)]})
    be = _backend(st)
    cell = be.cell
    assert any(n.startswith("encl_fence_panel") for n in cell.obstacles)
    qa, qb = HOME.copy(), HOME.copy()
    qa[0], qb[0] = math.radians(-40), math.radians(40)
    assert not cell.in_collision(qa) and not cell.in_collision(qb)
    assert cell.in_collision_swept(qa, qb)
    recs = enclosure.body_report(be, [_seg([qa, qb])], enclosure.settings(st))
    assert recs and {r["certificate"] for r in recs} == {"swept"} and {r["state"] for r in recs} == {"violation"}
    assert {r["pair"][1] for r in recs} == {"panel panel 0"}
    assert all(r["limit_source"].startswith("cell body 'panel panel 0' (fence") for r in recs)


def test_roof_below_the_vertical_reach_names_the_link():
    """Case 5: a roof plane at 1.0 m under a UR10e standing straight up (it reaches about 1.4 m): a roof violation
    that names the robot link; the plan through the expansion flags the sample and refuses the post."""
    roof = {"name": "roof", "type": "roof", "shape": "plane", "point_mm": [0, 0, 1000], "normal": [0, 0, -1],
            "clearance_mm": 20, "source": W}
    st = program.Station(robot="ur10e", enclosure={"bodies": [roof]})
    be = _backend(st)
    up = np.radians([0.0, -90.0, 0.0, -90.0, 0.0, 0.0])
    assert be.cell.in_collision(up) and not be.cell.in_collision(HOME)
    recs = enclosure.body_report(be, [_seg([HOME, up])], enclosure.settings(st))
    roofs = [r for r in recs if r["limit_kind"] == "roof" and r["certificate"] == "sampled"]
    assert roofs and all(r["state"] == "violation" for r in roofs)
    links = {r["pair"][0] for r in roofs}
    assert links & {"wrist_1_link", "wrist_2_link", "wrist_3_link", "forearm_link", "spindle", "tool0"}, links
    # through the expansion: the target is flagged by the planner and the record names the roof
    prog = program.Program("Up", [program.Step("movej", {"joints": [0.0, -90.0, 0.0, -90.0, 0.0, 0.0]})])
    ex = program.expand(st, program.load_robot("ur10e"), prog, {}, None, q0=HOME, backend=be)
    vio = [i for i in ex.typed_issues if i.code == "ENCLOSURE_VIOLATION"]
    assert vio and vio[0].severity == "error" and "roof" in vio[0].message
    lim = ex.stats["limits"]["records"]
    assert any(r["limit_kind"] == "roof" and r.get("first") for r in lim)
    with pytest.raises(program.PostRefused):
        program.gate_records(st, ex, allow_unreachable=True, cable_sim_only=True)


def test_an_enclosure_body_keeps_its_own_clearance_in_every_check():
    """A box 0.3 m beyond the tool: no contact with clearance 100 mm; contact with 500 mm, sampled and swept; the
    clearance holds for the cutting part too (robot.Cell.pair_gap_mm)."""
    hits = []
    for clr in (100.0, 500.0):
        st = program.Station(robot="ur10e", enclosure={"bodies": [_box("rack", "tool_rack", [1150, 174, 600],
                                                                       [200, 400, 600], clr)]})
        be = _backend(st)
        hits.append((be.cell.in_collision(HOME), be.cell.in_collision_swept(HOME, HOME + 1e-4)))
        assert be.cell.pair_gap_mm("cutter_tip", "encl_tool_rack_rack") == clr
        assert be.cell.pair_gap_mm("cutter_tip", "part") == 0.0
    assert hits == [(False, False), (True, True)]


# ------------------------------------------------------------------ case 6: zones on the tool model only
def test_a_zone_is_checked_on_the_tool_model_not_the_arm():
    """Case 6: a keep-out box around the upper arm (not the elbow, not the tool): no zone violation, since the
    controller checks only its tool spheres and the elbow; a solid body at the same place is a collision."""
    tf = _robot().link_transforms(HOME)
    mid = (tf["upper_arm_link"][:3, 3] + tf["forearm_link"][:3, 3]) / 2.0 * 1000.0
    zone = {"name": "around the upper arm", "kind": "keep_out", "shape": "box", "size_mm": [240, 400, 200],
            "origin": {"xyz": mid.tolist(), "rpy": [0, 0, 0]}, "source": W}
    tm = {"spheres": [{"frame": "flange", "xyz_mm": [0, 0, 0], "radius_mm": 60},
                      {"frame": "tcp", "xyz_mm": [0, 0, 0], "radius_mm": 30},
                      {"frame": "forearm_link", "xyz_mm": [0, 0, 0], "radius_mm": 60, "name": "elbow"}],
          "source": W}
    st = program.Station(robot="ur10e", enclosure={"zones": [zone], "tool_model": tm})
    s = enclosure.settings(st)
    assert s["errors"] == [] and len(s["prims"]) == 3
    r = _robot()
    q2 = HOME.copy()
    q2[0] += 0.3
    recs = _recs(_tcp(150.0), ("movej", HOME), ("movej", q2))
    assert enclosure.check_zones(r, recs, s) == []
    body = _box("arm box", "load_station", mid, [240, 400, 200])
    be = _backend(program.Station(robot="ur10e", enclosure={"bodies": [body]}))
    assert be.cell.in_collision(HOME)
    # the same zone around the tool is a violation, on the tool sphere
    tz = dict(zone, origin={"xyz": (tf["tool0"][:3, 3] * 1000.0).tolist(), "rpy": [0, 0, 0]})
    st2 = program.Station(robot="ur10e", enclosure={"zones": [tz], "tool_model": tm})
    v = enclosure.check_zones(r, recs, enclosure.settings(st2))
    assert v and all(x["state"] == "violation" for x in v) and {x["pair"][0] for x in v} >= {"sphere 1"}


# ------------------------------------------------------------------ case 7: the world angle (positioner tilt)
def _raster(tilt_deg, part, tools, **kw):
    st = program.Station(robot="ur10e", work_xyz=[0.6, 0.0, 0.4], work_rpy=[0.0, tilt_deg, 0.0],
                         stock=cam.stock_box(part[0], 3.0), safe_height_mm=120.0, approach_mm=20.0, **kw)
    example_cable(st)                        # EXAMPLE cable, link and unwind data (tests/cable_example.py)
    prog = program.Program("R", [program.Step("set_tool", {"tool": "W7"}),
                                 program.Step("raster", {"tool": "W7", "stepover": 12.0, "tolerance": 0.1,
                                                            "feed": 1200.0, "rpm": 12000.0})])
    st.programs = [prog]                     # the program of the station (the C9 station key holds it)
    robot = program.load_robot("ur10e")
    return st, robot, program.expand(st, robot, prog, tools, part)


def test_a_tilted_part_counts_in_the_world_for_the_rule_and_the_cone(part, tools):
    """Case 7: the part tilted 100 deg (a positioner): the cut tool axis is straight down in the part frame and
    100 deg from down in the world: rule and cone warnings on the cuts, as Problems records of the cutting moves."""
    td = {"cone": {"name": "Tool down", "preset": "tool_down", "half_angle_deg": 85.0, "source": W}}
    st, robot, ex = _raster(100.0, part, tools, tool_direction=td)
    codes = {i.code for i in ex.typed_issues}
    assert {"UPRIGHT_CUT_WARNING", "CONE_CUT_WARNING"} <= codes
    assert not [i for i in ex.typed_issues if i.severity == "error" and i.code.endswith("CUT_WARNING")]
    s = ex.stats["upright"]
    assert s["cut_samples_upright_warned"] > 0
    assert any("cone 'Tool down'" in i.message for i in ex.typed_issues if i.code == "CONE_CUT_WARNING")
    # the records: cutting moves are warnings; a refused non-cutting move names the binding limit (the narrower cone)
    lim = ex.stats["limits"]["records"]
    assert any(r["link_role"] == "cut" and r["state"] == "warning" for r in lim)
    for r in lim:
        if r["state"] == "violation":
            assert r["limit_kind"] == "cone" and r["limit"] == 85.0 and r["measured"] > 85.0, r


# ------------------------------------------------------------------ cases 8 and 11: zones only, EXAMPLE values
def test_zones_without_a_fence_plan_and_example_values_post_simulation_only(part, tools):
    """Case 8: a cell with zones and no fence loads and plans. Case 11: its EXAMPLE values plan and show, a machine
    post is refused, a SIMULATION ONLY post carries the banner."""
    zones = [{"name": "work", "kind": "keep_in", "shape": "box", "size_mm": [3000, 3000, 2500],
              "origin": {"xyz": [0, 0, 600], "rpy": [0, 0, 0]}, "source": W},
             {"name": "load station", "kind": "keep_out", "shape": "box", "size_mm": [500, 500, 800],
              "origin": {"xyz": [-900, -900, 400], "rpy": [0, 0, 0]}, "source": W}]
    tm = {"spheres": [{"frame": "tcp", "xyz_mm": [0, 0, 0], "radius_mm": 20},
                      {"frame": "flange", "xyz_mm": [0, 0, 0], "radius_mm": 80}], "source": W}
    st, robot, ex = _raster(0.0, part, tools, enclosure={"zones": zones, "tool_model": tm, "near_miss_mm": 10.0})
    assert not [i for i in ex.typed_issues if i.code.startswith(("ZONE", "ENCLOSURE")) and i.severity == "error"]
    assert any(i.code == "ENCLOSURE_EXAMPLE" for i in ex.typed_issues)
    assert ex.stats["limits"]["zones"] == 2 and ex.stats["limits"]["violations"] == 0
    with pytest.raises(program.PostRefused) as e:
        program.gate_records(st, ex, allow_no_collisions=True)
    assert "EXAMPLE values" in str(e.value)
    head = [x.data["text"] for x in program.gate_records(st, ex, allow_no_collisions=True, cable_sim_only=True)
            if x.kind == "comment"]
    assert any(t.startswith("SIMULATION ONLY") and "EXAMPLE" in t for t in head)
    assert any(t.startswith("zones (checked on the controller's tool model)") for t in head)


# ------------------------------------------------------------------ case 9: the mirrored controller cone
def test_a_narrower_controller_cone_binds_minus_its_margin():
    """Case 9: cell cone 60 deg, controller cone 40 deg with a 5 deg margin: planning holds 35 deg and names the
    controller cone; without the margin the controller cone is not known (an error, nothing posted)."""
    td = {"cone": {"name": "Tool down", "preset": "tool_down", "half_angle_deg": 60.0, "source": W},
          "controller": {"maker": "UR", "function": "Tool Direction", "axis": [0, 0, -1], "half_angle_deg": 40.0,
                         "margin_deg": 5.0, "source": W}}
    o = enclosure.orientation_limits(program.Station(robot="ur10e", tool_direction=td))
    assert o["errors"] == [] and [c.limit_deg for c in o["cones"]] == [90.0, 60.0, 35.0]
    assert any("the controller enforces" in ln for ln in o["lines"])
    r = _robot(_tcp(150.0))
    A = _down_pose([0.55, 0.15, 0.25])
    qa, _ = r.solve_pose(A, HOME)
    B = _down_pose([0.55, 0.15, 0.25], tilt=axis_angle([1.0, 0.0, 0.0], math.radians(38.0)))
    qb, ok = r.solve_pose(B, qa)
    assert ok
    with upright.using(o["cones"]):
        sc = upright.scan_records(r, _recs(r.tcp_offset, ("movej", qa), ("movej", qb)))
    assert sc["bad"] and sc["bad"][0]["cone"].source == "mirrored controller" and sc["bad"][0]["cone"].limit_deg == 35
    td2 = copy.deepcopy(td)
    del td2["controller"]["margin_deg"]
    o2 = enclosure.orientation_limits(program.Station(robot="ur10e", tool_direction=td2))
    assert o2["errors"] and "margin_deg not known" in o2["errors"][0][1]
    assert [c.limit_deg for c in o2["cones"]] == [90.0, 60.0]


# ------------------------------------------------------------------ case 10: not known
def test_missing_values_refuse_with_not_known(part, tools):
    """Case 10: a fence without its height and a dress-pack capsule without its radius: "not known", left out of
    the cell (never a substitute), an error in the plan and a refused post."""
    bodies = [{"name": "north", "type": "fence", "shape": "fence", "footprint_mm": [[-1000, 1200], [1500, 1200]],
               "base_z_mm": 0, "panel_thickness_mm": 40, "clearance_mm": 50, "source": "drawing"},
              {"name": "pack", "type": "dress_pack", "shape": "capsule", "a_mm": [0, 0, 1500], "b_mm": [0, 0, 2000],
               "clearance_mm": 0, "source": "drawing"}]
    st = program.Station(robot="ur10e", enclosure={"bodies": bodies})
    s = enclosure.settings(st)
    texts = [t for _, t in s["errors"]]
    assert any("'north': height_mm not known" in t for t in texts)
    assert any("'pack': radius_mm not known" in t for t in texts)
    assert s["obstacles"] == [] and not [o for o in cellscene.station_obstacles(st)[0] if o["name"].startswith("encl")]
    prog = program.Program("J", [program.Step("movej", {"joints": [0.0, -90.0, 90.0, -90.0, -90.0, 0.0]})])
    st.programs = [prog]                     # the program of the station (the C9 station key holds it)
    ex = program.expand(st, program.load_robot("ur10e"), prog, tools, part, q0=HOME)
    assert any("not known" in e for e in ex.errors)
    with pytest.raises(program.PostRefused) as e:
        program.gate_records(st, ex, allow_no_collisions=True, cable_sim_only=True)
    assert "not known" in str(e.value)


# ------------------------------------------------------------------ case 12: drift beyond a narrow cone
def test_a_tilt_beyond_a_narrow_cone_names_the_cone_and_the_route_keeps_it():
    """Case 12: a 20 deg tilt in a 15 deg cell cone: the cone, not the rule, is the binding limit and the text says
    so; the rule alone passes it; the linear route between the two keeps the cone."""
    r = _robot(_tcp(150.0))
    A = _down_pose([0.55, 0.15, 0.25])
    qa, _ = r.solve_pose(A, HOME)
    B = _down_pose([0.50, 0.10, 0.25], tilt=axis_angle([1.0, 0.0, 0.0], math.radians(20.0)))
    qb, ok = r.solve_pose(B, qa)
    assert ok
    c15 = cone(15.0)
    recs = _recs(r.tcp_offset, ("movej", qa), ("movej", qb))
    with upright.using((upright.RULE, c15)):
        sc = upright.scan_records(r, recs)
        assert sc["bad"] and sc["bad"][0]["cone"] == c15
        assert "cell limit 15 deg (cone 'Tool down')" in upright.describe(sc["bad"][0])
        assert upright.home_direction() @ DOWN == pytest.approx(1.0)
    assert upright.scan_records(r, recs, cones=(upright.RULE,))["bad"] == []


def test_the_route_turns_the_tool_to_the_cone_axis_at_the_safe_points():
    """Facing forward, 45 deg below horizontal, 30 deg half-angle: straight down is outside the cone, so the
    replacement turns the tool to the cone's axis at the safe points."""
    td = {"cone": {"name": "Forward", "preset": "facing_forward", "tip_deg": 45.0, "half_angle_deg": 30.0,
                   "source": W}}
    st = program.Station(robot="ur10e", tool_direction=td)
    o = enclosure.orientation_limits(st)
    ax = np.array([math.cos(math.radians(45)), 0.0, -math.sin(math.radians(45))])
    assert o["errors"] == [] and np.allclose(o["cones"][1].axis, ax)
    r = _robot(_tcp(150.0))
    P = np.eye(4)
    P[:3, :3] = axis_angle([0.0, 1.0, 0.0], math.radians(-30.0)) @ np.diag([1.0, -1.0, -1.0])
    P[:3, 3] = [0.6, 0.1, 0.3]
    q, ok = r.solve_pose(P, HOME)
    assert ok
    with upright.limits_of(st):
        A, _ = upright.route_poses(r, q, q, st.work_frame(), 300.0, 20.0)
    assert np.allclose(A[-1][:3, 2], ax, atol=1e-9)


# ------------------------------------------------------------------ case 13: a longer tool
def test_a_longer_tool_moves_the_tcp_spheres_into_a_zone():
    """Case 13: the same joints with a 150 mm and then a 400 mm tool: the TCP sphere enters a keep-out zone below
    the short tool's tip only after the change."""
    r = _robot()
    tip = (r.link_transforms(HOME)["tool0"] @ _tcp(150.0))[:3, 3] * 1000.0
    zone = {"name": "rack", "kind": "keep_out", "shape": "box", "size_mm": [200, 200, 100],
            "origin": {"xyz": [tip[0], tip[1], tip[2] - 200.0], "rpy": [0, 0, 0]}, "source": W}
    tm = {"spheres": [{"frame": "tcp", "xyz_mm": [0, 0, 0], "radius_mm": 20}], "source": W}
    st = program.Station(robot="ur10e", enclosure={"zones": [zone], "tool_model": tm})
    recs = _recs(_tcp(150.0), ("movej", HOME)) + [post.Rec("tool", {"id": "L", "tcp": _tcp(400.0).tolist()}),
                                                   post.Rec("movej", {"q": HOME.tolist()})]
    v = enclosure.check_zones(r, recs, enclosure.settings(st))
    assert [x["move_index"] for x in v] == [3] and v[0]["state"] == "violation" and v[0]["measured"] < 0


# ------------------------------------------------------------------ the owner's rule-off decisions
def test_the_rule_is_turned_off_only_by_name_with_a_reason_and_then_needs_a_cone(part, tools):
    st = program.Station(robot="ur10e")
    st.tool_direction = {"default_rule": {"off": True}}
    o = enclosure.orientation_limits(st)
    assert o["rule_on"] and o["cones"] == (upright.RULE,) and "without a written reason" in o["errors"][0][1]
    st.tool_direction = {"cone": {"name": "Up", "preset": "upward_milling", "half_angle_deg": 60.0, "source": W}}
    o = enclosure.orientation_limits(st)
    assert any("only allowed with the tool-upright rule turned off" in t for _, t in o["errors"])
    st.tool_direction = {"default_rule": {"off": True, "reason": "inverted mounting, underside milling"}}
    o = enclosure.orientation_limits(st)
    assert not o["rule_on"] and o["cones"] == () and o["cone_required"] and o["errors"] == []
    st2, robot, ex = _raster(0.0, part, tools, tool_direction=copy.deepcopy(st.tool_direction))
    assert {"UPRIGHT_RULE_OFF", "CONE_REQUIRED"} <= {i.code for i in ex.typed_issues}
    with pytest.raises(program.PostRefused) as e:
        program.gate_records(st2, ex, allow_no_collisions=True)
    assert "a cone is required" in str(e.value)
    head = [x.data["text"] for x in program.gate_records(st2, ex, allow_no_collisions=True, cable_sim_only=True)
            if x.kind == "comment"]
    assert any("TOOL-UPRIGHT RULE OFF" in t and "underside milling" in t for t in head)
    assert any(t.startswith("SIMULATION ONLY") and "tool-direction cone" in t for t in head)
    from lithocam.studio import sheet
    assert "OFF (owner's reason: inverted mounting, underside milling)" in sheet.setup_sheet(st2, ex)
    # with the upward cone entered, it is the only limit
    st.tool_direction["cone"] = {"name": "Up", "preset": "upward_milling", "half_angle_deg": 60.0, "source": W}
    o = enclosure.orientation_limits(st)
    assert [c.name for c in o["cones"]] == ["cone 'Up'"] and not o["cone_required"] and o["errors"] == []


def test_problems_records_and_the_gate_for_a_zone_entered_by_a_link(part, tools):
    """A movej whose tool sphere passes through a keep-out zone between its ends: a ZONE_VIOLATION error with the
    record's fields; the post gate refuses it, and also refuses a crafted record list without the plan's records."""
    r = _robot(program.Station(robot="ur10e").tool_tcp(tools["W7"]))
    qb = HOME.copy()
    qb[0] = math.radians(60.0)
    mid = HOME.copy()
    mid[0] = math.radians(30.0)
    p = (r.tcp(mid))[:3, 3] * 1000.0
    zone = {"name": "duct drop", "kind": "keep_out", "shape": "box", "size_mm": [80, 80, 80],
            "origin": {"xyz": p.tolist(), "rpy": [0, 0, 0]}, "source": "drawing"}
    tm = {"spheres": [{"frame": "tcp", "xyz_mm": [0, 0, 0], "radius_mm": 10}], "source": "drawing"}
    st = program.Station(robot="ur10e", enclosure={"zones": [zone], "tool_model": tm})
    prog = program.Program("Z", [program.Step("set_tool", {"tool": "W7"}),
                                 program.Step("movej", {"joints": np.degrees(HOME).tolist()}),
                                 program.Step("movej", {"joints": np.degrees(qb).tolist()})])
    st.programs = [prog]                     # the program of the station (the C9 station key holds it)
    ex = program.expand(st, program.load_robot("ur10e"), prog, tools, part, q0=HOME)
    z = [i for i in ex.typed_issues if i.code == "ZONE_VIOLATION"]
    assert z and z[0].severity == "error" and "duct drop" in z[0].message
    rec = next(x for x in ex.stats["limits"]["records"] if x["limit_kind"] == "zone")
    for k in ("move_index", "step", "link_role", "parameter", "limit_source", "pair", "measured", "limit", "margin",
              "state", "certificate"):
        assert k in rec
    assert rec["first"] and rec["certificate"].startswith("joint-sum bound") and rec["link_role"] == "transit"
    with pytest.raises(program.PostRefused) as e:
        program.gate_records(st, ex, allow_no_collisions=True, cable_sim_only=True)
    assert "duct drop" in str(e.value)
    clean = dataclasses.replace(ex, errors=[], typed_issues=[], stats={})
    with pytest.raises(program.PostRefused) as e:
        program.gate_records(st, clean, allow_no_collisions=True, cable_sim_only=True)
    assert "enter a zone" in str(e.value)
