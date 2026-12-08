# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Enclosure and cone fix round 1 (handoffs/enclosure_cone_audit.md): driven-table links keep the enclosure bodies'
clearance, the body report's swept check in pieces with a displacement bound and the station's class clearances, the
controller cone's source, zone proofs on linear moves, the elbow, keep-in boxes and capsule shafts, an upward cone in
the unwind and gate checks, and the post validator checking the cell's cones, zones and enclosure bodies on the posted
records. Every enclosure value here is EXAMPLE data."""
import copy
import math

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import cellscene, post  # noqa: E402
from lithocam.studio import enclosure, link_limits as LL, program, upright  # noqa: E402
from lithocam.studio import post_validator as PV  # noqa: E402
from lithocam.studio.kinematics import axis_angle  # noqa: E402
from cable_example import example_cable  # noqa: E402

HOME = np.asarray(program.HOME["ur10e"], float)
W = "EXAMPLE"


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
    """tool record, then (kind, q[, pose[, extra data]]) motions."""
    out = [post.Rec("tool", {"id": "T", "tcp": np.asarray(tcp, float).tolist()})]
    for m in moves:
        if isinstance(m, post.Rec):
            out.append(m)
            continue
        d = {"q": np.asarray(m[1], float).tolist()}
        if len(m) > 2 and m[2] is not None:
            d["pose"] = np.asarray(m[2], float).tolist()
        if len(m) > 3:
            d.update(m[3])
        out.append(post.Rec(m[0], d))
    return out


def _seg(Q, step=0):
    Q = np.asarray(Q, float)
    return program.Segment(step, "t", Q, np.zeros(len(Q), bool), np.ones(len(Q), bool), np.zeros((len(Q), 3)))


def _backend(st):
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import planner
    be = planner.make_backend(st, program.CELLS)
    if be is None:
        pytest.skip("collision checks need tesseract-robotics")
    be.set_tool_mode("spindle")
    errs, _ = cellscene.prepare(be, st)
    assert errs == [], errs
    return be


def _box(name, typ, centre_mm, size_mm, clearance=0.0, source=W):
    return {"name": name, "type": typ, "shape": "box", "size_mm": list(size_mm),
            "origin": {"xyz": list(centre_mm), "rpy": [0, 0, 0]}, "clearance_mm": clearance, "source": source}


def _down(xyz, tilt_deg=0.0, about=(1.0, 0.0, 0.0)):
    T = np.eye(4)
    T[:3, :3] = axis_angle(list(about), math.radians(tilt_deg)) @ np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = xyz
    return T


def _zone_box(name, centre_m, size_mm, kind="keep_out"):
    return {"name": name, "kind": kind, "shape": "box", "size_mm": list(size_mm),
            "origin": {"xyz": (np.asarray(centre_m, float) * 1000.0).tolist(), "rpy": [0, 0, 0]}, "source": W}


# ------------------------------------------------------------------ driven-table links keep the bodies' clearance
def _e1_station(**kw):
    return program.Station(robot="ur10e", work_xyz=[0.8, 0.0, 0.2],
                           turntable={"diameter": 0.8, "height": 0.04, "driven": "e1", "e1_limits_deg": [-360, 360],
                                      "e1_speed_deg_s": 30, "e1_max_step_deg": 10}, **kw)


def test_a_table_driven_as_e1_keeps_each_enclosure_body_clearance():
    """A splash wall 50 mm beyond the rim of a table driven as E1: with the wall's clearance 100 mm the table is in
    collision with it (a pair margin of the driven link), with 40 mm it is not (robot.Cell.pair_margins)."""
    out = []
    for clr in (100.0, 40.0):
        wall = _box("splash", "splash_wall", [800 + 400 + 50 + 10, 0, 200], [20, 800, 300], clr)
        be = _backend(_e1_station(enclosure={"bodies": [wall]}))
        cell = be.cell
        assert "turntable_e1_link" in cell.driven_links()
        assert cell.pair_margins().get(("turntable_e1_link", "encl_splash_wall_splash")) == clr
        out.append(cell.in_collision(HOME, ext=[0.0]))
        recs = enclosure.body_report(be, [program.Segment(0, "t", HOME[None], np.zeros(1, bool), np.ones(1, bool),
                                                          np.zeros((1, 3)), e1=np.zeros(1))],
                                     enclosure.settings(_e1_station(enclosure={"bodies": [wall]})))
        out.append(any(r["pair"][0] == "turntable_e1_link" and r["state"] == "violation" for r in recs))
    assert out == [True, True, False, False]


# ------------------------------------------------------------------ the body report between samples, its gaps
def _outer_post():
    r = _robot()
    q0 = HOME.copy()
    q0[0] = 0.0
    p = r.link_transforms(q0)["tool0"][:3, 3] * 1000.0
    return q0, _box("post", "load_station", [p[0] * 1.08, p[1] * 1.08, 1000], [40, 40, 2000])


def test_the_body_report_finds_an_outer_arc_post_between_two_samples():
    """J1 from -35 to +35 deg: both samples clear of a post on the outer arc at 0 deg, the pieces of at most 2 deg
    with the displacement bound find it (one unsplit cast cuts the chord inside the arc and missed it)."""
    q0, body = _outer_post()
    st = program.Station(robot="ur10e", enclosure={"bodies": [body]})
    be = _backend(st)
    qa, qb = q0.copy(), q0.copy()
    qa[0], qb[0] = math.radians(-35), math.radians(35)
    assert be.cell.in_collision(q0) and not be.cell.in_collision(qa) and not be.cell.in_collision(qb)
    recs = enclosure.body_report(be, [_seg([qa, qb])], enclosure.settings(st))
    assert recs and all(r["state"] == "violation" and r["certificate"].startswith("swept") for r in recs)
    bc = enclosure.BodyCheck(be, enclosure.settings(st))
    assert bc.ok and 0.0 < bc.dev_mm < 5.0 and bc.contact(np.array([qa, qb]))
    assert not bc.contact(np.array([qa, qa + 1e-4]))


def test_the_body_report_keeps_the_station_body_clearance():
    """A rack 0.3 m beyond the tool with its own clearance 0: no record; with Station.body_clearance 400 mm for the
    spindle and the arm (pedestal-class obstacles, as the cell's pair margins) the sample is a violation."""
    rack = _box("rack", "tool_rack", [1150, 174, 600], [200, 400, 600], 0.0)
    n = []
    for bcl in (None, {"arm": 400, "spindle": 400}):
        st = program.Station(robot="ur10e", enclosure={"bodies": [copy.deepcopy(rack)]}, body_clearance=bcl)
        be = _backend(st)
        recs = enclosure.body_report(be, [_seg([HOME])], enclosure.settings(st))
        n.append(sorted({(r["certificate"], r["limit"]) for r in recs if r["state"] == "violation"}))
    assert n[0] == [] and n[1] == [("sampled", 400.0)]


# ------------------------------------------------------------------ the controller cone
def test_the_controller_cone_source_is_one_of_the_sources_and_the_header_says_the_clamped_angle():
    def ctl(src, half=40.0):
        td = {"controller": {"maker": "UR", "function": "Tool Direction", "axis": [0, 0, -1], "half_angle_deg": half,
                             "margin_deg": 5.0, "source": src}}
        return program.Station(robot="ur10e", tool_direction=td)
    for src in ("example", "made_up", ""):
        o = enclosure.orientation_limits(ctl(src))
        assert o["errors"] and ("not one of" in o["errors"][0][1] or "source not known" in o["errors"][0][1])
        assert [c.source for c in o["cones"]] == ["global rule"]
        why, place, _, _ = enclosure.gate(ctl(src), None, True)
        assert why and "not complete" in why and place == ("station", {"name": "tool_direction"})
    o = enclosure.orientation_limits(ctl("EXAMPLE"))
    assert o["errors"] == [] and o["example"] == ["controller cone"]
    o = enclosure.orientation_limits(ctl("controller screen", 120.0))
    assert [c.limit_deg for c in o["cones"]] == [90.0, 90.0]
    assert any("planned at 90 deg" in ln for ln in o["lines"]) and not any("115" in ln for ln in o["lines"])


def test_a_cell_cone_wider_than_90_deg_is_an_error_and_bad_entries_never_raise():
    for half, ok in ((120.0, False), (90.0, True), (0.0, False)):
        td = {"cone": {"name": "c", "preset": "tool_down", "half_angle_deg": half, "source": W}}
        o = enclosure.orientation_limits(program.Station(robot="ur10e", tool_direction=td))
        assert (o["errors"] == []) is ok, (half, o["errors"])
    for td in ({"cone": 5}, {"controller": "x"}, {"default_rule": "off"}):
        o = enclosure.orientation_limits(program.Station(robot="ur10e", tool_direction=td))
        assert o["errors"] and o["rule_on"] and o["cones"] == (upright.RULE,)
    plane = {"name": "z", "kind": "keep_out", "shape": "plane", "point_mm": [0, 0, 0], "normal": [0, 0, 1],
             "source": W}
    fence0 = {"name": "f", "type": "fence", "shape": "fence", "footprint_mm": [[0, 0], [0, 0]], "height_mm": 100,
              "base_z_mm": 0, "panel_thickness_mm": 10, "clearance_mm": 0, "source": W}
    for enc in ({"zones": 5}, {"bodies": 7}, {"zones": [plane], "tool_model": {"spheres": [5], "source": W}},
                {"bodies": [fence0]}):
        s = enclosure.settings(program.Station(robot="ur10e", enclosure=enc))
        assert s["errors"], enc


# ------------------------------------------------------------------ zones: linear moves, the elbow, keep-in, shafts
# the cell's wrist cable window, entered as a user does (Station.cable_allowance, a 720 deg measured wrist window):
# the IK seeded at HOME returns wrists with |axis 4 + axis 6| up to about 217 deg, past the suggested 180 deg window
# the validator applies first when none is entered (limit_refusal, since the cable merge); these tests are about the
# cones, zones and turns in place behind it
WIDE_WRIST = {"wrist": {"measured_deg": 720.0, "date": "TEST fixture entered by the test, not the value of any cell"},
              "table": {"no_cable": True, "turned_by": "operator"}}


def _linear_pair(r):
    A = _down([0.55, 0.25, 0.25])
    B = _down([0.55, -0.25, 0.25])
    qa, oka = r.solve_pose(A, HOME)
    qb, okb = r.solve_pose(B, qa)
    assert oka and okb
    return A, B, qa, qb


def test_a_linear_move_through_a_keep_out_box_is_a_zone_violation_on_the_tcp():
    """M07b: the TCP of a movel (with its pose) crosses a keep-out box between two clear ends: the Cartesian bound
    finds it; the same move ending short of the box is clear."""
    r = _robot(_tcp(150.0))
    A, B, qa, qb = _linear_pair(r)
    zone = _zone_box("drop", [0.55, 0.0, 0.25], [60, 60, 60])
    tm = {"spheres": [{"frame": "tcp", "xyz_mm": [0, 0, 0], "radius_mm": 10}], "source": W}
    s = enclosure.settings(program.Station(robot="ur10e", enclosure={"zones": [zone], "tool_model": tm}))
    v = enclosure.check_zones(r, _recs(r.tcp_offset, ("movej", qa), ("movel", qb, B)), s)
    assert v and v[0]["state"] == "violation" and v[0]["certificate"].startswith("Cartesian bound")
    assert 0.3 < v[0]["parameter"] < 0.7
    C = _down([0.55, 0.1, 0.25])
    qc, ok = r.solve_pose(C, qa)
    assert ok and enclosure.check_zones(r, _recs(r.tcp_offset, ("movej", qa), ("movel", qc, C)), s) == []


def test_the_elbow_on_a_linear_move_is_checked_between_its_ends():
    """M08: a keep-out box where the elbow (a forearm_link sphere) passes in the middle of a movel, not at its ends:
    a violation from the IK samples and the joint-sum bound."""
    from lithocam.studio.analytic_ik import solve_path
    r = _robot(_tcp(150.0))
    A, B = _down([0.35, 0.2, 0.2]), _down([0.95, 0.2, 0.2])          # a radial move: the elbow lifts and swings
    qa, oka = r.solve_pose(A, HOME)
    qb, okb = r.solve_pose(B, qa)
    assert oka and okb
    Q, ok = solve_path(r, upright._leg(A, B), qa)
    Q = np.asarray(Q, float).reshape(-1, 6)
    mid = r.link_transforms(Q[len(Q) // 2])["forearm_link"][:3, 3]
    ends = [r.link_transforms(q)["forearm_link"][:3, 3] for q in (qa, qb)]
    assert all(np.linalg.norm(e - mid) > 0.1 for e in ends)
    zone = _zone_box("duct", mid, [60, 60, 60])
    tm = {"spheres": [{"frame": "forearm_link", "xyz_mm": [0, 0, 0], "radius_mm": 20, "name": "elbow"}], "source": W}
    s = enclosure.settings(program.Station(robot="ur10e", enclosure={"zones": [zone], "tool_model": tm}))
    v = enclosure.check_zones(r, _recs(r.tcp_offset, ("movej", qa), ("movel", qb, B)), s)
    assert v and v[0]["pair"] == ["elbow", "duct"] and v[0]["certificate"] == "IK samples and joint-sum bound"


def test_a_joint_move_arcing_out_of_a_keep_in_box_is_a_violation():
    """M09: a J1 swing from -30 to +30 deg with the TCP inside a keep-in box at both ends; the arc bulges out of the
    box's far face in the middle."""
    r = _robot(_tcp(150.0))
    q0 = HOME * np.array([0, 1, 1, 1, 1, 1])
    p0 = r.tcp(q0)[:3, 3]
    phi0 = math.atan2(p0[1], p0[0])                 # the TCP's polar angle at J1 = 0 (the shoulder offset)
    qa, qb, qm = q0.copy(), q0.copy(), q0.copy()
    qa[0], qb[0], qm[0] = math.radians(-30) - phi0, math.radians(30) - phi0, -phi0
    pm = r.tcp(qm)[:3, 3]                           # the middle of the arc, on +x
    R = float(np.hypot(p0[0], p0[1]))
    assert abs(pm[1]) < 1e-9 and abs(pm[0] - R) < 1e-9
    x0 = R * math.cos(math.radians(30))
    assert R - x0 > 0.05
    zone = {"name": "work", "kind": "keep_in", "shape": "box", "size_mm": [100.0, 2000.0 * R, 2000.0],
            "origin": {"xyz": [1000.0 * (x0 - 0.02), 0.0, 1000.0 * float(pm[2])], "rpy": [0, 0, 0]}, "source": W}
    tm = {"spheres": [{"frame": "tcp", "xyz_mm": [0, 0, 0], "radius_mm": 10}], "source": W}
    s = enclosure.settings(program.Station(robot="ur10e", enclosure={"zones": [zone], "tool_model": tm}))
    assert enclosure.zone_value(s["zones"][0], r.tcp(qa)[:3, 3][None])[0] > 0.01
    v = enclosure.check_zones(r, _recs(r.tcp_offset, ("movej", qa), ("movej", qb)), s)
    assert v and v[0]["state"] == "violation" and v[0]["certificate"].startswith("joint-sum bound")


def test_a_capsule_shaft_inside_a_keep_out_box_is_a_violation_with_both_ends_clear():
    """M10: a 300 mm capsule along the tool; a keep-out box around its middle, clear of both end spheres."""
    r = _robot(_tcp(150.0))
    P = r.tcp(HOME)
    mid = P[:3, :3] @ np.array([0.0, 0.0, -0.15]) + P[:3, 3]
    zone = _zone_box("hood", mid + P[:3, :3] @ np.array([0.015, 0.0, 0.0]), [20, 20, 20])
    tm = {"capsules": [{"frame": "tcp", "a_mm": [0, 0, -300], "b_mm": [0, 0, 0], "radius_mm": 10}], "source": W}
    s = enclosure.settings(program.Station(robot="ur10e", enclosure={"zones": [zone], "tool_model": tm}))
    z = s["zones"][0]
    ends = [P[:3, :3] @ np.array([0.0, 0.0, c]) + P[:3, 3] for c in (-0.3, 0.0)]
    assert float(np.min(enclosure.zone_value(z, np.array(ends)))) > 0.05
    v = enclosure.check_zones(r, _recs(r.tcp_offset, ("movej", HOME)), s)
    assert v and v[0]["state"] == "violation" and v[0]["measured"] < 0


def test_a_movec_record_is_not_proven_clear_of_a_zone():
    r = _robot(_tcp(150.0))
    zone = _zone_box("far", [2.0, 2.0, 2.0], [10, 10, 10])
    tm = {"spheres": [{"frame": "tcp", "xyz_mm": [0, 0, 0], "radius_mm": 10}], "source": W}
    s = enclosure.settings(program.Station(robot="ur10e", enclosure={"zones": [zone], "tool_model": tm}))
    v = enclosure.check_zones(r, _recs(r.tcp_offset, ("movej", HOME), ("movec", HOME)), s)
    assert v and v[0]["state"] == "violation" and "not modelled" in v[0]["certificate"]


# ------------------------------------------------------------------ an upward cone: the unwind and the gate
UP_TD = {"default_rule": {"off": True, "reason": "inverted mounting, underside milling"},
         "cone": {"name": "Up", "preset": "upward_milling", "half_angle_deg": 60.0, "source": W}}


def _upward_move(st):
    """At the unwind pose with the tool turned straight up (axis 5 half a turn), the spindle running, a non-cutting
    joint move of axis 1 (the configuration kept; owner 2026-12-06: no configuration change in a program)."""
    r = _robot(_tcp(150.0))
    q = np.radians(st.unwind["pose_deg"])
    q[4] += math.pi
    assert float(r.tcp(q)[2, 2]) > 0.999
    v = q.copy()
    v[0] += 0.1
    vj = LL.limits(st, 6)["vj"]
    return r, _recs(r.tcp_offset, post.Rec("spindle", {"on": True, "rpm": 12000}),
                    ("movej", q, None, {"vj": vj}), ("movej", v, None, {"vj": vj}))


def test_an_upward_cone_holds_in_the_link_gate_and_the_validator():
    """Rule off by name with a reason, an upward cone: a non-cutting joint move with the tool up and the spindle
    running passes link_limits.gate_check and the post validator (the cone, not straight down); with the rule on
    the same records are refused by both."""
    st = program.Station(robot="ur10e", tool_direction=copy.deepcopy(UP_TD))
    example_cable(st)
    r, recs = _upward_move(st)
    assert LL.gate_check(st, recs, r) is None
    assert PV.validate(st, recs, r, require_swept=False) is None
    on = program.Station(robot="ur10e")
    example_cable(on)
    why = LL.gate_check(on, recs, r)
    assert why is not None and "at or below horizontal" in why[0]
    why = PV.validate(on, recs, r, require_swept=False)
    assert why is not None and "from straight down" in why[0]


def test_the_unwind_turns_the_tool_toward_the_cone_axis():
    """link_limits._down_j5 under an upward cone turns axis 5 to put the tool as near straight up as axis 5 takes
    it (the rule's 'as far down' with the rule on)."""
    st = program.Station(robot="ur10e", tool_direction=copy.deepcopy(UP_TD))
    r = _robot(_tcp(150.0))
    q = HOME.copy()
    q[4] += 0.4
    sweep = np.linspace(-2 * math.pi, 2 * math.pi, 2001)

    def z_at(v):
        w = q.copy()
        w[4] = v
        return float(r.tcp(w)[2, 2])
    best_up = max(z_at(v) for v in sweep)
    with upright.limits_of(st):
        v = LL._down_j5(r, q, None)
    assert z_at(v) >= best_up - 1e-6
    v_down = LL._down_j5(r, q, None)
    assert z_at(v_down) <= min(z_at(x) for x in sweep) + 1e-6


# ------------------------------------------------------------------ the post validator: cones, zones, bodies
def _cut_then_turn(final_deg):
    """A cut at 40 deg tilt, the spindle stopped, a 20 mm retract along the tool axis, a turn in place to final_deg."""
    r = _robot(_tcp(150.0))
    P0 = _down([0.6, 0.1, 0.3], 40.0)
    P1 = P0.copy()
    P1[:3, 3] = P0[:3, 3] + P0[:3, 0] * 0.03
    P2 = P1.copy()
    P2[:3, 3] = P1[:3, 3] - P0[:3, 2] * 0.02
    P3 = _down(P2[:3, 3], final_deg)
    qs, q = [], HOME
    for P in (P0, P1, P2, P3):
        q, ok = r.solve_pose(P, q)
        assert ok
        qs.append(q)
    st = program.Station(robot="ur10e", work_xyz=[0.6, 0.1, 0.3], approach_mm=20.0,
                         cable_allowance=copy.deepcopy(WIDE_WRIST),
                         stock={"xmin": -60.0, "xmax": 60.0, "ymin": -60.0, "ymax": 60.0, "zmin": -60.0, "zmax": 5.0})
    recs = _recs(r.tcp_offset, post.Rec("spindle", {"on": True, "rpm": 12000}), ("movej", qs[0]),
                 ("movel", qs[1], P1, {"cut": True, "v": 0.02}), post.Rec("spindle", {"on": False}),
                 ("movel", qs[2], P2), ("movel", qs[3], P3))
    return st, r, recs


def test_the_validator_refuses_a_last_turn_in_place_that_ends_above_horizontal():
    """Audit 3.1: after the retract a turn in place to 110 deg (scan_records still passes it: the upright scope is
    frozen); the validator refuses its end. To 60 deg it passes."""
    st, r, recs = _cut_then_turn(110.0)
    rows, _ = PV.walk(st, recs, r)
    assert [x["cut"] for x in rows] == [False, True, False, False]
    why = PV.validate(st, recs, r, require_swept=False)
    assert why is not None and "a turn in place after a retract ends" in why[0] and "110.0 deg" in why[0]
    st, r, recs = _cut_then_turn(60.0)
    assert PV.validate(st, recs, r, require_swept=False) is None


def test_the_validator_holds_the_cell_cone_on_the_posted_records():
    """A 15 deg cell cone: a non-cutting linear move tilting the tool 20 deg passes the rule alone and is refused
    under the station's cone, named."""
    r = _robot(_tcp(150.0))
    A, B = _down([0.55, 0.15, 0.25]), _down([0.5, 0.1, 0.25], 20.0)
    qa, _ = r.solve_pose(A, HOME)
    qb, ok = r.solve_pose(B, qa)
    assert ok
    recs = _recs(r.tcp_offset, ("movej", qa), ("movel", qb, B))
    plain = program.Station(robot="ur10e", cable_allowance=copy.deepcopy(WIDE_WRIST))
    assert PV.validate(plain, recs, r, require_swept=False) is None
    st = program.Station(robot="ur10e", tool_direction={"cone": {"name": "Tool down", "preset": "tool_down",
                                                                 "half_angle_deg": 15.0, "source": W}},
                         cable_allowance=copy.deepcopy(WIDE_WRIST))
    why = PV.validate(st, recs, r, require_swept=False)
    assert why is not None and "cone 'Tool down'" in why[0] and "limit 15 deg" in why[0]


def test_the_validator_checks_the_zones_on_the_posted_records():
    r = _robot(_tcp(150.0))
    A, B, qa, qb = _linear_pair(r)
    tm = {"spheres": [{"frame": "tcp", "xyz_mm": [0, 0, 0], "radius_mm": 10}], "source": W}
    st = program.Station(robot="ur10e", enclosure={"zones": [_zone_box("drop", [0.55, 0.0, 0.25], [60, 60, 60])],
                                                   "tool_model": tm}, cable_allowance=copy.deepcopy(WIDE_WRIST))
    recs = _recs(r.tcp_offset, ("movej", qa), ("movel", qb, B))
    why = PV.validate(st, recs, r, require_swept=False)
    assert why is not None and "enter a zone" in why[0] and "drop" in why[0]


def test_the_validator_needs_the_enclosure_body_result_of_every_posted_motion():
    """The swept pass writes each motion's enclosure-body result on its record (keyed): a J1 swing through a 5 mm
    fence panel is refused, a clear motion passes, a missing or stale result is refused (fail closed)."""
    panel = {"name": "panel", "type": "fence", "shape": "fence", "footprint_mm": [[300, 0], [950, 0]],
             "height_mm": 600, "base_z_mm": 450, "panel_thickness_mm": 5, "clearance_mm": 0, "source": W}
    st = program.Station(robot="ur10e", enclosure={"bodies": [panel]})
    be = _backend(st)
    r = _robot()
    qa, qb = HOME.copy(), HOME.copy()
    qa[0], qb[0] = math.radians(-40), math.radians(40)
    qc = qa.copy()
    qc[0] = math.radians(-60)
    bad = _recs(_tcp(150.0), ("movej", qa), ("movej", qb))
    good = _recs(_tcp(150.0), ("movej", qa), ("movej", qc))
    why = PV.validate(st, copy.deepcopy(good), r, require_swept=False)
    assert why is not None and "no enclosure-body check" in why[0]
    out = PV.swept_pass(st, bad, r, be)
    assert out["encl_checked"] == 2 and out["encl_hits"] == [2]
    why = PV.validate(st, bad, r, require_swept=False)
    assert why is not None and "nearer an enclosure body" in why[0]
    out = PV.swept_pass(st, good, r, be)
    assert out["encl_hits"] == [] and PV.validate(st, good, r, require_swept=False) is None
    good[2].data["q"] = (np.asarray(good[2].data["q"]) + [0.01, 0, 0, 0, 0, 0]).tolist()
    why = PV.validate(st, good, r, require_swept=False)
    assert why is not None and "no enclosure-body check" in why[0]
