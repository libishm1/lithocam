# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Link-move limits per cell, the controlled unwind and the approach and retract of an undercut (studio.link_limits,
studio.upright; owner 2026-12-05). The reference case is the studio's built-in dome example on the UR10e
(app._demo_five_axis), which ended with a free unwinding swing back to HOME."""
import dataclasses
import math

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import post  # noqa: E402
from lithocam.studio import cam, link_limits as LL, program, upright  # noqa: E402

HOME_UR = [math.degrees(v) for v in program.HOME["ur10e"]]
# EXAMPLE cell data for these tests, not a measurement of any cell
LIMITS = {"joint_speed_pct": 25.0, "max_travel_deg": 90.0, "note": "EXAMPLE"}
UNWIND = {"pose_deg": HOME_UR, "spindle_rundown_s": 10.0, "note": "EXAMPLE"}
FIELDS = dict(safe_height_mm=150.0, approach_mm=20.0, link_limits=LIMITS, unwind=UNWIND)
# the demo's dome turns the wrist past the 180 deg cable simulation placeholder (its 5-axis surfacing): the EXAMPLE wide
# dressing (tests/cable_example.py) for the fixture, which is about the unwind, not the cable allowance
from cable_example import EXAMPLE_CABLE_WIDE  # noqa: E402
FIELDS_CABLE = dict(FIELDS, cable_allowance=EXAMPLE_CABLE_WIDE)


@pytest.fixture(scope="module")
def tools():
    return {t.id: t for t in list(lc.stone_tool_library().tools) + list(lc.wood_tool_library().tools)}


def demo_five_axis(tools, **kw):
    """The studio's built-in example (app._demo and app._demo_five_axis), headless: a dome roughed, rastered and
    surfaced 5-axis on the UR10e, from HOME back to HOME."""
    n, size, h = 30, 120.0, 25.0
    xs = np.linspace(-size / 2, size / 2, n + 1)
    Z = lambda x, y: h * max(0.0, 1 - (x * x + y * y) / (size / 2) ** 2) + 5.0   # noqa: E731
    tris = []
    for i in range(n):
        for j in range(n):
            a, b = (xs[i], xs[j], Z(xs[i], xs[j])), (xs[i + 1], xs[j], Z(xs[i + 1], xs[j]))
            c, d = (xs[i + 1], xs[j + 1], Z(xs[i + 1], xs[j + 1])), (xs[i], xs[j + 1], Z(xs[i], xs[j + 1]))
            tris += [(a, b, c), (a, c, d)]
    tris = np.array(tris)
    st = program.Station(robot="ur10e", **kw)
    st.stock = cam.stock_box(tris, 5.0)
    st.stock["zmin"] = 0.0
    # since 2026-12-06 (owner: home in the work configuration) the example runs from and to an EXAMPLE home in the
    # configuration it cuts in (0, as app.DEMO_HOME_CODE), its unwind pose there too; HOME (configuration 7) would
    # need a configuration change, refused
    LL.set_example_home(st, program.load_robot("ur10e"), 0, unwind=False)
    if st.unwind is not None:
        st.unwind = dict(st.unwind, pose_deg=list(st.home["joints_deg"]))
    home = list(st.home["joints_deg"])
    ball = next(t for t in tools.values() if t.kind == lc.ToolKind.BallEndMill and 4 <= t.diameter <= 12)
    prog = program.Program("Main", [
        program.Step("set_tool", {"tool": "W7"}), program.Step("movej", {"joints": home}),
        program.Step("rough_plane", {"tool": "W2", "stepdown": 8.0, "stepover": 4.0, "allowance": 1.0, "feed": 600.0}),
        program.Step("raster", {"tool": "W7", "stepover": 2.0, "feed": 600.0}),
        program.Step("surfacing5", {"tool": ball.id, "stepover": 4.0, "feed": 600.0}),
        program.Step("movej", {"joints": home})])
    return st, prog, (tris, cam.trimesh(tris))


@pytest.fixture(scope="module")
def demo(tools):
    st, prog, part = demo_five_axis(tools, **FIELDS_CABLE)
    robot = program.load_robot("ur10e")
    return st, robot, program.expand(st, robot, prog, tools, part, q0=st.home_joints(robot.dof))


def _moves(records):
    return [(k, r) for k, r in enumerate(records) if r.kind in ("movej", "movel")]


def test_dome_demo_ends_with_a_controlled_unwind_not_a_free_swing(demo):
    """The reference case: the program's last move back to HOME changed the wrist configuration and unwound the
    wrist in one joint swing (J4 -154.9, J6 -81.7 deg at half speed, commit 9536dc5). Now: spindle stop, run-down,
    retract, the unwind pose, single-axis turns at the link speed, then home; no free unwind is posted.
    Since 2026-12-06 (owner: home in the work configuration) the demo runs from and to its EXAMPLE home in the
    configuration it cuts in: no configuration change anywhere, and the wrist needs no unwind on the way home (the
    controlled unwind's own tests: the crafted records below, test_upright_fix4, test_upright_fix5)."""
    st, robot, ex = demo
    s = ex.stats["link_limits"]
    assert s["unwinds_planned"] == s["unwinds_needed"], ex.messages
    assert not ex.errors, ex.errors[:3]
    from lithocam.studio import post_validator as PV
    assert not PV.transit_config_changes(st, ex.records, robot)
    mv = _moves(ex.records)
    assert np.allclose(np.asarray(mv[-1][1].data["q"]), st.home_joints(6)) and \
        np.allclose(np.asarray(mv[0][1].data["q"]), st.home_joints(6))
    # the gates first, whether an unwind was needed or not (round 6: the early return below skipped them)
    assert not [i for i in ex.typed_issues if i.code in ("UNWIND_REFUSED", "UNWIND_NOT_PLANNED", "LINK_LIMITS",
                                                         "UPRIGHT_LINK_REFUSED")]
    assert LL.gate_check(st, ex.records, robot) is None
    assert upright.gate_check(st, ex.records, robot) is None
    assert PV.validate(st, ex.records, robot, require_swept=False) is None
    if not s["unwinds_needed"]:
        return
    # the last unwind: spindle off, a dwell of the run-down, single-axis turns at the unwind pose, at the link speed
    mv = _moves(ex.records)
    turns = [k for k, r in mv if r.data.get("unwind")]
    assert turns and turns[-1] > mv[-10][0]
    first = turns[0] if len(turns) == 1 else [t for t in turns if t > ex.records.index(next(
        r for r in ex.records[::-1] if r.kind == "spindle" and not r.data.get("on")))][0]
    before = ex.records[:first]
    off = max(k for k, r in enumerate(before) if r.kind == "spindle")
    assert not before[off].data["on"]
    assert sum(r.data.get("seconds", 0.0) for r in before[off:] if r.kind == "dwell") >= UNWIND["spindle_rundown_s"]
    u = np.radians(st.unwind["pose_deg"])
    for k in turns:
        r = ex.records[k]
        prev = next(x for x in ex.records[k - 1::-1] if x.kind in ("movej", "movel"))
        dq = np.abs(np.asarray(r.data["q"]) - np.asarray(prev.data["q"]))
        assert (dq > 1e-6).sum() == 1 and np.allclose(np.asarray(r.data["q"])[:3], u[:3], atol=1e-4)
        assert r.data["vj"] <= LIMITS["joint_speed_pct"] / 100.0 + 1e-12
    # the last move into HOME is no longer a wrist swing over half a turn
    q_end = np.asarray(mv[-1][1].data["q"])
    assert np.allclose(q_end, st.home_joints(6))
    run_start = next(np.asarray(r.data["q"]) for k, r in mv[::-1] if k < turns[-1] and not r.data.get("unwind"))
    assert LL.named_move(run_start, q_end)[0] != "unwind" or turns[-1] > mv[-12][0]


def test_link_speed_and_travel_hold_on_every_link(demo):
    st, robot, ex = demo
    tr = math.radians(LIMITS["max_travel_deg"])
    mv = _moves(ex.records)
    n = 0
    for (ka, a), (kb, b) in zip(mv, mv[1:]):
        if b.kind == "movel" and b.data.get("cut"):
            continue
        n += 1
        assert np.max(np.abs(np.asarray(b.data["q"]) - np.asarray(a.data["q"]))) <= tr + 1e-9, kb
        if b.kind == "movej":
            assert b.data["vj"] <= LIMITS["joint_speed_pct"] / 100.0 + 1e-12, kb
    assert n > 100
    assert ex.stats["link_limits"]["cycle_s"] >= ex.stats["link_limits"]["cycle_s_before_limits"]
    # since 2026-12-06 the demo runs in one configuration from its home and has no link over the travel (its
    # configuration-change unwinds were the long links): a 150 deg axis 1 link from the same home is split, each
    # piece within the travel and at the link speed
    h = st.home_joints(6)
    far = (np.degrees(h) + [150.0, 0, 0, 0, 0, 0]).tolist()
    p2 = program.Program("L", [program.Step("set_tool", {"tool": "W7"}), program.Step("movej", {"joints": far}),
                               program.Step("movej", {"joints": list(st.home["joints_deg"])})])
    lib = {t.id: t for t in list(lc.stone_tool_library().tools) + list(lc.wood_tool_library().tools)}
    ex2 = program.expand(st, robot, p2, lib, q0=h)
    assert ex2.stats["link_limits"]["links_split"] >= 1, ex2.messages[-5:]
    mv2 = _moves(ex2.records)
    assert all(np.max(np.abs(np.asarray(b.data["q"]) - np.asarray(a.data["q"]))) <= tr + 1e-9
               for (_, a), (_, b) in zip(mv2, mv2[1:]))


def _away(recs, st):
    """The last joint move that neither starts nor ends at the unwind pose (axes 1 to 3; since 2026-12-06 the demo's
    unwind pose is its home, where the program ends)."""
    u = np.radians(st.unwind["pose_deg"])
    mv = _moves(recs)
    return max(k for (ka, a), (k, r) in zip(mv, mv[1:]) if r.kind == "movej" and not r.data.get("unwind") and
               np.max(np.abs(np.asarray(a.data["q"])[:3] - u[:3])) > 1e-3 and
               np.max(np.abs(np.asarray(r.data["q"])[:3] - u[:3])) > 1e-3)


def test_post_gate_refuses_links_over_the_limits_and_free_unwinds(demo):
    st, robot, ex = demo
    recs = list(ex.records)
    k = _away(recs, st)
    fast = recs[:k] + [post.Rec("movej", dict(recs[k].data, vj=0.9))] + recs[k + 1:]
    assert "link speed" in LL.gate_check(st, fast, robot)[0]
    q = np.asarray(recs[k].data["q"])
    far = q.copy()
    far[0] += math.radians(120.0)
    long_ = recs[:k + 1] + [post.Rec("movej", {"q": far.tolist(), "vj": 0.2})] + recs[k + 1:]
    assert "link travel" in LL.gate_check(st, long_, robot)[0]
    # a free unwind split into short pieces is still a free unwind
    pieces = [post.Rec("movej", {"q": (q + np.array([0, 0, 0, 0, 0, math.radians(80.0 * j)])).tolist(), "vj": 0.2})
              for j in (1, 2, 3)]
    free = recs[:k + 1] + pieces + recs[k + 1:]
    why = LL.gate_check(st, free, robot)
    assert why is not None and "free joint move unwinds" in why[0]


def _unwind_records(tcp, rundown=10.0):
    """A crafted controlled unwind: spindle stop, run-down, axis 6 turned 270 deg in three pieces at the unwind pose."""
    u = np.radians(UNWIND["pose_deg"])
    recs = [post.Rec("tool", {"id": "W7", "tcp": tcp, "upright": True}), post.Rec("spindle", {"rpm": 9000, "on": True}),
            post.Rec("movej", {"q": u.tolist(), "vj": 0.2}), post.Rec("spindle", {"rpm": 0.0, "on": False}),
            post.Rec("dwell", {"seconds": rundown})]
    for j in (1, 2, 3):
        recs.append(post.Rec("movej", {"q": (u + np.array([0, 0, 0, 0, 0, math.radians(90.0 * j)])).tolist(),
                                       "vj": 0.2, "unwind": True}))
    return recs


def test_post_gate_refuses_an_unwind_without_the_spindle_stop_or_away_from_the_pose(tools):
    robot = program.load_robot("ur10e")
    st = program.Station(robot="ur10e", **FIELDS)
    tcp = st.tool_tcp(tools["W7"]).tolist()
    ok = _unwind_records(tcp)
    assert LL.gate_check(st, ok, robot) is None
    # the spindle stop taken out: the unwind turns run with the spindle on
    no_stop = [r for r in ok if not (r.kind == "spindle" and not r.data["on"])]
    assert "spindle running" in LL.gate_check(st, no_stop, robot)[0]
    # the run-down cut short
    assert "run-down" in LL.gate_check(st, _unwind_records(tcp, rundown=1.0), robot)[0]
    # the cell's unwind pose elsewhere: the same turns are a free unwind away from it
    st2 = dataclasses.replace(st, unwind=dict(UNWIND, pose_deg=[30.0] + HOME_UR[1:]))
    why = LL.gate_check(st2, ok, robot)
    assert why is not None and "away from the cell's unwind pose" in why[0]


def test_limits_not_entered_refuse_a_machine_post(tools):
    st, prog, part = demo_five_axis(tools)
    st.programs = [program.Program("Short", prog.steps[:2] + [prog.steps[3]])]
    st.safe_height_mm, st.approach_mm = 150.0, 20.0
    st.cable_allowance = {"wrist": {"measured_deg": 270.0, "date": "EXAMPLE"}}
    # EXAMPLE body clearance (dev/paged-posts refuses a machine post without it, first): this test is about the link limits
    from cable_example import EXAMPLE_BODY_CLEARANCE
    st.body_clearance = dict(EXAMPLE_BODY_CLEARANCE)
    robot = program.load_robot("ur10e")
    ex = program.expand(st, robot, st.programs[0], tools, part)
    assert ex.stats["link_limits"]["fields_missing"] == ["link_joint_speed", "link_max_travel_deg"]
    with pytest.raises(program.PostRefused) as e:
        program.gate_records(st, ex, allow_no_collisions=True)
    assert e.value.place == ("station", {"name": "link_joint_speed"})
    head = [r.data["text"] for r in program.gate_records(st, ex, allow_no_collisions=True, cable_sim_only=True)
            if r.kind == "comment"]
    assert any(t.startswith("SIMULATION ONLY") and "link_joint_speed" in t for t in head)


def test_a_program_within_the_wrist_allowance_needs_no_unwind(tools):
    """Home taught on the cut's wrist configuration: the raster from home and back needs no unwind (the dome
    example's HOME sits on the other UR wrist configuration than its cuts: that program needs two)."""
    st, prog, part = demo_five_axis(tools, **FIELDS)
    robot = program.load_robot("ur10e")
    first = program.expand(st, robot, program.Program("R", [prog.steps[0], prog.steps[3]]), tools, part)
    q_cut = next(np.asarray(r.data["q"]) for r in first.records if r.kind == "movel" and r.data.get("cut"))
    home2 = np.degrees(q_cut).tolist()
    p2 = program.Program("Raster", [prog.steps[0], program.Step("movej", {"joints": home2}), prog.steps[3],
                                    program.Step("movej", {"joints": home2})])
    ex = program.expand(st, robot, p2, tools, part, q0=q_cut)
    assert ex.stats["link_limits"]["unwinds_needed"] == 0, ex.messages
    assert not [r for r in ex.records if r.data.get("unwind")]
    assert LL.gate_check(st, ex.records, robot) is None

@pytest.mark.parametrize("dialect", ["urscript", "krl", "rapid"])
def test_posted_links_pin_the_planned_arm_configuration(demo, dialect):
    """Every link and unwind move posts with the configuration the planner chose (forum practice: never a Cartesian
    link target the controller re-solves). A planted dropped flag is refused by the read-back."""
    st, robot, ex = demo
    opts = program.post_options("ur10e", dialect)
    recs = _program1(ex.records) if dialect == "rapid" else ex.records
    text = post.write(recs, dialect, allow_unknown_payload=True, max_lines=0, **opts)
    # URScript: a cut's Cartesian movel is checked on the plan's joints with the robot (orchestrator decision
    # 2026-12-07, link_limits.readback_branch); without the robot only a cut's movep reads back
    assert LL.readback_branch(recs, text, dialect, robot=robot if dialect == "urscript" else None) is None
    if dialect == "urscript":       # a link posted as a pose target
        k = text.index("  movel([")
        line = text[k:text.index("\n", k)]
        bad = text.replace(line, "  movel(p[0.5, 0.1, 0.3, 0.0, 3.14, 0.0], a=0.5, v=0.1, r=0.0)", 1)
    elif dialect == "krl":          # a PTP to a Cartesian point without Status and Turn
        k = text.index("  PTP {")
        line = text[k:text.index("\n", k)]
        bad = text.replace(line, "  PTP {X 500.0, Y 100.0, Z 300.0, A 0.0, B 90.0, C 0.0}", 1)
    else:                           # a MoveL whose quadrants were dropped
        import re
        m = re.search(r"MoveL \[\[[^\]]*\], \[[^\]]*\], \[([^\]]*)\]", text)
        g = [int(float(x)) for x in m.group(1).split(",")[:3]]
        wrong = "{}, {}, {}, 0".format(g[0] + 1, g[1], g[2])
        bad = text[:m.start(1)] + wrong + text[m.end(1):]
    assert LL.readback_branch(recs, bad, dialect) is not None
    assert LL.readback_branch(recs, bad, dialect, robot=robot if dialect == "urscript" else None) is not None


def _program1(records):
    """The records with the program named Program1: RAPID refuses the name Main (it clashes with PROC main(), post.py
    RAPID name rule; the docs and examples were renamed Main -> Program1)."""
    out = list(records)
    k = next(i for i, r in enumerate(out) if r.kind == "start")
    out[k] = post.Rec("start", dict(out[k].data, name="Program1"))
    return out


def _tilted_cut_records(robot, tilt_deg=110.0, approach_mm=20.0):
    """A synthetic undercut on the UR10e: a straight cut with the tool tilted tilt_deg from straight down, its
    approach and retract along the tool axis, the turns in place at the approach distance, the transit tool down."""
    from lithocam.studio.analytic_ik import solve_path
    from lithocam.studio.kinematics import axis_angle
    R = axis_angle([0.0, 1.0, 0.0], math.radians(tilt_deg)) @ np.diag([1.0, -1.0, -1.0])
    D = np.diag([1.0, -1.0, -1.0])
    z = R[:, 2]
    p0 = np.array([0.60, 0.0, 0.30])

    def T(Rm, p):
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = Rm, p
        return M
    p_app = p0 - z * approach_mm / 1000.0
    poses = [T(D, p_app + [0, 0, 0.15]), T(D, p_app), T(R, p_app), T(R, p0), T(R, p0 + [0, 0.06, 0]),
             T(R, p0 + [0, 0.06, 0] - z * approach_mm / 1000.0), T(D, p0 + [0, 0.06, 0] - z * approach_mm / 1000.0),
             T(D, p0 + [0, 0.06, 0.15] - z * approach_mm / 1000.0)]
    q0, ok = program.solve_start(robot, poses[0], np.radians(HOME_UR))
    assert ok
    recs = [post.Rec("tool", {"id": "W7", "tcp": robot.tcp_offset.tolist(), "upright": True}),
            post.Rec("movej", {"q": q0.tolist()})]
    q = q0
    for k, P in enumerate(poses[1:], start=1):
        Q, oks = solve_path(robot, [program.interp_pose(poses[k - 1], P, t) for t in np.linspace(0, 1, 40)[1:]], q)
        assert all(oks) and np.max(np.abs(np.diff(np.vstack([q[None], np.asarray(Q)]), axis=0))) < 0.2
        q = np.asarray(Q[-1])
        recs.append(post.Rec("movel", {"q": q.tolist(), "pose": P.tolist(), "v": 50.0, "cut": k == 4}))
    return recs


def test_an_undercut_cut_its_approach_and_retract_post_and_the_transit_reorients_away(tools):
    """A cut tilted 110 deg from straight down (360 deg milling): the cut warns, its approach and retract keep its
    orientation and pass, the turns at the approach distance pass, the transit stays tool down. A transit that keeps
    the tilt (above horizontal) is refused."""
    robot = program.load_robot("ur10e")
    robot.tcp_offset = program.Station(robot="ur10e").tool_tcp(tools["W7"])
    st = program.Station(robot="ur10e", approach_mm=20.0, safe_height_mm=150.0)
    recs = _tilted_cut_records(robot)
    sc = upright.scan_records(robot, recs, 20.0)
    assert sc["inherited"] == 2 and sc["reoriented"] == 2 and not [b for b in sc["bad"] if not b["cut"]], sc
    assert upright.gate_check(st, recs, robot) is None
    # a transit that keeps the cut's tilt (the retract continued up with the tool above horizontal): refused
    T = np.asarray(recs[6].data["pose"])
    T2 = T.copy()
    T2[2, 3] += 0.1
    from lithocam.studio.analytic_ik import solve_path
    Q, _ = solve_path(robot, [program.interp_pose(T, T2, t) for t in np.linspace(0, 1, 30)[1:]],
                      np.asarray(recs[6].data["q"]))
    bad = recs[:7] + [post.Rec("movel", {"q": np.asarray(Q[-1]).tolist(), "pose": T2.tolist(), "v": 50.0})]
    assert "non-cutting" in (upright.gate_check(st, bad, robot) or "")
    # the replacement route from the undercut's end re-orients at the approach distance, not at the stone
    qa = np.asarray(recs[5].data["q"])                  # the cut's end
    qb = np.asarray(recs[1].data["q"])                  # tool down above the start
    route, why = upright.linear_route(robot, qa, qb, np.eye(4), 150.0, 20.0)
    assert route is not None, why
    P0 = np.asarray(robot.tcp(qa))
    first, second = route["recs"][0], route["recs"][1]
    assert np.allclose(first[2][:3, :3], P0[:3, :3], atol=1e-9)                # the retract keeps the tilt
    assert abs(np.linalg.norm(first[2][:3, 3] - P0[:3, 3]) - 0.020) < 1e-9      # by the approach distance
    assert np.allclose(second[2][:3, 3], first[2][:3, 3], atol=1e-12)           # then turns in place
    assert float(upright.angles_deg(second[2][:3, :3])) < 1e-6                  # to straight down


def test_a_linear_move_runs_the_cell_collision_check(tools):
    """The wire-saw agent's finding (2026-12-05): a movel step ran no collision check. A linear move that drives the
    tool holder 30 mm into the work table: on 9536dc5 no sample was flagged (the movej to the same joints was); now
    its samples and the motion between them are checked and the step is an error."""
    pytest.importorskip("tesseract_robotics", reason="the cell's collision check needs Tesseract")
    from lithocam.studio.planner import deferred_backend
    from test_studio_program import dome
    tris = dome()
    part = (tris, cam.trimesh(tris))
    st = program.Station(robot="ur10e", work_xyz=[0.55, 0.15, 0.05], stock=cam.stock_box(tris, 3.0),
                         table={"size_mm": [400.0, 400.0, 40.0], "origin": {"xyz": [0.0, 0.0, -20.0]}})
    robot = program.load_robot("ur10e")
    robot.tcp_offset = st.tool_tcp(tools["W7"])
    W = st.work_frame()
    A = program.down_pose(W, [80.0, 80.0, 80.0])
    B = program.down_pose(W, [80.0, 80.0, st.stock["zmin"] - 60.0])
    qa, ok = program.solve_start(robot, A, np.asarray(program.HOME["ur10e"]))
    assert ok
    prog = program.Program("P", [program.Step("set_tool", {"tool": "W7"}),
                                 program.Step("movej", {"joints": np.degrees(qa).tolist()}),
                                 program.Step("movel", {"pose": B.tolist()})])
    ex = program.expand(st, robot, prog, tools, part, backend=deferred_backend(st, program.CELLS))
    hit = [i for i in ex.typed_issues if i.code == "MOVEL_COLLISION"]
    assert hit and hit[0].step == 2 and hit[0].severity == "error"
    assert sum(int((~s.ok).sum()) for s in ex.segments if s.step == 2) > 0

def test_a_wrist_wind_half_a_turn_either_way_takes_the_wind_nearer_zero():
    """Plan C.1 (windup spent slowly): a joint half a turn from the reference either way takes the wind nearer zero.
    Before, the rounding of HOME's axis 5 (-1.5708 rad) sent the dome example's tool-down cuts to -270 deg; from
    there no unwind reaches HOME without folding the wrist into the forearm."""
    from lithocam.studio import analytic_ik
    robot = program.load_robot("ur10e")
    ik = analytic_ik.for_robot(robot)
    ref = np.asarray(program.HOME["ur10e"], float)
    Q = ref.copy()
    Q[4] = math.pi / 2                                     # the other wrist configuration, tool down
    W, inside = ik.wrap_near(Q[None], ref[None])
    assert inside[0] and abs(W[0, 4] - math.pi / 2) < 1e-12
    Q[3] = ref[3] + math.pi                                # axis 4 too: half a turn from HOME
    W, _ = ik.wrap_near(Q[None], ref[None])
    assert abs(W[0, 3] - Q[3]) < 1e-12 or abs(W[0, 3]) <= abs(Q[3])


def test_rapid_posts_the_link_speed_as_a_time(demo):
    st, robot, ex = demo
    from lithocam import ratecheck
    vmax = list(np.asarray(ratecheck.robot_limits("ur10e").velocity, float))
    recs = _program1(ex.records)        # RAPID refuses the program name Main (post.py RAPID name rule)
    text = post.write(recs, "rapid", allow_unknown_payload=True, max_lines=0, axis_speed_rad_s=vmax)
    assert "\\T:=" in text and LL.readback_rapid_speed(recs, text, vmax) is None
    k = text.index("\\T:=")
    end = text.index(",", k)
    assert LL.readback_rapid_speed(recs, text[:k - 1] + text[end:], vmax) is not None    # a time dropped
    fast = text[:k] + "\\T:=0.001" + text[end:]
    assert LL.readback_rapid_speed(recs, fast, vmax) is not None                         # a time too short