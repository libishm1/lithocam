# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The independent audit of one arm configuration per program, the arm move at the unwind pose and the turntable
yaw absorption (lithocam_office/handoffs/upright_config_audit.md, made at 122da9b): findings 1 to 5 on df45f94, each
reproduced here. Each test fails with its fix taken out (planted faults, handoffs/tool_upright_fix3.md)."""
import math

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import post  # noqa: E402
from lithocam.studio import arm_config, link_limits as LL, program, upright  # noqa: E402
from test_link_limits import FIELDS, HOME_UR, UNWIND, demo_five_axis, tools  # noqa: E402,F401

R = post.Rec
U = np.radians(UNWIND["pose_deg"])
HOME = np.radians(HOME_UR)


def _ur(tools):  # noqa: F811
    st = program.Station(robot="ur10e", **FIELDS)
    robot = program.load_robot("ur10e")
    robot.tcp_offset = st.tool_tcp(tools["W7"])
    return st, robot


def _head(tcp, q0, spindle_off=True):
    """Tool, spindle on, a joint move to q0, then (spindle_off) the spindle stop and its run-down."""
    recs = [R("tool", {"id": "W7", "tcp": np.asarray(tcp).tolist(), "upright": True}),
            R("spindle", {"rpm": 9000, "on": True}), R("movej", {"q": np.asarray(q0).tolist(), "vj": 0.2})]
    if spindle_off:
        recs += [R("spindle", {"rpm": 0.0, "on": False}), R("dwell", {"seconds": UNWIND["spindle_rundown_s"]})]
    return recs


def _arm(q0, d_deg, n):
    """An arm move q0 -> q0 + d in n equal pieces (movej records)."""
    d = np.radians(d_deg)
    return [R("movej", {"q": (q0 + d * j / n).tolist(), "vj": 0.2}) for j in range(1, n + 1)]


# ------------------------------------------------------------------ 1. the unwind gate
def test_an_arm_move_with_the_spindle_on_is_refused(tools):  # noqa: F811
    """Finding 1: an arm move (axes 2 + 3 + 4, 5 and 6 held) with the spindle on was taken as a free move: a swing
    out of the unwind pose (J1 180, J2 +50, J3 -50 deg, in pieces within the travel) passed both gates."""
    st, robot = _ur(tools)
    tcp = robot.tcp_offset
    recs = _head(tcp, U, spindle_off=False) + _arm(U, [180.0, 50.0, -50.0, 0, 0, 0], 2)
    assert LL.held_arm_move(robot, U, recs[-2].data["q"])
    why = LL.gate_check(st, recs, robot)
    assert why is not None and "an arm move (configuration change) with the spindle running" in why[0], why
    # the same swing with the spindle stopped and run down starts at the pose: the controlled unwind's arm move
    assert LL.gate_check(st, _head(tcp, U) + _arm(U, [180.0, 50.0, -50.0, 0, 0, 0], 2), robot) is None
    # away from the pose (spindle on): refused too
    q0 = U + np.radians([-170.0, -20.0, 20.0, 0, 0, 0])
    why = LL.gate_check(st, _head(tcp, q0, spindle_off=False) + _arm(q0, [180.0, 50.0, -50.0, 0, 0, 0], 2), robot)
    assert why is not None and "with the spindle running" in why[0], why
    # axis 1 still: an arm move that changes the configuration (the elbow through 0 deg, code 7 -> 2), and one
    # marked as an arm move, are refused with the spindle on
    d_flip = [0, 0, -160.0, 160.0, 0, 0]
    assert LL.arm_change(robot, U, U + np.radians(d_flip))
    why = LL.gate_check(st, _head(tcp, U, spindle_off=False) + _arm(U, d_flip, 2), robot)
    assert why is not None and "with the spindle running" in why[0], why
    marked = _arm(U, [0, 20.0, 0, -20.0, 0, 0], 1)
    assert LL.gate_check(st, _head(tcp, U, spindle_off=False) + marked, robot) is None
    marked[0].data["arm_move"] = True
    why = LL.gate_check(st, _head(tcp, U, spindle_off=False) + marked, robot)
    assert why is not None and "with the spindle running" in why[0], why


def test_a_straight_approach_of_a_tool_pointing_down_stays_a_link(tools):  # noqa: F811
    """A tool pointing down moved straight up or down holds axes 1, 5 and 6 and axes 2 + 3 + 4 (the planner's own
    approach into a raster): with the spindle on it is a link, not an arm move (the arm configuration is kept)."""
    st, robot = _ur(tools)
    from lithocam.studio.analytic_ik import solve_path
    P0 = np.asarray(robot.tcp(U), float)
    P1 = P0.copy()
    P1[2, 3] -= 0.05
    Q, ok = solve_path(robot, [P1], U)
    q1 = np.asarray(Q, float).reshape(-1, 6)[0]
    assert all(ok) and LL.held_arm_move(robot, U, q1) and not LL.arm_change(robot, U, q1)
    recs = _head(robot.tcp_offset, U, spindle_off=False) + [R("movej", {"q": q1.tolist(), "vj": 0.2})]
    assert LL.gate_check(st, recs, robot) is None


def test_a_spindle_start_ends_an_arm_run_away_from_the_pose(tools):  # noqa: F811
    """Finding 1: 200 deg of arm move away from the unwind pose (spindle off), then the spindle on and a 40 deg arm
    move that ends at the pose: the run stayed open and closed at the pose, accepted."""
    st, robot = _ur(tools)
    # the closing move continues the run's joint line (one arm move in pieces but for the spindle start)
    q2 = U + np.radians([0, 40.0, 0, -40.0, 0, 0])
    q0 = q2 + np.radians([0, 200.0, 0, -200.0, 0, 0])
    recs = _head(robot.tcp_offset, q0) + _arm(q0, [0, -200.0, 0, 200.0, 0, 0], 3)
    recs += [R("spindle", {"rpm": 9000, "on": True}), R("movej", {"q": U.tolist(), "vj": 0.2})]
    why = LL.gate_check(st, recs, robot)
    assert why is not None and "away from the cell's unwind pose" in why[0], why


def test_a_chain_of_arm_moves_to_other_targets_is_refused(tools):  # noqa: F811
    """Finding 1: a chain of arm moves passed when its first one started at the unwind pose (here five targets, the
    last away from the pose). One arm move (on one joint line, split within the travel) still passes."""
    st, robot = _ur(tools)
    recs = _head(robot.tcp_offset, U)
    q = U.copy()
    for d in ([0, 60.0, 0, -60.0, 0, 0], [0, 0, -80.0, 80.0, 0, 0], [0, -60.0, 0, 60.0, 0, 0],
              [0, 0, 80.0, -80.0, 0, 0], [0, 30.0, 0, -30.0, 0, 0]):
        recs += _arm(q, d, 1)
        q = q + np.radians(d)
    why = LL.gate_check(st, recs, robot)
    assert why is not None and "away from the cell's unwind pose" in why[0], why
    # tightened 2026-12-06 (round 6): one arm move that changes the configuration (the elbow through 0 deg) is refused
    # at the unwind pose too (the arm move there is dropped, owner); before, it passed
    why = LL.gate_check(st, _head(robot.tcp_offset, U) + _arm(U, [0, 0, -160.0, 160.0, 0, 0], 2), robot)
    assert why is not None and "one arm configuration" in why[0], why


def test_an_arm_move_outside_the_axis_limits_or_not_upright_is_refused(tools):  # noqa: F811
    """Finding 1: the gate takes an arm move only inside the axis limits and proven upright."""
    st, robot = _ur(tools)
    tcp = robot.tcp_offset
    # axis 4 from -90 deg down by 300 deg (axis 2 up by as much): past its -360 deg limit
    why = LL.gate_check(st, _head(tcp, U) + _arm(U, [0, 300.0, 0, -300.0, 0, 0], 4), robot)
    assert why is not None and "outside its limits" in why[0], why
    # the tool pointing up at the pose's arm (axis 5 turned): the arm move holds it there
    q_up = U.copy()
    q_up[4] = -U[4]
    assert upright.over(upright.angles_deg(np.asarray(robot.tcp(q_up))[:3, :3]))
    why = LL.gate_check(st, _head(tcp, q_up) + _arm(q_up, [0, 40.0, 0, -40.0, 0, 0], 1), robot)
    assert why is not None and "not proven to keep the tool at or below horizontal" in why[0], why


# ------------------------------------------------------------------ 5. held_arm_move invariants, KUKA and ABB
def test_the_arm_move_holds_the_tool_and_needs_a_ur_type_arm(tools, monkeypatch):  # noqa: F811
    """Finding 5: the arm-move type (UR closed form, axis 1 vertical), the held axes (2 + 3 + 4, 5 and 6), the axis 4
    limit and the upright proof of arm_move: each was untested."""
    _, robot = _ur(tools)
    d = np.radians([0, 10.0, 0, -10.0, 0, 0])
    assert LL.held_arm_move(robot, U, U + d)
    eps = math.radians(0.01)
    assert not LL.held_arm_move(robot, U, U + d + np.array([0, 0, 0, eps, 0, 0]))     # axis 4 does not compensate
    assert not LL.held_arm_move(robot, U, U + d + np.array([0, 0, 0, 0, 0, eps]))     # axis 6 turns
    # round 6: the planner's arm move at the unwind pose (LL.arm_move) is gone with the owner's decision of
    # 2026-12-06 (no configuration change in a transit); its limit and upright refusals are the gate's own above
    # (test_an_arm_move_outside_the_axis_limits_or_not_upright_is_refused)
    assert not hasattr(LL, "arm_move")
    # KUKA (OPW) and ABB: no held arm move
    for key in ("kr120", "irb6700"):
        rb = program.load_robot(key)
        assert not LL.arm_move_type(rb)
        q6 = np.radians([0.0, -90.0, 90.0, 0.0, 90.0, 0.0])
        assert not LL.held_arm_move(rb, q6, q6 + d)
    # a UR arm whose axis 1 is not vertical (weights 1): no arm move
    monkeypatch.setattr(LL._up, "axis_weights", lambda r: np.ones(r.dof))
    assert not LL.arm_move_type(robot) and not LL.held_arm_move(robot, U, U + d)


# ------------------------------------------------------------------ 2. the unwind's collision check
class _ArmWall:
    """No Tesseract: a wall at axis 1 = w (rad), thinner than the samples: a swept check across it collides."""
    name = "fake axis-1 wall"
    checks_collision = True

    def __init__(self, w):
        self.w = float(w)

    def in_collision(self, q, e1=None):
        return False

    def in_collision_swept(self, qa, qb, ea=None, eb=None):
        return min(float(qa[0]), float(qb[0])) < self.w < max(float(qa[0]), float(qb[0]))


def _cut_pose_code0(robot):
    from lithocam.studio import analytic_ik
    ik = analytic_ik.for_robot(robot)
    q = np.radians([-170.0, -94.0, -124.0, -52.0, 90.0, -50.0])
    S, V = ik.solve(ik.fk(q[None]), q[None])
    W, inside = ik.wrap_near(S[0, 0][None], q[None])
    assert V[0, 0] and inside[0]
    return W[0]


def test_the_unwind_is_refused_when_its_arm_move_collides(tools):  # noqa: F811
    """Finding 2: the unwind's collision check (motion_hits on the planned unwind) was untested. From HOME into a
    cut pose in another arm configuration, a wall across the arm move's axis 1 sweep: the unwind is refused."""
    # Tightened 2026-12-06 (owner: home in the work configuration): the arm move at the unwind pose is dropped. The
    # unwind from HOME (configuration 7) into a cut pose in configuration 0 is refused for the configuration change
    # itself, collision or not, with the suggestion to split the job; nothing is posted with an arm move.
    st, robot = _ur(tools)
    qc = _cut_pose_code0(robot)
    plan, why = LL.plan_unwind(robot, HOME, qc, st.work_frame(), upright.fields(st), LL.unwind_settings(st),
                               LL.limits(st), 100.0, "ur10e")
    assert plan is None and "split the job into two programs" in why, why
    prog = program.Program("A", [program.Step("set_tool", {"tool": "W7"}), program.Step("movej", {"joints": HOME_UR}),
                                 program.Step("movej", {"joints": np.degrees(qc).tolist()})])
    for be in (None, _ArmWall(float(HOME[0]) - 1.0)):
        ex = program.expand(st, robot, prog, tools, q0=HOME, backend=be)
        refused = [i for i in ex.typed_issues if i.code in ("UNWIND_REFUSED", "CONFIG_CHANGE_REFUSED")]
        assert refused and any("split the job into two programs" in i.message for i in refused), ex.errors[:3]
        assert not any(r.data.get("arm_move") for r in ex.records if r.kind == "movej")


def test_a_same_configuration_unwind_that_collides_is_refused(tools):  # noqa: F811
    """Round 6 (audit focus 5): the test above now stops at the configuration change, so the unwind's own collision
    check needs a case in one configuration. Axis 1 +20 deg from the unwind pose (the EXAMPLE home), axis 6 out and
    back (270 deg summed): the controlled unwind moves axis 1 back to the pose. A wall across that sweep refuses it."""
    import test_unwind_run as TU
    st, robot, hq = TU._station()
    q0 = hq + np.radians([20.0, 0, 0, 0, 0, 0])
    js = [np.degrees(q0 + np.radians([0, 0, 0, 0, 0, a])).tolist() for a in (90.0, 0.0, 90.0)]
    pg = program.Program("W", [program.Step("set_tool", {"tool": "W7"})] +
                         [program.Step("movej", {"joints": j}) for j in js])
    ex = program.expand(st, robot, pg, tools, q0=q0)
    s = ex.stats["link_limits"]
    assert s["unwinds_needed"] >= 1 and s["unwinds_planned"] == s["unwinds_needed"] and not ex.errors, ex.errors[:3]
    assert not [r for r in ex.records if r.kind == "movej" and r.data.get("arm_move")]
    ex = program.expand(st, robot, pg, tools, q0=q0, backend=_ArmWall(float(hq[0]) + math.radians(10.0)))
    refused = [i for i in ex.typed_issues if i.code == "UNWIND_REFUSED"]
    assert refused and "the unwind collides" in refused[0].message, [i.message for i in ex.typed_issues][:4]
    # round 8 (M17): each refused unwind is counted once, by the movej that needs it; the transition into the
    # movej's samples does not run the unwind planner again (add(..., own_unwind=True))
    assert len({i.step for i in refused}) == len(refused) == ex.stats["link_limits"]["unwinds_needed"], \
        ([(i.step, i.message[:40]) for i in refused], ex.stats["link_limits"])


def test_an_unwind_posts_the_table_angles_it_was_checked_at(tools):  # noqa: F811
    """Other finding (audit 1): the unwind was checked with the E1 table turning across it but posted the end angle
    on every record (the table turned on the first move). Each record now posts the checked angle at its end."""
    from cable_example import EXAMPLE_UNWIND_POSE
    st = program.Station(robot="kr120", work_xyz=[1.4, 0.0, 0.3], safe_height_mm=150.0, approach_mm=20.0,
                         link_limits=FIELDS["link_limits"],
                         unwind={"pose_deg": EXAMPLE_UNWIND_POSE["kr120"], "spindle_rundown_s": 10.0, "note": "EXAMPLE"},
                         turntable={"diameter": 0.8, "height": 0.04, "driven": "e1"})
    robot = program.load_robot("kr120")
    qa = np.radians(EXAMPLE_UNWIND_POSE["kr120"]) + np.radians([20.0, 0, 0, 0, 0, 0])
    qb = qa + np.radians([0, 0, 0, 0, 0, 270.0])
    prog = program.Program("E", [program.Step("set_tool", {"tool": "W7"}),
                                 program.Step("movej", {"joints": np.degrees(qa).tolist()}),
                                 program.Step("setup", {"yaw": 40.0}),
                                 program.Step("movej", {"joints": np.degrees(qb).tolist()})])
    ex = program.expand(st, robot, prog, tools, q0=qa)
    assert ex.stats["link_limits"]["unwinds_planned"] == 1, (ex.errors, ex.messages[-5:])
    k0 = max(k for k, r in enumerate(ex.records) if r.kind == "dwell")
    e = [float(r.data["e1"]) for r in ex.records[k0:] if r.kind in ("movej", "movel")]
    assert len(e) >= 3 and abs(e[-1] - 40.0) < 1e-9
    assert e[0] < 40.0 - 1.0 and all(b >= a - 1e-9 for a, b in zip(e, e[1:])), e


# ------------------------------------------------------------------ 3. turntable yaw absorption
def _absorb_run(tools, mode, absorb=180.0, **st_kw):  # noqa: F811
    s, prog, part = demo_five_axis(tools, **FIELDS)
    s.turntable = {"driven": mode}
    if mode == "io":
        s.turntable["io"] = {"angle": {"register": 0, "type": "float"}, "request": [{"do": 4, "value": True}],
                             "done": {"di": 4, "value": True}, "release": [{"do": 4, "value": False}]}
    s.cable_allowance = {"wrist": {"measured_deg": 720.0, "date": "EXAMPLE, not a measurement"},
                         "table": {"measured_deg": 180.0, "date": "EXAMPLE, not a measurement"}}
    for k, v in st_kw.items():
        setattr(s, k, v)
    p = program.Program("T", [program.Step("set_tool", {"tool": "W7"}), program.Step("movej", {"joints": HOME_UR}),
                              program.Step("setup", {"yaw": 150.0, "table_absorb_deg": absorb}), prog.steps[3],
                              program.Step("movej", {"joints": HOME_UR})])
    return program.expand(s, program.load_robot("ur10e"), p, tools, part)


@pytest.mark.parametrize("mode", ["operator", "io"])
def test_the_absorption_keeps_the_table_inside_its_cable_allowance(tools, mode):  # noqa: F811
    """Finding 3: on an operator or I/O table the absorption ignored the table's cable allowance (+/-180 deg EXAMPLE):
    from 150 deg it turned the table to 250 deg and the program was refused (CABLE_ALLOWANCE)."""
    ex = _absorb_run(tools, mode)
    assert not [i for i in ex.typed_issues if i.code == "CABLE_ALLOWANCE"], ex.errors[:3]
    ab = ex.stats["table_absorb"]
    assert len(ab) == 1 and -180.0 - 1e-9 <= ab[0]["deg"] <= 180.0 + 1e-9, ab
    assert ab[0]["shift_deg"] != 0.0 and ab[0]["axis6_after_deg"] < ab[0]["axis6_before_deg"]


def test_the_absorption_refuses_where_no_angle_reaches_a_cut_sample(tools):  # noqa: F811
    """Finding 3: a table angle at which no cut sample is reached (here the part 4 m from the robot) crashed the
    expansion with an OverflowError (round of an infinite mean). Now the setup is refused with the reason; True is
    not a turn."""
    ex = _absorb_run(tools, "operator", absorb=30.0, work_xyz=[4.0, 0.0, 0.0])
    msg = [i.message for i in ex.typed_issues if i.code == "STEP_NOT_READY" and "table yaw absorption" in i.message]
    assert msg and "reaches a cut sample" in msg[0], ex.errors[:3]
    with pytest.raises(ValueError):
        arm_config.absorb_limit(program.Station(robot="ur10e"), {"table_absorb_deg": True})
    assert arm_config.absorb_limit(program.Station(robot="ur10e"), {"table_absorb_deg": False}) is None


# ------------------------------------------------------------------ 4. arm_config.choose
def _seg(step, Q, feed=None, ok=None):
    Q = np.asarray(Q, float)
    n = len(Q)
    return program.Segment(step, "s{}".format(step), Q, np.ones(n, bool) if feed is None else np.asarray(feed, bool),
                           np.ones(n, bool) if ok is None else np.asarray(ok, bool), np.zeros((n, 3)))


def _choice_case():
    robot = program.load_robot("ur10e")
    from lithocam.studio import analytic_ik
    ik = analytic_ik.for_robot(robot)
    S, _ = ik.solve(ik.fk(HOME[None]), HOME[None])
    st = program.Station(robot="ur10e")
    prog = program.Program("P", [program.Step("raster", {}), program.Step("surfacing5", {})])
    first = program.Expansion([_seg(0, [HOME] * 3), _seg(1, [S[0, 0]] * 3)], [], [], key="k")
    return st, robot, prog, first, S


@pytest.mark.parametrize("fault", ["rapid_sample", "unwind_issue", "unwind_count"])
def test_the_choice_never_keeps_a_candidate_with_a_failed_sample_or_an_unplanned_unwind(fault):
    """Finding 4: choose kept a candidate whose plan had a failed non-cutting sample (a rapid) or an unwind left as a
    free swing (UNWIND_NOT_PLANNED), counting only the cut samples. Every candidate here has one: none is kept."""
    st, robot, prog, first, S = _choice_case()

    def replan(st2):
        c = st2.link_planning["program_configuration"]
        Q = [S[0, c]] * 3
        segs = [_seg(0, Q), _seg(1, Q)]
        if fault == "rapid_sample":
            segs.append(_seg(1, Q, feed=[False] * 3, ok=[True, False, True]))
        ex = program.Expansion(segs, [], [], key="other")
        ex.stats["link_limits"] = {"unwinds_needed": 1, "unwinds_planned": 0 if fault == "unwind_count" else 1}
        if fault == "unwind_issue":
            ex.typed_issues.append(program.Issue("UNWIND_NOT_PLANNED", "warning", 1, "a free swing"))
        return ex
    out = arm_config.choose(st, robot, prog, first, replan)
    assert out is first and out.stats["program_configuration"]["chosen"] is None
    assert [i for i in out.typed_issues if i.code == "PROGRAM_CONFIGURATION"]


def test_the_choice_takes_fewer_unwinds_at_equal_windup():
    """Other finding (audit 2): the unwind tie-break was untested. Clean candidates with the same windup: the one
    with fewer unwinds is kept (code 7 here, the others need 2)."""
    st, robot, prog, first, S = _choice_case()

    def replan(st2):
        c = st2.link_planning["program_configuration"]
        ex = program.Expansion([_seg(0, [HOME] * 3), _seg(1, [HOME] * 3)], [], [], key="other")
        n = 0 if c == 7 else 2
        ex.stats["link_limits"] = {"unwinds_needed": n, "unwinds_planned": n}
        return ex
    out = arm_config.choose(st, robot, prog, first, replan)
    pc = out.stats["program_configuration"]
    assert 7 in pc["candidates"] and len(pc["candidates"]) >= 2
    assert pc["chosen"] == 7, pc
