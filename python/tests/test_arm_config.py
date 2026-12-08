# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""One arm configuration per program, the arm move of the controlled unwind and the turntable yaw absorption
(studio.arm_config, studio.link_limits; plan C.1, owner 2026-12-05). The reference case is the studio's built-in dome
example on the UR10e with collisions on: its 5-axis surfacing ended in another arm configuration than its roughing,
2 of its links were refused and the return to HOME was refused."""
import math

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import post  # noqa: E402
from lithocam.studio import arm_config, link_limits as LL, program, upright  # noqa: E402
from lithocam.studio.posture import classify_code  # noqa: E402
from test_link_limits import FIELDS, HOME_UR, LIMITS, UNWIND, demo_five_axis  # noqa: E402

HOME = np.radians(HOME_UR)


@pytest.fixture(scope="module")
def tools():
    return {t.id: t for t in list(lc.stone_tool_library().tools) + list(lc.wood_tool_library().tools)}


def _station(tools):
    st = program.Station(robot="ur10e", **FIELDS)
    robot = program.load_robot("ur10e")
    robot.tcp_offset = st.tool_tcp(tools["W7"])
    return st, robot


def _cut_pose_code0(robot):
    """A tool-down pose over the dome solved in arm configuration 0 (the shoulder behind joint 1)."""
    from lithocam.studio import analytic_ik
    ik = analytic_ik.for_robot(robot)
    q = np.radians([-170.0, -94.0, -124.0, -52.0, 90.0, -50.0])
    T = ik.fk(q[None])
    S, V = ik.solve(T, q[None])
    W, inside = ik.wrap_near(S[0, 0][None], q[None])
    assert V[0, 0] and inside[0]
    return W[0]


def _moves(recs):
    return [r for r in recs if r[0] in ("movej", "movel")]


@pytest.mark.parametrize("direction", ["to_home", "from_home"])
def test_the_unwind_refuses_an_arm_configuration_change(tools, direction):
    """Tightened 2026-12-06 (owner: home in the work configuration; the UR-only arm move at the unwind pose is
    dropped). From a cut in configuration 0 back to HOME (configuration 7), and from HOME into it: the controlled
    unwind is refused with the suggestion to split the job; the post validator refuses a crafted arm move too."""
    st, robot = _station(tools)
    qc = _cut_pose_code0(robot)
    assert classify_code(robot, np.vstack([qc, HOME])).tolist() == [0, 7]
    qa, qb = (qc, HOME) if direction == "to_home" else (HOME, qc)
    assert LL.needs_unwind(robot, qa, qb)
    plan, why = LL.plan_unwind(robot, qa, qb, st.work_frame(), upright.fields(st), LL.unwind_settings(st),
                               LL.limits(st), 100.0, "ur10e")
    assert plan is None and "split the job into two programs" in why, why
    from lithocam.studio import post_validator as PV
    why = PV.validate(st, _arm_records(robot.tcp_offset.tolist()), robot, require_swept=False)
    assert why is not None and "changes the arm or wrist configuration" in why[0], why


def _arm_records(tcp, spindle_stop=True, rundown=10.0, j5_step_deg=0.0):
    """A crafted arm move into the unwind pose's arm: axis 3 by 200 deg and axis 4 back by as much (the tool held to
    the arm), in three pieces within the link travel, after a spindle stop and its run-down."""
    u = np.radians(UNWIND["pose_deg"])
    v0 = u.copy()
    v0[2] -= math.radians(200.0)
    v0[3] += math.radians(200.0)
    recs = [post.Rec("tool", {"id": "W7", "tcp": tcp, "upright": True}), post.Rec("spindle", {"rpm": 9000, "on": True}),
            post.Rec("movej", {"q": v0.tolist(), "vj": 0.2})]
    if spindle_stop:
        recs += [post.Rec("spindle", {"rpm": 0.0, "on": False}), post.Rec("dwell", {"seconds": rundown})]
    for j in (1, 2, 3):
        q = v0 + (u - v0) * j / 3.0
        q[4] += math.radians(j5_step_deg * j)
        recs.append(post.Rec("movej", {"q": q.tolist(), "vj": 0.2, "unwind": True, "arm_move": True}))
    return recs


def test_post_gate_takes_an_arm_move_only_at_the_unwind_pose_with_the_spindle_stopped(tools):
    import dataclasses
    st, robot = _station(tools)
    tcp = robot.tcp_offset.tolist()
    ok = _arm_records(tcp)
    # tightened 2026-12-06 (round 6): the arm move (a configuration change) is refused by this gate too, as by the
    # post validator; before, this gate took it at the unwind pose with the spindle stopped and run down
    why = LL.gate_check(st, ok, robot)
    assert why is not None and "an arm move" in why[0] and "one arm configuration" in why[0], why
    # refused as an arm move since 2026-12-06 (before: as the free unwind its axis 4 turn made of it)
    assert "an arm move (configuration change) with the spindle running" in \
        LL.gate_check(st, _arm_records(tcp, spindle_stop=False), robot)[0]
    assert "an arm move (configuration change) before the spindle run-down" in \
        LL.gate_check(st, _arm_records(tcp, rundown=1.0), robot)[0]
    # axis 5 not held: not an arm move, a free unwind of 200 deg
    assert "free joint move unwinds" in LL.gate_check(st, _arm_records(tcp, j5_step_deg=1.0), robot)[0]
    # the cell's unwind pose elsewhere: the arm move is away from it
    st2 = dataclasses.replace(st, unwind=dict(UNWIND, pose_deg=[30.0] + HOME_UR[1:]))
    why = LL.gate_check(st2, ok, robot)
    assert why is not None and "away from the cell's unwind pose" in why[0]


def test_a_pinned_configuration_holds_every_milling_step(tools):
    """program_configuration 0: every cut sample of the dome demo in configuration 0 (planned step by step, without
    collisions, the demo cuts in configuration 5). Since 2026-12-06 (home in the work configuration) the program
    runs from and to an EXAMPLE home in configuration 0, with no configuration change anywhere; from HOME
    (configuration 7) it is refused with the suggestion to split the job (a tightening)."""
    st, prog, part = demo_five_axis(tools, **FIELDS)
    st.link_planning = {"program_configuration": 0}
    robot = program.load_robot("ur10e")
    ex = program.expand(st, robot, prog, tools, part, q0=HOME)
    assert any("split the job into two programs" in e for e in ex.errors), ex.errors[:3]
    hq = st.home_joints(robot.dof)                  # demo_five_axis: the EXAMPLE home in configuration 0
    assert hq is not None and classify_code(robot, hq[None])[0] == 0
    ex = program.expand(st, robot, prog, tools, part, q0=hq)
    cuts = arm_config.cut_samples(prog, ex)
    assert set(cuts) == {2, 3, 4}
    for Q in cuts.values():
        assert set(classify_code(robot, Q).tolist()) == {0}
    s = ex.stats["link_limits"]
    assert s["unwinds_planned"] == s["unwinds_needed"], ex.messages
    assert not [i for i in ex.typed_issues if i.code in ("UNWIND_REFUSED", "UPRIGHT_LINK_REFUSED",
                                                         "CONFIG_CHANGE_REFUSED")]
    assert LL.gate_check(st, ex.records, robot) is None and upright.gate_check(st, ex.records, robot) is None
    mv = [r for r in ex.records if r.kind in ("movej", "movel")]
    assert np.allclose(mv[-1].data["q"], hq)
    assert set(classify_code(robot, np.array([r.data["q"] for r in mv])).tolist()) == {0}
    with pytest.raises(ValueError):
        arm_config.mode(8)


def _seg(step, Q):
    Q = np.asarray(Q, float)
    n = len(Q)
    return program.Segment(step, "s{}".format(step), Q, np.ones(n, bool), np.ones(n, bool), np.zeros((n, 3)))


def test_the_choice_reports_where_no_single_configuration_covers_the_program():
    """Two milling steps in configurations 7 and 0: each re-plan is refused (an error), so the first plan stands and
    a warning names the configurations and where each fails; a clean re-plan is taken, with its configuration."""
    robot = program.load_robot("ur10e")
    from lithocam.studio import analytic_ik
    ik = analytic_ik.for_robot(robot)
    S, _ = ik.solve(ik.fk(HOME[None]), HOME[None])
    st = program.Station(robot="ur10e")
    prog = program.Program("P", [program.Step("raster", {}), program.Step("surfacing5", {})])
    first = program.Expansion([_seg(0, [HOME] * 3), _seg(1, [S[0, 0]] * 3)], [], [], key="k")
    calls = []

    def refused(st2):
        calls.append(st2.link_planning["program_configuration"])
        return program.Expansion([_seg(0, [HOME] * 3), _seg(1, [HOME] * 3)], [], [], errors=["step 2: refused"])
    out = arm_config.choose(st, robot, prog, first, refused)
    assert out is first and calls and calls[0] in (0, 7)
    w = [i for i in out.typed_issues if i.code == "PROGRAM_CONFIGURATION"]
    assert w and "no single arm configuration" in w[0].message and "step 2: refused" in w[0].message
    assert out.stats["program_configuration"]["chosen"] is None

    def clean(st2):
        c = st2.link_planning["program_configuration"]
        Q = [S[0, c]] * 3
        return program.Expansion([_seg(0, Q), _seg(1, Q)], [], [], key="other")
    out = arm_config.choose(st, robot, prog, first, clean)
    assert out is not first and out.key == "k"
    assert out.stats["program_configuration"]["chosen"] in (0, 7)
    st.link_planning = {"program_configuration": "free"}
    assert arm_config.choose(st, robot, prog, first, refused) is first


def test_the_studio_dome_demo_plans_in_one_configuration_and_posts_with_collisions(tools):
    """The reference case, collisions on (Tesseract), from and to HOME (configuration 7) while the dome is cut in
    another configuration. Until 2026-12-06 both configuration changes ran as controlled unwinds with an arm move at
    the unwind pose and the program posted. Tightened (owner: home in the work configuration): the changes are
    refused with the suggestion to split the job, and nothing is posted, simulation only included. The same dome
    from its EXAMPLE home in its cutting configuration posts (test_studio_dome_demo)."""
    pytest.importorskip("tesseract_robotics", reason="the cell's collision check needs Tesseract")
    from lithocam.studio.planner import deferred_backend
    st, prog, part = demo_five_axis(tools, **FIELDS)
    st.programs = [prog]
    robot = program.load_robot("ur10e")
    ex = program.expand(st, robot, prog, tools, part, q0=HOME, backend=deferred_backend(st, program.CELLS))
    assert any("split the job into two programs" in e for e in ex.errors), ex.errors[:3]
    mv = [r for r in ex.records if r.kind in ("movej", "movel")]
    assert not any(r.data.get("arm_move") for r in mv)
    for kw in ({"cable_sim_only": True}, {}):
        with pytest.raises(program.PostRefused):
            program.gate_records(st, ex, tools=tools, **kw)


def test_the_turntable_absorbs_the_tool_yaw_at_the_setup(tools):
    """A UR10e turntable cell (turned by the operator) and a raster after a setup at 150 deg: with table_absorb_deg
    (EXAMPLE 180) the setup's table angle is chosen where the raster turns axis 6 least; the table turns at the setup
    only, no unwind is needed; axis 6 turns less than with the given angle."""
    def run(absorb):
        st, prog, part = demo_five_axis(tools, **FIELDS)
        st.turntable = {"driven": "operator"}
        setup = {"yaw": 150.0}
        if absorb is not None:
            setup["table_absorb_deg"] = absorb       # EXAMPLE planning value
        home = list(st.home["joints_deg"])             # the demo's EXAMPLE home in its cutting configuration
        p = program.Program("T", [program.Step("set_tool", {"tool": "W7"}), program.Step("movej", {"joints": home}),
                                  program.Step("setup", setup), prog.steps[3],
                                  program.Step("movej", {"joints": home})])
        ex = program.expand(st, program.load_robot("ur10e"), p, tools, part)
        assert not ex.errors, ex.errors[:3]
        Q = np.vstack(list(arm_config.cut_samples(p, ex).values()))
        return ex, float(np.degrees(np.abs(Q[:, 5])).mean())
    ex0, j6_0 = run(None)
    ex1, j6_1 = run(180.0)
    ab = ex1.stats["table_absorb"]
    assert len(ab) == 1 and ab[0]["shift_deg"] != 0.0 and ab[0]["reach_after"] == ab[0]["reach_before"]
    tables = [r.data["deg"] for r in ex1.records if r.kind == "table"]
    assert tables and abs(tables[0] - ab[0]["deg"]) < 1e-9
    assert j6_0 > 90.0 and j6_1 < 0.25 * j6_0, (j6_0, j6_1)       # axis 6 near its neutral after the turn
    assert ab[0]["axis6_after_deg"] < 0.25 * ab[0]["axis6_before_deg"]
    assert ex1.stats["link_limits"]["unwinds_needed"] == 0 and ex0.stats["table_absorb"] == []
