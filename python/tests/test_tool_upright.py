# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The tool-upright rule (studio.upright, owner 2026-12-05): a milling tool never points above horizontal, at the
samples and between them, in the world frame; a joint move that breaks it is replaced by linear moves or refused
with its place; cutting samples that break it are refused; the post gate checks the records again; linear moves read
back as linear moves."""
import dataclasses
import math

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import controller, post  # noqa: E402
from lithocam.studio import cam, program, upright  # noqa: E402
from cable_example import FIXTURE_NOTE  # noqa: E402

LIM = upright.LIMIT_DEG + upright.TOL_DEG
# a KR120 joint move between two tilted cutter poses on one arm configuration: its joint path turns the tool above
# horizontal, a straight Cartesian route does not (found by a random search, 2026-12-05)
KR_A = [13.66, -38.2, 72.1, -22.64, 111.58, -144.56]
KR_B = [-27.41, -43.17, 136.55, 114.42, 90.0, -277.1]
# a UR10e joint move between two wrist configurations (axis 5 changes sign): no straight route keeps one configuration
UR_A = [18.88, -46.85, 80.99, -36.04, -101.36, -3.56]
UR_B = [-42.2, -94.03, 144.62, -0.8, 26.1, 136.17]


def dome(n=12, size=60.0, h=12.0):
    xs = np.linspace(-size / 2, size / 2, n + 1)
    Z = lambda x, y: h * max(0.0, 1 - (x * x + y * y) / (size / 2) ** 2)   # noqa: E731
    tris = []
    for i in range(n):
        for j in range(n):
            a = (xs[i], xs[j], Z(xs[i], xs[j]))
            b = (xs[i + 1], xs[j], Z(xs[i + 1], xs[j]))
            c = (xs[i + 1], xs[j + 1], Z(xs[i + 1], xs[j + 1]))
            d = (xs[i], xs[j + 1], Z(xs[i], xs[j + 1]))
            tris += [(a, b, c), (a, c, d)]
    return np.array(tris, dtype=float)


@pytest.fixture(scope="module")
def part():
    t = dome()
    return t, cam.trimesh(t)


@pytest.fixture(scope="module")
def tools():
    return {t.id: t for t in list(lc.stone_tool_library().tools) + list(lc.wood_tool_library().tools)}


def _robot(name, tools):
    r = program.load_robot(name)
    r.tcp_offset = program.Station(robot=name).tool_tcp(tools["W7"])
    return r


def _dense_motion_angles(robot, records, n=200):
    """The largest tool angle (deg) of every posted motion after a covered tool record, densely sampled: a movej on
    the straight joint line, a movel with a pose on the controller's uniform turn (program.interp_pose)."""
    out, prev, tcp = [], None, None
    for r in records:
        if r.kind == "tool":
            tcp = np.asarray(r.data["tcp"], float)
            continue
        if r.kind not in ("movej", "movel") or tcp is None:
            continue
        robot.tcp_offset = tcp
        q = np.asarray(r.data["q"], float)
        if prev is not None:
            if r.kind == "movel" and r.data.get("pose") is not None:
                A, B = robot.tcp(prev), np.asarray(r.data["pose"], float)
                R = np.array([program.interp_pose(A, B, t)[:3, :3] for t in np.linspace(0, 1, n)])
            else:
                R = robot.tcp_many(prev + (q - prev) * np.linspace(0, 1, n)[:, None])[:, :3, :3]
            out.append(float(upright.angles_deg(R).max()))
        prev = q
    return out


def test_joint_bound_holds_under_dense_sampling(tools):
    """(t0 + t1 + L) / 2 bounds the angle on every straight joint move (dense sampling never exceeds it), and a move
    joint_moves proves never goes above horizontal."""
    rng = np.random.default_rng(11)
    for name in ("ur10e", "kr120"):
        r = _robot(name, tools)
        w = upright.axis_weights(r)
        lo, hi = np.maximum(r.lower, -math.pi), np.minimum(r.upper, math.pi)
        QA = rng.uniform(lo, hi, (150, r.dof))
        QB = np.clip(QA + rng.normal(0, 0.8, (150, r.dof)), lo, hi)
        t = np.linspace(0, 1, 400)
        proven = 0
        bad, worst, pv = upright.joint_moves(r, QA, QB)
        for k in range(len(QA)):
            a = upright.angles_deg(r.tcp_many(QA[k] + (QB[k] - QA[k]) * t[:, None])[:, :3, :3])
            L = math.degrees(float(np.abs(QB[k] - QA[k]) @ w))
            assert a.max() <= (a[0] + a[-1] + L) / 2 + 1e-7, (name, k)
            if pv[k]:
                proven += 1
                assert a.max() <= LIM, (name, k)
            if a.max() > LIM + 1e-6:
                assert bad[k], (name, k)
        assert 0 < proven < len(QA)


def test_linear_move_max_is_exact():
    """The largest angle on a uniform turn from Ra to Rb (the controller's linear move) equals a dense sampling of
    it (to the sampling's resolution) and is never below it."""
    from lithocam.studio.kinematics import axis_angle
    rng = np.random.default_rng(5)
    for _ in range(300):
        Ra = axis_angle(rng.normal(size=3), rng.uniform(0, math.pi))
        Rb = axis_angle(rng.normal(size=3), rng.uniform(0, math.pi)) @ Ra if rng.uniform() < 0.5 else \
            axis_angle(rng.normal(size=3), rng.uniform(0, 0.6)) @ Ra
        A, B = np.eye(4), np.eye(4)
        A[:3, :3], B[:3, :3] = Ra, Rb
        dense = max(float(upright.angles_deg(program.interp_pose(A, B, t)[:3, :3])) for t in np.linspace(0, 1, 2001))
        exact = upright.linear_move_max(Ra, Rb)
        assert exact >= dense - 1e-9
        assert exact <= dense + 0.05


def _flip_program(a, b):
    return program.Program("Flip", [program.Step("set_tool", {"tool": "W7"}),
                                    program.Step("movej", {"joints": a}),
                                    program.Step("movej", {"joints": b})])


def test_flipping_joint_move_is_replaced_and_never_goes_above_horizontal(part, tools):
    st = program.Station(robot="kr120", work_xyz=[1.6, 0.0, 0.3], stock=cam.stock_box(part[0], 3.0),
                         safe_height_mm=300.0, approach_mm=30.0)
    # KUKA controller generation (no default, owner): TEST fixture choice for KRL posting
    st.controller = controller.set_generation(controller.of_station(st), "KR C4", note=FIXTURE_NOTE)
    robot = program.load_robot("kr120")
    r = _robot("kr120", tools)
    # KR_B's axis 6 (-277.1 deg) lies outside the default +-180 deg KR120 wrist window (post_validator round 7);
    # turning axis 6 (the tool axis) to -150 deg keeps the tool-axis flip identical while staying inside the window
    kr_b = KR_B[:5] + [-150.0]
    assert upright.joint_moves(r, np.radians(KR_A)[None], np.radians(kr_b)[None])[0][0]   # the move itself flips
    # the program is the station's (dev/paged-posts: the post gate refuses a plan of a program the station does not hold)
    st.programs = [_flip_program(KR_A, kr_b)]
    ex = program.expand(st, robot, st.programs[0], tools, part)
    s = ex.stats["upright"]
    assert s["links_upright_replaced"] >= 1 and s["links_upright_refused"] == 0, ex.messages
    assert not [i for i in ex.typed_issues if i.code.startswith("UPRIGHT") and i.severity == "error"]
    assert any(i.code == "UPRIGHT_LINK_REPLACED" and i.step == 2 for i in ex.typed_issues)
    kinds = [x.kind for x in ex.records if x.kind in ("movej", "movel")]
    assert kinds.count("movel") >= 3
    # every posted motion, densely sampled, and every simulated sample stays at or below horizontal
    assert max(_dense_motion_angles(r, ex.records)) <= LIM
    for sg in ex.segments:
        r.tcp_offset = sg.tcp_offset
        assert upright.angles_deg(r.tcp_many(sg.q)[:, :3, :3]).max() <= LIM
    # posted: the linear moves read back as linear moves
    recs = program.gate_records(st, ex, allow_no_collisions=True, cable_sim_only=True)
    out = program.write_checked(st, robot, recs, "krl", production=False, allow_unknown_payload=True)
    assert any(line.startswith("motion types: PASS") for line in out.readback)
    assert out.text.count("LIN {") >= 3


def test_no_upright_path_is_refused_with_its_place(part, tools):
    st = program.Station(robot="ur10e", work_xyz=[0.55, 0.15, 0.05], stock=cam.stock_box(part[0], 3.0),
                         safe_height_mm=300.0, approach_mm=30.0)
    robot = program.load_robot("ur10e")
    ex = program.expand(st, robot, _flip_program(UR_A, UR_B), tools, part)
    ref = [i for i in ex.typed_issues if i.code == "UPRIGHT_LINK_REFUSED"]
    assert len(ref) == 1 and ref[0].severity == "error" and ref[0].step == 2, ex.messages
    assert "no upright path" in ref[0].message and ex.stats["upright"]["links_upright_refused"] == 1
    with pytest.raises(program.PostRefused):
        program.gate_records(st, ex, allow_no_collisions=True, cable_sim_only=True)
    # without a safe height or an approach distance: refused, and the reason names the fields
    st2 = dataclasses.replace(st, safe_height_mm=None, approach_mm=None)
    ex2 = program.expand(st2, robot, _flip_program(UR_A, UR_B), tools, part)
    ref2 = [i for i in ex2.typed_issues if i.code == "UPRIGHT_LINK_REFUSED"]
    assert ref2 and "safe_height_mm" in ref2[0].message
    assert ex2.stats["upright"]["fields_missing"] == ["approach_mm", "safe_height_mm"]


def _raster(tilt_deg, part, tools, **kw):
    st = program.Station(robot="ur10e", work_xyz=[0.6, 0.0, 0.4], work_rpy=[0.0, tilt_deg, 0.0],
                         stock=cam.stock_box(part[0], 3.0), **kw)
    prog = program.Program("R", [program.Step("set_tool", {"tool": "W7"}),
                                 program.Step("raster", {"tool": "W7", "stepover": 12.0, "tolerance": 0.1,
                                                            "feed": 1200.0, "rpm": 12000.0})])
    st.programs = [prog]                   # the station's program (dev/paged-posts: a plan is of a program it holds)
    robot = program.load_robot("ur10e")
    return st, robot, program.expand(st, robot, prog, tools, part)


def test_a_tilted_work_frame_counts_in_the_world_angle(part, tools):
    """The part on a tilted plate (a positioner's tilt): the cuts' tool axis is straight down in the plate frame,
    the world angle is the tilt. 90 deg (horizontal) is no finding; at 100 deg every cutting sample is a WARNING
    (owner 2026-12-05: cuts are never refused for the rule; count and first place in Problems)."""
    _, _, ex90 = _raster(90.0, part, tools, safe_height_mm=120.0, approach_mm=20.0)
    assert ex90.unreachable == 0 and ex90.stats["upright"]["cut_samples_upright_warned"] == 0
    assert not [i for i in ex90.typed_issues if i.code.startswith("UPRIGHT_CUT")]
    _, _, ex = _raster(100.0, part, tools, safe_height_mm=120.0, approach_mm=20.0)
    n_feed = sum(int(s.feed.sum()) for s in ex.segments)
    assert n_feed > 0 and ex.stats["upright"]["cut_samples_upright_warned"] == n_feed
    cut = [i for i in ex.typed_issues if i.code == "UPRIGHT_CUT_WARNING"]
    assert cut and all(i.severity == "warning" and i.step == 1 for i in cut)
    assert not [i for i in ex.typed_issues if i.code.startswith("UPRIGHT_CUT") and i.severity == "error"]
    assert str(n_feed) in cut[-1].message and "first in" in cut[-1].message
    # the cut is not changed and not refused: every sample stays reachable and posts
    assert ex.unreachable == 0 and sum(1 for r in ex.records if r.kind == "movel" and r.data.get("cut")) >= n_feed - 1


def test_post_gate_refuses_a_crafted_record(part, tools):
    st, robot, ex = _raster(0.0, part, tools, safe_height_mm=120.0, approach_mm=20.0)
    assert program.gate_records(st, ex, allow_no_collisions=True, cable_sim_only=True)
    recs = list(ex.records)
    k = max(j for j, x in enumerate(recs) if x.kind in ("movej", "movel"))
    q = np.asarray(recs[k].data["q"], float)
    q2 = q.copy()
    q2[3] += 2 * math.pi if q2[3] < 0 else -2 * math.pi     # a whole turn of wrist 1: the tool turns over
    crafted = recs[:k + 1] + [post.Rec("movej", {"q": q2.tolist()})] + recs[k + 1:]
    with pytest.raises(program.PostRefused) as e:
        program.gate_records(st, dataclasses.replace(ex, records=crafted), allow_no_collisions=True,
                             cable_sim_only=True)
    assert "tool-upright" in str(e.value)
    # a tool record without the flag is covered (fail closed)
    bare = [post.Rec("tool", {x_: v_ for x_, v_ in x.data.items() if x_ != "upright"}) if x.kind == "tool" else x
            for x in crafted]
    with pytest.raises(program.PostRefused):
        program.gate_records(st, dataclasses.replace(ex, records=bare), allow_no_collisions=True, cable_sim_only=True)
    # a machine post without the safe height and the approach distance is refused with the field's place
    # with the EXAMPLE body clearance (dev/paged-posts refuses a machine post without it, first): about approach_mm
    st2, _, ex2 = _raster(0.0, part, tools, cable_allowance={"axis46_sum": {"measured_deg": 720.0,
                                                                             "date": "2026-12-05"}},
                          body_clearance={"shank": 0.0, "holder": 0.0, "spindle": 0.0, "arm": 0.0})
    with pytest.raises(program.PostRefused) as e:
        program.gate_records(st2, ex2, allow_no_collisions=True)
    assert e.value.place == ("station", {"name": "approach_mm"})
    head = [x.data["text"] for x in program.gate_records(st2, ex2, allow_no_collisions=True, cable_sim_only=True)
            if x.kind == "comment"]
    assert any(t.startswith("SIMULATION ONLY") for t in head)


def test_linear_moves_read_back_as_linear(part, tools):
    _, _, ex = _raster(0.0, part, tools, safe_height_mm=120.0, approach_mm=20.0)
    for dialect, lin, joint in (("krl", "LIN {", "PTP {"), ("rapid", "MoveL ", "MoveAbsJ "),
                                ("urscript", "movel(", "movej(")):
        text = post.write(ex.records, dialect, allow_unknown_payload=True)
        assert upright.readback_linear(ex.records, text, dialect) is None, dialect
        at = text.rfind("\n  " + lin) if dialect != "rapid" else text.rfind(lin)
        bad = text[:at] + text[at:].replace(lin, joint, 1)
        assert "posted as a joint move" in (upright.readback_linear(ex.records, bad, dialect) or ""), dialect
