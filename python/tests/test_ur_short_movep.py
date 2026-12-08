# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""URSim finding F1 (lithocam_office qms/records/URSIM_UR10E_2026-12-06.md): URControl 5.26.3 skips, without a
message, a movep target under ~0.1 mm from the previous target. The URScript writer posts such a cut target as movel
to the pose with r = 0; the read-back refuses any movep closer than post.UR_MOVEP_MIN_STEP_M (planted faults)."""
import math
import re

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import post  # noqa: E402
from lithocam.studio import program  # noqa: E402

from test_post_gate import _dome_session  # noqa: E402


def _corner_records(robot, steps_mm):
    """A plunge movel, then cut moves along x by `steps_mm` (the dome's plunge-corner pattern)."""
    q0 = np.array(program.HOME[robot.name])
    T = np.asarray(robot.tcp(q0), dtype=float)
    recs = [post.Rec("start", {"name": "t"}), post.Rec("movej", {"q": q0.tolist(), "pose": T.tolist()})]
    x = 0.0
    for s in steps_mm:
        x += s / 1000.0
        P = T.copy()
        P[0, 3] += x
        q, ok = robot.solve_pose(P, q0)
        assert ok
        F = np.asarray(robot.tcp(q), dtype=float)                  # pose = FK of the joints, as the planner records
        assert np.linalg.norm(F[:3, 3] - P[:3, 3]) < 1e-8
        recs.append(post.Rec("movel", {"q": np.asarray(q).tolist(), "pose": F.tolist(), "cut": True, "v": 10.0}))
    return recs + [post.Rec("end")]


def _xyz(robot, base_frame=None):
    Bi = np.linalg.inv(np.asarray(base_frame, dtype=float)) if base_frame is not None else np.eye(4)
    T0i = np.linalg.inv(np.asarray(robot.tcp_offset, dtype=float))
    return lambda q, tcp: (Bi @ robot.tcp_many(np.array([q]))[0] @ T0i @ (tcp if tcp is not None else np.eye(4)))[:3, 3]


def test_minimum_step_is_named_and_sourced():
    assert post.UR_MOVEP_MIN_STEP_M == 100e-6
    assert "URSim 5.26.3" in post.UR_MOVEP_MIN_STEP_SOURCE and "measurement" in post.UR_MOVEP_MIN_STEP_SOURCE


def test_check_reads_steps_from_the_text():
    text = ("def t():\n  movep(p[0.500000, 0.000000, 0.050000, 0, 3.141593, 0], a=0.5, v=0.0100, r=0.0000)  # q [0,0,0,0,0,0]\n"
            "  movep(p[0.500000, 0.000000, 0.049900, 0, 3.141593, 0], a=0.5, v=0.0100, r=0.0000)  # q [0,0,0,0,0,0]\n"
            "  movep(p[0.500058, 0.000000, 0.049900, 0, 3.141593, 0], a=0.5, v=0.0100, r=0.0000)  # q [0,0,0,0,0,0]\n"
            "  movel(p[0.500080, 0.000000, 0.049900, 0, 3.141593, 0], a=0.5, v=0.0100, r=0.0000)  # q [0,0,0,0,0,0]\n"
            "end\n")
    bad = post.ur_short_movep(text)
    # line 2: first motion, no previous target; line 3: 100 um (kept); line 4: 58 um (skipped by URControl); movel ok
    assert [b.split(":")[0] for b in bad] == ["line 2", "line 4"]
    assert "58.0 um" in bad[1]


def test_writer_posts_short_cut_steps_as_movel_and_the_readback_passes():
    robot = program.load_robot("ur10e")
    recs = _corner_records(robot, [3.0, 0.0277, 0.0575, 28.0, 0.12, 0.09])
    opts = program.post_options("ur10e", "urscript")
    assert opts.get("cut_motion") == "movep"
    text = post.write(recs, "urscript", **opts)
    moves = [s.strip() for s in text.splitlines() if s.strip().startswith(("movej(", "movel(", "movep("))]
    kinds = [s.split("(")[0] for s in moves]
    # 3 mm, 27.7 um, 57.5 um, 28 mm, 120 um, 90 um
    assert kinds == ["movej", "movep", "movel", "movel", "movep", "movep", "movel"]
    for s in (moves[2], moves[3], moves[6]):
        assert "movel(p[" in s and "r=0.0000" in s and "# q [" in s
    assert "r=0.0000" in moves[1] and "r=0.0000" in moves[5]     # the move into a short step stops exactly
    assert post.ur_short_movep(text, _xyz(robot, opts.get("base_frame"))) == []
    lines = program.readback_lines(robot, recs, text, "urscript", opts.get("base_frame"))
    assert any(ln.startswith("movep steps: PASS") for ln in lines)
    assert any(ln.startswith("Cartesian targets: PASS (6 checked") for ln in lines)


def test_readback_refuses_a_planted_short_movep():
    robot = program.load_robot("ur10e")
    recs = _corner_records(robot, [3.0, 0.0277, 28.0])
    opts = program.post_options("ur10e", "urscript")
    text = post.write(recs, "urscript", **opts)
    program.readback_lines(robot, recs, text, "urscript", opts.get("base_frame"))
    planted = re.sub(r"movel\(p\[", "movep(p[", text, count=1)        # the 27.7 um step back as movep
    assert planted != text
    with pytest.raises(program.PostRefused, match=r"movep target\(s\) the controller may skip.*2[78]\.\d um from the previous"):
        program.readback_lines(robot, recs, planted, "urscript", opts.get("base_frame"))


def test_dome_post_has_no_short_movep_and_a_planted_one_is_refused(tmp_path):
    """The URSim dome (8 skipped targets in run 2): posted now with those 8 as movel; reverting one is refused."""
    s = _dome_session(tmp_path)
    text = s.post("Main", "urscript", allow_no_collisions=True, collisions=False)
    robot = program.load_robot("ur10e")
    opts = program.post_options("ur10e", "urscript")
    short_lines = [ln for ln in text.splitlines() if "short step: movel" in ln]
    assert len(short_lines) >= 8
    assert post.ur_short_movep(text) == [] or all("no readable previous" in b for b in post.ur_short_movep(text))
    assert post.ur_short_movep(text, _xyz(robot, opts.get("base_frame"))) == []
    k = text.index(short_lines[0])
    planted = text[:k] + short_lines[0].replace("movel(p[", "movep(p[", 1) + text[k + len(short_lines[0]):]
    bad = post.ur_short_movep(planted, _xyz(robot, opts.get("base_frame")))
    assert len(bad) == 1 and "um from the previous target" in bad[0]


# ---------------------------------------------------------------- round 2 (audit ursim_fix_audit.md)
def _target(robot, q0, dx_m):
    T = np.asarray(robot.tcp(q0), dtype=float).copy()
    T[0, 3] += dx_m
    q, ok = robot.solve_pose(T, q0)
    assert ok
    return np.asarray(q), np.asarray(robot.tcp(q), dtype=float)


def _moves(text):
    return [s.strip() for s in text.splitlines() if s.strip().startswith(("movej(", "movel(", "movep("))]


def test_tool_change_short_step_is_converted_and_a_planted_movep_refused():
    """Finding 1: a cut 30 um from the previous target under the new TCP (200 mm from it under the old TCP)."""
    robot = program.load_robot("ur10e")
    TA, TB = np.eye(4), np.eye(4)
    TA[2, 3], TB[2, 3] = 0.10, 0.30
    q0 = np.array(program.HOME["ur10e"])
    robot.tcp_offset = TA
    pA = np.asarray(robot.tcp(q0), dtype=float)
    robot.tcp_offset = TB
    q1, P1 = _target(robot, q0, 30e-6)
    recs = [post.Rec("start", {"name": "t"}), post.Rec("tool", {"id": "A", "tcp": TA.tolist()}),
            post.Rec("movej", {"q": q0.tolist(), "pose": pA.tolist()}),
            post.Rec("tool", {"id": "B", "tcp": TB.tolist()}),
            post.Rec("movel", {"q": q1.tolist(), "pose": P1.tolist(), "cut": True, "v": 10.0}), post.Rec("end")]
    assert np.linalg.norm(P1[:3, 3] - pA[:3, 3]) > 0.19
    opts = program.post_options("ur10e", "urscript")
    text = post.write(recs, "urscript", **opts)
    assert [m.split("(")[0] for m in _moves(text)] == ["movej", "movel"] and "movel(p[" in _moves(text)[1]
    program.readback_lines(robot, recs, text, "urscript", opts.get("base_frame"))
    planted = text.replace("movel(p[", "movep(p[", 1)
    with pytest.raises(program.PostRefused, match=r"movep target (29|30)\.\d um from the previous"):
        program.readback_lines(robot, recs, planted, "urscript", opts.get("base_frame"))


P0 = "p[0.500000, 0.000000, 0.050000, 0.000000, 3.141593, 0.000000]"
P30 = "p[0.500030, 0.000000, 0.050000, 0.000000, 3.141593, 0.000000]"
PFAR = "p[0.600000, 0.000000, 0.050000, 0.000000, 3.141593, 0.000000]"


@pytest.mark.parametrize("line,why", [
    ("  movep ({}, a=0.5, v=0.01, r=0)".format(P30), "um from the previous"),            # space before (
    ("  sync(); movep({}, a=0.5, v=0.01, r=0)".format(P30), "um from the previous"),     # a statement before it
    ("  movep([0.1, -1.5, 1.5, -1.5, -1.5, 0.0], a=0.5, v=0.01, r=0)", "cannot be computed"),   # joints, no FK
    ("  movep(v, a=1, v=1)", "not a literal"),                                             # U06
])
def test_readback_parser_refuses_the_bypasses(line, why):
    text = "def t():\n  movel({}, a=0.5, v=0.01, r=0)\n{}\nend\n".format(P0, line)
    bad = post.ur_short_movep(text)
    assert len(bad) == 1 and why in bad[0] and bad[0].startswith("line 3")


def test_readback_takes_the_end_pose_of_movec_and_resets_on_unknown_motion():
    movec = "  movec({}, {}, a=0.5, v=0.01, r=0)\n".format(PFAR, P0)        # via far, to P0
    bad = post.ur_short_movep("def t():\n" + movec + "  movep({}, a=0.5, v=0.01, r=0)\nend\n".format(P30))
    assert len(bad) == 1 and "30.0 um from the previous" in bad[0]
    for other in ("  servoj([0, 0, 0, 0, 0, 0])\n", "  movel(some_pose, a=0.5, v=0.1)\n", "  set_tcp(lc_tcp)\n"):
        text = "def t():\n  movel({}, a=0.5, v=0.01, r=0)\n{}  movep({}, a=0.5, v=0.01, r=0)\nend\n".format(
            P0, other, PFAR)
        bad = post.ur_short_movep(text)      # a non-literal set_tcp moves the previous TCP point by an unknown amount
        assert len(bad) == 1 and "no readable previous" in bad[0]
    # pose after pose under the same unknown TCP (after a tool length entry): the distance is readable
    text = "def t():\n  set_tcp(lc_tcp)\n  movel({}, a=0.5, v=0.01, r=0)\n  movep({}, a=0.5, v=0.01, r=0)\nend\n"
    assert post.ur_short_movep(text.format(P0, PFAR)) == []
    assert "30.0 um" in post.ur_short_movep(text.format(P0, P30))[0]


def test_first_cut_after_a_poseless_movej_is_movel():                       # U01
    robot = program.load_robot("ur10e")
    q0 = np.array(program.HOME["ur10e"])
    q1, P1 = _target(robot, q0, 5e-3)
    recs = [post.Rec("start", {"name": "t"}), post.Rec("movej", {"q": q0.tolist()}),
            post.Rec("movel", {"q": q1.tolist(), "pose": P1.tolist(), "cut": True, "v": 10.0}), post.Rec("end")]
    mv = _moves(post.write(recs, "urscript", **program.post_options("ur10e", "urscript")))
    assert mv[1].startswith("movel(p[") and "r=0.0000" in mv[0] and "r=0.0000" in mv[1]


def test_margin_only_after_a_joint_target():                                 # U02
    robot = program.load_robot("ur10e")
    q0 = np.array(program.HOME["ur10e"])
    qa, Pa = _target(robot, q0, 0.0)
    qb, Pb = _target(robot, q0, 105e-6)
    qc, Pc = _target(robot, q0, 210e-6)
    recs = [post.Rec("start", {"name": "t"}), post.Rec("movej", {"q": q0.tolist(), "pose": Pa.tolist()}),
            post.Rec("movel", {"q": qb.tolist(), "pose": Pb.tolist(), "cut": True, "v": 10.0}),
            post.Rec("movel", {"q": qc.tolist(), "pose": Pc.tolist(), "cut": True, "v": 10.0}), post.Rec("end")]
    opts = program.post_options("ur10e", "urscript")
    text = post.write(recs, "urscript", **opts)
    mv = _moves(text)
    assert mv[1].startswith("movel(p[")     # 105 um after a joint target: inside the 100 + 20 um margin
    assert mv[2].startswith("movep(p[")     # 105 um after a pose target: measured on the posted text, no margin
    program.readback_lines(robot, recs, text, "urscript", opts.get("base_frame"))


@pytest.mark.parametrize("before", ["movej", "movel", "movep"])
def test_short_step_and_the_move_before_it_stop_exactly(before):           # U03, U04, U05
    robot = program.load_robot("ur10e")
    q0 = np.array(program.HOME["ur10e"])
    qa, Pa = _target(robot, q0, -5e-3)
    qb, Pb = _target(robot, q0, 0.0)
    qc, Pc = _target(robot, q0, 30e-6)
    qd, Pd = _target(robot, q0, 5e-3)
    prev = {"q": qb.tolist(), "pose": Pb.tolist(), "r": 0.002, "v": 10.0}
    if before == "movep":
        prev["cut"] = True
    recs = [post.Rec("start", {"name": "t"}), post.Rec("movej", {"q": qa.tolist(), "pose": Pa.tolist()}),
            post.Rec("movel", {"q": qa.tolist(), "pose": Pa.tolist(), "cut": True, "v": 10.0}),
            post.Rec("movej" if before == "movej" else "movel", prev),
            post.Rec("movel", {"q": qc.tolist(), "pose": Pc.tolist(), "cut": True, "v": 10.0, "r": 0.002}),
            post.Rec("movel", {"q": qd.tolist(), "pose": Pd.tolist(), "cut": True, "v": 10.0}), post.Rec("end")]
    opts = dict(program.post_options("ur10e", "urscript"), blend_mm=1.0)
    mv = _moves(post.write(recs, "urscript", **opts))
    assert mv[3].startswith("movel(p[") and "r=0.0000" in mv[3]                  # the short step
    assert mv[2].startswith({"movej": "movej([", "movel": "movel([", "movep": "movep(p["}[before])
    assert "r=0.0000" in mv[2]                                                    # the move before it


# ---------------------------------------------------------------- F3: rotation vectors of length <= pi
def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


@pytest.mark.parametrize("angle", [math.pi, math.pi + 1e-7, math.pi - 1e-7, 1.0])
def test_rotvec6_is_at_most_pi_and_the_same_rotation(angle):
    R = _ry(angle)
    v = post.ur_rotvec6(R)
    assert math.sqrt(sum(x * x for x in v)) <= math.pi
    assert all("{:.6f}".format(x) == "{:.6f}".format(float("{:.6f}".format(x))) for x in v)
    _, deg = post.pose_error(post._frame(post._rotvec_matrix(v), [0, 0, 0]), post._frame(R, [0, 0, 0]))
    assert math.radians(deg) <= 2.9e-6                      # the stated bound
    if abs(angle - math.pi) < 1e-6:
        assert math.radians(deg) <= 6.6e-7 + abs(angle - math.pi)   # tool down: 3.141592, one step of the last digit


def _tool_down_records(robot, angle):
    """Cuts along x with the tool rotated by `angle` about y (pi = straight down)."""
    q0 = np.array(program.HOME["ur10e"])
    T = np.asarray(robot.tcp(q0), dtype=float).copy()
    T[:3, :3] = _ry(angle) @ np.diag([1.0, 1.0, 1.0])
    recs = [post.Rec("start", {"name": "t"})]
    for k, dx in enumerate((0.0, 5e-3, 10e-3)):
        P = T.copy()
        P[0, 3] += dx
        q, ok = robot.solve_pose(P, q0)
        assert ok
        recs.append(post.Rec("movej" if k == 0 else "movel", {"q": np.asarray(q).tolist(),
                                                               "pose": np.asarray(robot.tcp(q)).tolist(),
                                                               "cut": k > 0, "v": 10.0}))
    return recs + [post.Rec("end")]


@pytest.mark.parametrize("angle", [math.pi, math.pi + 1e-7])
def test_tool_down_posts_rotvecs_at_most_pi_and_reads_back_equal(angle):
    robot = program.load_robot("ur10e")
    recs = _tool_down_records(robot, angle)
    opts = program.post_options("ur10e", "urscript")
    text = post.write(recs, "urscript", **opts)
    assert post.ur_long_rotvecs(text) == []
    lines = program.readback_lines(robot, recs, text, "urscript", opts.get("base_frame"))
    assert any("rotation vectors: PASS" in ln for ln in lines)
    for m, r in zip([m for m in post.read_motions(text, "urscript") if m.cartesian],
                    [r for r in recs if r.kind == "movel"]):
        d, deg = post.pose_error(m.pose, np.linalg.inv(np.asarray(opts.get("base_frame", np.eye(4)))) @
                                 np.asarray(r.data["pose"]))
        assert d < 1e-3 and math.radians(deg) <= 2.9e-6


def test_skipping_the_canonical_rotvec_is_refused(monkeypatch):
    """Planted fault: the writer posts plain 6-decimal rotation vectors (3.141593 > pi for a tool pointing down)."""
    robot = program.load_robot("ur10e")
    recs = _tool_down_records(robot, math.pi)
    opts = program.post_options("ur10e", "urscript")
    monkeypatch.setattr(post, "ur_rotvec6", lambda R: [float("{:.6f}".format(x)) for x in post.rotvec(R[:3, :3])])
    text = post.write(recs, "urscript", **opts)
    assert post.ur_long_rotvecs(text)
    with pytest.raises(program.PostRefused, match="rotation vector longer than pi"):
        program.readback_lines(robot, recs, text, "urscript", opts.get("base_frame"))


# ---------------------------------------------------------------- round 3 (audit ursim_round2_audit.md)
def _ang(A, B):
    return 2 * math.asin(min(1.0, float(np.linalg.norm(np.asarray(A) - np.asarray(B))) / (2 * math.sqrt(2))))


def _rot(k, a):
    k = np.asarray(k, float) / np.linalg.norm(k)
    return post._rotvec_matrix(k * a)


@pytest.mark.parametrize("da", [1e-6, -1e-6, 1e-5, -1e-5, -2e-6, 0.0, -2e-3, -0.1])
@pytest.mark.parametrize("axis", [(0, 1, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1), (0.69512469, -0.49392734, -0.52233843)])
def test_rotvec_near_pi_is_exact_to_rounding_and_posts_at_most_pi(axis, da):
    R = _rot(axis, math.pi + da)
    assert _ang(post._rotvec_matrix(post.rotvec(R)), R) < 1e-14          # measured max 1.5e-15 (20000 rotations)
    v = post.ur_rotvec6(R)
    assert math.sqrt(sum(x * x for x in v)) <= math.pi
    assert _ang(post._rotvec_matrix(v), R) <= 2.9e-6                      # the stated bound (measured max 1.19e-6)
    assert "-0.000000" not in post.ur_p(np.eye(4)[:3, :3] if False else np.block([[R, np.zeros((3, 1))],
                                                                                  [np.zeros((1, 3)), np.ones((1, 1))]]))


def test_canonical_rule_flips_a_long_vector_and_takes_two_steps():          # M17, M18
    v = post.ur_canonical_rotvec([0.0, math.pi + 0.1, 0.0])               # longer than pi: the equivalent vector
    assert v == [0.0, -3.041593, 0.0]
    k = np.array([0.6951246944296653, -0.4939273422012823, -0.5223384341784948])
    raw = [float("{:.6f}".format(x)) for x in k * math.pi]
    one = list(raw)
    i = max(range(3), key=lambda j: abs(one[j]))
    one[i] = float("{:.6f}".format(one[i] - math.copysign(1e-6, one[i])))
    assert math.sqrt(sum(x * x for x in one)) > math.pi                   # one step is not enough on this axis
    v = post.ur_canonical_rotvec(k * math.pi)
    assert math.sqrt(sum(x * x for x in v)) <= math.pi and _ang(post._rotvec_matrix(v), _rot(k, math.pi)) <= 2.9e-6


def test_no_negative_zero_is_posted():
    T = np.eye(4)
    T[:3, :3] = _rot((0, 0, 1), -1e-9)
    T[:3, 3] = [-1e-9, 0.5, -4e-7]
    assert "-0.000000" not in post.ur_p(T)
    assert post.ur_num6(-1e-9) == "0.000000"


def _rotated_tool_text(kind):
    robot = program.load_robot("ur10e")
    T = np.eye(4)
    T[:3, :3] = _rot((1, 0, 0), math.pi)                                   # a TCP turned by 180 deg
    T[2, 3] = 0.2
    q0 = np.array(program.HOME["ur10e"])
    recs = [post.Rec("start", {"name": "t"}), post.Rec("tool", {"id": "T", "tcp": T.tolist()})]
    if kind == "tool_length":
        recs.append(post.Rec("tool_length", {"id": "T", "nominal_mm": 200.0, "tol_mm": 0.5, "axis": [0, 0, 1],
                                             "tcp": T.tolist()}))
    recs += [post.Rec("movej", {"q": q0.tolist()}), post.Rec("end")]
    return post.write(recs, "urscript", **program.post_options("ur10e", "urscript"))


@pytest.mark.parametrize("kind", ["set_tcp", "tool_length"])
def test_rotated_tcp_posts_at_most_pi(kind):                                # M20, M21
    text = _rotated_tool_text(kind)
    assert ("lc_tcp = p[" in text) == (kind == "tool_length")
    assert post.ur_long_rotvecs(text) == []


def test_long_rotvec_check_reads_code_only():                               # M22, escaped quotes
    long_p = "p[0.5, 0, 0.05, 0, 3.141593, 0]"
    assert post.ur_long_rotvecs("  # old: movel({})\n".format(long_p)) == []
    assert post.ur_long_rotvecs('  textmsg("{}")\n'.format(long_p)) == []
    assert len(post.ur_long_rotvecs('  textmsg("a\\"#"); movel({}, a=1, v=1)\n'.format(long_p))) == 1
    assert "cannot be read" in post.ur_long_rotvecs('  textmsg("a)\n')[0]


def test_two_unknown_tcps_are_different():                                  # finding 2: fresh sentinel
    text = ("def t():\n  set_tcp(lc_a)\n  movel({}, a=0.5, v=0.01, r=0)\n  set_tcp(lc_b)\n"
            "  movep(p[0.505000, 0.000000, 0.050000, 0.000000, 3.141592, 0.000000], a=0.5, v=0.01, r=0)\nend\n")
    bad = post.ur_short_movep(text.format(P0))
    assert len(bad) == 1 and "no readable previous" in bad[0]


def test_literal_tcp_change_moves_the_previous_tcp_point():                # U10: flange fixed across set_tcp
    text = ("def t():\n  set_tcp(p[0, 0, 0.1, 0, 0, 0])\n  movel(p[0.5, 0, 0.05, 0, 0, 0], a=0.5, v=0.01, r=0)\n"
            "  set_tcp(p[0, 0, 0.3, 0, 0, 0])\n  movep(p[0.500030, 0, 0.25, 0, 0, 0], a=0.5, v=0.01, r=0)\nend\n")
    bad = post.ur_short_movep(text)
    assert len(bad) == 1 and "30.0 um from the previous" in bad[0]


def test_subroutine_call_forgets_the_previous_target():                    # finding 2: call records
    text = "def t():\n  movel({}, a=0.5, v=0.01, r=0)\n  sub_reposition()\n  movep({}, a=0.5, v=0.01, r=0)\nend\n"
    bad = post.ur_short_movep(text.format(P0, PFAR))
    assert len(bad) == 1 and "no readable previous" in bad[0]
    assert post.ur_short_movep(text.replace("sub_reposition()", "sync()").format(P0, PFAR)) == []
    robot = program.load_robot("ur10e")
    q0 = np.array(program.HOME["ur10e"])
    qa, Pa = _target(robot, q0, 0.0)
    qb, Pb = _target(robot, q0, 5e-3)
    qc, Pc = _target(robot, q0, 10e-3)
    recs = [post.Rec("start", {"name": "t"}), post.Rec("movej", {"q": qa.tolist(), "pose": Pa.tolist()}),
            post.Rec("movel", {"q": qb.tolist(), "pose": Pb.tolist(), "cut": True, "v": 10.0}),
            post.Rec("call", {"name": "sub_reposition"}),
            post.Rec("movel", {"q": qc.tolist(), "pose": Pc.tolist(), "cut": True, "v": 10.0}), post.Rec("end")]
    mv = _moves(post.write(recs, "urscript", **program.post_options("ur10e", "urscript"), routines=ROUTINES))
    assert mv[1].startswith("movep(") and mv[2].startswith("movel(p[")    # after the call: movel


def test_escaped_quote_and_expression_targets_refuse_cleanly():
    text = 'def t():\n  movel({}, a=0.5, v=0.01, r=0)\n  textmsg("a\\"#"); movep({}, a=0.5, v=0.01, r=0)\nend\n'
    bad = post.ur_short_movep(text.format(P0, P30))
    assert len(bad) == 1 and "30.0 um" in bad[0]
    bad = post.ur_short_movep("def t():\n  movel({}, a=0.5, v=0.01, r=0)\n  movep(p[0.5+0.00003, 0, 0.05, 0, 3.141592,"
                              " 0], a=0.5, v=0.01, r=0)\nend\n".format(P0))
    assert len(bad) == 1 and "not a literal" in bad[0]
    assert "cannot be read" in post.ur_short_movep('def t():\n  textmsg("a)\n  movep({})\nend\n'.format(P30))[0]


def test_tool_length_makes_joint_targets_unknown():                         # U08
    robot = program.load_robot("ur10e")
    q0 = np.array(program.HOME["ur10e"])
    qa, Pa = _target(robot, q0, 0.0)
    qb, Pb = _target(robot, q0, 5e-3)
    T = np.eye(4)
    recs = [post.Rec("start", {"name": "t"}), post.Rec("tool", {"id": "T", "tcp": T.tolist()}),
            post.Rec("tool_length", {"id": "T", "nominal_mm": 0.0, "tol_mm": 0.5, "axis": [0, 0, 1],
                                     "tcp": T.tolist()}),
            post.Rec("movej", {"q": qa.tolist(), "pose": Pa.tolist()}),
            post.Rec("movel", {"q": qb.tolist(), "pose": Pb.tolist(), "cut": True, "v": 10.0}), post.Rec("end")]
    opts = program.post_options("ur10e", "urscript")
    text = post.write(recs, "urscript", **opts)
    assert _moves(text)[1].startswith("movel(p[")      # the joint target's TCP point is set at run time: unknown
    assert post.ur_short_movep(text) == []
    planted = text.replace("movel(p[", "movep(p[", 1)
    assert "no readable previous" in post.ur_short_movep(planted, _xyz(robot, opts.get("base_frame")))[0]


def test_step_is_measured_on_the_posted_text():                             # U09: 6-decimal rounding boundary
    robot = program.load_robot("ur10e")
    q0 = np.array(program.HOME["ur10e"])
    opts = program.post_options("ur10e", "urscript")
    Bi = np.linalg.inv(np.asarray(opts.get("base_frame", np.eye(4)), dtype=float))
    x0 = float(np.asarray(robot.tcp(q0))[0, 3]) + 5e-3
    off = round(x0, 6) - x0 + 0.45e-6                     # B's x rounds by 0.45 um toward the start
    qa, Pa = _target(robot, q0, off - 5e-3 + 5e-3 - 5e-3)
    qb, Pb = _target(robot, q0, off + 5e-3)
    qc, Pc = _target(robot, q0, off + 5e-3 + 100.03e-6)   # plan step 100.03 um, posted text step 100 um - 1 ulp
    plan = float(np.linalg.norm(Pc[:3, 3] - Pb[:3, 3]))
    text = float(np.linalg.norm(post._ur_posted_xyz(Pc, Bi) - post._ur_posted_xyz(Pb, Bi)))
    assert plan >= 100e-6 > text
    recs = [post.Rec("start", {"name": "t"}), post.Rec("movej", {"q": qa.tolist(), "pose": Pa.tolist()}),
            post.Rec("movel", {"q": qb.tolist(), "pose": Pb.tolist(), "cut": True, "v": 10.0}),
            post.Rec("movel", {"q": qc.tolist(), "pose": Pc.tolist(), "cut": True, "v": 10.0}), post.Rec("end")]
    out = post.write(recs, "urscript", **opts)
    assert _moves(out)[2].startswith("movel(p[")          # decided on the posted text, not on the plan
    program.readback_lines(robot, recs, out, "urscript", opts.get("base_frame"))


@pytest.mark.parametrize("dialect", ["universal_robots", "universal_robots_script", "universal_robots_joints",
                                     "universal_robots_robotiq"])
def test_compat_ur_post_is_not_a_machine_post(tmp_path, dialect):
    from lithocam.studio import api
    s = _dome_session(tmp_path)
    try:
        text = s.post("Main", dialect, allow_no_collisions=True, collisions=False)
    except (api.ApiError, program.PostRefused):
        return
    assert "SIMULATION ONLY" in str(text)


# ---------------------------------------------------------------- round 4 (audit ursim_round3_audit.md)
def _all_forms_records(robot, io_wait=False):
    """Every record kind the URScript writer posts, with -0.0 values where a field can carry one."""
    q0 = np.array(program.HOME["ur10e"])
    qa, Pa = _target(robot, q0, 0.0)
    qb, Pb = _target(robot, q0, 5e-3)
    qc, Pc = _target(robot, q0, 10e-3)
    T = np.eye(4)
    T[2, 3] = 0.2
    recs = [post.Rec("start", {"name": "t"}), post.Rec("comment", {"text": "all forms"}),
            post.Rec("tool", {"id": "T", "tcp": T.tolist(), "mass": 2.0, "cog": [-0.0, 0.0, 50.0]}),
            post.Rec("tool_length", {"id": "T", "nominal_mm": -0.0, "tol_mm": 0.5, "axis": [0, 0, 1],
                                     "tcp": T.tolist()}),
            post.Rec("speed", {"linear": 50.0}), post.Rec("movej", {"q": qa.tolist(), "pose": Pa.tolist()}),
            post.Rec("io_set", {"port": 1, "value": True}), post.Rec("dwell", {"seconds": -0.0}),
            post.Rec("pause", {"seconds": -1, "text": "check the stone"}), post.Rec("pause", {"seconds": 0.5}),
            post.Rec("table", {"deg": -0.04}), post.Rec("gripper", {"width": 50.0, "force": 40.0}),
            post.Rec("call", {"name": "sub_reposition"}),
            post.Rec("movel", {"q": qb.tolist(), "pose": Pb.tolist(), "cut": True, "v": 10.0})]
    if io_wait:
        recs.append(post.Rec("io_wait", {"port": 0, "value": True}))
    recs += [post.Rec("movel", {"q": qc.tolist(), "pose": Pc.tolist(), "cut": True, "v": 10.0}), post.Rec("end")]
    return recs


# the merge with dev/paged-posts (round 8): a call names a declared routine of the cell
ROUTINES = {"sub_reposition": [], "rg_grip": ["num", "num"]}


def test_every_writer_form_is_in_the_grammar_and_no_negative_zero():
    robot = program.load_robot("ur10e")
    opts = dict(program.post_options("ur10e", "urscript"), gripper_call="rg_grip({width}, {force})",
                routines=ROUTINES)
    text = post.write(_all_forms_records(robot), "urscript", **opts)
    assert post.ur_grammar(text) == [], post.ur_grammar(text)
    assert re.search(r"(?<![\w.])-0(?:\.0+)?(?![\d.])", text) is None, text      # sleep, tool length, table, cog
    assert "sleep(0.000)" in text and "turn the table to 0.0 deg" in text and "norm(lc_len - 0.000)" in text


def test_io_wait_before_a_cut_converts_it_and_reads_back():
    """A while block forgets the previous target in the read-back; the writer converts the next cut to movel."""
    robot = program.load_robot("ur10e")
    opts = dict(program.post_options("ur10e", "urscript"), routines=ROUTINES)
    recs = [r for r in _all_forms_records(robot, io_wait=True) if r.kind not in ("tool", "tool_length", "gripper")]
    text = post.write(recs, "urscript", **opts)
    assert _moves(text)[-1].startswith("movel(p[")
    program.readback_lines(robot, recs, text, "urscript", opts.get("base_frame"))


PLANTS = {
    "same line after def": (r"def t\(\):", "def t(): movel(p[0.5, 0, 0.05, 0, 0, 0], a=0.5, v=0.01, r=0)"),
    "if block": (r"\n  movep\(", "\n  if (flag):\n    movel(p[0.600000, 0.000000, 0.050000, 0.000000, 3.141592, "
                 "0.000000], a=0.5, v=0.0100, r=0.0000)\n  end\n  movep("),
    "call in arguments": (r"(movep\(p\[[^\]]*\]), a=0.5", r"\1, a=sub()"),
    "nan": (r"(movep\(p\[)[-0-9.]+", r"\1nan"),
    "inf": (r"(movep\(p\[)[-0-9.]+", r"\1inf"),
    "expression": (r"(movep\(p\[)([-0-9.]+)", r"\1\2+0.00003"),
    "variable": (r"\n  movep\(", "\n  x = 1\n  movep("),
    "servoj": (r"\n  movep\(", "\n  servoj([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])\n  movep("),
    "pose movel without q note": (r"(movel\(p\[[^\n]*\))  # q [^\n]*", r"\1"),
    "missing program call": (r"\nt\(\)\n", "\n"),
}


@pytest.mark.parametrize("plant", sorted(PLANTS))
def test_grammar_refuses_a_planted_line(plant):
    robot = program.load_robot("ur10e")
    recs = _corner_records(robot, [3.0, 0.0277, 28.0])
    opts = program.post_options("ur10e", "urscript")
    text = post.write(recs, "urscript", **opts)
    assert post.ur_grammar(text) == []
    pat, rep = PLANTS[plant]
    bad = re.sub(pat, rep, text, count=1)
    assert bad != text
    assert post.ur_grammar(bad)
    with pytest.raises(program.PostRefused, match="not lithocam's URScript"):
        program.readback_lines(robot, recs, bad, "urscript", opts.get("base_frame"))


@pytest.mark.parametrize("text", [
    "def t(): movel({P0}, a=0.5, v=0.01, r=0); movep({P30}, a=0.5, v=0.01, r=0)\nend\n",
    "def t():\n  movel({P0}, a=0.5, v=0.01, r=0)\n  if (flag): movel({PFAR}, a=0.5, v=0.01, r=0) end\n"
    "  movep({P30}, a=0.5, v=0.01, r=0)\nend\n",
    "def t():\n  movel({P0}, a=0.5, v=0.01, r=0)\n  if (flag):\n    movel({PFAR}, a=0.5, v=0.01, r=0)\n  end\n"
    "  movep({P30}, a=0.5, v=0.01, r=0)\nend\n",
    "def t():\n  movel({P0}, a=0.5, v=0.01, r=0)\n  movep({PFAR}, a=sub(), v=0.01, r=0)\nend\n",
    "def t():\n  movel({P0}, a=0.5, v=0.01, r=0)\n  movep(p[nan, 0, 0.05, 0, 3.141592, 0], a=0.5, v=0.01, r=0)\nend\n",
    "def t():\n  movel({P0}, a=0.5, v=0.01, r=0)\n  movep(p[inf, 0, 0.05, 0, 3.141592, 0], a=0.5, v=0.01, r=0)\nend\n",
])
def test_short_step_scan_catches_the_round3_bypasses_on_its_own(text):     # second layer
    assert post.ur_short_movep(text.format(P0=P0, P30=P30, PFAR=PFAR))


def test_rotvec_scan_refuses_non_finite():
    assert post.ur_long_rotvecs("  movel(p[0.5, 0, 0.05, nan, 0, 0], a=0.5, v=0.1, r=0)\n")
    assert post.ur_long_rotvecs("  movel(p[0.5, 0, 0.05, 0, inf, 0], a=0.5, v=0.1, r=0)\n")
