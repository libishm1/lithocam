# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Round 5 of the URScript audit (lithocam_office handoffs/ursim_round4_audit.md) after the merge with
dev/paged-posts. (1) The live bypasses of the audit, each refused by the read-back on its own (readback_lines), not
only by write_checked's statement accounting. (2) SECURITY.md S1: a posted speed, blend or zone, acceleration, load
or I/O statement that differs from the plan is refused by a read-back against the plan records, also when the
writer itself is wrong (a second run of the same writer agrees with it): URScript, KRL and RAPID. (3) The surviving
safety mutants of the audit (L2a, R1-R7, R11, R12), each killed by a test here."""
import re

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from cable_example import fixture_robot  # noqa: E402
from lithocam import post  # noqa: E402
from lithocam.studio import api, program  # noqa: E402

ROBOT = {"urscript": "ur10e", "krl": "kr120", "rapid": "irb6700"}


def _records(robot, dialect):
    """A tool with its payload, a speed, a joint move that stops, cuts (one short step on the UR), I/O, a dwell."""
    q0 = np.array(program.HOME[ROBOT[dialect]])
    T0 = np.asarray(robot.tcp(q0), dtype=float)

    def target(dx):
        P = T0.copy()
        P[0, 3] += dx
        q, ok = robot.solve_pose(P, q0)
        assert ok
        return np.asarray(q).tolist(), np.asarray(robot.tcp(q), dtype=float).tolist()
    recs = [post.Rec("start", {"name": "t"}),
            post.Rec("tool", {"id": "T", "tcp": np.asarray(robot.tcp_offset, dtype=float).tolist(), "mass": 2.0,
                              "cog": [0.0, 0.0, 50.0], "inertia": [0.01, 0.01, 0.01]}),
            post.Rec("speed", {"linear": 50.0, "joint": 0.2}),
            post.Rec("movej", {"q": q0.tolist(), "pose": T0.tolist(), "r": 0.0}),
            post.Rec("io_set", {"port": 1, "value": True}), post.Rec("dwell", {"seconds": 0.5})]
    x = 0.0
    for k, st in enumerate((3.0, 0.0277, 28.0, 3.0, 3.0)):
        x += st / 1000.0
        q, P = target(x)
        recs.append(post.Rec("movel", {"q": q, "pose": P, "cut": True, "v": 10.0,
                                       **({"r": 0.002} if k == 3 else {})}))
    recs += [post.Rec("io_set", {"port": 1, "value": False}), post.Rec("movej", {"q": q0.tolist()}), post.Rec("end")]
    return recs


def _post(dialect, **options):
    s = fixture_robot(api.Session(ROBOT[dialect]))   # joint and UR tool acceleration entered (2b75b27)
    if dialect == "krl":
        s.set_generation("KR C4")
    recs = _records(s.robot, dialect)
    return s, recs, program.write_checked(s.station, s.robot, recs, dialect, production=False, **options)


# ---------------------------------------------------------------- (1) the live bypasses of the round 4 audit
P0 = "p[0.500000, 0.000000, 0.050000, 0.000000, 3.141592, 0.000000]"
PFAR = "p[0.600000, 0.000000, 0.050000, 0.000000, 3.141592, 0.000000]"


def _tcp_comment(t):
    m = re.search(r"  set_tcp\((p\[[^\]]*\])\)[^\n]*", t)
    return t[:m.start()] + "  set_tcp(p[0.000000, 0.000000, 0.900000, 0.000000, 0.000000, 0.000000])  # set_tcp(" + \
        m.group(1) + ")" + t[m.end():]


def _movec_mask(t):
    m = re.search(r"  movel\(p\[[^\n]*short step[^\n]*", t)
    return t[:m.start()] + "  movec({}, {}, a=0.5, v=0.1000, r=0.0000)\n".format(P0, PFAR) + \
        m.group(0).replace("movel(p[", "movep(p[", 1) + t[m.end():]


def _before_first_motion(line):
    return lambda t: t.replace("\n  movej(", "\n" + line + "\n  movej(", 1)


BYPASSES = {
    "commented-out movep": (lambda t: t.replace("  movep(", "  # movep(", 1), "read back equal"),
    "set_tcp 900 mm off + # set_tcp comment": (_tcp_comment, "TCP"),
    "movec masks a 28 um movep": (_movec_mask, "not lithocam's URScript"),
    "r=0.5 on an exact stop": (lambda t: re.sub(r"r=0\.0000\)", "r=0.5000)", t, count=1), "blend posted 0.5"),
    "v=100": (lambda t: re.sub(r"v=\d+\.\d+", "v=100.0000", t, count=1), "speed posted 100"),
    "negative a": (lambda t: t.replace("a=0.5,", "a=-0.5,", 1), "not lithocam's URScript"),
    "negative v": (lambda t: re.sub(r"v=(\d)", r"v=-\1", t, count=1), "not lithocam's URScript"),
    "negative r": (lambda t: t.replace("r=0.0000)", "r=-0.0010)", 1), "not lithocam's URScript"),
    "negative sleep": (lambda t: t.replace("sleep(0.500)", "sleep(-0.500)", 1), "not lithocam's URScript"),
    "negative set_payload": (lambda t: t.replace("set_payload(2.000", "set_payload(-2.000", 1),
                             "not lithocam's URScript"),
    "set_payload 999": (lambda t: t.replace("set_payload(2.000", "set_payload(999.000", 1), "load posted (999"),
    "freedrive_mode()": (_before_first_motion("  freedrive_mode()"), "built-in or keyword freedrive_mode"),
    "powerdown()": (_before_first_motion("  powerdown()"), "built-in or keyword powerdown"),
    "extra digital out": (_before_first_motion("  set_standard_digital_out(7, True)"), "I/O does not read back"),
    "extra digital out at column 0": (_before_first_motion("set_standard_digital_out(7, True)"),
                                      "not lithocam's URScript"),
    "an undeclared cell call": (_before_first_motion("  open_clamp()"), "I/O does not read back"),
    "a Unicode digit": (lambda t: t.replace("sleep(0.500)", "sleep(١.500)", 1), "not lithocam's URScript"),
}


@pytest.mark.parametrize("name", sorted(BYPASSES))
def test_round4_bypass_is_refused_by_the_readback_alone(name):
    s, recs, done = _post("urscript")
    plant, why = BYPASSES[name]
    bad = plant(done.text)
    assert bad != done.text
    opts = done.options
    with pytest.raises(program.PostRefused) as e:
        program.readback_lines(s.robot, recs, bad, "urscript", opts.get("base_frame"), opts=opts)
    assert why in str(e.value), str(e.value)
    with pytest.raises(program.PostRefused):        # and through write_checked (the file differs from the writer's)
        with pytest.MonkeyPatch.context() as mp:
            real = post.write_files
            mp.setattr(post, "write_files", lambda *a, **k: [plant(t) for t in real(*a, **k)])
            program.write_checked(s.station, s.robot, recs, "urscript", production=False)


def test_wrong_set_tcp_on_a_joint_only_program_is_refused():
    """The audit: a wrong set_tcp on a joint-only program passed (no Cartesian target to check it against)."""
    s = fixture_robot(api.Session("ur10e"))   # joint and UR tool acceleration entered (2b75b27)
    q0 = program.HOME["ur10e"]
    recs = [post.Rec("start", {"name": "t"}),
            post.Rec("tool", {"id": "T", "tcp": np.asarray(s.robot.tcp_offset, dtype=float).tolist(), "mass": 2.0}),
            post.Rec("movej", {"q": list(q0)}), post.Rec("end")]
    done = program.write_checked(s.station, s.robot, recs, "urscript", production=False)
    bad = re.sub(r"set_tcp\(p\[([^,]*), ([^,]*), ([^,]*),", r"set_tcp(p[\1, \2, 0.900000,", done.text, count=1)
    assert bad != done.text
    with pytest.raises(program.PostRefused, match="TCP in force is not the plan's tool"):
        program.readback_lines(s.robot, recs, bad, "urscript", opts=done.options)


def test_readback_reads_motions_and_set_tcp_in_code_only():
    t = "def t():\n  # movej([0, 0, 0, 0, 0, 0], a=1, v=1, r=0)\n  # set_tcp(p[0, 0, 0.9, 0, 0, 0])\n" \
        "  movej([0.1, 0, 0, 0, 0, 0], a=1, v=1, r=0)  # movej([0.2, 0, 0, 0, 0, 0])\nend\n"
    assert post.joint_targets(t, "urscript") == [[0.1, 0.0, 0.0, 0.0, 0.0, 0.0]]
    m = post.read_motions(t, "urscript")
    assert len(m) == 1 and m[0].tcp is None


# ---------------------------------------------------------------- (2) S1: writer faults the accounting cannot see
def _wrap(table, dialect, fix):
    real = table[dialect]
    if table is post.WRITERS:
        return lambda recs, opt: fix(real(recs, opt))
    return lambda recs, opt: [fix(t) for t in real(recs, opt)]


def _double(pat):
    return lambda t: re.sub(pat, lambda m: m.group(1) + "{:.4f}".format(2 * float(m.group(2))), t)


WRITER_FAULTS = {
    "urscript": {"v x 2": (_double(r"(v=)(\d+\.\d+)"), "speed posted"),
                 "r > 0 where the plan stops": (lambda t: t.replace("r=0.0000)", "r=0.0005)"), "blend posted"),
                 "a x 2": (_double(r"(a=)(\d+\.\d+)"), "accel posted"),
                 "movej as movel": (lambda t: t.replace("  movej(", "  movel("),
                                    "posted as a linear move, planned as a joint move"),
                 "payload x 2": (_double(r"(set_payload\()(\d+\.\d+)"), "load posted"),
                 "extra digital out": (_before_first_motion("  set_standard_digital_out(7, True)"),
                                       "I/O does not read back")},
    "krl": {"v x 2": (_double(r"(\$VEL\.CP = )(\d+\.\d+)"), "speed posted"),
            "joint speed x 2": (lambda t: re.sub(r"(\$VEL_AXIS\[\d\] = )(\d+)",
                                                 lambda m: m.group(1) + str(2 * int(m.group(2))), t), "speed posted"),
            "C_DIS where the plan stops": (lambda t: re.sub(r"(LIN \{[^}]*\})  ;", r"\1 C_DIS  ;", t), "blend posted"),
            "$APO.CDIS x 2": (_double(r"(\$APO\.CDIS = )(\d+\.\d+)"), "blend posted"),
            "$LOAD mass x 2": (_double(r"(\$LOAD = \{M )(\d+\.\d+)"), "load posted"),
            "extra digital out": (lambda t: t.replace("\n  PTP", "\n  $OUT[7] = TRUE\n  PTP", 1),
                                  "I/O does not read back")},
    "rapid": {"v x 2": (_double(r"(VAR speeddata \w+ := \[)(\d+\.\d+)"), "speed posted"),
              "zone where the plan stops": (lambda t: t.replace(", fine, ", ", z10, "), "blend posted"),
              "tool mass x 2": (_double(r"(PERS tooldata \w+ := \[TRUE, \[\[[^\]]*\], \[[^\]]*\]\], \[)(\d+\.\d+)"),
                                "load posted"),
              "extra digital out": (lambda t: t.replace("\n    MoveAbsJ", "\n    SetDO DO_7, 1;\n    MoveAbsJ", 1),
                                    "I/O does not read back")},
}


@pytest.mark.parametrize("dialect,fault", [(d, f) for d in WRITER_FAULTS for f in WRITER_FAULTS[d]])
def test_a_wrong_writer_is_refused_against_the_plan(dialect, fault, monkeypatch):
    s, recs, done = _post(dialect)
    assert any(ln.startswith("motion settings: PASS") for ln in done.readback), done.readback
    fix, why = WRITER_FAULTS[dialect][fault]
    table = post.FILE_WRITERS if dialect in post.FILE_WRITERS else post.WRITERS
    assert fix(done.text) != done.text, fault
    monkeypatch.setitem(table, dialect, _wrap(table, dialect, fix))
    with pytest.raises(program.PostRefused) as e:
        program.write_checked(s.station, s.robot, recs, dialect, production=False)
    assert why in str(e.value), str(e.value)


def test_plan_exact_stop_on_a_joint_move_posts_no_approximation():
    """A movej with r = 0 (the plan stops) posted C_PTP (KRL, with a cptp option) and the program zone (RAPID, with
    blend_mm): now an exact stop, and a writer that approximates it again is refused."""
    _, _, krl = _post("krl", cptp_pct=50, cptp_source="KUKA Robot Programming 2, section 11.4.1")
    ptp = [ln.strip() for ln in krl.text.splitlines() if ln.strip().startswith("PTP ")]
    assert not ptp[0].endswith("C_PTP") and ptp[-1].endswith("C_PTP")      # r = 0, then a movej without r
    _, _, rap = _post("rapid", blend_mm=5.0)
    absj = [ln.strip() for ln in rap.text.splitlines() if ln.strip().startswith("MoveAbsJ")]
    assert ", fine, " in absj[0] and ", z5, " in absj[-1]
    for dialect, opts, fix in (("krl", {"cptp_pct": 50, "cptp_source": "KUKA Robot Programming 2, section 11.4.1"},
                                lambda t: re.sub(r"(PTP \{[^}]*\})\n", r"\1 C_PTP\n", t, count=1)),
                               ("rapid", {"blend_mm": 5.0}, lambda t: t.replace(", fine, ", ", z5, ", 1))):
        s = fixture_robot(api.Session(ROBOT[dialect]))   # joint and UR tool acceleration entered (2b75b27)
        if dialect == "krl":
            s.set_generation("KR C4")
        recs = _records(s.robot, dialect)
        with pytest.MonkeyPatch.context() as mp:
            table = post.FILE_WRITERS
            mp.setitem(table, dialect, _wrap(table, dialect, fix))
            with pytest.raises(program.PostRefused, match="blend posted"):
                program.write_checked(s.station, s.robot, recs, dialect, production=False, **opts)


def test_rapid_joint_speed_is_a_warning():
    _, _, done = _post("rapid")
    assert any("joint speed" in w and "not posted" in w for w in done.warnings), done.warnings


def test_a_commented_out_motion_is_refused_in_krl_and_rapid():
    """The joint and Cartesian read-backs of KRL and RAPID read the raw text, so a commented-out last motion (no I/O
    after it) passed them; the motion settings read-back reads code only and counts it missing."""
    for dialect, pat in (("krl", "  PTP "), ("rapid", "    MoveAbsJ ")):
        s, recs, done = _post(dialect)
        k = done.text.rindex(pat)
        bad = done.text[:k] + pat[:-len(pat.lstrip())] + ("; " if dialect == "krl" else "! ") + done.text[k:].lstrip()
        assert post.joint_targets(bad, dialect) == post.joint_targets(done.text, dialect)
        with pytest.raises(program.PostRefused, match="motions read back"):
            program.readback_lines(s.robot, recs, bad, dialect, opts=done.options)


# ---------------------------------------------------------------- (3) the surviving mutants of the round 4 audit
Q6 = "[0.000000, -1.570800, 1.570800, -1.570800, -1.570800, 0.000000]"


def _prog(*body):
    return "def t():\n" + "".join(b + "\n" for b in body) + "end\nt()\n"


LENGTH_BLOCK = ['  lc_len = request_float_from_operator("x")', "  while norm(lc_len - 1.000) > 0.500:",
                '    popup("x", blocking=True)', '    lc_len = request_float_from_operator("x")', "  end",
                "  lc_dl = (lc_len - 1.000) / 1000",
                "  lc_tcp = p[0.000000 + 0.000000 * lc_dl, 0.000000 + 0.000000 * lc_dl, 0.100000 + 1.000000 * lc_dl, "
                "0.000000, 0.000000, 0.000000]", "  set_tcp(lc_tcp)"]


def test_grammar_baseline_passes():
    assert post.ur_grammar(_prog("  movej({}, a=1.0, v=0.5000, r=0.0000)".format(Q6), "  sleep(1.000)",
                                 "  while not get_standard_digital_in(0):", "    sync()", "  end",
                                 "  rg_grip(50.0, 40.0)", *LENGTH_BLOCK)) == []


@pytest.mark.parametrize("text,mutant", [
    (_prog("  while not get_standard_digital_in(0):", "    sleep(1.000)", "  end"), "R1 io_wait body"),
    (_prog(*[("    sleep(1.000)" if "popup" in ln else ln) for ln in LENGTH_BLOCK]), "R1 tool length body"),
    ("def t():\n  sleep(1.000)\n", "R2 no end"),
    ("def t():\n  sleep(1.000)\n  end\nt()\n", "R5 indented end"),
    (_prog("  halt()"), "R3 halt"),
    (_prog('  sleep("x")'), "R3 sleep"),
    (_prog("  sync(1)"), "R3 sync"),
    (_prog('  popup("x")'), "R3 popup"),
    (_prog("  freedrive_mode()"), "built-in"),
    (_prog("  powerdown()"), "built-in"),
    (_prog("  textmsg(1)"), "built-in"),
    (_prog("  move_to(1)"), "R4 motion name"),
    (_prog("  servo_x(1)"), "R4 motion name"),
    (_prog("  set_tcp(1)"), "R4 set_tcp"),
    (_prog("  stopj(1)"), "R4 stopj"),
    ("def t(): # c\n  sleep(1.000)\nend\nt()\n", "R6 comment on def"),
    ("  def t():\n  sleep(1.000)\nend\nt()\n", "R6 indented def"),
    (_prog("  movej({}, a=1.0, v=0.5000, r=0.0000); servoj({})".format(Q6, Q6)), "R12 ; chaining"),
    (_prog("  sleep(nan)"), "R7 nan"),
    (_prog("  movej({}, a=inf, v=0.5000, r=0.0000)".format(Q6)), "R7 inf"),
    (_prog("  sleep(1e3)"), "R7 exponent"),
    (_prog("  set_standard_analog_out(0, nan)"), "R7 nan in a signed field"),
    (_prog("  movec(p[0.5, 0, 0.05, 0, 0, 0], p[0.6, 0, 0.05, 0, 0, 0], a=0.5, v=0.1, r=0)"), "movec"),
    (_prog("  sleep(1.000)\x0b  powerdown()"), "control character"),
])
def test_grammar_kills_the_round4_mutants(text, mutant):
    assert post.ur_grammar(text), mutant


def test_short_step_scan_kills_l2a_and_r11():
    # L2a: a movep after `if` on its line: what ran before it is not known (no parentheses: `if (` reads as a call)
    t = "def t():\n  movel({}, a=0.5, v=0.01, r=0)\n  if flag: movep({}, a=0.5, v=0.01, r=0) end\nend\n".format(
        P0, PFAR)
    assert any("no readable previous" in b for b in post.ur_short_movep(t))
    # R11: a call inside set_tcp's arguments (a still call, so only the inner rule forgets the previous target)
    t = "def t():\n  movel({}, a=0.5, v=0.01, r=0)\n  set_tcp(p[0, 0, 0, 0, 0, 0], sync())\n" \
        "  movep({}, a=0.5, v=0.01, r=0)\nend\n".format(P0, PFAR)
    assert any("no readable previous" in b for b in post.ur_short_movep(t))
