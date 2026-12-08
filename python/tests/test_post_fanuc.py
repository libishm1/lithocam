# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Native FANUC TP writer and read-back (lithocam.post_fanuc; owner decision 2026-12-06, 0.1.0a3), and plug-in posts
SIMULATION ONLY. Planted faults in a posted .LS (wrong configuration, a Cartesian CONFIG position, a dropped motion,
reordered I/O, an appended line, a wrong speed, a missing /END, ...) each refuse; the dome program round-trips; a
machine post through a plug-in is refused and its SIMULATION ONLY post works with its warning."""
import re

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

import fanuc_model  # noqa: E402
from cable_example import example_cable  # noqa: E402
from lithocam import post, post_fanuc, posts_compat  # noqa: E402
from lithocam.studio import api, dryrun, postchecks, program  # noqa: E402
from test_studio_api import write_dome_stl  # noqa: E402

# EXAMPLE frame numbers for the tests (no physical default: a cell states its own)
OPTS = {"fanuc_uframe": 1, "fanuc_utool": 2}
STAMP = ("26-12-06", "10:00:00")


@pytest.fixture
def fanuc(tmp_path, monkeypatch):
    return fanuc_model.register(tmp_path, monkeypatch)


def _records(s, n=8):
    recs = dryrun.records(s.station, s.robot, n)
    recs[0] = post.Rec("start", {"name": "Dome"})
    moves = [k for k, r in enumerate(recs) if r.kind in ("movej", "movel")]
    io = [(moves[1], post.Rec("io_set", {"port": 5, "value": True})),
          (moves[1], post.Rec("io_wait", {"port": 3, "value": True})),
          (moves[3], post.Rec("dwell", {"seconds": 0.5})),
          (moves[5], post.Rec("io_set", {"port": 5, "value": False})),
          (moves[6], post.Rec("pause", {"seconds": -1}))]
    for at, r in reversed(io):
        recs.insert(at + 1, r)
    return recs


def _renumber(text):
    """A planted program made consistent again: /MN line numbers, LINE_COUNT and P numbers renumbered, so the
    refusal comes from the comparison with the plan, not from the numbering."""
    L = text[:-1].split("\n")
    i_mn, i_pos = L.index("/MN"), L.index("/POS")
    mn, pmap = [], {}
    for k, ln in enumerate(L[i_mn + 1:i_pos], start=1):
        m = re.match(r"\s*\d+:(.*)$", ln)
        body = m.group(1)
        p = re.search(r"P\[(\d+)\]", body)
        if p:
            pmap[int(p.group(1))] = len(pmap) + 1
            body = body.replace(p.group(0), "P[{}]".format(pmap[int(p.group(1))]), 1)
        mn.append("{:4d}:{}".format(k, body))
    pos, k = [], i_pos + 1
    while k < len(L) - 1:
        n = int(re.match(r"P\[(\d+)\]", L[k]).group(1))
        if n in pmap:
            pos += ["P[{}]{{".format(pmap[n])] + L[k + 1:k + 6]
        k += 6
    head = [re.sub(r"LINE_COUNT\t= \d+;", "LINE_COUNT\t= {};".format(len(mn)), ln) for ln in L[:i_mn + 1]]
    return "\n".join(head + mn + ["/POS"] + pos + L[-1:]) + "\n"


def _line(text, pat):
    return next(ln for ln in text.split("\n") if re.search(pat, ln))


def _plants():
    def wrong_config(t):          # P[2] as a Cartesian position with a CONFIG string
        return re.sub(r"P\[2\]\{\n   GP1:\n\tUF : 1, UT : 2,\n[^\n]*\n[^\n]*\n",
                      "P[2]{\n   GP1:\n\tUF : 1, UT : 2,\t\tCONFIG : 'N U T, 0, 0, 0',\n\tX =  1500.000  mm,\tY =     "
                      "0.000  mm,\tZ =  1200.000  mm,\n\tW =   180.000 deg,\tP =     0.000 deg,\tR =     0.000 deg\n",
                      t, count=1)

    def flipped_wrist(t):         # P[2] with J5 negated: the other wrist configuration (flip)
        lines = t.split("\n")
        i = lines.index("P[2]{") + 4
        lines[i] = re.sub(r"J5=\s*(-?\d+\.\d+)", lambda m: "J5={:10.3f}".format(-float(m.group(1))), lines[i])
        return "\n".join(lines)

    def dropped_motion(t):
        lines = t.split("\n")
        i = next(k for k, ln in enumerate(lines) if re.match(r"\s*\d+:L P\[", ln))
        return _renumber("\n".join(lines[:i] + lines[i + 1:]))

    def reordered_io(t):
        a, b = _line(t, r"DO\[5\]=ON"), _line(t, r"WAIT DI\[3\]=ON")
        na, nb = a.split(":")[0], b.split(":")[0]
        return t.replace(a, "@@").replace(b, nb + ":" + a.split(":", 1)[1]).replace("@@", na + ":" + b.split(":", 1)[1])

    def appended_line(t):
        return _renumber(t.replace("\n/POS\n", "\n   0:  TIMER[1]=START ;\n/POS\n"))

    def wrong_speed(t):
        a = _line(t, r":J P\[\d+\] \d+% FINE")
        return t.replace(a, re.sub(r"(\d+)%", lambda m: "{}%".format(int(m.group(1)) + 10), a), 1)

    def wrong_linear_speed(t):
        a = _line(t, r":L P\[\d+\] \d+mm/sec FINE")
        return t.replace(a, re.sub(r"(\d+)mm/sec", lambda m: "{}mm/sec".format(int(m.group(1)) * 2), a), 1)

    def cnt(t):
        a = _line(t, r":L P\[\d+\] ")
        return t.replace(a, a.replace("FINE", "CNT50"), 1)

    def missing_end(t):
        return t[:-len("/END\n")]

    def wrong_uframe(t):
        return t.replace("\tUF : 1, UT : 2,", "\tUF : 3, UT : 2,", 1)

    def wrong_linkage(t):         # J3 written as the URDF joint (no J2/J3 linkage) for a move with J2 != 0
        lines = t.split("\n")
        k = next(i for i, ln in enumerate(lines) if re.search(r"J2=\s*[1-9]", ln))
        j2 = float(re.search(r"J2=\s*(-?\d+\.\d+)", lines[k]).group(1))
        lines[k] = re.sub(r"J3=\s*(-?\d+\.\d+)", lambda m: "J3={:10.3f}".format(float(m.group(1)) + j2), lines[k])
        return "\n".join(lines)

    def after_end(t):
        return t + "   1:  DO[9]=ON ;\n"

    def wrong_name(t):
        return t.replace("/PROG  DOME", "/PROG  DOME2", 1)

    def crlf(t):
        return t.replace("\n", "\r\n")

    # audit 2026-12-06 (fanuc_native_audit.md section 1): each one kills a read-back mutation that survived
    def attr_changed(t):          # :436
        return t.replace("PROTECT\t\t= READ_WRITE;", "PROTECT\t\t= READ;", 1)

    def second_end(t):            # :433
        return t.replace("\n/POS\n", "\n/POS\n/END\n", 1)

    def positions_out_of_order(t):    # :464 (each P[] still holds its own joints)
        L = t.split("\n")
        i = L.index("P[1]{")
        L[i:i + 12] = L[i + 6:i + 12] + L[i:i + 6]
        return "\n".join(L)

    def unused_position(t):       # :522
        L = t.split("\n")
        k = max(i for i, ln in enumerate(L) if re.fullmatch(r"P\[\d+\]\{", ln))
        L[k + 6:k + 6] = ["P[{}]{{".format(int(L[k][2:-2]) + 1)] + L[k + 1:k + 6]
        return "\n".join(L)

    def j_for_l(t):               # :544 (same speed text, so only the kind differs)
        a = _line(t, r":L P\[\d+\] \d+mm/sec FINE ;")
        return t.replace(a, a.replace(":L ", ":J ", 1), 1)

    def fine_mrot(t):             # :546
        a = _line(t, r":J P\[\d+\] \d+% FINE ;")
        return t.replace(a, a.replace("FINE ;", "FINE MROT ;"), 1)

    def wrong_utool(t):           # :556
        return t.replace("\tUF : 1, UT : 2,", "\tUF : 1, UT : 3,", 1)

    def wrong_uframe_num(t):      # :537
        return t.replace("   1:  UFRAME_NUM=1 ;", "   1:  UFRAME_NUM=3 ;", 1)

    def motion_letter(t):         # :537 (a statement posted as a J line)
        return t.replace("   1:  UFRAME_NUM=1 ;", "   1:J UFRAME_NUM=1 ;", 1)

    def tamper_0001(t):           # :61 JOINT_TOL_DEG: every J of P[2] +0.001 deg
        L = t.split("\n")
        i = L.index("P[2]{")
        for k in (i + 3, i + 4):
            L[k] = re.sub(r"(J\d=)\s*(-?\d+\.\d+)", lambda m: "{}{:10.3f}".format(m.group(1), float(m.group(2)) +
                                                                                  0.001), L[k])
        return "\n".join(L)

    def position_tag(t):
        return t.replace("P[1]{", "P[1:PIECE]{", 1)

    def non_ascii_tag(t):
        return t.replace("P[1]{", "P[1:Pièce]{", 1)

    def nbsp(t):
        return re.sub(r"J1= +", "J1= ", t, count=1)

    def control_char(t):
        return t.replace("!J2/J3 LINKAGE 1 ;", "!J2/J3\x1bLINKAGE 1 ;", 1)

    def second_statement(t):
        a = _line(t, r"DO\[5\]=ON ;")
        return t.replace(a, a[:-2] + " ; DO[9]=ON ;", 1)

    # audit round 3 (fanuc_fix2_audit.md): tabs in a J line, leading zeros, a changed stamp
    def tab_in(j):
        def plant(t):
            L = t.split("\n")
            k = L.index("P[2]{") + (3 if j == "J1" else 4)
            L[k] = re.sub(r"^\t{}= *".format(j), "\t{}=\t".format(j), L[k])
            return "\n".join(L)
        return plant

    def zero_line_number(t):
        return t.replace("\n   1:  UFRAME_NUM=1 ;", "\n0001:  UFRAME_NUM=1 ;", 1)

    def zero_p_number(t):
        a = _line(t, r":J P\[1\] ")
        return t.replace(a, a.replace("P[1]", "P[01]"), 1).replace("\nP[1]{\n", "\nP[01]{\n", 1)

    def zero_uf_ut(t):
        return t.replace("\tUF : 1, UT : 2,", "\tUF : 01, UT : 02,", 1)

    def other_stamp(t):           # CREATE and MODIFIED together
        return re.sub(r"DATE \d\d-\d\d-\d\d  TIME \d\d:\d\d:\d\d", "DATE 20-01-01  TIME 00:00:00", t)
    def zero_speed(pat, unit):    # round 4: a leading zero in a speed
        def plant(t):
            a = _line(t, pat)
            return t.replace(a, re.sub(r" (\d+){} ".format(unit), r" 0\g<1>{} ".format(unit), a), 1)
        return plant
    return {"speed 0NN%": (zero_speed(r":J P\[\d+\] \d+% FINE ;", "%"), r"posted 'P\[\d+\] 0\d+% FINE', planned a J"),
            "speed 0NNmm/sec": (zero_speed(r":L P\[\d+\] \d+mm/sec FINE ;", "mm/sec"),
                                r"posted 'P\[\d+\] 0\d+mm/sec FINE', planned a L"),
            "a tab after J1=":(tab_in("J1"), r"P\[2\] .*is not a joint position of group 1"),
            "a tab after J4=": (tab_in("J4"), r"P\[2\] .*is not a joint position of group 1"),
            "line number 0001": (zero_line_number, "is not /MN line 1: '0001:"),
            "P[01]": (zero_p_number, r"in /POS is not a position: 'P\[01\]"),
            "P[01] in /MN only": (lambda t: zero_p_number(t).replace("\nP[01]{\n", "\nP[1]{\n", 1),
                                  r"posted 'P\[01\] .*', planned a J move"),
            "UF : 01, UT : 02": (zero_uf_ut, r"P\[1\] .*is not a joint position of group 1"),
            "another CREATE and MODIFIED stamp": (other_stamp, "stamp 20-01-01 00:00:00 posted, 26-12-06 10:00:00 "
                                                               "planned"),"/ATTR changed": (attr_changed, "/ATTR block differs"),
            "a second /END": (second_end, "/END is not the last line only"),
            "positions out of order": (positions_out_of_order, r"P\[2\] .*out of order"),
            "an unused position": (unused_position, "not each used once"),
            "J move for an L move": (j_for_l, "a J move posted, L planned"),
            "FINE MROT": (fine_mrot, "'FINE MROT' posted, FINE planned"),
            "wrong tool frame": (wrong_utool, "UF 1 UT 3 posted, UF 1 UT 2 planned"),
            "wrong UFRAME_NUM": (wrong_uframe_num, "posted 'UFRAME_NUM=3', planned 'UFRAME_NUM=1'"),
            "a statement as a J line": (motion_letter, "posted 'J UFRAME_NUM=1', planned 'UFRAME_NUM=1'"),
            "+0.001 deg on P[2]": (tamper_0001, r"P\[2\] .*joints .* posted"),
            "position comment P[1:tag]": (position_tag, r"in /POS is not a position: 'P\[1:PIECE\]"),
            "non-ASCII position comment": (non_ascii_tag, "has the character 'è'"),
            "NBSP after J1=": (nbsp, r"has the character '\\xa0'"),
            "control character": (control_char, r"has the character '\\x1b'"),
            "two statements on a line": (second_statement, "is not /MN line"),
            "wrong CONFIG (Cartesian position)": (wrong_config, "Cartesian position with CONFIG"),
            "flipped wrist configuration": (flipped_wrist, r"P\[2\] .*joints .* posted"),
            "dropped motion": (dropped_motion, "/MN lines posted"),
            "reordered I/O": (reordered_io, "posted 'WAIT DI\\[3\\]=ON', planned 'DO\\[5\\]=ON'"),
            "appended line": (appended_line, "TIMER\\[1\\]=START"),
            "wrong joint speed": (wrong_speed, "speed .*% posted"),
            "wrong linear speed": (wrong_linear_speed, "mm/sec posted"),
            "CNT instead of FINE": (cnt, "CNT50"),
            "missing /END": (missing_end, "/END"),
            "wrong user frame": (wrong_uframe, "UF 3 UT 2 posted, UF 1 UT 2 planned"),
            "J3 without the J2/J3 linkage": (wrong_linkage, "joints .* posted"),
            "line after /END": (after_end, "/END"),
            "wrong program name": (wrong_name, "/PROG DOME2 posted"),
            "CR LF line ends": (crlf, "carriage return")}


def test_a_fanuc_program_reads_back_equal_to_the_plan(fanuc):
    s = api.Session(fanuc)
    recs = _records(s)
    done = program.write_checked(s.station, s.robot, recs, "fanuc", production=False, **OPTS)
    assert done.readback[0].startswith("FANUC TP read-back: PASS (/PROG DOME, /ATTR, ")
    assert "I/O: PASS (5 I/O, wait and stop statements, signal, value, order and place)" in done.readback
    assert any(r.startswith("joint targets: PASS (10 motions") for r in done.readback)
    t = done.text
    assert t.startswith("/PROG  DOME\n/ATTR\n") and t.endswith("\n/END\n") and t.isascii() and "\r" not in t
    assert "CONFIG" not in t and "CNT" not in t and "   1:  UFRAME_NUM=1 ;" in t and "   2:  UTOOL_NUM=2 ;" in t
    assert re.search(r"\n\s+\d+:  DO\[5\]=ON ;\n\s+\d+:  WAIT DI\[3\]=ON ;\n", t)
    assert re.search(r"\n\s+\d+:J P\[1\] 10% FINE ;\n", t) and re.search(r":L P\[\d+\] 50mm/sec FINE ;", t)
    n_mn = len(t.split("/MN\n")[1].split("/POS\n")[0].splitlines())
    assert "LINE_COUNT\t= {};".format(n_mn) in t
    want = [r.data["q"] for r in recs if r.kind in ("movej", "movel")]
    back = post.joint_targets(t, "fanuc")
    assert len(back) == len(want) and np.max(np.abs(np.asarray(back) - np.asarray(want))) < 2e-5
    # J3 carries the J2/J3 linkage of the R-2000iC/165F (factor 1): FANUC J3 = joint_3 - joint_2
    q = next(r.data["q"] for r in recs if r.kind == "movel" and abs(r.data["q"][1]) > 0.05)
    assert post_fanuc.fanuc_deg(q, 1)[2] == pytest.approx(np.degrees(q[2] - q[1]))
    assert post.program_name(t, "fanuc") == "DOME" and post.EXTENSIONS["fanuc"] == ".ls"


def test_every_planted_fault_refuses_the_post(fanuc, monkeypatch):
    s = api.Session(fanuc)
    recs = _records(s)
    real = post.write_files
    opts = dict(OPTS, fanuc_stamp=STAMP)
    for what, (plant, why) in _plants().items():
        text = real(recs, "fanuc", **dict(opts, **program.post_options(fanuc, "fanuc")))[0]
        assert plant(text) != text, what
        monkeypatch.setattr(post, "write_files", lambda *a, plant=plant, **k: [plant(t) for t in real(*a, **k)])
        with pytest.raises(program.PostRefused, match="does not read back equal to the plan") as e:
            program.write_checked(s.station, s.robot, recs, "fanuc", production=False, **opts)
        assert re.search(why, str(e.value)), (what, str(e.value))
        monkeypatch.setattr(post, "write_files", real)


def test_records_and_options_the_fanuc_writer_cannot_post_are_refused(fanuc):
    s = api.Session(fanuc)
    base = _records(s)
    o = dict(OPTS, **program.post_options(fanuc, "fanuc"))
    q = base[next(k for k, r in enumerate(base) if r.kind == "movej")].data["q"]

    def refused(recs, match, **opt):
        with pytest.raises(ValueError, match=match):
            post.write(recs, "fanuc", **dict(o, **opt))

    refused([post.Rec("start", {"name": "Pièce"})] + base[1:], "must be ASCII for FANUC TP")
    refused([post.Rec("start", {"name": "A_VERY_LONG_NAME"})] + base[1:], "at most 10 characters")
    refused(base, "user frame number", fanuc_uframe=None)
    refused(base, "tool frame number", fanuc_utool=None)
    refused(base, "J2/J3 linkage factor of this FANUC robot is not known", fanuc_j23=None)
    refused(base, "paging is refused for FANUC TP", max_lines=200)
    refused(base, "FANUC CNT is not related to a distance", blend_mm=2.0)
    for kind, data, match in [("movej", {"q": q, "e1": 10.0}, "external axis"),
                              ("movec", {"q": q}, r"is a circular move \(movec\), which the fanuc writer does not write"),  # shared rule
                              ("tool_length", {"id": "W7", "nominal_mm": 50, "tol_mm": 1, "tcp": np.eye(4).tolist()},
                               "measured tool length"),
                              ("table", {"deg": 90.0, "driven": "e1"}, "E1 values are written, but no role is declared for E1"),
                              ("call", {"name": "Pièce"}, "is not a routine name"),          # shared call-name rule
                              ("gripper", {"width": 40, "force": 20}, "gripper_call")]:
        at = len(base) - 1
        refused(base[:at] + [post.Rec(kind, data)] + base[at:], match)
    no_speed = [r for r in base if r.kind != "speed"]
    refused(no_speed, "no planned joint speed")
    blended = [post.Rec(r.kind, dict(r.data, r=0.002)) if r.kind == "movel" else r for r in base]
    refused(blended, r"record \d+ has radius 0.002 m")
    text = post.write(blended, "fanuc", fanuc_blend_as_fine=True, **o)
    assert "CNT" not in text and "!blended moves of the" in text
    assert post_fanuc.readback(blended, text, dict(o, fanuc_blend_as_fine=True))[0].startswith("FANUC TP read-back: PASS")


def _dome(fanuc, tmp_path):
    """(Session, result): the dome program planned on the FANUC model, collisions off."""
    stl = tmp_path / "dome.stl"
    write_dome_stl(stl)
    s = api.Session(fanuc, material="granite")
    s.load_part(stl, stock_margin=3.0)
    s.set_work_frame([1.6, 0.0, 0.3])
    s.add_target("approach", joints=np.degrees(program.HOME[fanuc]).tolist())
    p = s.program("Dome")
    p.add("set_tool", tool="W7")
    p.add("movej", target="approach", speed=20.0)
    p.add("raster", tool="W7", stepover=8.0, feed=600.0)
    p.add("movej", target="approach")
    example_cable(s)
    fanuc_model.enter_cell(s.station)          # the joint acceleration and unwind this model needs (TEST values)
    r = s.simulate("Dome", collisions=False)
    assert r.ok, r.errors[:3]
    return s, r


def test_a_home_in_the_other_wrist_configuration_is_refused_with_the_spindle_running(fanuc, tmp_path, monkeypatch):
    """Finding of 2026-12-07 (rc finisher), updated for dev/wrist-branch (4b721e0 / dc797c5, start_branch):
    with the fixture's former home (axis 5 +30 deg: wrist code 4, tool 30 deg above horizontal) and the 270 deg wrist
    window, start_branch keeps Home's wrist configuration (axis 5 > 0) for the dome's cuts, so the wrist no longer
    flips; the plan is still refused because the tool-up home breaks the tool-upright rule and nothing posts. Under a
    170 deg wrist window where code 4 has no cut solution, the cuts must take code 5 (axis 5 -36 deg) and the transit
    from home is still refused as a wrist configuration change with the spindle running."""
    from cable_example import FIXTURE_CABLE, FIXTURE_DATE
    monkeypatch.setitem(program.HOME, fanuc, [0.0, 0.0, 0.0, 0.0, 0.523599, 0.0])
    stl = tmp_path / "dome.stl"
    write_dome_stl(stl)

    def _run(cable=None):
        s = api.Session(fanuc, material="granite")
        s.load_part(stl, stock_margin=3.0)
        s.set_work_frame([1.6, 0.0, 0.3])
        s.add_target("approach", joints=np.degrees(program.HOME[fanuc]).tolist())
        p = s.program("Dome")
        p.add("set_tool", tool="W7")
        p.add("movej", target="approach", speed=20.0)
        p.add("raster", tool="W7", stepover=8.0, feed=600.0)
        p.add("movej", target="approach")
        if cable is not None:
            s.station.cable_allowance = cable
        example_cable(s)
        return s, s.simulate("Dome", collisions=False)

    # 270 deg window: start_branch keeps Home's wrist branch (axis 5 > 0); tool-up home is still refused
    s, r = _run()
    assert not r.ok
    moves = [x for x in r.expansion.records if x.kind in ("movej", "movel")]
    assert moves and all(x.data["q"][4] > 0.0 for x in moves)
    assert any("not proven to keep the tool at or below horizontal" in e for e in r.errors), r.errors
    assert any("above horizontal" in e for e in r.errors), r.errors
    with pytest.raises(api.ApiError, match="not posted"):
        s.post("Dome", "fanuc", result=r, options=dict(OPTS, fanuc_blend_as_fine=True), allow_no_collisions=True,
               allow_unknown_payload=True)

    # 170 deg window: Home's wrist branch (axis 4 = -180 deg) does not fit, so the transit flips the wrist and refuses
    s2, r2 = _run({"wrist": {"measured_deg": 170.0, "date": FIXTURE_DATE}, "table": dict(FIXTURE_CABLE["table"])})
    assert not r2.ok
    assert any("changes the arm or wrist configuration with the spindle running" in e for e in r2.errors), r2.errors
    assert any("above horizontal" in e for e in r2.errors), r2.errors
    with pytest.raises(api.ApiError, match="not posted"):
        s2.post("Dome", "fanuc", result=r2, options=dict(OPTS, fanuc_blend_as_fine=True), allow_no_collisions=True,
                allow_unknown_payload=True)


def test_the_dome_program_round_trips_through_session_post(fanuc, tmp_path):
    s, r = _dome(fanuc, tmp_path)
    # the Studio's ready list asks about the tool load for FANUC too (post_fanuc refuses an unknown mass and a
    # placeholder centre of gravity without the answer; audit 2026-12-06)
    rows = postchecks.post_checks(s.station, s.station.programs[0], r.expansion, s._tool_map(), "fanuc",
                                  robot=s.robot, write=False)
    assert {"payload", "cog"} <= {x.key for x in rows}
    flags = dict(result=r, allow_no_collisions=True, allow_unknown_payload=True)
    with pytest.raises(api.ApiError, match="the plan blends moves"):
        s.post("Dome", "fanuc", options=dict(OPTS), **flags)
    out = tmp_path / "out"
    out.mkdir()
    text = s.post("Dome", "fanuc", path=out / "DOME.ls", options=dict(OPTS, fanuc_blend_as_fine=True), **flags)
    assert (out / "DOME.ls").read_bytes() == text.encode("ascii") and [x.name for x in out.iterdir()] == ["DOME.ls"]
    rb = s.last_post.readback
    moves = [x for x in r.expansion.records if x.kind in ("movej", "movel")]
    assert rb[0].startswith("FANUC TP read-back: PASS") and "{} /POS positions".format(len(moves)) in rb[0]
    assert any(x.startswith("joint targets: PASS ({} motions".format(len(moves))) for x in rb)
    back = post.joint_targets((out / "DOME.ls").read_text(encoding="ascii"), "fanuc")
    assert np.max(np.abs(np.asarray(back) - np.asarray([m.data["q"] for m in moves]))) < 2e-5
    assert "!lithocam post gate:" in text and "WARNING: blended moves of the plan posted FINE" in " ".join(
        s.last_post.warnings)
    with pytest.raises(api.ApiError, match="simulation_only is for plug-in posts"):
        s.post("Dome", "fanuc", options=dict(OPTS, fanuc_blend_as_fine=True), simulation_only=True, **flags)


def test_audit_refusals_the_fanuc_writer_had_missed(fanuc):
    """fanuc_native_audit.md sections 2, 3, 4 and 6 (2026-12-06): each record or option refuses with its reason; none
    posts silently (a PAUSE, a speed kept, 'NONE', 'nan')."""
    s = api.Session(fanuc)
    base = _records(s)
    o = dict(OPTS, **program.post_options(fanuc, "fanuc"))
    nan, inf = float("nan"), float("inf")
    at = len(base) - 1
    mv = next(k for k, r in enumerate(base) if r.kind in ("movej", "movel"))
    ml = next(k for k, r in enumerate(base) if r.kind == "movel")
    mj = next(k for k, r in enumerate(base) if r.kind == "movej")
    sp = next(k for k, r in enumerate(base) if r.kind == "speed")

    def refused(recs, match, **opt):
        with pytest.raises(ValueError, match=match):
            post.write(recs, "fanuc", **dict(o, **opt))

    def ins(rec, k=at):
        return base[:k] + [rec] + base[k:]

    def swap(k, **d):
        return base[:k] + [post.Rec(base[k].kind, dict(base[k].data, **d))] + base[k + 1:]

    def passes(recs, **opt):
        t = post.write(recs, "fanuc", **dict(o, **opt))
        assert post_fanuc.readback(recs, t, dict(o, **opt))[0].startswith("FANUC TP read-back: PASS")
        return t
    # refusal-test survivors: max_bytes / part_name (:128), E2 (:292), bool user frame (:113), TCP clash (:267)
    refused(base, "paging is refused for FANUC TP", max_bytes=1000)
    refused(base, "paging is refused for FANUC TP", part_name="P{k}")
    refused(ins(post.Rec("movej", {"q": base[mj].data["q"], "e2": 5.0})), "external axis")
    refused(base, "user frame number", fanuc_uframe=True)
    T1, T2 = np.eye(4), np.eye(4)
    T2[2, 3] = 0.25
    tool = [post.Rec("tool", {"id": "T1", "tcp": T1.tolist()}), post.Rec("tool", {"id": "T2", "tcp": T2.tolist()})]
    refused(base[:mv] + tool + base[mv:], "another TCP than an earlier tool on tool frame 2", allow_unknown_payload=True)
    # MN_MAX (:355): 9999 /MN lines post, 10000 refuse
    head = len(post_fanuc.statements([post.Rec("start", {"name": "LONG"}), post.Rec("end")], o)[1])
    many = [post.Rec("start", {"name": "LONG"})] + [post.Rec("comment", {"text": "c"})] * (9999 - head)
    assert "LINE_COUNT\t= 9999;" in post_fanuc.write(many + [post.Rec("end")], o)
    with pytest.raises(ValueError, match="10000 lines, more than 9999"):
        post_fanuc.write(many + [post.Rec("comment", {"text": "c"}), post.Rec("end")], o)
    # section 1: write and read-back without a start (or end) record refuse; no program without UFRAME_NUM, UTOOL_NUM
    text = post_fanuc.write(base, o)
    for bad in (base[1:], base[:-1], base[:3] + [base[0]] + base[3:]):
        with pytest.raises(ValueError, match="a start record first and an end record last"):
            post_fanuc.write(bad, o)
        with pytest.raises(ValueError, match="a start record first and an end record last"):
            post_fanuc.readback(bad, text, o)
    # section 2: the linkage factor is an int; joint_targets reads the header line only
    refused(base, "J2/J3 linkage factor of this FANUC robot is not known", fanuc_j23=1.0)
    c = ins(post.Rec("comment", {"text": "J2/J3 LINKAGE 0"}))
    t = passes(c)
    assert ":  !J2/J3 LINKAGE 0 ;" in t and "   3:  !J2/J3 LINKAGE 1 ;" in t
    want = [r.data["q"] for r in base if r.kind in ("movej", "movel")]
    assert np.max(np.abs(np.asarray(post.joint_targets(t, "fanuc")) - np.asarray(want))) < 2e-5
    with pytest.raises(ValueError, match="header does not state its J2/J3 linkage factor"):
        post.joint_targets(t.replace("   3:  !J2/J3 LINKAGE 1 ;", "   3:  !J2/J3 LINKAGE 7 ;"), "fanuc")
    # section 3: no tool frame look-ahead; table driven other than operator or I/O; name None
    W7 = post.Rec("tool", {"id": "W7", "tcp": T2.tolist()})
    refused(base[:mv + 1] + [W7] + base[mv + 1:], "comes before any tool record", fanuc_utool={"W7": 3},
            allow_unknown_payload=True)
    t = passes(base[:mv] + [W7] + base[mv:], fanuc_utool={"W7": 3}, allow_unknown_payload=True)
    assert t.count("UTOOL_NUM=3 ;") == 1 and "UT : 3," in t and "UT : 2," not in t
    for drv in ("e2", "e1_e2", "positioner"):
        refused(ins(post.Rec("table", {"deg": 90.0, "driven": drv})), "drives the table as '{}'".format(drv))
    refused(ins(post.Rec("table", {"deg": nan})), "not a finite angle")
    t = passes(ins(post.Rec("table", {"deg": 90.0, "driven": "operator"})))
    assert ":  !90.000 deg, then ;" in t and ":  PAUSE ;" in t
    refused([post.Rec("start", {"name": None})] + base[1:], "program name is None, not a text")
    # section 4: a NaN blend radius (FINE posted silently before), with or without fanuc_blend_as_fine
    for rv in (nan, inf, -0.001, True):
        refused(swap(ml, r=rv), "blend radius")
        refused(swap(ml, r=rv), "blend radius", fanuc_blend_as_fine=True)
    # section 6: speeds (0.0 kept the earlier speed before; inf leaked OverflowError), waits, ports, joints, text
    for key, m in (("joint", "joint speed of"), ("linear", "linear speed")):
        for v in (0.0, nan, inf, True, -1.0):
            refused(swap(sp, **{key: v}), m)
    for v in (0.0, nan, inf, True, -5.0):
        refused(swap(ml, v=v), "linear speed")
    for v in (0.0, nan, inf, True, -0.5):
        refused(swap(mj, vj=v), "joint speed of")
    for v in (nan, inf, -5.0, True):
        # the shared wait rule (post.checked_waits) refuses it before the FANUC writer (merge 2026-12-06)
        refused(ins(post.Rec("dwell", {"seconds": v})), r"\(dwell\) waits .*(finite time of 0 s or more|not a number|is a number of seconds)")
    for v in (nan, inf, True):
        refused(ins(post.Rec("pause", {"seconds": v})), r"\(pause\) waits .*(a pause needs a finite time|is a number of seconds)")
    for kind in ("io_set", "io_wait"):
        for p in (0, -1, True, 2.5, None):
            refused(ins(post.Rec(kind, {"port": p, "value": True})), "I/O port")
    refused(swap(mj, q=[nan, 0, 0, 0, 0, 0]), "not six finite numbers")
    t = passes(base[:mv + 1] + [post.Rec("dwell", {"seconds": -0.0}),
                                post.Rec("movej", {"q": [-0.0, -1e-7, 0.0, 0.1, -1e-7, 0.0]})] + base[mv + 1:])
    assert "WAIT 0.00(sec)" in t and "-0.00" not in t and "J1=     0.000 deg,\tJ2=     0.000 deg" in t
    t = passes(base[:at] + [post.Rec("comment", {"text": "a\x00b\x1bc\td"}),
                            post.Rec("pause", {"seconds": -1, "text": "go\x07"})] + base[at:])
    assert ":  !a?b?c d ;" in t and ":  MESSAGE[go?] ;" in t
    assert all(" " <= ch <= "~" or ch in "\t\n" for ch in t)
    refused(ins(post.Rec("gripper", {"width": 40, "force": 20})), "no ';' inside",
            gripper_call="CALL GRIP ; DO[9]=ON")


def test_audit_round_3_refusals(fanuc):
    """fanuc_fix2_audit.md (round 3): call names, empty gripper statements, non-printable statements, TCP, stamps,
    the L speed bound, -0.000 in the UTOOL comment, the linkage header line."""
    s = api.Session(fanuc)
    base = _records(s)
    o = dict(OPTS, **program.post_options(fanuc, "fanuc"))
    at = len(base) - 1
    mv = next(k for k, r in enumerate(base) if r.kind in ("movej", "movel"))
    ml = next(k for k, r in enumerate(base) if r.kind == "movel")

    def refused(recs, match, **opt):
        with pytest.raises(ValueError, match=match):
            post.write(recs, "fanuc", **dict(o, **opt))

    def ins(rec, k=at):
        return base[:k] + [rec] + base[k:]
    for nm in (None, True, 7, ""):
        # the shared call-name rule (post.check_call_names) refuses it before the FANUC writer (merge 2026-12-06)
        refused(ins(post.Rec("call", {"name": nm})), "\\(call\\) names {} is not a routine name".format(
            re.escape(repr(str(nm)))))
    grip = ins(post.Rec("gripper", {"width": 40, "force": 20}))
    for g, m in ((";", "no TP instruction"), ("   ", "no TP instruction"), ("!only a comment", "no TP instruction"),
                 (".,-", "not a TP statement"), ("CALL G\x1b", "control character '\\\\x1b': a program line holds no control character")):
        refused(grip, m, gripper_call=g)
    t = post.write(grip, "fanuc", **dict(o, gripper_call="CALL GRIP ;"))
    assert ":  CALL GRIP ;" in t
    T = np.eye(4)
    for bad in (float("nan"), float("inf")):
        Tb = T.copy()
        Tb[0, 3] = bad
        refused(base[:mv] + [post.Rec("tool", {"id": "T1", "tcp": Tb.tolist()})] + base[mv:],
                "not a 4x4 matrix of finite numbers", allow_unknown_payload=True)
    t = post.write(base[:mv] + [post.Rec("tool", {"id": "T1", "tcp": T.tolist()})] + base[mv:], "fanuc",
                   **dict(o, allow_unknown_payload=True))
    assert "-0.000" not in t and "!UTOOL 2 = tool T1: X ;" in t
    for v in (1e308, 10000.0):
        refused(base[:ml] + [post.Rec("movel", dict(base[ml].data, v=v))] + base[ml + 1:], "over 9999 mm/sec")
    assert ":L P[" in post.write(base[:ml] + [post.Rec("movel", dict(base[ml].data, v=9999.0))] + base[ml + 1:],
                                 "fanuc", **o)
    # stamps: a given fanuc_stamp is written and read back; impossible dates refuse
    t = post_fanuc.write(base, dict(o, fanuc_stamp=STAMP))
    assert post_fanuc.readback(base, t, dict(o, fanuc_stamp=STAMP))[0].startswith("FANUC TP read-back: PASS")
    for d, tm in (("26-13-01", "10:00:00"), ("26-02-30", "10:00:00"), ("26-12-06", "24:00:00"), ("2026-12-06", "1:0:0")):
        with pytest.raises(ValueError, match="is not a date YY-MM-DD and a time HH:MM:SS"):
            post_fanuc.write(base, dict(o, fanuc_stamp=(d, tm)))
    bad = re.sub(r"DATE \d\d-\d\d-\d\d  TIME \d\d:\d\d:\d\d", "DATE 99-99-99  TIME 99:99:99", t)
    with pytest.raises(ValueError, match="is not a date"):
        post_fanuc.readback(base, bad, o)
    # the linkage line is read from the header only: as a J line, or without UFRAME_NUM, it refuses
    for tampered in (t.replace("   3:  !J2/J3 LINKAGE 1 ;", "   3:J !J2/J3 LINKAGE 1 ;"),
                     t.replace("   1:  UFRAME_NUM=1 ;", "   1:  !UFRAME ;")):
        with pytest.raises(ValueError, match="header does not state its J2/J3 linkage factor"):
            post.joint_targets(tampered, "fanuc")


def test_audit_round_4_bounds_and_read_back(fanuc, monkeypatch):
    """fanuc_fix3_audit.md (round 4): huge ints refuse cleanly (no OverflowError), every unit has a bound (refused,
    never clamped), no -0.000 in /POS, short stamps, a non-4x4 TCP, UTOOL_NUM=02, the stamp checked by write_checked."""
    s = api.Session(fanuc)
    base = _records(s)
    o = dict(OPTS, **program.post_options(fanuc, "fanuc"), allow_unknown_payload=True)
    at = len(base) - 1
    mv = next(k for k, r in enumerate(base) if r.kind in ("movej", "movel"))
    ml = next(k for k, r in enumerate(base) if r.kind == "movel")
    mj = next(k for k, r in enumerate(base) if r.kind == "movej")
    big = 10 ** 400

    def refused(recs, match, **opt):
        with pytest.raises(ValueError, match=match):
            post.write(recs, "fanuc", **dict(o, **opt))

    def passes(recs, **opt):
        t = post.write(recs, "fanuc", **dict(o, **opt))
        assert post_fanuc.readback(recs, t, dict(o, **opt))[0].startswith("FANUC TP read-back: PASS")
        return t

    def ins(rec, k=at):
        return base[:k] + [rec] + base[k:]

    def swap(k, **d):
        return base[:k] + [post.Rec(base[k].kind, dict(base[k].data, **d))] + base[k + 1:]

    def tool(T):
        return base[:mv] + [post.Rec("tool", {"id": "T1", "tcp": T})] + base[mv:]
    # 10**400: a clean refusal, never a raw OverflowError
    refused(swap(ml, v=big), "linear speed")
    refused(swap(mj, vj=big), "joint speed of")
    refused(ins(post.Rec("dwell", {"seconds": big})), r"\(dwell\) waits .*a dwell time this large is not a number")
    refused(ins(post.Rec("pause", {"seconds": big})), r"\(pause\) waits .*a pause time this large is not a number")
    refused(ins(post.Rec("io_set", {"port": big, "value": True})), "I/O port")
    refused(swap(mj, q=[big, 0, 0, 0, 0, 0]), "not six finite numbers")
    T = np.eye(4).tolist()
    T[0][3] = big
    refused(tool(T), "not a 4x4 matrix of finite numbers")
    refused(tool(np.eye(3).tolist()), "not a 4x4 matrix of finite numbers")
    # bounds (rules): each one over refuses, at the bound posts
    for x, ok in ((1e306, False), (10.5, False), (9.5, True)):
        T = np.eye(4)
        T[0, 3] = x
        if ok:
            assert "UTOOL_NUM=2 ;" in passes(tool(T.tolist()))
        else:
            refused(tool(T.tolist()), "m from the flange, more than 10 m")
    for p in ([-10.5, 0, 0], [0, 10.5, 0], [0, 0, 10.5], [6.0, 6.0, 6.0]):     # round 5: distance, any axis or sign
        T = np.eye(4)
        T[:3, 3] = p
        refused(tool(T.tolist()), "m from the flange, more than 10 m")
    # the shared wait rule (post.checked_waits, 16384 s: binary32 at 1 ms) refuses them before the FANUC writer's 86400 s
    refused(ins(post.Rec("dwell", {"seconds": 86400.5})), "a dwell of more than 16384 s is refused")
    refused(ins(post.Rec("pause", {"seconds": 1e308})), "a pause of more than 16384 s is refused")
    refused(ins(post.Rec("pause", {"seconds": 86400.5})), "a pause of more than 16384 s is refused")
    # the edge is the shared rule's 16384 s (stricter than post_fanuc.WAIT_MAX_S 86400 s, which stays in the writer)
    refused(ins(post.Rec("dwell", {"seconds": 86400.0})), "a dwell of more than 16384 s is refused")
    assert "WAIT 16384.00(sec)" in passes(ins(post.Rec("dwell", {"seconds": 16384.0})))
    refused(ins(post.Rec("io_set", {"port": 10000, "value": True})), "whole number 1..9999")
    assert "DO[9999]=ON" in passes(ins(post.Rec("io_set", {"port": 9999, "value": True})))
    for k, v in (("fanuc_uframe", 100), ("fanuc_utool", 100), ("fanuc_utool", {"W7": 100}), ("fanuc_uframe", big)):
        refused(base, "0..99|1..99", **{k: v})
    assert "UFRAME_NUM=99 ;" in passes(base, fanuc_uframe=99)
    q = list(base[mj].data["q"])
    for j1, ok in ((np.radians(1000.5), False), (1e306, False), (np.radians(999.0), True)):
        if ok:
            passes(swap(mj, q=[j1] + q[1:]))
        else:
            refused(swap(mj, q=[j1] + q[1:]), "beyond 1000 deg")
    # round 5: a negative joint, and J3 beyond the bound only through the J2/J3 linkage (J3 = -500 - 600 deg)
    for qq in ([np.radians(-1000.5)] + q[1:], [0.0, np.radians(600.0), np.radians(-500.0), 0.0, 0.0, 0.0]):
        refused(swap(mj, q=qq), "beyond 1000 deg")
    for d in (3600.5, 1e308, -3601.0):
        refused(ins(post.Rec("table", {"deg": d})), r"within \+-3600 deg")
    passes(ins(post.Rec("table", {"deg": -3600.0})))
    t = passes(ins(post.Rec("table", {"deg": -0.0004})))       # round 5: no '-0.000' in the table comment
    assert ":  !0.000 deg, then ;" in t and "-0.000" not in t
    # read-back: no -0.000 in /POS; short stamps; UTOOL_NUM=02 in the header
    zr = base[:mv + 1] + [post.Rec("movej", {"q": [-0.0, -1e-7, 0.0, 0.1, -1e-7, 0.0]})] + base[mv + 1:]
    t = passes(zr)
    with pytest.raises(ValueError, match="is not a joint position of group 1"):
        post_fanuc.readback(zr, t.replace("J1=     0.000 deg,\tJ2=     0.000", "J1=    -0.000 deg,\tJ2=     0.000"), o)
    for st in (("26-1-6", "1:0:0"), ("26-12-6", "10:00:00"), ("26-12-06", "1:00:00")):
        with pytest.raises(ValueError, match="is not a date YY-MM-DD and a time HH:MM:SS"):
            post_fanuc.check_stamp(st)
    with pytest.raises(ValueError, match="header does not state its J2/J3 linkage factor"):
        post.joint_targets(t.replace("   2:  UTOOL_NUM=2 ;", "   2:  UTOOL_NUM=02 ;"), "fanuc")
    # write_checked states the stamp it writes, so a CREATE + MODIFIED tamper refuses without a fanuc_stamp option
    real = post.write_files
    monkeypatch.setattr(post, "write_files", lambda *a, **k: [re.sub(
        r"DATE \d\d-\d\d-\d\d  TIME \d\d:\d\d:\d\d", "DATE 20-01-01  TIME 00:00:00", x) for x in real(*a, **k)])
    with pytest.raises(program.PostRefused, match=r"stamp 20-01-01 00:00:00 posted, .* planned \(fanuc_stamp\)"):
        program.write_checked(s.station, s.robot, base, "fanuc", production=False, **OPTS)
    monkeypatch.setattr(post, "write_files", real)
    assert program.write_checked(s.station, s.robot, base, "fanuc", production=False, **OPTS).readback


def test_the_studio_asks_about_the_tool_load_for_fanuc(fanuc, tmp_path, monkeypatch):
    """Audit round 3: the Studio's post gate and Post (app.py post_gate, _post) ask about a placeholder centre of
    gravity and an unknown mass for FANUC too (offscreen Qt)."""
    import copy
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from lithocam.studio import app as A
    A.offscreen_guard()
    QApplication.instance() or QApplication([])
    s, r = _dome(fanuc, tmp_path)
    w = A.Studio()
    try:
        w._set_robot(fanuc)
        w.station = copy.deepcopy(s.station)
        prog = w.station.programs[0]
        ex = copy.deepcopy(r.expansion)
        # the plan as made (collisions off: the kinematic model has no collision meshes); until 2026-12-07 it was marked
        # as checked, and the post gate's fail-closed swept rule (no swept check of a non-cutting motion) now blocks
        # such a plan before the load questions this test is about
        ex.key = program.station_key(w.station, prog, False)
        w.expansion, w._expanded_prog = ex, prog
        w.stock_run, w.step_feeds, w.leftover, w._posted_key = None, {}, None, None
        w._rebuild_tree()
        w.post_box.setCurrentIndex(w.post_box.findData("fanuc"))
        assert w.post_box.currentData() == "fanuc"
        monkeypatch.setattr(A.QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "DOME.ls"), ""))
        for upd, ask, title in (({"mass": 7.5, "cog": [0.0, 0.0, 120.0], "cog_case": "placeholder"},
                                 "the centre of gravity of tool W7 is a placeholder", "Centre of gravity is a placeholder"),
                                ({"mass": None, "cog_case": ""}, "the weight of tool W7 is not known", "Payload unknown")):
            for rec in ex.records:
                if rec.kind == "tool":
                    rec.data.update(upd)
            w._gate_cache = None
            assert any(a.startswith(ask) for a in w.post_gate()["asks"]), w.post_gate()
            asked = []
            monkeypatch.setattr(w, "_confirm", lambda title_, text_: asked.append(title_) or True)
            w._post()
            assert title in asked, (asked, w.log.toPlainText()[-500:])
    finally:
        for th, _ in getattr(w, "_threads", []):
            th.quit()
            th.wait(5000)
        w.close()


def test_a_fanuc_station_profile_with_a_line_limit_is_refused_and_ls_files_have_byte_rules(fanuc):
    """Audit 2026-12-06 section 3 and 6: a FANUC station's max_lines (a reloaded or edited profile) was silently
    ignored; .LS files had no byte rule."""
    from lithocam import controller
    from lithocam.studio import progwrite
    s = api.Session(fanuc)
    recs = _records(s)
    for k, v in (("max_lines", 50), ("max_bytes", 4000), ("module_naming", "{name}_X{k}"), ("part_name", "P{k}")):
        s.station.controller = dict(controller.default_profile(s.station.robot, "fanuc"), state="edited",
                                    history=[{"kind": "edit"}], **{k: v})
        with pytest.raises(program.PostRefused, match="profile sets {} {} and lithocam posts a FANUC TP program as "
                                                      "one file".format(k, re.escape(str(v)))):
            program.write_checked(s.station, s.robot, recs, "fanuc", production=False, **OPTS)
    s.station.controller = None
    assert program.write_checked(s.station, s.robot, recs, "fanuc", production=False, **OPTS).readback
    assert progwrite.byte_check("DOME.ls", b"/PROG  DOME\n/END\n") == ""
    assert progwrite.byte_check("DOME.LS", b"/PROG  DOME\r\n/END\r\n") == "DOME.LS: CR LF line ends; FANUC TP needs LF"
    assert "is not ASCII; FANUC TP needs ASCII" in progwrite.byte_check("DOME.ls", "P[1:Pièce]{\n".encode())
    # audit round 3: control bytes (not tab, LF, CR) refuse in every kind; tabs stay allowed
    for name, eol in (("DOME.ls", b"\n"), ("Main.src", b"\r\n"), ("Main.mod", b"\n"), ("m.script", b"\n"),
                      ("p.nc", b"\n")):
        assert progwrite.byte_check(name, b"a\tb" + eol + b"c" + eol) == ""
        for c in (b"\x00", b"\x07", b"\x1b", b"\x7f", b"\x0c"):
            assert "is the control character 0x{:02x}".format(c[0]) in progwrite.byte_check(
                name, b"a" + eol + b"!x" + c + b"y" + eol), (name, c)


def _rapid_dome(tmp_path):
    stl = tmp_path / "dome.stl"
    write_dome_stl(stl)
    s = api.Session("irb6700", material="granite")
    s.load_part(stl, stock_margin=3.0)
    s.set_work_frame([1.6, 0.0, 0.3])
    s.add_target("approach", joints=np.degrees(program.HOME["irb6700"]).tolist())
    p = s.program("Main")
    p.add("set_tool", tool="W7")
    p.add("movej", target="approach", speed=20.0)
    p.add("raster", tool="W7", stepover=8.0, feed=600.0)
    p.add("movej", target="approach")
    return example_cable(s)


def test_a_plug_in_machine_post_is_refused_and_simulation_only_posts_with_its_warning(tmp_path):
    s = _rapid_dome(tmp_path)
    # the spindle's mass entered (the hx3c sizes and 25 kg, TEST fixture source): the RAPID plug-in refuses an unknown
    # payload under ruling D10, SIMULATION ONLY included (wiresaw fixes 12), which this test is not about
    import json
    from lithocam.studio import spindles
    from cable_example import FIXTURE_NOTE
    s.station.spindle = dict(json.loads(json.dumps(spindles.to_dict(spindles.preset("hx3c")))), source=FIXTURE_NOTE)
    r = s.simulate("Main", collisions=False)
    assert r.ok
    with pytest.raises(api.ApiError, match="abb_rapid_irc5 is not yet verified for machine use; SIMULATION ONLY "
                                           "available"):
        s.post("Main", "abb_rapid_irc5", result=r, allow_no_collisions=True)
    out = tmp_path / "Main.mod"
    text = s.post("Main", "abb_rapid_irc5", path=out, result=r, allow_no_collisions=True, simulation_only=True)
    sim = tmp_path / "Main_SIMONLY.mod"                     # the files carry SIMONLY as the program does
    assert "Main_SIMONLY" in text and "SIMULATION ONLY" in text and sim.read_bytes() == text.encode("utf-8")
    assert not out.exists() and s.last_post.path == str(sim)
    assert s.last_post.simulation_only and s.last_post.warnings[0] == posts_compat.sim_warning("abb_rapid_irc5")
    assert s.last_post.readback == ["plug-in read-back (parsed): PASS"]
    # the Studio's ready list checks the SIMULATION ONLY program
    recs = program.gate_records(s.station, r.expansion, False, True, s._tool_map())
    w = postchecks.write_program(s.station, s.robot, r.expansion, recs, "abb_rapid_irc5")
    assert w.same and w.readback == "PASS (SIMULATION ONLY)" and "Main_SIMONLY" in w.text
    assert w.warnings[0] == posts_compat.sim_warning("abb_rapid_irc5")


def test_the_vendored_fanuc_plug_in_is_simulation_only_too(fanuc, tmp_path):
    """The FANUC plug-in posts stay plug-ins (native None): a FANUC station's machine program is the native writer's;
    a records list posts through fanuc_r30ia only as SIMULATION ONLY on the gate paths."""
    assert posts_compat.info("fanuc_r30ia").native is None
    s = api.Session(fanuc)
    with pytest.raises(api.ApiError, match="is for"):
        s.post("Main", "fanuc_r30ia", collisions=False, allow_no_collisions=True)
    recs = posts_compat.simulation_only(_records(s), "fanuc_r30ia")
    assert posts_compat.is_simulation_only(recs) and recs[0].data["name"] == "Dome_SIMONLY"
    assert not posts_compat.is_simulation_only(_records(s))
    assert posts_compat.simulation_only(recs, "fanuc_r30ia")[0].data["name"] == "Dome_SIMONLY"    # once
