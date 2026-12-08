# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""I/O read-back for native KRL and RAPID (claim C3, posted = plan, I/O included; owner decision 2026-12-06): every
I/O and wait statement of the posted program is compared with the plan's I/O records (signal, value, order, place in
the motion stream); a wrong output number, a wrong value, a swapped order, a dropped wait, a moved or an extra
statement each refuse, in a single file and in a bundle."""
import re

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import post, posts_compat  # noqa: E402
from lithocam.studio import api, dryrun, pagebundle, program  # noqa: E402

ROBOT = {"krl": "kr120", "rapid": "irb6700"}



def _sim(recs, dialect):
    """The records as a SIMULATION ONLY post of a plug-in post (posts_compat.simulation_only; owner decision
    2026-12-06: post.write and posts_compat.write hand out SIMULATION ONLY text only); a native dialect's unchanged."""
    return posts_compat.simulation_only(recs, dialect) if posts_compat.is_post(dialect) else recs

def _session(dialect, max_lines=None):
    s = api.Session(ROBOT[dialect])
    if dialect == "krl":
        s.set_generation("KR C4")
    if max_lines:
        s.set_controller(max_lines=max_lines, source="Shop limit sheet rev B, page 2", allow_change_limits=True)
    return s


def _records(s, n=40):
    """The dry run moves with I/O between them: an output on, a wait for an input, a dwell, an output off and a
    stop, each after a known motion."""
    recs = dryrun.records(s.station, s.robot, n)
    moves = [k for k, r in enumerate(recs) if r.kind in ("movej", "movel")]
    io = [(moves[3], post.Rec("io_set", {"port": 5, "value": True})),
          (moves[3], post.Rec("io_wait", {"port": 3, "value": True})),
          (moves[10], post.Rec("dwell", {"seconds": 0.5})),
          (moves[20], post.Rec("io_set", {"port": 5, "value": False})),
          (moves[30], post.Rec("pause", {"seconds": -1}))]
    for at, r in reversed(io):                     # last first, so earlier places stay valid and order is kept
        recs.insert(at + 1, r)
    return recs


def _lines(dialect):
    return {"krl": {"on": "$OUT[5] = TRUE", "off": "$OUT[5] = FALSE", "wait": "WAIT FOR $IN[3] == TRUE"},
            "rapid": {"on": "SetDO DO_5, 1;", "off": "SetDO DO_5, 0;", "wait": "WaitDI DI_3, 1;"}}[dialect]


def _plants(dialect):
    L = _lines(dialect)
    motion = re.compile(r"^\s+(PTP|LIN|MoveAbsJ|MoveL) ")

    def sub(a, b):
        return lambda t: t.replace(a, b, 1)

    def swap(t):
        return t.replace(L["on"], "@@").replace(L["wait"], L["on"]).replace("@@", L["wait"])

    def drop_wait(t):
        return "\n".join(ln for ln in t.split("\n") if ln.strip() != L["wait"])

    def moved(t):                                   # the output-off statement one motion later
        lines = t.split("\n")
        i = next(k for k, ln in enumerate(lines) if ln.strip() == L["off"])
        j = next(k for k in range(i + 1, len(lines)) if motion.match(lines[k]))
        return "\n".join(lines[:i] + lines[i + 1:j + 1] + [lines[i]] + lines[j + 1:])

    def drop_last(t):                               # the last planned event (the stop) left out
        stop = "HALT" if dialect == "krl" else "Stop;"
        lines = t.split("\n")
        i = max(k for k, ln in enumerate(lines) if ln.strip() == stop)
        return "\n".join(lines[:i] + lines[i + 1:])

    def extra(t):
        return t.replace(L["off"], L["off"] + "\n  " + (L["on"].replace("5", "7")), 1)
    return {"wrong output number": (sub(L["on"], L["on"].replace("5", "6")), "posted"),
            "wrong value": (sub(L["on"], L["off"]), "posted"),
            "swapped order": (swap, "posted"),
            "dropped wait": (drop_wait, "not posted:|planned I/O event"),
            "moved one motion later": (moved, "after motion"),
            "dropped final stop": (drop_last, "planned I/O event 5 not posted"),
            "extra output": (extra, "posted")}


@pytest.mark.parametrize("dialect", ["krl", "rapid"])
def test_the_io_reads_back_equal_to_the_plan(dialect):
    s = _session(dialect)
    recs = _records(s)
    done = program.write_checked(s.station, s.robot, recs, dialect, production=False)
    assert "I/O: PASS (5 I/O and wait events, signal, value, order and place)" in done.readback
    want = post.expected_io(recs, dialect)
    assert [e[1][0] for e in want] == ["do", "wait_di", "dwell", "do", "stop"]
    assert post.read_io(done.text, dialect) == want


@pytest.mark.parametrize("dialect", ["krl", "rapid"])
def test_every_planted_io_fault_refuses_the_post(dialect, monkeypatch):
    s = _session(dialect)
    recs = _records(s)
    real = post.write_files
    for what, (plant, why) in _plants(dialect).items():
        text = real(recs, dialect, max_lines=0)[0]
        assert plant(text) != text, what
        monkeypatch.setattr(post, "write_files", lambda *a, plant=plant, **k: [plant(t) for t in real(*a, **k)])
        with pytest.raises(program.PostRefused, match="the posted I/O does not read back equal to the plan") as e:
            program.write_checked(s.station, s.robot, recs, dialect, production=False)
        assert re.search(why, str(e.value)), (what, str(e.value))
        monkeypatch.setattr(post, "write_files", real)


def _round6_plants(dialect):
    """I/O-like statements the writer did not emit (audit paged_posts_round2_audit.md, finding 3)."""
    L = _lines(dialect)
    after_on = lambda extra: lambda t: t.replace(L["on"], L["on"] + "\n" + extra, 1)       # noqa: E731
    if dialect == "rapid":
        return {"non-binary output": lambda t: t.replace(L["on"], "SetDO DO_5, 2;", 1),
                "non-binary wait": lambda t: t.replace(L["wait"], "WaitDI DI_3, 9;", 1),
                "output 1.0": lambda t: t.replace(L["on"], "SetDO DO_5, 1.0;", 1),
                "TriggIO": after_on("    TriggIO tr1, 0 \\DOp:=DO_9, 1;"),
                "MoveLDO": after_on("    MoveLDO p1, v100, z0, tool0, DO_9, 1;"),
                "IF DInput": after_on("    IF DInput(DI_3) = 1 THEN\n    ENDIF"),
                "output without ;": lambda t: t.replace(L["on"], "SetDO DO_5, 1", 1),
                "negative wait": lambda t: t.replace("WaitTime 0.500;", "WaitTime -0.500;", 1)}
    return {"IF $IN": after_on("  IF $IN[3] == TRUE THEN\n  ENDIF"),
            "$FLAG": after_on("  $FLAG[1] = TRUE"),
            "PULSE": after_on("  PULSE($OUT[9], TRUE, 0.5)"),
            "lower-case wait for an input in an IF": after_on("  if $in[4] then\n  endif"),
            "negative wait": lambda t: t.replace("WAIT SEC 0.500", "WAIT SEC -0.500", 1)}


@pytest.mark.parametrize("dialect", ["krl", "rapid"])
def test_io_like_statements_the_writer_did_not_emit_refuse(dialect, monkeypatch):
    s = _session(dialect)
    recs = _records(s)
    real = post.write_files
    text = real(recs, dialect, max_lines=0)[0]
    for what, plant in _round6_plants(dialect).items():
        assert plant(text) != text, what
        assert post.compare_io(recs, plant(text), dialect)[1], what           # single file, read back alone
        monkeypatch.setattr(post, "write_files", lambda *a, plant=plant, **k: [plant(t) for t in real(*a, **k)])
        with pytest.raises(program.PostRefused, match="the posted I/O does not read back equal to the plan"):
            program.write_checked(s.station, s.robot, recs, dialect, production=False)
        monkeypatch.setattr(post, "write_files", real)
    if dialect == "rapid":                         # RAPID is not case sensitive: an upper-case motion is a motion
        up = text.replace("MoveAbsJ", "MOVEABSJ")
        assert up != text and post.compare_io(recs, up, dialect)[1] == ""


@pytest.mark.parametrize("dialect", ["krl", "rapid"])
def test_negative_dwell_and_non_finite_pause_refuse(dialect):
    s = _session(dialect)
    for bad in (post.Rec("dwell", {"seconds": -1.0}), post.Rec("pause", {"seconds": float("nan")}),
                post.Rec("dwell", {"seconds": float("inf")})):
        recs = _records(s)
        recs.insert(5, bad)
        with pytest.raises(post.RecordNotPosted, match="needs a finite time"):
            post.write_files(recs, dialect, max_lines=0)
    # the read-back alone: a negative wait is never lithocam's, even when the records ask for it
    recs = _records(s)
    text = post.write_files(recs, dialect, max_lines=0)[0]
    neg = [post.Rec("dwell", {"seconds": -0.5}) if r.kind == "dwell" else r for r in recs]
    wait = {"krl": ("WAIT SEC 0.500", "WAIT SEC -0.500"), "rapid": ("WaitTime 0.500;", "WaitTime -0.500;")}[dialect]
    assert "lithocam does not write" in post.compare_io(neg, text.replace(*wait, 1), dialect)[1]


def test_a_multi_line_rapid_template_ends_every_statement_and_a_malformed_one_refuses(monkeypatch):
    s = _session("rapid")
    recs = _with_gripper(s)
    tpl = "SetDO DO_11, 1\nWaitDI DI_12, 1"             # no ';' on any line: the writer ends each statement
    done = program.write_checked(s.station, s.robot, recs, "rapid", production=False, gripper_call=tpl)
    assert "    SetDO DO_11, 1;\n    WaitDI DI_12, 1;\n" in done.text
    assert "I/O: PASS (7 " in "\n".join(done.readback)
    for bad in ("SetDO DO_11 1\nWaitDI DI_12, 1", "SetDO DO_11, 2\nWaitDI DI_12, 1"):   # malformed, non-binary
        with pytest.raises(program.PostRefused, match="lithocam does not write"):
            program.write_checked(s.station, s.robot, recs, "rapid", production=False, gripper_call=bad)
    with pytest.raises(ValueError, match="compound statement"):
        post.write_files(recs, "rapid", max_lines=0, gripper_call="IF DI_12 = 0 THEN\nSetDO DO_11, 1\nENDIF")


@pytest.mark.parametrize("dialect", ["krl", "rapid"])
def test_a_wrong_output_in_a_bundle_page_refuses(tmp_path, dialect):
    s = _session(dialect, 150)
    recs = _records(s, 400)
    done = program.write_checked(s.station, s.robot, recs, dialect, production=False, bundle_header=True)
    assert len(done.files) >= 3
    L = _lines(dialect)

    def plant(e):
        e = list(e)
        k = next(i for i, (_, t) in enumerate(e) if L["on"] in t)
        name, t = e[k]
        old = re.search(r"sha256=([0-9a-f]{64})", t).group(1)
        t = t.replace(L["on"], L["on"].replace("5", "6"), 1)
        new = pagebundle.page_sha(t.encode("ascii"), dialect)
        e[k] = (name, t.replace(old, new))
        e[0] = (e[0][0], e[0][1].replace(old, new))
        return e
    with pytest.raises(program.PostRefused, match="posted I/O does not read back equal"):
        pagebundle.post_bundle(s.station, s.robot, recs, done, dialect, tmp_path / "Main", "f" * 40, _plant=plant)
    assert list(tmp_path.iterdir()) == []
    b = pagebundle.post_bundle(s.station, s.robot, recs, done, dialect, tmp_path / "Main", "f" * 40)
    assert any(r.startswith("I/O: PASS (5 ") for r in b.readback)


GRIP = {"krl": "$OUT[11] = TRUE\n  WAIT FOR $IN[12] == TRUE", "rapid": "SetDO DO_11, 1;\n    WaitDI DI_12, 1"}
GRIP_LINE = {"krl": "$OUT[11] = TRUE", "rapid": "SetDO DO_11, 1;"}


def _with_gripper(s, n=40):
    recs = _records(s, n)
    at = [k for k, r in enumerate(recs) if r.kind in ("movej", "movel")][15]
    recs.insert(at + 1, post.Rec("gripper", {"width": 40.0, "force": 20.0}))
    return recs


@pytest.mark.parametrize("dialect", ["krl", "rapid"])
def test_gripper_template_io_belongs_to_its_record(dialect, monkeypatch, tmp_path):
    """The I/O of a gripper statement template (option gripper_call) is matched to the gripper record: signal,
    value, order and place; a changed, extra or moved gripper I/O still refuses."""
    s = _session(dialect)
    recs = _with_gripper(s)
    done = program.write_checked(s.station, s.robot, recs, dialect, production=False, gripper_call=GRIP[dialect])
    assert "I/O: PASS (7 I/O and wait events, signal, value, order and place)" in done.readback
    want = post.expected_io(recs, dialect, gripper_call=GRIP[dialect])
    grip = [(16, ("do", "11", True)), (16, ("wait_di", "12", True))] if dialect == "krl" else \
        [(16, ("do", "DO_11", True)), (16, ("wait_di", "DI_12", True))]
    assert want[3:5] == grip                       # at the gripper record's place, after the 16th motion
    line = GRIP_LINE[dialect]
    real = post.write_files
    # the template's I/O without its gripper record is unplanned: refused
    text = real(recs, dialect, max_lines=0, gripper_call=GRIP[dialect])[0]
    assert post.compare_io([r for r in recs if r.kind != "gripper"], text, dialect, gripper_call=GRIP[dialect])[1]
    plants = {"changed gripper output": lambda t: t.replace(line, line.replace("11", "13"), 1),
              "changed gripper value": lambda t: t.replace(line, line.replace("TRUE", "FALSE").replace(" 1;", " 0;"),
                                                           1),
              "extra gripper output": lambda t: t.replace(line, line + "\n    " + line, 1),
              "dropped gripper output": lambda t: t.replace(line, "", 1)}
    for what, plant in plants.items():
        assert plant(text) != text, what
        monkeypatch.setattr(post, "write_files", lambda *a, plant=plant, **k: [plant(x) for x in real(*a, **k)])
        with pytest.raises(program.PostRefused, match="the posted I/O does not read back equal"):
            program.write_checked(s.station, s.robot, recs, dialect, production=False, gripper_call=GRIP[dialect])
        monkeypatch.setattr(post, "write_files", real)
    # paged: the same gripper I/O is matched across a bundle
    s2 = _session(dialect, 150)
    recs2 = _with_gripper(s2, 400)
    d2 = program.write_checked(s2.station, s2.robot, recs2, dialect, production=False, bundle_header=True,
                               gripper_call=GRIP[dialect])
    b = pagebundle.post_bundle(s2.station, s2.robot, recs2, d2, dialect, tmp_path / "Main", "f" * 40)
    assert any(r.startswith("I/O: PASS (7 ") for r in b.readback)


# ---------------------------------------------------------------- round 7 (audit paged_round6_audit.md)
def _round7_plants(dialect):
    """Statements the round-6 read-back passed (finding 2): a comment mark or ';' inside a string, statements joined
    with ';', I/O after a label or an IF, interrupts, waits, searches, I/O on a motion line, signal aliases."""
    L = _lines(dialect)
    after_on = lambda extra: lambda t: t.replace(L["on"], L["on"] + "\n" + extra, 1)       # noqa: E731
    motion = re.compile(r"^(\s+(?:PTP|MoveAbsJ) [^\n]*?)(;?)$", re.M)

    def on_motion(extra):                           # `extra` at the end of the first motion statement
        return lambda t: motion.sub(lambda m: m.group(1) + extra, t, count=1)
    if dialect == "rapid":
        return {'"!" in a string': after_on('    TPWrite "ok!"; SetDO DO_9, 1;'),
                "output after ';'": after_on('    TPWrite "ok"; SetDO doSpindle, 1;'),
                "empty statement, output": after_on("    ; SetDO doSpindle, 1;"),
                "IF on one line": after_on("    IF TRUE SetDO doSpindle, 1;"),
                "label": after_on("    L1: SetDO doSpindle, 1;"),
                "analog after ';'": after_on('    TPWrite "ok"; SetAO aoRpm, 5.0;'),
                "group after ';'": after_on('    TPWrite "ok"; SetGO goTool, 2;'),
                "CONNECT": after_on("    CONNECT int1 WITH t_io;"),
                "ITimer": after_on("    ITimer 1, int1;"),
                "IDelete": after_on("    IDelete int1;"),
                "SearchL": after_on("    SearchL \\Stop, diProbe, p1, p2, v100, tool0;"),
                "WaitRob": after_on("    WaitRob \\InPos;"),
                "output after a motion": on_motion("; SetDO doSpindle, 1;"),
                "a motion naming a signal (M14)": on_motion(", DO_9;"),
                "a motion with a trigger": on_motion(" \\T:=tr1;  TriggL p1, v100, tr1, z5, tool0;")}
    return {"TRIGGER on a motion": on_motion(" TRIGGER WHEN DISTANCE=0 DELAY=0 DO $OUT[9]=TRUE"),
            "signal alias": after_on("  oSpindle = TRUE"),
            "INTERRUPT ON": after_on("  INTERRUPT ON 3"),
            "$BIN_OUT": after_on("  $BIN_OUT[1] = 1"),
            "BRAKE": after_on("  BRAKE"),
            "$TIMER_STOP": after_on("  $TIMER_STOP[1] = FALSE"),
            "';' in a string": after_on('  MSG("a;b") $OUT[9] = TRUE')}


@pytest.mark.parametrize("dialect", ["krl", "rapid"])
def test_round7_every_statement_is_scanned_for_io(dialect, monkeypatch):
    s = _session(dialect)
    recs = _records(s)
    real = post.write_files
    text = real(recs, dialect, max_lines=0)[0]
    assert post.compare_io(recs, text, dialect)[1] == ""
    for what, plant in _round7_plants(dialect).items():
        assert plant(text) != text, what
        assert post.compare_io(recs, plant(text), dialect)[1], what           # single file, read back alone
        monkeypatch.setattr(post, "write_files", lambda *a, plant=plant, **k: [plant(t) for t in real(*a, **k)])
        with pytest.raises(program.PostRefused, match="the posted I/O does not read back equal to the plan"):
            program.write_checked(s.station, s.robot, recs, dialect, production=False)
        monkeypatch.setattr(post, "write_files", real)
    if dialect == "rapid":      # a string holding '!' or ';' is not cut: the planned output after it is still read
        on = _lines(dialect)["on"]
        assert post.compare_io(recs, text.replace(on, 'TPWrite "x!;"; ' + on, 1), dialect)[1] == ""


BAD_TEMPLATES = {
    "krl": ["IF $IN[1] THEN\nENDIF", "WHILE TRUE\nENDWHILE", "FOR I = 1 TO 2\nENDFOR", "LOOP\nENDLOOP",
            "REPEAT\nUNTIL TRUE", "SWITCH 1\nENDSWITCH", "GOTO L1", "L1:", "RETURN", "HALT", "EXIT", "HALT()",
            "INTERRUPT ON 3", "TRIGGER WHEN DISTANCE=0 DELAY=0 DO GRIP()", "BRAKE", "oSpindle = TRUE",
            "GRIP(1) ; $OUT[3]=TRUE", "GRIP(nWidth)", "WAIT SEC -0.000", "WAIT SEC 16384.5", "$OUT[1] = TRUE GRIP()"],
    "rapid": ["GOTO done", "done:", 'CallByVar "evil", 1', '%"evil_proc"%', "RETURN", "Stop", "stop;", "EXIT", "Break",
              'TPWrite "a"; IF TRUE THEN', 'TPWrite "ok"; SetDO doSpindle, 1', 'TPWrite "ok!"; SetDO DO_9, 1',
              "CONNECT int1 WITH t_io", "IDisable", "ITimer 1, int1", "ISignalDI di1, 1, int1", "WaitUntil TRUE",
              "WaitTime -0.000", "WaitTime 16384.5", "MoveJ p1, v100, z5, tool0", "Grip nWidth, 20", "Reset doGrip",
              'TPWrite "a;b!"']}
TPL_ROUTINES = {"GRIP": ["num", "num"], "GRIP_X": [], "ANNOUNCE_GRIP": ["string", "num", "bool"]}
GOOD_TEMPLATES = {"krl": ["GRIP(40.0, 20.0)", "$OUT[11] = TRUE\nWAIT FOR $IN[12] == TRUE\nWAIT SEC 0.5",
                          "; a comment\nGRIP_X()", 'ANNOUNCE_GRIP("a;b", 1, TRUE)'],
                  "rapid": ["Grip 40.0, 20.0", "SetDO DO_11, 1;\nWaitDI DI_12, 1\nWaitTime 0.5", "! a comment\nGrip_x",
                            'Announce_grip "a;b!", 2, TRUE']}


@pytest.mark.parametrize("dialect", ["krl", "rapid"])
def test_round7_template_lines_must_match_the_allowlist(dialect):
    s = _session(dialect)
    recs = _with_gripper(s)
    for t in BAD_TEMPLATES[dialect]:
        with pytest.raises(ValueError, match="lithocam does not write in a template"):
            post.write_files(recs, dialect, max_lines=0, gripper_call=t)
    for t in GOOD_TEMPLATES[dialect]:
        assert post.write_files(recs, dialect, max_lines=0, gripper_call=t, routines=TPL_ROUTINES), t


WAIT_BAD = [True, False, None, "2", float("nan"), float("inf"), -float("inf"), 1e300, post.WAIT_MAX_S + 0.001]


@pytest.mark.parametrize("dialect", ["urscript", "krl", "rapid", "gcode", "fanuc_r30ia"])
def test_round7_dwell_and_pause_times_are_checked_in_every_writer(dialect):
    """The native writers, write_gcode and a plug-in post run the same check (post.checked_waits): not a number,
    not finite, a negative dwell or more than WAIT_MAX_S refuses with RecordNotPosted; -0.0 posts as 0.0."""
    from test_post_record_kinds import gcode_program, machine, robot_program
    if dialect == "gcode":
        mc = post.MillMachine.from_dict(dict(machine("generic_3axis.json").to_dict(), line_numbers=False))
        prog, write = gcode_program, lambda r: post.write_gcode(r, mc)
    else:
        prog = robot_program
        # a plug-in post writes SIMULATION ONLY records only (owner decision 2026-12-06): its records are posted so
        # (fanuc_r30ia saves in folder mode, so its text is read through post_program, which runs the same check)
        write = (lambda r: post.write_files(r, dialect, **({"max_lines": 0} if dialect in ROBOT else {}))) \
            if not posts_compat.is_post(dialect) else (lambda r: posts_compat.post_program(_sim(r, dialect),  # noqa
                                                                                         dialect).texts())
    for kind in ("dwell", "pause"):
        for v in WAIT_BAD + ([-1.0, -0.001] if kind == "dwell" else []):
            with pytest.raises(post.RecordNotPosted, match=r"record \d+ \({}\)".format(kind)):
                write(prog([post.Rec(kind, {"seconds": v})]))
        assert write(prog([post.Rec(kind, {"seconds": post.WAIT_MAX_S})]))
        if kind == "pause" and posts_compat.is_post(dialect):
            # a plug-in post's Pause(0) is an operator stop: a zero pause is refused, -0.0 as 0.0
            for z in (-0.0, 0.0):
                with pytest.raises(post.RecordNotPosted, match="is a wait of 0 s"):
                    write(prog([post.Rec(kind, {"seconds": z})]))
            continue
        assert write(prog([post.Rec(kind, {"seconds": -0.0})])) == write(prog([post.Rec(kind, {"seconds": 0.0})]))


@pytest.mark.parametrize("dialect", ["krl", "rapid", "urscript", "kuka_krc4"])
def test_round7_a_call_record_names_an_identifier(dialect):
    """A call record's name is written as code: it must be an identifier of the dialect's rule (KRL 24, RAPID 32,
    URScript 32 characters), never a statement, a keyword or a name with ';', quotes, spaces or a line end."""
    from test_post_record_kinds import robot_program
    opt = {"max_lines": 0} if dialect in ROBOT else {}
    cap = {"krl": 24, "rapid": 32, "urscript": 32, "kuka_krc4": 24}[dialect]      # literal caps (round 8, M08)
    assert post.CALL_NAME_RULES.get(dialect, post.CALL_NAME_RULES["krl"])[1] == cap
    # declared, so each refusal below is the name rule itself (identifier, length, keyword), not the declaration
    opt["routines"] = {"C" * cap: []}       # round 9: a keyword or a too-long name cannot even be declared
    bad = ["CLEAN; SetDO DO_9, 1", "CLEAN\n$OUT[9]=TRUE", "$OUT[9]=TRUE", "CLEAN()", "CLEAN NOZZLE", 'CLEAN"',
           "CLÉAN", "", "1CLEAN", "C" * (cap + 1), {"rapid": "Stop", "urscript": "halt"}.get(dialect, "HALT"), None]
    for n in bad:
        with pytest.raises(post.RecordNotPosted, match=r"record \d+ \(call\)"):
            post.write_files(_sim(robot_program([post.Rec("call", {"name": n})]), dialect), dialect, **opt)
    assert post.write_files(_sim(robot_program([post.Rec("call", {"name": "C" * cap})]), dialect), dialect, **opt)


@pytest.mark.parametrize("dialect", ["krl", "rapid"])
def test_round7_a_signed_zero_wait_is_not_lithocams(dialect):
    s = _session(dialect)
    recs = [post.Rec("dwell", {"seconds": 0.0}) if r.kind == "dwell" else r for r in _records(s)]
    text = post.write_files(recs, dialect, max_lines=0)[0]
    w = {"krl": "WAIT SEC 0.000", "rapid": "WaitTime 0.000;"}[dialect]
    assert w in text and post.compare_io(recs, text, dialect)[1] == ""
    assert "lithocam does not write" in post.compare_io(recs, text.replace(w, w.replace("0.000", "-0.000"), 1),
                                                        dialect)[1]


# ---------------------------------------------------------------- round 8 (audit paged_round7_audit.md)
def _round8_plants(dialect):
    """Lines the round-7 read-back passed: not in lithocam's line grammar (advance-run, aliases, late-bound calls,
    undeclared calls, a KRL '"' char literal hiding an input)."""
    L = _lines(dialect)
    after_on = lambda extra: lambda t: t.replace(L["on"], L["on"] + "\n" + extra, 1)       # noqa: E731
    if dialect == "rapid":
        return {k: after_on("    " + v) for k, v in {
            "CallByVar": 'CallByVar "evil", 1;', "late-bound %": '%"SetDO"% doSpindle, 1;',
            "StopMoveReset": "StopMoveReset;", "StartMove": "StartMove;", "RAISE": "RAISE;",
            "SetDataVal": 'SetDataVal "x", 1;', "VelSet": "VelSet 100, 5000;", "WarmStart": "WarmStart;",
            "an undeclared call": "Grip 40, 20;", "an assignment": "nCount := 5;"}.items()}
    return {k: after_on("  " + v) for k, v in {
        "char literal hides $IN": "IF (c == '\"') AND $IN[1] AND (c == '\"') THEN", "CONTINUE": "CONTINUE",
        "alias (TRUE)": "oSpindle = (TRUE)", "alias = variable": "oSpindle = bFlag", "group alias": "gTool = 5",
        "CWRITE": 'CWRITE($CMD, STAT, MODE, "x")', "an undeclared call": "GRIP(40, 20)"}.items()}


@pytest.mark.parametrize("dialect", ["krl", "rapid"])
def test_round8_every_line_must_be_in_lithocams_line_grammar(dialect, monkeypatch):
    s = _session(dialect)
    recs = _records(s)
    real = post.write_files
    text = real(recs, dialect, max_lines=0)[0]
    for what, plant in _round8_plants(dialect).items():
        assert plant(text) != text, what
        why = post.compare_io(recs, plant(text), dialect)[1]
        assert ("posted ('call'" if what == "an undeclared call" else "lithocam does not write") in why, (what, why)
        monkeypatch.setattr(post, "write_files", lambda *a, plant=plant, **k: [plant(t) for t in real(*a, **k)])
        with pytest.raises(program.PostRefused, match="the posted I/O does not read back equal to the plan"):
            program.write_checked(s.station, s.robot, recs, dialect, production=False)
        monkeypatch.setattr(post, "write_files", real)
    # KRL: a ' or " literal opens a literal for the comment cut and the blanking (round 8)
    assert post._code_part("  A = ';' ; c", ";", "\"'") == "  A = ';' "
    assert post._KRL_LITERAL.sub('""', "IF (c == '\"') AND $IN[1] AND (c == '\"') THEN").count("$IN[1]") == 1
    # M18, M19: a RAPID string is never split at ';' and its text is never scanned
    if dialect == "rapid":
        on = _lines(dialect)["on"]
        assert post.compare_io(recs, text.replace(on, on + '\n    TPWrite "a; SetDO DO_9, 1";', 1), dialect)[1] == ""
    # a control character anywhere refuses (one splitter for templates, read-back and byte_check)
    for ch in ("\x0c", "\x0b", "\x00", "\x1c", "\x85"):
        on = _lines(dialect)["on"]
        assert "control character" in post.compare_io(recs, text.replace(on, on + ch, 1), dialect)[1]
    from lithocam.studio import progwrite
    assert "control character" in progwrite.byte_check("p" + post.EXTENSIONS[dialect], b"A\x0cB\n")


@pytest.mark.parametrize("dialect", ["krl", "rapid", "urscript"])
def test_round8_a_template_or_call_names_a_declared_routine_with_its_argument_types(dialect):
    from test_post_record_kinds import robot_program
    opt = {"max_lines": 0} if dialect in ROBOT else {}
    grip = {"krl": "GRIP({width}, {force})", "rapid": "Grip {width}, {force}", "urscript": "grip({width}, {force})"}
    recs = robot_program([post.Rec("gripper", {"width": 40.0, "force": 20.0}), post.Rec("call", {"name": "Clean"})])
    good = {"GRIP" if dialect != "urscript" else "grip": ["num", "num"], "Clean": []}
    assert post.write_files(recs, dialect, gripper_call=grip[dialect], routines=good, **opt)
    for routines, why in (({}, "not a routine of the cell's routine list"),                 # no default names
                          ({"Clean": []}, "not a routine of the cell's routine list"),
                          (dict(good, **{("GRIP" if dialect != "urscript" else "grip"): ["num"]}), "declared with"),
                          (dict(good, **{("GRIP" if dialect != "urscript" else "grip"): ["num", "bool"]}),
                           "declared with")):
        with pytest.raises(ValueError, match=why):
            post.write_files(recs, dialect, gripper_call=grip[dialect], routines=routines, **opt)
    with pytest.raises(post.RecordNotPosted, match="record \\d+ \\(call\\) names 'Clean' is not a routine"):
        post.write_files(recs, dialect, gripper_call=grip[dialect], routines={
            "GRIP" if dialect != "urscript" else "grip": ["num", "num"]}, **opt)
    # a declared name that is a built-in or keyword of the dialect still refuses (URScript has its own list)
    builtin = {"krl": ["HALT", "CONTINUE"], "rapid": ["Stop", "WaitUntil"],
               "urscript": ["powerdown", "freedrive_mode", "end_force_mode", "set_digital_out", "sleep", "break"]}
    for b in builtin[dialect]:
        r2 = robot_program([post.Rec("call", {"name": b})])
        with pytest.raises(ValueError, match="routines: .*(control keyword|built-in)"):   # round 9: not declarable
            post.write_files(r2, dialect, routines={b: []}, **opt)
    if dialect == "urscript":              # its own list: a KRL keyword is a plain URScript routine name
        assert post.write_files(robot_program([post.Rec("call", {"name": "CONTINUE"})]), dialect,
                                routines={"CONTINUE": []})
    with pytest.raises(ValueError, match="control character"):
        post.write_files(recs, dialect, gripper_call=grip[dialect] + "\x0b", routines=good, **opt)


@pytest.mark.parametrize("dialect", ["krl", "rapid"])
def test_round8_a_declared_call_reads_back_as_an_event_of_its_record(dialect, monkeypatch):
    s = _session(dialect)
    recs = _with_gripper(s)
    at = [k for k, r in enumerate(recs) if r.kind in ("movej", "movel")]
    recs.insert(at[25] + 1, post.Rec("call", {"name": "Clean"}))                      # a call record
    recs.insert(at[30] + 1, post.Rec("table", {"deg": 90.0, "driven": "io", "ops": [["call", {"krl": "INDEX(2)",
                                                                                           "rapid": "Index 2"}[dialect]]]}))
    grip = {"krl": "GRIP({width}, {force})", "rapid": "Grip {width}, {force}"}[dialect]
    routines = {"GRIP": ["num", "num"], "Clean": [], "INDEX": ["num"]}
    done = program.write_checked(s.station, s.robot, recs, dialect, production=False, gripper_call=grip,
                                 routines=routines)
    assert "I/O: PASS (8 " in "\n".join(done.readback)
    calls = [ev for _, ev in post.read_io(done.text, dialect) if ev[0] == "call"]
    assert calls == [("call", "grip", "40.0, 20.0"), ("call", "clean", ""), ("call", "index", "2")]
    call = {"krl": "  GRIP(40.0, 20.0)", "rapid": "    Grip 40.0, 20.0;"}[dialect]
    assert call + "\n" in done.text
    real = post.write_files
    for plant in (lambda t: t.replace(call, call.replace("40.0", "41.0"), 1),          # changed argument
                  lambda t: t.replace(call, call + "\n" + call, 1),                    # called twice
                  lambda t: t.replace(call + "\n", "", 1)):                             # dropped
        monkeypatch.setattr(post, "write_files", lambda *a, plant=plant, **k: [plant(t) for t in real(*a, **k)])
        with pytest.raises(program.PostRefused, match="the posted I/O does not read back equal"):
            program.write_checked(s.station, s.robot, recs, dialect, production=False, gripper_call=grip,
                                  routines=routines)
        monkeypatch.setattr(post, "write_files", real)


@pytest.mark.parametrize("name", ["kuka_krc4", "abb_rapid_irc5", "universal_robots", "fanuc_r30ia"])
def test_round8_plugin_posts_check_call_names_by_their_native_rules(name):
    """M09: the plug-in path takes the native dialect's rule (RAPID 32 and no leading _, URScript's own list); a post
    that cuts a name (fanuc_r30ia) is refused."""
    from test_post_record_kinds import robot_program
    rule = {"kuka_krc4": ("C" * 24, "C" * 25, "HALT"), "abb_rapid_irc5": ("C" * 32, "_CLEAN", "Stop"),
            "universal_robots": ("C" * 32, "C" * 33, "powerdown"), "fanuc_r30ia": (None, "C" * 25, "HALT")}[name]
    ok, bad, builtin = rule
    for n in (bad, builtin):
        with pytest.raises(ValueError, match="routines: |record \\d+ \\(call\\)"):     # not even declarable
            posts_compat.post_program(robot_program([post.Rec("call", {"name": n})]), name, routines={n: []})
        with pytest.raises(post.RecordNotPosted, match="record \\d+ \\(call\\)"):    # undeclared: the call refuses
            posts_compat.post_program(robot_program([post.Rec("call", {"name": n})]), name, routines={})
    if ok:
        r = posts_compat.post_program(robot_program([post.Rec("call", {"name": ok})]), name, routines={ok: []})
        assert r.readback in ("PASS", "none") and ok in "\n".join(r.texts())
    if name == "kuka_krc4":                # a gripper template of a plug-in post: declared routines only
        with pytest.raises(post.RecordNotPosted, match="record \\d+ \\(gripper\\)"):
            posts_compat.post_program(robot_program([post.Rec("gripper", {"width": 40.0, "force": 20.0})]), name,
                                      gripper_call="GRIP({width}, {force})", routines={})
    if not ok:                             # FANUC writes 12 characters of a 24-character name: refused, not cut
        # the post's own cut of the name is refused as a call it writes only as a comment (merged plug-in rule)
        with pytest.raises(ValueError, match="needs the code 'C{24}', and the post writes it only as a comment"):
            posts_compat.write_files(_sim(robot_program([post.Rec("call", {"name": "C" * 24})]), name), name,
                                     routines={"C" * 24: []})


@pytest.mark.parametrize("dialect", ["krl", "rapid", "urscript"])
def test_round8_cell_io_dwells_follow_the_dwell_rule(dialect):
    from lithocam import cell_io
    from test_post_record_kinds import robot_program
    base = {"schema": cell_io.SCHEMA, "name": "t", "controller": dialect,
            "spindle": {"start": [{"do": 1, "value": True}], "stop": [{"do": 1, "value": False}]}}
    for v in (99999.0, True, float("nan"), float("inf"), -1.0):
        d = json_copy(base)
        d["spindle"]["start"].append({"dwell": v})
        with pytest.raises(cell_io.CellIOError, match="dwell"):
            cell_io.validate(d)
        d = json_copy(base)
        d["spindle"]["dwell_s"] = v
        with pytest.raises(cell_io.CellIOError, match="dwell_s"):
            cell_io.validate(d)
    # M04: a -0.0 dwell action posts as 0.000 in every writer (the op writers' + 0.0), also past validation
    opt = {"max_lines": 0} if dialect in ROBOT else {}
    t = "".join(post.write_files(robot_program([post.Rec("table", {"deg": 90.0, "driven": "io",
                                                                   "ops": [["dwell", -0.0]]})]), dialect, **opt))
    assert {"krl": "WAIT SEC 0.000\n", "rapid": "WaitTime 0.000;\n", "urscript": "sleep(0.000)\n"}[dialect] in t
    assert "-0.000" not in t.replace("-0.0000", "")
    with pytest.raises(ValueError, match="cell I/O dwell action waits"):
        post.write_files(robot_program([post.Rec("table", {"deg": 90.0, "driven": "io", "ops": [["dwell", 99999.0]]})]),
                         dialect, **opt)


def json_copy(d):
    import copy
    return copy.deepcopy(d)


def test_round8_m03_a_template_comment_gets_no_statement_end_and_krl_names_are_identifiers():
    from test_post_record_kinds import robot_program
    recs = robot_program([post.Rec("gripper", {"width": 40.0, "force": 20.0})])
    t = post.write_files(recs, "rapid", max_lines=0, gripper_call="! a comment\nGrip_x",
                         routines={"Grip_x": []})[0]
    assert "    ! a comment\n    Grip_x;\n" in t and "! a comment;" not in t
    for nm in ("A B", "A\n$OUT[9]=TRUE", "1A", "A;B"):
        with pytest.raises(ValueError, match="is not an identifier"):
            post.write_files([post.Rec("start", {"name": nm})] + recs[1:], "krl", max_lines=0)


# ---------------------------------------------------------------- round 9 (audit paged_round8_audit.md)
def _round9_plants(dialect):
    """Lines the round-8 read-back passed through write_checked: data and settings statements, a rogue routine,
    URScript lines (no I/O read-back there)."""
    first = {"krl": "  PTP", "rapid": "    MoveAbsJ", "urscript": "  movej"}[dialect]
    before = lambda extra: lambda t: t.replace(first, extra + "\n" + first, 1)          # noqa: E731
    if dialect == "krl":
        return {"$VEL.CP": before("  $VEL.CP = 500.0"), "$APO.CDIS": before("  $APO.CDIS = 9999.0"),
                "$TOOL = LC_TCP": before("  $TOOL = LC_TCP"), "BAS again": before("  BAS(#INITMOV, 0)"),
                "rogue DEF": lambda t: t.replace("\nEND\n", "\n  EvilSub()\nEND\nDEF EvilSub()\nEND\n", 1)}
    if dialect == "rapid":
        return {"v7000": lambda t: re.sub(r"(MoveAbsJ .*?), v\w+,", r"\1, v7000,", t, count=1),
                "ConfL": before("    ConfL \\Off;"),
                "rogue PROC": lambda t: t.replace("  ENDPROC\n", "    EvilSub;\n  ENDPROC\n  PROC EvilSub()\n  ENDPROC\n",
                                                  1)}
    return {"digital out": before("  set_standard_digital_out(7, True)"), "powerdown": before("  powerdown()"),
            "a form feed": before("  # a\x0cb"), "a dropped line": lambda t: t.replace(first, "  # gone", 1)}


@pytest.mark.parametrize("dialect", ["krl", "rapid", "urscript"])
def test_round9_every_statement_of_a_native_post_is_the_writers(dialect, monkeypatch):
    s = api.Session({"krl": "kr120", "rapid": "irb6700", "urscript": "ur10e"}[dialect])
    if dialect == "krl":
        s.set_generation("KR C4")
    if dialect == "urscript":       # the URScript a= values, entered as a user would (TEST fixture values, 2b75b27)
        from lithocam.studio import cell_setup as CS
        s.station.joint_accel = 2.5
        CS.set_ur_linear_accel(s.station, 1.2, "data sheet (TEST fixture)")
    recs = dryrun.records(s.station, s.robot, 30)
    done = program.write_checked(s.station, s.robot, recs, dialect, production=False)
    assert "statements: PASS (every line the writer's for the records)" in done.readback
    real = post.write_files
    for what, plant in _round9_plants(dialect).items():
        text = real(recs, dialect, **({"max_lines": 0} if dialect in ROBOT else {}))[0]
        assert plant(text) != text, what
        monkeypatch.setattr(post, "write_files", lambda *a, plant=plant, **k: [plant(t) for t in real(*a, **k)])
        # merge with dev/ursim-check: the URScript line grammar runs first on the URScript plants
        # and with dev/tool-upright: the RAPID arm-configuration read-back refuses a planted ConfL \\Off first
        with pytest.raises(program.PostRefused, match="not the writer's|read back equal|control character|"
                                                       "not lithocam's URScript|would not follow the posted confdata"):
            program.write_checked(s.station, s.robot, recs, dialect, production=False)
        monkeypatch.setattr(post, "write_files", real)


@pytest.mark.parametrize("dialect", ["krl", "rapid"])
def test_round9_a_routine_the_program_does_not_define_refuses_and_so_does_an_added_e1(dialect):
    s = _session(dialect)
    recs = _records(s)
    text = post.write_files(recs, dialect, max_lines=0)[0]
    rogue = {"krl": lambda t: t.replace("\nEND\n", "\n  EvilSub()\nEND\nDEF EvilSub()\nEND\n", 1),
             "rapid": lambda t: t.replace("  ENDPROC\n", "    EvilSub;\n  ENDPROC\n  PROC EvilSub()\n  ENDPROC\n", 1)}
    assert "lithocam does not write" in post.compare_io(recs, rogue[dialect](text), dialect)[1]
    e1 = {"krl": lambda t: re.sub(r"(PTP \{AXIS: [^}]*)\}", r"\1, E1 180.0000}", t, count=1),
          "rapid": lambda t: re.sub(r"(MoveAbsJ \[\[[^\]]*\], \[)9E9", r"\g<1>180.0000", t, count=1)}[dialect]
    assert e1(text) != text
    with pytest.raises(program.PostRefused, match="external axis E1"):
        # the link-speed read-back options as a read-back from disk derives them (program.readback_speed), without
        # a confdata rule: the text above is the bare writer's (no rapid_conf, ConfL \\Off)
        spd = dict(program.readback_speed(s.station, s.robot, dialect), rapid_conf=None)
        program.readback_lines(s.robot, recs, e1(text), dialect, speed=spd)


def test_round9_mutation_kills_m03_m06_m07_m08_m09_m11_m13():
    k, r = "krl", "rapid"
    assert post.read_io('  CWRITE("x")', k)[0][1][0] == "other"                        # M03: second layer, not a call
    ev = post.read_io("  X = ';' $OUT[9] = TRUE", k)                                     # M06: ' opens a literal
    assert ev[0][1][0] == "other" and "$OUT[9]" in ev[0][1][1]
    assert post.read_io("  nReg = bFlag", k, ["nReg"])[0][1][0] == "other"               # M07: a register gets a number
    assert post.read_io("    SetGO GO_1, nVal;", r, ["GO_1"])[0][1][0] == "other"         # M08
    assert post.read_io("  GRIP(true)", k) == post.read_io("  GRIP(TRUE)", k) == [(0, ("call", "grip", "TRUE"))]  # M09
    for ch in ("\u2028", "\u2029", "\x7f"):                                               # M11
        with pytest.raises(ValueError, match="control character"):
            post.program_lines("a" + ch + "b")
    from lithocam.studio import progwrite                                                 # M13
    assert "control character" in progwrite.byte_check("p.src", b"A\x7fB\n")


def test_round9_declared_routines_follow_the_dialect_rules_everywhere():
    from lithocam import cell_io
    from test_post_record_kinds import robot_program
    for d, names in (("krl", ["BAS", "CWRITE", "HALT"]), ("rapid", ["SpeedRefresh", "WorldAccLim", "ConfL", "TPWrite",
                                                                     "Stop", "_CLEAN", "C" * 33]),
                     ("urscript", ["modbus_set_output_signal", "rtde_set_watchdog", "enter_critical",
                                   "reset_revolution_counter", "powerdown"])):
        for n in names:
            with pytest.raises(ValueError, match="routines: "):
                post.declared_routines({"routines": {n: []}}, None, d)
            with pytest.raises(cell_io.CellIOError, match="routines"):
                cell_io.validate({"schema": cell_io.SCHEMA, "name": "t", "controller": d, "routines": {n: []}})
    for bad in ([], "", "GRIP", 0):
        with pytest.raises(ValueError, match="routines must be a mapping"):
            post.declared_routines({"routines": bad}, None, "krl")
    with pytest.raises(ValueError, match="one name in RAPID"):
        post.declared_routines({"routines": {"GRIP": [], "grip": ["num"]}}, None, "rapid")
    assert set(post.declared_routines({"routines": {"Clean": [], "clean": []}}, None, "urscript")) == {"Clean", "clean"}

    class _IO:
        routines = {"Clean": []}
    assert post.declared_routines({"routines": {}}, _IO(), "krl") == {}               # an explicit {} declares none
    assert post.declared_routines({}, _IO(), "krl") == {"clean": ("Clean", ())}
    # M14: URScript names are case sensitive
    with pytest.raises(post.RecordNotPosted, match="not a routine of the cell"):
        post.write_files(robot_program([post.Rec("call", {"name": "clean"})]), "urscript", routines={"Clean": []})
    # KR C5 (no sourced rule): the KR C2/C4 name rule, conservatively
    with pytest.raises(ValueError, match="at most 24 characters"):
        post.write_files([post.Rec("start", {"name": "P" * 30})] + robot_program([])[1:], "krl", max_lines=0,
                         krl_generation="KR C5")


def test_round9_a_plugin_call_name_only_in_a_comment_is_still_cut():
    from test_post_record_kinds import robot_program
    r = robot_program([post.Rec("comment", {"text": "C" * 16}), post.Rec("call", {"name": "C" * 16})])
    with pytest.raises(ValueError, match="needs the code 'C{16}', and the post writes it only as a comment"):
        posts_compat.write_files(_sim(r, "fanuc_r30ia"), "fanuc_r30ia", routines={"C" * 16: []})


def test_round9_m20_extruder_prime_follows_the_dwell_rule():
    from lithocam import cell_io
    for v in (99999.0, True, float("nan")):
        d = {"schema": cell_io.SCHEMA, "name": "t", "controller": "krl",
             "extruder": {"start": [{"do": 1, "value": True}], "stop": [{"do": 1, "value": False}], "prime_s": v}}
        with pytest.raises(cell_io.CellIOError, match="prime_s"):
            cell_io.validate(d)
