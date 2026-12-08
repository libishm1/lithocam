# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The one program writer (studio.progwrite) and the post entry points that use it (audit 2026-12-05 round 4).

Every program file goes through progwrite.write_files: all files of a post are written into a folder the writer owns,
read back, and moved into place all or none. A locked or read-only target, a full disk (ENOSPC, mocked), a failed
read-back or a crash is a refusal with the reason and the note on the older program left at the path; no file is
half written and no raw exception escapes Session.post or postchecks."""
import errno
import os
import stat
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cable_example import example_cable  # noqa: E402
from test_post_gate import _dome_session  # noqa: E402

from lithocam import post  # noqa: E402
from lithocam.studio import api, postchecks, program, progwrite  # noqa: E402


def _listing(folder):
    """{name: bytes} of every file below `folder` (a stray writer folder shows up as its files)."""
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(Path(folder).rglob("*")) if p.is_file()}


def _full_on(n, monkeypatch):
    """The disk is full when the writer writes its n-th file (OSError ENOSPC, mocked)."""
    real, calls = progwrite._put, [0]

    def put(path, data):
        calls[0] += 1
        if calls[0] == n:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(path, data)
    monkeypatch.setattr(progwrite, "_put", put)


def _older(folder, names):
    for n in names:
        (folder / n).write_bytes(b"older " + n.encode() + b"\n")
    return _listing(folder)


def test_the_writer_writes_all_files_or_none(tmp_path, monkeypatch):
    names = ["Main.src", "Main_p1.src", "Main_p2.src"]
    old = _older(tmp_path, names[:2])
    entries = [(tmp_path / n, "DEF {}()\nEND\n".format(n[:-4])) for n in names]
    # a full disk on the second file: refused, nothing changed, the older program named
    with pytest.MonkeyPatch.context() as mp:
        _full_on(2, mp)
        with pytest.raises(program.PostRefused) as e:
            progwrite.write_files(entries, "Main")
    assert "No space left on device" in str(e.value) and "An older program from " in str(e.value)
    assert "is still at {}".format(tmp_path / "Main.src") in str(e.value)
    assert _listing(tmp_path) == old
    # a read-only target (the second file): refused before anything moves
    os.chmod(tmp_path / "Main_p1.src", stat.S_IREAD)
    try:
        with pytest.raises(program.PostRefused, match="Main_p1.src is read-only"):
            progwrite.write_files(entries, "Main")
        assert _listing(tmp_path) == old
    finally:
        os.chmod(tmp_path / "Main_p1.src", stat.S_IWRITE | stat.S_IREAD)
    # a file that does not read back the same, and a read-back check that fails: refused, nothing changed
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(progwrite, "_get", lambda p: b"changed on disk")
        with pytest.raises(program.PostRefused, match="reads back different from the program"):
            progwrite.write_files(entries, "Main")
    with pytest.raises(program.PostRefused, match="read-back FAIL: joint 3 differs"):
        progwrite.write_files(entries, "Main", check=lambda back: "joint 3 differs")
    assert _listing(tmp_path) == old
    # the third file fails as it is moved into place: the first two are taken out again (Main_p1.src had no older
    # file: it is gone), the older Main.src put back
    real_replace = os.replace

    def replace(src, dst, *a, **k):
        if Path(src).name == "new2":
            raise PermissionError(13, "denied by the test")
        return real_replace(src, dst, *a, **k)
    two = tmp_path / "two"
    two.mkdir()
    old2 = _older(two, names[:1])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(progwrite.os, "replace", replace)
        with pytest.raises(program.PostRefused, match="denied by the test"):
            progwrite.write_files([(two / n, t) for (_, t), n in zip(entries, names)], "Main")
    assert _listing(two) == old2
    for n in names:
        (two / n).unlink(missing_ok=True)
    two.rmdir()
    assert _listing(tmp_path) == old
    # no folder: refused; a folder: written, every byte as the program
    with pytest.raises(program.PostRefused, match="does not exist"):
        progwrite.write_files([(tmp_path / "no" / "x.src", "x")])
    got = progwrite.write_files(entries, "Main")
    assert got == [str(t) for t, _ in entries]
    assert _listing(tmp_path) == {n: progwrite.file_bytes(t) for (_, t), n in zip(entries, names)}


def test_the_writer_s_defensive_checks(tmp_path, monkeypatch):
    """Audit 2026-12-06 round 5 (mutations N01 N02 N03 N04 N09 N12 survived): every file is synced to disk, the
    writer's folder goes even with read-only files in it, two files of one name and a target that is a folder are
    refused, an older file that cannot be put back is named with the folder that keeps it, and every folder level the
    writer made is removed again on a failure."""
    synced = []
    real_fsync = os.fsync
    monkeypatch.setattr(progwrite.os, "fsync", lambda fd: (synced.append(fd), real_fsync(fd))[1])
    progwrite.write_files([(tmp_path / "A.src", "DEF A()\nEND\n"), (tmp_path / "B.src", "DEF B()\nEND\n")], "A")
    assert len(synced) == 2
    monkeypatch.undo()
    for p in ("A.src", "B.src"):
        (tmp_path / p).unlink()
    # the writer's folder with a read-only file in it is removed (Windows deletes no read-only file)
    box = tmp_path / ".lithocam_write_x"
    (box / "sub").mkdir(parents=True)
    for p in (box / "new0", box / "sub" / "old0"):
        p.write_bytes(b"x")
        os.chmod(p, stat.S_IREAD)
    assert progwrite._remove(box) and not box.exists()
    # two files of one name (case too on Windows), and a target that is a folder: refused, nothing written
    with pytest.raises(program.PostRefused, match="two files of the program have the same name"):
        progwrite.write_files([(tmp_path / "M.src", "a\n"), (tmp_path / "M.src", "b\n")], "M")
    (tmp_path / "Dir.src").mkdir()
    with pytest.raises(program.PostRefused, match=r"Dir.src is a folder"):
        progwrite.write_files([(tmp_path / "Dir.src", "a\n")], "Dir")
    assert _listing(tmp_path) == {} and (tmp_path / "Dir.src").is_dir()
    (tmp_path / "Dir.src").rmdir()
    # file 2 fails as it moves in, and the older Main.src cannot be put back: refused, the older file named and kept
    old = _older(tmp_path, ["Main.src"])
    real_replace = os.replace

    def replace(src, dst, *a, **k):
        if Path(src).name == "new1" or Path(src).name == "old0":
            raise PermissionError(13, "denied by the test")
        return real_replace(src, dst, *a, **k)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(progwrite.os, "replace", replace)
        with pytest.raises(program.PostRefused, match="could not be put back") as e:
            progwrite.write_files([(tmp_path / "Main.src", "new\n"), (tmp_path / "Main_p1.src", "new\n")], "Main")
    kept = Path(str(e.value).split("they are in ")[1].split(")")[0].strip())
    assert str(tmp_path / "Main.src") in str(e.value) and (kept / "old0").read_bytes() == old["Main.src"]
    progwrite._remove(kept)
    # a target in a new folder two levels down, file 2 fails: every new folder level is removed again
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(progwrite.os, "replace", lambda s, d, *a, **k: (_ for _ in ()).throw(PermissionError(13, "no"))
                   if Path(s).name == "new1" else real_replace(s, d))
        with pytest.raises(program.PostRefused, match="PermissionError"):
            progwrite.write_files([(tmp_path / "a" / "b" / "f1.src", "x\n"), (tmp_path / "f2.src", "y\n")], "f1")
    assert sorted(p.name for p in tmp_path.rglob("*")) == [], list(tmp_path.rglob("*"))


def test_the_writer_writes_the_bytes_exactly_and_reads_back_the_controller_rules(tmp_path):
    """Round 7, decision 1: no newline translation (CR LF text became \\r\\r\\n on Windows), and the read-back checks
    the written bytes per dialect: ASCII, and the line ends the controller takes (progwrite.BYTE_RULES). Round 8: the
    extension of a plug-in post (.ls of fanuc_r30ia, .txt) follows the same rule (raw UTF-8 Main.LS was saved); an
    extension no controller uses (.dxf) is not checked. Round 9: the gzip .urp must be a whole gzip stream."""
    import gzip
    assert progwrite.file_bytes("a\r\nb\n") == b"a\r\nb\n" and progwrite.file_bytes("a\nb\n") == b"a\nb\n"
    ok = {"m.script": "def m():\n  x\nend\n", "g.nc": "G0 X1\r\nM30\r\n", "h.nc": "G0 X1\nM30\n",
          "k.src": "DEF k()\r\nEND\r\n", "r.mod": "MODULE r\nENDMODULE\n", "u.dxf": "café\r\r\n",
          "l.ls": "/PROG l\r\n/END\r\n", "t.txt": "J 1\nend\n", "p.urp": gzip.compress("<URProgram>café</URProgram>".encode())}
    for n, t in ok.items():
        # the CR LF .ls is a plug-in post's (fanuc_r30ia); lithocam's native FANUC .ls is LF only (fanuc-fix2, merge
        # 8805301): the same text without the plug-in is refused just below
        progwrite.write_files([(tmp_path / n, t)], n, plugin="fanuc_r30ia" if n == "l.ls" else "")
        assert (tmp_path / n).read_bytes() == (t if isinstance(t, bytes) else t.encode("utf-8")), n
    with pytest.raises(program.PostRefused, match="CR LF line ends; FANUC TP needs LF"):
        progwrite.write_files([(tmp_path / "n.ls", ok["l.ls"])], "n.ls")
    bad = {"a.src": ("DEF a()\n; 90°\nEND\n", "byte 12 \\(line 2\\) is not ASCII; KRL needs ASCII"),
           "b.mod": ("MODULE b\n! café\nENDMODULE\n", "not ASCII; RAPID needs ASCII"),
           "c.nc": ("(pièce)\nM30\n", "not ASCII; G-code needs ASCII"),
           "d.script": ("def d():\r\nend\r\n", "CR LF line ends; URScript needs LF"),
           "e.src": ("DEF e()\r\r\nEND\r\r\n", "a carriage return that does not end a line"),
           "f.nc": ("G0 X1\rM30\r", "a carriage return that does not end a line"),
           "g.mod": ("MODULE g\r\nENDMODULE\n", "mixed line ends \\(1 LF, 1 CR LF\\)"),
           "Main.LS": ("/PROG Main\n  CALL pièce ;\n/END\n", "not ASCII; the plug-in post fanuc_r30ia needs ASCII"),
           "w.txt": ("abc\r\r\n", "a carriage return that does not end a line"),
           "x.ls": ("A\r\nB\n", "mixed line ends"),
           "q.urp": ("\x1f\x8b café", "is not a readable gzip file")}
    for n, (t, why) in bad.items():
        # Main.LS is the plug-in post's file (fanuc_r30ia), read by the plug-in rule; the native .ls rule refuses it too
        plug = "fanuc_r30ia" if n == "Main.LS" else ""
        with pytest.raises(program.PostRefused, match="read-back FAIL: {}: .*{}".format(n.replace(".", "\\."), why)):
            progwrite.write_files([(tmp_path / n, t)], n, plugin=plug)
        assert not (tmp_path / n).exists(), n
    with pytest.raises(program.PostRefused, match="read-back FAIL: Main\\.LS: .*not ASCII; FANUC TP needs ASCII"):
        progwrite.write_files([(tmp_path / "Main.LS", bad["Main.LS"][0])], "Main.LS")


@pytest.mark.skipif(os.name != "nt", reason="Windows refuses to rename a file another handle holds open")
def test_a_target_held_open_is_refused_and_the_older_files_stay(tmp_path):
    names = ["Main.src", "Main_p1.src"]
    old = _older(tmp_path, names)
    with open(tmp_path / "Main_p1.src", "rb"):          # the controller software holds the second file open
        with pytest.raises(program.PostRefused, match="PermissionError") as e:
            progwrite.write_files([(tmp_path / n, "new\n") for n in names], "Main")
    assert "An older program from " in str(e.value)
    assert _listing(tmp_path) == old                    # the first file was moved aside and put back


def _two_moves(robot="kr120"):
    s = example_cable(api.Session(robot))
    H = list(np.degrees(program.HOME[robot]))
    # the tool in force, as a user sets it (the gate needs a tool record with a TCP before any motion: tool-upright
    # round 9, fail closed)
    s.program("Main").add("set_tool", tool="W7")
    s.program("Main").add("movej", joints=H)
    s.program("Main").add("movej", joints=[H[0] + 5.0] + H[1:])
    assert not s.simulate("Main", collisions=False).errors
    return s


def test_session_post_saves_a_split_program_all_or_none(tmp_path, monkeypatch):
    """Audit round 4: a read-only target raised a raw PermissionError from Session.post, and a full disk on file 2 of
    a split KRL program raised a raw OSError and left a partial Main.src."""
    # owner decision 2026-12-06: a split program is one program folder <out>/Main/ (studio.pagebundle)
    s = _dome_session(tmp_path, "kr120")
    s.simulate("Main")
    out = tmp_path / "prog"
    (out / "Main").mkdir(parents=True)
    _older(out / "Main", ["Main.src", "Main_p1.src"])
    old = _listing(out)
    kw = dict(allow_no_collisions=True, options={"max_lines": 200})
    with pytest.MonkeyPatch.context() as mp:
        _full_on(2, mp)
        with pytest.raises(api.ApiError) as e:
            s.post("Main", "krl", path=out / "Main.src", **kw)
    assert "No space left on device" in str(e.value) and "older program folder" in str(e.value)
    assert _listing(out) == old
    if os.name == "nt":      # Windows refuses to replace a file another handle holds open; Linux and macOS allow it
        with open(out / "Main" / "Main_p1.src", "rb"):     # the controller software holds an older part open
            with pytest.raises(api.ApiError, match="could not be saved") as e:
                s.post("Main", "krl", path=out / "Main.src", **kw)
        assert "older program folder" in str(e.value) and _listing(out) == old
    text = s.post("Main", "krl", path=out / "Main.src", **kw)
    files = _listing(out / "Main")
    assert len(files) >= 3 and sorted(_listing(out)) == sorted("Main/" + n for n in files)
    from lithocam.studio import pagebundle
    assert pagebundle.page_sha(files["Main.src"], "krl") == \
        pagebundle.page_sha(progwrite.file_bytes(s.last_post.files[0]), "krl")
    assert text.count("DEF ") == len(files)


def test_session_post_saves_a_plug_in_program_all_or_none(tmp_path, monkeypatch):
    s = _two_moves("ur10e")      # round 10: kuka_krc4_dat is folder mode now; universal_robots keeps the marks
    old = _older(tmp_path, ["Main_SIMONLY.script", "Main_SIMONLY.urp"])
    with pytest.MonkeyPatch.context() as mp:
        _full_on(2, mp)                                 # universal_robots writes Main_SIMONLY.script and .urp
        with pytest.raises(api.ApiError, match="No space left on device") as e:
            s.post("Main", "universal_robots", path=tmp_path / "Main_SIMONLY.script", allow_no_collisions=True,
                   simulation_only=True)
    assert "An older program from " in str(e.value) and _listing(tmp_path) == old
    os.chmod(tmp_path / "Main_SIMONLY.script", stat.S_IREAD)
    try:
        with pytest.raises(api.ApiError, match="Main_SIMONLY.script is read-only"):
            s.post("Main", "universal_robots", path=tmp_path / "Main_SIMONLY.script", allow_no_collisions=True,
                   simulation_only=True)
        assert _listing(tmp_path) == old
    finally:
        os.chmod(tmp_path / "Main_SIMONLY.script", stat.S_IWRITE | stat.S_IREAD)
    with pytest.raises(api.ApiError, match="not yet verified for machine use"):          # owner decision 2026-12-06
        s.post("Main", "universal_robots", path=tmp_path / "Main_SIMONLY.script", allow_no_collisions=True)
    assert _listing(tmp_path) == old
    s.post("Main", "universal_robots", path=tmp_path / "Main_SIMONLY.script", allow_no_collisions=True, simulation_only=True)
    assert sorted(_listing(tmp_path)) == ["Main_SIMONLY.script", "Main_SIMONLY.urp"] and _listing(tmp_path) != old
    # a path without SIMONLY: the SIMULATION ONLY files go beside it as <stem>_SIMONLY<ext>
    s.post("Main", "universal_robots", path=tmp_path / "Other.script", allow_no_collisions=True, simulation_only=True)
    assert s.last_post.path == str(tmp_path / "Other_SIMONLY.script") and (tmp_path / "Other_SIMONLY.script").exists()
    assert not (tmp_path / "Other.script").exists()


def _crash(exc):
    def f(*a, **k):
        raise exc
    return f


@pytest.mark.parametrize("where", ["write_files", "joint_targets", "cartesian_readback"])
@pytest.mark.parametrize("exc", [IndexError("idx"), OSError(5, "io"), KeyError("k")])
def test_a_crash_of_our_writer_or_read_back_is_a_refusal_everywhere(tmp_path, monkeypatch, where, exc):
    """Audit round 4: an IndexError or OSError in lithocam's own writer (post.write_files) or read-back
    (post.joint_targets, cartesian_readback) escaped raw from Session.post and postchecks."""
    s = _two_moves()
    ex = s._last
    recs = program.gate_records(s.station, ex, False, True, s._tool_map())
    monkeypatch.setattr(program if where == "cartesian_readback" else post, where, _crash(exc))
    name = type(exc).__name__
    with pytest.raises(api.ApiError, match=r"not posted \(krl\): {}".format(name)):
        s.post("Main", "krl", path=tmp_path / "Main.src", allow_no_collisions=True)
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(program.PostRefused, match=r"not posted \(krl\): {}".format(name)):
        program.write_checked(s.station, s.robot, recs, "krl")          # the writer's own boundary
    with pytest.raises(program.PostRefused, match=name):
        postchecks.write_program(s.station, s.robot, ex, recs, "krl")
    rows = postchecks.post_checks(s.station, s.station.programs[0], ex, s._tool_map(), "krl", robot=s.robot)
    assert rows[-1].key == "write" and rows[-1].state == postchecks.BLOCKED and name in rows[-1].reason


def test_a_missing_g_code_machine_file_is_a_refusal_in_postchecks(tmp_path):
    """Audit round 4: a gcode_machine file that does not exist raised a raw FileNotFoundError."""
    s = _two_moves()
    ex = s._last
    recs = program.gate_records(s.station, ex, False, True, s._tool_map())
    nope = str(tmp_path / "nope.json")
    with pytest.raises(program.PostRefused, match="FileNotFoundError"):
        postchecks.write_program(s.station, s.robot, ex, recs, "gcode", gcode_machine=nope)
    rows = postchecks.post_checks(s.station, s.station.programs[0], ex, s._tool_map(), "gcode", robot=s.robot,
                                  gcode_machine=nope)
    assert rows[-1].state == postchecks.BLOCKED and "FileNotFoundError" in rows[-1].reason


def test_session_post_and_post_checks_let_no_raw_exception_out(tmp_path, monkeypatch):
    s = _two_moves()
    ex = s._last
    monkeypatch.setattr(program, "gate_records", _crash(ZeroDivisionError("zd")))
    with pytest.raises(api.ApiError, match="ZeroDivisionError: zd"):
        s.post("Main", "krl", allow_no_collisions=True)
    with pytest.raises(api.ApiError, match="ZeroDivisionError: zd"):
        s.post("Main", "kuka_krc4", allow_no_collisions=True)
    rows = postchecks.post_checks(s.station, s.station.programs[0], ex, s._tool_map(), "krl", robot=s.robot)
    assert [r.key for r in rows[:2]] == ["generate", "fresh"]               # the rows before the failure stay
    assert rows[-1].state == postchecks.BLOCKED and "ZeroDivisionError: zd" in rows[-1].reason


def test_the_dry_run_package_is_saved_all_or_none(tmp_path):
    # owner decision 2026-12-06: the package (always paged) is one program folder <path parent>/<path stem>/
    s = _two_moves()
    (tmp_path / "DRY").mkdir()
    _older(tmp_path / "DRY", ["DRY.src"])
    old = _listing(tmp_path)
    if os.name == "nt":      # Windows refuses to replace a file another handle holds open; Linux and macOS allow it
        with open(tmp_path / "DRY" / "DRY.src", "rb"):            # an older package file held open
            with pytest.raises(api.ApiError, match="could not be saved"):
                s.dry_run(path=tmp_path / "DRY.src")
        assert _listing(tmp_path) == old
    d = s.dry_run(path=tmp_path / "DRY.src")
    got = _listing(tmp_path / "DRY")
    assert len(got) == len(d.files) and "DRY.src" not in got and sorted(_listing(tmp_path)) == \
        sorted("DRY/" + n for n in got)


def test_simulate_refuses_q0_and_movej_joints_of_the_wrong_type_or_shape():
    """Audit round 4: simulate took q0 [True, ...] and ["0.0", ...] (ok=True), crashed raw on ["bad", ...]; a scalar
    movej joints=45 planned and [0, 0] or a 2x3 matrix crashed raw. limit_violations raveled [q] into a joint list."""
    s = _two_moves()
    H = list(program.HOME["kr120"])
    assert program.number_array([]) is None and program.number_array([[]]) is None
    for q0 in ([True] * 6, ["0.0"] * 6, ["bad"] * 6, H[:5], [H], [np.nan] + H[1:], 0.5):
        with pytest.raises(api.ApiError, match="q0 .* refused"):
            s.simulate("Main", collisions=False, q0=q0)
    assert s.simulate("Main", collisions=False, q0=H).ok
    for j in (45, [0, 0], [[0, 0, 0], [0, 0, 0]], [list(np.degrees(H))]):
        s2 = _two_moves()
        s2.station.programs[0].steps[-1].params["joints"] = j
        with pytest.raises(api.ApiError, match="not a list of 6 joint values"):
            s2.simulate("Main", collisions=False)
        ex = program.expand(s2.station, s2.robot, s2.station.programs[0], s2._tool_map(), None)
        assert any(i.code == "STEP_NOT_READY" and "not a list of 6 joint values" in i.message
                   for i in ex.typed_issues), j
    lo, hi = program._joint_limits("kr120")
    st = program.Station(robot="kr120")
    for q in ([H[:3], H[3:]], [H], 0.5):
        bad = program.limit_violations(lo, hi, [post.Rec("movej", {"q": q})], st)
        assert bad and "is not a list of 6 joints" in bad[0], (q, bad)
    assert program.limit_violations(lo, hi, [post.Rec("movej", {"q": H})], st) == []


def test_limit_violations_refuses_a_pose_that_is_not_a_matrix_of_numbers():
    """Audit round 4: a movel record whose pose held bools or text passed limit_violations."""
    s = _two_moves()
    H = list(program.HOME["kr120"])
    T = s.robot.tcp(np.asarray(H, float))
    lo, hi = program._joint_limits("kr120")
    st = program.Station(robot="kr120")
    assert program.limit_violations(lo, hi, [post.Rec("movel", {"q": H, "pose": T.tolist()})], st) == []
    for bad in ((T != 0).tolist(), [["1"] * 4] * 4, "bad", T[:3].tolist(), np.full((4, 4), np.nan)):
        for rec in (post.Rec("movel", {"q": H, "pose": bad}),
                    post.Rec("movec", {"q": H, "pose": T, "q_via": H, "pose_via": bad})):
            got = program.limit_violations(lo, hi, [rec], st)
            assert got and "is not a 4x4 matrix of finite numbers" in got[0], (rec.kind, got)
