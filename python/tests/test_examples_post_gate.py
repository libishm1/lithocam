# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Owner rule C3 in the examples (2026-12-05): an example writes a runnable program file only after the post gate and
a passed read-back. A refused or unread program writes no program file; a diagnostic is never a robot program file.
Every value here is a TEST value."""
import importlib.util
import types
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from lithocam import post, wiresaw_cnc as wc  # noqa: E402
from lithocam.studio import program  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PROGRAM_SUFFIXES = (".src", ".dat", ".mod", ".modx", ".script", ".urp", ".nc", ".gcode")


def _example(name):
    spec = importlib.util.spec_from_file_location(name + "_example_c3", ROOT / "examples" / (name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _programs(out):
    return [p.name for p in Path(out).iterdir() if p.name.lower().endswith(PROGRAM_SUFFIXES)]


def _all_programs(out):
    """Program files anywhere below `out` (a paged program is one folder, owner decision 2026-12-06)."""
    return [p.name for p in Path(out).rglob("*") if p.is_file() and p.name.lower().endswith(PROGRAM_SUFFIXES)]


def _posted(files):
    return types.SimpleNamespace(files=list(files), text="".join(files), readback=["PASS"], warnings=[])


def _refuse(*a, **k):
    raise program.PostRefused("not posted: TEST refusal")


def test_statue_diagnostics_are_never_robot_program_files(tmp_path, monkeypatch):
    st = _example("statue_turntable")
    files = ["MODULE Finish\nENDMODULE\n", "MODULE Finish_p1\nENDMODULE\n"]
    ex = types.SimpleNamespace(records=[], collisions=True, unreachable=0)
    station = types.SimpleNamespace(robot="irb6700")
    monkeypatch.setattr(program, "write_checked", lambda *a, **k: _posted(files))
    monkeypatch.setattr(program, "gate_records", _refuse)                 # the gate refuses: a diagnostic
    po = st.post_checked(ex, station, None, {}, tmp_path, "s")
    assert po["gate"].startswith("not posted") and _programs(tmp_path) == []
    assert [p.name for p in po["files"]] == ["s_REFUSED_diag.diag.txt", "s_REFUSED_diag_Finish_p1.diag.txt"]
    assert all(p.read_text(encoding="utf-8").splitlines()[0] == st.DIAG_FIRST_LINE for p in po["files"])
    calls = []

    def unsplit(*a, **k):                                                 # the writer refuses the split once
        calls.append(k)
        if len(calls) == 1:
            raise program.PostRefused("not posted: TEST over the line limit")
        return _posted(files[:1])
    monkeypatch.setattr(program, "gate_records", lambda *a, **k: [])
    monkeypatch.setattr(program, "write_checked", unsplit)
    (tmp_path / "u").mkdir()
    po = st.post_checked(ex, station, None, {}, tmp_path / "u", "s")
    assert [p.name for p in po["files"]] == ["s_UNSPLIT_diag.diag.txt"] and _programs(tmp_path / "u") == []
    # gate and read-back passed: a paged program is one program folder <out>/<stem>/ (owner decision 2026-12-06),
    # read back whole (studio.pagebundle); no loose program file beside it
    # the writer's texts carry the alpha banner in their header block, as program.write_checked writes them (owner
    # decision 2026-12-07; the bundle read-back requires it in every file)
    a_ = "  ! {}\n".format(post.ALPHA_BANNER)
    paged = ["MODULE Finish\n" + a_ + "  PROC main()\n    Finish_p1;\n  ENDPROC\nENDMODULE\n",
             "MODULE Finish_p1\n" + a_ + "  PROC Finish_p1()\n  ENDPROC\nENDMODULE\n"]
    monkeypatch.setattr(program, "write_checked", lambda *a, **k: _posted(paged))
    (tmp_path / "p").mkdir()
    po = st.post_checked(ex, program.Station(robot="irb6700"), None, {}, tmp_path / "p", "s")
    assert po["gate"] == "posted" and _programs(tmp_path / "p") == []
    assert sorted(_programs(tmp_path / "p" / "s")) == ["Finish.mod", "Finish_p1.mod"]
    assert any(r.startswith("bundle: PASS (1 pages + wrapper") for r in po["readback"])
    broken = [paged[0].replace("    Finish_p1;\n", ""), paged[1]]       # the wrapper does not call its page
    monkeypatch.setattr(program, "write_checked", lambda *a, **k: _posted(broken))
    (tmp_path / "q").mkdir()
    with pytest.raises(program.PostRefused, match="calls the pages"):
        st.post_checked(ex, program.Station(robot="irb6700"), None, {}, tmp_path / "q", "s")
    assert list((tmp_path / "q").iterdir()) == []


def test_bunny_posts_only_after_the_gate_and_the_read_back(tmp_path, monkeypatch):
    bunny = _example("bunny_wire_and_mill")
    st = program.Station(robot="kr120")
    ex = types.SimpleNamespace(collisions=False)
    for gate, write in ((_refuse, lambda *a, **k: _posted(["DEF x()\nEND\n"])), (lambda *a, **k: [], _refuse)):
        monkeypatch.setattr(program, "gate_records", gate)
        monkeypatch.setattr(program, "write_checked", write)
        paths, why = bunny.post_gated(st, None, ex, {}, tmp_path, "b")
        assert paths == [] and why == "not posted: TEST refusal" and _programs(tmp_path) == []
    seen = {}
    monkeypatch.setattr(program, "gate_records", lambda *a, **k: seen.update(k) or [])
    monkeypatch.setattr(program, "write_checked", lambda *a, **k: _posted(["DEF b()\nEND\n"]))
    paths, why = bunny.post_gated(st, None, ex, {}, tmp_path, "b")
    assert why == "" and [p.name for p in paths] == ["b.src"] and seen["allow_no_collisions"] is True
    assert "allow_unreachable" not in seen                                 # unreachable samples are refused


def test_freed_piece_script_is_written_only_after_its_read_back(monkeypatch):
    ex = _example("freed_piece_removal")
    robot = program.load_robot("ur10e")
    q0 = list(program.HOME["ur10e"])
    recs = [post.Rec("start", {"name": "remove_pieces"}), post.Rec("movej", {"q": q0}), post.Rec("end")]
    text, why = ex.checked_script(recs, robot, True)
    assert why == "" and "def remove_pieces" in text
    text, why = ex.checked_script(recs, robot, False)
    assert text == "" and "failed its check" in why
    bad = list(recs)
    bad[1] = post.Rec("movej", {"q": [q0[0] + 10.0] + q0[1:]})          # beyond the joint limit: refused
    text, why = ex.checked_script(bad, robot, True)
    assert text == "" and why.startswith("not posted")
    monkeypatch.setattr(program, "write_checked", _refuse)
    assert ex.checked_script(recs, robot, True) == ("", "not posted: TEST refusal")


def _wire_plan():
    mc = wc.MachineDef.load(ROOT / "examples" / "wiresaw_machines" / "generic_xy.json")
    demo = _example("wiresaw_cnc_demo")
    job = wc.WireJob("slab outline", [wc.Setup2D(demo.slab_profile(), name="outline")], feed=100.0)
    return demo, mc, job, wc.plan_job(job, mc)


def test_wire_saw_g_code_is_read_back_against_the_plan(tmp_path, monkeypatch):
    demo, mc, job, plan = _wire_plan()
    texts = wc.write_checked(plan)
    ok, lines = wc.readback(plan, texts)
    assert ok and lines[0].startswith("PASS")
    line = next(ln for ln in texts[0].splitlines() if " X" in ln and ln.lstrip("N0123456789 ").startswith("G1"))
    moved = line.replace(" X", " X1", 1)                                  # one target moved
    ok, lines = wc.readback(plan, [texts[0].replace(line, moved, 1)] + texts[1:])
    assert not ok and lines[0].startswith("FAIL move")
    cut = "\n".join(ln for ln in texts[0].splitlines() if ln != line) + "\n"   # one block dropped
    assert not wc.readback(plan, [cut] + texts[1:])[0]
    last = [ln for ln in texts[-1].splitlines() if ln.lstrip("N0123456789 ").startswith(("G0", "G1"))][-1]
    extra = texts[-1].replace(last, last + "\n" + last.lstrip("N0123456789 "), 1)      # the last move once more
    ok, lines = wc.readback(plan, texts[:-1] + [extra])
    assert not ok and "motion blocks read back" in lines[0]
    monkeypatch.setattr(wc, "gcode_files", lambda p: [texts[0].replace(line, moved, 1)] + texts[1:])
    with pytest.raises(wc.ProgramError, match="does not read back"):
        wc.write_checked(plan)
    (tmp_path / "slab_1.nc").write_text("G0 X0\n", encoding="utf-8")       # an earlier run's program
    demo.run(job, mc, "slab", tmp_path, "slab")
    assert _programs(tmp_path) == []


def test_gantry_demo_removes_an_older_program_and_writes_only_on_pass(tmp_path, monkeypatch):
    """Audit 2026-12-05 round 3: wiresaw_gantry_demo left an older gantry_profile_<n>.nc beside a failed read-back.
    The older files are removed first; a refused plan, a refusal or failed read-back in write_checked, or a read-back
    that is not ok writes no program."""
    demo = _example("wiresaw_gantry_demo")
    rb_ok = types.SimpleNamespace(ok=True, lines=["PASS 2 motion blocks"])

    def stale():
        for k in (1, 2):
            (tmp_path / "gantry_profile_{}.nc".format(k)).write_text("G0 X0\n", encoding="utf-8")

    def fails(_gp):
        raise wc.ProgramError("the posted program failed its read-back: TEST")
    for ok, write in ((False, lambda gp: (["G1 X1\n"], rb_ok)), (True, fails),
                      (True, lambda gp: (["G1 X1\n"], types.SimpleNamespace(ok=False, lines=["FAIL move 1"])))):
        stale()
        monkeypatch.setattr(demo.wg, "write_checked", write)
        paths, why = demo.write_program(types.SimpleNamespace(ok=ok), tmp_path, "gantry_profile")
        assert paths == [] and why.startswith("not posted") and _programs(tmp_path) == []
    stale()
    monkeypatch.setattr(demo.wg, "write_checked", lambda gp: (["G1 X1\n"], rb_ok))
    paths, why = demo.write_program(types.SimpleNamespace(ok=True), tmp_path, "gantry_profile")
    assert why == "PASS 2 motion blocks" and _programs(tmp_path) == ["gantry_profile_1.nc"]
    assert (tmp_path / "gantry_profile_1.nc").read_text(encoding="utf-8") == "G1 X1\n"


def test_bunny_and_statue_remove_an_older_program_before_posting(tmp_path, monkeypatch):
    """Audit 2026-12-05 round 3 (item 2, other examples): an older run's program of the same stem is removed before
    posting, so a refusal leaves no program file beside the reason."""
    bunny = _example("bunny_wire_and_mill")
    st = _example("statue_turntable")
    monkeypatch.setattr(program, "gate_records", _refuse)
    monkeypatch.setattr(program, "write_checked", _refuse)
    (tmp_path / "b.src").write_text("DEF b()\nEND\n", encoding="utf-8")
    (tmp_path / "b_p1.src").write_text("DEF b_p1()\nEND\n", encoding="utf-8")
    paths, why = bunny.post_gated(program.Station(robot="kr120"), None, types.SimpleNamespace(collisions=False), {},
                                  tmp_path, "b")
    assert paths == [] and _programs(tmp_path) == []
    (tmp_path / "s").mkdir()
    (tmp_path / "s" / "s.mod").write_text("MODULE s\nENDMODULE\n", encoding="utf-8")
    (tmp_path / "s" / "s_p1.mod").write_text("MODULE s_p1\nENDMODULE\n", encoding="utf-8")
    ex = types.SimpleNamespace(records=[], collisions=True, unreachable=0)
    with pytest.raises(program.PostRefused):                    # the unsplit diagnostic is refused too: nothing
        st.post_checked(ex, types.SimpleNamespace(robot="irb6700"), None, {}, tmp_path / "s", "s")
    assert _programs(tmp_path / "s") == []


def test_examples_save_programs_through_the_one_writer_all_or_none(tmp_path, monkeypatch):
    """Audit 2026-12-05 round 4: every example program goes through studio.progwrite (all files or none, read back
    before they are moved into place). The disk is full on the last file (OSError ENOSPC, mocked): no program file is
    left, and the reason is returned or printed. Without the fault each example writes its files."""
    from lithocam.studio import progwrite
    real = progwrite._put

    def full_on(n):
        calls = [0]

        def put(path, data):
            calls[0] += 1
            if calls[0] == n:
                raise OSError(28, "No space left on device")
            return real(path, data)
        return put
    # a paged RAPID program (wrapper calling its page): written as one program folder (owner decision 2026-12-06)
    a_ = "  ! {}\n".format(post.ALPHA_BANNER)                # the writer's header block carries the alpha banner
    two = ["MODULE b\n" + a_ + "  PROC main()\n    b_p1;\n  ENDPROC\nENDMODULE\n",
           "MODULE b_p1\n" + a_ + "  PROC b_p1()\n  ENDPROC\nENDMODULE\n"]
    bunny, st = _example("bunny_wire_and_mill"), _example("statue_turntable")
    gantry, fp = _example("wiresaw_gantry_demo"), _example("freed_piece_removal")
    rb_ok = types.SimpleNamespace(ok=True, lines=["PASS 2 motion blocks"])
    monkeypatch.setattr(program, "gate_records", lambda *a, **k: [])
    monkeypatch.setattr(program, "write_checked", lambda *a, **k: _posted(two))
    monkeypatch.setattr(gantry.wg, "write_checked", lambda gp: (["G1 X1\n", "G1 X2\n"], rb_ok))
    ex = types.SimpleNamespace(records=[], collisions=True, unreachable=0)
    cases = {
        "bunny": lambda d: bunny.post_gated(program.Station(robot="irb6700"), None, ex, {}, d, "b"),
        "statue": lambda d: st.post_checked(ex, program.Station(robot="irb6700"), None, {}, d, "s"),
        "gantry": lambda d: gantry.write_program(types.SimpleNamespace(ok=True), d, "g"),
        "freed": lambda d: fp.save_script(d / "remove_pieces.script", "def remove_pieces():\nend\n", ""),
        "wire_cnc": lambda d: _wire_plan()[0].run(_wire_plan()[2], _wire_plan()[1], "slab", d, "slab"),
    }
    for name, f in cases.items():
        d = tmp_path / name
        d.mkdir()
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(progwrite, "_put", full_on(1 if name in ("freed", "wire_cnc") else 2))
            try:
                got = f(d)
            except program.PostRefused as e:            # statue_turntable.post_checked raises its refusals
                got = str(e)
        assert _all_programs(d) == [] and [p.name for p in d.iterdir() if p.name.startswith(".lithocam")] == [], name
        assert "No space left on device" in str(got) or name == "wire_cnc", (name, got)
        f(d)
        assert _all_programs(d), name
        if name in ("bunny", "statue"):            # the paged program is one folder, nothing loose beside it
            assert _programs(d) == [] and sorted(_all_programs(d)) == ["b.mod", "b_p1.mod"], name
    # the bridge saw slab example, its planner stood in for
    bridge = _example("bridge_saw_slab")
    first = types.SimpleNamespace(ok=True, matched=1, n=1, max_tip_err=0.0, rotary_mismatch=0)
    monkeypatch.setattr(bridge.slabplan, "load_job", lambda p: dict.fromkeys(
        ("layout", "blade", "rules", "machine", "policy")))
    monkeypatch.setattr(bridge.slabplan, "plan", lambda *a: types.SimpleNamespace(ok=True, to_dict=dict,
                                                                                  summary=lambda: "TEST plan"))
    monkeypatch.setattr(bridge.slabplan, "post_checked", lambda *a: types.SimpleNamespace(
        ok=True, texts=["G0 X0\n"], first=first, second=types.SimpleNamespace(lines=["PASS"])))
    monkeypatch.setattr(bridge.slabplan, "picture", lambda *a: (_ for _ in ()).throw(ImportError("TEST")))
    monkeypatch.setattr(bridge, "Chain", types.SimpleNamespace(load=lambda m: None))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(progwrite, "_put", full_on(1))
        assert bridge.main(tmp_path / "bridge") == 1
    assert _programs(tmp_path / "bridge") == []
    assert "No space left on device" in (tmp_path / "bridge" / "slab_plan_summary.txt").read_text(encoding="utf-8")
    assert bridge.main(tmp_path / "bridge") == 0 and _programs(tmp_path / "bridge") == ["slab_plan.nc"]


def _crash(exc):
    def f(*a, **k):
        raise exc
    return f


def test_example_helpers_let_no_raw_exception_out(tmp_path, monkeypatch, capsys):
    """Audit 2026-12-06 round 5: a read-only older g_1.nc raised a raw PermissionError in wiresaw_gantry_demo, a
    ZeroDivisionError escaped bunny_wire_and_mill.post_gated and statue_turntable.post_checked, an IndexError
    escaped wiresaw_cnc_demo.run, and bridge_saw_slab.main had no boundary. Each is a refusal with the reason, and
    no program file is left."""
    gantry, bunny = _example("wiresaw_gantry_demo"), _example("bunny_wire_and_mill")
    st, demo, bridge = _example("statue_turntable"), _example("wiresaw_cnc_demo"), _example("bridge_saw_slab")
    (tmp_path / "g_1.nc").write_text("G0 X0\n", encoding="utf-8")
    (tmp_path / "b.src").write_text("DEF b()\nEND\n", encoding="utf-8")
    real_unlink = Path.unlink

    def locked(self, *a, **k):
        if self.suffix in (".nc", ".src"):
            raise PermissionError(13, "read-only by the test", str(self))
        return real_unlink(self, *a, **k)
    with monkeypatch.context() as mp:
        mp.setattr(Path, "unlink", locked)
        paths, why = gantry.write_program(types.SimpleNamespace(ok=True), tmp_path, "g")
        assert paths == [] and why.startswith("not posted: an older program could not be removed (PermissionError")
        paths, why = bunny.post_gated(program.Station(robot="kr120"), None, types.SimpleNamespace(collisions=False),
                                      {}, tmp_path, "b")
        assert paths == [] and why.startswith("not posted: an older program could not be removed (PermissionError")
        with pytest.raises(program.PostRefused, match="PermissionError"):
            st.post_checked(types.SimpleNamespace(records=[], collisions=True, unreachable=0),
                            types.SimpleNamespace(robot="kr120"), None, {}, tmp_path, "b")
    for p in (tmp_path / "g_1.nc", tmp_path / "b.src"):
        p.unlink()
    monkeypatch.setattr(program, "gate_records", _crash(ZeroDivisionError("zd")))
    paths, why = bunny.post_gated(program.Station(robot="kr120"), None, types.SimpleNamespace(collisions=False), {},
                                  tmp_path, "b")
    assert paths == [] and why.startswith("not posted: ZeroDivisionError: zd")
    with pytest.raises(program.PostRefused, match="not posted: ZeroDivisionError: zd"):
        st.post_checked(types.SimpleNamespace(records=[], collisions=True, unreachable=0),
                        types.SimpleNamespace(robot="kr120"), None, {}, tmp_path, "s")
    _d, mc, job, _p = _wire_plan()
    monkeypatch.setattr(demo.wc, "plan_job", _crash(IndexError("idx")))
    demo.run(job, mc, "slab", tmp_path, "slab")
    assert "NOT POSTED, no .nc file: IndexError: idx" in capsys.readouterr().out
    monkeypatch.setattr(bridge.slabplan, "load_job", _crash(KeyError("job")))
    assert bridge.main(tmp_path / "bridge") == 1
    assert "not posted: KeyError: 'job'" in capsys.readouterr().out
    assert _programs(tmp_path) == []


def test_freed_piece_and_wire_cnc_demo_let_no_raw_exception_out(tmp_path, monkeypatch, capsys):
    """Round 8 audit: freed_piece_removal.checked_script let a ZeroDivisionError of the writer out, save_script and
    wiresaw_cnc_demo.run a RuntimeError of progwrite, and main unlinked an older remove_pieces.script outside any
    boundary (a read-only one raised PermissionError). Each is a refusal with the reason; no program is left."""
    from lithocam.studio import progwrite
    fp, demo = _example("freed_piece_removal"), _example("wiresaw_cnc_demo")
    robot = program.load_robot("ur10e")
    recs = [post.Rec("start", {"name": "remove_pieces"}), post.Rec("movej", {"q": list(program.HOME["ur10e"])}),
            post.Rec("end")]
    script = tmp_path / "remove_pieces.script"
    with monkeypatch.context() as mp:
        mp.setattr(program, "write_checked", _crash(ZeroDivisionError("zd")))
        assert fp.checked_script(recs, robot, True) == ("", "not posted: ZeroDivisionError: zd")
    with monkeypatch.context() as mp:
        mp.setattr(progwrite, "write_files", _crash(RuntimeError("rt")))
        assert fp.save_script(script, "def remove_pieces():\nend\n", "") == "not posted: RuntimeError: rt"
        assert fp.post_script(script, "def remove_pieces():\nend\n", "") == "not posted: RuntimeError: rt"
        _d, mc, job, _p = _wire_plan()
        demo.run(job, mc, "slab", tmp_path, "slab")
        assert "NOT POSTED, no .nc file: RuntimeError: rt" in capsys.readouterr().out
    script.write_text("def old():\nend\n", encoding="utf-8")     # an older run's script, then a refusal
    assert fp.post_script(script, "", "not posted: TEST") == "not posted: TEST" and not script.exists()
    script.write_text("def old():\nend\n", encoding="utf-8")
    real_unlink = Path.unlink

    def locked(self, *a, **k):
        if self.suffix == ".script":
            raise PermissionError(13, "read-only by the test", str(self))
        return real_unlink(self, *a, **k)
    with monkeypatch.context() as mp:
        mp.setattr(Path, "unlink", locked)
        why = fp.post_script(script, "", "not posted: TEST")
    assert why.startswith("not posted: TEST An older remove_pieces.script could not be removed (PermissionError")
    script.unlink()
    assert fp.post_script(script, "def remove_pieces():\nend\n", "") == "" and script.exists()


def test_examples_name_an_older_routine_part_they_keep_in_the_refusal(tmp_path, monkeypatch):
    """Owner 2026-12-05: a part named after the routine (<program>_p<k>) is not the example's own file: it is kept,
    and the printed reason says: Nothing was written. An older program from <time> is still at <path>; ..."""
    bunny = _example("bunny_wire_and_mill")
    st = _example("statue_turntable")
    monkeypatch.setattr(program, "gate_records", _refuse)
    monkeypatch.setattr(program, "write_checked", _refuse)
    recs = [post.Rec("start", {"name": "Rough"})]
    old = tmp_path / "Rough_p1.src"
    old.write_text("DEF Rough_p1()\nEND\n", encoding="utf-8")
    paths, why = bunny.post_gated(program.Station(robot="kr120"), None,
                                  types.SimpleNamespace(collisions=False, records=recs), {}, tmp_path, "b")
    assert paths == [] and why.startswith("not posted: TEST refusal Nothing was written. An older program from ")
    assert "is still at {}; it does not match this plan.".format(old) in why and old.exists()
    old = tmp_path / "Rough_p1.mod"
    old.write_text("MODULE Rough_p1\nENDMODULE\n", encoding="utf-8")
    ex = types.SimpleNamespace(records=recs, collisions=True, unreachable=0)
    with pytest.raises(program.PostRefused, match="Nothing was written. An older program from .* it does not match"):
        st.post_checked(ex, types.SimpleNamespace(robot="irb6700"), None, {}, tmp_path, "s")
    assert old.exists()
    monkeypatch.setattr(program, "write_checked", lambda *a, **k: _posted(["MODULE s\nENDMODULE\n"]))
    po = st.post_checked(ex, types.SimpleNamespace(robot="irb6700"), None, {}, tmp_path, "s")   # gate refused
    assert "Nothing was written. An older program from " in po["gate"] and str(old) in po["gate"]
