# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Post gate round 9, SIMULATION ONLY plug-in programs in the Session and the Studio (audit task 047, item 5 and
Top 1-2): the marks are checked as the files are handed out, a program name never stands in for simulation_only, the
Studio saves a SIMULATION ONLY program only under a _SIMONLY name and always asks before a plug-in post."""
import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from cable_example import example_cable  # noqa: E402
from test_post_fanuc import fanuc  # noqa: E402,F401
from test_posts_compat import fixture  # noqa: E402

from lithocam import posts_compat  # noqa: E402
from lithocam.studio import api, program  # noqa: E402


def _session(name="Main", robot="kr120"):
    s = example_cable(api.Session(robot))
    H = list(np.degrees(program.HOME[robot]))
    # the tool in force before the motions (tool-upright round 9: a motion with no tool record with a TCP before it
    # is refused, fail closed)
    s.program(name).add("set_tool", tool="W7")
    s.program(name).add("movej", joints=H)
    s.program(name).add("movej", joints=[H[0] + 5.0] + H[1:])
    assert not s.simulate(name, collisions=False).errors
    return s


def test_a_program_name_never_stands_in_for_simulation_only(tmp_path):
    """A program named Main_SIMONLY skipped the machine refusal without simulation_only=True."""
    s = _session("Main_SIMONLY")
    with pytest.raises(api.ApiError, match="not yet verified for machine use"):
        s.post("Main_SIMONLY", "kuka_krc4", path=tmp_path / "Main_SIMONLY.src", allow_no_collisions=True)
    assert list(tmp_path.iterdir()) == []
    assert "SIMULATION ONLY" in s.post("Main_SIMONLY", "kuka_krc4", allow_no_collisions=True, simulation_only=True)


def test_simulation_only_on_a_native_fanuc_post_names_what_exists(fanuc):
    """api.Session.post sent a native fanuc simulation_only post to export_simulation, which refuses 'fanuc'."""
    s = api.Session(fanuc)
    with pytest.raises(api.ApiError, match=r"lithocam writes no simulation-only fanuc program \(export_simulation: "
                                           r"urscript, krl, rapid\)") as e:
        s.post("Main", "fanuc", simulation_only=True)
    assert "is written by export_simulation" not in str(e.value)


def test_the_session_checks_the_marks_on_the_files_it_hands_out(tmp_path, monkeypatch):
    """Stripping _SIMONLY from a file name and the SIMULATION ONLY line from the text still gave readback PASS; the
    Session checks both on the names and bytes it hands out (after its own renaming) and writes nothing otherwise."""
    s = _session()
    real = posts_compat.post_program

    def stripped(kind):
        def run(recs, dialect, **o):
            r = real(recs, dialect, **o)
            if kind == "name":
                r.files = dict(r.files, **{"Main.dat": b"DEFDAT Main\nENDDAT\n"})
            else:
                r.files = {k: v.replace(b"SIMULATION ONLY", b"simulation run") for k, v in r.files.items()}
            return r
        return run
    for kind, why in (("name", "drops the _SIMONLY mark from Main.dat"),
                      ("text", "writes no SIMULATION ONLY comment in Main_SIMONLY.src")):
        with monkeypatch.context() as mp:
            mp.setattr(posts_compat, "post_program", stripped(kind))
            with pytest.raises(api.ApiError, match=r"not posted \(kuka_krc4, SIMULATION ONLY\): " + why):
                s.post("Main", "kuka_krc4", path=tmp_path / "Main.src", allow_no_collisions=True,
                       simulation_only=True)
        assert list(tmp_path.iterdir()) == []
    s.post("Main", "kuka_krc4", path=tmp_path / "Main.src", allow_no_collisions=True, simulation_only=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["Main_SIMONLY.src"]


@pytest.mark.parametrize("name, file", [("Roughing01_SIMONLY", "Roughing01.LS"), ("Dome_SIMONLY", "Dome_SIMON.LS")])
def test_the_vendored_fanuc_plug_in_that_cuts_the_mark_is_refused(name, file):
    """Fanuc_R30iA keeps 10 characters of a program name: Roughing01_SIMONLY became Roughing01.LS with readback
    PASS. The mark would be lost, so its text alone is refused; owner decision 2026-12-06: it posts in folder mode
    (test_postgate_round9_folder)."""
    from lithocam.post import Rec
    recs = posts_compat.simulation_only([Rec("start", {"name": name})] + fixture()[1:], "fanuc_r30ia")
    assert posts_compat.post_program(recs, "fanuc_r30ia").sim_folder == "drops the _SIMONLY mark from " + file
    with pytest.raises(ValueError, match=r"\(fanuc_r30ia, SIMULATION ONLY\): the post drops the _SIMONLY mark from {}; "
                                         r"its program is handed out only as a folder".format(file.replace(".", r"\."))):
        posts_compat.write(recs, "fanuc_r30ia")


# ---------------------------------------------------------------- the Studio
from test_studio_cost import _load, _post, plans, qapp, windows  # noqa: E402,F401


def _plug_in(w, dialect="kuka_krc4"):
    i = w.post_box.findData(dialect)
    assert i >= 0
    w.post_box.setCurrentIndex(i)


def test_the_studio_saves_a_simulation_only_program_under_a_simonly_name(qapp, windows, plans, monkeypatch, tmp_path):
    """Studio._post only suggested _SIMONLY in the save dialog: choosing Main.src overwrote a machine program. The
    saved name always carries _SIMONLY; the machine file at the chosen name stays as it was."""
    from lithocam.studio import app as A
    w, ex, prog = _load(windows, plans, "kr120", monkeypatch, checked=True)
    out = tmp_path / "chosen"
    out.mkdir()
    machine = out / "Main.src"
    machine.write_bytes(b"DEF Main()\nEND\n")
    monkeypatch.setattr(A.QFileDialog, "getSaveFileName", lambda *a, **k: (str(machine), ""))
    from lithocam.post import Rec
    real = posts_compat.post_program        # the dome is over kuka_krc4's page: its first 60 records, then the end
    monkeypatch.setattr(posts_compat, "post_program", lambda recs, d, **o: real(list(recs)[:60] + [Rec("end")], d, **o))
    before = w.post_box.currentIndex()
    try:
        _plug_in(w)
        asked, posted = _post(w, monkeypatch)
        assert "Plug-in post: SIMULATION ONLY" in asked and not posted
        assert machine.read_bytes() == b"DEF Main()\nEND\n"
        assert sorted(p.name for p in out.iterdir()) == ["Main.src", "Main_SIMONLY.src"], w.log.toPlainText()[-900:]
        assert "SIMULATION ONLY" in (out / "Main_SIMONLY.src").read_text()
    finally:
        w.post_box.setCurrentIndex(before)


def test_the_studio_refuses_a_plug_in_program_that_lost_its_marks(qapp, windows, plans, monkeypatch, tmp_path):
    """The Studio checks the marks on the names and bytes it saves (api._sim_marks): a file without _SIMONLY or no
    SIMULATION ONLY line is not saved."""
    from lithocam.post import Rec
    from lithocam.studio import app as A
    w, ex, prog = _load(windows, plans, "kr120", monkeypatch, checked=True)
    out = tmp_path / "chosen"
    out.mkdir()
    monkeypatch.setattr(A.QFileDialog, "getSaveFileName", lambda *a, **k: (str(out / "Main_SIMONLY.src"), ""))
    real = posts_compat.post_program

    def stripped(recs, d, **o):
        r = real(list(recs)[:60] + [Rec("end")], d, **o)
        r.files = {k: v.replace(b"SIMULATION ONLY", b"simulation run") for k, v in r.files.items()}
        return r
    monkeypatch.setattr(posts_compat, "post_program", stripped)
    before = w.post_box.currentIndex()
    try:
        _plug_in(w)
        asked, posted = _post(w, monkeypatch)
        assert not posted and list(out.iterdir()) == []
        assert "Not posted (kuka_krc4, SIMULATION ONLY): writes no SIMULATION ONLY comment in Main_SIMONLY.src" in w.log.toPlainText()
    finally:
        w.post_box.setCurrentIndex(before)


def test_the_studio_asks_before_a_plug_in_post_after_a_cable_simulation_only_answer(qapp, windows, plans,
                                                                                    monkeypatch, tmp_path):
    """At app.py's plug-in branch an earlier SIMULATION ONLY answer for the cable skipped the plug-in question. The
    question is asked whatever came before; No refuses and writes nothing."""
    from lithocam.studio import app as A
    w, ex, prog = _load(windows, plans, "kr120", monkeypatch, checked=True)
    real = program.gate_records

    def cable_missing(*a, **k):
        if not k.get("cable_sim_only"):
            e = program.PostRefused("not posted: TEST cable allowance not entered")
            e.sim_only = True
            raise e
        return real(*a, **k)
    monkeypatch.setattr(program, "gate_records", cable_missing)
    monkeypatch.setattr(w, "_cable_refusal_choice", lambda e: "sim")
    out = tmp_path / "chosen"
    out.mkdir()
    monkeypatch.setattr(A.QFileDialog, "getSaveFileName", lambda *a, **k: (str(out / "Main_SIMONLY.src"), ""))
    before = w.post_box.currentIndex()
    try:
        _plug_in(w)
        asked, posted = _post(w, monkeypatch, answer=False)
        assert asked == ["Plug-in post: SIMULATION ONLY"] and not posted and list(out.iterdir()) == []
        assert "not yet verified for machine use" in w.output.toPlainText()
    finally:
        w.post_box.setCurrentIndex(before)


# ---------------------------------------------------------------- round 10: M19, M23
def test_the_session_refuses_a_plug_in_save_of_an_unknown_extension(tmp_path):
    """M19: without plugin= in the Session's write, Main_SIMONLY.bin was saved unchecked. Refused, nothing written,
    and last_post is set only after a write that succeeded."""
    s = _session()
    out = tmp_path / "out"
    out.mkdir()
    s.last_post = "before"
    with pytest.raises(api.ApiError, match=r"Main_SIMONLY.bin: the extension '.bin' is no known kind"):
        s.post("Main", "kuka_krc4", path=out / "Main.bin", allow_no_collisions=True, simulation_only=True)
    assert list(out.iterdir()) == [] and s.last_post == "before"


def test_the_studio_refuses_a_plug_in_save_of_an_unknown_extension(qapp, windows, plans, monkeypatch, tmp_path):
    """M23: without plugin= in the Studio's write, a chosen Main_SIMONLY.bin was saved unchecked."""
    from lithocam.post import Rec
    from lithocam.studio import app as A
    w, ex, prog = _load(windows, plans, "kr120", monkeypatch, checked=True)
    out = tmp_path / "chosen"
    out.mkdir()
    monkeypatch.setattr(A.QFileDialog, "getSaveFileName", lambda *a, **k: (str(out / "Main_SIMONLY.bin"), ""))
    real = posts_compat.post_program
    monkeypatch.setattr(posts_compat, "post_program", lambda recs, d, **o: real(list(recs)[:60] + [Rec("end")], d, **o))
    before = w.post_box.currentIndex()
    try:
        _plug_in(w)
        asked, posted = _post(w, monkeypatch)
        assert not posted and list(out.iterdir()) == []
        assert "Main_SIMONLY.bin: the extension '.bin' is no known kind" in w.log.toPlainText()
    finally:
        w.post_box.setCurrentIndex(before)


# ---------------------------------------------------------------- round 11: the Studio's folder mode
def test_the_studio_saves_a_folder_mode_program_into_its_folder_and_never_shows_its_text(qapp, windows, plans,
                                                                                        monkeypatch, tmp_path):
    """Audit folder_mode_audit.md: the Studio showed the unmarked text of a folder-mode post in the Posted program
    tab, said 'saved as <name>_SIMONLY.ext' before saving a folder, and followed with the cable cell-data line.
    kuka_krc4_dat (its .dat holds no SIMULATION ONLY line) saves into Main_SIMONLY/ with SIMULATION_ONLY.txt."""
    from lithocam.post import Rec
    from lithocam.studio import app as A
    w, ex, prog = _load(windows, plans, "kr120", monkeypatch, checked=True)
    out = tmp_path / "chosen"
    out.mkdir()
    monkeypatch.setattr(A.QFileDialog, "getSaveFileName", lambda *a, **k: (str(out / "Main.src"), ""))
    real = program.gate_records     # the dome pages kuka_krc4_dat: its first 60 records, for the Studio and the post
    monkeypatch.setattr(program, "gate_records", lambda *a, **k: list(real(*a, **k))[:60] + [Rec("end")])
    before = w.post_box.currentIndex()
    try:
        _plug_in(w, "kuka_krc4_dat")
        asked, posted = _post(w, monkeypatch)
        log = w.log.toPlainText()
        folder = out / "Main_SIMONLY"
        assert "Plug-in post: SIMULATION ONLY" in asked and not posted
        assert sorted(p.name for p in out.iterdir()) == ["Main_SIMONLY"], log[-600:]
        assert sorted(p.name for p in folder.iterdir()) == ["Main_SIMONLY.dat", "Main_SIMONLY.src",
                                                            posts_compat.SIM_FILE]
        shown = w.output.toPlainText()
        assert shown.startswith("; SIMULATION ONLY (folder mode)") and "DEF " not in shown and "DEFDAT" not in shown
        assert "the files carry no mark of their own; they are in the folder" in log
        assert "saved as Main_SIMONLY.src" not in log and "required cell data is not entered" not in log
    finally:
        w.post_box.setCurrentIndex(before)
