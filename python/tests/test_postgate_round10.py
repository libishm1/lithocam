# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Post gate round 10 (audit postgate_round9_audit.md, rechecked on folder mode): wait limits and the cell I/O
dwell, SIMULATION ONLY marks per file name and per program file, links and late files after the move, XML and gzip
payloads, the size-limit channel, the time limit, and plug-in saves of an unknown extension."""
import gzip
import os
import types

import pytest

np = pytest.importorskip("numpy")

from test_posts_compat import _plain_save, _save, fixture, user_posts  # noqa: E402,F401

from lithocam import post, posts_compat  # noqa: E402
from lithocam.post import Rec, RecordNotPosted  # noqa: E402
from lithocam.posts_compat import adapter, registry  # noqa: E402
from lithocam.studio import api, program, progwrite  # noqa: E402


def _sim(recs=None, name="kuka_krc4"):
    return posts_compat.simulation_only(recs or fixture(), name)


# ---------------------------------------------------------------- 1. waits
@pytest.mark.parametrize("rec", [Rec("dwell", {"seconds": 1e306}), Rec("pause", {"seconds": 1e306}),
                                 Rec("dwell", {"seconds": 16384.5}), Rec("pause", {"seconds": 20000})])
def test_a_wait_over_the_limit_refuses(rec):
    """dwell(1e306) and pause(1e306) became Pause(inf ms), WAIT SEC inf, with readback PASS."""
    recs = fixture()
    recs.insert(5, rec)
    # the shared wait rule (post.wait_refusal) names the record kind: "a dwell / a pause of more than 16384 s"
    with pytest.raises(RecordNotPosted, match=r"record 5 \({0}\) waits .* s: a {0} of more than 16384 s is "
                                              r"refused".format(rec.kind)):
        posts_compat.post_program(recs, "kuka_krc4")
    recs[5] = Rec(rec.kind, {"seconds": 16384.0})
    assert "WAIT SEC 16384" in posts_compat.post_program(recs, "kuka_krc4").text()


@pytest.mark.parametrize("v, why", [(True, "has seconds True"), (float("nan"), "has seconds nan"),
                                    (float("inf"), "has seconds inf"), (1e306, "waits 1e\\+306 s"),
                                    (-1.0, "has a cell I/O dwell of -1 s")])
def test_a_cell_io_dwell_goes_through_the_same_check(v, why):
    """The cell I/O dwell of _Driver.ops skipped the check: True was a 1 s wait, inf and 1e306 WAIT SEC inf, nan
    dropped."""
    calls = []
    rec = adapter._Recorder()
    rec.Pause = lambda ms: calls.append(ms)
    drv = adapter._Driver(rec, types.SimpleNamespace(Mat=lambda r: r), registry.get("kuka_krc4"), {}, [])
    drv.at = (7, "spindle")
    with pytest.raises(RecordNotPosted, match=r"record 7 \(spindle\) " + why):
        drv.ops([("dwell", v)])
    drv.ops([("dwell", 1.5), ("dwell", 0)])
    assert calls == [1500.0]


# ---------------------------------------------------------------- 2. SIMULATION ONLY marks
def test_the_marks_are_checked_per_file_name_and_per_program_file():
    """_SIMONLY in a parent folder (dir_SIMONLY/Main.src, Staubli .../start.pgx) and one marked file beside an
    unmarked program passed. The name of every file and the text of every program file (a .urp inside its gzip
    XML) count; Staubli data and project files (.dtx, .pjx, .ltx) need the name only."""
    line = b"; SIMULATION ONLY\n"
    assert adapter.sim_lost({"dir_SIMONLY/Main.src": line}) == "drops the _SIMONLY mark from dir_SIMONLY/Main.src"
    assert adapter.sim_lost({"a_SIMONLY.txt": b"# SIMULATION ONLY\n", "b_SIMONLY.src": b"DEF b()\n"}) == \
        "writes no SIMULATION ONLY comment in b_SIMONLY.src"
    urp = gzip.compress(b"<URProgram><Comment comment='x'/></URProgram>")
    assert adapter.sim_lost({"p_SIMONLY.script": line, "p_SIMONLY.urp": urp}) == \
        "writes no SIMULATION ONLY comment in p_SIMONLY.urp"
    urp = gzip.compress(b"<URProgram><Comment comment='SIMULATION ONLY'/></URProgram>")
    # the marks kept, but no alpha banner: lost too (owner decision 2026-12-07, adapter.sim_lost)
    assert adapter.sim_lost({"p_SIMONLY.script": line, "p_SIMONLY.urp": urp}) == \
        "does not carry the alpha banner whole in p_SIMONLY.script, p_SIMONLY.urp"
    alpha = post.ALPHA_BANNER.encode("utf-8")
    line = b"; SIMULATION ONLY\n; " + alpha + b"\n"
    urp = gzip.compress(b"<URProgram><Comment comment='SIMULATION ONLY'/><Comment comment='" +
                        alpha.replace(b"'", b"&#x27;") + b"'/></URProgram>")
    assert adapter.sim_lost({"p_SIMONLY.script": line, "p_SIMONLY.urp": urp}) == ""
    assert adapter.sim_lost({"p_SIMONLY/p_SIMONLY.dtx": b"<a/>\n", "p_SIMONLY/p_SIMONLY.pgx": line}) == ""


@pytest.mark.parametrize("name", ["staubli_s6", "staubli_val3", "staubli_val3_inlinemove", "staubli_val3_simplified",
                                  "staubli_val3_xmove"])
def test_the_staubli_posts_post_simulation_only_in_folder_mode(name, tmp_path):
    """Their .pgx programs (start.pgx, stop.pgx, ...) carry no _SIMONLY in their names and most no SIMULATION ONLY
    line: folder mode, with the project folders kept below <program>_SIMONLY."""
    recs = [r for r in fixture() if r.kind not in ("io_set", "io_wait")]
    r = posts_compat.post_program(_sim(recs, name), name)
    assert r.sim_folder.startswith("drops the _SIMONLY mark from ") and "start.pgx" in r.sim_folder
    folder = tmp_path / "fixture_SIMONLY"
    if name == "staubli_val3":      # round 11: its read-back reads one start.pgx and its .dtx; stop.pgx and the
        with pytest.raises(program.PostRefused, match=r"the read-back of staubli_val3 does not read "):
            api._write_sim_folder(folder, r, _sim(recs, name), name, None, {})     # rest would go unread: refused
        return
    api._write_sim_folder(folder, r, _sim(recs, name), name, None, {})
    got = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    assert got == sorted(list(r.files) + [posts_compat.SIM_FILE])


def test_post_write_posts_a_plug_in_simulation_only_or_refuses():
    """post.write(fixture, "kuka_krc4") handed out a machine program through a plug-in post."""
    for f in (post.write, post.write_files):
        with pytest.raises(ValueError, match="not yet verified for machine use; SIMULATION ONLY available"):
            f(fixture(), "kuka_krc4")
    assert "SIMULATION ONLY" in post.write(_sim(), "kuka_krc4")


# ---------------------------------------------------------------- 3. TOCTOU after the move
def test_a_link_or_a_late_file_after_the_move_refuses(tmp_path, monkeypatch):
    """A hard link to a staged file passed _same_at_place (a later write through the link changes the program);
    a file added in the staged folder before the move, or after the hashing, passed (M03)."""
    real = os.replace
    outside = tmp_path / "outside"
    outside.mkdir()

    def plant(kind):
        def rep(src, dst):
            b = os.path.basename(str(src))
            if kind == "link" and b.startswith("new"):
                os.link(src, str(outside / "held"))
            if kind == "folder_link" and b == "bundle":
                os.link(os.path.join(str(src), "P1.src"), str(outside / "held"))
            if kind == "extra" and b == "bundle":
                with open(os.path.join(str(src), "P9.src"), "wb") as f:
                    f.write(b"DEF P9()\nEND\n")
            return real(src, dst)
        return rep
    for kind, call, why in (
            ("link", lambda: progwrite.write_files([(tmp_path / "Main.src", "DEF Main()\nEND\n")], "Main"),
             "Main.src is not a single regular file after the move \\(2 links"),
            ("folder_link", lambda: progwrite.write_folder(tmp_path / "Prog", [("P1.src", "DEF P1()\nEND\n")]),
             "P1.src is not a single regular file after the move"),
            ("extra", lambda: progwrite.write_folder(tmp_path / "Prog", [("P1.src", "DEF P1()\nEND\n")]),
             r"holds \['P1.src', 'P9.src'\] after the move")):
        with monkeypatch.context() as mp:
            mp.setattr(os, "replace", plant(kind))
            with pytest.raises(program.PostRefused, match=why):
                call()
        assert not (tmp_path / "Main.src").exists() and not (tmp_path / "Prog").exists()
        for p in outside.iterdir():
            p.unlink()
    real_same = progwrite._same_at_place

    def late(items):
        real_same(items)
        if any("Prog" in str(t) for t, _ in items):
            (tmp_path / "Prog" / "late.src").write_bytes(b"DEF late()\nEND\n")
    monkeypatch.setattr(progwrite, "_same_at_place", late)
    with pytest.raises(program.PostRefused, match=r"holds \['P1.src', 'late.src'\] after the move"):
        progwrite.write_folder(tmp_path / "Prog", [("P1.src", "DEF P1()\nEND\n")])
    assert not (tmp_path / "Prog").exists()


# ---------------------------------------------------------------- 4. file kinds
def test_xml_and_gzip_payloads_are_parsed_and_control_bytes_refuse():
    for name, data, why in (("a.pgx", b"DEF a()\nEND\n", "is not well-formed XML"),
                            ("a.xml", b"", "is empty"),
                            ("a.dtx", b"<a><b></a>\n", "is not well-formed XML"),
                            ("p.urp", gzip.compress(b""), "its gzip payload is empty"),
                            ("p.urp", gzip.compress(b"\x00\x01garbage"), "its gzip payload is not well-formed XML"),
                            ("t.txt", b"J 1\x00\n", "control character 0x00"),
                            ("t.ls", b"J 1\n\x0cJ 2\n", "control character 0x0c"),
                            ("t.pgx", b"<a>\x0b</a>\n", "control character 0x0b")):
        assert why in adapter.check_file(name, data, "t"), name
        assert why in progwrite.byte_check(name, data, "t"), name
    assert adapter.check_file("a.pgx", b"\xef\xbb\xbf<?xml version='1.0'?>\n<a>\tb</a>\n", "t") == ""
    assert adapter.check_file("p.urp", gzip.compress(b"<URProgram/>"), "t") == ""
    assert adapter.file_kind("robot-01-A.005") == "text" and adapter.file_kind("robot-01-A.٠٠٥") is None


# ---------------------------------------------------------------- 5. size limit
def test_the_size_limit_cannot_be_lifted(user_posts):
    """post_kwargs lines_x_prog 1e300 lifted kuka_krc4's 1400; a computed limit in the source was read as none."""
    for bad in (1e300, 10 ** 9, 1401):
        with pytest.raises(ValueError, match=r"lines_x_prog .* exceeds the post's own size limit \(MAX_LINES_X_PROG "
                                             r"= 1400\)"):
            posts_compat.post_program(fixture(), "kuka_krc4", post_kwargs={"lines_x_prog": bad})
    assert posts_compat.post_program(fixture(), "kuka_krc4", post_kwargs={"lines_x_prog": 1000}).page_limit == 1000
    with pytest.raises(ValueError, match=r"post_kwargs axes_type not supported"):
        posts_compat.post_program(fixture(), "kuka_krc4", post_kwargs={"axes_type": ["R"] * 6})
    for name, line in (("sum_limit", "    MAX_LINES_X_PROG = 1000 + 400\n"),
                       ("two_limits", "    MAX_LINES_X_PROG = 1000\n    MAX_LINES_X_PROG = 10\n")):
        (user_posts / (name + ".py")).write_text(_plain_save().replace(
            '    PROG_EXT = "txt"\n', '    PROG_EXT = "txt"\n' + line), encoding="utf-8")
    (user_posts / "init_limit.py").write_text(_plain_save().replace(
        '        self.PROG = ""\n', '        self.PROG = ""\n        self.MAX_LINES_X_PROG = 10 ** 9\n'),
        encoding="utf-8")
    (user_posts / "no_limit.py").write_text(_plain_save(), encoding="utf-8")
    registry.discover(refresh=True)
    for name in ("sum_limit", "two_limits", "init_limit"):
        with pytest.raises(ValueError, match=r"sets its size limit MAX_LINES_X_PROG in a way lithocam cannot read"):
            posts_compat.post_program(fixture(), name)
    with pytest.raises(ValueError, match=r"exceeds the post's own size limit \(none stated\)"):
        posts_compat.post_program(fixture(), "no_limit", post_kwargs={"lines_x_prog": 100})
    assert posts_compat.post_program(fixture(), "no_limit").page_limit is None


# ---------------------------------------------------------------- 6. time limit
@pytest.mark.parametrize("bad", [-1, 0, float("nan"), float("inf"), True, "5"])
def test_the_time_limit_must_be_finite_and_above_zero(bad):
    with pytest.raises(ValueError, match=r"timeout_s .* is not a time limit"):
        posts_compat.post_program(fixture(), "kuka_krc4", timeout_s=bad)
