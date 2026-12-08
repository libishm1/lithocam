# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Folder mode for SIMULATION ONLY plug-in programs (owner decision 2026-12-06): a post that cannot keep the
_SIMONLY mark in its files (it cuts or replaces the program name, or writes no comment) posts SIMULATION ONLY into a
fresh folder <program>_SIMONLY with SIMULATION_ONLY.txt; a post that can keep the marks never uses the folder."""
import pytest

np = pytest.importorskip("numpy")

from test_posts_compat import POST_HEADER, _plain_save, _save, fixture, user_posts  # noqa: E402,F401

from lithocam import __version__, posts_compat  # noqa: E402
from lithocam.post import Rec  # noqa: E402
from lithocam.posts_compat import registry  # noqa: E402
from lithocam.studio import api, program  # noqa: E402

SIM = posts_compat.SIM_FILE
CUT = "        with open(folder + '/' + progname[:10] + '.txt', 'w') as f:\n            f.write(self.PROG)\n"


def _posts(user_posts, native=False):
    head = POST_HEADER.replace('"licence": "Apache-2.0",', '"licence": "Apache-2.0", "native": "krl",') \
        if native else POST_HEADER
    (user_posts / "cuts_name.py").write_text(head + _save(CUT)[len(POST_HEADER):], encoding="utf-8")
    (user_posts / "ok_post.py").write_text(head + _plain_save()[len(POST_HEADER):], encoding="utf-8")
    registry.discover(refresh=True)


def _sim(name="cuts_name"):
    return posts_compat.simulation_only(fixture(), name)


@pytest.mark.parametrize("name", registry.names())
def test_folder_mode_is_decided_from_each_vendored_post_s_output(name):
    """Every vendored post, SIMULATION ONLY: folder mode exactly for the posts whose files lose a mark (decided by
    the adapter from the output, not from a list; the list here is the table of the result)."""
    from lithocam.posts_compat.adapter import COMMENTLESS_POSTS
    from test_posts_compat import SIM_MARK_LOST, XML_BAD, opts
    recs = [r for r in fixture() if r.kind not in ("io_set", "io_wait")]       # aubo has no setDO
    if name in COMMENTLESS_POSTS:    # wiresaw fixes 10-11: a commentless post cannot carry payload/safety lines
        with pytest.raises(ValueError, match="writes no comments"):
            posts_compat.post_program(posts_compat.simulation_only(recs, name), name, **opts(name))
        return
    if name in XML_BAD:         # round 10: malformed XML is refused, SIMULATION ONLY or not
        with pytest.raises(ValueError, match="is not well-formed XML"):
            posts_compat.post_program(posts_compat.simulation_only(recs, name), name, **opts(name))
        return
    r = posts_compat.post_program(posts_compat.simulation_only(recs, name), name, **opts(name))
    assert bool(r.sim_folder) == (name in SIM_MARK_LOST), r.sim_folder
    if not r.sim_folder:
        assert all("_SIMONLY" in p.upper() for p in r.files)


def test_a_post_that_cannot_keep_the_marks_posts_into_a_marked_folder(user_posts, tmp_path):
    _posts(user_posts)
    r = posts_compat.post_program(_sim(), "cuts_name")
    assert r.sim_folder == "drops the _SIMONLY mark from fixture_SI.txt"
    assert r.warnings[:2] == [posts_compat.sim_warning("cuts_name"),
                              posts_compat.sim_folder_note("cuts_name", r.sim_folder)]
    assert "carry no SIMULATION ONLY mark of their own" in r.warnings[1]
    with pytest.raises(ValueError, match=r"handed out only as a folder <program>_SIMONLY"):
        posts_compat.write(_sim(), "cuts_name")
    folder = tmp_path / "fixture_SIMONLY"
    paths = api._write_sim_folder(folder, r, _sim(), "cuts_name", "KEY1", {}, "fixture")
    assert sorted(p.name for p in folder.iterdir()) == [SIM, "fixture_SI.txt"] and len(paths) == 2
    text = (folder / SIM).read_text()
    assert text.startswith("SIMULATION ONLY. Not verified for machine use. Do not load on a controller.\n")
    assert "plan key: KEY1\n" in text and "lithocam version: {}\n".format(__version__) in text and \
        "post: cuts_name\n" in text
    assert (folder / "fixture_SI.txt").read_bytes() == r.files["fixture_SI.txt"]
    # an older SIMULATION ONLY folder of lithocam is replaced, all or none
    api._write_sim_folder(folder, r, _sim(), "cuts_name", "KEY2", {}, "fixture")
    assert "plan key: KEY2\n" in (folder / SIM).read_text()


def test_folder_mode_refuses_a_wrong_folder_a_marked_post_and_a_tampered_post(user_posts, tmp_path):
    """Planted-fault targets: a folder without _SIMONLY (new or existing), an existing _SIMONLY folder that is not
    lithocam's, a post that keeps the marks in folder mode, a post that keeps the marks on the program's head but
    drops them on the whole program."""
    _posts(user_posts)
    r = posts_compat.post_program(_sim(), "cuts_name")
    for name in ("fixture", "Main"):
        with pytest.raises(program.PostRefused, match=r"must be named <program>_SIMONLY"):
            api._write_sim_folder(tmp_path / name, r, _sim(), "cuts_name", None, {})
    machine = tmp_path / "Main"
    machine.mkdir()
    (machine / "Main.txt").write_bytes(b"J 1\n")
    with pytest.raises(program.PostRefused, match=r"must be named <program>_SIMONLY"):
        api._write_sim_folder(machine, r, _sim(), "cuts_name", None, {})
    users = tmp_path / "fixture_SIMONLY"
    users.mkdir()
    (users / "notes.txt").write_bytes(b"mine\n")
    with pytest.raises(program.PostRefused, match=r"exists and is not a SIMULATION ONLY folder of lithocam"):
        api._write_sim_folder(users, r, _sim(), "cuts_name", None, {})
    assert sorted(p.name for p in users.iterdir()) == ["notes.txt"] and (machine / "Main.txt").read_bytes() == b"J 1\n"
    marked = posts_compat.post_program(_sim("ok_post"), "ok_post")
    assert marked.sim_folder == ""
    forced = posts_compat.post_program(_sim("ok_post"), "ok_post")
    forced.sim_folder = "forced"
    for res in (marked, forced):
        with pytest.raises(program.PostRefused, match=r"keeps the SIMULATION ONLY marks in its files; folder mode is "
                                                      r"only for posts that cannot"):
            api._write_sim_folder(tmp_path / "x_SIMONLY", res, _sim("ok_post"), "ok_post", None, {})
    assert not (tmp_path / "x_SIMONLY").exists()
    (user_posts / "strips_late.py").write_text(_plain_save().replace(
        '        self.PROG += "end\\n"', '        self.PROG += "end\\n"\n'
        '        if self.PROG.count("\\nL ") > 1:\n'
        '            self.PROG = self.PROG.replace("SIMULATION ONLY", "simulation run")'), encoding="utf-8")
    registry.discover(refresh=True)
    with pytest.raises(ValueError, match=r"strips_late keeps the SIMULATION ONLY marks on the head of this program "
                                         r"but writes no SIMULATION ONLY comment"):
        posts_compat.post_program(_sim("strips_late"), "strips_late")


def test_the_folder_is_read_back_and_checked_after_the_move(user_posts, tmp_path, monkeypatch):
    """Every file in the staged folder is read back (bytes, kind); a missing or changed warning file and a changed
    program file refuse, and nothing is left."""
    import os
    _posts(user_posts)
    r = posts_compat.post_program(_sim(), "cuts_name")
    real = os.replace

    def tamper(what):
        def rep(src, dst):
            if os.path.basename(str(src)) == "bundle":
                if what == "warning":
                    os.remove(os.path.join(str(src), SIM))
                    with open(os.path.join(os.path.dirname(str(dst)), SIM), "wb") as f:   # beside the folder
                        f.write(b"SIMULATION ONLY.\n")
                else:
                    with open(os.path.join(str(src), "fixture_SI.txt"), "ab") as f:
                        f.write(b"J 9\n")
            return real(src, dst)
        return rep
    for what, why in (("warning", "changed between its read-back and the move|holds|missing after the move"),
                      ("program", "fixture_SI.txt changed between its read-back and the move")):
        with monkeypatch.context() as mp:
            mp.setattr(os, "replace", tamper(what))
            with pytest.raises(program.PostRefused, match=why):
                api._write_sim_folder(tmp_path / "fixture_SIMONLY", r, _sim(), "cuts_name", None, {})
        assert not (tmp_path / "fixture_SIMONLY").exists()
        (tmp_path / SIM).unlink(missing_ok=True)


def test_the_session_saves_a_folder_mode_program_and_warns(user_posts, tmp_path):
    try:
        from lithocam.studio.core import lc  # noqa: F401
    except ImportError:
        pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE")
    from cable_example import example_cable
    _posts(user_posts, native=True)
    s = example_cable(api.Session("kr120"))
    H = list(np.degrees(program.HOME["kr120"]))
    # mount the tool before the first motion (tool-upright round 9: no tool record with a TCP refuses a motion)
    s.program("Main").add("set_tool", tool="W7")
    s.program("Main").add("movej", joints=H)
    s.program("Main").add("movej", joints=[H[0] + 5.0] + H[1:])
    assert not s.simulate("Main", collisions=False).errors
    out = tmp_path / "out"
    out.mkdir()
    s.post("Main", "cuts_name", path=out / "Main.txt", allow_no_collisions=True, allow_generated_only=True,
           simulation_only=True)
    folder = out / "Main_SIMONLY"
    assert sorted(p.name for p in out.iterdir()) == ["Main_SIMONLY"]
    assert sorted(p.name for p in folder.iterdir()) == ["Main_SIMON.txt", SIM]
    assert s.last_post.sim_folder and s.last_post.path == str(folder)
    assert s.last_post.warnings[0] == posts_compat.sim_warning("cuts_name")
    assert "carry no SIMULATION ONLY mark of their own" in s.last_post.warnings[1]
    assert "post: cuts_name\n" in (folder / SIM).read_text()
    # a post that keeps the marks: files named _SIMONLY, no folder
    s.post("Main", "ok_post", path=out / "Main.txt", allow_no_collisions=True, allow_generated_only=True,
           simulation_only=True)
    assert (out / "Main_SIMONLY.txt").exists() and not s.last_post.sim_folder
    assert s.last_post.warnings[0] == posts_compat.sim_warning("ok_post")
