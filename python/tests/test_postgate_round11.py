# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Post gate round 11 (audit folder_mode_audit.md, rechecked on 7ed58f3): the folder-mode decision on short programs,
the replacement of an older folder (foreign files, junctions, a failed check after the move), the read-back of every
file in the folder, unmarked text through the Session and posts_compat.write, the folder warning, the probe guard."""
import os
import shutil

import pytest

np = pytest.importorskip("numpy")

from test_posts_compat import POST_HEADER, _plain_save, _save, fixture, user_posts  # noqa: E402,F401

from lithocam import posts_compat  # noqa: E402
from lithocam.post import Rec  # noqa: E402
from lithocam.posts_compat import adapter, registry  # noqa: E402
from lithocam.studio import api, program, progwrite  # noqa: E402

SIM = posts_compat.SIM_FILE
CUT = "        with open(folder + '/' + progname[:10] + '.txt', 'w') as f:\n            f.write(self.PROG)\n"


def _posts(user_posts, native=False):
    head = POST_HEADER.replace('"licence": "Apache-2.0",', '"licence": "Apache-2.0", "native": "krl",') \
        if native else POST_HEADER
    (user_posts / "cuts_name.py").write_text(head + _save(CUT)[len(POST_HEADER):], encoding="utf-8")
    # drops the SIMULATION ONLY line as soon as the program has a motion
    (user_posts / "drop_on_motion.py").write_text(_plain_save().replace(
        '        self.PROG += "end\\n"', '        self.PROG += "end\\n"\n'
        '        if "\\nJ " in self.PROG:\n'
        '            self.PROG = self.PROG.replace("SIMULATION ONLY", "simulation run")'), encoding="utf-8")
    registry.discover(refresh=True)


def _sim(recs=None, name="cuts_name"):
    return posts_compat.simulation_only(fixture() if recs is None else recs, name)


def _folder_res(user_posts):
    _posts(user_posts)
    return posts_compat.post_program(_sim(), "cuts_name")


# ---------------------------------------------------------------- 1. decision
def test_a_post_that_drops_the_marks_on_a_one_motion_program_is_refused(user_posts):
    """On a one-motion program the head up to the first motion was the program itself: a post that drops the marks
    on any program with a motion went to folder mode. The motionless head shows it keeps them there: refused."""
    _posts(user_posts)
    one = [Rec("start", {"name": "fixture"}), fixture()[4], Rec("end")]
    with pytest.raises(ValueError, match=r"drop_on_motion keeps the SIMULATION ONLY marks on the head of this "
                                         r"program but writes no SIMULATION ONLY comment"):
        posts_compat.post_program(_sim(one, "drop_on_motion"), "drop_on_motion")
    assert adapter._probes(registry.get("cuts_name"), [], {}) == []
    assert posts_compat.post_program(_sim(one), "cuts_name").sim_folder        # a post that cannot: folder mode
    with pytest.raises(ValueError, match="_sim_probe is internal"):
        posts_compat.post_program(_sim(), "cuts_name", _sim_probe=True)


# ---------------------------------------------------------------- 2. the older folder
def test_only_an_older_folder_of_lithocam_holding_exactly_its_files_is_replaced(user_posts, tmp_path):
    """A folder with a 0-byte SIMULATION_ONLY.txt and the user's notes was replaced (the notes lost)."""
    r = _folder_res(user_posts)
    fake = tmp_path / "fake_SIMONLY"
    fake.mkdir()
    (fake / SIM).write_bytes(b"")
    (fake / "user_notes.txt").write_bytes(b"mine\n")
    with pytest.raises(program.PostRefused, match=r"is not a SIMULATION ONLY folder of lithocam \(its "
                                                  r"SIMULATION_ONLY.txt does not list exactly its files\)"):
        api._write_sim_folder(fake, r, _sim(), "cuts_name", None, {})
    assert sorted(p.name for p in fake.iterdir()) == [SIM, "user_notes.txt"]
    folder = tmp_path / "fixture_SIMONLY"
    api._write_sim_folder(folder, r, _sim(), "cuts_name", "KEY1", {})
    assert "file: fixture_SI.txt\n" in (folder / SIM).read_text()
    (folder / "user_notes.txt").write_bytes(b"mine\n")               # the user adds a file to the older folder
    with pytest.raises(program.PostRefused, match="does not list exactly its files"):
        api._write_sim_folder(folder, r, _sim(), "cuts_name", "KEY2", {})
    assert (folder / "user_notes.txt").exists() and "plan key: KEY1" in (folder / SIM).read_text()
    (folder / "user_notes.txt").unlink()
    api._write_sim_folder(folder, r, _sim(), "cuts_name", "KEY2", {})       # exactly its files: replaced
    assert "plan key: KEY2" in (folder / SIM).read_text()


@pytest.mark.skipif(os.name != "nt", reason="a directory junction is a Windows reparse point")
def test_a_junction_at_the_folder_path_is_refused(user_posts, tmp_path):
    import _winapi
    r = _folder_res(user_posts)
    victim = tmp_path / "victim"
    api._write_sim_folder(tmp_path / "v_SIMONLY", r, _sim(), "cuts_name", "KEY1", {})
    shutil.copytree(tmp_path / "v_SIMONLY", victim)
    junction = tmp_path / "junc_SIMONLY"
    _winapi.CreateJunction(str(victim), str(junction))
    try:
        with pytest.raises(program.PostRefused, match="is a link or a junction"):
            api._write_sim_folder(junction, r, _sim(), "cuts_name", "KEY2", {})
        assert "plan key: KEY1" in (victim / SIM).read_text()
        with pytest.raises(program.PostRefused, match="is a link or a junction"):
            progwrite.write_folder(junction, [("a.txt", "x\n")], keep_suffixes=(".txt",))
    finally:
        os.rmdir(junction)


def test_a_failed_check_after_the_move_keeps_the_older_folder_and_names_a_new_one_it_cannot_remove(
        user_posts, tmp_path, monkeypatch):
    """The post-move check of _write_sim_folder ran after write_folder had removed the older folder; and a removal
    that failed was reported as done. Every check after the move is inside write_folder, before the older folder
    goes; a new folder that cannot be removed is named."""
    r = _folder_res(user_posts)
    folder = tmp_path / "fixture_SIMONLY"
    api._write_sim_folder(folder, r, _sim(), "cuts_name", "KEY1", {})
    real = progwrite._same_at_place

    def fails(items):
        if any(SIM in str(t) for t, _ in items):
            raise program.PostRefused("TEST check after the move")
        return real(items)
    monkeypatch.setattr(progwrite, "_same_at_place", fails)
    with pytest.raises(program.PostRefused, match="TEST check after the move"):
        api._write_sim_folder(folder, r, _sim(), "cuts_name", "KEY2", {})
    assert "plan key: KEY1" in (folder / SIM).read_text()             # the older folder is back
    other = tmp_path / "o_SIMONLY"
    monkeypatch.setattr(progwrite.shutil, "rmtree", lambda *a, **k: None)
    with pytest.raises(program.PostRefused, match=r"the new folder .*o_SIMONLY could not be removed"):
        api._write_sim_folder(other, r, _sim(), "cuts_name", "KEY2", {})


# ---------------------------------------------------------------- 3. read-back of every file
def test_every_file_in_the_folder_is_read_back(user_posts, tmp_path):
    """fanuc_r30ia's read-back reads its main file only: an extra program file, a hidden file, a file of an unknown
    kind and a changed main file went into the folder."""
    _posts(user_posts)
    recs = [r for r in fixture() if r.kind not in ("io_set", "io_wait")]
    r = posts_compat.post_program(_sim(recs, "fanuc_r30ia"), "fanuc_r30ia")
    assert r.sim_folder and r.readback == "PASS"
    folder = tmp_path / "fixture_SIMONLY"
    extra = dict(r.files, **{"rogue_part2.LS": r.files[r.main]})
    with pytest.raises(program.PostRefused, match=r"the read-back of fanuc_r30ia does not read rogue_part2.LS"):
        api._write_sim_folder(folder, type(r)(**dict(r.__dict__, files=extra)), _sim(recs, "fanuc_r30ia"),
                              "fanuc_r30ia", None, {})
    other = posts_compat.post_program(_sim(recs[:5] + [Rec("end")], "fanuc_r30ia"), "fanuc_r30ia")
    changed = type(r)(**dict(r.__dict__, files={r.main: other.files[other.main]}))
    with pytest.raises(program.PostRefused, match="read-back FAIL"):
        api._write_sim_folder(folder, changed, _sim(recs, "fanuc_r30ia"), "fanuc_r30ia", None, {})
    c = posts_compat.post_program(_sim(), "cuts_name")
    for name, why in ((".hidden.txt", r"\.hidden\.txt cannot go into the folder"),
                      ("x.bin", r"x\.bin: the extension '\.bin' is no known kind")):
        bad = type(c)(**dict(c.__dict__, files=dict(c.files, **{name: b"x\n"})))
        with pytest.raises(program.PostRefused, match=why):
            api._write_sim_folder(folder, bad, _sim(), "cuts_name", None, {})
    assert not folder.exists()


# ---------------------------------------------------------------- 4/5. other paths, warnings
def test_unmarked_text_never_goes_out_without_its_folder(user_posts, tmp_path, monkeypatch):
    try:
        from lithocam.studio.core import lc  # noqa: F401
    except ImportError:
        pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE")
    from cable_example import example_cable
    for f in (posts_compat.write, posts_compat.write_files):
        with pytest.raises(ValueError, match="not yet verified for machine use"):
            f(fixture(), "kuka_krc4")
    _posts(user_posts, native=True)
    s = example_cable(api.Session("kr120"))
    H = list(np.degrees(program.HOME["kr120"]))
    # the tool in force before the motions (tool-upright round 9: a motion with no tool record with a TCP before it is
    # refused, fail closed)
    s.program("Main").add("set_tool", tool="W7")
    s.program("Main").add("movej", joints=H)
    s.program("Main").add("movej", joints=[H[0] + 5.0] + H[1:])
    assert not s.simulate("Main", collisions=False).errors
    s.last_post = "before"
    with pytest.raises(api.ApiError, match=r"its program is saved only as a folder <program>_SIMONLY with "
                                           r"SIMULATION_ONLY.txt: pass path="):
        s.post("Main", "cuts_name", allow_no_collisions=True, allow_generated_only=True, simulation_only=True)
    assert s.last_post == "before"
    real = posts_compat.post_program

    def no_note(*a, **k):
        res = real(*a, **k)
        res.warnings = [w for w in res.warnings if not w.startswith("SIMULATION ONLY (folder)")]
        return res
    monkeypatch.setattr(posts_compat, "post_program", no_note)
    out = tmp_path / "out"
    out.mkdir()
    text = s.post("Main", "cuts_name", path=out / "Main.txt", allow_no_collisions=True, allow_generated_only=True,
                  simulation_only=True)
    assert text.startswith("; SIMULATION ONLY (folder mode)") and "start Main" not in text
    assert s.last_post.text == text and s.last_post.warnings[1].startswith("SIMULATION ONLY (folder)")
