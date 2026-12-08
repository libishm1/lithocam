# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Post gate round 9 (audit postgate_round8_audit.md, items deferred until FANUC landed): TOCTOU of the handed-out
bytes and of the post source, the exit code of a plug-in post's process, non-finite and negative waits, the kind of
every plug-in file, a forged size limit, and the SIMULATION ONLY marks of plug-in programs."""
import os
import sys
import tempfile

import pytest

np = pytest.importorskip("numpy")

from test_posts_compat import _plain_save, _save, fixture, user_posts  # noqa: E402,F401

from lithocam import post, posts_compat  # noqa: E402
from lithocam.post import Rec, RecordNotPosted  # noqa: E402
from lithocam.posts_compat import adapter, registry  # noqa: E402
from lithocam.studio import program, progwrite  # noqa: E402


@pytest.fixture
def no_leftover(tmp_path, monkeypatch):
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp))
    yield tmp
    assert list(tmp.iterdir()) == []


def _ok_post(user_posts, name="ok_post", body=None, limit=None):
    src = _plain_save() if body is None else _save(body)
    if limit is not None:
        src = src.replace('    PROG_EXT = "txt"\n', '    PROG_EXT = "txt"\n    MAX_LINES_X_PROG = {}\n'.format(limit))
    (user_posts / (name + ".py")).write_text(src, encoding="utf-8")
    registry.discover(refresh=True)


# ---------------------------------------------------------------- 1. TOCTOU
def test_a_file_changed_between_its_read_back_and_the_move_is_refused(tmp_path, monkeypatch):
    """Round 9, item 1: progwrite read the staged files back, then moved them into place; a change in between was
    handed out. Every file is read again at its place after the move and must hold the bytes that passed."""
    real = os.replace
    old = tmp_path / "Main.src"
    old.write_bytes(b"DEF Main()\nEND\n")

    def tamper(src, dst):
        if os.path.basename(str(src)).startswith("new"):
            with open(src, "ab") as f:
                f.write(b"PTP {A1 180}\n")
        if os.path.basename(str(src)) == "bundle":
            with open(os.path.join(str(src), "P1.src"), "ab") as f:
                f.write(b"PTP {A1 180}\n")
        return real(src, dst)
    monkeypatch.setattr(os, "replace", tamper)
    with pytest.raises(program.PostRefused, match=r"Main.src changed between its read-back and the move"):
        progwrite.write_files([(old, "DEF Main()\nPTP {A1 0}\nEND\n")], "Main")
    assert old.read_bytes() == b"DEF Main()\nEND\n"                     # the older program is back
    folder = tmp_path / "Prog"
    with pytest.raises(program.PostRefused, match=r"P1.src changed between its read-back and the move"):
        progwrite.write_folder(folder, [("P1.src", "DEF P1()\nEND\n")], "Prog")
    assert not folder.exists()
    monkeypatch.setattr(os, "replace", real)
    assert progwrite.write_files([(old, "DEF Main()\nPTP {A1 0}\nEND\n")], "Main")
    assert old.read_bytes() == b"DEF Main()\nPTP {A1 0}\nEND\n"


def test_the_post_s_process_compiles_the_bytes_the_parent_checked(user_posts, no_leftover, monkeypatch):
    """Round 9, item 1 (P8_TOCTOU): the parent reads the post's source once (_source: the pin check of a vendored
    post) and the child compiles those bytes, never the file on disk again."""
    _ok_post(user_posts)
    real = adapter._source

    def parent_bytes(path, vendored, name):
        data = real(path, vendored, name)
        return data.replace(b'"start %s\\n"', b'"start-checked %s\\n"') if not vendored else data
    monkeypatch.setattr(adapter, "_source", parent_bytes)
    r = posts_compat.post_program(fixture(), "ok_post")
    assert r.text().startswith("start-checked fixture")     # the disk file says "start fixture"


# ---------------------------------------------------------------- 2. exit code
def _child(monkeypatch, tail):
    """Run the real post process, then `tail` (Python) in the same process."""
    real = adapter._real_subprocess.Popen

    def popen(cmd, **kw):
        code = ("import os, sys, runpy, time\nroot = sys.argv[1]\nsys.argv = [sys.argv[0], root]\n"
                "runpy.run_module('lithocam.posts_compat.adapter', run_name='__main__')\n" + tail)
        return real([sys.executable, "-B", "-s", "-c", code, cmd[-1]], **kw)
    monkeypatch.setattr(adapter._real_subprocess, "Popen", popen)


@pytest.mark.parametrize("tail, why", [
    ("os._exit(3)\n", r"reported success but its process ended with exit code 3"),
    ("os.remove(os.path.join(root, 'result.json'))\nos._exit(1)\n", r"ended without a result \(exit code 1"),
    ("time.sleep(60)\n", r"did not finish in 20 s and was stopped")])
def test_a_post_process_that_fails_is_refused_though_its_files_look_right(user_posts, no_leftover, monkeypatch, tail,
                                                                         why):
    """Round 9, item 2 (P8_EXITCODE): the post's process writes its files and {"ok": true}, then exits non-zero,
    crashes without its result, or runs past its time limit. Each is a refusal; nothing is handed out."""
    _ok_post(user_posts)
    assert posts_compat.post_program(fixture(), "ok_post").files          # the same post, a clean exit: posts
    _child(monkeypatch, tail)
    # a time limit only for the sleeping process: a busy machine starts a child in more than a few seconds
    limit = {"timeout_s": 20} if "sleep" in tail else {}
    with pytest.raises(posts_compat.PostFailed, match=why):
        posts_compat.post_program(fixture(), "ok_post", **limit)
    with pytest.raises(ValueError, match=why):
        posts_compat.write(posts_compat.simulation_only(fixture(), "ok_post"), "ok_post", **limit)     # round 11


# ---------------------------------------------------------------- 3. waits
@pytest.mark.parametrize("rec, why", [
    # the shared wait rule (post.wait_refusal in the prepare path, 2026-12-06) words the refusal before the adapter's
    # own check runs; the same records refuse
    (Rec("pause", {"seconds": float("nan")}), "waits nan s: a pause needs a finite time"),
    (Rec("pause", {"seconds": float("inf")}), "waits inf s: a pause needs a finite time"),
    (Rec("pause", {"seconds": float("-inf")}), "waits -inf s: a pause needs a finite time"),
    (Rec("pause", {"seconds": True}), "waits True: a pause time is a number of seconds"),
    (Rec("dwell", {"seconds": float("nan")}), "waits nan s: a dwell needs a finite time"),
    (Rec("dwell", {"seconds": float("inf")}), "waits inf s: a dwell needs a finite time"),
    (Rec("dwell", {"seconds": "1.5"}), "waits '1.5': a dwell time is a number of seconds"),
    (Rec("dwell", {"seconds": -1.0}), "waits -1.0 s: a dwell needs a finite time of 0 s or more")])
@pytest.mark.parametrize("name", ["kuka_krc4", "user"])
def test_a_wait_that_is_not_a_finite_number_or_a_negative_dwell_refuses(user_posts, rec, why, name):
    """Round 9, item 3: pause(nan) was written as WAIT SEC nan, dwell(nan) and dwell(-1) were dropped, all with
    readback PASS. The parent refuses the record before any post code runs."""
    if name == "user":
        _ok_post(user_posts)
        name = "ok_post"
    recs = fixture()
    recs.insert(5, rec)
    with pytest.raises(RecordNotPosted, match=r"record 5 \({}\) {}".format(rec.kind, why.replace("(", r"\("))):
        posts_compat.post_program(recs, name)
    with pytest.raises(ValueError):
        post.write(posts_compat.simulation_only(recs, name), name)       # round 10: SIMULATION ONLY only


# ---------------------------------------------------------------- 4. file kinds
def test_every_plug_in_file_is_checked_by_its_kind_and_an_unknown_kind_refuses(user_posts, tmp_path):
    """Round 9, item 4: progwrite.byte_check skipped the files of posts without PROG_EXT (Staubli .pgx, Nachi,
    OTC), the XML byte order mark was allowed in any plug-in file, the gzip .urp was not checked, and a file of an
    unknown extension went out unchecked."""
    bom = b"\xef\xbb\xbf<?xml version='1.0'?>\n<a/>\n"
    assert progwrite.byte_check("a.pgx", bom) == "" and adapter.check_file("a.dtx", bom, "t") == ""
    assert "is not ASCII" in progwrite.byte_check("a.pgx", b"\xef\xbb\xbfDEF a()\n")
    assert "is not ASCII" in progwrite.byte_check("robot-01-A.005", "' café\n".encode("utf-8"))
    assert "is not ASCII" in progwrite.byte_check("Main.ls", b"\xef\xbb\xbf<?xml?>\n")     # no BOM outside XML
    assert "not a readable gzip" in progwrite.byte_check("p.urp", b"\x1f\x8b caf\n")
    import gzip
    assert progwrite.byte_check("p.urp", gzip.compress(b"<URProgram/>")) == ""
    assert "no known kind" in adapter.check_file("x.bin", b"x\n", "t")
    assert "no known kind" in adapter.check_file("x", b"x\n", "t")
    assert progwrite.byte_check("u.dxf", b"\xff") == ""             # not a plug-in's file: not checked, as before
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(program.PostRefused, match=r"x.bin: the extension '.bin' is no known kind"):
        progwrite.write_files([(out / "x_SIMONLY.txt", "J 1\n"), (out / "x.bin", "y\n")], "x", plugin="ok_post")
    assert list(out.iterdir()) == []
    _ok_post(user_posts, "extra_file", "        with open(folder + '/' + progname + '.txt', 'w') as f:\n"
                                       "            f.write(self.PROG)\n"
                                       "        with open(folder + '/' + progname + '.bin', 'w') as f:\n"
                                       "            f.write('PTP 1\\n')\n")
    with pytest.raises(ValueError, match=r"fixture.bin: the extension '.bin' is no known kind of plug-in program"):
        posts_compat.post_program(fixture(), "extra_file")


# ---------------------------------------------------------------- 5. size limit
def _forging(**change):
    real = adapter._isolated

    def run(root, request, timeout, name):
        return dict(real(root, request, timeout, name), **change)
    return run


def test_a_forged_size_limit_refuses(user_posts, no_leftover, monkeypatch):
    """Round 9, item 5: a child reporting no limit ("page_limit": None) where the source states 5000 was accepted;
    a NaN, infinite, negative or bool limit from the post or from the options, and _no_paging from a caller, made the
    size check pass on every program."""
    _ok_post(user_posts, limit=5000)
    _ok_post(user_posts, "no_limit")
    for name, forged in (("ok_post", None), ("ok_post", 4999), ("ok_post", float("nan")), ("no_limit", float("nan")),
                         ("no_limit", True), ("no_limit", -5), ("no_limit", 2.5), ("no_limit", "5000"),
                         ("no_limit", float("inf"))):
        with monkeypatch.context() as mp:
            mp.setattr(adapter, "_isolated", _forging(page_limit=forged))
            with pytest.raises(posts_compat.PostFailed, match="other size limit"):
                posts_compat.post_program(fixture(), name)
    for bad in (float("nan"), float("inf"), -1, 0, True, 2.5, "100"):
        with pytest.raises(ValueError, match=r"post_kwargs lines_x_prog .* is not a size limit"):
            posts_compat.post_program(fixture(), "no_limit", post_kwargs={"lines_x_prog": bad})
    with pytest.raises(ValueError, match="_no_paging is internal"):
        posts_compat.post_program(fixture(), "ok_post", _no_paging=True)
    assert posts_compat.post_program(fixture(), "ok_post").page_limit == 5000
    assert posts_compat.post_program(fixture(), "no_limit").page_limit is None


# ---------------------------------------------------------------- 6. SIMULATION ONLY
def _sim(recs=None, name="x"):
    return posts_compat.simulation_only(recs or fixture(), name)


def test_a_simulation_only_program_keeps_its_marks_or_is_refused(user_posts, no_leftover):
    """Round 9, item 6: a plug-in post could cut the _SIMONLY mark from the program name (fanuc_r30ia wrote
    fixture_SI.LS), write a second file without it, or drop the SIMULATION ONLY comment; the program then passed as a
    machine program. Owner decision 2026-12-06: such a post is in folder mode (sim_folder names how the marks are
    lost, its text is never handed out alone: write refuses; test_postgate_round9_folder); a post that keeps the marks
    posts with the warning first."""
    _ok_post(user_posts)
    r = posts_compat.post_program(_sim(name="ok_post"), "ok_post")
    assert r.main == "fixture_SIMONLY.txt" and "SIMULATION ONLY" in r.text()
    assert r.warnings[0] == posts_compat.sim_warning("ok_post")
    # records named _SIMONLY without the comment get it: the mark cannot be left out by the caller
    r = posts_compat.post_program([Rec("start", {"name": "fixture_SIMONLY"})] + fixture()[1:], "ok_post")
    assert "# " + posts_compat.sim_warning("ok_post") in r.text()
    _ok_post(user_posts, "cuts_name", "        with open(folder + '/' + progname[:10] + '.txt', 'w') as f:\n"
                                      "            f.write(self.PROG)\n")
    _ok_post(user_posts, "two_files", "        for n in (progname, 'Main'):\n"
                                      "            with open(folder + '/' + n + '.txt', 'w') as f:\n"
                                      "                f.write(self.PROG)\n")
    (user_posts / "no_comment.py").write_text(_plain_save().replace(
        'self.PROG += "# " + message + "\\n"', 'pass'), encoding="utf-8")
    registry.discover(refresh=True)
    assert r.sim_folder == ""
    for name, why in (("cuts_name", "drops the _SIMONLY mark from fixture_SI.txt"),
                      ("two_files", "drops the _SIMONLY mark from Main.txt"),
                      ("no_comment", "writes no SIMULATION ONLY comment in fixture_SIMONLY.txt"),
                      ("fanuc_r30ia", "drops the _SIMONLY mark from fixture_SI.LS")):
        r = posts_compat.post_program(_sim(name=name), name)
        assert r.sim_folder == why and r.warnings[1] == posts_compat.sim_folder_note(name, why)
        with pytest.raises(ValueError, match=r"not posted \({}, SIMULATION ONLY\): the post {}; its program is "
                                             r"handed out only as a folder".format(name, why)):
            posts_compat.write(_sim(name=name), name)
        if name != "fanuc_r30ia":
            assert not posts_compat.post_program(fixture(), name).sim_folder   # no SIMULATION ONLY: no folder
