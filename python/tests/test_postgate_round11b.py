# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Post gate round 11, second audit (postgate_round10_audit.md on 7ed58f3): marks of data-only outputs and of a
renamed main file, empty folders and links after the move, DEL bytes, huge numbers, a path out of the folder in file
mode, the size limit set past the source reader, cpr's partly malformed XML, and the planted faults P19 to P24."""
import os
import re

import pytest

np = pytest.importorskip("numpy")

from test_posts_compat import _plain_save, fixture, user_posts  # noqa: E402,F401

from lithocam import posts_compat  # noqa: E402
from lithocam.post import Rec, RecordNotPosted  # noqa: E402
from lithocam.posts_compat import adapter, registry  # noqa: E402
from lithocam.studio import api, program, progwrite  # noqa: E402

LINE = b"; SIMULATION ONLY\n"


def test_marks_need_a_program_file_and_no_name_clash():
    """sim_lost({"p_SIMONLY.dtx": ...}) was "" with no SIMULATION ONLY line anywhere; _sim_marks let the renamed
    main file replace a secondary file of the same name."""
    assert adapter.sim_lost({"p_SIMONLY.dtx": b"<a/>\n"}) == "writes no program file with a SIMULATION ONLY line"
    r = posts_compat.PostResult("x", {"a_SIMONLY.src": b"DEF a()\nEND\n", "b_SIMONLY.src": LINE}, "a_SIMONLY.src")
    assert api._sim_marks("b_SIMONLY.src", r) == "the main file b_SIMONLY.src has the name of another file of the post"


def test_a_folder_added_after_the_hashing_refuses(tmp_path, monkeypatch):
    """An empty folder planted after _same_at_place was not listed (_listing listed files only)."""
    real = progwrite._same_at_place

    def plant(items):
        real(items)
        os.mkdir(str(tmp_path / "Prog" / "rogue_empty_dir"))
    monkeypatch.setattr(progwrite, "_same_at_place", plant)
    with pytest.raises(program.PostRefused, match=r"holds .*rogue_empty_dir/.* after the move"):
        progwrite.write_folder(tmp_path / "Prog", [("P1.src", "DEF P1()\nEND\n")])
    assert not (tmp_path / "Prog").exists()


@pytest.mark.skipif(os.name != "nt", reason="a directory junction is a Windows reparse point")
def test_links_in_and_at_the_folder_refuse(tmp_path, monkeypatch):
    """P19-P21 (with directory junctions: this user cannot make symbolic links): a junction at a target after the
    move, one inside the staged folder, one inside an older folder in subfolder mode."""
    import _winapi
    real = os.replace
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    def junction_at_target(src, dst):
        out = real(src, dst)
        if os.path.basename(str(dst)) == "Main.src":
            os.remove(str(dst))
            _winapi.CreateJunction(str(elsewhere), str(dst))
        return out
    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", junction_at_target)
        with pytest.raises(program.PostRefused, match=r"Main.src is not a single regular file after the move"):
            progwrite.write_files([(tmp_path / "Main.src", "DEF Main()\nEND\n")], "Main")
    assert not (tmp_path / "Main.src").exists()

    def junction_in_bundle(src, dst):
        if os.path.basename(str(src)) == "bundle":
            _winapi.CreateJunction(str(elsewhere), os.path.join(str(src), "P9"))
        return real(src, dst)
    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", junction_in_bundle)
        with pytest.raises(program.PostRefused, match=r"P9 \(not a regular file\)"):
            progwrite.write_folder(tmp_path / "Prog", [("P1.src", "DEF P1()\nEND\n")])
    assert not (tmp_path / "Prog").exists() and elsewhere.is_dir()
    old = tmp_path / "Old"
    (old / "sub").mkdir(parents=True)
    (old / "sub" / "P1.src").write_bytes(b"DEF P1()\nEND\n")
    _winapi.CreateJunction(str(elsewhere), str(old / "J"))
    try:
        with pytest.raises(program.PostRefused, match=r"holds other files \(J\)"):
            progwrite.write_folder(old, [("sub/P1.src", "DEF P1()\nEND\n")], keep_suffixes=(".src",), subdirs=True)
    finally:
        os.rmdir(str(old / "J"))
    assert (old / "sub" / "P1.src").exists()


def test_paths_out_of_the_folder_refuse(tmp_path):
    """P22, P23 and file mode: a drive path in write_folder, a parent path in folder mode (with the folder writer's
    own message), and "../escaped_SIMONLY.src" in a file-mode result (api._plugin_entries wrote it outside)."""
    with pytest.raises(program.PostRefused, match=r"'C:/evil.src' is not a plain file name"):
        progwrite.write_folder(tmp_path / "Prog", [("C:/evil.src", "x\n")], subdirs=True)
    for bad in ("../x.txt", "a\\x.txt", "/abs.txt", "C:/x.txt"):
        res = posts_compat.PostResult("cuts_name", {"fixture_SI.txt": b"start\n", bad: b"x\n"}, "fixture_SI.txt",
                                      sim_folder="drops the _SIMONLY mark from fixture_SI.txt")
        with pytest.raises(program.PostRefused, match=re.escape(bad) + " cannot go into the folder"):
            api._write_sim_folder(tmp_path / "f_SIMONLY", res, [Rec("start", {"name": "f_SIMONLY"})], "kuka_krc4",
                                  None, {})
    res = posts_compat.PostResult("kuka_krc4", {"Main_SIMONLY.src": LINE, "../escaped_SIMONLY.src": LINE},
                                  "Main_SIMONLY.src")
    with pytest.raises(program.PostRefused, match=r"\.\./escaped_SIMONLY\.src is not a file inside the program's "
                                                  r"folder"):
        api._plugin_entries(tmp_path / "out" / "Main_SIMONLY.src", res)
    assert not (tmp_path / "escaped_SIMONLY.src").exists()


def test_del_bytes_and_huge_numbers_refuse():
    for name in ("t.txt", "t.pgx"):
        assert "control character 0x7f" in adapter.check_file(name, b"<a>J\x7f</a>\n" if name.endswith("x") else
                                                               b"J 1\x7f\n", "t")
    recs = fixture()
    recs.insert(5, Rec("dwell", {"seconds": 10 ** 400}))
    # the shared wait rule (post.wait_refusal) refuses it first, in its own words
    with pytest.raises(RecordNotPosted, match=r"record 5 \(dwell\) waits 1000.*: a dwell time this large is not a "
                                              r"number of seconds"):
        posts_compat.post_program(recs, "kuka_krc4")
    for kw, why in (({"timeout_s": 10 ** 400}, "timeout_s .* is not a time limit"),
                    ({"post_kwargs": {"lines_x_prog": 10 ** 400}}, "is not a size limit")):
        with pytest.raises(ValueError, match=why):
            posts_compat.post_program(fixture(), "kuka_krc4", **kw)


BYPASSES = {   # round-10 audit: each set the post's size limit past the source reader (page_limit 1e9)
    "tuple_target": "        self.MAX_LINES_X_PROG, _ = 10 ** 9, 0\n",
    "setattr": "        setattr(self, 'MAX_LINES_X_PROG', 10 ** 9)\n",
    "dict_key": "        self.__dict__['MAX_LINES_X_PROG'] = 10 ** 9\n",
    "loose_channel": "        big = 10 ** 9\n        if True or 'lines_x_prog':\n            self.MAX_LINES_X_PROG = big\n"}


@pytest.mark.parametrize("name", sorted(BYPASSES) + ["none_literal", "zero_literal", "negative_literal"])
def test_a_size_limit_set_past_the_source_reader_refuses(user_posts, name):
    """Four bypasses of _source_limit, and P24: a bad class literal (None, 0, -5)."""
    src = _plain_save().replace('    PROG_EXT = "txt"\n', '    PROG_EXT = "txt"\n    MAX_LINES_X_PROG = 1000\n')
    if name in BYPASSES:
        src = src.replace('        self.PROG = ""\n', '        self.PROG = ""\n' + BYPASSES[name])
    else:
        lit = {"none_literal": "None", "zero_literal": "0", "negative_literal": "-5"}[name]
        src = src.replace("    MAX_LINES_X_PROG = 1000\n", "    MAX_LINES_X_PROG = {}\n".format(lit))
    (user_posts / (name + ".py")).write_text(src, encoding="utf-8")
    registry.discover(refresh=True)
    with pytest.raises(ValueError, match=r"sets its size limit MAX_LINES_X_PROG in a way lithocam cannot read"):
        posts_compat.post_program(fixture(), name)


def test_a_child_cannot_report_a_limit_the_source_does_not_state(user_posts, monkeypatch):
    """A post whose source states no limit: a reported limit was used (any way of setting one past the reader would
    pass); now any report but none refuses."""
    (user_posts / "no_limit.py").write_text(_plain_save(), encoding="utf-8")
    registry.discover(refresh=True)
    real = adapter._isolated
    monkeypatch.setattr(adapter, "_isolated", lambda *a: dict(real(*a), page_limit=10 ** 9))
    with pytest.raises(posts_compat.PostFailed, match="other size limit"):
        posts_compat.post_program(fixture(), "no_limit")


def test_cpr_is_refused_where_its_xml_is_malformed():
    """cpr writes b"0.000" without '=' in its linear moves only: a program with a linear move is refused (malformed
    XML), a joint-only program posts (well-formed). The release notes say so."""
    recs = [r for r in fixture() if r.kind not in ("io_set", "io_wait")]
    with pytest.raises(ValueError, match="is not well-formed XML"):
        posts_compat.post_program(recs, "cpr")
    joint_only = [r for r in recs if r.kind != "movel"]
    assert posts_compat.post_program(joint_only, "cpr").files
