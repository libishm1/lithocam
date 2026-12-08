# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Paged posts as a program bundle (plan 2026-12-05): one folder with the wrapper and every page, written all or
none and read back whole. Planted faults (missing page, swapped order, edited page, wrong count, partial write, ...)
each refuse and leave no folder; a 5000-move program round-trips on KRL and RAPID."""
import os
import re

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import __version__, post  # noqa: E402
from lithocam.studio import api, dryrun, pagebundle, program, progwrite  # noqa: E402

ROBOT = {"krl": "kr120", "rapid": "irb6700"}
KEY = "f" * 40


def _session(dialect, max_lines=None):
    s = api.Session(ROBOT[dialect])
    if dialect == "krl":
        s.set_generation("KR C4")
    if max_lines:
        s.set_controller(max_lines=max_lines, source="Shop limit sheet rev B, page 2",
                         allow_change_limits=True)
    return s


def _posted(dialect, n, max_lines=None):
    s = _session(dialect, max_lines)
    recs = dryrun.records(s.station, s.robot, n)
    done = program.write_checked(s.station, s.robot, recs, dialect, production=False, bundle_header=True)
    return s, recs, done


def _left(base):
    """Everything in `base`: a refusal leaves no program folder and no writer folder."""
    return sorted(p.name for p in base.iterdir())


def _post(s, recs, done, dialect, folder, plant=None):
    return pagebundle.post_bundle(s.station, s.robot, recs, done, dialect, folder, KEY, _plant=plant)


# ---------------------------------------------------------------- 5000-move round trips
@pytest.mark.parametrize("dialect", ["krl", "rapid"])
def test_a_5000_move_program_round_trips_as_a_bundle(tmp_path, dialect):
    s = _session(dialect)
    recs = dryrun.records(s.station, s.robot, 5000)
    done = program.write_checked(s.station, s.robot, recs, dialect, bundle_header=True)
    assert len(done.files) >= 3                      # 1400 lines (KR C4) and 5000 lines (IRC5): at least 2 pages
    folder = tmp_path / "Main"
    b = _post(s, recs, done, dialect, folder)
    ext = post.EXTENSIONS[dialect]
    names = [post.program_name(t, dialect) for t in done.files]
    assert _left(tmp_path) == ["Main"]
    assert sorted(p.name for p in folder.iterdir()) == sorted(n + ext for n in names)
    assert b.message() == "Posted: {} pages + wrapper in {}".format(len(done.files) - 1, folder)
    assert [p.name for p in b.pages] == names[1:]
    assert "joint targets: PASS ({} motions)".format(5002) in b.readback
    assert any(r.startswith("Cartesian targets: PASS (2500") for r in b.readback)
    c = pagebundle.COMMENT[dialect]
    wrap = (folder / (names[0] + ext)).read_text(encoding="ascii")
    assert "{} LITHOCAM BUNDLE v1 pages={} plan={} inputs={} lithocam={}".format(
        c, len(names) - 1, KEY, pagebundle.inputs_digest(recs), __version__) in wrap
    assert "source=posts_compat/vendor/" in wrap and "MAX_LINES_X_PROG" in wrap
    lim = b.max_lines
    for k, (nm, p) in enumerate(zip(names[1:], b.pages), start=1):
        data = (folder / (nm + ext)).read_bytes()
        assert data.count(b"\n") <= lim
        assert "{} LITHOCAM PAGE {}/{} {} sha256={}".format(c, k, len(names) - 1, nm, p.sha256) in wrap
        assert p.sha256 == pagebundle.page_sha(data, dialect)
    # every file read back from disk again, independently: the joined pages give the plan's joints in order
    found = {p.name: p.read_bytes() for p in folder.iterdir()}
    joined = found[names[0] + ext].decode() + "".join(found[n + ext].decode() for n in names[1:])
    back = np.asarray(post.joint_targets(joined, dialect))
    want = np.asarray([r.data["q"] for r in recs if r.kind in ("movej", "movel")])
    assert back.shape == want.shape and float(np.max(np.abs(back - want))) <= 1e-5
    assert "| 1 {} |".format(names[1]) in b.sheet() and b.pages[0].sha256 in b.sheet()


# ---------------------------------------------------------------- planted faults: each refuses, no folder left
def _drop(k):
    return lambda e: e[:k] + e[k + 1:]


def _swap_calls(dialect):
    def f(e):
        name, text = e[0]
        p1, p2 = pagebundle.entry(e[1][1], dialect), pagebundle.entry(e[2][1], dialect)   # the called routines
        call = (lambda n: "  {}()".format(n)) if dialect == "krl" else (lambda n: "    {};".format(n))
        assert call(p1) in text and call(p2) in text
        text = text.replace(call(p1), "@@").replace(call(p2), call(p1)).replace("@@", call(p2))
        return [(name, text)] + e[1:]
    return f


def _swap_consistently(dialect):
    """The pages swapped in the calls and in the header (hashes kept with their pages): only the motion order
    differs from the plan."""
    c = pagebundle.COMMENT[dialect]

    def f(e):
        e = _swap_calls(dialect)(e)
        name, text = e[0]
        lines = text.split("\n")
        at = [k for k, ln in enumerate(lines) if ln.startswith(c + " LITHOCAM PAGE ")]
        a, b = lines[at[0]].split(" "), lines[at[1]].split(" ")    # ; LITHOCAM PAGE k/N name sha256=...
        lines[at[0]] = " ".join(a[:4] + b[4:])
        lines[at[1]] = " ".join(b[:4] + a[4:])
        out = [(name, "\n".join(lines))]
        for n2, t in e[1:]:          # each page's own PAGE line follows its new place
            mine = [ln for ln in lines if ln.startswith(c + " LITHOCAM PAGE ") and
                    ln.split(" ")[4] == post.program_name(t, dialect)][0]
            tl = [mine if ln.startswith(c + " LITHOCAM PAGE ") else ln for ln in t.split("\n")]
            out.append((n2, "\n".join(tl)))
        return out
    return f


def _edit_page(k, rehash=False, dialect="krl"):
    def f(e):
        name, text = e[k]
        lines = text.split("\n")     # the first motion of the page: its first number moved by 0.1 or more
        j = next(i for i, ln in enumerate(lines) if re.match(r"\s+(PTP|LIN|MoveAbsJ|MoveL) ", ln))
        d = re.search(r"-?\d+\.(\d)", lines[j]).start(1)
        lines[j] = lines[j][:d] + ("5" if lines[j][d] != "5" else "6") + lines[j][d + 1:]
        new = "\n".join(lines)
        out = list(e)
        out[k] = (name, new)
        if rehash:                   # the edit hidden: the page hash written anew in the page and the wrapper
            old_sha = re.search(r"sha256=([0-9a-f]{64})", text).group(1)
            new_sha = pagebundle.page_sha(new.encode("ascii"), dialect)
            out[k] = (name, new.replace(old_sha, new_sha))
            out[0] = (out[0][0], out[0][1].replace(old_sha, new_sha))
        return out
    return f


def _count(n_add, everywhere=False):
    def f(e):
        def fix(t):
            return re.sub(r"pages=(\d+)", lambda m: "pages={}".format(int(m.group(1)) + n_add), t)
        return [(nm, fix(t)) if (k == 0 or everywhere) else (nm, t) for k, (nm, t) in enumerate(e)]
    return f


def _extra(dialect):
    def f(e):
        ext = post.EXTENSIONS[dialect]
        return e + [("Stray" + ext, e[1][1])]
    return f


# ---------------------------------------------------------------- round 2 plants (handoffs/paged_posts_audit.md)
def _rehash(e, k, dialect):
    """The page hash of page k written anew in the page and the wrapper (an edit hidden from the hash check)."""
    name, text = e[k]
    old = re.search(r"sha256=([0-9a-f]{64})", text).group(1)
    new = pagebundle.page_sha(text.encode("ascii"), dialect)
    e[k] = (name, text.replace(old, new))
    e[0] = (e[0][0], e[0][1].replace(old, new))
    return e


def _call(dialect, n):
    return "  {}()".format(n) if dialect == "krl" else "    {};".format(n)


def _before_end(text, dialect, lines):
    end = "\nEND\n" if dialect == "krl" else "\n  ENDPROC\n"
    i = text.rindex(end)
    return text[:i] + "".join("\n" + ln for ln in lines) + text[i:]


def _add(k, lines_of, rehash=True):
    """Lines added before the end of page k (lines_of(entries) gives them), the page hash rewritten."""
    def f(e):
        e = list(e)
        k2 = k % len(e)
        e[k2] = (e[k2][0], _before_end(e[k2][1], f.dialect, lines_of(e)))
        return _rehash(e, k2, f.dialect) if rehash else e
    return f


def _wrap(fn):
    def f(e):
        e = list(e)
        e[0] = (e[0][0], fn(e))
        return e
    return f


def _sub_all(pat, rep, where="all"):
    def f(e):
        return [(n, re.sub(pat, rep, t) if (where == "all" or (where == "pages" and k > 0) or
                                           (where == "wrapper" and k == 0)) else t) for k, (n, t) in enumerate(e)]
    return f


def _plants2(dialect):
    c = pagebundle.COMMENT[dialect]
    first = lambda e: pagebundle.entry(e[1][1], dialect)            # noqa: E731
    out = {}

    def add(name, plant, why):
        plant.dialect = dialect                        # _add's plants read their dialect from here
        out[name] = (plant, why)
    add("last page calls the first", _add(-1, lambda e: [_call(dialect, first(e))]), "a page, the wrapper")
    add("a page calls the wrapper", _add(-1, lambda e: [_call(dialect, pagebundle.entry(e[0][1], dialect))]),
        "a page, the wrapper")
    # PP-03: every call of every page is the writer's; an unknown one refuses (hash rewritten)
    add("unknown call in a page", _add(-1, lambda e: [_call(dialect, "RogueSub")]), "calls are not the writer's")
    add("page calls a page in other letter case", _add(-1, lambda e: [_call(dialect, first(e).upper())]),
        "a page, the wrapper")
    if dialect == "rapid":
        add("an I/O instruction added to a page", _add(-1, lambda e: ["    SetDO DO_9, 1;"]),
            "calls are not the writer's")
    else:
        add("a BAS call added to a page", _add(-1, lambda e: ["  BAS(#VEL_PTP, 100)"]), "calls are not the writer's")
    # every statement accounted for (2026-12-06): non-motion statements the writer did not emit refuse
    acc = "not the writer's statement|not emitted by the writer|lacks the writer's statement"
    extra = {"krl": ["  $OUT[9]=TRUE", "  WAIT FOR $IN[3]==TRUE", "  $VEL.CP=2.0", "  ; a comment not emitted"],
             "rapid": ["    ! a comment not emitted", "    WaitDI DI_1, 1;", "    reg1 := 5;"]}[dialect]
    io_rb = "|the posted I/O does not read back equal to the plan"     # the I/O read-back (2026-12-06) fires first
    for st in extra:
        add("added to a page: " + st.strip(), _add(-1, lambda e, st=st: [st]),
            acc + "|calls are not the writer's" + io_rb)
    out_line = "  $OUT[9]=TRUE" if dialect == "krl" else "    ! a comment not emitted"
    add("added to the wrapper: " + out_line.strip(), _wrap(lambda e: e[0][1].replace(
        _call(dialect, first(e)), out_line + "\n" + _call(dialect, first(e)), 1)), acc + io_rb)

    def removed(e):
        e = list(e)                    # a comment the writer emitted in page 1 (the DRY RUN lines)
        name, t = e[1]
        lines = t.split("\n")
        k = next(i for i, ln in enumerate(lines) if ln.strip().startswith(c + " ") and " LITHOCAM " not in ln)
        e[1] = (name, "\n".join(lines[:k] + lines[k + 1:]))
        return _rehash(e, 1, dialect)
    add("a writer statement removed from a page", removed, acc + "|lacks the plan's header line")   # round 9: a header line

    def last_removed(e):
        e = list(e)                    # the final END / ENDMODULE of the last page (audit round 2, R2_06)
        name, t = e[-1]
        end = "END\n" if dialect == "krl" else "ENDMODULE\n"
        assert t.endswith("\n" + end)
        e[-1] = (name, t[:-len(end)])
        return _rehash(e, len(e) - 1, dialect)
    add("the final statement removed from a page", last_removed, "lacks the writer's statement")
    if dialect == "krl":               # KRL PULSE added to a page (audit round 2: no PULSE plant)
        add("added to a page: PULSE", _add(-1, lambda e: ["  PULSE($OUT[9], TRUE, 0.5)"]),
            acc + "|calls are not the writer's" + io_rb)

    def after_end(e):
        e = list(e)                    # a statement after END / ENDMODULE, at the end of the file
        e[-1] = (e[-1][0], e[-1][1] + ("$VEL.CP=2.0\n" if dialect == "krl" else "! after the module\n"))
        return _rehash(e, len(e) - 1, dialect)
    add("a statement after the end of a page", after_end, "was not emitted by the writer" + io_rb)   # round 8: KRL line grammar first
    if dialect == "rapid":
        add("late binding in a page", _add(-1, lambda e: ['    %"' + first(e) + '"%;']), "a page, the wrapper")
    add("upper-case second call", _wrap(lambda e: e[0][1].replace(_call(dialect, first(e)), _call(
        dialect, first(e)) + "\n" + _call(dialect, first(e).upper()), 1)), "calls the pages")
    add("rogue call in the wrapper", _wrap(lambda e: e[0][1].replace(_call(dialect, first(e)), _call(
        dialect, first(e)) + "\n" + _call(dialect, "RogueSub"), 1)), "writer did not write")
    add("LIMIT line deleted", _wrap(lambda e: "\n".join(ln for ln in e[0][1].split("\n")
                                                        if " LITHOCAM LIMIT " not in ln)), "LITHOCAM lines are not")
    add("LIMIT line changed", _sub_all(r"LITHOCAM LIMIT .*", "LITHOCAM LIMIT max_lines=999999 max_bytes=None "
                                       "source=FAKE", "wrapper"), "LIMIT line")
    add("LITHOCAM line injected", _add(-1, lambda e: [c + " LITHOCAM EVIL INJECTED"], rehash=False),
        "LITHOCAM lines are not")
    add("inputs digest changed", _sub_all(r"inputs=[0-9a-f]{64}", "inputs=" + "0" * 64), "wrapper's inputs is")
    add("format v2", _sub_all(r"BUNDLE v1", "BUNDLE v2"), "bundle format")
    add("a page listed twice", _wrap(lambda e: re.sub(r"(PAGE 2/\d+ )\w+", lambda m: m.group(1) + re.search(
        r"PAGE 1/\d+ (\w+)", e[0][1]).group(1), e[0][1])), "lists a page twice")

    def renamed(e):
        e = list(e)
        old = post.program_name(e[-1][1], dialect)
        kw = "DEF " if dialect == "krl" else "MODULE "
        e[-1] = (e[-1][0], e[-1][1].replace(kw + old, kw + old + "X", 1))
        return _rehash(e, len(e) - 1, dialect)
    add("page renamed inside", renamed, "defines")
    add("page BUNDLE line differs", _sub_all(r"plan=f+", "plan=" + "e" * 40, "pages"), "BUNDLE line differs")
    add("page PAGE line differs", _sub_all(r"(PAGE )1(/\d+ )", r"\g<1>9\g<2>", "pages"), "PAGE line")

    def no_lf(e):
        e = list(e)
        name, t = e[-1]
        pad = 151 - t.count("\n") - 1
        t = _before_end(t, dialect, ["  {} pad".format(c)] * pad)
        e[-1] = (name, t + "  {} no line end".format(c))
        return _rehash(e, len(e) - 1, dialect)
    add("151 lines, no final line end", no_lf, "does not end with a line end")
    add("over max_lines", _add(-1, lambda e: ["  {} pad".format(c)] * (151 - e[-1][1].count("\n"))),
        "more than max_lines 150")

    def mixed(e):
        e = list(e)
        name, t = e[-1]
        i = t.index("\n", t.index("LITHOCAM PAGE"))
        e[-1] = (name, t[:i] + "\r" + t[i:])        # one CR LF in an LF page
        return _rehash(e, len(e) - 1, dialect)
    add("mixed line ends, hash rewritten", mixed, "mixed line ends")
    return out


@pytest.mark.parametrize("dialect", ["krl", "rapid"])
def test_round_2_planted_faults_refuse_and_leave_no_folder(tmp_path, dialect):
    s, recs, done = _posted(dialect, 400, max_lines=150)
    for what, (plant, why) in _plants2(dialect).items():
        base = tmp_path / re.sub(r"\W+", "_", what)
        base.mkdir()
        with pytest.raises(program.PostRefused, match=why) as ex:
            _post(s, recs, done, dialect, base / "Main", plant)
        assert "not posted: the program could not be saved" in str(ex.value), what
        assert _left(base) == [], what


@pytest.mark.parametrize("dialect", ["krl", "rapid"])
def test_a_page_over_max_bytes_refuses(tmp_path, dialect):
    s = _session(dialect)
    s.set_controller(max_bytes=6000, source="Shop limit sheet rev B, page 3", allow_change_limits=True)
    recs = dryrun.records(s.station, s.robot, 400)
    done = program.write_checked(s.station, s.robot, recs, dialect, production=False, bundle_header=True)
    c = pagebundle.COMMENT[dialect]
    plant = _add(-1, lambda e: ["  {} {}".format(c, "x" * 90)] * ((6001 - len(e[-1][1])) // 92 + 1))
    plant.dialect = dialect
    with pytest.raises(program.PostRefused, match="more than max_bytes 6000"):
        _post(s, recs, done, dialect, tmp_path / "Main", plant)
    assert _left(tmp_path) == []


def test_a_failed_rename_puts_the_older_bundle_back(tmp_path, monkeypatch):
    s, recs, done = _posted("rapid", 400, max_lines=150)
    folder = tmp_path / "Main"
    _post(s, recs, done, "rapid", folder)
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    real = os.replace

    def replace(src, dst):
        if os.path.basename(os.fspath(src)) == "bundle":   # the new folder into place: after the older went aside
            assert not os.path.exists(dst)
            raise OSError(13, "denied by the test")
        return real(src, dst)
    monkeypatch.setattr(progwrite.os, "replace", replace)
    with pytest.raises(program.PostRefused, match="denied by the test"):
        _post(s, recs, done, "rapid", folder)
    monkeypatch.setattr(progwrite.os, "replace", real)
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before and _left(tmp_path) == ["Main"]


def test_the_wrapper_keeps_room_for_its_header_or_the_writer_refuses():
    s = _session("krl")
    recs = dryrun.records(s.station, s.robot, 400)
    exercised = 0
    for lim in range(24, 60):
        try:
            files = post.write_files(recs, "krl", max_lines=lim, bundle_header=True, krl_generation="KR C4")
        except ValueError as e:
            exercised += "bundle header lines" in str(e)
            continue
        n = len(files) - 1
        if n:
            assert files[0].count("\n") + 2 + n <= lim and all(f.count("\n") + 2 <= lim for f in files[1:])
    assert exercised                                   # some limit was refused for the wrapper's header room


def test_caller_limits_need_a_cited_source():
    s = _session("krl")                                # KR C4: profile 1400, sourced
    ml, mb, src = pagebundle.limit_source(s.station, "krl", {"max_lines": 200})
    assert (ml, src.startswith("given by the caller for this post, within")) == (200, True)
    assert pagebundle.limit_source(s.station, "krl", {"max_lines": 2000})[2] == ""        # above the cited limit
    assert pagebundle.limit_source(s.station, "krl", {"max_bytes": 9000})[2] == ""        # no cited byte limit
    c5 = api.Session("kr120")
    c5.set_generation("KR C5")                         # no sourced limit
    assert pagebundle.limit_source(c5.station, "krl", {"max_lines": 200})[2] == ""
    # round 7: a limit_source is a citation (document and place), not any text (audit: "x" paged KR C5)
    for bad in ("x", "shop sheet 12", "aaaaaaaa, page 1", "Shop controller sheet, page", "Shop sheet, page x",
                "Shop controller sheet\nrev B, page 2", {"document": "x", "page": 2},
                {"document": "Shop controller sheet", "page": 2, "section": 3}):
        with pytest.raises(program.PostRefused, match="is not a citation"):
            pagebundle.limit_source(c5.station, "krl", {"max_lines": 200, "limit_source": bad})
    # round 8, M21: longer than 120 characters, non-ASCII, fewer than 3 letters
    for bad in ("Shop controller sheet " + "x" * 100 + ", page 2", "Schaefer Blatt \u00e4, page 2", "12 34 5678, page 2",
                "ab 12345678, page 2"):
        with pytest.raises(program.PostRefused, match="is not a citation"):
            pagebundle.limit_source(c5.station, "krl", {"max_lines": 200, "limit_source": bad})
    for good, text in (("Shop controller sheet rev B, page 2", "Shop controller sheet rev B, page 2"),
                       ("3HAC050947-001, Section 4.2", "3HAC050947-001, section 4.2"),
                       ({"document": "KR C5 shop limit memo", "line": 7}, "KR C5 shop limit memo, line 7")):
        cited = pagebundle.limit_source(c5.station, "krl", {"max_lines": 200, "limit_source": good})[2]
        assert cited == "USER-CITED PAGE LIMIT: {}, verify on the controller".format(text)
    recs = dryrun.records(c5.station, c5.robot, 400)
    files = post.write_files(recs, "krl", max_lines=200, bundle_header=True, krl_generation="KR C5")
    assert len(files) > 1
    with pytest.raises(program.PostRefused, match="has no source"):
        pagebundle.build(files, "krl", KEY, "0" * 64, __version__, 200, None,
                         pagebundle.limit_source(c5.station, "krl", {"max_lines": 200})[2])
    src = pagebundle.limit_source(c5.station, "krl", {"max_lines": 200,
                                                      "limit_source": "Shop controller sheet rev B, page 2"})[2]
    wrap = pagebundle.build(files, "krl", KEY, "0" * 64, __version__, 200, None, src)[0][1]
    assert "; LITHOCAM LIMIT max_lines=200 max_bytes=None source=USER-CITED PAGE LIMIT: Shop controller sheet rev B, " \
           "page 2, verify on the controller\n" in wrap
    # a profile that sets max_lines without a source: a smaller caller value has no source either (R2_12)
    c5.set_controller(max_lines=1400, allow_change_limits=True)
    assert c5.controller["max_lines"] == 1400 and not str(c5.controller.get("source") or "").strip()
    assert pagebundle.limit_source(c5.station, "krl", {"max_lines": 200})[2] == ""
    assert pagebundle.limit_source(c5.station, "krl", {})[2] == ""


def test_kr_c5_session_post_never_pages_without_a_source_also_without_a_path(tmp_path):
    from test_post_gate import _dome_session
    s = _dome_session(tmp_path, "kr120")
    s.set_generation("KR C5")
    s.simulate("Main")
    out = tmp_path / "prog" / "Main.src"
    out.parent.mkdir()
    for p in (None, out):                              # audit round 2: path=None paged into 7 files
        s.last_post = None
        with pytest.raises(api.ApiError, match="paging refused for KRL: the page limit .* has no source"):
            s.post("Main", "krl", path=p, allow_no_collisions=True, options={"max_lines": 200})
        assert s.last_post is None
    assert _left(out.parent) == []


def test_rapid_part_modules_and_procedures_have_different_names_and_names_are_capped():
    s, recs, done = _posted("rapid", 400, max_lines=150)
    for f in done.files[1:]:
        mod, proc = post.program_name(f, "rapid"), pagebundle.entry(f, "rapid")
        assert mod == proc + post.RAPID_PART_MODULE_SUFFIX and "{};".format(proc) in done.files[0]
    long = [post.Rec("start", {"name": "A" * 33})] + [post.Rec("movej", {"q": [0, 0, 0, 0, 0.5, 0]}),
                                                      post.Rec("pause", {"seconds": -1})] * 30 + [post.Rec("end")]
    with pytest.raises(ValueError, match="more than 32"):
        post.write_files(long, "rapid", max_lines=40)
    # round 6: the same checks on a single-file RAPID program, and the main clash split or not (R2_11)
    one = [post.Rec("movej", {"q": [0, 0, 0, 0, 0.5, 0]}), post.Rec("end")]
    with pytest.raises(ValueError, match="more than 32"):
        post.write_files([post.Rec("start", {"name": "A" * 33})] + one, "rapid")
    assert len(post.write_files([post.Rec("start", {"name": "A" * 32})] + one, "rapid")) == 1
    for nm in ("Main", "main", "MAIN"):              # the Studio default name: MODULE Main clashes with PROC main()
        with pytest.raises(ValueError, match="clash with PROC main"):
            post.write_files([post.Rec("start", {"name": nm})] + one, "rapid")
        with pytest.raises(ValueError, match="clash with PROC main"):
            post.write_files([post.Rec("start", {"name": nm})] + long[1:], "rapid", max_lines=40)
    # round 7 (audit paged_round6_audit.md finding 1): every RAPID name is an identifier, split or not
    for nm in ("Main ", " main", "Main!", "A\nSetDO X,1;!", "123abc", "Part One", "_lead"):
        with pytest.raises(ValueError, match="is not an identifier"):
            post.write_files([post.Rec("start", {"name": nm})] + one, "rapid")
        with pytest.raises(ValueError, match="is not an identifier"):
            post.write_files([post.Rec("start", {"name": nm})] + long[1:], "rapid", max_lines=40)
    tool = post.Rec("tool", {"id": "T" * 35, "tcp": np.eye(4), "mass": 2.0})       # tooldata t_TTT... 37 characters
    with pytest.raises(ValueError, match="'t_T{35}' has 37 characters, more than 32"):
        post.write_files([post.Rec("start", {"name": "Prog"}), tool] + one, "rapid")
    with pytest.raises(ValueError, match="'t_T{35}' has 37 characters, more than 32"):
        post.write_files([post.Rec("start", {"name": "Prog"}), tool] + long[1:], "rapid", max_lines=40)
    assert len(post.write_files([post.Rec("start", {"name": "Prog"}),
                                 post.Rec("tool", {"id": "T" * 30, "tcp": np.eye(4), "mass": 2.0})] + one, "rapid")) == 1
    # M04: the program name equals a part procedure or a part module, differing only in case
    for nm, part in (("P1", "p{k}"), ("p1_m", "P{k}")):
        with pytest.raises(ValueError, match="also the name of the procedure main or of a part"):
            post.write_files([post.Rec("start", {"name": nm})] + long[1:], "rapid", max_lines=40, part_name=part)


def test_cr_lf_writer_text_keeps_one_line_end_kind():
    crlf = ["DEF A()\r\n  A_p1()\r\nEND\r\n", "DEF A_p1()\r\nEND\r\n"]
    for name, t in pagebundle.build(crlf, "krl", KEY, "0" * 64, __version__, 100, None, "USER-CITED PAGE LIMIT: Shop limit sheet rev B, page 2, verify on the controller"):
        assert t.count("\r\n") == t.count("\n") and "\r\r" not in t, name
    with pytest.raises(program.PostRefused, match="mixed line ends"):
        pagebundle.build(["DEF A()\r\n  A_p1()\nEND\n", "DEF A_p1()\nEND\n"], "krl", KEY, "0" * 64, __version__,
                         100, None, "USER-CITED PAGE LIMIT: Shop limit sheet rev B, page 2, verify on the controller")
    with pytest.raises(program.PostRefused, match="bundle header mark"):    # a writer line that looks like a header
        pagebundle.build(["DEF A()\n; LITHOCAM X\n  A_p1()\nEND\n", "DEF A_p1()\nEND\n"], "krl", KEY, "0" * 64,
                         __version__, 100, None, "USER-CITED PAGE LIMIT: Shop limit sheet rev B, page 2, verify on the controller")


def _plants(dialect):
    return {"missing page": (_drop(2), "missing"),
            "swapped call order": (_swap_calls(dialect), "calls the pages"),
            "swapped pages, header consistent": (_swap_consistently(dialect), "do not read back equal|Cartesian"),
            "edited page": (_edit_page(2, False, dialect), "SHA-256"),
            "edited page, hash rewritten": (_edit_page(2, True, dialect), "do not read back equal|Cartesian"),
            "wrong count in the wrapper": (_count(1), "says pages="),
            "wrong count everywhere": (_count(1, True), "says pages="),
            "count one less": (_count(-1, True), "says pages="),
            "extra page file": (_extra(dialect), "not pages of the wrapper")}


@pytest.mark.parametrize("dialect", ["krl", "rapid"])
def test_every_planted_fault_refuses_and_leaves_no_folder(tmp_path, dialect):
    s, recs, done = _posted(dialect, 400, max_lines=150)
    assert len(done.files) >= 4
    for what, (plant, why) in _plants(dialect).items():
        base = tmp_path / re.sub(r"\W+", "_", what)
        base.mkdir()
        with pytest.raises(program.PostRefused, match=why) as ex:
            _post(s, recs, done, dialect, base / "Main", plant)
        assert "not posted: the program could not be saved" in str(ex.value), what
        assert _left(base) == [], what


@pytest.mark.parametrize("dialect", ["krl", "rapid"])
def test_a_partial_write_refuses_and_leaves_no_folder(tmp_path, dialect, monkeypatch):
    s, recs, done = _posted(dialect, 400, max_lines=150)
    real, n = progwrite._put, [0]

    def put(path, data):
        n[0] += 1
        if n[0] == 3:
            real(path, data[:len(data) // 2])
            raise OSError(28, "No space left on device")
        return real(path, data)
    monkeypatch.setattr(progwrite, "_put", put)
    with pytest.raises(program.PostRefused, match="No space left"):
        _post(s, recs, done, dialect, tmp_path / "Main")
    assert _left(tmp_path) == []


def test_a_wrong_plan_key_or_version_in_the_files_refuses(tmp_path):
    s, recs, done = _posted("krl", 400, max_lines=150)
    for what, plant in (("plan", lambda e: [(n, t.replace("plan=" + KEY, "plan=" + "0" * 40)) for n, t in e]),
                        ("lithocam", lambda e: [(n, t.replace("lithocam=" + __version__, "lithocam=0.0.0"))
                                                for n, t in e])):
        base = tmp_path / what
        base.mkdir()
        with pytest.raises(program.PostRefused, match="wrapper's {} is".format(what)):
            _post(s, recs, done, "krl", base / "Main", plant)
        assert _left(base) == []


def test_a_refused_rewrite_keeps_the_older_bundle_and_other_files_are_never_removed(tmp_path):
    s, recs, done = _posted("rapid", 400, max_lines=150)
    folder = tmp_path / "Main"
    _post(s, recs, done, "rapid", folder)
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    with pytest.raises(program.PostRefused, match="older program folder .* is left as it was"):
        _post(s, recs, done, "rapid", folder, _drop(1))
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before
    assert _left(tmp_path) == ["Main"]
    _post(s, recs, done, "rapid", folder)            # an older bundle of the same dialect is replaced
    (folder / "notes.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(program.PostRefused, match="holds other files"):
        _post(s, recs, done, "rapid", folder)
    assert (folder / "notes.txt").read_text(encoding="utf-8") == "mine"


def test_paging_without_a_source_and_other_dialects_are_refused(tmp_path):
    s, recs, done = _posted("krl", 400, max_lines=150)
    with pytest.raises(program.PostRefused, match="has no source"):
        pagebundle.write(tmp_path / "Main", done.files, "krl", KEY, "0" * 64, __version__, 150, None, " ",
                         lambda t: [])
    with pytest.raises(program.PostRefused, match="paging is refused for urscript"):
        pagebundle.build(["a", "b"], "urscript", KEY, "0" * 64, __version__, 100, None, "x")
    assert _left(tmp_path) == []


def test_the_writer_leaves_room_for_the_header():
    s = _session("krl", 150)
    recs = dryrun.records(s.station, s.robot, 400)
    plain = program.write_checked(s.station, s.robot, recs, "krl", production=False).files
    roomy = program.write_checked(s.station, s.robot, recs, "krl", production=False, bundle_header=True).files
    assert max(f.count("\n") for f in roomy[1:]) <= 150 - post.BUNDLE_PAGE_LINES
    assert roomy[0].count("\n") + 2 + len(roomy) - 1 <= 150
    assert len(roomy) >= len(plain)


def test_studio_post_writes_the_bundle_and_says_pages_plus_wrapper(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from lithocam.studio import app as A
    from test_post_gate import _dome_session
    QApplication.instance() or QApplication([])
    s = _dome_session(tmp_path, "kr120")
    s.set_generation("KR C4")
    s.set_controller(max_lines=200, source="Shop limit sheet rev B, page 2", allow_change_limits=True)
    r = s.simulate("Main")
    w = A.Studio()
    try:
        w.station, w.robot = s.station, s.robot
        w._fill_dialects()
        w.expansion, w._expanded_prog = r.expansion, s.station.programs[0]
        out = tmp_path / "studio"
        out.mkdir()
        monkeypatch.setattr(A.QFileDialog, "getSaveFileName", lambda *a, **k: (str(out / "Main.src"), ""))
        monkeypatch.setattr(w, "_confirm", lambda title, text: True)
        w._post()
        log = w.log.toPlainText()
        b = w._last_bundle
        assert "Posted: {} pages + wrapper in {}".format(len(b.pages), out / "Main") in log, log[-2000:]
        assert _left(out) == ["Main"] and len(b.pages) >= 2 and b.source == "USER-CITED PAGE LIMIT: Shop limit sheet rev B, page 2, verify on the controller"
        assert w._posted_key == r.expansion.key
    finally:
        w.close()


def test_export_simulation_writes_a_paged_program_as_one_folder(tmp_path):
    from cable_example import example_cable
    s = api.Session("irb6700", material="granite")
    s.set_work_frame([0.55, 0.15, 0.05])
    home = np.degrees(program.HOME["irb6700"]).tolist()
    s.add_target("a", joints=home)
    s.add_target("b", joints=[home[0] + 5.0] + home[1:])
    for n in ("Rough", "Finish"):
        p = s.program(n)
        p.add("set_tool", tool="W7")        # as a user sets it (the gate needs a tool record with a TCP, upright r9)
        for k in range(90):
            p.add("movej", target="ab"[k % 2], speed=20.0)
    example_cable(s)
    s.station.machine_until = "Rough"
    # 60 lines a page: the tool's header lines (payload, PLACEHOLDER, alpha banner) go on every page
    files = s.export_simulation(tmp_path, collisions=False, allow_no_collisions=True, allow_unknown_payload=True,
                                allow_placeholder_cog=True, options={"max_lines": 60})
    folder = tmp_path / "simulation_only" / "Finish_SIMONLY"
    assert _left(tmp_path) == ["simulation_only"] and _left(tmp_path / "simulation_only") == ["Finish_SIMONLY"]
    assert len(files) >= 3 and sorted(_left(folder)) == sorted(os.path.basename(f) for f in files)
    for f in files:
        data = open(f, "rb").read()
        assert data.startswith(b"! SIMULATION ONLY - NOT FOR MACHINING") and b"! LITHOCAM BUNDLE v1" in data
        assert data.count(b"\n") <= 60 and post.ALPHA_BANNER.encode() in data


def test_session_post_bundle_writes_one_folder_and_the_sheet_lists_the_pages(tmp_path):
    from test_post_gate import _dome_session
    s = _dome_session(tmp_path, "kr120")
    s.simulate("Main")
    out = tmp_path / "prog" / "Main.src"
    out.parent.mkdir()
    # bundle=False is for single-file output: a paged program is refused with the reason, nothing written
    for p in (out, None):
        with pytest.raises(api.ApiError, match="pages into a wrapper and \\d+ pages; a paged program is written only"):
            s.post("Main", "krl", path=p, allow_no_collisions=True, options={"max_lines": 200}, bundle=False)
    assert _left(out.parent) == []
    s.post("Main", "krl", path=out, allow_no_collisions=True, options={"max_lines": 200})     # the default
    b = s.last_bundle
    assert _left(out.parent) == ["Main"] and b.folder == str(out.parent / "Main")
    assert len(b.pages) >= 2 and "caller" in b.source
    sheet = s.setup_sheet("Main")
    assert "## Program pages" in sheet and all(p.sha256 in sheet for p in b.pages)
    assert os.path.isfile(os.path.join(b.folder, b.wrapper))


def test_round8_every_page_limit_source_is_shipped_or_a_citation():
    """set_controller(source=...) and pagebundle.build(source=...) go through citation(); the profile's user source is
    printed as USER-CITED. The rule checks the form of a citation, not its truth."""
    s = _session("krl")
    for bad in ("x", "test: shop limit", "shop sheet 12"):
        with pytest.raises(api.ApiError, match="is not a citation"):
            s.set_controller(max_lines=200, source=bad, allow_change_limits=True)
    files = ["DEF A()\n  A_p1()\nEND\n", "DEF A_p1()\nEND\n"]
    for bad in ("x", "Shop limit sheet rev B, page 2", "USER-CITED PAGE LIMIT: x, verify on the controller",
                "given by the caller for this post, within the controller profile's max_lines 1 max_bytes None "
                "(source: x)"):
        with pytest.raises(program.PostRefused, match="source"):
            pagebundle.build(files, "krl", KEY, "0" * 64, __version__, 100, None, bad)
    shipped = s.controller["suggestion_source"]
    assert "KUKA_KRC4.py" in shipped and pagebundle.build(files, "krl", KEY, "0" * 64, __version__, 1400, None, shipped)
    s.set_controller(max_lines=200, source="Shop limit sheet rev B, page 2", allow_change_limits=True)
    assert s.controller["source"] == "Shop limit sheet rev B, page 2"
    assert pagebundle.limit_source(s.station, "krl", {})[2] == \
        "USER-CITED PAGE LIMIT: Shop limit sheet rev B, page 2, verify on the controller"


# ---------------------------------------------------------------- round 9: the header block on every page
HEADER = ["SIMULATION ONLY - NOT FOR MACHINING (header block test)", "STARTER VALUES: set every value for your cell",
          "EXAMPLE VALUES: from the example cell", "payload: tool load PLACEHOLDER, not measured",
          "PLACEHOLDER: cell values", "WARNING: cut-twist above the blade limit on face 3"]


@pytest.mark.parametrize("dialect", ["krl", "rapid"])
def test_round9_every_page_carries_the_whole_header_block(tmp_path, dialect):
    """Owner rule: every header warning or banner line of the plan is on the wrapper and on every page; the bundle
    read-back refuses a file that lacks one."""
    s = _session(dialect, 150)
    recs = dryrun.records(s.station, s.robot, 400)
    recs[1:1] = [post.Rec("comment", {"text": t}) for t in HEADER]
    done = program.write_checked(s.station, s.robot, recs, dialect, production=False, bundle_header=True)
    assert len(done.files) >= 4
    for k, f in enumerate(done.files):
        for h in HEADER:
            assert h in f, (k, h)
    b = _post(s, recs, done, dialect, tmp_path / "Main")
    assert len(b.pages) >= 3
    c = pagebundle.COMMENT[dialect]

    def drop(e):
        e = list(e)
        name, t = e[-1]
        e[-1] = (name, "\n".join(ln for ln in t.split("\n") if ln.strip() != c + " " + HEADER[5]))
        return _rehash(e, len(e) - 1, dialect)
    base = tmp_path / "planted"
    base.mkdir()
    with pytest.raises(program.PostRefused, match="lacks the plan's header line"):
        _post(s, recs, done, dialect, base / "Main", drop)
    assert _left(base) == []


@pytest.mark.parametrize("split", ["subprograms", "files"])
def test_round9_every_gcode_file_carries_the_header_block(split):
    from test_post_record_kinds import gcode_program, machine, pose
    mc = post.MillMachine.from_dict(dict(machine("generic_3axis.json").to_dict(), line_numbers=False, max_lines=60,
                                         split=split))
    cuts = [post.Rec("movel", {"q": [0.0] * 6, "pose": pose((10 + k, (k % 2) * 10, 5), (0, 0, 1)), "cut": True})
            for k in range(80)]
    recs = gcode_program(cuts)
    recs[1:1] = [post.Rec("comment", {"text": t}) for t in HEADER]
    texts = post.write_gcode(recs, mc)
    assert len(texts) >= 3
    for k, t in enumerate(texts):
        for h in HEADER:
            assert post._gc_comment(h) in t, (k, h)
    chk = post.compare_gcode(recs, texts, mc, account=True)
    assert chk.ok and chk.unaccounted == ""
    bad = list(texts)
    bad[-1] = bad[-1].replace(post._gc_comment(HEADER[1]) + "\n", "", 1)
    assert "lacks the header line" in post.compare_gcode(recs, bad, mc, account=True).unaccounted
    changed = texts[-1].replace("G1 ", "G1 X0.000 ", 1)                                # same line count, one line changed
    assert changed != texts[-1] and "is not the writer's" in post.compare_gcode(recs, texts[:-1] + [changed], mc,
                                                                                 account=True).unaccounted
    for extra in ("M3 S99999\n", "G4 P99999\n", "EVIL\n"):                         # audit: extra blocks passed
        assert post.compare_gcode(recs, [texts[0] + extra] + texts[1:], mc, account=True).unaccounted


def test_round9_page_limit_sources_hold_only_for_their_dialect_and_limit(tmp_path):
    import json
    s = _session("krl")
    shipped = s.controller["suggestion_source"]
    s.set_controller(max_lines=5000, allow_change_limits=True)           # above the shipped 1400: no source left
    assert s.controller["source"] == "" and pagebundle.limit_source(s.station, "krl", {})[2] == ""
    s2 = _session("krl")
    s2.set_controller(max_lines=900, allow_change_limits=True)           # below it: within the shipped source
    src = pagebundle.limit_source(s2.station, "krl", {})[2]
    assert src.startswith("given by the controller profile, within the shipped max_lines 1400") and shipped in src
    assert pagebundle.source_refusal("krl", 900, None, src) == ""
    assert "above the limit" in pagebundle.source_refusal("krl", 1500, None, src)
    files = ["MODULE A\n  PROC main()\n    A_p1;\n  ENDPROC\nENDMODULE\n", "MODULE A_p1_m\n  PROC A_p1()\n  ENDPROC\n"
             "ENDMODULE\n"]
    for ml in (1400, 99999):                                             # a KR C4 source never holds for RAPID
        with pytest.raises(program.PostRefused, match="another dialect or limit"):
            pagebundle.build(files, "rapid", KEY, "0" * 64, __version__, ml, None, shipped)
    with pytest.raises(program.PostRefused, match="another dialect or limit"):
        pagebundle.build(["DEF A()\n  A_p1()\nEND\n", "DEF A_p1()\nEND\n"], "krl", KEY, "0" * 64, __version__, 5000,
                         None, shipped)
    # an imported profile's own source is a citation too; a mapping citation is kept
    p = dict(s2.controller, source="x")
    f = tmp_path / "p.json"
    f.write_text(json.dumps(p), encoding="utf-8")
    with pytest.raises(api.ApiError, match="is not a citation"):
        s2.import_controller(f, allow_change_limits=True)
    s2.set_controller(max_lines=200, source={"document": "Shop limit sheet rev B", "page": 2}, allow_change_limits=True)
    assert s2.controller["source"] == "Shop limit sheet rev B, page 2"
    # the dry run pages too: without a source it is refused, with or without a path
    s3 = _session("krl")
    s3.set_controller(max_lines=5000, allow_change_limits=True)
    with pytest.raises(api.ApiError, match="has no source"):
        s3.dry_run()


def test_round9_session_post_without_a_path_says_user_cited(tmp_path):
    from test_post_gate import _dome_session
    s = _dome_session(tmp_path, "kr120")
    s.set_controller(max_lines=200, source="Shop limit sheet rev B, page 2", allow_change_limits=True)
    s.simulate("Main")
    text = s.post("Main", "krl", path=None, allow_no_collisions=True, allow_unverified_controller=True)
    assert len(s.last_post.files) > 1
    assert "USER-CITED PAGE LIMIT: Shop limit sheet rev B, page 2, verify on the controller" in text
