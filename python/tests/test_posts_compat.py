# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Plug-in posts (lithocam.posts_compat): conformance suite for every vendored post.

Every post: the fixture program (joint and linear moves, a tool change, speed changes, I/O, a dwell, comments) posts
without an exception, gives the same bytes twice and the same bytes under a decimal-comma locale. Posts with a
read-back parser ("parsed") read back equal to the records (joints, poses, E1, digital I/O). The UR, KUKA KRC4 and
ABB IRC5 posts are compared with lithocam's own URScript, KRL and RAPID writers. The sandbox keeps posts away from
processes, sockets, dialogs and files outside their folder."""
import locale
import math
import re
from contextlib import contextmanager
from pathlib import Path

import pytest

from cable_example import EXAMPLE_CABLE, example_cable  # noqa: E402,F401

np = pytest.importorskip("numpy")

from lithocam import post, posts_compat  # noqa: E402
from lithocam.post import Rec  # noqa: E402
from lithocam.posts_compat import parsers, registry  # noqa: E402
from lithocam.posts_compat.adapter import COMMENTLESS_POSTS, PostSandboxError  # noqa: E402

VENDOR = registry.VENDOR
PPD = [1000.0, 1000.0, 1000.0, 800.0, 800.0, 500.0]     # pulses per degree for the INFORM-style posts (test values)


def _r(axis, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def T(R, p):
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = p
    return M


DOWN = _r("x", 180)


def fixture(e1=False):
    recs = [Rec("start", {"name": "fixture"}),
            Rec("comment", {"text": "fixture: joint and linear moves"}),
            Rec("tool", {"id": "T1", "tcp": T(_r("z", 30), [0.01, 0.0, 0.2]), "mass": 2.5}),
            Rec("speed", {"linear": 100.0, "joint": 0.5}),
            Rec("movej", {"q": [0.1, -1.2, 1.4, -0.2, 1.57, 0.3], "pose": T(DOWN @ _r("z", 15), [0.6, 0.1, 0.4])}),
            Rec("movel", {"q": [0.12, -1.1, 1.3, -0.25, 1.55, 0.31], "pose": T(DOWN @ _r("z", 15), [0.6, 0.1, 0.3]),
                          "v": 50.0, "cut": True}),
            Rec("movel", {"q": [0.15, -1.0, 1.2, -0.3, 1.5, 0.32], "cut": True, "v": 50.0,
                          "pose": T(_r("z", 20) @ _r("y", 150) @ _r("x", 10), [0.65, 0.15, 0.3])}),
            Rec("io_set", {"port": 2, "value": True}),
            Rec("io_wait", {"port": 3, "value": True}),
            Rec("dwell", {"seconds": 1.5}),
            Rec("tool_change", {"id": "T2", "mode": "manual"}),
            Rec("tool", {"id": "T2", "tcp": T(np.eye(3), [0.0, 0.0, 0.25]), "mass": 3.0}),
            Rec("speed", {"linear": 250.0}),
            Rec("movel", {"q": [0.2, -1.0, 1.25, -0.3, 1.5, 0.4], "pose": T(DOWN, [0.55, 0.0, 0.35]), "cut": True}),
            Rec("movel", {"q": [0.25, -0.95, 1.2, -0.35, 1.45, 0.45], "pose": T(DOWN @ _r("z", -40),
                                                                                [0.5, -0.05, 0.35]), "cut": True}),
            Rec("io_set", {"port": 2, "value": False}),
            Rec("comment", {"text": "done"}),
            Rec("movej", {"q": [0.0, -1.5708, 1.5708, 0.0, 1.5708, 0.0], "pose": T(DOWN, [0.5, 0.0, 0.6])}),
            Rec("end")]
    if e1:            # the station declares E1 a turntable on the start record (positioner fix 5: declared, never guessed)
        recs = [Rec(r.kind, dict(r.data, e1=37.5 + 0.25 * k) if r.kind in ("movej", "movel") else
                    dict(r.data, axes={"e1": "turntable"}) if r.kind == "start" else r.data)
                for k, r in enumerate(recs)]
    return recs


def opts(name):
    i = posts_compat.info(name)
    return {"pulses_per_deg": PPD} if i.capabilities.get("needs_pulses") else {}


ALL = registry.names()
NO_STOP = ["allen_bradley_logix5000", "epson_rc", "mars", "precise"]     # vendored posts with no program stop
# round 9: posts that cut or replace the program name in a file name (fixture_SI.LS, Main.gpl, robot-01-A.005) or
# write no comment: their SIMULATION ONLY program posts in folder mode (adapter.sim_lost, owner decision 2026-12-06)
# round 10: the NAME of every file and a SIMULATION ONLY line in every program file (Staubli .pgx without the name
# mark, the KUKA .dat and kairo .tid files without the line)
SIM_MARK_LOST = ["allen_bradley_logix5000", "cloos", "fanuc_r30ia", "fanuc_rj3", "kairo", "kuka_krc2_camrob",
                 "kuka_krc2_camrob_avgspeed", "kuka_krc2_dat", "kuka_krc2_dat_arc", "kuka_krc4_dat", "motoman",
                 "nachi_ax_fd", "nachi_ax_fd_smooth", "otc", "panasonic", "precise", "staubli_s6", "staubli_val3",
                 "staubli_val3_inlinemove", "staubli_val3_simplified", "staubli_val3_xmove"]
# round 10: posts that write malformed XML, refused for every program (aubo .xml has no end of its root element,
# cpr .xml writes b"0.000" without '=', universal_robots_sync .urp holds the script's raw '<=')
XML_BAD = ["aubo", "cpr", "universal_robots_sync"]
PARSED = [n for n in ALL if registry.get(n).parser]


@contextmanager
def decimal_comma_locale():
    old = locale.setlocale(locale.LC_ALL)
    for name in ("de_DE.UTF-8", "de_DE.utf8", "de_DE", "German_Germany.1252", "deu_deu", "fr_FR.UTF-8"):
        try:
            locale.setlocale(locale.LC_ALL, name)
            break
        except locale.Error:
            continue
    else:
        yield False
        return
    try:
        yield locale.localeconv()["decimal_point"] == ","
    finally:
        locale.setlocale(locale.LC_ALL, old)


# ---------------------------------------------------------------- registry and attribution
def test_registry_lists_every_vendored_post_grouped_by_maker():
    files = sorted(p.stem.lower() for p in VENDOR.glob("*.py") if p.name != "robodk.py")
    assert len(files) == 65
    assert sorted(n for n, i in registry.discover().items() if i.source == "vendor") == files
    groups = registry.by_maker()
    assert "fanuc_r30ia" in groups["Fanuc"] and "motoman" in groups["Yaskawa"]
    assert "staubli_val3" in groups["Staubli"] and "kuka_krc4" in groups["KUKA"]
    assert sum(len(v) for v in groups.values()) == len(registry.discover())
    for i in registry.discover().values():
        d = i.to_dict()
        assert d["licence"] == "Apache-2.0" and d["validation"] in ("parsed", "generated only")
        assert set(d["capabilities"]) >= {"circular", "external_axes", "io", "stop"}


def test_vendored_files_keep_licence_headers_and_mark_modifications():
    assert (VENDOR / "LICENSE").read_text(encoding="utf-8").lstrip().startswith("Apache License")
    notice = (VENDOR / "NOTICE").read_text(encoding="utf-8")
    assert registry.VENDOR_COMMIT in notice and "Apache-2.0" in notice
    modified = []
    for p in sorted(VENDOR.glob("*.py")):
        head = p.read_text(encoding="utf-8", errors="replace")[:1200]
        assert "Licensed under the Apache License, Version 2.0" in head, p.name
        if "Modified by lithocam" in head:
            modified.append(p.name)
            assert p.name in notice
    assert sorted(modified) == sorted(["Motoman.py", "CLOOS.py", "Panasonic.py", "KUKA_IIWA.py",
                                       "KUKA_KRC2_CamRob.py", "KUKA_KRC2_CamRob_AvgSpeed.py"])
    readme = (Path(__file__).resolve().parents[2] / "README.md").read_text(encoding="utf-8")
    assert "robodk_postprocessors" in readme and "Apache-2.0" in readme


def test_parsed_posts_and_native_families():
    assert set(PARSED) >= {"universal_robots", "kuka_krc4", "abb_rapid_irc5", "fanuc_r30ia", "motoman",
                           "staubli_val3"}
    assert "kuka_custom" not in PARSED          # swaps A and C in LIN targets: the round trip fails
    assert set(registry.for_native("urscript")) >= {"universal_robots", "universal_robots_joints"}
    assert "kuka_krc4" in registry.for_native("krl") and "abb_rapid_irc5" in registry.for_native("rapid")
    assert all(registry.get(n).native is None for n in ("fanuc_r30ia", "motoman", "staubli_val3"))


# ---------------------------------------------------------------- every post
@pytest.mark.parametrize("name", ALL)
def test_every_post_runs_deterministic_and_locale_independent(name):
    recs = fixture()
    if not registry.get(name).capabilities.get("io"):
        # claim C3: a post without digital I/O refuses the I/O records (record 7 is the first io_set), never drops
        # them; the rest of the fixture must post
        with pytest.raises(ValueError, match=r"record 7 \(io_set\)"):
            posts_compat.post_program(recs, name, **opts(name))
        recs = [r for r in recs if r.kind not in ("io_set", "io_wait")]
    if not registry.get(name).capabilities.get("stop"):
        # claim C3: a post without a program stop refuses the operator stop of the manual tool change (record 10),
        # never a message while the robot runs on; the rest of the fixture must post
        assert name in NO_STOP
        # allen_bradley_logix5000 writes no comments: that refusal (wiresaw fixes 11) comes first, the stop's too
        with pytest.raises(ValueError, match=r"record 10 \(tool_change\) is an operator stop" if name not in
                           COMMENTLESS_POSTS else r"writes no comments \(every comment record is absent from the files it saves\), so the program cannot carry "
                 r"its payload and safety lines"):
            posts_compat.post_program(recs, name, **opts(name))
        recs = [r for r in recs if r.kind != "tool_change"]
    if name in COMMENTLESS_POSTS:
        # a post that writes no comments cannot carry the tool records' payload lines (wiresaw fixes 10/11): refused,
        # then the rest of the fixture (no tool record) must post
        with pytest.raises(ValueError, match=r"writes no comments .*\(tool T1 payload; tool T2 payload\)"):
            posts_compat.post_program(recs, name, **opts(name))
        recs = [r for r in recs if r.kind != "tool"]
    if name in XML_BAD:     # round 10: malformed XML is refused, never handed out
        with pytest.raises(ValueError, match=r"is not well-formed XML"):
            posts_compat.post_program(recs, name, **opts(name))
        return
    a = posts_compat.post_program(recs, name, **opts(name))
    b = posts_compat.post_program(recs, name, **opts(name))
    assert a.files and a.main in a.files
    assert a.files == b.files, "same records, different bytes"
    assert not [x for x in a.blocked if x.startswith("process") or "upload" in x], a.blocked
    with decimal_comma_locale() as comma:
        c = posts_compat.post_program(recs, name, **opts(name))
    assert c.files == a.files, "output depends on the locale (decimal comma: {})".format(comma)
    if registry.get(name).parser:
        assert a.readback == "PASS", a.readback
    else:
        assert a.readback == "none"


def test_the_posts_without_a_program_stop_are_these_four():
    assert sorted(n for n in ALL if not registry.get(n).capabilities.get("stop", True)) == NO_STOP


@pytest.mark.parametrize("name", NO_STOP)
@pytest.mark.parametrize("stop", [Rec("table", {"deg": 90.0}), Rec("pause", {"seconds": -1, "text": "check"})])
def test_an_operator_stop_on_a_post_without_a_program_stop_refuses_the_machine_post(name, stop):
    # claim C3: a message-only stop lets the robot run on while the operator turns the table: no machine post. A
    # SIMULATION ONLY program (name ..._SIMONLY) posts, with the warning
    recs = fixture()[:5] + [stop, Rec("end")]
    # allen_bradley_logix5000 writes no comments: that refusal comes first (wiresaw fixes 11), the stop's line too
    with pytest.raises(ValueError, match=r"record 5 \({}\) is an operator stop.*SIMULATION ONLY".format(stop.kind)
                       if name not in COMMENTLESS_POSTS else r"writes no comments \(every comment record is absent from the files it saves\), so the program cannot carry "
                 r"its payload and safety lines"):
        posts_compat.post_program(recs, name, **opts(name))
    warn = []
    sim = [Rec("start", {"name": "fixture_SIMONLY"})] + recs[1:]
    if name in COMMENTLESS_POSTS:
        # SIMULATION ONLY too: the post drops the stop's message and the tool's payload line, so the robot would run
        # on past the stop in the simulator as well: refused (wiresaw fixes 12), never posted without them
        with pytest.raises(ValueError, match=r"writes no comments .*tool T1 payload; (pause: check|table to 90.0 deg "
                                             r"by the operator)"):
            posts_compat.post_program(sim, name, warnings=warn, **opts(name))
        return
    r = posts_compat.post_program(sim, name, warnings=warn, **opts(name))
    assert r.files and any(w.startswith("SIMULATION ONLY: {} has no program stop".format(name)) for w in warn)
    # owner decision 2026-12-06: a post that loses a SIMULATION ONLY mark posts in folder mode, the others never do
    assert bool(r.sim_folder) == (name in SIM_MARK_LOST)
    if r.sim_folder:
        assert posts_compat.sim_folder_note(name, r.sim_folder) in warn


@pytest.mark.parametrize("name", PARSED)
def test_parsed_posts_round_trip_with_external_axis_and_base_frame(name):
    i = registry.get(name)
    if i.capabilities["external_axes"]:
        r = posts_compat.post_program(fixture(e1=True), name, **opts(name))
        assert r.readback == "PASS", r.readback
    B = np.diag([-1.0, -1.0, 1.0, 1.0])               # the UR controller base: base_link turned by pi about z
    r = posts_compat.post_program(fixture(), name, base_frame=B, **opts(name))
    assert r.readback == "PASS", r.readback


@pytest.mark.parametrize("name", sorted(registry.EXTERNAL_AXES))
def test_external_axis_posts_write_e1(name):
    r = posts_compat.post_program(fixture(e1=True), name, check=False, **opts(name))
    text = "\n".join(r.texts())
    e1 = [r.data["e1"] for r in fixture(e1=True) if r.kind in ("movej", "movel")]
    assert (e1[0], e1[-1]) == (38.5, 41.75)
    assert "38.5" in text and "41.75" in text, "E1 values missing"


def test_posts_without_external_axes_refuse_e1():
    for name in ("universal_robots", "staubli_val3", "motoman"):
        with pytest.raises(ValueError, match="external axes"):
            posts_compat.post_program(fixture(e1=True), name, **opts(name))


def test_round_trip_detects_a_changed_target():
    r = posts_compat.post_program(fixture(), "fanuc_r30ia")
    text = r.text().replace("J1=    5.730 deg", "J1=    5.830 deg")
    assert text != r.text()
    r.files[r.main] = text.encode("utf-8")
    ok, msg = parsers.roundtrip(fixture(), r, "fanuc_ls")
    assert not ok and "joints differ" in msg


def test_a_paged_krc4_program_is_refused_and_the_reason_names_the_pages():
    """BQS B5 (2026-12-05): KUKA_KRC4 splits a program over its 1400-line page limit into Main, Main1 called from
    MainMain; the main file holds the first page only, so the read-back fails (the plan is not posted) and says why."""
    q0 = [0.0, -1.5708, 1.5708, 0.0, 0.5, 0.0]
    recs = [Rec("start", {"name": "Main"})] + [Rec("movej", {"q": [q0[0] + 1e-4 * k] + q0[1:]}) for k in range(1500)]
    r = posts_compat.post_program(recs + [Rec("end")], "kuka_krc4")
    assert sorted(r.files) == ["Main.src", "Main1.src", "MainMain.src"] and r.main == "Main.src"
    assert r.readback.startswith("FAIL: ") and "motions read back, 1500 posted" in r.readback
    assert "pages Main.src, Main1.src called in order from MainMain.src" in r.readback
    short = posts_compat.post_program(recs[:101] + [Rec("end")], "kuka_krc4")
    assert short.readback == "PASS" and list(short.files) == ["Main.src"]


def test_a_paged_program_of_any_name_is_never_returned_as_a_program():
    """Audit 2026-12-05: a paged kuka_krc4 program named other than Main (here Relief) fails its read-back and names
    its own pages; posts_compat.write / write_files (and post.write, post.write_files) refuse it (ValueError)."""
    q0 = [0.0, -1.5708, 1.5708, 0.0, 0.5, 0.0]
    recs = ([Rec("start", {"name": "Relief"})] + [Rec("movej", {"q": [q0[0] + 1e-4 * k] + q0[1:]})
                                                  for k in range(1500)] + [Rec("end")])
    r = posts_compat.post_program(recs, "kuka_krc4")
    assert sorted(r.files) == ["Relief.src", "Relief1.src", "ReliefMain.src"] and r.main == "Relief.src"
    assert r.readback.startswith("FAIL: ")
    assert "pages Relief.src, Relief1.src called in order from ReliefMain.src" in r.readback
    for f in (posts_compat.write, posts_compat.write_files, post.write, post.write_files):
        # round 10: post.write posts plug-ins SIMULATION ONLY only; the SIMULATION ONLY pages carry no SIMULATION ONLY
        # line after the first page, so that refusal can come first
        with pytest.raises(ValueError, match="does not read back|keeps the SIMULATION ONLY marks on the head"):
            f(posts_compat.simulation_only(recs, "kuka_krc4"), "kuka_krc4")     # round 11: write SIM only too
    short = recs[:101] + [Rec("end")]
    short = posts_compat.simulation_only(short, "kuka_krc4")      # round 11: write hands out SIMULATION ONLY only
    assert posts_compat.write(short, "kuka_krc4") == posts_compat.post_program(short, "kuka_krc4").text()
    assert len(posts_compat.write_files(short, "kuka_krc4")) == 1


def test_check_false_never_hands_out_a_paged_or_unchecked_program(monkeypatch):
    """Audit 2026-12-05: check=False skips the parser read-back in post_program only (an inspection: the result is
    labelled 'none'). A paged program is FAIL whatever the check flag and the parser. write and write_files (and
    post.write, post.write_files) refuse check=False for a post with a parser, paged or not."""
    import dataclasses
    from lithocam.posts_compat import registry
    q0 = [0.0, -1.5708, 1.5708, 0.0, 0.5, 0.0]
    recs = ([Rec("start", {"name": "Relief"})] + [Rec("movej", {"q": [q0[0] + 1e-4 * k] + q0[1:]})
                                                  for k in range(1500)] + [Rec("end")])
    short = recs[:101] + [Rec("end")]
    r = posts_compat.post_program(recs, "kuka_krc4", check=False)
    assert r.readback.startswith("FAIL: the program is not complete in its main file")
    assert "pages Relief.src, Relief1.src called in order from ReliefMain.src" in r.readback
    assert posts_compat.post_program(short, "kuka_krc4", check=False).readback == "none"
    for f in (posts_compat.write, posts_compat.write_files, post.write, post.write_files):
        for rr in (recs, short):
            with pytest.raises(ValueError, match="only after its read-back"):     # round 10: post.write SIM only
                f(posts_compat.simulation_only(rr, "kuka_krc4"), "kuka_krc4", check=False)     # round 11
    # the same post without a parser (generated only): the paged program is still FAIL and refused
    info = dataclasses.replace(registry.get("kuka_krc4"), parser="")
    real_get = registry.get
    monkeypatch.setattr(registry, "get", lambda name: info if name == "kuka_krc4" else real_get(name))
    r = posts_compat.post_program(recs, "kuka_krc4")
    assert r.readback.startswith("FAIL: the program is not complete in its main file")
    for f in (posts_compat.write, posts_compat.write_files):     # round 11: SIM only; the pages' marks can refuse first
        with pytest.raises(ValueError, match="does not read back|keeps the SIMULATION ONLY marks on the head"):
            f(posts_compat.simulation_only(recs, "kuka_krc4"), "kuka_krc4", check=False)
    assert posts_compat.post_program(short, "kuka_krc4").readback == "none"


def test_a_post_without_a_read_back_is_refused_over_its_own_size_limit_or_when_it_pages(monkeypatch):
    """Owner rule C3 (2026-12-05): a generated-only post (no parser) is not read back, so a program over the post's
    own size limit (its MAX_LINES_X_PROG, PostResult.page_limit), paged or changed there, is refused. A post whose
    limit is unknown is refused when it writes more files for the program than for a two-motion one."""
    q0 = [0.0, -1.5708, 1.5708, 0.0, 0.5, 0.0]

    def recs(n):
        return ([Rec("start", {"name": "Relief"})] + [Rec("movej", {"q": [q0[0] + 1e-4 * k] + q0[1:]})
                                                      for k in range(n)] + [Rec("end")])
    r = posts_compat.post_program(recs(100), "otc")
    assert r.page_limit == 950 and r.readback == "none"
    r = posts_compat.post_program(recs(1250), "otc")                     # OTC.py pages at 950 lines
    assert r.readback.startswith("FAIL: the program is over the post's own size limit (MAX_LINES_X_PROG = 950 in "
                                 "OTC.py") and "pages or changes it there" in r.readback
    with pytest.raises(ValueError, match="does not read back"):
        posts_compat.write(posts_compat.simulation_only(recs(1250), "otc"), "otc")     # round 11: SIM only
    # round 10: universal_robots_sync writes malformed XML (refused); comau_c5g, no parser, 5000 lines, one file, stands in
    r = posts_compat.post_program(recs(5100), "comau_c5g")
    assert r.page_limit == 5000 and r.readback.startswith("FAIL: the program is over the post's own size limit")
    assert posts_compat.post_program(recs(100), "comau_c5g").readback == "none"
    # a post with no stated limit that writes a page file for a longer program (simulated): refused, limit unknown
    real = posts_compat.run_post

    def paging(info, rr, **o):
        res = real(info, rr, **o)
        if sum(1 for x in rr if x.kind == "movej") > 2:
            res.files["Relief2.prg"] = b"page 2"
        return res
    monkeypatch.setattr(posts_compat, "run_post", paging)
    r = posts_compat.post_program(recs(10), "yamaha")
    assert r.page_limit is None and r.readback.startswith("FAIL: the post yamaha writes 2 files") and \
        "size limit unknown" in r.readback
    assert posts_compat.post_program(recs(2), "yamaha").readback == "none"


def test_pulses_per_degree_must_be_given():
    with pytest.raises(ValueError, match="pulses_per_deg"):
        posts_compat.post_program(fixture(), "motoman")
    r = posts_compat.post_program(fixture(), "motoman", pulses_per_deg=PPD)
    got = [int(v) for v in re.search(r"C00000=([-\d,]+)", r.text()).group(1).split(",")]
    want = [math.degrees(q) * p for q, p in zip(fixture()[4].data["q"], PPD)]
    assert np.allclose(got, want, atol=0.5 + 1e-9)


def test_operator_stop_on_ur_posts_is_a_blocking_popup_not_halt():
    for name in [n for n in registry.for_native("urscript") if n not in XML_BAD]:     # round 10: malformed XML refused
        t = posts_compat.post_program(fixture(), name, check=False).text()
        assert "blocking=True" in t
        body = t[t.index("Put tool T2"):]
        assert "\n  halt()" not in body.split("set_tcp", 1)[0], name


# ---------------------------------------------------------------- against lithocam's own posts
def _close_pose(A, B, mm=0.01, deg=0.01):
    dp = np.linalg.norm(np.asarray(A)[:3, 3] - np.asarray(B)[:3, 3]) * 1000
    R = np.asarray(A)[:3, :3].T @ np.asarray(B)[:3, :3]
    dr = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))
    return dp <= mm and dr <= deg


def test_ur_post_matches_lithocam_urscript():
    recs = fixture()
    B = np.diag([-1.0, -1.0, 1.0, 1.0])
    own = post.write(recs, "urscript", base_frame=B, cut_motion="movep")
    plug = posts_compat.post_program(recs, "universal_robots", base_frame=B).text()
    # joint moves: lithocam's own URScript parser reads the plug-in post's movej targets
    own_q = post.joint_targets(own, "urscript")
    plug_q = post.joint_targets(plug, "urscript")
    movej = [k for k, r in enumerate(x for x in recs if x.kind in ("movej", "movel")) if r.kind == "movej"]
    assert len(plug_q) == len(movej)
    assert np.allclose(plug_q, [own_q[k] for k in movej], atol=1e-6)
    # linear moves: the controller-base poses of lithocam's movep equal the plug-in post's movel poses. A cut whose
    # previous target the writer does not know (here the first cut after the tool change) is posted movel(p[...]),
    # stopping exactly (post._ur_short_cuts): a pose target as well, compared the same way
    own_p = [parsers.rotvec_pose(*map(float, m.split(","))) for m in re.findall(r"(?:movep|movel)\(p\[([^\]]*)\]",
                                                                                   own)]
    plug_p = [e["pose"] for e in parsers.parse_urscript(plug) if e["kind"] == "movel"]
    assert len(own_p) == len(plug_p) == 4
    assert all(_close_pose(a, b) for a, b in zip(own_p, plug_p))


@pytest.mark.parametrize("dialect, name, kind", [("krl", "kuka_krc4", "krl"), ("rapid", "abb_rapid_irc5", "rapid")])
def test_kuka_and_abb_posts_match_lithocam(dialect, name, kind):
    recs = fixture(e1=True)
    own = post.write(recs, dialect)
    plug = posts_compat.post_program(recs, name).text()
    # joint targets with lithocam's own parser where the format matches (PTP {AXIS: ..}, MoveAbsJ [[..]])
    own_q = post.joint_targets(own, dialect)
    plug_q = post.joint_targets(plug, dialect)
    assert len(plug_q) == 2 and np.allclose(plug_q, [own_q[0], own_q[-1]], atol=1e-6)
    # every motion, in order: same kind, same joints or same pose (lithocam posts LIN / MoveL to the record pose)
    a = [e for e in parsers.parse(own, kind) if e["kind"].startswith("move")]
    b = [e for e in parsers.parse(plug, kind) if e["kind"].startswith("move")]
    assert [e["kind"] for e in a] == [e["kind"] for e in b]
    for x, y in zip(a, b):
        if x["pose"] is not None or y["pose"] is not None:
            assert _close_pose(x["pose"], y["pose"])
        else:
            assert np.allclose(x["q"], y["q"], atol=1e-6)
        assert x["e1"] == pytest.approx(y["e1"], abs=1e-4)
    # digital I/O in the same order
    io = lambda ev: [(e["kind"], e["port"], e["value"]) for e in ev if e["kind"] in ("do", "wait_di")]  # noqa
    assert io(parsers.parse(plug, kind)) == io(parsers.parse(own, kind)) == [("do", 2, True), ("wait_di", 3, True),
                                                                             ("do", 2, False)]


# ---------------------------------------------------------------- hooks into lithocam.post and the API
def test_post_write_and_extensions_reach_plugin_posts():
    recs = fixture()
    # round 10: a plug-in post writes SIMULATION ONLY records only, through post.write too
    for f, name in ((post.write, "fanuc_r30ia"), (post.write_files, "staubli_val3"), (post.write, "kuka_krc4")):
        with pytest.raises(ValueError, match="not yet verified for machine use"):
            f(recs, name)
    # folder-mode posts (fanuc_r30ia's 10-character name, Staubli start.pgx) hand out no text alone
    for f, name in ((post.write, "fanuc_r30ia"), (post.write_files, "staubli_val3")):
        with pytest.raises(ValueError, match="handed out only as a folder"):
            f(posts_compat.simulation_only(recs, name), name)
    assert post.EXTENSIONS["fanuc_r30ia"] == ".LS" and post.EXTENSIONS["krl"] == ".src"
    sim = posts_compat.simulation_only(recs, "kuka_krc4")
    assert np.allclose(post.joint_targets(post.write(sim, "kuka_krc4"), "kuka_krc4"),
                       [recs[4].data["q"], recs[-2].data["q"]], atol=1e-6)
    sim = posts_compat.simulation_only(recs, "yamaha")
    assert post.joint_targets(post.write(sim, "yamaha"), "yamaha") == []      # generated only: no parser
    with pytest.raises(ValueError, match="unknown dialect"):
        post.write(recs, "no_such_post")
    with pytest.raises(KeyError):
        post.EXTENSIONS["no_such_post"]


def test_api_lists_plugin_posts():
    pytest.importorskip("lithocam.studio.api")
    from lithocam.studio import api
    assert "fanuc_r30ia" not in api.dialects()
    assert "fanuc_r30ia" in api.dialects(plugins=True) and "urscript" in api.dialects(plugins=True)


@pytest.mark.parametrize("robot, plug, generated", [("ur10e", "universal_robots", "universal_robots_urp"),
                                                    ("kr120", "kuka_krc4", "kuka_custom")])
def test_api_posts_a_simulated_program_with_a_plugin_post(tmp_path, robot, plug, generated, monkeypatch):
    try:
        from lithocam.studio.core import lc  # noqa: F401
    except ImportError:
        pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE")
    import struct
    from lithocam.studio import api, program
    stl = tmp_path / "dome.stl"
    xs = np.linspace(-30.0, 30.0, 11)
    Z = lambda x, y: 12.0 * max(0.0, 1 - (x * x + y * y) / 900.0)   # noqa: E731
    tris = []
    for i in range(10):
        for j in range(10):
            a, b = (xs[i], xs[j], Z(xs[i], xs[j])), (xs[i + 1], xs[j], Z(xs[i + 1], xs[j]))
            c, d = (xs[i + 1], xs[j + 1], Z(xs[i + 1], xs[j + 1])), (xs[i], xs[j + 1], Z(xs[i], xs[j + 1]))
            tris += [(a, b, c), (a, c, d)]
    with open(stl, "wb") as f:
        f.write(b"\0" * 80 + struct.pack("<I", len(tris)))
        for t in tris:
            f.write(struct.pack("<12fH", 0, 0, 0, *[v for p in t for v in p], 0))
    s = api.Session(robot, material="granite")
    example_cable(s)        # EXAMPLE cable data (tests/cable_example.py)
    s.load_part(stl, stock_margin=3.0)
    s.set_work_frame([0.55, 0.15, 0.05] if robot == "ur10e" else [1.6, 0.0, 0.3])
    s.add_target("approach", joints=np.degrees(program.HOME[robot]).tolist())
    p = s.program("Main")
    p.add("set_tool", tool="W7")
    p.add("movej", target="approach", speed=20.0)
    p.add("raster", tool="W7", stepover=8.0, feed=600.0)
    p.add("movej", target="approach")
    assert s.simulate("Main").ok
    out = tmp_path / ("main" + post.EXTENSIONS[plug])
    # owner decision 2026-12-06: no plug-in post is verified for machine use; SIMULATION ONLY on request
    with pytest.raises(api.ApiError, match="not yet verified for machine use; SIMULATION ONLY available"):
        s.post("Main", plug, path=out, collisions=False, allow_no_collisions=True)
    assert not out.exists()
    text = s.post("Main", plug, path=out, collisions=False, allow_no_collisions=True,
                  simulation_only=True)                                                           # read-back must pass inside
    sim = tmp_path / ("main_SIMONLY" + post.EXTENSIONS[plug])          # SIMULATION ONLY files carry SIMONLY
    assert text.strip() and sim.read_bytes() == text.encode("utf-8") and not out.exists()
    with pytest.raises(api.ApiError, match="is for"):
        s.post("Main", "fanuc_r30ia", collisions=False, allow_no_collisions=True)
    with pytest.raises(api.ApiError, match="generated only"):
        s.post("Main", generated, collisions=False, allow_no_collisions=True)
    with pytest.raises(api.ApiError, match="not yet verified for machine use"):
        s.post("Main", generated, allow_generated_only=True, collisions=False, allow_no_collisions=True)
    assert s.post("Main", generated, allow_generated_only=True, collisions=False, allow_no_collisions=True,
                  simulation_only=True).strip()
    # audit 2026-12-05: a generated-only program that is paged (readback FAIL) is refused and writes no file
    real = posts_compat.post_program

    def paged(*a, **k):
        r = real(*a, **k)
        r.readback = "FAIL: the program is not complete in its main file; the plug-in post split the program"
        return r
    monkeypatch.setattr(posts_compat, "post_program", paged)
    out2 = tmp_path / ("gen" + post.EXTENSIONS[generated])
    with pytest.raises(api.ApiError, match="does not read back"):
        s.post("Main", generated, path=out2, allow_generated_only=True, collisions=False, allow_no_collisions=True,
               simulation_only=True)
    assert not out2.exists()
    # audit 2026-12-05 round 3: any exception from a post (here raised raw, past the posts_compat boundary) is an
    # ApiError with the reason, never a raw exception and never a file
    for exc in (IndexError("list index out of range"), PermissionError(32, "in use"), KeyError("k"), TypeError("t"),
                OSError("disk"), RuntimeError("r")):
        def crashes(*a, _e=exc, **k):
            raise _e
        monkeypatch.setattr(posts_compat, "post_program", crashes)
        with pytest.raises(api.ApiError, match=r"not posted \({}\)".format(generated)):
            s.post("Main", generated, path=out2, allow_generated_only=True, collisions=False, allow_no_collisions=True)
        assert not out2.exists()


# ---------------------------------------------------------------- sandbox and user posts
POST_HEADER = '''# Copyright 2026 test. SPDX-License-Identifier: Apache-2.0
LITHOCAM_POST_INFO = {"maker": "Test", "controller": "Test controller", "licence": "Apache-2.0",
                      "capabilities": {"external_axes": False}
}
from robodk import *

class RobotPost(object):
    PROG_EXT = "txt"
    def __init__(self, robotpost=None, robotname=None, robot_axes=6, **kwargs):
        self.PROG = ""
    def ProgStart(self, progname, new_page=False):
        self.PROG += "start %s\\n" % progname
    def ProgFinish(self, progname, new_page=False):
        self.PROG += "end\\n"
    def MoveJ(self, pose, joints, conf_RLF=None):
        self.PROG += "J %s\\n" % ",".join("%.4f" % j for j in joints)
    def MoveL(self, pose, joints, conf_RLF=None):
        self.PROG += "L %.3f %.3f %.3f\\n" % (pose[0, 3], pose[1, 3], pose[2, 3])
    def MoveC(self, *a): pass
    def setFrame(self, pose, frame_id=None, frame_name=None): pass
    def setTool(self, pose, tool_id=None, tool_name=None): pass
    def Pause(self, time_ms): self.PROG += "pause %.0f\\n" % (-1 if time_ms <= 0 else time_ms)   # -1: a program stop
    def setSpeed(self, v): pass
    def setSpeedJoints(self, v): pass
    def setAcceleration(self, v): pass
    def setAccelerationJoints(self, v): pass
    def setZoneData(self, z): pass
    def setDO(self, io_var, io_value): self.PROG += "DO %s %s\\n" % (io_var, io_value)
    def waitDI(self, io_var, io_value, timeout_ms=-1): self.PROG += "DI %s %s\\n" % (io_var, io_value)
    def RunCode(self, code, is_function_call=False): self.PROG += code + "\\n"
    def RunMessage(self, message, iscomment=False): self.PROG += "# " + message + "\\n"
'''


@pytest.fixture
def user_posts(tmp_path, monkeypatch):
    d = tmp_path / "posts"
    d.mkdir()
    monkeypatch.setenv("LITHOCAM_POSTS", str(d))
    yield d
    monkeypatch.delenv("LITHOCAM_POSTS")
    registry.discover(refresh=True)


def _save(body):
    return POST_HEADER + "    def ProgSave(self, folder, progname, ask_user=False, show_result=False):\n" + body


def test_user_post_from_folder_with_declared_metadata(user_posts):
    (user_posts / "my_ctrl.py").write_text(_save(
        "        with open(folder + '/' + progname + '.txt', 'w') as f:\n            f.write(self.PROG)\n"),
        encoding="utf-8")
    registry.discover(refresh=True)
    i = posts_compat.info("my_ctrl")
    assert (i.maker, i.controller, i.validation, i.extension) == ("Test", "Test controller", "generated only", "txt")
    t = post.write(posts_compat.simulation_only(fixture(), "my_ctrl"), "my_ctrl")      # round 10: SIMULATION ONLY
    assert t.startswith("start fixture_SIMONLY") and "J 5.7296,-68.7549" in t and "L 600.000 100.000 300.000" in t
    assert "DO 2 1" in t and "DI 3 1" in t and "pause 1500" in t and "pause -1" in t


def test_sandbox_blocks_processes_network_and_outside_writes(user_posts, tmp_path):
    outside = tmp_path / "outside.txt"
    (user_posts / "spawns.py").write_text(_save(
        "        import subprocess\n        subprocess.Popen(['notepad.exe', 'x'])\n"
        "        import os\n        os.startfile('x')\n"
        "        with open(folder + '/' + progname + '.txt', 'w') as f:\n            f.write(self.PROG)\n"),
        encoding="utf-8")
    (user_posts / "writes_out.py").write_text(_save(
        "        with open({!r}, 'w') as f:\n            f.write(self.PROG)\n".format(str(outside))), encoding="utf-8")
    (user_posts / "connects.py").write_text(_save(
        "        import socket\n        socket.create_connection(('127.0.0.1', 30002))\n"), encoding="utf-8")
    (user_posts / "dialog.py").write_text(_save("        getSaveFile(folder, progname)\n"), encoding="utf-8")
    registry.discover(refresh=True)
    r = posts_compat.post_program(fixture(), "spawns")
    assert any("notepad.exe" in b for b in r.blocked) and any("default application" in b for b in r.blocked)
    for name in ("writes_out", "connects", "dialog"):
        with pytest.raises(PostSandboxError) as e:
            posts_compat.post_program(fixture(), name)
        assert type(e.value) is PostSandboxError, (name, e.value)     # the sandbox's own refusal, from its process
    assert not outside.exists()


# ---------------------------------------------------------------- positioner fix 4: planned external axes, never a default
POS = {"e1": "positioner_tilt", "e2": "positioner_turn"}     # the roles a two-axis positioner station declares


def _two_axis():
    """The e1 fixture with E2 on every motion (a two-axis positioner: E1 tilt, E2 turn), the roles declared."""
    return [Rec(r.kind, dict(r.data, e2=-12.5 - 0.5 * k)) if r.kind in ("movej", "movel") else
            Rec("start", dict(r.data, axes=POS)) if r.kind == "start" else r
            for k, r in enumerate(fixture(e1=True))]


def test_a_motion_without_its_planned_external_axis_is_refused_never_written_as_zero():
    """Orchestrator ruling (fix 4): the adapter wrote E1 = 0.0 for a motion without e1 and dropped E2. Every motion of
    records that drive E1 (and E2) must carry the planned values; else the post is refused with the record."""
    recs = fixture(e1=True)
    k = next(i for i, r in enumerate(recs) if r.kind == "movel")
    recs[k] = Rec("movel", {a: b for a, b in recs[k].data.items() if a != "e1"})
    for name in ("kuka_krc4", "abb_rapid_irc5"):
        with pytest.raises(ValueError, match=r"record {} \(movel\): no E1 written".format(k)):
            posts_compat.post_program(recs, name, check=False, **opts(name))
    for dialect in ("krl", "rapid", "kuka_krc4"):
        with pytest.raises(ValueError, match="no E1 written"):      # a plug-in writes SIMULATION ONLY records only
            post.write(posts_compat.simulation_only(recs, dialect) if posts_compat.is_post(dialect) else recs, dialect)
    # a table driven as E1 with motions that carry no E1: refused too (the comment said "with the next motion")
    bare = [Rec("start", {"name": "t", "axes": {"e1": "turntable"}}), Rec("table", {"deg": 90.0, "driven": "e1"}),
            Rec("movej", {"q": [0.1, -1.2, 1.4, -0.2, 1.57, 0.3]}), Rec("end")]
    for dialect in ("krl", "kuka_krc4"):
        with pytest.raises(ValueError, match="no E1 written"):      # a plug-in writes SIMULATION ONLY records only
            post.write(posts_compat.simulation_only(bare, dialect) if posts_compat.is_post(dialect) else bare, dialect)
    two = _two_axis()
    two[k] = Rec("movel", {a: b for a, b in two[k].data.items() if a != "e2"})
    with pytest.raises(ValueError, match=r"record {} \(movel\): no E2 written".format(k)):
        posts_compat.post_program(two, "kuka_krc4", check=False)
    bad = fixture(e1=True)
    bad[k] = Rec("movel", dict(bad[k].data, e1=float("nan")))
    with pytest.raises(ValueError, match="not a finite number"):
        posts_compat.post_program(bad, "kuka_krc4", check=False)


def test_a_two_axis_program_posts_e2_on_every_motion():
    two = _two_axis()
    e2 = [r.data["e2"] for r in two if r.kind in ("movej", "movel")]
    text = "\n".join(posts_compat.post_program(two, "kuka_krc4", check=False).texts())
    for v in (e2[0], e2[-1]):
        assert "{:g}".format(v) in text, (v, "E2 dropped")


# ---------------------------------------------------------------- positioner fix 5: E2 and via points, never dropped
Q0 = [0.1, -1.2, 1.4, -0.2, 1.57, 0.3]


def _arc(**ax):
    """A two-axis program with a circular move: E1 / E2 at the movej, the movec end and its via point (EXAMPLE values)."""
    d = dict({"q": [0.15, -1.1, 1.3, -0.25, 1.55, 0.31], "pose": T(DOWN, [0.6, 0.2, 0.3]),
              "q_via": [0.12, -1.15, 1.35, -0.22, 1.56, 0.305], "pose_via": T(DOWN, [0.65, 0.15, 0.3]),
              "e1": 13.75, "e2": -7.25, "e1_via": 12.625, "e2_via": -5.375}, **ax)
    return [Rec("start", {"name": "arc", "axes": POS}),
            Rec("movej", {"q": Q0, "pose": T(DOWN, [0.6, 0.1, 0.4]), "e1": 11.25, "e2": -3.5}),
            Rec("movec", {k: v for k, v in d.items() if v is not None}), Rec("end")]


def _start(axes):
    return [Rec("start", {"name": "p", "axes": axes})] if axes is not None else []


def test_e2_only_and_via_only_records_are_refused_or_written_never_dropped():
    """Audit fix 4, item 3: post.external_axis_problems and adapter._n_ext looked at "e1" on a motion end only, so an E2
    with no E1, or axes written only at a via point, posted 6 axes with E2 dropped. Orchestrator ruling (fix 5): the role
    of E2 is declared, never inferred. Undeclared: refused naming Station.axes.e2 by every writer. Declared a positioner:
    every record carries E1 and E2 (via points their own). Declared the extruder: KRL and RAPID write it on every motion
    kind; URScript and the plug-in posts refuse it (no axis, or no E1 to write before it)."""
    e2 = Rec("movej", {"q": Q0, "pose": T(DOWN, [0.6, 0.1, 0.4]), "e2": 25.0})
    assert post.axes_used([e2]) == ("e2",)
    for axes in (None, {"e1": "turntable"}):                             # E2's role not declared
        recs = _start(axes) + [e2]
        assert post.external_axis_problems(recs) == [
            'E2 values are written, but no role is declared for E2: set Station.axes.e2 ("positioner_turn" or '
            '"extruder"), or the start record\'s axes']
        for dialect in ("krl", "rapid", "urscript", "kuka_krc4", "abb_rapid_irc5"):
            with pytest.raises(ValueError, match=r"no role is declared for E2: set Station\.axes\.e2"):
                post.write(posts_compat.simulation_only(recs, dialect) if posts_compat.is_post(dialect) else recs,
                           dialect)                                   # a plug-in writes SIMULATION ONLY records only
    ext = _start({"e2": "extruder"}) + [e2]
    assert post.external_axis_problems(ext) == []
    for dialect in ("krl", "rapid"):
        assert post.external_axes(post.write(ext, dialect), dialect, "E2") == [25.0], dialect
    assert post.external_axes(post.write([e2], "krl", axes={"e2": "extruder"}), "krl", "E2") == [25.0]   # the option
    with pytest.raises(ValueError, match="carry E2 values"):
        post.write(ext, "urscript")
    for name in ("kuka_krc4", "abb_rapid_irc5"):
        with pytest.raises(ValueError, match="E2 values and no E1"):
            posts_compat.post_program(ext, name, check=False)
    with pytest.raises(ValueError, match="the external axis roles differ"):          # two declarations that differ
        post.write(ext, "krl", axes=POS)
    with pytest.raises(ValueError, match=r"axes\.e2 = 'turn'"):
        post.write(_start({"e2": "turn"}) + [e2], "krl")
    with pytest.raises(ValueError, match="a positioner declares both"):
        post.write(_start({"e2": "positioner_turn"}) + [e2], "krl")
    # E2 written only at a via point of a positioner: every motion needs it
    via_e2 = _start(POS) + [
        Rec("movej", {"q": Q0, "e1": 10.0}),
        Rec("movec", {"q": Q0, "q_via": Q0, "pose": T(DOWN, [0.6, 0.2, 0.3]), "pose_via": T(DOWN, [0.65, 0.15, 0.3]),
                      "e1": 10.0, "e1_via": 10.0, "e2_via": 25.0})]
    assert post.axes_used(via_e2) == ("e1", "e2")
    assert post.external_axis_problems(via_e2) == [
        "record 1 (movej): no E2 written; the planned external axis value is needed, never a default",
        "record 2 (movec): no E2 written; the planned external axis value is needed, never a default"]
    # E1 written only at a via point: the end point needs it
    via_e1 = _start({"e1": "turntable"}) + [
        Rec("movec", {"q": Q0, "q_via": Q0, "pose": T(DOWN, [0.6, 0.2, 0.3]), "pose_via": T(DOWN, [0.65, 0.15, 0.3]),
                      "e1_via": 15.0})]
    assert post.axes_used(via_e1) == ("e1",)
    assert post.external_axis_problems(via_e1) == [
        "record 1 (movec): no E1 written; the planned external axis value is needed, never a default"]
    for recs, axis in ((via_e2, "E2"), (via_e1, "E1")):
        for name in ("kuka_krc4", "abb_rapid_irc5"):
            with pytest.raises(ValueError, match="no {} written".format(axis)):
                posts_compat.post_program(recs, name, check=False)


def test_a_two_axis_movec_posts_its_via_point_axes_and_refuses_a_missing_one():
    """Audit fix 4, items 3 and 4 (survivors post.py via loop dropped, adapter via without e2_via): a two-axis circular move
    posts E1 / E2 at its via point and its end; a via point missing either axis is refused naming the via point."""
    bare = [Rec("start", {"name": "arc"})] + _arc()[1:]                  # roles from the post option instead
    with pytest.raises(ValueError, match="no role is declared for E1"):
        posts_compat.post_program(bare, "kuka_krc4", check=False)
    assert "-5.375" in "\n".join(posts_compat.post_program(bare, "kuka_krc4", check=False, axes=POS).texts())
    for name in ("kuka_krc4", "abb_rapid_irc5"):
        text = "\n".join(posts_compat.post_program(_arc(), name, check=False).texts())
        for v in (11.25, -3.5, 13.75, -7.25, 12.625, -5.375):
            assert "{:g}".format(v) in text, (name, v, "axis value dropped")
        for gone, axis in (("e1_via", "E1"), ("e2_via", "E2")):
            with pytest.raises(ValueError, match=r"record 2 via point \(movec\): no {} written".format(axis)):
                posts_compat.post_program(_arc(**{gone: None}), name, check=False)
    # the native writers write no circular move: refused, never dropped (KRL wrote the program without it)
    for dialect in ("krl", "rapid", "urscript"):
        with pytest.raises(ValueError, match="circular move"):
            post.write(_arc(), dialect)
def _keeps_open(tail):
    return _save("        self._fh = open(folder + '/' + progname + '.txt', 'w')\n"
                 "        self._fh.write(self.PROG)\n        self._fh.flush()\n" + tail)


def test_any_exception_in_a_post_is_a_refusal_and_leaves_no_file_anywhere(user_posts, tmp_path, monkeypatch):
    """Audit 2026-12-05 round 3: staubli_s6 at 3000 moves failed with its program files open, and the temp folder
    cleanup raised PermissionError (WinError 32) on Windows, leaving Mainrelief.dtx, .pjx and start.pgx in
    %TEMP%/lithocam_post_*; gsk at 999, 1050 and 3000 moves raised a raw IndexError. Every exception from a post is
    PostFailed (a PostSandboxError and a ValueError) with the reason, files the post left open are closed, and the
    sandbox folder is removed: the temp folder is listed empty after each run, failed or not."""
    import tempfile
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp))
    bodies = {"open_index": _keeps_open("        [][1]\n"),
              "open_perm": _keeps_open("        raise PermissionError(13, 'denied')\n"),
              "open_key": _keeps_open("        {}['x']\n"),
              "open_exit": _keeps_open("        raise SystemExit(3)\n"),
              "gz_open": _save("        import gzip\n        self._gz = gzip.open(folder + '/p.gz', 'wt')\n"
                               "        self._gz.write(self.PROG)\n        raise IndexError('gz')\n")}
    for name, body in bodies.items():
        (user_posts / (name + ".py")).write_text(body, encoding="utf-8")
    (user_posts / "open_ok.py").write_text(_keeps_open(""), encoding="utf-8")     # posts, handle left open
    registry.discover(refresh=True)
    for name in bodies:
        for f in (posts_compat.post_program, posts_compat.write, post.write, post.write_files):
            with pytest.raises(posts_compat.PostFailed, match="not posted") as e:     # round 10: post.write SIM only
                f(fixture() if f is posts_compat.post_program else posts_compat.simulation_only(fixture(), name),
                  name)                                       # round 11: write hands out SIMULATION ONLY only
            assert isinstance(e.value, ValueError) and isinstance(e.value, PostSandboxError)
            assert list(tmp.iterdir()) == [], (name, list(tmp.rglob("*")))
        with pytest.raises(posts_compat.PostFailed, match="not posted"):     # the sandbox boundary itself
            posts_compat.run_post(registry.get(name), fixture())
        assert list(tmp.iterdir()) == []
    assert "IndexError: list index out of range" in str(pytest.raises(
        ValueError, posts_compat.post_program, fixture(), "open_index").value)
    r = posts_compat.post_program(fixture(), "open_ok")
    assert r.text().startswith("start fixture") and list(tmp.iterdir()) == []
    # the vendored posts of the audit: refused with the reason, nothing left in the temp folder
    q0 = [0.0, -1.5708, 1.5708, 0.0, 0.5, 0.0]
    for name, n in (("staubli_s6", 3000), ("gsk", 999), ("gsk", 1050), ("gsk", 3000)):
        recs = ([Rec("start", {"name": "Mainrelief"})] + [Rec("movej", {"q": [q0[0] + 1e-4 * k] + q0[1:]})
                                                          for k in range(n)] + [Rec("end")])
        with pytest.raises(posts_compat.PostFailed, match=r"not posted.*{}".format(name)):
            posts_compat.post_program(recs, name)
        assert list(tmp.iterdir()) == [], (name, n, list(tmp.rglob("*")))


OPENS = {   # every way a post can open a file for writing; {p} is the path (audit 2026-12-05 round 4)
    "io": "import io\n        self._f = io.open({p}, 'w')\n",
    "_io": "import _io\n        self._f = _io.open({p}, 'w')\n",
    "fileio": "import io\n        self._f = io.FileIO({p}, 'w')\n",
    "path": "import pathlib\n        self._f = pathlib.Path({p}).open('w')\n",
    "path_text": "import pathlib\n        pathlib.Path({p}).write_text('x')\n        self._f = pathlib.Path({p}).open('a')\n",
    "path_touch": "import pathlib\n        pathlib.Path({p}).touch()\n        self._f = None\n",
    "codecs": "import codecs\n        self._f = codecs.open({p}, 'w', 'utf-8')\n        self._f.write('x')\n",
    "os_open": "import os\n        self._f = os.open({p}, os.O_WRONLY | os.O_CREAT)\n        os.write(self._f, b'x')\n",
    "os_fdopen": "import os\n        self._f = os.fdopen(os.open({p}, os.O_WRONLY | os.O_CREAT), 'w')\n",
    "builtins": "import builtins\n        self._f = builtins.open({p}, 'w')\n",
    "gz_wb": "import gzip\n        self._f = gzip.open({p}, 'wb')\n        self._f.write(b'x')\n",
    "gz_file": "import gzip\n        self._f = gzip.GzipFile({p}, 'wb')\n        self._f.write(b'x')\n",
    "read_only": "import os\n        self._f = os.open({p}, os.O_WRONLY | os.O_CREAT, 0o444)\n        os.write(self._f, b'x')\n"
                 "        os.close(self._f)\n",
}


def test_every_way_to_open_a_file_is_guarded_and_closed(user_posts, tmp_path, monkeypatch):
    """Audit 2026-12-05 round 4: the sandbox tracked builtin open and gzip only. A post that opened its file with
    io.open, pathlib.Path.open, codecs.open or os.open and then failed kept the handle, and its folder stayed in
    %TEMP%; io.open wrote outside the post's folder unchecked. Every way (also _io, io.FileIO, os.fdopen, `import
    builtins`, gzip 'wb' and GzipFile, a read-only file) writes inside the folder only, and the folder is removed."""
    import tempfile
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp))
    outside = tmp_path / "outside.txt"
    for name, body in OPENS.items():
        (user_posts / ("in_" + name + ".py")).write_text(_save(
            "        " + body.format(p="folder + '/p.txt'") + "        raise IndexError('{}')\n".format(name)),
            encoding="utf-8")
        (user_posts / ("out_" + name + ".py")).write_text(_save(
            "        " + body.format(p=repr(str(outside))) +
            "        with open(folder + '/' + progname + '.txt', 'w') as f:\n            f.write(self.PROG)\n"),
            encoding="utf-8")
    (user_posts / "uses_tempfile.py").write_text(_save(
        "        import tempfile\n        tempfile.mkstemp()\n"), encoding="utf-8")
    registry.discover(refresh=True)
    for name in OPENS:
        with pytest.raises(posts_compat.PostFailed, match=r"IndexError: {}\)".format(name)):
            posts_compat.post_program(fixture(), "in_" + name)
        assert list(tmp.iterdir()) == [], (name, list(tmp.rglob("*")))
        with pytest.raises(PostSandboxError, match="outside its output folder"):
            posts_compat.post_program(fixture(), "out_" + name)
        assert not outside.exists() and list(tmp.iterdir()) == [], name
    with pytest.raises(PostSandboxError, match="tempfile"):
        posts_compat.post_program(fixture(), "uses_tempfile")
    assert list(tmp.iterdir()) == []


ESCAPES = {   # audit 2026-12-06 round 5: modules with their own way to a file wrote outside the folder; {p} the path
    "nt": "import os\n        m = __import__('nt' if os.name == 'nt' else 'posix')\n"
          "        fd = m.open({p}, m.O_WRONLY | m.O_CREAT)\n        m.write(fd, b'x')\n        m.close(fd)\n",
    "bz2": "import bz2\n        f = bz2.open({p}, 'wb')\n        f.write(b'x')\n        f.close()\n",
    "lzma": "import lzma\n        f = lzma.open({p}, 'wb')\n        f.write(b'x')\n        f.close()\n",
    "zipfile": "import zipfile\n        z = zipfile.ZipFile({p}, 'w')\n        z.writestr('a', 'x')\n        z.close()\n",
    "tarfile": "import tarfile\n        tarfile.open({p}, 'w').close()\n",
    "sqlite3": "import sqlite3\n        c = sqlite3.connect({p})\n        c.execute('create table t(x)')\n"
               "        c.commit()\n        c.close()\n",
    "logging": "import logging\n        h = logging.FileHandler({p})\n        h.emit(logging.makeLogRecord({{'msg': 'x'}}))\n"
               "        h.close()\n",
    "os_dup": "import os\n        fd = os.open(folder + '/d.txt', os.O_WRONLY | os.O_CREAT)\n        self._d = os.dup(fd)\n"
              "        f = open({p}, 'w')\n",
    "io_real": "import io\n        f = io._io.open({p}, 'w')\n        f.write('x')\n        f.close()\n",
    "codecs_real": "import codecs\n        f = codecs.builtins.open({p}, 'w')\n        f.write('x')\n        f.close()\n",
    "sys_modules": "import sys\n        f = sys.modules['io'].open({p}, 'w')\n        f.write('x')\n        f.close()\n",
    "os_sys": "import os\n        f = os.sys.modules['builtins'].open({p}, 'w')\n        f.write('x')\n        f.close()\n",
}


def test_no_post_reaches_a_file_outside_its_folder(user_posts, tmp_path, monkeypatch):
    """Round 7, decision 2: each way out of the round 5 audit (nt.open, bz2, lzma, zipfile, tarfile, sqlite3,
    logging.FileHandler, os.dup) and the real open kept by the stub modules (io._io, codecs.builtins, sys.modules,
    os.sys) tries to write outside the output folder. Each is refused, the target is never reached, and the run's
    temp tree is removed."""
    import tempfile
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp))
    outside = tmp_path / "outside.bin"
    for name, body in ESCAPES.items():
        (user_posts / ("esc_" + name + ".py")).write_text(_save(
            "        " + body.format(p=repr(str(outside))) +
            "        with open(folder + '/' + progname + '.txt', 'w') as f:\n            f.write(self.PROG)\n"),
            encoding="utf-8")
    registry.discover(refresh=True)
    for name in ESCAPES:
        why = {"os_dup": "the post called os.dup", "nt": "module '(nt|posix)' is not available to plug-in posts"}.get(
            name, "outside its output folder" if "_" in name else "module '{}' is not available".format(name))
        with pytest.raises(PostSandboxError, match=why) as e:
            posts_compat.post_program(fixture(), "esc_" + name)
        assert not outside.exists(), (name, str(e.value))
        assert list(tmp.iterdir()) == [], (name, list(tmp.rglob("*")))


def test_a_post_runs_in_its_own_process_with_a_minimal_environment(user_posts, tmp_path, monkeypatch):
    """Round 7, decision 2: the post's process has its own working and temp folder inside the run's tree, no user
    variables, and the files of its output folder are all lithocam reads. A post that does not finish is stopped
    and refused; the tree is removed in every case."""
    import tempfile
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp))
    monkeypatch.setenv("LITHOCAM_TEST_SECRET", "s3cret")
    (user_posts / "env.py").write_text(_save(
        "        import os\n        self.PROG += 'cwd %s\\n' % os.getcwd()\n"
        "        self.PROG += 'temp %s\\n' % os.environ.get('TEMP')\n"
        "        self.PROG += 'secret %s\\n' % os.environ.get('LITHOCAM_TEST_SECRET')\n"
        "        self.PROG += 'pid %s\\n' % os.getpid()\n"
        "        with open(folder + '/' + progname + '.txt', 'w') as f:\n            f.write(self.PROG)\n"),
        encoding="utf-8")
    (user_posts / "loops.py").write_text(_save("        while True:\n            pass\n"), encoding="utf-8")
    registry.discover(refresh=True)
    r = posts_compat.post_program(fixture(), "env")
    lines = dict(ln.split(" ", 1) for ln in r.text().splitlines() if ln.split(" ")[0] in ("cwd", "temp", "secret",
                                                                                            "pid"))
    assert lines["secret"] == "None" and int(lines["pid"]) != __import__("os").getpid()
    run = Path(lines["cwd"])
    assert run.name == "work" and run.parent.parent == tmp and lines["temp"] == str(run)
    assert list(r.files) == ["fixture.txt"] and list(tmp.iterdir()) == []
    with pytest.raises(posts_compat.PostFailed, match=r"did not finish in 3 s and was stopped"):
        posts_compat.post_program(fixture(), "loops", timeout_s=3)
    assert list(tmp.iterdir()) == []
    # a record the post cannot write comes back from the post's process as the same refusal, record and place
    with pytest.raises(post.RecordNotPosted, match=r"record 7 \(io_set\)") as e:
        posts_compat.post_program(fixture(), "aubo")
    assert (e.value.writer, e.value.index, e.value.kind) == ("aubo", 7, "io_set")
    assert list(tmp.iterdir()) == []


def test_vendored_posts_use_only_the_known_modules_and_file_calls():
    """Round 7, decision 2: a static check of the vendored posts. A new import or a new file call fails here until
    it is reviewed against the sandbox (posts_compat.adapter.Sandbox) and added to the known lists."""
    import re
    from lithocam.posts_compat import adapter
    known_modules = {"DobotDllType", "Tkinter", "atexit", "cgi", "com", "csv", "datetime", "ftplib", "glob", "gzip",
                     "html", "math", "numpy", "operator", "os", "pysftp", "re", "robodk", "robolink", "socket",
                     "static", "struct", "subprocess", "sys", "threading", "time", "tkFileDialog", "tkinter",
                     "unittest", "uuid"}
    known_calls = {"file", "glob.glob", "gzip.open", "io.TextIOWrapper", "open", "os.chdir", "os.getenv",
                   "os.listdir", "os.makedirs", "os.path.abspath", "os.path.basename", "os.path.dirname",
                   "os.path.exists", "os.path.getctime", "os.path.getmtime", "os.path.isdir", "os.path.isfile",
                   "os.path.normpath", "os.path.realpath", "os.path.split", "os.path.splitext", "os.remove",
                   "os.rename", "os.startfile", "subprocess.CalledProcessError", "subprocess.Popen",
                   "subprocess.check_output", "sys.exc_info"}
    imp = re.compile(r"^\s*(?:import\s+([\w\.]+(?:\s*,\s*[\w\.]+)*)|from\s+([\w\.]+)\s+import)", re.M)
    call = re.compile(r"\b((?:os|os\.path|gzip|io|codecs|shutil|pathlib|sys|subprocess|glob)\.\w+|open|file)\s*\(")
    mods, calls = set(), set()
    for f in sorted(adapter.VENDOR.glob("*.py")):
        t = f.read_text(encoding="utf-8", errors="replace")
        for m in imp.finditer(t):
            mods |= {n.strip().split(".")[0] for n in (m.group(1) or m.group(2)).split(",")}
        calls |= {m.group(1) for m in call.finditer(t)}
    assert mods == known_modules, (sorted(mods - known_modules), sorted(known_modules - mods))
    assert calls <= known_calls, sorted(calls - known_calls)
    assert not mods & adapter.Sandbox.DENY - {"pysftp", "DobotDllType"}, sorted(mods & adapter.Sandbox.DENY)


@pytest.mark.skipif(__import__("os").name != "nt", reason="Windows does not delete a file that is open")
def test_a_sandbox_folder_that_stays_is_a_refusal_naming_its_files(user_posts, tmp_path, monkeypatch):
    """Audit 2026-12-05 round 4 (mutation M06): a sandbox folder that cannot be removed (a handle still open) is a
    refusal naming the file, never a program handed out."""
    import tempfile
    from lithocam.posts_compat import adapter
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp))
    (user_posts / "keeps.py").write_text(_keeps_open(""), encoding="utf-8")
    registry.discover(refresh=True)
    # round 7: the post runs in its own process, which closes its handles as it ends; here lithocam's own reading
    # of the output folder keeps a handle open (another program holding a file has the same effect)
    held, real = [], adapter._collect

    def holds(out):
        held.append(open(out / "fixture.txt", "rb"))
        return real(out)
    monkeypatch.setattr(adapter, "_collect", holds)
    try:
        with pytest.raises(posts_compat.PostFailed,
                           match=r"could not be removed \(files still open: out/fixture.txt\)"):
            posts_compat.post_program(fixture(), "keeps")
    finally:
        for f in held:
            f.close()


def test_write_and_write_files_let_no_raw_exception_out(monkeypatch):
    """Audit 2026-12-05 round 4: posts_compat.write and write_files refuse any exception as PostFailed."""
    def crashes(*a, **k):
        raise KeyError("registry")
    monkeypatch.setattr(registry, "get", crashes)
    for f in (posts_compat.write, posts_compat.write_files):
        with pytest.raises(posts_compat.PostFailed, match=r"not posted \(kuka_krc4\): KeyError"):
            f(fixture(), "kuka_krc4", check=False)


def test_a_read_back_parser_crash_is_a_refusal(monkeypatch):
    """Audit 2026-12-05 round 3: an exception in lithocam's own read-back of a post's program (not only in the post)
    is PostFailed with the reason; write and post.write refuse it as a ValueError."""
    def crashes(*a, **k):
        raise IndexError("parser index")
    monkeypatch.setattr(parsers, "roundtrip", crashes)
    with pytest.raises(posts_compat.PostFailed, match=r"not posted \(kuka_krc4\): IndexError: parser index"):
        posts_compat.post_program(fixture(), "kuka_krc4")
    for f in (posts_compat.write, post.write):      # round 10: post.write posts plug-ins SIMULATION ONLY only
        with pytest.raises(ValueError, match="IndexError"):
            f(posts_compat.simulation_only(fixture(), "kuka_krc4"), "kuka_krc4")


# ---------------------------------------------------------------- round 8: the parent is the authority
def _plain_save():
    return _save("        with open(folder + '/' + progname + '.txt', 'w') as f:\n            f.write(self.PROG)\n")


def test_the_parent_trusts_no_report_of_the_post_s_process(user_posts, tmp_path, monkeypatch):
    """Round 8, decision A: a post's process could overwrite result.json ({"ok": true, "codes": []}) and so pass a
    program whose code lines are comments. The parent computes the code lines, I/O calls, program name and size limit
    itself; a report that differs refuses, a file outside the output folder refuses, and a forged success never
    passes the code check."""
    import tempfile
    from lithocam.posts_compat import adapter
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp))
    (user_posts / "ok_post.py").write_text(_plain_save().replace('    PROG_EXT = "txt"\n', '    PROG_EXT = "txt"\n'
                                                                 '    MAX_LINES_X_PROG = 5000\n'), encoding="utf-8")
    (user_posts / "comments_code.py").write_text(_plain_save().replace(
        'self.PROG += code + "\\n"', 'self.PROG += "# " + code + "\\n"'), encoding="utf-8")
    registry.discover(refresh=True)
    recs = fixture()
    recs.insert(3, Rec("call", {"name": "MY_SUB"}))
    real = adapter._isolated

    def forging(**change):
        def run(root, request, timeout, name):
            meta = real(root, request, timeout, name)
            if "extra" in change:
                (root / "work" / "x.bin").write_bytes(b"x")
            return dict(meta, **{k: v for k, v in change.items() if k != "extra"})
        return run
    with monkeypatch.context() as mp:
        mp.setattr(adapter, "_isolated", forging(codes=[]))
        with pytest.raises(post.RecordNotPosted, match=r"record 3 \(call\) needs the code 'MY_SUB', and the post "
                                                       r"writes it only as a comment"):
            # declared, so the refusal is the post's comment-only call (paged round 8: undeclared calls refuse first)
            posts_compat.post_program(recs, "comments_code", routines={"MY_SUB": []})
    for change, why in (({"codes": []}, "other code lines"), ({"io_calls": []}, "other I/O calls"),
                        ({"name": "Other"}, "other program name"), ({"page_limit": 7}, "other size limit"),
                        ({"extra": True}, "files lithocam did not expect: work/x.bin")):
        with monkeypatch.context() as mp:
            mp.setattr(adapter, "_isolated", forging(**change))
            with pytest.raises(posts_compat.PostFailed, match=why):
                posts_compat.post_program(recs, "ok_post", routines={"MY_SUB": []})    # declared (paged round 8)
        assert list(tmp.iterdir()) == [], change
    r = posts_compat.post_program(recs, "ok_post", routines={"MY_SUB": []})   # the same run, not forged, posts
    assert r.page_limit == 5000 and "MY_SUB" in r.text() and r.io_calls == [("setDO", 2, True), ("waitDI", 3, True), ("setDO", 2, False)]
    # a real forge from inside the post: whatever the guard does, the program is refused
    (user_posts / "forges.py").write_text(_save(
        "        import os, json\n"
        "        root = os.path.dirname(folder)\n"
        "        with open(folder + '/' + progname + '.txt', 'w') as f:\n            f.write(self.PROG)\n"
        "        fd = os.path.os.open(root + '/result.json', os.O_WRONLY | os.O_CREAT | os.O_TRUNC)\n"
        "        os.write(fd, json.dumps({'ok': True, 'codes': [], 'io_calls': [], 'warnings': [], 'log': [],\n"
        "                                 'blocked': [], 'name': progname, 'page_limit': None}).encode())\n"
        "        os.close(fd)\n        os._exit(0)\n").replace('self.PROG += code + "\\n"',
                                                          'self.PROG += "# " + code + "\\n"'), encoding="utf-8")
    registry.discover(refresh=True)
    with pytest.raises((ValueError, PostSandboxError)):
        posts_compat.post_program(recs, "forges")
    assert list(tmp.iterdir()) == []


def test_a_modified_vendored_post_or_robodk_is_refused_with_the_reason(tmp_path, monkeypatch):
    """Round 8, decision B: every vendored post and robodk.py is pinned by SHA-256 (vendor/SHA256SUMS). A modified
    or unpinned file is refused naming it; the pinned copy posts."""
    import dataclasses
    import hashlib
    import shutil
    from lithocam.posts_compat import adapter
    pins = adapter._pins()
    assert sorted(pins) == sorted(p.name for p in VENDOR.glob("*.py"))
    assert all(hashlib.sha256((VENDOR / n).read_bytes()).hexdigest() == h for n, h in pins.items())
    copy = tmp_path / "vendor"
    shutil.copytree(VENDOR, copy)
    monkeypatch.setattr(adapter, "VENDOR", copy)
    monkeypatch.setattr(adapter, "PINS", copy / "SHA256SUMS")
    info = dataclasses.replace(registry.get("kuka_krc4"), path=copy / "KUKA_KRC4.py")
    assert posts_compat.run_post(info, fixture()).files
    with open(copy / "KUKA_KRC4.py", "ab") as f:
        f.write(b"\n# changed\n")
    with pytest.raises(posts_compat.PostFailed, match=r"the vendored file KUKA_KRC4.py is modified \(SHA-256"):
        posts_compat.run_post(info, fixture())
    shutil.copy(VENDOR / "KUKA_KRC4.py", copy / "KUKA_KRC4.py")
    with open(copy / "robodk.py", "ab") as f:
        f.write(b"\n# changed\n")
    with pytest.raises(posts_compat.PostFailed, match=r"robodk.py is modified"):
        posts_compat.run_post(info, fixture())
    shutil.copy(VENDOR / "robodk.py", copy / "robodk.py")
    (copy / "SHA256SUMS").write_text("\n".join(ln for ln in (copy / "SHA256SUMS").read_text().splitlines()
                                               if "KUKA_KRC4.py" not in ln) + "\n")
    with pytest.raises(posts_compat.PostFailed, match=r"KUKA_KRC4.py is not pinned"):
        posts_compat.run_post(info, fixture())


def test_plug_in_identifiers_are_ascii_comments_are_logged_and_files_are_checked(user_posts):
    """Round 8, item 1: plug-in posts wrote a call 'pièce' and an I/O name '出1' as they were, transliterated
    comments without a warning, and fanuc_r30ia saved raw UTF-8 Main.LS. Identifiers refuse, each changed comment is
    logged, and every text file of a plug-in post must be ASCII with one kind of line end."""
    for name in ("kuka_krc4", "fanuc_r30ia"):
        recs = fixture()
        recs.insert(3, Rec("call", {"name": "pi\u00e8ce"}))
        # the shared call-name rule (post.check_call_names) refuses it first (merge 2026-12-06)
        with pytest.raises(post.RecordNotPosted, match=r"record 3 \(call\) names ''pièce'' is not a routine name"):
            posts_compat.post_program(recs, name)
        recs = fixture()
        recs[7] = Rec("io_set", {"port": "\u51fa1", "value": True})
        with pytest.raises(post.RecordNotPosted, match=r"record 7 \(io_set\) has the I/O name '出1'"):
            posts_compat.post_program(recs, name)
    recs = fixture()
    recs[1] = Rec("comment", {"text": "90\u00b0 caf\u00e9"})
    r = posts_compat.post_program(recs, "kuka_krc4")
    assert "comment written in ASCII for kuka_krc4: '90° café' as '90deg cafe'" in r.warnings
    (user_posts / "writes_utf8.py").write_text(_plain_save().replace(
        'self.PROG += "start %s\\n" % progname', 'self.PROG += "start %s \u00e9\\n" % progname'), encoding="utf-8")
    (user_posts / "mixed_eol.py").write_text(_plain_save().replace(
        'self.PROG += "end\\n"', 'self.PROG += "end\\r\\n"'), encoding="utf-8")
    registry.discover(refresh=True)
    with pytest.raises(ValueError, match=r"fixture.txt: byte \d+ \(line 1\) is not ASCII; the plug-in post "
                                         r"writes_utf8 needs ASCII"):
        posts_compat.post_program(fixture(), "writes_utf8")
    with pytest.raises(ValueError, match=r"fixture.txt: mixed line ends"):
        posts_compat.post_program(fixture(), "mixed_eol")
    # an XML file may start with the UTF-8 byte order mark (staubli_s6 writes its SRS files so); nothing else
    from lithocam.posts_compat import adapter
    adapter._check_bytes({"a.pgx": b"\xef\xbb\xbf<?xml version='1.0'?>\n<a/>\n"}, "t")
    for data in (b"\xef\xbb\xbfDEF a()\n", b"\xef\xbb\xbf<?xml?>\n<a>\xc3\xa9</a>\n"):
        with pytest.raises(ValueError, match="is not ASCII"):
            adapter._check_bytes({"a.pgx": data}, "t")


def test_plug_in_waits_calls_and_linear_moves_are_posted_or_refused(user_posts):
    """Round 8, item 3 (claim C3): a timed pause on a post without Pause() was dropped with a warning, pause(0) was
    dropped, a call record bypassed the code check (written as '# MY_SUB' and accepted), and a movel without a pose
    became a joint move. Each refuses, naming the record."""
    (user_posts / "no_pause.py").write_text(_plain_save().replace("    def Pause(self, time_ms):",
                                                                  "    def NoPause(self, time_ms):"), encoding="utf-8")
    (user_posts / "ok_post.py").write_text(_plain_save(), encoding="utf-8")
    (user_posts / "comments_code.py").write_text(_plain_save().replace(
        'self.PROG += code + "\\n"', 'self.PROG += "# " + code + "\\n"'), encoding="utf-8")
    registry.discover(refresh=True)
    base = [r for r in fixture() if r.kind not in ("dwell", "tool_change")]
    for rec, name, why in ((Rec("pause", {"seconds": 2.0}), "no_pause", "is a wait of 2 s, and the post has no "
                                                                        r"Pause\(\)"),
                           (Rec("dwell", {"seconds": 1.5}), "no_pause", r"is a wait of 1.5 s, and the post has no"),
                           (Rec("pause", {"seconds": 0.0}), "ok_post", "is a wait of 0 s; a plug-in post's "
                                                                       r"Pause\(0\) is an operator stop"),
                           (Rec("call", {"name": "MY_SUB"}), "comments_code", "needs the code 'MY_SUB', and the post "
                                                                              "writes it only as a comment")):
        recs = list(base)
        recs.insert(5, rec)
        with pytest.raises(post.RecordNotPosted, match=r"record 5 \({}\) {}".format(rec.kind, why)):
            # MY_SUB declared (paged round 8: an undeclared call refuses first, before the post's own rule)
            posts_compat.post_program(recs, name, routines={"MY_SUB": []})
    recs = list(base)
    recs.insert(5, Rec("pause", {"seconds": 2.0}))
    recs.insert(6, Rec("call", {"name": "MY_SUB"}))
    t = posts_compat.post_program(recs, "ok_post", routines={"MY_SUB": []}).text()       # declared (paged round 8)
    assert "pause 2000" in t and "\nMY_SUB\n" in t
    for name in ("ok_post", "kuka_krc4", "abb_rapid_irc5"):
        recs = fixture()
        recs[5] = Rec("movel", {k: v for k, v in recs[5].data.items() if k != "pose"})
        with pytest.raises(post.RecordNotPosted, match=r"record 5 \(movel\) is a linear move without a TCP pose"):
            posts_compat.post_program(recs, name)