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
from lithocam.posts_compat.adapter import PostSandboxError  # noqa: E402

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
    if e1:
        recs = [Rec(r.kind, dict(r.data, e1=37.5 + 0.25 * k) if r.kind in ("movej", "movel") else r.data)
                for k, r in enumerate(recs)]
    return recs


def opts(name):
    i = posts_compat.info(name)
    return {"pulses_per_deg": PPD} if i.capabilities.get("needs_pulses") else {}


ALL = registry.names()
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


def test_pulses_per_degree_must_be_given():
    with pytest.raises(ValueError, match="pulses_per_deg"):
        posts_compat.post_program(fixture(), "motoman")
    r = posts_compat.post_program(fixture(), "motoman", pulses_per_deg=PPD)
    got = [int(v) for v in re.search(r"C00000=([-\d,]+)", r.text()).group(1).split(",")]
    want = [math.degrees(q) * p for q, p in zip(fixture()[4].data["q"], PPD)]
    assert np.allclose(got, want, atol=0.5 + 1e-9)


def test_operator_stop_on_ur_posts_is_a_blocking_popup_not_halt():
    for name in registry.for_native("urscript"):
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
    # linear moves: the controller-base poses of lithocam's movep equal the plug-in post's movel poses
    own_p = [parsers.rotvec_pose(*map(float, m.split(","))) for m in re.findall(r"movep\(p\[([^\]]*)\]", own)]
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
    text = post.write(recs, "fanuc_r30ia")
    assert text.startswith("/PROG  fixture") and "/POS" in text
    assert post.EXTENSIONS["fanuc_r30ia"] == ".LS" and post.EXTENSIONS["krl"] == ".src"
    files = post.write_files(recs, "staubli_val3")
    assert len(files) > 3
    assert np.allclose(post.joint_targets(post.write(recs, "kuka_krc4"), "kuka_krc4"),
                       [recs[4].data["q"], recs[-2].data["q"]], atol=1e-6)
    assert post.joint_targets(post.write(recs, "yamaha"), "yamaha") == []      # generated only: no parser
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
def test_api_posts_a_simulated_program_with_a_plugin_post(tmp_path, robot, plug, generated):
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
    text = s.post("Main", plug, path=out, collisions=False, allow_no_collisions=True)                      # read-back must pass inside
    assert text.strip() and out.read_bytes() == text.encode("utf-8")
    with pytest.raises(api.ApiError, match="is for"):
        s.post("Main", "fanuc_r30ia", collisions=False, allow_no_collisions=True)
    with pytest.raises(api.ApiError, match="generated only"):
        s.post("Main", generated, collisions=False, allow_no_collisions=True)
    assert s.post("Main", generated, allow_generated_only=True, collisions=False, allow_no_collisions=True).strip()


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
    def Pause(self, time_ms): self.PROG += "pause %.0f\\n" % time_ms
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
    t = post.write(fixture(), "my_ctrl")
    assert t.startswith("start fixture") and "J 5.7296,-68.7549" in t and "L 600.000 100.000 300.000" in t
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
        with pytest.raises(PostSandboxError):
            posts_compat.post_program(fixture(), name)
    assert not outside.exists()
