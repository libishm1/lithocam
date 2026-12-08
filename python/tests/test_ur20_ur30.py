# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""UR20 and UR30 cells (cells/ur20.*, cells/ur30.*, written by cells/make_cells.py from Universal_Robots_ROS2_Description
commit 0eb1a861f7772fceb38510d90fa2f98ec668070c).

- forward kinematics of the shipped URDF against the upstream chain, built here the way urdf/ur_macro.xacro builds it
  (base_link -> base_link_inertia -> six joints -> flange -> tool0) from the upstream yaml numbers copied below;
- the DH tables against the same numbers and against the URDF in the controller base frame;
- closed-form IK round trips, lithocam's own collision and display shapes (no UR file in the repository; UR's meshes
  only from the user's cache, tools/fetch_ur_meshes.py), Tesseract cell, studio pick, URScript post with banners.

UPSTREAM_KIN is a copy of config/<robot>/default_kinematics.yaml lines 2-43 (the test does not import make_cells, so
the generator is checked against an independent copy). With LITHOCAM_UR_DESCRIPTION naming a local clone of the
upstream package, the copy itself is checked against the clone's yaml text (read as text, nothing run)."""
import math
import os
import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from cable_example import example_cable  # noqa: E402
from lithocam import ratecheck, urcal  # noqa: E402
from lithocam.studio import analytic_ik, program  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CELLS = ROOT / "cells"
ROBOTS = ("ur20", "ur30")

# config/<robot>/default_kinematics.yaml, commit 0eb1a86: link -> (x, y, z, roll, pitch, yaw)
_COMMON = {
    "shoulder": (0, 0, 0.23630000000000001, -0, 0, -0),
    "upper_arm": (0, 0, 0, 1.570796327, 0, -0),
    "wrist_2": (0, -0.1593, -3.2672976162492252e-11, 1.570796327, 0, -0),
    "wrist_3": (0, 0.15429999999999999, -3.1647459019915597e-11, 1.5707963265897931, 3.1415926535897931,
                3.1415926535897931),
}
UPSTREAM_KIN = {
    "ur20": dict(_COMMON, forearm=(-0.86199999999999999, 0, 0, -0, 0, -0),
                 wrist_1=(-0.72870000000000001, 0, 0.20100000000000001, -0, 0, -0)),
    "ur30": dict(_COMMON, forearm=(-0.63700000000000001, 0, 0, -0, 0, -0),
                 wrist_1=(-0.50370000000000004, 0, 0.20100000000000001, -0, 0, -0)),
}
# config/<robot>/joint_limits.yaml (deg, deg/s): (min, max, velocity) per joint
UPSTREAM_LIMITS = [(-360, 360, 120), (-360, 360, 120), (-180, 180, 150), (-360, 360, 210), (-360, 360, 210),
                   (-360, 360, 210)]
# URSim e-Series 5.26.3 image, /ursim/.urcontrol/urcontrol.conf.UR20 and .UR30 [DH], read 2026-12-07
URSIM_DH = {"ur20": ([0.0, -0.862, -0.7287, 0.0, 0.0, 0.0], [0.2363, 0.0, 0.0, 0.201, 0.1593, 0.1543]),
            "ur30": ([0.0, -0.637, -0.5037, 0.0, 0.0, 0.0], [0.2363, 0.0, 0.0, 0.201, 0.1593, 0.1543])}
URSIM_ALPHA = [1.570796327, 0, 0, 1.570796327, -1.570796327, 0]
LINKS = ["shoulder", "upper_arm", "forearm", "wrist_1", "wrist_2", "wrist_3"]


def _rpy(r, p, y):
    """URDF rpy: fixed axes x, y, z (R = Rz(y) Ry(p) Rx(r)), written out here, not the studio's helper."""
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _T(x=0, y=0, z=0, r=0, p=0, yw=0):
    T = np.eye(4)
    T[:3, :3] = _rpy(r, p, yw)
    T[:3, 3] = (x, y, z)
    return T


def _rotz(q):
    return _T(yw=q)


def upstream_frames(robot, q):
    """{link: 4x4 in base_link} of the upstream ur_macro.xacro chain at joints q."""
    k = UPSTREAM_KIN[robot]
    T = _T(yw=math.pi)                                   # base_link -> base_link_inertia, ur_macro.xacro line 315
    out = {}
    for name, qi in zip(LINKS, q):
        T = T @ _T(*k[name]) @ _rotz(qi)                 # joint origin (lines 320-380), axis z
        out[name + "_link"] = T
    T = T @ _T(r=0, p=-math.pi / 2, yw=-math.pi / 2)     # wrist_3 -> flange, line 423
    T = T @ _T(r=math.pi / 2, p=0, yw=math.pi / 2)       # flange -> tool0, line 472
    out["tool0"] = T
    return out


@pytest.mark.parametrize("name", ROBOTS)
def test_fk_equals_the_upstream_chain(name):
    """Every link frame and tool0 of cells/<name>.urdf equal the upstream chain at 14 poses (home, zero, 12 random
    within the limits) to 1e-12 m and 1e-12 in the rotation matrix: the folded base turn and the flange/tool0 pair
    are exact."""
    robot = program.load_robot(name)
    Q = [np.zeros(6), np.asarray(program.HOME[name])] + list(
        np.random.default_rng(7).uniform(robot.lower, robot.upper, (12, 6)))
    for q in Q:
        got = robot.link_transforms(q)
        want = upstream_frames(name, q)
        for link, W in want.items():
            G = got[link]
            assert np.max(np.abs(G[:3, 3] - W[:3, 3])) < 1e-12, (name, link, q)
            assert np.max(np.abs(G[:3, :3] - W[:3, :3])) < 1e-12, (name, link, q)


@pytest.mark.parametrize("name", ROBOTS)
def test_urdf_limits_are_upstream_and_no_ur_file_is_used(name):
    """Limits as upstream; the cell holds lithocam's own cylinders and boxes only (no mesh file of any kind) and no
    UR20/UR30 mesh folder is in the repository (UR's Graphical Documentation terms, owner 2026-12-07)."""
    robot = program.load_robot(name)
    lo, hi = np.degrees(robot.lower), np.degrees(robot.upper)
    for i, (a, b, v) in enumerate(UPSTREAM_LIMITS):
        assert abs(lo[i] - a) < 1e-4 and abs(hi[i] - b) < 1e-4, (name, i)
    vel = ratecheck.robot_limits(name).velocity
    assert np.allclose(np.degrees(vel), [v for _, _, v in UPSTREAM_LIMITS], atol=1e-4)
    text = (CELLS / (name + ".urdf")).read_text(encoding="utf-8")
    assert "<mesh" not in text and "filename=" not in text
    for link in [n + "_link" for n in ["base"] + LINKS]:
        body = re.search(r'<link name="{}">(.*?)</link>'.format(link), text).group(1)
        assert body.count("<collision>") == body.count("<visual>") >= 1, link
    for robot_dir in ROBOTS:
        assert not (CELLS / "meshes" / robot_dir).exists(), robot_dir

@pytest.mark.parametrize("name", ROBOTS)
def test_dh_tables_match_upstream_and_ursim_and_the_urdf(name):
    """urcal.UR_DH equals the URSim [DH] numbers; the DH chain of the controller (URSim alpha) equals the URDF tool0
    in the controller base frame (program.CONTROLLER_BASE) to 1e-9 m and 1e-9 (the URDF's 1.570796327 rad roll is not
    pi/2: 2e-10 rad apart)."""
    dh = urcal.UR_DH[name]
    a, d = URSIM_DH[name]
    assert dh["a"] == a and dh["d"] == d
    k = UPSTREAM_KIN[name]
    assert d[0] == k["shoulder"][2] and a[1] == k["forearm"][0] and a[2] == k["wrist_1"][0]
    assert d[3] == k["wrist_1"][2] and d[4] == -k["wrist_2"][1] and d[5] == k["wrist_3"][1]
    ctrl = urcal.DH.of({"a": a, "d": d, "alpha": URSIM_ALPHA, "theta": [0.0] * 6})
    robot = program.load_robot(name)
    B = np.linalg.inv(program.CONTROLLER_BASE[name])
    for q in np.random.default_rng(3).uniform(-math.pi, math.pi, (20, 6)):
        T = B @ robot.link_transforms(q)["tool0"]
        F = ctrl.fk(q)
        assert np.max(np.abs(T[:3, 3] - F[:3, 3])) < 1e-9 and np.max(np.abs(T[:3, :3] - F[:3, :3])) < 1e-9


@pytest.mark.parametrize("name", ROBOTS)
def test_closed_form_ik_round_trips(name):
    """The UR closed form classifies the chain; 2000 poses: every branch reaches the pose (URDF FK) within 1e-6 mm and
    1e-9, and one branch is the joint vector the pose came from."""
    robot = program.load_robot(name)
    ik = analytic_ik.AnalyticIK(robot)
    assert ik.kind == "ur"
    Q = np.random.default_rng(21).uniform(np.maximum(robot.lower, -math.pi), np.minimum(robot.upper, math.pi),
                                          (2000, 6))
    T = ik.fk(Q)
    S, ok = ik.solve(T)
    assert ok.sum(axis=1).min() >= 2
    F = ik.fk(np.where(ok[..., None], S, 0.0).reshape(-1, 6)).reshape(len(T), 8, 4, 4)
    assert np.linalg.norm(F[..., :3, 3] - T[:, None, :3, 3], axis=-1)[ok].max() * 1000 < 1e-6
    assert np.linalg.norm(F[..., :3, :3] - T[:, None, :3, :3], axis=(-2, -1))[ok].max() < 1e-9
    d = np.abs(np.remainder(S - Q[:, None, :] + math.pi, 2 * math.pi) - math.pi).max(axis=2)
    assert np.all(np.where(ok, d, np.inf).min(axis=1) < 1e-7)


@pytest.fixture
def no_ur_cache(tmp_path, monkeypatch):
    """An empty lithocam data cache: the studio draws the cell's own shapes."""
    from lithocam import ur_meshes
    monkeypatch.setenv("LITHOCAM_DATA", str(tmp_path))
    ur_meshes._VERIFIED.clear()
    yield tmp_path
    ur_meshes._VERIFIED.clear()


@pytest.mark.parametrize("name", ROBOTS)
def test_own_shapes_draw_and_the_cell_loads(name, no_ur_cache):
    """Without fetched UR meshes every arm link draws its primitives; the Tesseract cell loads and the home pose is
    free of self-collision."""
    from lithocam.studio.view3d import link_meshes
    robot = program.load_robot(name)
    for link in ["base_link"] + [n + "_link" for n in LINKS]:
        vs = robot.visuals[link]
        assert vs and all(v.mesh is None and (v.box or v.cylinder) for v in vs), link
    assert len(link_meshes(robot)) >= 7
    pytest.importorskip("tesseract_robotics")
    from lithocam.robot import Cell
    c = Cell(name)
    assert not c.in_collision(np.asarray(program.HOME[name]))


def _shapes(name):
    """{link: [("cyl", centre, axis, r, half) | ("box", centre, half)]} read from the URDF collision elements."""
    root = ET.parse(CELLS / (name + ".urdf")).getroot()
    out = {}
    for link in root.findall("link"):
        for c in link.findall("collision"):
            o = c.find("origin")
            xyz = np.array([float(v) for v in o.get("xyz").split()])
            R = _rpy(*[float(v) for v in o.get("rpy").split()])
            g = c.find("geometry")
            if g.find("cylinder") is not None:
                cy = g.find("cylinder")
                out.setdefault(link.get("name"), []).append(
                    ("cyl", xyz, R[:, 2], float(cy.get("radius")), float(cy.get("length")) / 2))
            else:
                assert np.allclose(R, np.eye(3))
                out.setdefault(link.get("name"), []).append(
                    ("box", xyz, np.array([float(v) for v in g.find("box").get("size").split()]) / 2))
    return out


def _inside(p, s):
    if s[0] == "box":
        return np.all(np.abs(p - s[1]) <= s[2] + 1e-12, axis=1)
    _, c, u, r, h = s
    t = (p - c) @ u
    return (np.abs(t) <= h + 1e-12) & (np.linalg.norm((p - c) - np.outer(t, u), axis=1) <= r + 1e-12)


@pytest.mark.parametrize("name", ROBOTS)
def test_own_shapes_enclose_ur_meshes_when_fetched(name):
    """With UR's meshes in the user's cache (tools/fetch_ur_meshes.py): every collision STL vertex and triangle
    centre and every visual vertex, in the link frame (ur_meshes.OFFSETS), lies at least 9 mm inside the link's
    shapes in 26 directions (the base mounting face z < 0 and the flange face z > 0 of wrist_3_link excepted)."""
    from lithocam import ur_meshes, viz
    from lithocam.studio.kinematics import transform
    if not ur_meshes.present():
        pytest.skip("UR meshes not fetched (tools/fetch_ur_meshes.py)")
    shapes = _shapes(name)
    dirs = np.array([d for d in np.ndindex(3, 3, 3) if d != (1, 1, 1)], float) - 1
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    for link, (_stem, xyz, rpy) in ur_meshes.OFFSETS.items():
        T = transform(xyz, rpy)
        tris = viz.read_stl(str(ur_meshes.mesh_file(name, link, "collision"))).reshape(-1, 3, 3)
        pts = [tris.reshape(-1, 3), tris.mean(axis=1)]
        pts += [t.reshape(-1, 3) for t, _ in viz.read_dae(str(ur_meshes.mesh_file(name, link, "visual")))]
        p = np.concatenate(pts) @ T[:3, :3].T + T[:3, 3]
        for d in dirs:
            q = p + 0.009 * d
            ok = np.zeros(len(q), bool)
            for s in shapes[link]:
                ok |= _inside(q, s)
            if link == "base_link":
                ok |= q[:, 2] < 0
            if link == "wrist_3_link":
                ok |= q[:, 2] > 0
            assert ok.all(), (name, link, p[~ok][:3])


@pytest.mark.parametrize("name", ROBOTS)
def test_studio_draws_fetched_meshes(name):
    """With UR's meshes in the user's cache, the arm links draw UR's visual COLLADA files at the upstream offsets;
    the cell file and its collision shapes are unchanged."""
    from lithocam import ur_meshes
    if not ur_meshes.present():
        pytest.skip("UR meshes not fetched (tools/fetch_ur_meshes.py)")
    robot = program.load_robot(name)
    for link in ur_meshes.OFFSETS:
        (v,) = robot.visuals[link]
        assert v.mesh and Path(v.mesh).is_file() and v.mesh.endswith(".dae")
        assert Path(v.mesh).resolve().is_relative_to(ur_meshes.cache_root().resolve())
    assert "<mesh" not in (CELLS / (name + ".urdf")).read_text(encoding="utf-8")


def test_fetch_refuses_without_the_terms_and_on_a_wrong_file(tmp_path):
    """No --accept-ur-terms: PermissionError with UR's notice. A local copy with one wrong file: ValueError naming it,
    nothing written."""
    from lithocam import ur_meshes
    with pytest.raises(PermissionError, match="Graphical Documentation"):
        ur_meshes.fetch(False, from_local=str(tmp_path))
    src = tmp_path / "src"
    for path, _size, _digest in ur_meshes.FILES:
        (src / path).parent.mkdir(parents=True, exist_ok=True)
        (src / path).write_bytes(b"not the file")
    dest = tmp_path / "dest"
    with pytest.raises(ValueError, match="nothing written") as e:
        ur_meshes.fetch(True, from_local=str(src), dest=dest)
    assert "meshes/ur20/collision/base.stl" in str(e.value).replace("\\", "/")
    assert not dest.exists()
    assert not ur_meshes.present(dest)


@pytest.mark.skipif(not os.environ.get("LITHOCAM_UR_DESCRIPTION"), reason="no local upstream clone named")
def test_fetch_from_a_local_clone(tmp_path):
    """With LITHOCAM_UR_DESCRIPTION = a clone of Universal_Robots_ROS2_Description at the pinned commit, the fetch
    copies every pinned file (CRLF checkouts accepted) and present() then holds."""
    from lithocam import ur_meshes
    dest = ur_meshes.fetch(True, from_local=os.environ["LITHOCAM_UR_DESCRIPTION"], dest=tmp_path / "c", log=lambda s: 0)
    assert ur_meshes.present(dest)

@pytest.mark.parametrize("name", ROBOTS)
def test_studio_picks_the_robot(name):
    """The robot list holds it; picking it loads its chain, its display shapes (or fetched meshes) and its home pose."""
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from lithocam.studio import app as A
    from lithocam.studio.view3d import link_meshes
    w = A.Studio()
    try:
        i = w.robot_panel.combo.findData(name)
        assert i >= 0 and w.robot_panel.combo.itemText(i) == program.ROBOTS[name][0]
        w._set_robot(name)
        assert w.station.robot == name and w.robot.dof == 6
        assert w.robot_panel.combo.currentData() == name
        assert np.allclose(w.robot.upper, program.load_robot(name).upper)
        assert len(link_meshes(w.robot)) >= 7
        assert w.station.work_xyz == [0.7, 0.0, 0.0]
    finally:
        w.close()

def _studio_for(name):
    pytest.importorskip("PySide6")
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from lithocam.studio import app as A
    w = A.Studio()
    w._set_robot(name)
    return w


@pytest.mark.parametrize("name", ROBOTS)
def test_studio_shows_ur_copyright_only_with_fetched_meshes(name, tmp_path, monkeypatch):
    """UR terms 1.4.3: the studio shows UR's copyright line while fetched UR meshes are drawn, and not when it draws
    its own Apache-2.0 shapes. The fetched cache here is a fake folder: no UR file is copied (a marker file stands for
    the SHA-256 check, which is replaced for this test only; the studio skips a visual file that is missing)."""
    from lithocam import ur_meshes
    from lithocam.studio import program as P
    monkeypatch.setenv("LITHOCAM_DATA", str(tmp_path))
    ur_meshes._VERIFIED.clear()
    w = _studio_for(name)
    try:
        assert not w.ur_credit.isVisibleTo(w)                       # empty cache: own shapes, no line
        assert not ur_meshes.shown(name)
        assert ur_meshes.COPYRIGHT_LINE == ("\u00a9 2023 Universal Robots A/S. Use hereof is subject to Universal "
                                            "Robots A/S\u2019 Terms and Conditions for Use of Graphical Documentation.")
        marker = ur_meshes.cache_root() / "FAKE_FETCHED"
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("fake cache for the test, no UR file", encoding="utf-8")
        monkeypatch.setattr(ur_meshes, "present", lambda root=None: (ur_meshes.cache_root() / "FAKE_FETCHED").is_file())
        w._set_robot(name)
        assert w.ur_credit.isVisibleTo(w)
        assert w.ur_credit.text() == ur_meshes.COPYRIGHT_LINE
        assert w.ur_credit.palette().windowText().color().alpha() == 255   # palette colour: readable in both themes
        w._set_robot("ur10e")                                    # a robot with no UR meshes: line gone
        assert not w.ur_credit.isVisibleTo(w)
        w._set_robot(name)
        assert w.ur_credit.isVisibleTo(w)
        marker.unlink()                                          # cache gone: own shapes again
        w._set_robot(name)
        assert not w.ur_credit.isVisibleTo(w)
    finally:
        w.close()
        ur_meshes._VERIFIED.clear()


def _dome(name, d):
    from lithocam.studio import api
    from test_studio_api import write_dome_stl
    stl = os.path.join(d, "dome.stl")
    write_dome_stl(stl)
    s = api.Session(name, material="granite")
    s.load_part(stl, stock_margin=3.0)
    s.set_work_frame([0.55, 0.15, 0.05])
    s.add_target("approach", joints=np.degrees(program.HOME[name]).tolist())
    p = s.program("Main")
    p.add("set_tool", tool="W7")
    p.add("movej", target="approach", speed=20.0)
    p.add("raster", tool="W7", stepover=8.0, feed=600.0)
    p.add("movej", target="approach")
    return example_cable(s)


@pytest.mark.parametrize("name", ROBOTS)
def test_urscript_post_of_the_dome(name):
    """The studio dome demo posts SIMULATION ONLY with the alpha banner; the read-back gate passed (post returns);
    every movep pose is the controller-base pose of its planned joints (URDF FK through CONTROLLER_BASE)."""
    with tempfile.TemporaryDirectory() as d:
        s = _dome(name, d)
        r = s.simulate("Main", collisions=False)
        assert r.ok, r.errors
        text = s.post("Main", "urscript", allow_no_collisions=True, sim_only=True)
    assert "def Main_SIMONLY():" in text and "SIMULATION ONLY" in text and "ALPHA" in text
    # F4 and the model minimum (URSim 2026-12-07): no r = 0 movep is left (every cut stop is a movel to its pose)
    assert not re.search(r"^\s*movep\(.*r=0\.0000\)", text, re.M)
    assert "stop: movel" in text
    assert program.post_options(name, "urscript")["movep_min_step_m"] == 120e-6
    robot = program.load_robot(name)
    B = np.linalg.inv(program.CONTROLLER_BASE[name])
    tcp = None
    n = 0
    for line in text.splitlines():
        m = re.match(r"\s*set_tcp\(p\[([^\]]+)\]\)", line)
        if m:
            v = [float(x) for x in m.group(1).split(",")]
            assert v[3:] == [0.0, 0.0, 0.0], line       # W7: no tool turn
            tcp = np.eye(4)
            tcp[:3, 3] = v[:3]
            continue
        m = re.match(r"\s*movep\(p\[([^\]]+)\].*# q \[([^\]]+)\]", line)
        if m:
            p = [float(x) for x in m.group(1).split(",")]
            q = [float(x) for x in m.group(2).split(",")]
            T = B @ robot.link_transforms(q)["tool0"] @ tcp
            assert np.max(np.abs(T[:3, 3] - p[:3])) < 5e-6, line
            n += 1
    assert n > 100


def test_movep_minimum_is_per_model():
    """The UR20/UR30 minimum (120 um, measured on URSim 5.26.3) refuses a 110 um movep step the UR10e minimum
    (100 um) lets through; the source names the measurement."""
    from lithocam import post
    text = ("def t():\n  movel(p[0.5, 0, 0.05, 0, 3.141592, 0], a=0.5, v=0.01, r=0)\n"
            "  movep(p[0.50011, 0, 0.05, 0, 3.141592, 0], a=0.5, v=0.01, r=0)\nend\n")
    assert post.ur_short_movep(text) == []
    for name in ROBOTS:
        step, src = post.UR_MOVEP_MIN_STEP_BY_MODEL[name]
        assert step == 120e-6 and "URSim 5.26.3" in src and name.upper() in src
        bad = post.ur_short_movep(text, None, step, src)
        assert len(bad) == 1 and "110.0 um" in bad[0] and "minimum 120 um" in bad[0]
    assert post.UR_MOVEP_MIN_STEP_BY_MODEL["ur10e"][0] == post.UR_MOVEP_MIN_STEP_M == 100e-6
    assert "stop_motion" not in program.post_options("ur10e", "urscript")


@pytest.mark.skipif(not os.environ.get("LITHOCAM_UR_DESCRIPTION"), reason="no local upstream clone named")
@pytest.mark.parametrize("name", ROBOTS)
def test_the_copied_numbers_are_the_upstream_yaml(name):
    """With LITHOCAM_UR_DESCRIPTION = a clone of Universal_Robots_ROS2_Description, the yaml text holds the numbers
    copied above (read as text; the clone is data, nothing in it is run)."""
    root = Path(os.environ["LITHOCAM_UR_DESCRIPTION"])
    text = (root / "config" / name / "default_kinematics.yaml").read_text(encoding="utf-8")
    vals = {}
    cur = None
    for line in text.splitlines():
        m = re.match(r"^  (\w+):\s*$", line)
        if m:
            cur = m.group(1)
            vals[cur] = {}
            continue
        m = re.match(r"^    (x|y|z|roll|pitch|yaw):\s*(\S+)", line)
        if m and cur:
            vals[cur][m.group(1)] = float(m.group(2))
    for link, want in UPSTREAM_KIN[name].items():
        got = tuple(vals[link][k] for k in ("x", "y", "z", "roll", "pitch", "yaw"))
        assert got == tuple(float(x) for x in want), link
    lim = (root / "config" / name / "joint_limits.yaml").read_text(encoding="utf-8")
    pos = [float(x) for x in re.findall(r"max_position: !degrees\s+(\S+)", lim)]
    vel = [float(x) for x in re.findall(r"max_velocity: !degrees\s+(\S+)", lim)]
    assert pos == [b for _, b, _ in UPSTREAM_LIMITS] and vel == [v for _, _, v in UPSTREAM_LIMITS]
