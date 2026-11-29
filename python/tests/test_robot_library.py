# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Robot library (lithocam.robotlib): descriptors validate; the URDF-derived quantities reproduce the published
parameters of the shipped cells; FK/IK round trips and collision models of the vendored UR10e, KR120 and IRB 6700;
fetch, normalisation, registration and the linter on a synthetic library entry served from the vendored files; and,
with LITHOCAM_FETCH=1, a fetch of ten library robots from their repositories with lint and IK round trips."""
import json
import math
import os
import struct
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
from lithocam import robotlib  # noqa: E402
from lithocam.robotlib import lint as rlint  # noqa: E402
from lithocam.studio.kinematics import load_urdf, rotation_error  # noqa: E402

CELLS = Path(__file__).resolve().parents[2] / "cells"


# ---------------------------------------------------------------- descriptors
def test_every_descriptor_validates():
    ids = robotlib.ids()
    assert len(ids) >= 30
    for rid in ids:
        d = robotlib.get(rid)
        assert d["id"] == rid
        assert robotlib.validate(d) == [], rid


def test_descriptors_validate_with_jsonschema_too():
    jsonschema = pytest.importorskip("jsonschema")
    s = robotlib.schema()
    for rid in robotlib.ids():
        jsonschema.validate(robotlib.get(rid), s)


def test_validator_catches_broken_descriptors():
    d = robotlib.get(robotlib.ids()[0])
    bad = json.loads(json.dumps(d))
    bad["home"] = bad["home"][:-1]
    assert any("home" in e for e in robotlib.validate(bad))
    bad = json.loads(json.dumps(d))
    bad["source"]["commit"] = "main"
    assert robotlib.validate(bad)
    bad = json.loads(json.dumps(d))
    bad["licence"]["status"] = "check licence"
    assert any("redistributable" in e for e in robotlib.validate(bad))
    bad = json.loads(json.dumps(d))
    bad["extra"] = 1
    assert any("unknown key" in e for e in robotlib.validate(bad))


def test_library_covers_the_post_makers_with_open_models():
    makers = set(robotlib.makers())
    for m in ("ABB", "KUKA", "FANUC", "Yaskawa Motoman", "Staubli", "Universal Robots", "Mecademic",
              "Mitsubishi Electric", "Denso", "AUBO", "Dobot", "HIWIN", "Comau"):
        assert m in makers, m
    fams = {robotlib.get(r)["kinematics"]["family"] for r in robotlib.ids()}
    assert fams == {"opw", "ur", "generic"}
    # every robot pairs with at least one plug-in post that exists
    from lithocam import posts_compat
    names = set(posts_compat.names())
    for rid in robotlib.ids():
        c = robotlib.get(rid)["controller"]
        assert c["posts"] and set(c["posts"]) <= names and c["default_post"] in c["posts"], rid


def test_search_filters():
    assert {d["maker"] for d in robotlib.search(maker="FANUC")} == {"FANUC"}
    big = robotlib.search(payload_min=100)
    assert big and all(d["payload_kg"] >= 100 for d in big)
    far = robotlib.search(reach_min=3.0)
    assert far and all(d["reach_m"] >= 3.0 for d in far)
    assert all("staubli_val3" in d["controller"]["posts"] for d in robotlib.search(dialect="staubli_val3"))
    assert [d["id"] for d in robotlib.search(text="IRB 7600")] == ["abb_irb7600_150_350"]


def test_licence_status_and_redistribution_agree():
    for rid in robotlib.ids():
        lic = robotlib.get(rid)["licence"]
        assert lic["redistribute"] == (lic["status"] == "permissive"), rid


# ---------------------------------------------------------------- URDF-derived quantities against the shipped cells
@pytest.mark.parametrize("name,family,params,reach", [
    # cells/make_cells.py OPW tables (KR_OPW, IRB_OPW, KR_FORTEC) and UR DH parameters (UR)
    ("kr120", "opw", dict(a1=0.35, a2=0.041, b=0.0, c1=0.675, c2=1.15, c3=1.0, c4=0.215), 2.50),
    ("irb6700", "opw", dict(a1=0.32, a2=0.2, b=0.0, c1=0.78, c2=1.125, c3=1.1425, c4=0.2), 2.60),
    ("kr500_r2830_mt", "opw", dict(a1=0.5, a2=0.055, b=0.0, c1=1.045, c2=1.3, c3=1.025, c4=0.29), 2.826),
    ("ur10e", "ur", dict(d1=0.1807, a2=0.6127, a3=0.57155, d4=0.17415, d5=0.11985, d6=0.11655), None),
])
def test_family_parameters_and_reach_from_the_urdf(name, family, params, reach):
    arm = load_urdf(CELLS / (name + ".urdf"))
    fam, ik = robotlib.ik_family(arm)
    assert fam == family and ik is not None
    got = robotlib.kin_params(arm, fam)
    assert got == pytest.approx(params, abs=1e-6)
    if reach:                          # the designation's reach (R2500, 2.60, R2830) to the wrist centre
        assert robotlib.reach(arm, fam) == pytest.approx(reach, rel=0.005)
    home = np.array(robotlib.home_pose(arm, fam))
    assert np.all(home >= arm.lower) and np.all(home <= arm.upper)
    assert arm.tcp(home)[2, 3] > 0.2


# ---------------------------------------------------------------- offline fixtures: the vendored cells
@pytest.mark.parametrize("name", ["ur10e", "kr120", "irb6700"])
def test_vendored_fk_ik_round_trip(name):
    arm = load_urdf(CELLS / (name + ".urdf"))
    rng = np.random.default_rng(11)
    mid, half = (arm.lower + arm.upper) / 2, (arm.upper - arm.lower) / 2
    worst_p = worst_r = 0.0
    for _ in range(200):
        q = mid + rng.uniform(-0.8, 0.8, arm.dof) * np.minimum(half, math.pi)
        T = arm.tcp(q)
        qs, ok = robotlib.solve(arm, T, q + rng.normal(0, 0.1, arm.dof))
        assert ok
        T2 = arm.tcp(qs)
        worst_p = max(worst_p, float(np.linalg.norm(T2[:3, 3] - T[:3, 3])))
        worst_r = max(worst_r, float(np.linalg.norm(rotation_error(T2[:3, :3], T[:3, :3]))))
    assert worst_p < 1e-6 and worst_r < 1e-6


@pytest.mark.parametrize("name", ["ur10e", "kr120", "irb6700"])
def test_vendored_collision_models_present(name):
    import xml.etree.ElementTree as ET
    root = ET.parse(CELLS / (name + ".urdf")).getroot()
    arm = load_urdf(CELLS / (name + ".urdf"))
    moving = {j.child for j in arm.active} | {arm.active[0].parent}
    resolve = rlint.default_resolver(CELLS / (name + ".urdf"))
    for l in root.findall("link"):
        if l.get("name") in moving:
            m = l.find("collision/geometry/mesh")
            assert m is not None and resolve(m.get("filename")) is not None, l.get("name")
    findings = rlint.lint_file(CELLS / (name + ".urdf"))
    assert rlint.summary(findings)["error"] == 0, [f for f in findings if f.severity == "error"]


# ---------------------------------------------------------------- linter
def _stl(path, scale):
    tri = [(0, 0, 0), (scale, 0, 0), (0, scale, 0)]
    with open(path, "wb") as f:
        f.write(b"\0" * 80 + struct.pack("<I", 1) + struct.pack("<12fH", 0, 0, 1, *[c for p in tri for c in p], 0))


def test_linter_reports_the_paper_catalogue_and_lithocam_checks(tmp_path):
    codes = lambda text: {f.code for f in rlint.lint_text(text, rlint.default_resolver(tmp_path / "r.urdf"))}  # noqa
    assert codes("<robot name='x'><link") == {"U-F"}
    assert "U-B" in codes("<robot name='x'></robot>")
    assert "U-D" in codes("<robot><link name='a'/></robot>")
    assert "U-C" in codes("<robot name='x'><link name='a'/><link name='a'/></robot>")
    c = codes("<robot name='x'><link name='a'/><link name='b'/><joint name='j' type='revolute'><parent link='z'/>"
              "<child link='b'/><axis xyz='0 0 1'/><limit lower='1' upper='-1'/></joint></robot>")
    assert {"U-E", "U-A", "L-LIMIT-ORDER"} <= c
    _stl(tmp_path / "mm.stl", 900.0)          # a 0.9 m link written in millimetres
    _stl(tmp_path / "m.stl", 0.9)
    text = ("<robot name='x'><link name='a'><visual><geometry><mesh filename='m.stl'/></geometry></visual>"
            "<inertial><mass value='0'/><inertia ixx='0' iyy='1' izz='1' ixy='0' ixz='0' iyz='0'/></inertial></link>"
            "<link name='b'><visual><geometry><mesh filename='mm.stl'/></geometry></visual><collision><geometry>"
            "<mesh filename='mm.stl'/></geometry></collision></link><link name='c'><collision><geometry>"
            "<mesh filename='gone.stl'/></geometry></collision></link>"
            "<joint name='j1' type='fixed'><parent link='a'/><child link='b'/></joint>"
            "<joint name='j2' type='fixed'><parent link='b'/><child link='c'/></joint></robot>")
    fs = rlint.lint_text(text, rlint.default_resolver(tmp_path / "r.urdf"))
    got = {(f.code, f.where) for f in fs}
    assert ("U-NOCOLL", "a") in got and ("L-MASS", "a") in got and ("L-INERTIA-ZERO", "a") in got
    assert ("L-MESH-UNITS", "b") in got and ("L-MESH-MISSING", "c") in got
    assert all(f.source.startswith("Tola") for f in fs if f.code.startswith("U-"))


# ---------------------------------------------------------------- xacro subset
def test_xacro_lite_expands_properties_macros_includes_and_yaml(tmp_path):
    from lithocam.robotlib import xacro_lite
    pkg = tmp_path / "pkg"
    (pkg / "urdf").mkdir(parents=True)
    (pkg / "config").mkdir()
    (pkg / "config" / "lim.yaml").write_text("limits:\n  j1: 2.5\n", encoding="utf-8")
    (pkg / "urdf" / "macro.xacro").write_text(
        '<robot xmlns:xacro="http://ros.org/wiki/xacro"><xacro:property name="L" value="0.5"/>'
        '<xacro:macro name="arm" params="prefix up:=1 *extra">'
        '<link name="${prefix}base"/><link name="${prefix}l1"><xacro:insert_block name="extra"/></link>'
        '<joint name="${prefix}j1" type="revolute"><parent link="${prefix}base"/><child link="${prefix}l1"/>'
        '<origin xyz="0 0 ${L*2}" rpy="0 ${radians(90)} 0"/><axis xyz="0 0 ${up}"/>'
        '<limit lower="${-lim}" upper="${lim}" effort="1" velocity="1"/></joint>'
        '<xacro:if value="${up == 1}"><link name="${prefix}up"/></xacro:if>'
        '<xacro:unless value="${up == 1}"><link name="${prefix}down"/></xacro:unless></xacro:macro></robot>',
        encoding="utf-8")
    (pkg / "urdf" / "top.urdf.xacro").write_text(
        '<robot name="t" xmlns:xacro="http://www.ros.org/wiki/xacro"><xacro:arg name="p" default="a_"/>'
        '<xacro:include filename="$(find pkg)/urdf/macro.xacro"/>'
        '<xacro:property name="lim" value="${xacro.load_yaml(\'$(find pkg)/config/lim.yaml\')[\'limits\'][\'j1\']}"/>'
        '<xacro:arm prefix="$(arg p)"><visual><geometry><box size="1 1 1"/></geometry></visual></xacro:arm></robot>',
        encoding="utf-8")
    text, used = xacro_lite.expand_with_files(pkg / "urdf" / "top.urdf.xacro", {"pkg": pkg})
    import xml.etree.ElementTree as ET
    r = ET.fromstring(text)
    assert [l.get("name") for l in r.findall("link")] == ["a_base", "a_l1", "a_up"]
    j = r.find("joint")
    assert j.find("origin").get("xyz") == "0 0 1.0"
    assert float(j.find("origin").get("rpy").split()[1]) == pytest.approx(math.pi / 2)
    assert float(j.find("limit").get("upper")) == 2.5 and float(j.find("limit").get("lower")) == -2.5
    assert r.find("link/visual/geometry/box") is not None
    assert {p.name for p in used} == {"top.urdf.xacro", "macro.xacro", "lim.yaml"}
    with pytest.raises(xacro_lite.XacroError):
        xacro_lite.expand_with_files(pkg / "urdf" / "top.urdf.xacro", {})          # $(find pkg) unknown


# ---------------------------------------------------------------- a synthetic library entry, served offline
def _git_sha1(b):
    return robotlib.git_blob_sha1(b)


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    """A descriptor for the vendored KR120 (as if it lived in a repository), its files served from cells/."""
    import xml.etree.ElementTree as ET
    repo_files = {}
    urdf_text = (CELLS / "kr120.urdf").read_text(encoding="utf-8")
    root = ET.fromstring(urdf_text)
    files = [{"path": "cells/kr120.urdf", "size": len(urdf_text.encode()), "git_sha1": _git_sha1(urdf_text.encode())}]
    repo_files["cells/kr120.urdf"] = urdf_text.encode()
    for m in root.iter("mesh"):
        uri = m.get("filename")
        p = uri[len("package://"):]
        if p in repo_files:
            continue
        b = (CELLS.parent / p).read_bytes()
        repo_files[p] = b
        files.append({"path": p, "size": len(b), "git_sha1": _git_sha1(b), "uri": uri})
    arm = load_urdf(CELLS / "kr120.urdf")
    d = {"schema": "lithocam.robot/1", "id": "test_kr120", "name": "Test KR120", "maker": "KUKA", "payload_kg": 120,
         "reach_m": 2.5, "dof": 6,
         "source": {"repo": "https://github.com/example/cells", "commit": "0" * 40, "urdf": "cells/kr120.urdf",
                    "urdf_origin": "pre-generated by the source", "bytes": sum(f["size"] for f in files),
                    "files": files},
         "licence": {"spdx": "Apache-2.0", "status": "permissive", "package_xml": "test", "licence_file": "test",
                     "redistribute": True},
         "kinematics": {"family": "opw", "base_link": "base_link", "tip_link": "tool0",
                        "joints": [j.name for j in arm.active]},
         "joint_limits": [{"name": j.name, "lower": j.lower, "upper": j.upper, "velocity": None} for j in arm.active],
         "controller": {"family": "KUKA", "posts": ["kuka_krc4"], "native": "krl", "default_post": "kuka_krc4"},
         "base_frame": {"convention": "test"}, "home": robotlib.home_pose(arm, "opw"),
         "collision": {"meshes": "mesh", "links_with_collision": 7, "links_with_visual": 7},
         "validation": "descriptor"}
    assert robotlib.validate(d) == []
    desc = tmp_path / "descriptors"
    desc.mkdir()
    (desc / "test_kr120.json").write_text(json.dumps(d), encoding="utf-8")
    monkeypatch.setattr(robotlib, "DESCRIPTORS", desc)
    robotlib._load.cache_clear()
    monkeypatch.setenv("LITHOCAM_DATA", str(tmp_path / "cache"))
    # robotlib.cell adds the cache folder to TESSERACT_RESOURCE_PATH: give it back as it was (the tmp folder is gone
    # after the test; the shipped cells' own entry is added again by every lithocam.robot.Cell)
    tpath = os.environ.get("TESSERACT_RESOURCE_PATH")
    if tpath is None:
        monkeypatch.delenv("TESSERACT_RESOURCE_PATH", raising=False)
    else:
        monkeypatch.setenv("TESSERACT_RESOURCE_PATH", tpath)
    calls = []

    def get_fn(url):
        calls.append(url)
        return repo_files[url.split("/" + "0" * 40 + "/", 1)[1]]
    yield d, get_fn, calls
    robotlib._load.cache_clear()


def test_fetch_normalise_load_register_offline(synthetic):
    d, get_fn, calls = synthetic
    assert not robotlib.is_fetched("test_kr120")
    seen = []
    path = robotlib.fetch("test_kr120", get_fn=get_fn, progress=lambda a, b: seen.append((a, b)))
    assert path.is_file() and robotlib.is_fetched("test_kr120")
    assert seen[-1] == (d["source"]["bytes"], d["source"]["bytes"])
    n = len(calls)
    robotlib.fetch("test_kr120", get_fn=get_fn)          # cached files are checked, not downloaded again
    assert len(calls) == n
    # the normalised URDF loads in the studio model with the same kinematics as the cell
    arm = robotlib.load_robot("test_kr120")
    ref = load_urdf(CELLS / "kr120.urdf")
    q = np.radians([10, -80, 100, 20, 40, 30])
    assert np.allclose(arm.tcp(q), ref.tcp(q), atol=1e-12)
    assert robotlib.ik_family(arm)[0] == "opw"
    # every mesh of the normalised URDF resolves next to it, and the linter finds no error
    fs = robotlib.lint_robot("test_kr120")
    assert rlint.summary(fs)["error"] == 0, [f for f in fs if f.severity == "error"]
    root = robotlib.robot_dir("test_kr120")
    srdf = (root / "test_kr120.srdf").read_text(encoding="utf-8")
    assert 'chain base_link="base_link" tip_link="tool0"' in srdf and "package://lithocam_robot_test_kr120/test_kr120_plugins.yaml" in srdf
    assert "KDLInvKinChainLMA" in (root / "test_kr120_plugins.yaml").read_text(encoding="utf-8")
    # registration makes it a studio robot
    from lithocam.studio import program
    saved = (dict(program.ROBOTS), dict(program.HOME), dict(program.POST_OPTIONS))
    try:
        assert robotlib.register("test_kr120") == "test_kr120"
        assert program.ROBOTS["test_kr120"][2] == "krl"
        assert program.load_robot("test_kr120").dof == 6
        assert program.HOME["test_kr120"] == d["home"]
    finally:
        program.ROBOTS.clear(), program.ROBOTS.update(saved[0])
        program.HOME.clear(), program.HOME.update(saved[1])
        program.POST_OPTIONS.clear(), program.POST_OPTIONS.update(saved[2])


def test_fetch_rejects_a_changed_file_and_unclear_licences(synthetic, tmp_path):
    d, get_fn, _ = synthetic

    def tampered(url):
        b = get_fn(url)
        return b[:-1] + bytes([b[-1] ^ 1]) if url.endswith(".stl") else b
    with pytest.raises(IOError):
        robotlib.fetch("test_kr120", get_fn=tampered)
    d2 = json.loads(json.dumps(d))
    d2["licence"].update(status="check licence", redistribute=False)
    (robotlib.DESCRIPTORS / "test_kr120.json").write_text(json.dumps(d2), encoding="utf-8")
    robotlib._load.cache_clear()
    with pytest.raises(PermissionError):
        robotlib.fetch("test_kr120", get_fn=get_fn)
    assert robotlib.fetch("test_kr120", get_fn=get_fn, allow_unclear=True).is_file()


def test_synthetic_entry_loads_in_tesseract(synthetic):
    pytest.importorskip("tesseract_robotics", reason="tesseract-robotics not installed")
    d, get_fn, _ = synthetic
    robotlib.fetch("test_kr120", get_fn=get_fn)
    c = robotlib.cell("test_kr120")
    q = np.asarray(d["home"])
    assert c.joint_names == d["kinematics"]["joints"] and c.analytic is not None
    assert not c.in_collision(q)
    T = c.fk(q)
    assert any(np.allclose(s, q, atol=1e-6) for s in c.ik(T, q))


# ---------------------------------------------------------------- network: fetch ten library robots
FETCH = ["abb_irb1200_5_90", "kuka_kr6_r900_sixx", "fanuc_m20ia", "staubli_tx2_60", "ur5e", "motoman_mh5",
         "melfa_rv4fr", "mecademic_meca500_r3", "denso_vs060", "kuka_lbr_iiwa_14_r820"]


@pytest.mark.skipif(os.environ.get("LITHOCAM_FETCH") != "1", reason="network test: set LITHOCAM_FETCH=1")
@pytest.mark.parametrize("rid", FETCH)
def test_fetch_lint_and_ik_round_trip(rid):
    d = robotlib.get(rid)
    path = robotlib.fetch(rid)
    assert path.is_file()
    arm = robotlib.load_robot(rid)
    fam, _ = robotlib.ik_family(arm)
    assert fam == d["kinematics"]["family"] and [j.name for j in arm.active] == d["kinematics"]["joints"]
    assert robotlib.kin_params(arm, fam) == pytest.approx(d["kinematics"]["params"], abs=1e-6)
    fs = robotlib.lint_robot(rid)
    s = rlint.summary(fs)
    print("{} lint {}: {}".format(rid, s, sorted({f.code for f in fs if f.severity != "info"})))
    assert s["error"] == 0, [(f.code, f.where, f.message) for f in fs if f.severity == "error"]
    assert np.all(np.asarray(d["home"]) >= arm.lower - 1e-9) and np.all(np.asarray(d["home"]) <= arm.upper + 1e-9)
    rng = np.random.default_rng(5)
    mid, half = (arm.lower + arm.upper) / 2, np.minimum((arm.upper - arm.lower) / 2, math.pi)
    solved, worst = 0, 0.0
    for _ in range(100):
        q = mid + rng.uniform(-0.7, 0.7, arm.dof) * half
        T = arm.tcp(q)
        for attempt in range(6):
            qs, ok = robotlib.solve(arm, T, q + rng.normal(0, 0.05 * (attempt + 1), arm.dof))
            if ok:
                break
        if ok:
            solved += 1
            worst = max(worst, float(np.linalg.norm(arm.tcp(qs)[:3, 3] - T[:3, 3])))
    print("{} ({}): IK {}/100, worst position error {:.2e} m".format(rid, fam, solved, worst))
    assert solved >= (100 if fam != "generic" else 95) and worst < 1e-5
    try:
        import tesseract_robotics  # noqa: F401
    except ImportError:
        return
    c = robotlib.cell(rid)                       # Tesseract: collision meshes as convex hulls
    assert c.joint_names == d["kinematics"]["joints"]
    assert (c.analytic is not None) == (fam != "generic")
    names = [str(n) for n in c.env.getLinkNames()]
    with_coll = [n for n in names if len(c.env.getLink(n).collision) > 0]
    home = np.asarray(d["home"])
    print("{}: Tesseract links with collision geometry {}/{}, home in collision: {}".format(
        rid, len(with_coll), len(names), c.in_collision(home)))
    assert len(with_coll) >= d["collision"]["links_with_collision"] - 1
