# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Cell files generated from a machine chain: the URDF's forward kinematics equals the chain's, the stamp decides
when the files are written again, the SRDF excludes adjacent bodies, and a machine registers as a studio robot.

Every number in the chains built here is a TEST value. None describes a real machine."""
import json
import math
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from lithocam.machine import Chain, MachineError, MachineRefused, from_mill, urdf  # noqa: E402
from lithocam.studio.kinematics import load_urdf  # noqa: E402
from test_machine_chain import SRC, o, saw_dict, wire_dict  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def bodied_saw_dict():
    """The test saw with a body on the bridge, the ram and the tilt link, and a cutting disc on the tilt link."""
    d = saw_dict()
    by = {L["name"]: L for L in d["links"]}

    def body(name, shape, size, origin, cls, cutting=False):
        return {"name": name, "shape": shape, "size": size, "origin": origin, "class": cls, "cutting": cutting,
                "source": SRC}
    by["table"]["bodies"].append(body("bed", "box", [3000.0, 2000.0, 20.0], o(1500, 1000, 110), "bed"))
    by["gx"]["bodies"] = [body("beam", "box", [300.0, 2600.0, 300.0], o(-300, 1000, 250), "bridge")]
    by["gz"]["bodies"] = [body("ram", "box", [200.0, 200.0, 300.0], o(0, 0, 150), "ram")]
    by["a"]["bodies"] = [body("motor", "cylinder", [80.0, 200.0], o(0, -70, -100, r=-90), "head"),
                         body("disc", "cylinder", [150.0, 4.0], o(0, 50, -100, r=-90), "blade", cutting=True)]
    d["frames"]["work"]["origin"] = o(0, 0, 120)
    return d


@pytest.mark.parametrize("build", [bodied_saw_dict, wire_dict])
def test_urdf_forward_kinematics_equals_the_chain(build, tmp_path):
    ch = Chain.from_dict(build())
    path = urdf.write_cell(ch, tmp_path)
    assert path == tmp_path / (ch.id + ".urdf") and path.is_file()
    rb = load_urdf(path, "tool0", active="all")
    assert [j.name for j in rb.active] == [j.name for j in ch.moving()] and rb.root == "world"
    for j, cj in zip(rb.active, ch.moving()):
        assert j.kind == ("prismatic" if cj.type == "prismatic" else "continuous" if cj.endless else "revolute")
        if cj.limits is not None:
            k = 1e-3 if cj.type == "prismatic" else math.radians(1.0)
            assert j.lower == pytest.approx(cj.limits[0] * k, abs=1e-15) and j.upper == pytest.approx(
                cj.limits[1] * k, abs=1e-15)
    rng = np.random.default_rng(8)
    for _ in range(100):
        q = [rng.uniform(*(j.limits or (-400.0, 400.0))) for j in ch.moving()]
        qs = urdf.q_si(ch, q)
        assert np.allclose(urdf.q_chain(ch, qs), q, atol=1e-9)
        tf = rb.link_transforms(qs)
        F = ch.fk(q)
        for name, T in F.items():                       # every chain link: mm against m
            assert np.linalg.norm(tf[name][:3, 3] * 1000.0 - T[:3, 3]) < 1e-9
            assert np.abs(tf[name][:3, :3] - T[:3, :3]).max() < 1e-12
        for f in ch.frames:
            T = ch.frame(f, q)
            U = tf[urdf.frame_link(f)]
            assert np.linalg.norm(U[:3, 3] * 1000.0 - T[:3, 3]) < 1e-9 and np.abs(U[:3, :3] - T[:3, :3]).max() < 1e-12
        tcp = np.linalg.inv(tf["work"]) @ rb.tcp(qs)        # the studio's TCP in the work link
        W = ch.tool_in_work(q)
        assert np.linalg.norm(tcp[:3, 3] * 1000.0 - W[:3, 3]) < 1e-9 and np.abs(tcp[:3, :3] - W[:3, :3]).max() < 1e-12
    for b in ch.bodies:                                 # one URDF link per body, drawn where the chain puts it
        v = rb.visuals[urdf.body_link(b.link, b.name)]
        assert len(v) == 1 and np.allclose(v[0].origin[:3, 3] * 1000.0, b.xyz)
        if b.shape == "box":
            assert np.allclose(np.array(v[0].box) * 1000.0, b.size)
        else:
            assert np.allclose(np.array(v[0].cylinder) * 1000.0, b.size)
    # the default (a robot arm: the chain to the TCP link) is unchanged and has only the tool-side joints
    arm = load_urdf(path)
    assert [j.name for j in arm.active] == [j.name for j in ch.moving() if ch.side(j.name) != "part"
                                           and j.name in {x.name for x in ch._path(ch.frames["tool"].link)}]
    assert arm.carriers is None
    with pytest.raises(ValueError, match="active"):
        load_urdf(path, active="tree")


def test_jacobian_of_a_tree_is_zero_for_joints_that_do_not_carry_the_tool(tmp_path):
    ch = Chain.from_dict(wire_dict())
    rb = load_urdf(urdf.write_cell(ch, tmp_path), "tool0", active="all")
    J = rb.jacobian(urdf.q_si(ch, [100.0, 30.0, 500.0, 50.0, 700.0]))
    names = [j.name for j in rb.active]
    assert np.allclose(J[:, names.index("car0")], [0, 0, 1, 0, 0, 0])
    for other in ("trolley", "table", "col1", "car1"):
        assert not J[:, names.index(other)].any()
    # a serial machine: every column equals the finite difference of the TCP
    ch = Chain.from_dict(bodied_saw_dict())
    rb = load_urdf(urdf.write_cell(ch, tmp_path / "saw"), "tool0", active="all")
    q = urdf.q_si(ch, [800.0, 300.0, -50.0, 40.0, 25.0])
    J = rb.jacobian(q)
    for i in range(5):
        dq = np.zeros(5)
        dq[i] = 1e-6
        v = (rb.tcp(q + dq)[:3, 3] - rb.tcp(q - dq)[:3, 3]) / 2e-6
        assert np.allclose(J[:3, i], v, atol=1e-6)
    # the shipped robot cells load as before
    arm = load_urdf(ROOT / "cells" / "ur10e.urdf")
    assert arm.dof == 6 and arm.carriers is None


def test_cell_files_are_written_again_when_the_chain_or_a_file_changed(tmp_path):
    import hashlib
    import os
    ch = Chain.from_dict(bodied_saw_dict())
    path = urdf.write_cell(ch, tmp_path)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["contact_manager_plugins.yaml", "test_saw.srdf", "test_saw.stamp", "test_saw.urdf",
                     "test_saw_plugins.yaml"]
    stamp = json.loads((tmp_path / "test_saw.stamp").read_text())
    assert stamp["digest"] == ch.digest() and stamp["writer"] == urdf.WRITER
    assert stamp["files"] == {n: hashlib.sha256((tmp_path / n).read_bytes()).hexdigest() for n in names
                              if n != "test_saw.stamp"}
    text = path.read_text(encoding="utf-8")
    assert ch.digest()[:16] in text and "Do not edit" in text and 'tesseract:make_convex="true"' in text
    assert 'upper="3.0"' in text
    # the same chain and untouched files: nothing is written (the old file times stay)
    old = 946684800 * 10 ** 9                               # 2000-01-01
    for f in tmp_path.iterdir():
        os.utime(f, ns=(old, old))
    assert urdf.write_cell(Chain.from_dict(bodied_saw_dict()), tmp_path) == path
    assert all(abs(f.stat().st_mtime_ns - old) < 10 ** 9 for f in tmp_path.iterdir())
    # a hand-edited or damaged file is written again although the chain is the same (review of 2026-11-28: the
    # stamp held the chain's digest only, and an edited URDF with a matching stamp was kept and used)
    path.write_text(text.replace('upper="3.0"', 'upper="9.9"'), encoding="utf-8")
    assert 'upper="9.9"' not in urdf.write_cell(ch, tmp_path).read_text(encoding="utf-8")
    assert path.read_text(encoding="utf-8") == text
    originals = {n: (tmp_path / n).read_bytes() for n in names}
    for n in names:
        (tmp_path / n).write_bytes(originals[n] + b"\n<!-- edited -->\n")
        urdf.write_cell(ch, tmp_path)
        assert {m: (tmp_path / m).read_bytes() for m in names} == originals, n
        (tmp_path / n).write_bytes(b"")
        urdf.write_cell(ch, tmp_path)
        assert (tmp_path / n).read_bytes() == originals[n], n
    # a changed chain: written again, with the new value and the new stamp
    new = ch.set_values({"gx.limits": {"value": [0.0, 3100.0], "source": "TEST"}})
    urdf.write_cell(new, tmp_path)
    t2 = path.read_text(encoding="utf-8")
    assert 'upper="3.1"' in t2 and 'upper="3.0"' not in t2
    assert json.loads((tmp_path / "test_saw.stamp").read_text())["digest"] == new.digest() != ch.digest()
    # a missing file: written again
    (tmp_path / "test_saw.srdf").unlink()
    urdf.write_cell(new, tmp_path)
    assert (tmp_path / "test_saw.srdf").is_file() and path.read_text(encoding="utf-8") == t2
    # a joint without a rapid rate says so; one with a rate carries it in m/s (30000 mm/min = 0.5 m/s)
    assert 'velocity="0.5"' in t2 and t2.count("velocity 0 means not known") == 4


def test_generated_urdf_names_are_unique_whatever_the_file_names_its_links(tmp_path):
    """A link named work_frame gave two URDF joints of that name until the review of 2026-11-28. Generated names
    hold a double underscore now, which no name of a machine file may hold."""
    import xml.etree.ElementTree as ET
    d = bodied_saw_dict()
    for name, parent in (("work_frame", "world"), ("tool0_frame", "table"), ("table_top_fixed", "gx"),
                         ("table_top", "world"), ("a_disc_fixed", "a")):
        d["links"].append({"name": name, "parent": parent, "joint": {"type": "fixed", "origin": o(), "source": SRC}})
    ch = Chain.from_dict(d)
    root = ET.fromstring(urdf.urdf_text(ch))
    for tag, want in (("link", urdf.link_names(ch)), ("joint", urdf.joint_names(ch))):
        got = [e.get("name") for e in root.findall(tag)]
        assert len(got) == len(set(got)) and sorted(got) == sorted(want)
    assert {"work__frame", "tool0__frame", "table__top__fixed", "work_frame", "tool0_frame"} <= {
        e.get("name") for e in root.findall("joint")}
    rb = load_urdf(urdf.write_cell(ch, tmp_path), "tool0", active="all")
    assert rb.dof == 5 and np.allclose(rb.link_transforms(np.zeros(5))["work_frame"], np.eye(4))
    # a name the writer would generate cannot be written in a machine file at all
    for bad in ("table__top", "work__frame", "a__disc__fixed"):
        e = bodied_saw_dict()
        e["links"].append({"name": bad, "parent": "world", "joint": {"type": "fixed", "origin": o(), "source": SRC}})
        with pytest.raises(MachineError, match="must be"):
            Chain.from_dict(e)


def test_urdf_joint_values_must_be_finite_numbers():
    ch = Chain.from_dict(bodied_saw_dict())
    for bad in (float("nan"), float("inf"), True, "1"):
        for fn in (urdf.q_si, urdf.q_chain):
            with pytest.raises(MachineRefused) as e:
                fn(ch, [0.0, bad, 0.0, 0.0, 0.0])
            assert e.value.refusal.code == "value_not_finite" and "gy" in e.value.refusal.reason
    with pytest.raises(MachineRefused, match="value_not_finite"):
        urdf.q_chain(ch, np.array([0.0, 0.0, float("nan"), 0.0, 0.0]))


def test_srdf_excludes_bodies_of_one_group_and_of_adjacent_groups():
    ch = Chain.from_dict(bodied_saw_dict())
    pairs = urdf.disabled_pairs(ch)
    assert ("table__bed", "table__top") in pairs            # one rigid group
    assert ("a__disc", "a__motor") in pairs
    assert ("gx__beam", "table__bed") in pairs              # the bridge runs on the world group: adjacent
    assert ("gx__beam", "gz__ram") not in pairs             # gy lies between and is a group of its own
    assert ("a__disc", "table__bed") not in pairs and ("a__disc", "gz__ram") not in pairs
    s = urdf.srdf_text(ch)
    assert '<chain base_link="world" tip_link="tool0"/>' in s and 'filename="test_saw_plugins.yaml"' in s
    assert s.count("<disable_collisions") == len(pairs)


def test_a_chain_without_limits_or_with_clashing_names_is_not_written(tmp_path):
    from lithocam import post
    mc = post.MillMachine.load(ROOT / "examples" / "gcode_machines" / "generic_5axis_ac.json")
    with pytest.raises(MachineRefused) as e:
        urdf.write_cell(from_mill(mc), tmp_path)
    assert e.value.refusal.code == "value_unset" and e.value.refusal.detail["joints"] == ["x", "y", "z"]
    assert not list(tmp_path.iterdir())
    mc.limits = {"X": [-400.0, 400.0], "Y": [-300.0, 300.0], "Z": [-300.0, 0.0]}
    ch = from_mill(mc)
    rb = load_urdf(urdf.write_cell(ch, tmp_path), "tool0", active="all")       # the shipped table file, displayed
    assert [j.kind for j in rb.active] == ["prismatic"] * 3 + ["continuous"] * 2
    # the writer's own last check: a name used twice is refused (no machine file can cause it; a patched name can)
    ch = Chain.from_dict(saw_dict())
    ch.frames["gy"] = ch.frames["work"]
    with pytest.raises(MachineError, match="URDF link name.*used twice"):
        urdf.urdf_text(ch)


def test_home_takes_park_values_and_stays_inside_the_limits():
    d = saw_dict()
    d["links"][3]["joint"]["limits"] = [-400, -20]          # zero is outside the ram travel
    d["park"] = {"gx": 1500.0, "source": SRC}
    ch = Chain.from_dict(d)
    h = urdf.q_chain(ch, urdf.home(ch))
    assert np.allclose(h, [1500.0, 0.0, -20.0, 0.0, 0.0]) and ch.check_limits(h) is None
    with pytest.raises(MachineError, match="5 moving joints"):
        urdf.q_chain(ch, [0.0, 0.0])


def test_register_makes_the_machine_a_studio_robot(tmp_path, monkeypatch):
    program = pytest.importorskip("lithocam.studio.program", reason="the studio program model does not import "
                                                                    "(the compiled core is not built)")
    monkeypatch.setenv("LITHOCAM_DATA", str(tmp_path / "cache"))
    f = tmp_path / "saw.json"
    f.write_text(json.dumps({"name": "TEST saw", "chain": bodied_saw_dict()}), encoding="utf-8")
    before = (dict(program.ROBOTS), dict(program.HOME), dict(program.POST_OPTIONS))
    try:
        with pytest.raises(MachineError, match="not registered"):
            urdf.load_robot("test_saw")
        rid = urdf.register(f)
        assert rid == "test_saw"
        name, path, dialect = program.ROBOTS[rid]
        assert name == "TEST saw" and dialect == "gcode"
        assert Path(path) == tmp_path / "cache" / "machines" / "test_saw" / "test_saw.urdf" and Path(path).is_file()
        assert program.MACHINES[rid] == str(f.resolve()) and len(program.HOME[rid]) == 5
        rb = urdf.load_robot(rid)
        assert rb.dof == 5 and rb.tcp_link == "tool0"
        assert program.load_robot(rid).dof == 5             # the studio's own loader finds the generated URDF
        assert urdf.register(f) == rid                      # again: the same entry
        g = tmp_path / "clash.json"
        g.write_text(json.dumps({"chain": dict(bodied_saw_dict(), id="ur10e")}), encoding="utf-8")
        with pytest.raises(MachineError, match="studio robot"):
            urdf.register(g)
    finally:
        for cur, old in zip((program.ROBOTS, program.HOME, program.POST_OPTIONS), before):
            cur.clear()
            cur.update(old)
        getattr(program, "MACHINES", {}).pop("test_saw", None)
        urdf._REGISTERED.pop("test_saw", None)
