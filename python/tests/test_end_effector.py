# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""User-defined end effectors (lithocam.endeffector, schema lithocam.end_effector/1): the file loads and validates,
the shipped bow saws and a spindle export to it without drift, and a custom wire saw read from a file enters the
collision cell, wire included, and is refused when driven into the table."""
from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest

from lithocam import endeffector as E
from lithocam.studio import cog, program, spindles
from needs_core import needs_core  # noqa: E402


def _custom_bow(span=1000.0, depth=500.0):
    """A user's own wire saw: a 1000 mm span bow (larger than the shipped ones), 120 mm pulleys, 9 mm wire."""
    h, rp = span / 2, 60.0
    z_beam = 15.0 + 20.0
    arm = (depth - rp) - (z_beam + 20.0)
    o = lambda xyz, rpy=(0, 0, 0): {"xyz": list(xyz), "rpy": list(rpy)}   # noqa: E731
    return {
        "schema": "lithocam.end_effector/1", "id": "my_bow_1000", "name": "Workshop bow saw 1000 mm",
        "kind": "wire_saw", "units": {"length": "mm", "angle": "deg", "mass": "kg"},
        "source": "test: a user-built bow, sizes as drawn by the user",
        "bodies": [
            {"name": "plate", "shape": "box", "size": [160, 160, 15], "origin": o((0, 0, 7.5))},
            {"name": "beam", "shape": "box", "size": [span + 2 * rp, 40, 40], "origin": o((0, 0, z_beam))},
            {"name": "arm_a", "shape": "box", "size": [40, 40, arm], "origin": o((-h, 0, z_beam + 20 + arm / 2))},
            {"name": "arm_b", "shape": "box", "size": [40, 40, arm], "origin": o((h, 0, z_beam + 20 + arm / 2))},
            {"name": "pulley_a", "shape": "cylinder", "diameter": 2 * rp, "length": 30,
             "origin": o((-h, 0, depth - rp), (90, 0, 0))},
            {"name": "pulley_b", "shape": "cylinder", "diameter": 2 * rp, "length": 30,
             "origin": o((h, 0, depth - rp), (90, 0, 0))},
        ],
        "tcp": [{"name": "wire_mid", "origin": o((0, 0, depth))}],
        "wire": {"guide_a": [-h, 0, depth], "guide_b": [h, 0, depth], "travel": [0, 0, 1], "diameter_mm": 9.0,
                 "span_mm": span, "guide_bodies": ["pulley_a", "pulley_b"], "tcp": "wire_mid"},
        "mass": {"total_kg": None, "cog_mm": None, "density_kg_m3": None, "source": "not weighed"},
        "io": {"requires": ["wire"]},
    }


def _cube_stl(path, edge=100.0, open_face=False):
    h = edge / 2
    P = np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)])
    F = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6),
         (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    if open_face:
        F = F[:-2]
    with open(path, "w", encoding="ascii") as f:
        f.write("solid c\n")
        for a, b, c in F:
            n = np.cross(P[b] - P[a], P[c] - P[a])
            f.write("facet normal {} {} {}\nouter loop\n".format(*(n / np.linalg.norm(n))))
            for i in (a, b, c):
                f.write("vertex {} {} {}\n".format(*P[i]))
            f.write("endloop\nendfacet\n")
        f.write("endsolid c\n")


# ----------------------------------------------------------------------------- file and validation
@pytest.mark.parametrize("name,robot", [("bow_saw_440", "ur10e"), ("bow_saw_800", "kr120"),
                                        ("spindle_er11_example", "ur10e")])
def test_shipped_files_validate(name, robot):
    ee = E.load(E.LIBRARY / (name + ".json"))
    rep = E.validate(ee, robot)
    assert rep.ok, rep.errors
    assert any("mass" in w for w in rep.warnings)          # no mass stated anywhere: said, not invented


def test_shipped_files_match_their_sources():
    """The library files are the exports of the shipped geometry (no drift from make_cells.py or the preset)."""
    for robot, name in (("ur10e", "bow_saw_440"), ("kr120", "bow_saw_800")):
        assert json.loads((E.LIBRARY / (name + ".json")).read_text(encoding="utf-8")) == E.from_bow(robot)
    d = E.from_spindle(spindles.PRESETS["ur10e_example"])
    d["id"] = "spindle_er11_example"
    assert json.loads((E.LIBRARY / "spindle_er11_example.json").read_text(encoding="utf-8")) == d


def test_bow_export_matches_the_planner_wire_depth():
    for robot in ("ur10e", "kr120", "kr480_r3330_mt", "kr500_r2830_mt", "irb6700"):
        ee = E.EndEffector(E.from_bow(robot))
        a, b = ee.wire_line()
        assert abs(ee.tcp("wire_mid")[2, 3] - program.WIRE_BOW[robot] * 1000) < 1e-9
        assert abs(a[2] - b[2]) < 1e-9 and abs(a[2] - program.WIRE_BOW[robot] * 1000) < 1e-9


@pytest.mark.parametrize("key", ["ur10e_example", "kr120_example", "kr120_saw_head", "kr120_clay_extruder"])
def test_spindle_round_trip(key):
    sp = spindles.PRESETS[key]
    ee = E.from_dict(E.from_spindle(sp))
    assert E.validate(ee).ok
    sp2 = ee.to_spindle()
    for s in (0.0, 45.0, 120.0):
        assert np.allclose(sp2.tcp(s), sp.tcp(s), atol=1e-9)
    assert np.allclose(sp2.collet_frame(), sp.collet_frame(), atol=1e-9)


def test_volume_share_cog_matches_studio_cog():
    """A stated total mass only: the file spreads it by volume like studio.cog's volume share."""
    sp = spindles.PRESETS["kr120_clay_extruder"]                      # an example mass of 35 kg
    ee = E.from_dict(E.from_spindle(sp))
    mp = ee.mass_properties()
    assert mp["case"] == "volume" and abs(mp["mass"] - 35.0) < 1e-9
    tool = type("T", (), dict(id="N", kind="Nozzle", diameter=10.0, flute_length=0.0, stickout=20.0,
                              shank_diameter=0.0))()
    ref = cog.tool_payload(sp, tool, 20.0)
    assert ref["cog_case"] == "volume share"
    assert np.allclose(mp["cog"], ref["cog"], atol=1e-6)
    pl = cog.tool_payload(ee.to_spindle(), tool, 20.0)                 # through the studio: a stated COG
    assert pl["cog_case"] == "stated" and np.allclose(pl["cog"], mp["cog"], atol=1e-6) and abs(pl["mass"] - 35.0) < 1e-9


@needs_core
def test_mass_from_mesh_and_density(tmp_path):
    _cube_stl(tmp_path / "block.stl", 100.0)
    d = _custom_bow()
    d["kind"], d["id"] = "other", "counterweight"
    del d["wire"]
    d["bodies"] = [{"name": "block", "shape": "mesh", "file": "block.stl", "origin": {"xyz": [0, 0, 200],
                                                                                      "rpy": [0, 0, 0]},
                    "density_kg_m3": 2700.0}]
    p = tmp_path / "cw.json"
    E.write(d, p)
    ee = E.load(p)
    assert E.validate(ee).ok
    mp = ee.mass_properties()
    assert mp["case"] == "density" and abs(mp["mass"] - 2.7) < 1e-9 and np.allclose(mp["cog"], [0, 0, 200])


@pytest.mark.parametrize("edit,word", [
    (lambda d: d["wire"].update(travel=[1, 0, 0]), "not square"),
    (lambda d: d["wire"].update(span_mm=900.0), "span"),
    (lambda d: d["wire"].update(guide_b=[500.0, 0.0, 520.0]), "rim"),
    (lambda d: d["bodies"].append({"name": "brace", "shape": "box", "size": [40, 40, 40],
                                   "origin": {"xyz": [0, 0, 500], "rpy": [0, 0, 0]}}), "passes through"),
    (lambda d: d["tcp"].__setitem__(0, {"name": "wire_mid", "origin": {"xyz": [0, 0, 400], "rpy": [0, 0, 0]}}),
     "not on the wire"),
    (lambda d: d["tcp"].append({"name": "far", "origin": {"xyz": [0, 0, 500000], "rpy": [0, 0, 0]}}), "reach"),
    (lambda d: d.pop("wire"), "needs the 'wire'"),
    (lambda d: d["bodies"][0].pop("size"), "needs size"),
    (lambda d: d.update(units={"length": "m", "angle": "deg", "mass": "kg"}), "units"),
])
def test_validator_catches(edit, word):
    d = _custom_bow()
    edit(d)
    rep = E.validate(E.EndEffector(d), "kr120")
    assert not rep.ok and any(word in e for e in rep.errors), rep.errors


@needs_core
def test_open_mesh_is_an_error(tmp_path):
    _cube_stl(tmp_path / "open.stl", 50.0, open_face=True)
    d = _custom_bow()
    d["bodies"].append({"name": "cover", "shape": "mesh", "file": "open.stl",
                        "origin": {"xyz": [0, 100, 100], "rpy": [0, 0, 0]}})
    E.write(d, tmp_path / "b.json")
    rep = E.validate(E.load(tmp_path / "b.json"))
    assert any("not closed" in e for e in rep.errors)


def test_io_sections_checked_against_the_cell_io_file():
    io = json.loads((program.CELLS / "kr120_io.json").read_text(encoding="utf-8"))
    ee = E.EndEffector(_custom_bow())
    assert E.validate(ee, "kr120", io).ok
    d = _custom_bow()
    d["io"]["requires"] = ["wire", "tension_drive"]
    assert any("tension_drive" in e for e in E.validate(E.EndEffector(d), "kr120", io).errors)


# ----------------------------------------------------------------------------- into the collision cell
def _kr120_backend(ee_path, turntable=True):
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import planner
    work = np.eye(4)
    work[:3, 3] = [1.5, 0.0, 0.0]
    st = program.Station(robot="kr120")
    be = planner.CellBackend("kr120", program.CELLS, st.spindle_model(), "", work,
                             {"diameter": 0.8, "height": 0.04} if turntable else None)
    ee = E.load(ee_path)
    notes = E.apply_to_backend(be, ee)
    be.set_tool_mode("wire")
    return be, ee, work, notes


def _wire_pose(ee, wire_mid_world):
    """tool0 pose with the wire's middle at wire_mid_world (m), the wire along world x, the travel straight down."""
    Tw = np.eye(4)
    Tw[:3, :3] = np.column_stack([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
    Tw[:3, 3] = wire_mid_world
    tcp = ee.tcp("wire_mid").copy()
    tcp[:3, 3] /= 1000.0
    return Tw @ np.linalg.inv(tcp)


def _contacts(be, q):
    from tesseract_robotics.tesseract_collision import (ContactRequest, ContactResultMap, ContactResultVector,
                                                        ContactTestType_ALL)
    be.cell.in_collision(q)
    be.cell._solver.setState(be.cell.joint_names, np.asarray(q, float))
    st = be.cell._solver.getState()
    m = be.cell.env.getDiscreteContactManager()
    m.setActiveCollisionObjects(be.cell.env.getActiveLinkNames())
    m.setCollisionObjectsTransform(st.link_transforms)
    res = ContactResultMap()
    m.contactTest(res, ContactRequest(ContactTestType_ALL))
    vec = ContactResultVector()
    res.flattenMoveResults(vec)
    return {tuple(sorted((str(vec[i].link_names[0]), str(vec[i].link_names[1])))) for i in range(len(vec))}


def _free_ik(be, T):
    sols = be.cell.ik(T)
    assert sols, "no IK"
    return sols


def test_custom_wire_saw_from_file_is_refused_in_the_table(tmp_path):
    """The owner's case: a user-built bow saw read from its file, driven so the wire runs 20 mm deep through the
    turntable top while the bow frame and pulleys stay clear (the 1000 mm span reaches past the 800 mm table). The
    planner refuses it because of the wire; 3 mm above the table top the same pose passes."""
    from lithocam.studio import planner
    p = E.write(_custom_bow(), tmp_path / "my_bow_1000.json")
    assert E.validate(E.load(p), "kr120").ok
    be, ee, work, notes = _kr120_backend(p)
    links = {str(n) for n in be.cell.env.getLinkNames()}
    assert {"wiresaw_wire", "wiresaw_beam", "wiresaw_pulley_a"} <= links
    assert "wiresaw_motor" not in links                       # the cell's own bow is replaced, not doubled
    assert any("9 mm" in n for n in notes)
    top = work[2, 3] - 0.002                                  # the turntable box top (planner.CellBackend)
    deep = _wire_pose(ee, [1.5, 0.0, top - 0.020])
    accepted = []
    for q in _free_ik(be, deep):
        c = _contacts(be, q)
        assert ("turntable", "wiresaw_wire") in c, c
        assert not any("turntable" in k and k != ("turntable", "wiresaw_wire") for k in c), c   # only the wire
        be.cell._mgr = None
        if not be.in_collision(q) or not planner.collides_many(be, np.asarray([q]))[0]:
            accepted.append(q)
    assert not accepted
    clear = _wire_pose(ee, [1.5, 0.0, top + 0.003 + 0.0045])   # wire surface 3 mm above the top (9 mm wire)
    ok = [q for q in _free_ik(be, clear) if not _contacts(be, q)]
    assert ok, "no IK branch of the clear pose is free"
    be.cell._mgr = None
    assert not be.in_collision(ok[0])


def test_station_end_effector_file_enters_the_cell(tmp_path):
    """Station.end_effector (a path relative to the station file, like part_path): planner.make_backend attaches the
    file's bodies to the cell it builds. A station without one keeps its key and its cell."""
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import planner
    E.write(_custom_bow(), tmp_path / "my_bow_1000.json")
    st = program.Station(robot="kr120", turntable={"diameter": 0.8, "height": 0.04}, end_effector="my_bow_1000.json")
    (tmp_path / "cell.lcs.json").write_text(st.to_json(), encoding="utf-8")
    loaded = program.Station.load(tmp_path / "cell.lcs.json")
    assert loaded.end_effector == str((tmp_path / "my_bow_1000.json").resolve())
    be = planner.make_backend(loaded, program.CELLS)
    links = {str(n) for n in be.cell.env.getLinkNames()}
    assert {"wiresaw_wire", "wiresaw_beam", "wiresaw_pulley_a", "wiresaw_pulley_b", "wiresaw_arm_a"} <= links
    assert "wiresaw_motor" not in links                       # the cell's own bow is replaced, not doubled
    plain = planner.make_backend(program.Station(robot="kr120", turntable={"diameter": 0.8, "height": 0.04}),
                                 program.CELLS)
    assert "wiresaw_motor" in {str(n) for n in plain.cell.env.getLinkNames()}      # the cell's own bow
    # an unset end_effector does not change a station's key
    a = program.Station(robot="kr120")
    pr = program.Program("Main")
    d = json.loads(a.to_json())
    d.pop("end_effector")
    old = program.Station.from_json(json.dumps(d))
    assert program.station_key(a, pr, True) == program.station_key(old, pr, True)
    assert program.station_key(program.Station(robot="kr120", end_effector="x.json"), pr, True) != \
        program.station_key(a, pr, True)


def test_custom_bow_frame_in_the_table_is_refused(tmp_path):
    p = E.write(_custom_bow(span=600.0), tmp_path / "small.json")    # pulleys inside the 800 mm table
    be, ee, work, _ = _kr120_backend(p)
    T = _wire_pose(ee, [1.5, 0.0, work[2, 3] - 0.002 - 0.010])        # the pulley bottoms (at the wire) 10 mm deep
    for q in _free_ik(be, T):
        c = _contacts(be, q)
        assert any(k[0] == "turntable" and k[1].startswith("wiresaw_pulley") for k in c), c
        be.cell._mgr = None
        assert be.in_collision(q)


def test_wire_through_the_part_is_allowed_bow_is_not(tmp_path):
    """The wire is a cutting body: through the part it is allowed (the cut); a pulley in the part is refused."""
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import planner
    stl = tmp_path / "block.stl"
    _cube_stl(stl, 200.0)
    work = np.eye(4)
    work[:3, 3] = [1.5, 0.0, 0.1]
    be = planner.CellBackend("kr120", program.CELLS, program.Station(robot="kr120").spindle_model(), str(stl), work,
                             None)
    p = E.write(_custom_bow(), tmp_path / "bow.json")
    ee = E.load(p)
    E.apply_to_backend(be, ee)
    be.set_tool_mode("wire")
    T = _wire_pose(ee, [1.5, 0.0, 0.1])                       # the wire through the block's middle
    free = [q for q in _free_ik(be, T) if not (_contacts(be, q) - {("part", "wiresaw_wire")})]
    assert free
    be.cell._mgr = None
    assert not be.in_collision(free[0])
    T2 = _wire_pose(ee, [1.5 + 0.5, 0.0, 0.1 + 0.05])         # pulley b at the block (x 1.4..1.6): moved onto it
    hit = False
    for q in _free_ik(be, T2):
        be.cell._mgr = None
        hit = hit or be.in_collision(q)
    assert hit


def test_spindle_file_enters_the_cell_and_carries_the_cutter():
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import planner
    be = planner.CellBackend("ur10e", program.CELLS, spindles.PRESETS["cm_pds"], "", np.eye(4), None)
    ee = E.load(E.LIBRARY / "spindle_er11_example.json")
    E.apply_to_backend(be, ee)
    be.set_tool_mode("spindle")
    tool = type("T", (), dict(id="T1", kind="FlatEndMill", diameter=6.0, flute_length=15.0, shank_diameter=6.0,
                              stickout=30.0, holder_diameter=0.0, holder_length=0.0, neck_diameter=0.0))()
    be.set_cutter(tool)
    names = {str(n) for n in be.cell.env.getLinkNames()}
    assert {"spindle", "cutter_body", "cutter_tip"} <= names
    col = be.cell.env.getLink("spindle").collision
    assert len(col) == 3                                      # plate, body, nose from the file
    # the cutter sits at the file's collet face
    ref = spindles.PRESETS["ur10e_example"]
    assert np.allclose(be.spindle.collet_frame(), ref.collet_frame())


def test_side_mounted_spindle_from_a_file_has_a_body():
    """The audit gap 'a side-mounted spindle given only by its TCP has no body' does not apply to a file: the bodies
    are stated, the collet frame can point anywhere."""
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import planner
    d = {"schema": "lithocam.end_effector/1", "id": "side_spindle", "name": "Side-mounted spindle (test)",
         "kind": "spindle", "units": {"length": "mm", "angle": "deg", "mass": "kg"}, "source": "test",
         "bodies": [{"name": "bracket", "shape": "box", "size": [200, 120, 40], "origin": {"xyz": [60, 0, 20],
                                                                                           "rpy": [0, 0, 0]}},
                    {"name": "motor", "shape": "cylinder", "diameter": 120, "length": 300,
                     "origin": {"xyz": [150, 0, 190], "rpy": [0, 0, 0]}}],
         "tcp": [{"name": "collet_face", "origin": {"xyz": [150, 0, 340], "rpy": [0, 0, 0]}}],
         "spindle": {"collet_frame": {"xyz": [150, 0, 340], "rpy": [0, 0, 0]}, "collet": "ER32",
                     "max_collet_mm": 20},
         "mass": {"total_kg": 30.0, "cog_mm": [140, 0, 180], "source": "test"}}
    ee = E.from_dict(d)
    assert E.validate(ee, "kr120").ok
    be = planner.CellBackend("kr120", program.CELLS, ee.to_spindle(), "", np.eye(4), None)
    assert "spindle" not in {str(n) for n in be.cell.env.getLinkNames()}     # the TCP-only model: no body (gap)
    E.apply_to_backend(be, ee)
    assert len(be.cell.env.getLink("spindle").collision) == 2
    pl = cog.tool_payload(be.spindle, type("T", (), dict(id="x", kind="FlatEndMill", diameter=0.0))(), 0.0)
    assert pl["mass"] == 30.0 and np.allclose(pl["cog"], [140, 0, 180])


def test_self_test_of_the_shipped_bow():
    pytest.importorskip("tesseract_robotics")
    ee = E.load(E.LIBRARY / "bow_saw_440.json")
    r = E.self_test(ee, "ur10e", samples=60)
    assert r["home_free"], r["home_pairs"]
    assert r["samples"] == 60
