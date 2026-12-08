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


def test_bow_saw_truss_v3_validates_and_carries_cad_mass_and_inertia():
    from lithocam import post
    ee = E.load(E.LIBRARY / "bow_saw_truss_v3.json")
    for rob in ("kr120", "irb6700"):
        io = json.loads((program.CELLS / "{}_io.json".format(rob)).read_text(encoding="utf-8"))
        rep = E.validate(ee, rob, io)
        assert rep.ok and not rep.warnings, (rob, rep.errors, rep.warnings)
    mp = ee.mass_properties()
    assert mp["case"] == "stated" and mp["mass"] == 98.11 and mp["cog"] == [108.0, -32.0, 426.3]
    assert mp["inertia_kgm2"] == [[12.151, 1.179, 2.283], [1.179, 29.351, -1.526], [2.283, -1.526, 19.441]]
    wl = ee.wire_load("WIRE7")
    pl, err = cog.wire_payload(wl, "WIRE7")
    assert err is None and post.payload(pl) == (98.11, [108.0, -32.0, 426.3], [12.151, 29.351, 19.441])
    bad = copy.deepcopy(ee.data)
    bad["mass"]["inertia_kgm2"] = [[1.0, 2.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    rep_bad = E.validate(E.EndEffector(bad), "kr120")
    assert not rep_bad.ok and any("inertia_kgm2" in e for e in rep_bad.errors)


def test_bow_saw_truss_v3_attaches_and_passes_home_self_test_on_kr120():
    pytest.importorskip("tesseract_robotics")
    ee = E.load(E.LIBRARY / "bow_saw_truss_v3.json")
    r = E.self_test(ee, "kr120", samples=60)
    assert r["home_free"], r["home_pairs"]
    be, _, _, notes = _kr120_backend(E.LIBRARY / "bow_saw_truss_v3.json")
    links = {str(n) for n in be.cell.env.getLinkNames() if str(n).startswith("wiresaw")}
    assert "wiresaw_wire" in links and "wiresaw_pulley_a" in links and len(links) == len(ee.data["bodies"]) + 1
    assert any("7 mm" in n for n in notes)


def test_bow_saw_truss_kr120_validates_and_attaches():
    ee = E.load(E.LIBRARY / "bow_saw_truss_kr120.json")
    io = json.loads((program.CELLS / "kr120_io.json").read_text(encoding="utf-8"))
    rep = E.validate(ee, "kr120", io)
    assert rep.ok and not rep.warnings, (rep.errors, rep.warnings)
    mp = ee.mass_properties()
    assert mp["case"] == "stated" and mp["mass"] == 81.96 and mp["cog"] == [102.2, -38.0, 355.9]
    assert mp["inertia_kgm2"] == [[6.021, 0.875, 1.221], [0.875, 12.618, -1.03], [1.221, -1.03, 8.783]]
    assert ee.data["wire"]["span_mm"] == 846.02
    # traceable to its build (R7): the params, the CAD mass properties and the passed stiffness check
    src = ee.data["mass"]["source"]
    assert "params_kr120_w95_t18.json" in src and "mass_props_kr120_w95_t18.json" in src
    assert "stiffness check PASSED" in src and "stiffness_kr120_w95_t18.json" in src


def test_load_diagram_checks_both_bows_and_positioner_tilt():
    from lithocam import load_diagram as LD
    v3 = E.load(E.LIBRARY / "bow_saw_truss_v3.json")
    kr_bow = E.load(E.LIBRARY / "bow_saw_truss_kr120.json")
    chg = LD.cylinder_load(40.0, 250.0, 120.0, (0.0, 0.0, 60.0))

    # bow_saw_truss_v3 (98.11 kg, Lz 426.3, Lxy 112.6 mm): between the 110 and 100 kg curves, so the lighter curve
    # counts (100 kg, R8; linear interpolation gave 106.8 kg): 1.9 % margin, inside the +/-5 % reading uncertainty;
    # fails a 10 % margin; with the 40 kg EXAMPLE changer (138.11 kg > 120 kg) it fails outright; IRB 6700 passes.
    v3_kr_0 = LD.check_end_effector(v3, "kr120", margin=0.0)
    assert v3_kr_0.ok and v3_kr_0.diagram_allowed_kg == 100.0
    assert 0.015 < v3_kr_0.min_margin < 0.025
    assert any("KUKA Load" in w for w in v3_kr_0.warnings)
    assert any("+/-5 % reading uncertainty" in w for w in v3_kr_0.warnings)

    v3_kr_10 = LD.check_end_effector(v3, "kr120", margin=0.10)
    assert not v3_kr_10.ok and any("diagram allows" in r for r in v3_kr_10.refusals)

    v3_kr_chg = LD.check_end_effector(v3, "kr120", margin=0.0, changer=chg, changer_shift_mm=120.0)
    assert not v3_kr_chg.ok and any("rated 120.0 kg" in r for r in v3_kr_chg.refusals)

    v3_abb = LD.check_end_effector(v3, "irb6700", margin=0.10, changer=chg, changer_shift_mm=120.0)
    assert v3_abb.ok and 0.105 < v3_abb.min_margin < 0.115      # 10.9 %: the lighter curve between two (was 12.8 %)
    assert v3_abb.diagram_allowed_kg in LD.DIAGRAMS["irb6700"].curves_mm

    # Lighter KR120 bow as built (81.96 kg, Lz 355.9, Lxy 109.0 mm, 24 kg EXAMPLE motor): inside the 110 kg curve,
    # passes a 10 % margin direct (25.5 %); with the 40 kg EXAMPLE changer 121.96 kg exceeds the rated 120 kg.
    kr_dir = LD.check_end_effector(kr_bow, "kr120", margin=0.10)
    kr_chg = LD.check_end_effector(kr_bow, "kr120", margin=0.0, changer=chg, changer_shift_mm=120.0)
    assert kr_dir.ok and kr_dir.diagram_allowed_kg == 110.0 and 0.25 < kr_dir.min_margin < 0.26
    assert not kr_chg.ok and any("rated 120.0 kg" in r for r in kr_chg.refusals)

    # Unknown mass and out-of-diagram CoG are refused; positioner turn torque scales with sin(tilt).
    un = LD.check_end_effector(E.load(E.LIBRARY / "bow_saw_800.json"), "kr120")
    assert not un.ok and any("mass and centre of gravity" in r for r in un.refusals)
    out = LD.check_load("kr120", 50.0, [0.0, 0.0, 1100.0])
    assert not out.ok and any("outside the published payload diagram" in r for r in out.refusals)

    pos = LD.LoadDiagram(id="test_pos", name="Test 2-axis positioner", kind="positioner", source="test",
                         figure="test", rated_kg=750.0, nominal_cog_mm=(150.0, 300.0), torque_turn_nm=920.0,
                         ja5_limit_kgm2=225.0, ja6_limit_kgm2=100.0)
    flat = LD.check_load(pos, 700.0, [150.0, 0.0, 200.0], np.diag([10.0, 10.0, 10.0]), tilt_deg=0.0)
    tilted = LD.check_load(pos, 700.0, [150.0, 0.0, 200.0], np.diag([10.0, 10.0, 10.0]), tilt_deg=90.0)
    assert flat.ok and flat.static_turn_torque_nm == 0.0
    assert not tilted.ok and any("static turn" in r for r in tilted.refusals)


def test_o85_end_effector_wire_geometry_payload_and_cable_sim_post(tmp_path):
    """Mounting bow_saw_truss_kr120 (wire_mid = [0, 50, 855] mm) drives wire_ruled target poses, stock cuts and KRL
    $LOAD without Station.wire_load; leaving cable_allowance empty blocks machine post and emits SIMULATION ONLY."""
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import api, process
    stl = tmp_path / "block.stl"
    _cube_stl(stl, 200.0)
    ruled_path = tmp_path / "block_ruled.json"
    ruled_path.write_text(json.dumps({
        "scale": 1.0,
        "rules": {"wire_diameter": 7.0},
        "faces": [{
            "index": 0, "label": "wire", "coverage": 1.0,
            "rulings": [
                {"p0": [-100.0, -100.0, 100.0], "p1": [-100.0, 100.0, 100.0], "normal": [0.0, 0.0, 1.0]},
                {"p0": [0.0, -100.0, 100.0], "p1": [0.0, 100.0, 100.0], "normal": [0.0, 0.0, 1.0]},
                {"p0": [100.0, -100.0, 100.0], "p1": [100.0, 100.0, 100.0], "normal": [0.0, 0.0, 1.0]},
            ],
        }],
    }), encoding="utf-8")

    s = api.Session("kr120", material="granite")
    s.set_generation("KR C4")
    s.station.cell_io = "default"
    s.set_end_effector(E.LIBRARY / "bow_saw_truss_kr120.json")
    s.station.turntable = {"diameter": 0.8, "height": 0.04}
    s.set_work_frame([1.45, 0.0, 0.0])
    s.load_part(stl, stock_margin=20.0)
    s.station.stock["zmin"] = 0.0
    s.station.ruled_path = str(ruled_path)
    s.set_body_clearance({"wire": 25.0})                              # EXAMPLE wire-and-bow to stock clearance

    # Without leads, starting inside the 20 mm stock margin is refused by the non-cutting wire-to-stock guard:
    p_bad = s.program("BadNoLead")
    p_bad.add("set_tool", tool="S17")
    p_bad.add("movej", joints=[0.0, -130.0, 80.0, 0.0, 50.0, 0.0], speed=40.0)
    p_bad.add("wire_ruled", tool="S17", faces="0", feed=60.0, lead=False)
    r_bad = s.simulate("BadNoLead", collisions=True)
    assert not r_bad.ok
    assert any("against stock box" in e and "25.0 mm clearance" in e for e in r_bad.errors), r_bad.errors

    # With leads and a retracted untwisted park pose, the cut enters from outside the stock and retracts cleanly:
    p = s.program("Main")
    p.add("set_tool", tool="S17")
    p.add("movej", joints=[0.0, -130.0, 80.0, 0.0, 50.0, 0.0], speed=40.0)
    p.add("wire_ruled", tool="S17", faces="0", feed=60.0, lead=True, lead_clearance_mm=30.0, retract_mm=60.0)
    p.add("movej", joints=[0.0, -130.0, 80.0, 0.0, 50.0, 0.0], speed=40.0)

    r = s.simulate("Main", collisions=True)
    assert r.ok and not r.errors and r.expansion.unreachable == 0, (r.errors, r.messages)

    # Verify the core cut poses place the end-effector's wire_mid on the kerf-offset ruling (z = 0.10575 m):
    ee = E.load(E.LIBRARY / "bow_saw_truss_kr120.json")
    wtcp = ee.wire_frame_m()
    movels = [rec for rec in r.expansion.records if rec.kind == "movel" and rec.data.get("cut")]
    assert movels
    core_mids = [(np.asarray(rec.data["pose"], dtype=float) @ wtcp)[:3, 3] for rec in movels]
    assert any(abs(m[2] - 0.10575) < 1e-4 and abs(m[1] - 0.0) < 1e-4 for m in core_mids)

    # Stock simulation removes material from the top of the 220 mm stock box using the end-effector wire guides:
    srun = process.simulate_stock(s.station, s.robot, r.expansion, s._tool_map(), cell_mm=8.0)
    assert float(srun.removed.sum()) > 1e5 and any("bow_saw_truss_kr120" in m for m in srun.messages)

    # Machine post is refused because cable_allowance is empty; cable_sim_only=True posts SIMULATION ONLY with $LOAD:
    with pytest.raises(api.ApiError, match="cable allowance"):
        s.post("Main", "krl", result=r)
    krl = s.post("Main", "krl", result=r, cable_sim_only=True)
    assert "SIMULATION ONLY - NOT FOR MACHINING" in krl
    assert "M 81.960, CM {X 102.200, Y -38.000, Z 355.900" in krl
    assert "J {X 6.0210, Y 12.6180, Z 8.7830}" in krl
    assert all("PASS" in ln for ln in s.last_post.readback)

def test_load_diagram_between_curves_takes_the_lighter_mass_and_the_smaller_reading():
    """R8: a CoG between two constant-mass curves gets the lighter curve's mass (never interpolated upward), and the
    smaller of the two readings of Fig. 4-16 is used (Lxy caps 80 kg 495 mm, 120 kg 335 mm; Lz edges at Lxy 113)."""
    from lithocam import load_diagram as LD
    cv = LD.DIAGRAMS["kr120"].curves_mm
    assert cv[80.0][-1] == (495.0, 0.0) and cv[120.0][-1] == (335.0, 0.0) and cv[100.0][-1] == (407.6, 0.0)
    for m, z in ((120.0, 348.0), (110.0, 404.0), (100.0, 468.0), (90.0, 550.0)):
        assert abs(LD.allowed_lz_mm(cv[m], 113.0) - z) < 1e-9, m
    z110, z100 = LD.allowed_lz_mm(cv[110.0], 113.0), LD.allowed_lz_mm(cv[100.0], 113.0)
    for lz in (z110 + 0.01, 0.5 * (z110 + z100), z100):
        assert LD.allowed_mass_kg(cv, lz, 113.0) == 100.0, lz
    assert LD.allowed_mass_kg(cv, z110, 113.0) == 110.0
    assert LD.allowed_mass_kg(cv, 100.0, 500.0) == 70.0              # beyond the 80 kg cap of 495 mm


def test_load_diagram_at_lz_zero_and_below_follows_the_curve_past_the_cap():
    """Cross-check finding 1: at Lz = 0 past a curve's Lxy cap the allowed mass is the curve that still holds the
    point, never the rated mass (KR120 gave 120 kg at Lxy 679). A CoG below the flange was clamped to Lz = 0 here;
    since wiresaw fixes 10, finding 1, it is refused (no maker figure covers it), even a load that passes at Lz 0."""
    from lithocam import load_diagram as LD
    cv = LD.DIAGRAMS["kr120"].curves_mm
    assert LD.allowed_mass_kg(cv, 0.0, 500.0) == 70.0
    for lz in (0.0, 1.0, 100.0):
        assert LD.allowed_mass_kg(cv, lz, 679.0) == 60.0, lz          # only the 60 kg curve reaches Lxy 679
    assert LD.allowed_mass_kg(cv, 0.0, 113.0) == 120.0                # inside every curve: the rated mass
    for lz in (0.0, 1.0, 100.0):
        v = LD.check_load("kr120", 115.0, [679.0, 0.0, lz])
        assert not v.ok and v.diagram_allowed_kg == 60.0, lz
        assert any("diagram allows" in r for r in v.refusals), lz
    assert LD.check_load("kr120", 55.0, [679.0, 0.0, 0.0]).ok
    for m, lz in ((115.0, -50.0), (55.0, -10.0)):                     # below the flange: refused, never Lz 0
        v = LD.check_load("kr120", m, [679.0, 0.0, lz])
        assert not v.ok and any("behind the flange" in r for r in v.refusals), (m, lz, v.refusals)
    # IRB 6700 at Lxy 411: only the 90 kg curve is drawn there (its edge ~14.5 mm); Lz 100 is outside every curve.
    cv6 = LD.DIAGRAMS["irb6700"].curves_mm
    for lz in (0.0, 1.0):
        assert LD.check_load("irb6700", 200.0, [411.0, 0.0, lz]).diagram_allowed_kg == 90.0, lz
    v = LD.check_load("irb6700", 200.0, [411.0, 0.0, -50.0])
    assert not v.ok and any("behind the flange" in r for r in v.refusals)
    assert LD.allowed_mass_kg(cv6, 100.0, 411.0) is None
    assert LD.check_load("irb6700", 200.0, [411.0, 0.0, 100.0]).diagram_allowed_kg is None


def test_load_check_refuses_non_finite_mass_cog_and_inertia():
    """Cross-check 3, finding 2: a NaN CoG z became Lz 0 and the rated mass (check_load("kr120", 115, [0, 0, nan]) was
    ok). Every load input must be a finite number: refused with the reason, never filled."""
    from lithocam import load_diagram as LD
    cv = LD.DIAGRAMS["kr120"].curves_mm
    nan, inf = float("nan"), float("inf")
    for lz, lxy in ((nan, 0.0), (0.0, nan), (inf, 0.0), (0.0, inf), (-inf, 0.0)):
        assert LD.allowed_mass_kg(cv, lz, lxy) is None, (lz, lxy)
    assert LD.allowed_lz_mm(cv[60.0], nan) == 0.0
    assert LD.check_load("kr120", 115.0, [0.0, 0.0, 0.0]).ok                      # the finite point passes
    J = np.diag([1.0, 1.0, 1.0]).tolist()
    Jn = np.diag([1.0, nan, 1.0]).tolist()
    chg = LD.cylinder_load(40.0, 250.0, 120.0, (0.0, 0.0, 60.0))
    cases = [dict(mass_kg=115.0, cog_mm=[0.0, 0.0, nan]), dict(mass_kg=115.0, cog_mm=[nan, 0.0, 0.0]),
             dict(mass_kg=115.0, cog_mm=[0.0, inf, 0.0]), dict(mass_kg=nan, cog_mm=[0.0, 0.0, 0.0]),
             dict(mass_kg=inf, cog_mm=[0.0, 0.0, 0.0]), dict(mass_kg=60.0, cog_mm=[0.0, 0.0, -inf]),
             dict(mass_kg=60.0, cog_mm=[0.0, 0.0]), dict(mass_kg=60.0, cog_mm=[0.0, 0.0, 0.0], inertia_kgm2=Jn),
             dict(mass_kg=60.0, cog_mm=[0.0, 0.0, 0.0], changer=dict(chg, cog_mm=[0.0, 0.0, nan])),
             dict(mass_kg=60.0, cog_mm=[0.0, 0.0, 0.0], changer=chg, changer_shift_mm=nan)]
    for kw in cases:
        for robot in ("kr120", "irb6700"):
            args = dict(kw)
            v = LD.check_load(robot, args.pop("mass_kg"), args.pop("cog_mm"), args.pop("inertia_kgm2", J), **args)
            assert not v.ok and v.diagram_allowed_kg is None, (robot, kw)
            assert len(v.refusals) == 1 and "the load check needs finite numbers" in v.refusals[0], (robot, kw)
    for bad in (dict(mass_kg=nan), dict(diameter_mm=inf), dict(cog_mm=(0.0, 0.0, nan))):
        kw = dict(dict(mass_kg=40.0, diameter_mm=250.0, height_mm=120.0, cog_mm=(0.0, 0.0, 60.0)), **bad)
        with pytest.raises(ValueError, match="not finite"):
            LD.cylinder_load(**kw)
    with pytest.raises(ValueError, match="part 1 cog_mm is not finite"):
        LD.combine_loads([chg, dict(chg, cog_mm=[0.0, nan, 0.0])])


def test_load_check_refuses_negative_and_bool_masses_and_non_finite_tilt_and_changer_inertia():
    """Wiresaw fixes 4, finding 4 (audit of round 3): check_load("kr120", -50, ...) and mass True were ok, a changer
    of -50 kg took 50 kg off an 80 kg payload (ok), and a NaN tilt_deg or changer inertia was in no test. Each is
    refused with one reason; the same loads with valid numbers pass."""
    from lithocam import load_diagram as LD
    nan, inf = float("nan"), float("inf")
    J = np.diag([1.0, 1.0, 1.0]).tolist()
    chg = LD.cylinder_load(40.0, 250.0, 120.0, (0.0, 0.0, 60.0))
    for robot in ("kr120", "irb6700"):                                                    # the controls pass
        assert LD.check_load(robot, 40.0, [0.0, 0.0, 100.0], J).ok, robot
        assert LD.check_load(robot, 40.0, [0.0, 0.0, 100.0], J, changer=dict(chg, mass_kg=10.0, inertia_kgm2=J),
                             changer_shift_mm=120.0).ok, robot
    cases = [(dict(mass_kg=-50.0), "payload mass_kg is negative"),
             (dict(mass_kg=-1e-9), "payload mass_kg is negative"),
             (dict(mass_kg=True), "payload mass_kg is not a number"),
             (dict(mass_kg=np.bool_(True)), "payload mass_kg is not a number"),
             (dict(changer=dict(chg, mass_kg=-50.0)), "changer mass_kg is negative"),
             (dict(changer=dict(chg, mass_kg=True)), "changer mass_kg is not a number"),
             (dict(tilt_deg=nan), "tilt_deg is not finite"), (dict(tilt_deg=inf), "tilt_deg is not finite"),
             (dict(tilt_deg=True), "tilt_deg is not a number"),
             (dict(changer=dict(chg, mass_kg=10.0, inertia_kgm2=np.diag([1.0, nan, 1.0]).tolist())),
              "changer inertia_kgm2 is not finite"),
             (dict(changer=dict(chg, mass_kg=10.0, inertia_kgm2=np.diag([inf, 1.0, 1.0]).tolist())),
              "changer inertia_kgm2 is not finite"),
             (dict(cog_mm=[0.0, False, 100.0]), "payload cog_mm is not a number")]
    for kw, why in cases:
        for robot in ("kr120", "irb6700"):
            args = dict(dict(mass_kg=40.0, cog_mm=[0.0, 0.0, 100.0]), **kw)
            v = LD.check_load(robot, args.pop("mass_kg"), args.pop("cog_mm"), J, **args)
            assert not v.ok and v.diagram_allowed_kg is None and v.mass_kg is None, (robot, kw)
            assert len(v.refusals) == 1 and why in v.refusals[0], (robot, kw, v.refusals)
    with pytest.raises(ValueError, match="part 1 mass_kg is negative"):
        LD.combine_loads([dict(chg, mass_kg=80.0), dict(chg, mass_kg=-50.0)])
    with pytest.raises(ValueError, match="part 0 mass_kg is not a number"):
        LD.combine_loads([dict(chg, mass_kg=True), chg])
    for bad in (-40.0, True):
        with pytest.raises(ValueError, match="mass_kg is (negative|not a number)"):
            LD.cylinder_load(bad, 250.0, 120.0, (0.0, 0.0, 60.0))


def test_a_zero_or_missing_mass_is_not_filled_never_a_value(tmp_path):
    """Wiresaw fixes 4 (coordinator): a 0 kg (or missing) payload or end-effector mass is not filled, never a value.
    check_load refuses 0 kg like a missing mass; post.payload reads 0, NaN, inf, a bool or a text as unknown (D10: the
    KRL and RAPID machine posts refuse it); an end-effector file whose stated mass is 0 (or negative, NaN, inf, a bool,
    a text, missing) has mass None and no wire load. The same file with a real mass is used (controls)."""
    from lithocam import load_diagram as LD, post
    J = np.diag([1.0, 1.0, 1.0]).tolist()
    chg = LD.cylinder_load(40.0, 250.0, 120.0, (0.0, 0.0, 60.0))
    for robot in ("kr120", "irb6700"):
        for v in (LD.check_load(robot, 0.0, [0.0, 0.0, 100.0], J), LD.check_load(robot, None, [0.0, 0.0, 100.0], J),
                  LD.check_load(robot, 40.0, [0.0, 0.0, 100.0], J, changer=dict(chg, mass_kg=0.0))):
            assert not v.ok and v.mass_kg is None and v.diagram_allowed_kg is None and len(v.refusals) == 1, robot
        assert "payload mass_kg is not filled" in LD.check_load(robot, 0.0, [0.0, 0.0, 100.0], J).refusals[0]
        assert "changer mass_kg is not filled" in LD.check_load(
            robot, 40.0, [0.0, 0.0, 100.0], J, changer=dict(chg, mass_kg=0.0)).refusals[0]
    with pytest.raises(ValueError, match="part 1 mass_kg is not filled"):
        LD.combine_loads([chg, dict(chg, mass_kg=0.0)])
    with pytest.raises(ValueError, match="mass_kg is not filled"):
        LD.cylinder_load(0.0, 250.0, 120.0, (0.0, 0.0, 60.0))
    assert post.payload({"mass": 5.0})[0] == 5.0
    for m in (None, 0, 0.0, -1.0, float("nan"), float("inf"), True, np.bool_(True), "5"):
        assert post.payload({"mass": m})[0] is None, m
    for m in (0, 0.0, -5.0, float("nan"), float("inf"), True, "80", None):
        d = E.from_bow("kr120")
        d["wire"]["diameter_mm"] = 7.0
        for b in d["bodies"]:
            b.pop("mass_kg", None)
            b.pop("density_kg_m3", None)
        d["mass"] = {"cog_mm": [100.0, -40.0, 350.0], "source": "test"}
        if m is not None:
            d["mass"]["total_kg"] = m
        p = tmp_path / "bow_{}.json".format(len(list(tmp_path.iterdir())))
        E.write(d, p)
        try:
            ee = E.load(p)
        except E.EndEffectorError as e:             # the schema refuses the file itself (e.g. a negative mass)
            assert "total_kg" in str(e), (m, e)
            continue
        assert ee.mass_properties()["mass"] is None and ee.wire_load("W") is None, m
        assert not LD.check_end_effector(ee, "kr120").ok, m
    d["mass"]["total_kg"] = 80.0
    E.write(d, tmp_path / "bow_ok.json")
    ok = E.load(tmp_path / "bow_ok.json")
    assert ok.mass_properties()["mass"] == 80.0 and ok.wire_load("W")["mass_kg"] == 80.0


def test_a_body_mass_or_density_not_filled_is_no_mass(tmp_path):
    """Wiresaw fixes 5, finding 1 (audit of round 4, mutants M19 and M20 survived): the per-body mass_kg, the per-body
    density_kg_m3 and the file's mass.density_kg_m3 count only as finite numbers above 0. A 0, NaN, inf, bool, text or
    negative value is not filled: the mass is unknown, never a value (a NaN body mass gave a NaN mass). Each value is
    set in the loaded data, and also written to the file where the schema takes it. Controls: the same file with real
    values gives the per-body and density cases."""
    d = E.from_bow("kr120")
    d["wire"]["diameter_mm"] = 7.0
    for b in d["bodies"]:
        b.pop("mass_kg", None)
        b.pop("density_kg_m3", None)
    d["mass"] = {"cog_mm": [100.0, -40.0, 350.0], "source": "test"}
    n = len(d["bodies"])
    key = {"mass_kg": "mass_kg", "density_kg_m3": "density_kg_m3", "rho": "density_kg_m3"}

    def targets(data, where):
        return [data.setdefault("mass", {})] if where == "rho" else data["bodies"]

    def loaded(dd):
        p = tmp_path / "bow_{}.json".format(len(list(tmp_path.iterdir())))
        E.write(dd, p)
        return E.load(p)

    def in_file(where, v):
        dd = copy.deepcopy(d)
        for b in targets(dd, where):
            b[key[where]] = v
        return loaded(dd)

    def in_data(where, v):
        ee = loaded(d)
        for b in targets(ee.data, where):
            b[key[where]] = v
        return ee

    assert loaded(d).mass_properties()["case"] == "unknown"                           # nothing stated (control)
    ctl = {"mass_kg": (5.0, "per-body"), "density_kg_m3": (2700.0, "density"), "rho": (2700.0, "density")}
    for where, (v, case) in ctl.items():
        for ee in (in_file(where, v), in_data(where, v)):
            mp = ee.mass_properties()
            assert mp["case"] == case and math.isfinite(mp["mass"]) and mp["mass"] > 0.0, (where, mp)
    assert in_file("mass_kg", 5.0).mass_properties()["mass"] == pytest.approx(5.0 * n)
    for where in ctl:
        for v in (0, 0.0, -0.0, -5.0, float("nan"), float("inf"), -float("inf"), True, np.bool_(True), "50"):
            ees = [in_data(where, v)]
            try:
                ees.append(in_file(where, bool(v) if isinstance(v, np.bool_) else v))
            except E.EndEffectorError:
                pass                                       # the schema refuses the file itself
            for ee in ees:
                mp = ee.mass_properties()
                assert mp["mass"] is None and mp["case"] == "unknown" and mp["cog"] is None, (where, v, mp)
    # one body not filled among filled ones: not the per-body case
    ee = in_data("mass_kg", 5.0)
    ee.data["bodies"][0]["mass_kg"] = float("nan")
    assert ee.mass_properties()["mass"] is None


def test_load_inputs_refuse_text_a_bool_margin_bad_cylinder_sizes_and_bad_payload_cog_and_inertia():
    """Wiresaw fixes 5, finding 2 (audit of round 4): check_load("kr120", "40.0", ["0", "0", "100"]) was ok and
    margin=False was read as 0; cylinder_load took a negative diameter or height; post.payload posted a bool or NaN
    centre of gravity and an infinite inertia. Each is refused (check_load: one reason; cylinder_load and margin:
    ValueError; post.payload: the value is not known). The same inputs as numbers pass (controls)."""
    from lithocam import load_diagram as LD, post
    nan, inf = float("nan"), float("inf")
    J = np.diag([1.0, 1.0, 1.0]).tolist()
    chg = LD.cylinder_load(40.0, 250.0, 120.0, (0.0, 0.0, 60.0))
    for robot in ("kr120", "irb6700"):
        assert LD.check_load(robot, 40.0, [0.0, 0.0, 100.0], J).ok, robot
        assert LD.check_load(robot, 40, [0, 0, 100], J, margin=0).ok, robot
        assert LD.check_load(robot, 40.0, [0.0, 0.0, 100.0], J, margin=0.1).ok, robot
        cases = [(dict(mass_kg="40.0"), "payload mass_kg is not a number"),
                 (dict(mass_kg=b"40"), "payload mass_kg is not a number"),
                 (dict(mass_kg=np.str_("40")), "payload mass_kg is not a number"),
                 (dict(cog_mm=["0", "0", "100"]), "payload cog_mm is not a number"),
                 (dict(cog_mm=[0.0, 0.0, "100"]), "payload cog_mm is not a number"),
                 (dict(cog_mm=np.array(["0", "0", "100"])), "payload cog_mm is not a number"),
                 (dict(cog_mm=np.array([0.0, 0.0, "100"], dtype=object)), "payload cog_mm is not a number"),
                 (dict(changer=dict(chg, mass_kg="10")), "changer mass_kg is not a number"),
                 (dict(changer=dict(chg, mass_kg=10.0, inertia_kgm2=[["1", 0, 0], [0, 1, 0], [0, 0, 1]])),
                  "changer inertia_kgm2 is not a number"),
                 (dict(changer=chg, changer_shift_mm="120"), "changer_shift_mm is not a number"),
                 (dict(tilt_deg="5"), "tilt_deg is not a number")]
        for kw, why in cases:
            args = dict(dict(mass_kg=40.0, cog_mm=[0.0, 0.0, 100.0]), **kw)
            v = LD.check_load(robot, args.pop("mass_kg"), args.pop("cog_mm"), J, **args)
            assert not v.ok and v.diagram_allowed_kg is None and v.mass_kg is None, (robot, kw)
            assert len(v.refusals) == 1 and why in v.refusals[0], (robot, kw, v.refusals)
        v = LD.check_load(robot, 40.0, [0.0, 0.0, 100.0], [[1, 0, 0], [0, "1", 0], [0, 0, 1]])
        assert not v.ok and "payload inertia_kgm2 is not a number" in v.refusals[0], v.refusals
        for m in (False, True, np.bool_(False), "0.1", "0", b"0", None, nan, inf, -0.1, 1.0, [0.1, 0.2]):
            with pytest.raises(ValueError, match="margin must be a number in"):
                LD.check_load(robot, 40.0, [0.0, 0.0, 100.0], J, margin=m)
    # cylinder sizes: finite numbers above 0 mm
    assert LD.cylinder_load(40.0, 250.0, 120.0)["mass_kg"] == 40.0
    for dia, h, why in ((-250.0, 120.0, "diameter_mm is not above 0"), (250.0, -120.0, "height_mm is not above 0"),
                        (0.0, 120.0, "diameter_mm is not above 0"), (250.0, 0.0, "height_mm is not above 0"),
                        (-0.0, 120.0, "diameter_mm is not above 0"),
                        (inf, 120.0, "diameter_mm is not finite"), (250.0, nan, "height_mm is not finite"),
                        (-inf, 120.0, "diameter_mm is not finite"),
                        ("250", 120.0, "diameter_mm is not a number"), (250.0, True, "height_mm is not a number")):
        with pytest.raises(ValueError, match=why):
            LD.cylinder_load(40.0, dia, h, (0.0, 0.0, 60.0))
    with pytest.raises(ValueError, match="cog_mm is not a number"):
        LD.cylinder_load(40.0, 250.0, 120.0, ("0", 0.0, 60.0))
    # post.payload: the centre of gravity and the inertia are three finite numbers (inertia not below 0) or unknown
    assert post.payload({"mass": 5.0, "cog": [1, 2, 3], "inertia": [0.1, 0.2, 0.0]}) == (5.0, [1.0, 2.0, 3.0],
                                                                                          [0.1, 0.2, 0.0])
    assert post.payload({"mass": 5.0, "cog": np.array([1.0, 2.0, 3.0])})[1] == [1.0, 2.0, 3.0]
    for c in ([True, 0, 0], [np.bool_(False), 0, 0], [nan, 0, 0], [0, 0, inf], [0, -inf, 0], ["1", 0, 0],
              [0, 0, None], "abc", [1.0, 2.0], [1.0, 2.0, 3.0, 4.0], 5.0, np.array([1.0, nan, 3.0])):
        m_, cog_, _ = post.payload({"mass": 5.0, "cog": c, "inertia": [0.1, 0.2, 0.3]})
        assert m_ == 5.0 and cog_ is None, c
    for j in ([inf, 1, 1], [nan, 1, 1], [1, 1, -inf], [True, 1, 1], ["1", 1, 1], [-1.0, 1, 1], [1, 1, None],
              "abc", [1.0, 2.0]):
        m_, cog_, j_ = post.payload({"mass": 5.0, "cog": [1, 2, 3], "inertia": j})
        assert m_ == 5.0 and cog_ == [1.0, 2.0, 3.0] and j_ is None, j


def test_an_inertia_tensor_is_finite_symmetric_psd_with_no_negative_moment_or_refused():
    """Wiresaw fixes 6, finding 2 (audit of round 5): a negative inertia passed check_load and subtracted from the
    wrist inertia (irb6700, 80 kg, diag(-500, -500, -500): ja5 -487.2, ja6 -500, ok). A payload, changer or combined
    part inertia must be 3 rows of 3 finite real numbers, no negative diagonal moment, symmetric and positive
    semi-definite: refused with the reason. Controls: diag(500, 500, 500) is checked and refused on the limit, a valid
    tensor with products of inertia passes."""
    from lithocam import load_diagram as LD
    big = LD.check_load("irb6700", 80.0, [0.0, 0.0, 100.0], np.diag([500.0] * 3).tolist())
    assert not big.ok and big.ja5_kgm2 > 195.0 and "inertia" in big.refusals[0]                 # control: checked
    good = [[2.0, 0.5, 0.0], [0.5, 2.0, 0.0], [0.0, 0.0, 1.0]]
    chg = LD.cylinder_load(40.0, 250.0, 120.0, (0.0, 0.0, 60.0))
    for robot in ("kr120", "irb6700"):
        assert LD.check_load(robot, 40.0, [0.0, 0.0, 100.0], good).ok, robot
        assert LD.check_load(robot, 40.0, [0.0, 0.0, 100.0], np.array(good)).ok, robot
        assert LD.check_load(robot, 40.0, [0.0, 0.0, 100.0], good, changer=dict(chg, inertia_kgm2=good)).ok, robot
    bads = [(np.diag([-500.0] * 3).tolist(), "negative moment"), (np.diag([1.0, -1e-12, 1.0]).tolist(), "negative moment"),
            ([[1.0, 2.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], "not symmetric"),
            ([[1.0, 5.0, 0.0], [5.0, 1.0, 0.0], [0.0, 0.0, 1.0]], "not positive semi-definite"),
            ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, float("nan")]], "not finite"),
            ([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], "is not a number"),          # flat 9: refused, not reshaped
            (np.eye(3).reshape(-1), "is not a number"), ([1.0, 1.0, 1.0], "is not a number"),
            ([[1.0, 0.0], [0.0, 1.0]], "is not a number"), (np.eye(4), "is not a number"),
            ([[True, 0, 0], [0, 1, 0], [0, 0, 1]], "is not a number"), (np.eye(3).astype(complex), "is not a number")]
    for J, why in bads:
        for robot in ("kr120", "irb6700"):
            v = LD.check_load(robot, 80.0, [0.0, 0.0, 100.0], J)
            assert not v.ok and v.ja5_kgm2 is None and len(v.refusals) == 1, (robot, J, v)
            assert "payload inertia_kgm2" in v.refusals[0] and why in v.refusals[0], (robot, J, v.refusals)
            v = LD.check_load(robot, 40.0, [0.0, 0.0, 100.0], good, changer=dict(chg, inertia_kgm2=J))
            assert not v.ok and v.ja5_kgm2 is None and "changer inertia_kgm2" in v.refusals[0], (robot, J)
        with pytest.raises(ValueError, match="part 1 inertia_kgm2"):
            LD.combine_loads([chg, dict(chg, inertia_kgm2=J)])


def test_load_and_payload_numbers_are_real_numbers_of_the_right_shape():
    """Wiresaw fixes 6, finding 3 (audit of round 5): bytearray(b"5") passed check_load, cylinder_load and post.payload;
    np.array("5.0") passed post.payload; a 1-element list mass, margin or diameter crashed (TypeError). Only an int, a
    float or a numpy real scalar is a number; a vector is a flat list, tuple or 1-d real array of the right length.
    Everything else is refused with a reason (check_load), a ValueError (cylinder_load, margin) or unknown (payload)."""
    from lithocam import load_diagram as LD, post
    J = np.diag([1.0, 1.0, 1.0]).tolist()
    for robot in ("kr120", "irb6700"):                                                    # controls
        for m, c in ((40.0, [0.0, 0.0, 100.0]), (40, (0, 0, 100)), (np.float32(40.0), np.array([0.0, 0.0, 100.0])),
                     (np.int64(40), np.array([0, 0, 100]))):
            assert LD.check_load(robot, m, c, J).ok, (robot, m, c)
    not_numbers = (bytearray(b"5"), np.array("40.0"), np.array(40.0), [40.0], (40.0,), np.array([40.0]),
                   complex(40.0, 0.0), np.complex128(40.0), {"kg": 40.0}, b"40")
    for robot in ("kr120", "irb6700"):
        for m in not_numbers:
            v = LD.check_load(robot, m, [0.0, 0.0, 100.0], J)
            assert not v.ok and v.mass_kg is None and "payload mass_kg is not a number" in v.refusals[0], (robot, m)
            with pytest.raises(ValueError, match="margin must be a number in"):
                LD.check_load(robot, 40.0, [0.0, 0.0, 100.0], J, margin=m)
        for c in ([[0.0, 0.0, 100.0]], np.array([[0.0, 0.0, 100.0]]), [bytearray(b"0"), 0.0, 100.0],
                  [np.array("0"), 0.0, 100.0], [np.array(0.0), 0.0, 100.0], np.array(["0", "0", "100"]),
                  bytearray(b"abc"), [0.0, 0.0, 100.0j]):
            v = LD.check_load(robot, 40.0, c, J)
            assert not v.ok and v.mass_kg is None and "payload cog_mm is not a number" in v.refusals[0], (robot, c)
    for bad in (dict(mass_kg=bytearray(b"5")), dict(mass_kg=[5.0]), dict(diameter_mm=[250.0]),
                dict(height_mm=np.array("120")), dict(diameter_mm=bytearray(b"9")), dict(cog_mm=[[0.0, 0.0, 60.0]])):
        kw = dict(dict(mass_kg=40.0, diameter_mm=250.0, height_mm=120.0, cog_mm=(0.0, 0.0, 60.0)), **bad)
        with pytest.raises(ValueError, match="is not a number"):
            LD.cylinder_load(**kw)
    # post.payload: a number is a real number; three numbers are a flat list, tuple or 1-d real array
    assert post.payload({"mass": np.float64(5.0), "cog": (1, 2, 3), "inertia": np.array([1, 2, 3])}) == (
        5.0, [1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    for m in (bytearray(b"5.0"), np.array("5.0"), np.array(5.0), [5.0], (5.0,), complex(5.0, 0.0), b"5"):
        assert post.payload({"mass": m})[0] is None, m
    for v in ([np.array("1"), 0, 0], [bytearray(b"1"), 0, 0], [np.array(1.0), 0, 0], [[1.0], 0, 0],
              np.array([[1.0, 2.0, 3.0]]), np.array(["1", "2", "3"]), [1j, 0, 0], bytearray(b"123")):
        m_, cog_, j_ = post.payload({"mass": 5.0, "cog": v, "inertia": v})
        assert m_ == 5.0 and cog_ is None and j_ is None, v


def test_a_negative_or_non_finite_changer_shift_is_refused():
    """Wiresaw fixes 6 (coordinator, audit of round 5): changer_shift_mm=-500 lowered Lz to 0, toward more allowed mass
    (the unsafe side). A tool changer only adds stack height: a negative, non-finite or non-number shift is refused
    with one reason, with or without a changer. Controls: 0 and a positive shift are checked; a larger shift raises
    Lz."""
    from lithocam import load_diagram as LD
    J = np.diag([1.0, 1.0, 1.0]).tolist()
    chg = LD.cylinder_load(10.0, 250.0, 120.0, (0.0, 0.0, 60.0))
    for robot in ("kr120", "irb6700"):
        v0 = LD.check_load(robot, 40.0, [0.0, 0.0, 100.0], J, changer=chg, changer_shift_mm=0.0)
        v1 = LD.check_load(robot, 40.0, [0.0, 0.0, 100.0], J, changer=chg, changer_shift_mm=120.0)
        assert v0.ok and v1.ok and v1.lz_mm > v0.lz_mm, robot
        assert LD.check_load(robot, 40.0, [0.0, 0.0, 100.0], J, changer=chg, changer_shift_mm=-0.0).ok, robot
        for s, why in ((-500.0, "changer_shift_mm is negative"), (-1e-9, "changer_shift_mm is negative"),
                       (-1, "changer_shift_mm is negative"), (float("nan"), "changer_shift_mm is not finite"),
                       (float("inf"), "changer_shift_mm is not finite"), (-float("inf"), "changer_shift_mm is not finite"),
                       (True, "changer_shift_mm is not a number"), ([120.0], "changer_shift_mm is not a number")):
            for c in (chg, None):
                v = LD.check_load(robot, 40.0, [0.0, 0.0, 100.0], J, changer=c, changer_shift_mm=s)
                assert not v.ok and v.lz_mm is None and v.diagram_allowed_kg is None, (robot, s, c)
                assert len(v.refusals) == 1 and why in v.refusals[0], (robot, s, v.refusals)


def test_a_stated_cog_that_is_not_three_finite_numbers_is_not_stated(tmp_path):
    """Wiresaw fixes 6, finding 4 (audit of round 5): mass_properties() returned a NaN or bool cog_mm as case "stated"
    when total_kg was valid. A stated centre of gravity counts only as three finite real numbers (not a bool, a text,
    a nested list); else it is not stated: the case is not "stated", no wire load, and the text says why. Control: a
    real cog_mm is stated."""
    d = E.from_bow("kr120")
    d["wire"]["diameter_mm"] = 7.0
    for b in d["bodies"]:
        b.pop("mass_kg", None)
        b.pop("density_kg_m3", None)
    d["mass"] = {"total_kg": 80.0, "cog_mm": [100.0, -40.0, 350.0], "source": "test"}
    E.write(d, tmp_path / "bow.json")
    ee = E.load(tmp_path / "bow.json")
    mp = ee.mass_properties()
    assert mp["case"] == "stated" and mp["cog"] == [100.0, -40.0, 350.0] and ee.wire_load("W") is not None
    ee.data["mass"]["cog_mm"] = np.array([100, -40, 350])
    assert ee.mass_properties()["case"] == "stated"                                       # a 1-d int array counts
    nan, inf = float("nan"), float("inf")
    for c in ([nan, 0, 100], [0, inf, 100], [0, 0, -inf], [True, 0, 100], [np.bool_(False), 0, 100], ["1", 0, 100],
              [1, 2], [1, 2, 3, 4], [[1, 2, 3]], "abc", 5.0, [None, 0, 100], [bytearray(b"1"), 0, 100],
              [np.array(1.0), 0, 100], np.array([nan, 0.0, 100.0]), np.array(["1", "0", "100"])):
        ee.data["mass"]["cog_mm"] = c
        mp = ee.mass_properties()
        assert mp["case"] != "stated" and ee.wire_load("W") is None, (c, mp)
        assert mp["cog"] is None or all(math.isfinite(x) for x in mp["cog"]), (c, mp)
        assert "mass.cog_mm is not three finite numbers" in mp["text"], (c, mp)


def test_load_diagram_reading_uncertainty_is_stated_as_5_percent():
    """Cross-check 3 (audit item 1, weak): the stated +/-5 % reading uncertainty comes from READING_UNCERTAINTY in
    every warning, the KR120 reading note included."""
    from lithocam import load_diagram as LD
    assert LD.READING_UNCERTAINTY == 0.05
    for robot in ("irb6700", "kr120"):
        w = [x for x in LD.check_load(robot, 60.0, [0.0, 0.0, 100.0]).warnings if "reading uncertainty" in x]
        assert w and all("+/-5 % reading uncertainty" in x for x in w), (robot, w)
    assert "+/-5 % reading uncertainty" in LD.DIAGRAMS["kr120"].reading_note


def _stated_bow(tmp_path, **mass):
    d = E.from_bow("kr120")
    d["wire"]["diameter_mm"] = 7.0
    for b in d["bodies"]:
        b.pop("mass_kg", None)
        b.pop("density_kg_m3", None)
    d["mass"] = dict({"total_kg": 80.0, "cog_mm": [100.0, -40.0, 350.0], "source": "test"}, **mass)
    E.write(d, tmp_path / "bow.json")
    return E.load(tmp_path / "bow.json")


def test_a_stated_inertia_that_is_not_an_inertia_tensor_is_not_stated(tmp_path):
    """Wiresaw fixes 7, finding 1 (audit of round 6): mass_properties() passed mass.inertia_kgm2 unchecked: diag(-500),
    a bool row and NaN were case "stated" into wire_load, a flat 9 raised a raw TypeError and a text a raw ValueError.
    The inertia is checked as load_diagram checks it (3 rows of 3 finite real numbers, no negative diagonal moment,
    symmetric, PSD); a bad one makes the stated data not stated (no wire load) and the text says why. Controls: a real
    tensor, a (3, 3) int array and no inertia stay stated."""
    from lithocam import load_diagram as LD
    good =[[2.0, 0.5, 0.0], [0.5, 2.0, 0.0], [0.0, 0.0, 1.0]]
    ee = _stated_bow(tmp_path)
    assert ee.mass_properties()["case"] == "stated" and ee.mass_properties()["inertia_kgm2"] is None  # control
    for J in (good, np.array(good), np.diag([1, 2, 3])):
        ee.data["mass"]["inertia_kgm2"] = J
        mp = ee.mass_properties()
        assert mp["case"] == "stated" and np.allclose(mp["inertia_kgm2"], np.asarray(J, float)), (J, mp)
        assert np.allclose(ee.wire_load("W")["inertia_kgm2"], np.asarray(J, float))
    nan = float("nan")
    for J in (np.diag([-500.0] * 3).tolist(), [[True, 0, 0], [0, 1, 0], [0, 0, 1]], [[1, 0, 0], [0, 1, 0], [0, 0, nan]],
              [1, 0, 0, 0, 1, 0, 0, 0, 1], "bad", np.eye(3).reshape(-1), [[1.0, 2.0, 0.0], [0.0, 1.0, 0.0], [0, 0, 1]],
              [[1.0, 5.0, 0.0], [5.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [[10 ** 400, 0, 0], [0, 1, 0], [0, 0, 1]],
              [[1, 0, 0], [0, 1, 0], [0, 0, bytearray(b"1")]], np.eye(3).astype(complex), 5.0):
        ee.data["mass"]["inertia_kgm2"] = J
        mp = ee.mass_properties()                                       # never a raw error
        assert mp["case"] != "stated" and mp["inertia_kgm2"] is None and ee.wire_load("W") is None, (J, mp)
        assert "mass.inertia_kgm2" in mp["text"] and "not used" in mp["text"], (J, mp)
        # wiresaw fixes 8, finding 1: never checked from another case (the volume case passed an overloaded bow):
        # the mass is not known, so the load check refuses
        assert mp["case"] == "unknown" and mp["mass"] is None and mp["cog"] is None, (J, mp)
        v = LD.check_end_effector(ee, "irb6700")
        assert not v.ok and v.mass_kg is None and v.lz_mm is None and "required" in v.refusals[0], (J, v)


def test_one_real_number_check_for_end_effector_load_diagram_and_post(tmp_path):
    """Wiresaw fixes 7, finding 2 (audit of round 6): endeffector._filled took bytearray(b"80"), np.array("80.0") and
    a 0-d np.array(80.0) as total_kg 80, unlike load_diagram and post. One check (lithocam.realnum) decides for all
    three: a value is a mass in each of them, or in none."""
    from lithocam import load_diagram as LD, post
    J = np.eye(3).tolist()
    for v in (80, 80.0, np.float32(80.0), np.int64(80)):                                   # controls
        assert E._filled(v) and LD.check_load("kr120", v, [0.0, 0.0, 100.0], J).ok and post.payload({"mass": v})[0]
        ee = _stated_bow(tmp_path)
        ee.data["mass"]["total_kg"] = v
        assert ee.mass_properties()["case"] == "stated", v
    for v in (bytearray(b"80"), np.array("80.0"), np.array(80.0), np.array([80.0]), b"80", "80", True, np.bool_(True),
              None, complex(80.0, 0.0), float("nan"), float("inf"), 10 ** 400, [80.0]):
        assert not E._filled(v), v
        assert post.payload({"mass": v})[0] is None, v
        if v is not None:
            assert not LD.check_load("kr120", v, [0.0, 0.0, 100.0], J).ok, v
        ee = _stated_bow(tmp_path)
        ee.data["mass"]["total_kg"] = v
        for b in ee.data["bodies"]:
            b["mass_kg"] = v
            b["density_kg_m3"] = v
        mp = ee.mass_properties()
        assert mp["case"] == "unknown" and mp["mass"] is None and ee.wire_load("W") is None, (v, mp)


def test_numbers_too_large_for_a_float_are_refused_never_a_raw_overflow():
    """Wiresaw fixes 7, finding 5 (audit of round 6): 10**400 raised a raw OverflowError in check_load, post.payload
    and endeffector._cog3, and a finite CoG of 1e300 mm overflowed the moments. Each is refused with its reason (check
    _load), not known (post.payload) or not stated (_cog3). No physical bound is set: the limit is the float range."""
    from lithocam import load_diagram as LD, post
    J = np.eye(3).tolist()
    big = 10 ** 400
    chg = LD.cylinder_load(10.0, 250.0, 120.0, (0.0, 0.0, 60.0))
    for robot in ("kr120", "irb6700"):
        assert LD.check_load(robot, 40.0, [0.0, 0.0, 100.0], J, changer=chg).ok                 # control
        for kw, why in ((dict(mass_kg=big), "payload mass_kg is too large for a float"),
                        (dict(mass_kg=-big), "payload mass_kg is too large for a float"),
                        (dict(cog_mm=[0, 0, big]), "payload cog_mm is too large for a float"),
                        (dict(cog_mm=np.array([0, 0, big], dtype=object)), "payload cog_mm is too large for a float"),
                        (dict(inertia_kgm2=[[big, 0, 0], [0, 1, 0], [0, 0, 1]]), "inertia_kgm2 is too large"),
                        (dict(changer_shift_mm=big), "changer_shift_mm is too large for a float"),
                        (dict(tilt_deg=big), "tilt_deg is too large for a float"),
                        (dict(changer=dict(chg, mass_kg=big)), "changer mass_kg is too large for a float"),
                        (dict(cog_mm=[0.0, 0.0, 1e300]), "overflow a float"),
                        (dict(mass_kg=1e300, cog_mm=[1e300, 0.0, 100.0]), "overflow a float"),
                        (dict(changer_shift_mm=1e308, changer=chg), "overflow a float")):
            args = dict(dict(mass_kg=40.0, cog_mm=[0.0, 0.0, 100.0], inertia_kgm2=J), **kw)
            v = LD.check_load(robot, args.pop("mass_kg"), args.pop("cog_mm"), args.pop("inertia_kgm2"), **args)
            assert not v.ok and v.mass_kg is None and v.ja5_kgm2 is None, (robot, kw, v)
            assert len(v.refusals) == 1 and why in v.refusals[0], (robot, kw, v.refusals)
        with pytest.raises(ValueError, match="margin must be a number in"):
            LD.check_load(robot, 40.0, [0.0, 0.0, 100.0], J, margin=big)
    with pytest.raises(ValueError, match="mass_kg is too large for a float"):
        LD.cylinder_load(big, 250.0, 120.0)
    with pytest.raises(ValueError, match="part 0 cog_mm is too large for a float"):
        LD.combine_loads([dict(chg, cog_mm=[0, 0, big])])
    assert post.payload({"mass": big, "cog": [0, 0, 1], "inertia": [1, 1, 1]}) == (None, [0.0, 0.0, 1.0], [1.0] * 3)
    assert post.payload({"mass": 5.0, "cog": [0, 0, big], "inertia": [big, 1, 1]}) == (5.0, None, None)
    assert E._cog3([0, 0, big]) is None and E._cog3([0, 0, 1]) == [0.0, 0.0, 1.0]


def test_a_bad_stated_mass_datum_never_falls_back_to_another_case(tmp_path):
    """Wiresaw fixes 8, finding 1 (audit of round 7): a bad mass.inertia_kgm2 dropped the stated centre of gravity
    but kept total_kg, so the case fell back to "volume" (Lz 218.7 mm) and an overloaded 105 kg bow at Lz 500 mm on
    the KR120 went from REFUSED to PASS. Any stated mass datum that is present but not a value makes all the stated
    mass data not filled: case "unknown", the load check refuses, no wire load, a spindle file gives mass 0 (not
    known). Controls: the valid file is refused for its load; None or 0 is "not entered" and lets the next case run."""
    from lithocam import load_diagram as LD
    ee = _stated_bow(tmp_path, total_kg=105.0, cog_mm=[200.0, 0.0, 500.0])
    v = LD.check_end_effector(ee, "kr120")
    assert ee.mass_properties()["case"] == "stated" and not v.ok and v.lz_mm == 500.0          # control: refused
    nan = float("nan")
    bad_mass = [("inertia_kgm2", np.diag([-500.0] * 3).tolist()), ("inertia_kgm2", [[1, 0, 0], [0, 1, 0], [0, 0, nan]]),
                ("inertia_kgm2", "bad"), ("cog_mm", [nan, 0.0, 500.0]), ("cog_mm", [True, 0, 500]),
                ("density_kg_m3", -5.0), ("density_kg_m3", "2700"), ("total_kg", -105.0), ("total_kg", nan)]
    bad_body = [("mass_kg", -5.0), ("mass_kg", True), ("density_kg_m3", float("inf")), ("mass_kg", 10 ** 400)]
    for where, key, val in [("mass", k, x) for k, x in bad_mass] + [("body", k, x) for k, x in bad_body]:
        ee = _stated_bow(tmp_path, total_kg=105.0, cog_mm=[200.0, 0.0, 500.0])
        (ee.data["mass"] if where == "mass" else ee.data["bodies"][0])[key] = val
        mp = ee.mass_properties()
        assert mp["case"] == "unknown" and mp["mass"] is None and mp["cog"] is None, (where, key, val, mp)
        assert "not used" in mp["text"] and key in mp["text"] and "SIMULATION ONLY" in mp["text"], (key, mp)
        assert ee.wire_load("W") is None, (where, key, val)
        for robot in ("kr120", "irb6700"):
            v = LD.check_end_effector(ee, robot)
            assert not v.ok and v.mass_kg is None and v.lz_mm is None, (where, key, val, robot, v)
    # not entered (None or 0) is no problem: the stated case stays, and the bow stays refused for its load
    for key, val in (("inertia_kgm2", None), ("density_kg_m3", None), ("density_kg_m3", 0)):
        ee = _stated_bow(tmp_path, total_kg=105.0, cog_mm=[200.0, 0.0, 500.0])
        ee.data["mass"][key] = val
        assert ee.mass_properties()["case"] == "stated" and not LD.check_end_effector(ee, "kr120").ok, (key, val)
    ee = _stated_bow(tmp_path, total_kg=105.0, cog_mm=[200.0, 0.0, 500.0])
    ee.data["bodies"][0]["mass_kg"] = 0
    assert ee.mass_properties()["case"] == "stated"
    # a spindle file: a bad stated inertia gives no mass (0, not known) and no stated CoG to the studio, never the
    # volume CoG posted as cog_case "stated"
    sp = spindles.PRESETS["kr120_clay_extruder"]
    d = E.from_spindle(sp)
    d["mass"] = dict(d.get("mass") or {}, total_kg=35.0, inertia_kgm2=np.diag([-500.0] * 3).tolist())
    ee = E.from_dict(d)
    assert ee.mass_properties()["case"] == "unknown"
    s2 = ee.to_spindle()
    assert s2.mass_kg == 0.0 and s2.cog_mm is None
    tool = type("T", (), dict(id="N", kind="Nozzle", diameter=10.0, flute_length=0.0, stickout=20.0,
                              shank_diameter=0.0))()
    assert cog.tool_payload(s2, tool, 20.0)["mass"] is None


def test_cylinder_and_combined_loads_refuse_an_overflow_and_allowed_mass_takes_only_real_numbers():
    """Wiresaw fixes 8, finding 3 (audit of round 7): cylinder_load(1e300, 1e300, 1e300) gave an inf inertia,
    combine_loads of two 1e308 kg parts gave inf and NaN, and allowed_mass_kg read Lz True as 1 mm and raised a raw
    OverflowError on 10**400. The loads are refused (LoadOverflow, a ValueError); allowed_mass_kg is None for what is
    not a finite real number (realnum). Controls: real loads and real Lz, Lxy (numpy scalars too)."""
    from lithocam import load_diagram as LD
    c = LD.cylinder_load(10.0, 250.0, 120.0, (0.0, 0.0, 60.0))                                   # control
    assert c["mass_kg"] == 10.0 and np.all(np.isfinite(c["inertia_kgm2"]))
    for args in ((1e300, 1e300, 1e300), (1e308, 1e200, 1.0), (1.0, 1e300, 1.0), (1.0, 1.0, 1e300)):
        with pytest.raises(LD.LoadOverflow, match="overflows a float"):
            LD.cylinder_load(*args)
    ok = LD.combine_loads([c, dict(c, cog_mm=[0.0, 0.0, 200.0])])                              # control
    assert ok["mass_kg"] == 20.0 and np.all(np.isfinite(ok["inertia_kgm2"]))
    for parts in ([{"mass_kg": 1e308, "cog_mm": [0, 0, 0]}, {"mass_kg": 1e308, "cog_mm": [0, 0, 1]}],
                  [{"mass_kg": 1e300, "cog_mm": [0, 0, 1e300]}, {"mass_kg": 1.0, "cog_mm": [0, 0, 0]}],
                  [{"mass_kg": 1.0, "cog_mm": [0, 0, 1e308]}, {"mass_kg": 1.0, "cog_mm": [0, 0, -1e308]}],
                  [{"mass_kg": 1.0, "cog_mm": [0, 0, 0], "inertia_kgm2": np.diag([1.7e308] * 3).tolist()},
                   {"mass_kg": 1.0, "cog_mm": [0, 0, 0], "inertia_kgm2": np.diag([1.7e308] * 3).tolist()}]):
        with pytest.raises(LD.LoadOverflow, match="overflows a float"):
            LD.combine_loads(parts)
    for robot in ("kr120", "irb6700"):                     # through check_load: one refusal, never a raw error
        v = LD.check_load(robot, 40.0, [0.0, 0.0, 100.0], changer={"mass_kg": 1e308, "cog_mm": [0, 0, 1e308]})
        assert not v.ok and v.mass_kg is None and "overflow a float" in v.refusals[0], (robot, v.refusals)
    curves = LD.DIAGRAMS["kr120"].curves_mm
    want = LD.allowed_mass_kg(curves, 100.0, 50.0)
    assert want is not None and LD.allowed_mass_kg(curves, np.float32(100.0), np.int64(50)) == want     # controls
    for lz, lxy in ((True, 0.0), (100.0, False), (np.bool_(True), 0.0), (10 ** 400, 0.0), (100.0, 10 ** 400),
                    ("100", 0.0), (float("nan"), 0.0), (100.0, float("inf")), (np.array(100.0), 0.0), ([100.0], 0.0)):
        assert LD.allowed_mass_kg(curves, lz, lxy) is None, (lz, lxy)            # never a raw OverflowError
    pts = curves[sorted(curves)[0]]
    for lxy in (True, 10 ** 400, "1", float("nan")):
        assert LD.allowed_lz_mm(pts, lxy) == 0.0, lxy


def test_an_inertia_whose_eigenvalues_are_not_finite_is_no_psd_proof(monkeypatch):
    """Wiresaw fixes 8, finding 4 (audit of round 7, mutation W7_05c survived): _bad_inertia refuses a tensor whose
    least eigenvalue is not finite. With finite entries LAPACK gives -inf here (caught by the < test anyway), so the
    NaN and +inf answers are injected: a NaN compares False with every bound and +inf is above it, so without the
    isfinite test both would pass as positive semi-definite. Control: the true eigenvalues pass."""
    from lithocam import load_diagram as LD
    J = np.diag([2.0, 3.0, 1.0]).tolist()
    assert LD._bad_inertia("J", J) == [] and LD.check_load("kr120", 40.0, [0.0, 0.0, 100.0], J).ok        # control
    real = np.linalg.eigvalsh
    for bad in (np.array([float("nan"), 1.0, 2.0]), np.array([float("inf")] * 3), np.array([float("nan")] * 3)):
        monkeypatch.setattr(LD.np.linalg, "eigvalsh", lambda a, _b=bad: _b)
        why = LD._bad_inertia("J", J)
        assert why and "not positive semi-definite" in why[0], (bad, why)
        v = LD.check_load("kr120", 40.0, [0.0, 0.0, 100.0], J)
        assert not v.ok and v.mass_kg is None and "positive semi-definite" in v.refusals[0], (bad, v.refusals)
        monkeypatch.setattr(LD.np.linalg, "eigvalsh", real)
    assert LD._bad_inertia("J", J) == []


def _bare_bow(tmp_path, **mass):
    """The KR120 bow with no body mass or density and the given mass data."""
    d = E.from_bow("kr120")
    d["wire"]["diameter_mm"] = 7.0
    for b in d["bodies"]:
        b.pop("mass_kg", None)
        b.pop("density_kg_m3", None)
    d["mass"] = dict(mass, source="test")
    E.write(d, tmp_path / "bare.json")
    return E.load(tmp_path / "bare.json")


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_an_overflowing_combined_mass_is_unknown_never_inf_or_nan(tmp_path):
    """Wiresaw fixes 9, finding 2 (audit of round 8): EndEffector._combine returned mass inf and CoG NaN as case
    per-body (every body 1e308 kg), volume (total 1e308 kg) or density (1e308 kg/m3). A combined mass or CoG that is
    not finite is case "unknown", mass None, and the load check refuses. Controls: real values give the cases."""
    from lithocam import load_diagram as LD
    ctl = {"per-body": None, "volume": None, "density": None}
    for case, big in (("per-body", 1e308), ("volume", 1e308), ("density", 1e308)):
        for v in (5.0 if case == "per-body" else 80.0 if case == "volume" else 2700.0, big):
            ee = _bare_bow(tmp_path)
            if case != "per-body":
                ee.data["mass"]["total_kg" if case == "volume" else "density_kg_m3"] = v
            else:
                for b in ee.data["bodies"]:
                    b["mass_kg"] = v
            mp = ee.mass_properties()
            if v != big:
                assert mp["case"] == case and math.isfinite(mp["mass"]), (case, mp)            # control
                ctl[case] = mp
                continue
            assert mp["case"] == "unknown" and mp["mass"] is None and mp["cog"] is None, (case, mp)
            assert "overflows a float" in mp["text"], mp
            assert not LD.check_end_effector(ee, "kr120").ok and ee.wire_load("W") is None
    assert all(ctl.values())


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_body_volume_that_cannot_share_the_total_is_unknown(tmp_path):
    """Planted fault W9_10 (audit of round 9): dropping the finite, above-0 check of the bodies' total volume in the
    volume case passed every test. A total volume of 0 mm3 (a raw ZeroDivisionError without it) or one that
    overflows a float is case unknown with that reason. Since wiresaw fixes 11 every size is at most
    endeffector.MAX_LENGTH_MM and a mesh volume must be finite and above 0, so neither total comes from a file any
    more: body_volume stands in for them (finite 1e308 mm3 bodies whose sum overflows, and 0 mm3 bodies). Control:
    the real volumes give case volume."""
    ee = _bare_bow(tmp_path, total_kg=80.0)
    assert ee.mass_properties()["case"] == "volume"                                              # control
    ee.body_volume = lambda b: (1e308, np.zeros(3))
    zero = _bare_bow(tmp_path, total_kg=80.0)
    zero.body_volume = lambda b: (0.0, np.zeros(3))
    for e in (ee, zero):
        mp = e.mass_properties()
        assert mp["case"] == "unknown" and mp["mass"] is None, mp
        assert "cannot share the stated total mass" in mp["text"], mp["text"]


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_body_size_that_is_no_size_is_unknown_never_a_raw_overflow(tmp_path):
    """Wiresaw fixes 10 (coordinator): a body diameter of 1e200 mm raised a raw OverflowError in body_volume
    (diameter ** 2), and 10**400 in every float() of a size. A size that is not a finite size above 0 (NaN, inf,
    10**400, a bool, a text, 0, negative) or whose volume overflows is case unknown with the body and the field
    named; the load check refuses (the machine post with it), validate names it, and the guard points and the cell
    raise EndEffectorError, never a raw error. Control: the shipped sizes."""
    from lithocam import load_diagram as LD
    for case in ({"total_kg": 80.0}, {"total_kg": 80.0, "cog_mm": [0.0, 0.0, 300.0]}, {}):
        for field_, bad in (("diameter", 1e200), ("diameter", float("nan")), ("length", float("inf")),
                            ("diameter", 10 ** 400), ("length", True), ("diameter", "180"), ("length", 0.0),
                            ("diameter", -5.0), ("size", [1e200, 1e200, 1.0]),("size", [10 ** 400, 1.0, 1.0]),
                            ("size", [float("nan"), 1.0, 1.0])):
            ee = _bare_bow(tmp_path, **case)
            if case == {}:
                for b in ee.data["bodies"]:
                    b["mass_kg"] = 5.0
            assert ee.mass_properties()["case"] != "unknown"                                    # control
            body = next(b for b in ee.data["bodies"] if b["shape"] == ("box" if field_ == "size" else "cylinder"))
            body[field_] = bad
            mp = ee.mass_properties()
            assert mp["case"] == "unknown" and mp["mass"] is None, (field_, bad, mp)
            assert "body {}".format(body["name"]) in mp["text"] and field_ in mp["text"] or \
                "overflows" in mp["text"] and body["name"] in mp["text"], (field_, bad, mp["text"])
            assert not LD.check_end_effector(ee, "kr120").ok and ee.wire_load("W") is None
            errs = E.validate(ee).errors                       # the schema names a bool or text, else the rule
            assert any(body["name"] in e or field_ in e for e in errs), (field_, bad, errs)
            with pytest.raises(E.EndEffectorError, match=body["name"]):
                ee.guard_points_m()
            with pytest.raises(E.EndEffectorError, match=body["name"]):
                ee.body_volume(body)


@needs_core
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_huge_sizes_origins_meshes_and_inertia_are_refused_never_a_raw_error(tmp_path, monkeypatch):
    """Wiresaw fixes 11 (audit of round 10, and survivors at endeffector 129, 152, 390, 596): finite but huge sizes
    passed ([1e-100, 1e155, 1e155] but not [1e155, 1e155, 1e-100], [1e155, 1, 1], length 1e200, a sphere of 1e103
    mm), a mesh scale of 1e155 passed validate, an origin or an inertia of 10**400 raised a raw OverflowError, and
    [inf, 0, 0] gave non-finite guard points. Every length is now at most endeffector.MAX_LENGTH_MM (a validity bound,
    nothing filled with it): mass unknown with the body named, a validate error, EndEffectorError in the guard points,
    body_volume and the cell. A mesh volume or centroid that is not finite (and above 0) is refused. Controls: the
    shipped bow; a 100 mm cube mesh at scale 1."""
    from lithocam import load_diagram as LD

    def bare():
        ee = _bare_bow(tmp_path, total_kg=80.0, cog_mm=[0.0, 0.0, 300.0])
        assert ee.mass_properties()["case"] == "stated" and E.validate(ee).ok                     # control
        return ee

    def refused(ee, name, why):
        mp = ee.mass_properties()
        assert mp["case"] == "unknown" and mp["mass"] is None and name in mp["text"], (why, mp["text"])
        assert not LD.check_end_effector(ee, "kr120").ok, why
        errs = E.validate(ee).errors                                     # never raises
        assert any(name in e for e in errs), (why, errs)
        with pytest.raises(E.EndEffectorError, match=name):
            ee.guard_points_m()

    for shape, edit in (("box", {"size": [1e-100, 1e155, 1e155]}), ("box", {"size": [1e155, 1e155, 1e-100]}),
                        ("box", {"size": [1e155, 1.0, 1.0]}), ("cylinder", {"length": 1e200}),
                        ("cylinder", {"diameter": 2e6}), ("sphere", {"diameter": 1e103})):
        ee = bare()
        body = next(b for b in ee.data["bodies"] if b["shape"] == ("cylinder" if shape == "sphere" else shape))
        if shape == "sphere":
            body.pop("length")
            body["shape"] = "sphere"
        body.update(edit)
        refused(ee, "body " + body["name"], (shape, edit))
        with pytest.raises(E.EndEffectorError, match=body["name"]):
            ee.body_volume(body)
    for xyz in ([10 ** 400, 0.0, 0.0], [float("inf"), 0.0, 0.0], [float("nan"), 0.0, 0.0], [2e6, 0.0, 0.0]):
        ee = bare()
        ee.data["bodies"][0]["origin"]["xyz"] = xyz
        refused(ee, "body " + ee.data["bodies"][0]["name"], xyz)
    ee = bare()
    ee.data["mass"]["inertia_kgm2"] = [[10 ** 400, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert any("inertia_kgm2" in e for e in E.validate(ee).errors)                               # never raises
    ee = bare()
    ee.data["mount"] = {"origin": {"xyz": [10 ** 400, 0, 0], "rpy": [0, 0, 0]}}
    assert any("mount origin" in e for e in E.validate(ee).errors)
    # wiresaw fixes 12 (survivors R12, R13): a body rpy and a TCP origin of 10**400 are named, never raised
    ee = bare()
    ee.data["bodies"][0]["origin"]["rpy"] = [10 ** 400, 0, 0]
    assert any("body {} origin rpy".format(ee.data["bodies"][0]["name"]) in e for e in E.validate(ee).errors)
    ee = bare()
    ee.data["tcp"][0]["origin"]["xyz"] = [10 ** 400, 0, 0]
    assert any("TCP {} origin xyz".format(ee.data["tcp"][0]["name"]) in e for e in E.validate(ee).errors)
    # a mesh body: its scale and its scaled vertices, its volume and centroid
    _cube_stl(tmp_path / "block.stl", 100.0)
    d = _custom_bow()
    d["kind"], d["id"] = "other", "counterweight"
    del d["wire"]
    d["bodies"] = [{"name": "block", "shape": "mesh", "file": "block.stl", "origin": {"xyz": [0, 0, 200],
                                                                                      "rpy": [0, 0, 0]},
                    "density_kg_m3": 2700.0}]
    E.write(d, tmp_path / "cw.json")
    for scale in (1.0, 1e155, 1e308, float("nan"), 0.0, 2e6, 1e5, "abc", True, None):  # 1e5: in bound, 5e6 mm
        # None: a stated scale that is no scale raised a raw TypeError (wiresaw fixes 12)
        ee = E.load(tmp_path / "cw.json")
        ee.data["bodies"][0]["scale"] = scale
        mp = ee.mass_properties()
        if isinstance(scale, float) and scale == 1.0:
            assert mp["case"] == "density" and E.validate(ee).ok                                 # control
            continue
        assert mp["case"] == "unknown" and "block" in mp["text"], (scale, mp)
        assert any("block" in e or "scale" in e for e in E.validate(ee).errors), scale     # the schema or the rule
    ee = E.load(tmp_path / "cw.json")
    for bad in ((1.0, np.array([float("nan"), 0.0, 0.0])), (float("inf"), np.zeros(3)), (float("nan"), np.zeros(3)),
                (0.0, np.zeros(3))):
        monkeypatch.setattr(E, "mesh_volume", lambda V, F, _b=bad: _b)
        with pytest.raises(E.EndEffectorError, match="block"):
            ee.body_volume(ee.data["bodies"][0])
        assert ee.mass_properties()["case"] == "unknown"
    monkeypatch.undo()
    ee = bare()                                                          # the cell: _shapes checks the sizes too
    pytest.importorskip("tesseract_robotics")
    body = ee.data["bodies"][0]
    body["size"] = [float("nan"), 1.0, 1.0]
    with pytest.raises(E.EndEffectorError, match=body["name"]):
        ee._shapes(body)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_finite_mass_far_from_the_flange_is_unknown_never_an_inf_cog(tmp_path):
    """Planted fault W9_11 (audit of round 9): dropping the finite check of the combined CoG in _combine passed
    every test. Finite body masses (1e304 kg each) with a body at x 1e5 mm (origins are bounded since wiresaw fixes
    11; 1e308 mm is refused there) give a CoG that overflows: case unknown, never an inf CoG passed on. Control: the
    bodies where they are give case per-body."""
    from lithocam import load_diagram as LD
    ee = _bare_bow(tmp_path)
    for b in ee.data["bodies"]:
        b["mass_kg"] = 1e304
    assert ee.mass_properties()["case"] == "per-body"                                            # control
    o = ee.data["bodies"][0].setdefault("origin", {})
    o["xyz"] = [1e5, 0.0, 0.0]
    mp = ee.mass_properties()
    assert mp["case"] == "unknown" and mp["mass"] is None and mp["cog"] is None, mp
    assert "not finite" in mp["text"] and not LD.check_end_effector(ee, "kr120").ok, mp["text"]


def test_body_masses_are_all_or_none(tmp_path):
    """Wiresaw fixes 9, finding 3: bodies[0] mass_kg 999 with the other bodies unset and mass.total_kg 10 skipped
    the per-body case and returned case volume, 10 kg: the stated 999 kg was dropped. A body that states its mass
    while another does not is a problem, named: case unknown, no fall back. The same for a body density with no
    density for the others. Controls: no body mass (volume), every body mass (per-body), a body density with the
    file's density for the rest (density)."""
    ee = _bare_bow(tmp_path, total_kg=10.0)
    assert ee.mass_properties()["case"] == "volume"                                              # control
    ee.data["bodies"][0]["mass_kg"] = 999.0
    mp = ee.mass_properties()
    assert mp["case"] == "unknown" and mp["mass"] is None, mp
    assert "states mass_kg but body" in mp["text"] and "all or none" in mp["text"], mp["text"]
    for b in ee.data["bodies"]:
        b["mass_kg"] = 2.0
    assert ee.mass_properties()["case"] == "per-body"                                            # control
    ee = _bare_bow(tmp_path, total_kg=10.0)
    ee.data["bodies"][0]["density_kg_m3"] = 2700.0
    mp = ee.mass_properties()
    assert mp["case"] == "unknown" and "states density_kg_m3 but body" in mp["text"], mp
    ee.data["mass"]["density_kg_m3"] = 7800.0                     # the others take the file's density: a value
    assert ee.mass_properties()["case"] == "density"


def test_a_mass_that_is_not_an_object_is_unknown_never_a_raw_error(tmp_path):
    """Wiresaw fixes 9, finding 4: mass = "bad" raised a raw AttributeError in mass_properties(). A mass that is not
    an object is case unknown, mass None, with the reason; the load check refuses. Control: mass absent."""
    from lithocam import load_diagram as LD
    ee = _bare_bow(tmp_path, total_kg=80.0)
    for bad in ("bad", 5.0, [80.0], True):
        ee.data["mass"] = bad
        mp = ee.mass_properties()
        assert mp["case"] == "unknown" and mp["mass"] is None and "mass is not an object" in mp["text"], (bad, mp)
        assert not LD.check_end_effector(ee, "kr120").ok
    ee.data.pop("mass")
    assert ee.mass_properties()["case"] == "unknown" and "not stated" in ee.mass_properties()["text"]
