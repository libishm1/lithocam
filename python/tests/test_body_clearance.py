# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Body clearances on the collision cell (robot.Cell pair margins, 2026-11-24), the holder link, and the round 8
refused-link fallback of program._plan_cl (it had no unit test)."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("tesseract_robotics")

from lithocam.studio import program  # noqa: E402


def _cell_with_box(gap_y_m=0.2):
    from lithocam.robot import Cell
    c = Cell("irb6700", cells_dir=program.CELLS)
    q = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 0.0])
    tip = c.fk(q)[:3, 3]
    c.add_box_obstacle("fixture_probe", (0.02, 0.02, 0.02), (tip[0], tip[1] + gap_y_m, tip[2]))
    return c, q


def test_pair_margin_refuses_a_link_closer_than_its_clearance():
    c, q = _cell_with_box()
    assert not c.in_collision(q)                                  # contact only: free
    c.set_body_clearance({("arm", "pedestal"): 250.0})
    assert ("link_6", "fixture_probe") in c.pair_margins()
    assert c.in_collision(q)                                      # 250 mm kept from a pedestal-class obstacle
    c.set_body_clearance({("arm", "table"): 250.0})               # another obstacle class: no effect here
    assert not c.in_collision(q)
    c.set_body_clearance({})
    assert not c.in_collision(q)


def test_margin_data_carries_the_pairs_and_the_default():
    c, _ = _cell_with_box()
    c.set_body_clearance({("arm", "pedestal"): 30.0}, {"arm": 5.0})
    assert c.pair_gap_mm("link_4", "fixture_probe") == pytest.approx(30.0)
    assert c.pair_gap_mm("cutter_tip", "fixture_probe") == 0.0     # the cutting part has no class
    d = c.margin_data(0.001)
    from lithocam.robot import TOUCH_TOL_M         # every margin carries the touch tolerance (touch is a hit)
    assert d.getMaxCollisionMargin() == pytest.approx(0.030 + TOUCH_TOL_M)
    assert d.getDefaultCollisionMargin() == pytest.approx(0.001 + TOUCH_TOL_M)


def _e1_clamp(clearance, xyz, **mount):
    """kr120 with an E1 turntable and a 60 mm clamp riding it at xyz (work frame, mm), set up by cellscene.prepare.
    `mount`: mounted_on="plate" for a clamp bolted into the plate (orchestrator decision 2026-12-07: a fixture may
    touch or enter its plate only when declared)."""
    from lithocam import cellscene
    from lithocam.studio import planner
    st = program.Station(robot="kr120", turntable={"diameter": 0.8, "height": 0.04, "driven": "e1"},
                         fixtures=[{"name": "clamp1", "size_mm": [60, 60, 60], "on_turntable": True,
                                    "origin": {"xyz": [float(v) for v in xyz], "rpy": [0, 0, 0]}, **mount}],
                         body_clearance=clearance)
    be = planner.make_backend(st, program.CELLS)
    be.cell.set_wire_tool(False)
    cellscene.prepare(be, st)
    return st, be


def test_a_fixture_on_an_e1_table_keeps_its_clearance_and_its_mount():
    """Audit of 2026-12-06: a fixture an E1 table carries is an active link; it was read as an "arm" body, so it kept
    no clearance from the robot (false clear) and got the arm's clearance from its own table (false hit)."""
    from lithocam.studio import cell_limits as CL, stock_guard
    q = np.array(program.HOME["kr120"])
    st, be = _e1_clamp({}, (0, 0, 40))
    at = be.cell.fk(q)[:3, 3] * 1000.0 - st.work_frame()[:3, 3] * 1000.0 + np.array([0.0, 0.0, -250.0])
    _, be = _e1_clamp({}, at)                                       # the clamp under the spindle (~100 mm)
    assert CL.body_class("fixture_clamp1") is None
    d, bl, ob = stock_guard.cell_gaps(be.cell, q[None], [0.0], band_mm=600.0)
    assert ob[0] == "fixture_clamp1" and np.isfinite(d[0])          # the clamp is measured as an obstacle
    b = CL.body_class(bl[0])
    assert b is not None and not be.in_collision(q, 0.0)
    for gap, hit in ((d[0] + 20.0, True), (d[0] - 20.0, False)):
        _, be = _e1_clamp({b: {"pedestal": gap}}, at)
        assert (bl[0], "fixture_clamp1") in be.cell.pair_margins()
        assert not any(a == "fixture_clamp1" for a, _ in be.cell.pair_margins())
        assert bool(be.in_collision(q, 0.0)) is hit                      # within its clearance of the robot: contact
    # an obstacle of any name the table carries (not a station fixture) is measured as an obstacle too
    _, be = _e1_clamp({}, (0, 0, 40))
    be.cell.add_box_obstacle("post_e1", (0.06, 0.06, 0.06), tuple(at / 1000.0), parent="turntable_e1_link")
    d, bl, ob = stock_guard.cell_gaps(be.cell, q[None], [0.0], band_mm=600.0)
    assert ob[0] == "post_e1" and np.isfinite(d[0]), (d, bl, ob)
    # a clamp bolted on the plate (its bottom 1 mm into the table top, 2 mm under the work frame): mounted, never
    # reported against the plate, also with arm and spindle clearances from the table
    for clr in ({}, {"arm": {"table": 20.0}, "spindle": {"table": 20.0}}):
        _, be = _e1_clamp(clr, (200.0, 0.0, 27.0), mounted_on="plate")     # declared (decision 2026-12-07)
        assert not any("fixture_clamp1" in p for p in be.cell.pair_margins())
        assert not be.in_collision(q, 0.0) and not be.in_collision(q, 1.0)


def _axis(cell, name, parent, axis, xyz):
    """A revolute external axis `name` from `parent` (a 0.5 x 0.5 x 0.02 m plate on `name + "_link"`)."""
    from tesseract_robotics.tesseract_common import Isometry3d, Translation3d
    from tesseract_robotics.tesseract_environment import AddLinkCommand
    from tesseract_robotics.tesseract_geometry import Box
    from tesseract_robotics.tesseract_scene_graph import Collision, Joint, JointLimits, JointType_REVOLUTE, Link
    lk = Link(name + "_link")
    c = Collision()
    c.geometry = Box(0.5, 0.5, 0.02)
    lk.collision.push_back(c)
    j = Joint(name)
    j.parent_link_name, j.child_link_name, j.type = parent, name + "_link", JointType_REVOLUTE
    j.axis = np.asarray(axis, float)
    j.limits = JointLimits(-3.0, 3.0, 0.0, 1.0, 1.0, 1.0)
    j.parent_to_joint_origin_transform = Isometry3d.Identity() * Translation3d(*[float(v) for v in xyz])
    assert cell.env.applyCommand(AddLinkCommand(lk, j))
    cell.ext_joints.append(name)
    cell.ext_values = np.zeros(len(cell.ext_joints))
    cell._mgr = None
    return name + "_link"


def _pose(cell, link, ext):
    s = cell.env.getState(list(cell.ext_joints), np.asarray(ext, float))
    return np.asarray(s.link_transforms[link].matrix(), dtype=float)


def test_a_fixture_on_the_turntable_rides_on_the_link_that_carries_the_part():
    """Audit of 2026-12-06 (round 4): on_turntable hard-coded turntable_e1*, so on a two-axis positioner (E1 tilt, E2
    turn plate under it) the clamp rode on the tilt cradle, was allowed against it, and hit the turn plate it is bolted
    to. The carrier is read from the scene graph: the axis link above the part, else the leaf of the axis chain."""
    from lithocam import cellscene
    from lithocam.studio import planner
    # bolted to the turn plate: declared (orchestrator decision 2026-12-07, a fixture may touch its plate only declared)
    fx = {"name": "clamp1", "size_mm": [60, 60, 60], "on_turntable": True, "mounted_on": "plate",
          "origin": {"xyz": [200.0, 0.0, 60.0], "rpy": [0, 0, 0]}}

    def two_axis(part):
        st = program.Station(robot="kr120", turntable={"diameter": 0.8, "height": 0.04, "driven": "e1"},
                             fixtures=[dict(fx)])
        be = planner.make_backend(st, program.CELLS)
        e2 = _axis(be.cell, "turntable_e2", "turntable_e1_link", (1.0, 0.0, 0.0), (0.0, 0.0, 0.1))
        if part:
            be.cell.add_box_obstacle("part", (0.1, 0.1, 0.1), (0.0, 0.0, 0.2), parent=e2)
        return st, be

    for part in (True, False):
        st, be = two_axis(part)
        assert cellscene.table_link(be.cell) == "turntable_e2_link"
        cellscene.apply(be, st)
        cell = be.cell
        sg = cell.env.getSceneGraph()
        assert str(sg.getInboundJoints("fixture_clamp1")[0].parent_link_name) == "turntable_e2_link", part
        acm = cell.env.getAllowedCollisionMatrix()
        assert acm.isCollisionAllowed("fixture_clamp1", "turntable_e2_link")          # bolted to the turn plate
        assert not acm.isCollisionAllowed("fixture_clamp1", "turntable_e1_link")      # the tilt cradle is checked
        T = cellscene.station_obstacles(st)[0][0]["T"]
        assert np.allclose(_pose(cell, "fixture_clamp1", [0.0, 0.0]), T, atol=1e-9)   # its stated place at E = 0
        for e in ([0.0, 0.7], [0.4, -1.1]):                                            # it turns and tilts with E2
            want = _pose(cell, "turntable_e2_link", e) @ np.linalg.inv(_pose(cell, "turntable_e2_link", [0, 0])) @ T
            assert np.allclose(_pose(cell, "fixture_clamp1", e), want, atol=1e-9), e
    # a one-axis table: the E1 link, as before
    _, be = _e1_clamp({}, (0, 0, 40))
    assert str(be.cell.env.getSceneGraph().getInboundJoints("fixture_clamp1")[0].parent_link_name) == \
        "turntable_e1_link"
    # a table kind with no one carrier: refused, never parented to a guess
    st, be = two_axis(False)
    _axis(be.cell, "turntable_e3", "world", (0.0, 0.0, 1.0), (1.0, 1.0, 0.0))     # a second table beside it
    with pytest.raises(ValueError, match="not known"):
        cellscene.apply(be, st)
    st = program.Station(robot="kr120", turntable={"diameter": 0.8, "height": 0.04, "driven": "e1"},
                         fixtures=[dict(fx)])
    be = planner.make_backend(st, program.CELLS)
    be.cell.add_box_obstacle("part", (0.1, 0.1, 0.1), (2.0, 0.0, 0.2))              # the part on no axis
    with pytest.raises(ValueError, match="not known"):
        cellscene.apply(be, st)


def _parent(cell, link):
    inb = cell.env.getSceneGraph().getInboundJoints(link)
    return str(inb[0].parent_link_name) if len(inb) else None


def test_a_fixture_on_an_operator_turntable_turns_with_the_part(tmp_path):
    """Audit of 2026-12-06 (round 5): on a turntable with no external axis (the operator turns it; place_part turns the
    part to each setup's angle) an on_turntable clamp was mounted on the world without a word, so it stood still while
    the part turned (the part moved 1.0 m in its matrix, the clamp 0.0). It rides on the part link the same way as on
    an axis link: at its stated place at angle 0, turned with the part at every other angle. With no part in the cell
    nothing turns with the table: refused, and the cell refuses every check (cellscene.SceneError)."""
    import math
    from lithocam import cellscene
    from lithocam.studio import planner
    stl = tmp_path / "part.stl"
    _cube_stl(stl, 100.0)
    fx = {"name": "clamp1", "size_mm": [60, 60, 60], "on_turntable": True,
          "origin": {"xyz": [200.0, 0.0, 30.0], "rpy": [0, 0, 0]}}
    for driven in ("operator", "io"):
        st = program.Station(robot="kr120", turntable={"diameter": 0.8, "height": 0.04, "driven": driven},
                             part_path=str(stl), fixtures=[dict(fx)])
        be = planner.make_backend(st, program.CELLS)
        assert not be.table_axis and not be.cell.ext_joints
        be.place_part(st.work_frame(), 0.9)                   # placed at another angle before the cell is set up
        errs, _ = cellscene.prepare(be, st)
        assert not errs and _parent(be.cell, "fixture_clamp1") == "part", driven
        T = cellscene.station_obstacles(st)[0][0]["T"]

        def pose(n):
            s = be.cell.env.getState()
            return np.asarray(s.link_transforms[n].matrix(), dtype=float).copy()
        for a in (0.0, math.pi / 2, -2.3):
            be.place_part(st.work_frame(), a)
            c, s_ = math.cos(a), math.sin(a)
            R = np.eye(4)
            R[:3, :3] = [[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]]
            O = np.eye(4)
            O[:3, 3] = st.work_frame()[:3, 3]
            want = O @ R @ np.linalg.inv(O) @ T                   # turned about the table axis through the work origin
            assert np.allclose(pose("fixture_clamp1"), want, atol=1e-9), (driven, a)
            assert np.allclose(pose("part"), O @ R, atol=1e-9)
        assert bool(be.cell.env.getAllowedCollisionMatrix().isCollisionAllowed("fixture_clamp1", "part"))
    st = program.Station(robot="kr120", turntable={"diameter": 0.8, "height": 0.04, "driven": "operator"},
                         fixtures=[dict(fx)])                    # no part: nothing turns with the table
    be = planner.make_backend(st, program.CELLS)
    with pytest.raises(ValueError, match="no part to turn with it"):
        cellscene.prepare(be, st)
    assert "fixture_clamp1" not in {str(n) for n in be.cell.env.getLinkNames()}
    with pytest.raises(cellscene.SceneError):
        be.in_collision(np.array(program.HOME["kr120"], float))
    st.turntable = None                                          # no turntable at all: a fixed table, on the world
    errs, _ = cellscene.prepare(be, st)
    assert not errs and _parent(be.cell, "fixture_clamp1") == "world"


def _operator_station(stl, **fx):
    f = {"name": "clamp1", "size_mm": [60, 60, 60], "on_turntable": True,
         "origin": {"xyz": [200.0, 0.0, 30.0], "rpy": [0, 0, 0]}}
    f.update(fx)
    return program.Station(robot="kr120", work_xyz=[1.6, 0.0, 0.3], part_path=str(stl), fixtures=[f],
                           turntable={"diameter": 0.8, "height": 0.04, "driven": "operator"})


def test_a_fixture_turned_into_the_base_by_place_part_refuses_the_cell(tmp_path):
    """Round 6 audit: on an operator table a clamp 1.6 m out on the work x axis is clear at angle 0; place_part(W, pi)
    turns it onto the robot base (200 mm deep in base_link). The static check ran only at prepare and was keyed by
    the scene at rest, so neither the checks after place_part nor a second prepare saw it (in_collision False). The
    base is checked again whenever the part is placed with a fixture riding on it, and at every prepare where a fixed
    body moved: the cell refuses at pi and answers again at 0."""
    import math
    from lithocam import cellscene
    from lithocam.studio import planner
    stl = tmp_path / "part.stl"
    _cube_stl(stl, 100.0)
    st = _operator_station(stl, size_mm=[200, 200, 200], origin={"xyz": [1600.0, 0.0, -200.0], "rpy": [0, 0, 0]})
    be = planner.make_backend(st, program.CELLS)
    be.set_tool_mode("spindle")
    q = np.array(program.HOME["kr120"], float)
    W = st.work_frame()
    assert cellscene.prepare(be, st)[0] == [] and be.in_collision(q) in (True, False)
    be.place_part(W, math.pi)
    assert any("base_link" in e and "fixture_clamp1" in e for e in be.cell.scene_errors), be.cell.scene_errors
    with pytest.raises(cellscene.SceneError, match="fixture_clamp1"):
        be.in_collision(q)
    errs, _ = cellscene.prepare(be, st)                           # a second prepare at that angle: the same
    assert any("fixture_clamp1" in e for e in errs)
    be.place_part(W, 0.0)
    assert be.cell.scene_errors == [] and cellscene.prepare(be, st)[0] == []
    be.in_collision(q)
    fresh = planner.make_backend(st, program.CELLS)               # prepared at pi from the start: refused too
    fresh.place_part(W, math.pi)
    assert any("fixture_clamp1" in e for e in cellscene.prepare(fresh, st)[0])


def test_a_part_placed_tilted_refuses_turntable_fixtures(tmp_path):
    """Round 6 audit (M06): a part placed other than turned about z at the work origin (a tilt) gives no table angle
    to hang a turntable fixture on: refused, never mounted at a guessed rest pose."""
    from lithocam import cellscene
    from lithocam.robot import _iso
    from lithocam.studio import planner
    from tesseract_robotics.tesseract_environment import ChangeJointOriginCommand
    stl = tmp_path / "part.stl"
    _cube_stl(stl, 100.0)
    st = _operator_station(stl)
    be = planner.make_backend(st, program.CELLS)
    T = np.eye(4)
    T[:3, 3] = st.work_frame()[:3, 3]
    T[:3, :3] = [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]          # 90 deg about x
    be.cell.env.applyCommand(ChangeJointOriginCommand("part_joint", _iso(T)))
    with pytest.raises(ValueError, match="not placed as turned about z"):
        cellscene.prepare(be, st)
    T[:3, :3] = np.eye(3)
    T[0, 3] += 0.05                                                            # off the work origin
    be.cell.env.applyCommand(ChangeJointOriginCommand("part_joint", _iso(T)))
    with pytest.raises(ValueError, match="not placed as turned about z"):
        cellscene.prepare(be, st)


def test_a_fixture_riding_the_part_is_allowed_against_it_only_when_it_touches(tmp_path):
    """Round 6 audit (M07): a fixture riding on the part link is allowed against the part only by touches_part, never
    as "mounted on the turntable" (that rule is for a plate it is bolted to)."""
    from lithocam import cellscene
    from lithocam.studio import planner
    stl = tmp_path / "part.stl"
    _cube_stl(stl, 100.0)
    for touches in (False, True):
        st = _operator_station(stl, touches_part=touches)
        be = planner.make_backend(st, program.CELLS)
        cellscene.prepare(be, st)
        assert _parent(be.cell, "fixture_clamp1") == "part"
        acm = be.cell.env.getAllowedCollisionMatrix()
        assert bool(acm.isCollisionAllowed("fixture_clamp1", "part")) is touches, touches


def test_a_moved_carrier_or_a_reparented_obstacle_sets_the_scene_again():
    """Round 6 audit (M08, M09): the scene key's carrier rest pose and the obstacle links' parents had no test. The E1
    table moved 100 mm after prepare: the clamp goes back to its stated place (the old key kept it 100 mm off). The
    clamp's link put back under the world by hand: prepare puts it on the table again."""
    from lithocam import cellscene
    from lithocam.robot import _iso
    from lithocam.studio import planner
    from tesseract_robotics.tesseract_common import Isometry3d
    from tesseract_robotics.tesseract_environment import (AddLinkCommand, ChangeJointOriginCommand,
                                                          RemoveLinkCommand)
    from tesseract_robotics.tesseract_geometry import Box
    from tesseract_robotics.tesseract_scene_graph import Collision, Joint, JointType_FIXED, Link
    fx = {"name": "clamp1", "size_mm": [60, 60, 60], "on_turntable": True,
          "origin": {"xyz": [200.0, 0.0, 60.0], "rpy": [0, 0, 0]}}
    st = program.Station(robot="kr120", turntable={"diameter": 0.8, "height": 0.04, "driven": "e1"},
                         fixtures=[dict(fx)])
    be = planner.make_backend(st, program.CELLS)
    cell = be.cell
    cellscene.prepare(be, st)
    T = cellscene.station_obstacles(st)[0][0]["T"]
    assert np.allclose(_pose(cell, "fixture_clamp1", [0.0]), T, atol=1e-9)
    J = np.asarray(cell.env.getSceneGraph().getJoint("turntable_e1").parent_to_joint_origin_transform.matrix(),
                   dtype=float).copy()
    J[0, 3] += 0.1
    cell.env.applyCommand(ChangeJointOriginCommand("turntable_e1", _iso(J)))
    cell._mgr = None
    assert not np.allclose(_pose(cell, "fixture_clamp1", [0.0]), T, atol=1e-6)        # carried 100 mm off
    cellscene.prepare(be, st)
    assert np.allclose(_pose(cell, "fixture_clamp1", [0.0]), T, atol=1e-9)
    # reparented by hand: the same link name under the world
    cell.env.applyCommand(RemoveLinkCommand("fixture_clamp1"))
    lk = Link("fixture_clamp1")
    c = Collision()
    c.geometry = Box(0.06, 0.06, 0.06)
    lk.collision.push_back(c)
    j = Joint("fixture_clamp1_joint")
    j.parent_link_name, j.child_link_name, j.type = "world", "fixture_clamp1", JointType_FIXED
    j.parent_to_joint_origin_transform = Isometry3d.Identity()
    assert cell.env.applyCommand(AddLinkCommand(lk, j))
    cell._mgr = None
    assert _parent(cell, "fixture_clamp1") == "world"
    cellscene.prepare(be, st)
    assert _parent(cell, "fixture_clamp1") == "turntable_e1_link"
    assert np.allclose(_pose(cell, "fixture_clamp1", [0.0]), T, atol=1e-9)


def _rail(cell, name="rail_x"):
    """A prismatic external axis on the world (a rail), with an empty link."""
    from tesseract_robotics.tesseract_common import Isometry3d
    from tesseract_robotics.tesseract_environment import AddLinkCommand
    from tesseract_robotics.tesseract_scene_graph import Joint, JointLimits, JointType_PRISMATIC, Link
    j = Joint(name)
    j.parent_link_name, j.child_link_name, j.type = "world", name + "_link", JointType_PRISMATIC
    j.axis = np.array([1.0, 0.0, 0.0])
    j.limits = JointLimits(-1.0, 1.0, 0.0, 1.0, 1.0, 1.0)
    j.parent_to_joint_origin_transform = Isometry3d.Identity()
    assert cell.env.applyCommand(AddLinkCommand(Link(name + "_link"), j))
    cell.ext_joints.append(name)
    cell.ext_values = np.zeros(len(cell.ext_joints))
    cell._mgr = None
    return name + "_link"


def test_a_rail_never_carries_a_turntable_fixture():
    """Audit of 2026-12-06 (round 5): with one prismatic rail and no part, table_link returned the rail's link, so a
    turntable clamp rode on the robot's rail. A slide carries no turn plate: refused without a part; a rail beside an
    E1 table leaves the E1 plate as the one carrier."""
    from lithocam import cellscene
    from lithocam.studio import planner
    fx = {"name": "clamp1", "size_mm": [60, 60, 60], "on_turntable": True,
          "origin": {"xyz": [200.0, 0.0, 60.0], "rpy": [0, 0, 0]}}
    st = program.Station(robot="kr120", fixtures=[dict(fx)])
    be = planner.make_backend(st, program.CELLS)
    _rail(be.cell)
    with pytest.raises(ValueError, match="all slides"):
        cellscene.table_link(be.cell)
    with pytest.raises(ValueError, match="all slides"):
        cellscene.apply(be, st)
    st = program.Station(robot="kr120", turntable={"diameter": 0.8, "height": 0.04, "driven": "e1"},
                         fixtures=[dict(fx)])
    be = planner.make_backend(st, program.CELLS)
    _rail(be.cell)
    assert cellscene.table_link(be.cell) == "turntable_e1_link"
    cellscene.apply(be, st)
    assert _parent(be.cell, "fixture_clamp1") == "turntable_e1_link"


def test_an_axis_or_carrier_changed_after_prepare_sets_the_scene_again():
    """Audit of 2026-12-06 (round 5): the scene key left out the external axes, the carrier link and whether the
    obstacle links are still there. Adding E2 under E1 after prepare kept the clamp on the E1 link; adding E1 to a cell
    with none kept it on the world; renaming the carrier (its link removed, the clamp with it) left no clamp at all;
    each time prepare reused the old scene. Each now sets the scene again, onto the new carrier."""
    from lithocam import cellscene
    from lithocam.studio import planner
    from tesseract_robotics.tesseract_environment import RemoveLinkCommand
    fx = {"name": "clamp1", "size_mm": [60, 60, 60], "on_turntable": True,
          "origin": {"xyz": [200.0, 0.0, 60.0], "rpy": [0, 0, 0]}}
    st = program.Station(robot="kr120", turntable={"diameter": 0.8, "height": 0.04, "driven": "e1"},
                         fixtures=[dict(fx)])
    be = planner.make_backend(st, program.CELLS)
    cell = be.cell
    cellscene.prepare(be, st)
    assert _parent(cell, "fixture_clamp1") == "turntable_e1_link"
    k0 = cell._scene_key
    _axis(cell, "turntable_e2", "turntable_e1_link", (1.0, 0.0, 0.0), (0.0, 0.0, 0.1))       # E2 added
    cellscene.prepare(be, st)
    assert cell._scene_key != k0 and _parent(cell, "fixture_clamp1") == "turntable_e2_link"
    # the carrier renamed: its link (and the clamp on it) removed, the same axis back as pos_turn
    cell.env.applyCommand(RemoveLinkCommand("turntable_e2_link"))
    cell.ext_joints.remove("turntable_e2")
    cell._mgr = None
    assert "fixture_clamp1" not in {str(n) for n in cell.env.getLinkNames()}
    _axis(cell, "pos_turn", "turntable_e1_link", (1.0, 0.0, 0.0), (0.0, 0.0, 0.1))
    cellscene.prepare(be, st)
    assert _parent(cell, "fixture_clamp1") == "pos_turn_link"
    # the clamp's link gone with nothing else changed: put back
    k1 = cell._scene_key
    cell.env.applyCommand(RemoveLinkCommand("fixture_clamp1"))
    cell.obstacles.remove("fixture_clamp1")
    cellscene.prepare(be, st)
    assert _parent(cell, "fixture_clamp1") == "pos_turn_link" and cell._scene_key == k1
    # E1 added to a cell that had no axis: off the world onto the table
    st0 = program.Station(robot="kr120", fixtures=[dict(fx)])
    be = planner.make_backend(st0, program.CELLS)
    cellscene.prepare(be, st0)
    assert _parent(be.cell, "fixture_clamp1") == "world"
    _axis(be.cell, "turntable_e1", "world", (0.0, 0.0, 1.0), (1.5, 0.0, 0.0))
    cellscene.prepare(be, st0)
    assert _parent(be.cell, "fixture_clamp1") == "turntable_e1_link"


def test_a_fixture_mesh_rewritten_in_place_is_read_again(tmp_path):
    """Audit of 2026-12-06 (round 5): the mesh hash was cached by path, size and mtime, so a fixture STL rewritten in
    place with its size and mtime kept (one vertex block moved) kept the old scene, and a pose the new mesh blocks was
    answered clear (cached False, truth True). The contents are hashed on every prepare."""
    import os
    from lithocam import cellscene
    from lithocam.studio import planner
    stl = tmp_path / "fx.stl"
    _cube_stl(stl, 40.0)
    q = np.array(program.HOME["kr120"], float)
    st = program.Station(robot="kr120")
    be = planner.make_backend(st, program.CELLS)
    be.set_tool_mode("spindle")
    tip = be.cell.fk(q)[:3, 3] * 1000.0 - st.work_frame()[:3, 3] * 1000.0
    st.fixtures = [{"name": "m", "mesh": str(stl), "origin": {"xyz": (tip + [0.0, 0.0, -300.0]).tolist(),
                                                              "rpy": [0, 0, 0]}}]
    assert cellscene.prepare(be, st)[0] == [] and not be.in_collision(q)      # 300 mm under the tool: clear
    k0 = be.cell._scene_key
    s = os.stat(stl)
    _cube_stl(stl, 40.0, dz=300.0)                                            # the same size: the cube on the tool
    os.utime(stl, ns=(s.st_atime_ns, s.st_mtime_ns))
    s2 = os.stat(stl)
    assert (s2.st_size, s2.st_mtime_ns) == (s.st_size, s.st_mtime_ns)
    cellscene.prepare(be, st)
    assert be.cell._scene_key != k0 and be.in_collision(q)
    fresh = planner.make_backend(st, program.CELLS)                           # the truth: a new cell, the new mesh
    fresh.set_tool_mode("spindle")
    cellscene.prepare(fresh, st)
    assert fresh.in_collision(q)


def _cube_stl(path, edge_mm, dz=0.0):
    import struct
    h = edge_mm / 2.0
    v = np.array([[x, y, z + dz] for x in (-h, h) for y in (-h, h) for z in (-h, h)])
    tris = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6),
            (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    with open(path, "wb") as fh:
        fh.write(b"\0" * 80 + struct.pack("<I", len(tris)))
        for t in tris:
            fh.write(struct.pack("<12fH", 0, 0, 0, *v[t[0]], *v[t[1]], *v[t[2]], 0))


def test_a_changed_fixture_never_reuses_the_old_scene(tmp_path):
    """Audit of 2026-12-06 (round 4): apply()'s scene key left out touches_part and scale, so a fixture changed on a
    reused backend kept the old scene (touches_part True -> False left the part allowed). Every fixture field that
    shapes the scene (touches_part, scale, the mesh path and its content, the mount, any other field such as a
    clearance) gives a new scene, and the new scene is the changed fixture."""
    from lithocam import cellscene, collfield
    from lithocam.studio import planner
    mesh = tmp_path / "clamp.stl"
    _cube_stl(mesh, 40.0)
    fx = {"name": "clamp1", "mesh": str(mesh), "on_turntable": True, "origin": {"xyz": [200.0, 0, 60.0], "rpy": [0] * 3}}
    st = program.Station(robot="kr120", turntable={"diameter": 0.8, "height": 0.04, "driven": "e1"}, fixtures=[fx])
    be = planner.make_backend(st, program.CELLS)
    cell = be.cell
    cell.add_box_obstacle("part", (0.1, 0.1, 0.1), (0.0, 0.0, 0.2), parent="turntable_e1_link")

    def extent():
        g = cell.env.getLink("fixture_clamp1").collision[0].geometry
        V = collfield._vertices(g)
        return float(V[:, 0].max() - V[:, 0].min())

    def allowed(a, b):
        return bool(cell.env.getAllowedCollisionMatrix().isCollisionAllowed(a, b))

    def parent():
        return str(cell.env.getSceneGraph().getInboundJoints("fixture_clamp1")[0].parent_link_name)

    cellscene.prepare(be, st)
    keys = [cell._scene_key]
    assert allowed("fixture_clamp1", "part") and extent() == pytest.approx(0.040) and parent() == "turntable_e1_link"
    fx["touches_part"] = False
    cellscene.prepare(be, st)
    keys.append(cell._scene_key)
    assert not allowed("fixture_clamp1", "part")
    fx["scale"] = 2.0
    cellscene.prepare(be, st)
    keys.append(cell._scene_key)
    assert extent() == pytest.approx(0.080)
    _cube_stl(mesh, 25.0)                                          # the same path, a new mesh
    cellscene.prepare(be, st)
    keys.append(cell._scene_key)
    assert extent() == pytest.approx(0.050)
    mesh2 = tmp_path / "clamp2.stl"
    _cube_stl(mesh2, 25.0)                                         # another path, the same content
    fx["mesh"] = str(mesh2)
    cellscene.prepare(be, st)
    keys.append(cell._scene_key)
    fx["on_turntable"] = False                                     # the mount
    cellscene.prepare(be, st)
    keys.append(cell._scene_key)
    assert parent() == "world" and not allowed("fixture_clamp1", "turntable_e1_link")
    fx["clearance_mm"] = 15.0                                      # any field of the fixture
    cellscene.prepare(be, st)
    keys.append(cell._scene_key)
    assert len(set(keys)) == len(keys), keys
    k = cell._scene_key
    cellscene.prepare(be, st)                                      # nothing changed: the scene is kept
    assert cell._scene_key == k


def test_holder_and_extension_are_their_own_link():
    from lithocam.studio import planner, spindles
    be = planner.CellBackend("irb6700", program.CELLS, spindles.preset("irb6700_example"))
    tool = SimpleNamespace(id="T", kind="BallEndMill", diameter=12.0, flute_length=30.0, shank_diameter=12.0,
                           stickout=45.0, holder_diameter=30.0, holder_length=25.0)
    be.set_cutter(tool)
    names = {str(n) for n in be.cell.env.getLinkNames()}
    assert {"cutter_body", "cutter_tip", "cutter_holder"} <= names
    assert len(be.cell.env.getLink("cutter_holder").collision) == 1
    assert len(be.cell.env.getLink("cutter_body").collision) == 1     # the shank only
    be.set_cutter(None)
    names = {str(n) for n in be.cell.env.getLinkNames()}
    assert not ({"cutter_body", "cutter_tip", "cutter_holder"} & names)


def test_refused_link_fallback_chain(monkeypatch):
    """A step whose plan refuses a link is planned again: without regions, then with one wrist branch. Only the
    refusals of the last plan stay; each replacement is noted."""
    from lithocam.studio import statue_ops
    calls = []

    def fake(i, p, label, moves, F, wk, q, robot, backend, links, *a, **k):
        cfg = p.get("arm_configuration")
        calls.append(cfg)
        refuse = len(calls) < 3
        if refuse:
            links.refused += 1
            links.errors.append("step {}: {}: link refused (not posted): try {}".format(i + 1, label, len(calls)))
        statue_ops.REPORTS["k"] = {"posture_mode": "one" if cfg is None else cfg["mode"],
                                   "posture_choice": "regions" if cfg is None else "one configuration",
                                   "posture_wrist": "fixed" if isinstance(cfg, dict) and cfg.get("wrist") else "free"}
        statue_ops._LAST_STEP["key"] = "k"
        return program.ClPlan(np.zeros(3), rmoves=[], qs=[], oks=[], e1m=np.zeros(0))
    monkeypatch.setattr(program, "_plan_steps", fake)
    links = SimpleNamespace(errors=[], refused=0, cfg={}, station=SimpleNamespace(robot="x"))
    msgs = []
    robot = SimpleNamespace(dof=3)
    program._plan_cl(4, {}, "Detail B6W", [], None, None, np.zeros(3), robot, None, links, None, 0.0, "e1", 4000,
                     msgs)
    assert calls == [None, {"mode": "single"}, {"mode": "single", "wrist": "fixed"}]
    assert links.refused == 0 and links.errors == []
    notes = [m for m in msgs if "planned again" in m]
    assert len(notes) == 2 and "its main arm configuration alone" in notes[0]
    assert "one wrist branch" in notes[1]
    assert statue_ops.REPORTS["k"]["posture_fallback_refusals"] == 2


def test_dead_ends_left_out():
    """Run A of 2026-11-25: the moves before the first cut and after the last that are not ok lead to no posted cut
    (their passes' cuts left out); no link span holds them, so they are left out with every move beyond them."""
    k = ["rapid", "rapid", "rapid", "rapid", "plunge", "feed", "rapid", "rapid", "feed", "rapid", "rapid", "rapid"]
    ok = [True, False, True, True, True, True, False, True, True, True, False, True]
    assert program._dead_ends(k, ok, ("feed", "plunge")) == (2, 10)
    assert program._dead_ends(k, [True] * len(k), ("feed", "plunge")) == (0, len(k))
    assert program._dead_ends(["rapid", "rapid"], [False, False], ("feed",)) == (0, 2)   # no cut: unchanged


def test_stock_moves_hit_matches_the_expansion():
    """The link moves are checked against the stone present before the links are planned, by the same calls the
    expansion makes after planning (joint_moves_hit, then the arm's swept capsules)."""
    calls = []

    class SG:
        robot = SimpleNamespace(dof=6)

        def joint_moves_hit(self, QA, QB, EA, EB):
            return np.array([True, False, False])

        def _arm_swept(self, qa, qb, ea, eb):
            calls.append(float(qa[0]))
            return float(qa[0]) == 2.0

    Q = np.arange(3, dtype=float)[:, None] * np.ones((3, 6))
    hb = program._stock_moves_hit(SG(), Q, Q + 0.1, np.zeros(3), np.zeros(3))
    assert hb.tolist() == [True, False, True] and calls == [1.0, 2.0]


def _empty_step_plan(monkeypatch):
    """A statue step planned with every move left not ok and no cut (the solver, guard and link checks faked)."""
    from lithocam.studio import statue_ops
    guard = SimpleNamespace(body=False, hits=lambda Q, E: np.zeros(len(Q), bool),
                            pose_moves_hit=lambda *a: np.zeros(len(a[0]), bool),
                            joint_moves_hit=lambda *a: np.zeros(len(a[0]), bool))
    q_start = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])

    def solve(robot, backend, work, F, rmoves, q, spins, e1, yaw, **k):
        n = len(rmoves)
        return ([("rapid",) + tuple(m[1:]) for m in rmoves], [q_start + 0.01 * j for j in range(n)],
                [False] * n, [0.0] * n, [np.eye(4)] * n, np.zeros(n))
    monkeypatch.setattr(statue_ops, "solve_e1_cl", solve)
    monkeypatch.setattr(statue_ops, "link_guard", lambda *a, **k: guard)
    monkeypatch.setattr(statue_ops, "fix_link_ends", lambda *a, **k: ([], {"ends_bad": 0}, {}))
    monkeypatch.setattr(statue_ops, "check_link_moves", lambda *a, **k: ({"moves_checked": 0}, {}))
    monkeypatch.setattr(statue_ops, "note_link_ends", lambda rep: None)
    moves = [("rapid", np.array([10.0 * j, 0.0, 100.0]), np.array([0.5, 0.0, 1.0]), {"e1": 0.0}) for j in range(6)]
    backend = SimpleNamespace(checks_collision=True, name="fake")
    links = SimpleNamespace(errors=[], refused=0, cfg={}, station=program.Station(), part=None,
                            report=lambda *a, **k: None, backend=backend, robot=None, on=True)
    robot = SimpleNamespace(dof=6, tcp_offset=np.eye(4))
    msgs = []
    pl = program._plan_steps(4, {}, "Finish", moves, np.eye(4), np.eye(4), q_start, robot, backend, links,
                             np.eye(4), 0.0, "e1", 4000, msgs)
    pl.msgs_ = msgs
    pl.q_start_ = q_start
    return pl


def test_a_step_with_no_posted_cut_keeps_its_guard(monkeypatch):
    """Review items 1 and 5 (2026-11-28): a statue step whose every cut is left out posts nothing and starts the next
    step where it started, and its plan stays guarded, so the moves after it (a movel, a movej) keep the cutter
    guard and the stone check (studio.program._expand reads ClPlan.guarded before it returns on done)."""
    pl = _empty_step_plan(monkeypatch)
    q_start, msgs = pl.q_start_, pl.msgs_
    assert pl.done and np.allclose(pl.q_end, q_start)
    assert pl.guarded                                     # 9163c45: False, so the moves after it ran unguarded
    assert any("no cut of the step is posted" in m for m in msgs)


def test_a_step_with_no_posted_cut_counts_its_left_out_moves(monkeypatch):
    """Re-verify item 2: the moves an empty statue step leaves out are counted (the roughing record reads them)."""
    pl = _empty_step_plan(monkeypatch)
    assert pl.left_out >= 6                   # every move the step planned (6 moves, sampled finer)


def test_only_whole_warning_texts_are_cell_warnings():
    """Re-verify minor: a message that only starts like a warning ("Step 9: ...") is not promoted."""
    from lithocam.studio import cell_limits as CL
    msgs = ["WARNING: Step 9: something unrelated", "WARNING: " + CL.warning_text("arm_not_covered", step=9)]
    assert program._cell_warnings_from(msgs) == [CL.warning_text("arm_not_covered", step=9)]


def _clean_step_plan(monkeypatch, dropped=None, stale=None):
    """A statue step with cuts, every sample ok, planned with the solver, guard and link checks faked. `dropped`: the
    points the faked split reports for this step (None: no report); `stale`: a shared REPORTS entry of an earlier
    step left under the shared key."""
    from lithocam.studio import statue_ops
    guard = SimpleNamespace(body=False, hits=lambda Q, E: np.zeros(len(Q), bool),
                            pose_moves_hit=lambda *a: np.zeros(len(a[0]), bool),
                            joint_moves_hit=lambda *a: np.zeros(len(a[0]), bool))
    q0 = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    if stale is not None:
        monkeypatch.setitem(statue_ops.REPORTS, "stale", {"reach_dropped_points": stale})
        monkeypatch.setitem(statue_ops._LAST_STEP, "key", "stale")

    def solve(robot, backend, work, F, rmoves, q, spins, e1, yaw, report_out=None, **k):
        if report_out is not None and dropped is not None:
            report_out.update(reach_dropped_points=dropped)
        n = len(rmoves)
        kinds = ["rapid"] + ["feed"] * (n - 2) + ["rapid"]
        return ([(kd,) + tuple(m[1:]) for kd, m in zip(kinds, rmoves)], [q0 + 0.001 * j for j in range(n)],
                [True] * n, [0.0] * n, [np.eye(4)] * n, np.zeros(n))
    monkeypatch.setattr(statue_ops, "solve_e1_cl", solve)
    monkeypatch.setattr(statue_ops, "link_guard", lambda *a, **k: guard)
    monkeypatch.setattr(statue_ops, "fix_link_ends", lambda *a, **k: ([], {"ends_bad": 0}, {}))
    monkeypatch.setattr(statue_ops, "check_link_moves", lambda *a, **k: ({"moves_checked": 0}, {}))
    monkeypatch.setattr(statue_ops, "note_link_ends", lambda rep: None)
    moves = [("rapid", np.array([10.0 * j, 0.0, 100.0]), np.array([0.5, 0.0, 1.0]), {"e1": 0.0}) for j in range(6)]
    backend = SimpleNamespace(checks_collision=False, name="fake")
    links = SimpleNamespace(errors=[], refused=0, cfg={}, station=program.Station(), part=None,
                            report=lambda *a, **k: None, backend=backend, robot=None, on=True,
                            spans=lambda *a, **k: [])
    robot = SimpleNamespace(dof=6, tcp_offset=np.eye(4))
    return program._plan_steps(4, {}, "Rough", moves, np.eye(4), np.eye(4), q0, robot, backend, links,
                               np.eye(4), 0.0, "e1", 4000, [])


def test_left_out_reads_the_steps_own_report_not_a_stale_one(monkeypatch):
    """Third check (2026-11-28): a clean step must not take the 7 dropped points of an earlier step's report."""
    pl = _clean_step_plan(monkeypatch, dropped=0, stale=7)
    assert pl.left_out == 0 and not pl.left_out_unknown


def test_a_missing_split_report_is_unknown_and_refuses(monkeypatch):
    """Third check: no report for the step (a worker without the shared REPORTS) is not zero: it is unknown, and
    the roughing record with it refuses the finishing steps."""
    from lithocam.studio import stock_guard as SG
    pl = _clean_step_plan(monkeypatch, dropped=None)
    assert pl.left_out_unknown
    rec = {"program": "Rough", "chain": {}, "unreachable": 0, "errors": 0, "left_out": 0, "left_out_unknown": True}
    ref = {"rough": {}, "programs": ["Rough"], "rough_state": {"Rough": rec}}
    assert SG.rough_refusal(ref)[0] == "rough_left_out"


def test_dropped_points_reach_the_parent_from_a_worker_process(tmp_path):
    """Third check: a rough step that drops points, planned in another process (as LITHOCAM_WORKERS=2 does): the
    count travels in the pickled plan, not through the process's shared REPORTS."""
    import os
    import pickle
    import subprocess
    import sys
    from pathlib import Path
    code = (
        "import pickle, sys\n"
        "sys.path.insert(0, {tests!r})\n"
        "import pytest\n"
        "from _pytest.monkeypatch import MonkeyPatch\n"
        "import test_body_clearance as T\n"
        "mp = MonkeyPatch()\n"
        "pl = T._clean_step_plan(mp, dropped=5)\n"
        "open({out!r}, 'wb').write(pickle.dumps(pl))\n").format(
        tests=str(Path(__file__).parent), out=str(tmp_path / "pl.pkl"))
    env = dict(os.environ, LITHOCAM_WORKERS="2")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    pl = pickle.loads((tmp_path / "pl.pkl").read_bytes())
    assert pl.left_out == 5 and not pl.left_out_unknown


@pytest.mark.cable_unset
@pytest.mark.parametrize("second,kept", [(4, "fixed"), (12, "first")])
def test_cable_limit_tries_one_wrist_branch(monkeypatch, second, kept):
    """Cut samples the cable allowance leaves out: the step is planned again with the wrist fixed and that plan is
    kept only when it leaves fewer out (planner preference c of round 9)."""
    from lithocam.studio import statue_ops
    calls = []

    def fake(i, p, label, moves, F, wk, q, robot, backend, links, *a, **k):
        cfg = p.get("arm_configuration")
        calls.append(cfg)
        fixed = isinstance(cfg, dict) and cfg.get("wrist") == "fixed"
        statue_ops.REPORTS["k"] = {"posture_mode": "one", "posture_choice": "one configuration",
                                   "posture_wrist": "fixed" if fixed else "free", "wrist_out_of_reach_samples": 5,
                                   "reach_dropped_points": second if fixed else 10}
        statue_ops._LAST_STEP["key"] = "k"
        return program.ClPlan(np.zeros(6), rmoves=[], qs=[], oks=[], e1m=np.zeros(0))
    monkeypatch.setattr(program, "_plan_steps", fake)
    links = SimpleNamespace(errors=[], refused=0, cfg={}, robot=None, backend=None,
                            station=SimpleNamespace(robot="irb6700", cable_allowance=None))
    msgs = []
    robot = program.load_robot("irb6700")
    program._plan_cl(2, {}, "Finish", [], None, None, np.zeros(6), robot, None, links, None, 0.0, "e1", 4000, msgs)
    assert calls == [None, {"mode": "one", "wrist": "fixed"}]
    rep = statue_ops.REPORTS["k"]
    if kept == "fixed":
        assert rep["reach_dropped_points"] == 4 and any("planned again with one wrist branch" in m for m in msgs)
    else:
        assert rep["reach_dropped_points"] == 10 and any("the first plan is kept" in m for m in msgs)
    assert any("Cable" not in m and "wrist turn limit" in m for m in msgs)      # the suggested limit was in force
