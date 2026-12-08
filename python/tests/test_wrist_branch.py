# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""A 3-axis step starts in the arm configuration of the joints before it, the wrist turned under UNWIND_DEG
(program.start_branch, 2026-12-07).

The UR10e dome raster from HOME (code 7) under the cell's wrist window (the simulation placeholder: axis 4, axis 6
and axis 4 + axis 6 within 180 deg of 0): the spin-0 pose of the first cut has no code 7 solution inside the window
(q4 + q6 = -220 deg), so the nearest solution was code 3, 219 deg of wrist turn from HOME. The free joint move into
it was refused by the link and post gates (configuration change, a free unwind). The start now turns the tool about
its axis (a spindle tool cuts the same at every spin) to a code 7 solution inside the window."""
import math

import numpy as np
import pytest

from lithocam.studio import program

HOME = np.radians([0.0, -90.0, 90.0, -90.0, -90.0, 0.0])
CUT0 = np.radians([-148.1, -206.8, 109.4, 7.4, -90.0, 121.9])      # the old start (code 3), its pose is the target


def _windowed(robot):
    from lithocam.studio import cell_limits, posture
    cab = cell_limits.cable_settings(None, has_table=False)          # no cable data: the simulation placeholder
    wcfg = posture.wrist_settings(cell_limits.wrist_limit_from_cables(cab, None))
    return posture.limited_robot(robot, wcfg)


def _ik_or_skip(robot):
    from lithocam.studio import analytic_ik
    ik = analytic_ik.for_robot(robot)
    if ik is None:
        pytest.skip("no closed-form IK")
    return ik


def test_start_branch_keeps_the_home_configuration_inside_the_wrist_window(monkeypatch):
    monkeypatch.setitem(program.START_POSTED, "on", True)          # the step starts from a posted pose
    from lithocam.studio.cell_limits import UNWIND_DEG
    from lithocam.studio.post_validator import wrist_step
    from lithocam.studio.posture import classify_code
    robot = program.load_robot("ur10e")
    ik = _ik_or_skip(robot)
    rw = _windowed(robot)
    first = np.asarray(ik.fk(CUT0[None])).reshape(4, 4) @ np.asarray(robot.tcp_offset, float)
    # the old choice: the nearest solution at spin 0 is in another configuration and unwinds the wrist
    q_old, ok_old = program.solve_start(rw, first, HOME)
    assert ok_old
    assert int(classify_code(robot, q_old[None])[0]) != int(classify_code(robot, HOME[None])[0])
    assert float(np.max(wrist_step(HOME, q_old))) > UNWIND_DEG
    q, ok, spin = program.start_branch(rw, first, HOME)
    assert ok and spin != 0.0
    assert int(classify_code(robot, q[None])[0]) == int(classify_code(robot, HOME[None])[0])
    assert float(np.max(wrist_step(HOME, q))) < UNWIND_DEG
    from lithocam.studio.analytic_ik import wrist_sum_bad
    assert not bool(wrist_sum_bad(q[None], rw.wrist_sum)[0])
    # the joints reach the pose turned by the spin about the tool axis (the same tool position and axis)
    T = np.asarray(ik.fk(np.asarray(q)[None])).reshape(4, 4) @ np.asarray(robot.tcp_offset, float)
    assert np.allclose(T[:3, 3], first[:3, 3], atol=1e-6)
    assert np.allclose(T[:3, 2], first[:3, 2], atol=1e-6)
    c, s = math.cos(spin), math.sin(spin)
    assert np.allclose(first[:3, :3].T @ T[:3, :3], [[c, -s, 0], [s, c, 0], [0, 0, 1]], atol=1e-6)


def test_start_branch_keeps_the_nearest_start_when_it_needs_no_change(monkeypatch):
    monkeypatch.setitem(program.START_POSTED, "on", True)
    robot = program.load_robot("ur10e")
    ik = _ik_or_skip(robot)
    first = np.asarray(ik.fk(CUT0[None])).reshape(4, 4) @ np.asarray(robot.tcp_offset, float)
    # without a window the nearest solution is already in HOME's configuration: unchanged, spin 0, bit for bit
    q0, ok0 = program.solve_start(robot, first, HOME)
    q, ok, spin = program.start_branch(robot, first, HOME)
    assert spin == 0.0 and ok == ok0 and np.asarray(q).tobytes() == np.asarray(q0).tobytes()


def test_dome_raster_from_home_keeps_one_configuration_and_no_free_unwind(monkeypatch):
    """End to end (finestock's case): the expansion has no configuration change and no free unwind."""
    try:
        from lithocam.studio.core import lc
    except ImportError:
        pytest.skip("_lithocam not built")
    from lithocam.studio import cam
    from lithocam.studio.posture import classify_code
    from test_studio_program import dome
    monkeypatch.setenv("LITHOCAM_GPU_STOCK", "0")
    tris = dome()
    part = (tris, cam.trimesh(tris))
    lib = {t.id: t for t in list(lc.stone_tool_library().tools) + list(lc.wood_tool_library().tools)}
    st = program.Station(robot="ur10e", work_xyz=[0.55, 0.15, 0.05], stock=cam.stock_box(tris, 3.0))
    prog = program.Program("Dome", [
        program.Step("set_tool", {"tool": "W7"}),
        program.Step("movej", {"joints": None}),
        program.Step("raster", {"tool": "W7", "stepover": 6.0, "tolerance": 0.05, "feed": 600.0}),
    ])
    robot = program.load_robot("ur10e")
    ex = program.expand(st, robot, prog, lib, part)
    assert not ex.errors, ex.errors[:2]
    Q = np.vstack([np.asarray(s.q, float) for s in ex.segments if len(s.q)])
    codes = set(int(c) for c in classify_code(robot, Q))
    assert codes == {int(classify_code(robot, HOME[None])[0])}, codes


def test_disc_saw_example_keeps_the_home_configuration_into_its_first_cut():
    """The shipped disc_saw_kr120 (no collision backend: the track solver, _solve_tracks_dls): the first move of the saw
    step took the nearest solution in any configuration, the other wrist branch than HOME's (code 3 from code 2), and
    the joint move into it flipped the wrist. It now starts in HOME's configuration when the first move has a solution
    there; every planned sample of the program is in one configuration."""
    pytest.importorskip("lithocam.studio.core")
    from pathlib import Path
    from lithocam.studio import api
    from lithocam.studio.posture import classify_code
    path = Path(__file__).resolve().parents[2] / "examples" / "studio" / "disc_saw_kr120.lcs.json"
    s = api.Session.open(str(path))
    ex = s.plan_program("Saw", collisions=False)
    ex = getattr(ex, "expansion", ex)
    robot = program.load_robot(s.station.robot)
    Q = np.vstack([np.asarray(sg.q, float) for sg in ex.segments if len(sg.q)])
    assert set(int(c) for c in classify_code(robot, Q)) == {int(classify_code(robot, Q[:1])[0])}


def test_reach_cut_posts_no_generator_moves_inside_a_gap_of_dropped_cuts():
    """statue_ops.reach_cut (2026-12-07): the generator's own non-cutting moves between two kept cuts whose cuts in
    between are all beyond the tool's reach are not posted; the retract after the last kept cut is joined to the
    approach of the next one by the link planner. Before, every rapid of the dropped passes stayed: on the positioner
    roughing (test_positioner_statue) about 3,800 of them after the last kept cut of setup 1 formed one free run whose
    summed wrist travel reached 286 deg, and the move back to HOME was refused. The step's last move is kept."""
    from lithocam.studio import statue_ops as SO
    up = np.array([0.0, 0.0, 1.0])

    def mv(kind, x, z=0.0):
        return (kind, np.array([float(x), 0.0, float(z)]), up)
    moves = [mv("rapid", 0, 20), mv("plunge", 0), mv("feed", 1), mv("feed", 2), mv("rapid", 2, 20), mv("rapid", 3, 20),
             mv("plunge", 3), mv("feed", 4), mv("rapid", 4, 20), mv("rapid", 5, 20), mv("plunge", 5), mv("feed", 6),
             mv("rapid", 6, 20)]
    out = SO.reach_cut(moves, drop=[2, 3, 6, 7], clearance=15.0, entry=2.0)
    kinds = [m[0] for m in out]
    xs = [float(m[1][0]) for m in out]
    zs = [float(m[1][2]) for m in out]
    # first rapid, the kept plunge at x 0, its retract, the approach and entry over x 5, the plunge and feed, the end
    assert kinds == ["rapid", "plunge", "rapid", "rapid", "rapid", "plunge", "feed", "rapid"], kinds
    assert xs == [0.0, 0.0, 0.0, 5.0, 5.0, 5.0, 6.0, 6.0] and zs[2] == 15.0 and zs[3] == 15.0 and zs[4] == 2.0, (xs, zs)
    # a gap that runs to the end of the step keeps the step's last move after the retract
    out2 = SO.reach_cut(moves[:9], drop=[2, 3, 6, 7], clearance=15.0, entry=2.0)
    assert [m[0] for m in out2] == ["rapid", "plunge", "rapid", "rapid"] and float(out2[-1][1][0]) == 4.0


def test_a_program_without_a_motion_before_its_first_cut_keeps_the_nearest_start(monkeypatch):
    """Before any motion record the robot may stand anywhere (no move into the first cut is checked against a pose
    before it): the first cut keeps the nearest solution at spin 0, as before 2026-12-07 (START_POSTED off)."""
    try:
        from lithocam.studio.core import lc
    except ImportError:
        pytest.skip("_lithocam not built")
    from lithocam.studio import cam
    from lithocam.studio.kinematics import rotation_error
    from test_studio_program import dome
    monkeypatch.setenv("LITHOCAM_GPU_STOCK", "0")
    tris = dome()
    part = (tris, cam.trimesh(tris))
    lib = {t.id: t for t in list(lc.stone_tool_library().tools) + list(lc.wood_tool_library().tools)}
    st = program.Station(robot="ur10e", work_xyz=[0.55, 0.15, 0.05], stock=cam.stock_box(tris, 3.0))
    prog = program.Program("Dome", [program.Step("set_tool", {"tool": "W7"}),
                                    program.Step("raster", {"tool": "W7", "stepover": 6.0, "tolerance": 0.05,
                                                            "feed": 600.0})])
    robot = program.load_robot("ur10e")
    ex = program.expand(st, robot, prog, lib, part)
    seg = [s for s in ex.segments if s.feed.any()][0]
    q = seg.q[seg.feed][0]
    T = robot.tcp(q)
    want = program.down_pose(st.work_frame(), [0.0, 0.0, 0.0])
    assert np.linalg.norm(rotation_error(T[:3, :3], want[:3, :3])) < 1e-5            # spin 0: unchanged