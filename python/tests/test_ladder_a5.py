# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""A5 oracle: the joint-path searches with nearest-first wrap checks (the default) against the exhaustive mode
(LITHOCAM_LADDER_EXHAUSTIVE=1, every wrap variant collision-checked as before 2026-11-15). Both must reach every
target (tool0 within 1e-6 of it by forward kinematics), stay inside the joint limits and be collision free; the
pruning is exact, so the picks are also the same. The saved collision queries are printed (pytest -s)."""
import math
import os
from pathlib import Path

import pytest
from needs_core import needs_core  # noqa: E402

pytestmark = needs_core

np = pytest.importorskip("numpy")
robot = pytest.importorskip("lithocam.robot", reason="tesseract-robotics not installed", exc_type=ImportError)

DATA = Path(__file__).resolve().parent / "data"


def _run(fn, exhaustive: bool):
    old = os.environ.get("LITHOCAM_LADDER_EXHAUSTIVE")
    os.environ["LITHOCAM_LADDER_EXHAUSTIVE"] = "1" if exhaustive else "0"
    robot.COUNTS.clear()
    try:
        jp = fn()
    finally:
        if old is None:
            os.environ.pop("LITHOCAM_LADDER_EXHAUSTIVE", None)
        else:
            os.environ["LITHOCAM_LADDER_EXHAUSTIVE"] = old
    return jp, dict(robot.COUNTS)


def _valid(cell, jp):
    for q, T in zip(jp.joints, jp.targets):
        assert np.linalg.norm(cell.fk(q) - T) < 1e-6
        assert cell.within_limits(q)
    assert not any(cell.in_collision(q) for q in jp.joints)


def _compare(name, cell, fn):
    old, co = _run(fn, True)
    new, cn = _run(fn, False)
    _valid(cell, old)
    _valid(cell, new)
    assert old.missing == new.missing
    assert len(old.joints) == len(new.joints)
    assert max((float(np.max(np.abs(a - b))) for a, b in zip(old.joints, new.joints)), default=0.0) == 0.0
    assert old.rolls == new.rolls
    q0, q1 = co.get("collision_queries", 0), cn.get("collision_queries", 0)
    print("\n{}: {} points, {} rungs solved; collision queries {} -> {} ({:.0%} saved); spins tried {} -> {}; "
          "IK calls {} -> {}; wrap candidates {} -> {}".format(
              name, cn.get("points", 0), len(new.joints), q0, q1, 1 - q1 / max(q0, 1), co.get("spins_tried", 0),
              cn.get("spins_tried", 0), co.get("ik_calls", 0), cn.get("ik_calls", 0), co.get("wrap_candidates", 0),
              cn.get("wrap_candidates", 0)))
    assert q1 <= q0
    return co, cn


def test_wire_face_path_nearest_first_equals_exhaustive():
    """UR10e wire bow over the twisted column with the column and a table in the scene (test_robot.py's case)."""
    rep = robot.load_ruled_json(str(DATA / "ruled_json" / "twisted_column.json"))
    face = next(f for f in rep.faces if f.index == 1)
    place = (0.5, -0.3, 0.0)
    yaw = robot.facing_yaw(face, place)
    cell = robot.Cell("ur10e")
    cell.add_mesh_obstacle("part", str(DATA / "stl" / "twisted_column.stl"), 1e-3, place, yaw)
    cell.add_box_obstacle("table", (0.8, 0.8, 0.04), (place[0], place[1], -0.021))
    turned = robot.turned_face(face, yaw)
    _compare("wire_face_path UR10e", cell, lambda: robot.wire_face_path(
        cell, turned, 0.0035, place, bow_depth=0.25, roll_deg=tuple(range(-90, 91, 10))))


@pytest.mark.parametrize("name,place,spindle", [("ur10e", (0.7, -0.2, 0.0), 0.2), ("kr120", (1.6, -0.3, 0.5), 0.35)])
def test_axis_path_nearest_first_equals_exhaustive(name, place, spindle):
    """5-axis frames over a block (the tool axis tilting up to 40 degrees and turning about z), spin free."""
    cell = robot.Cell(name)
    block = (0.3, 0.3, 0.1)
    cell.add_box_obstacle("blank", block, (place[0], place[1], place[2] + 0.05))
    cell.add_box_obstacle("table", (0.8, 0.8, 0.04), (place[0], place[1], place[2] - 0.021))
    tips, axes = [], []
    for k in range(40):
        u = k / 39
        a = 2 * math.pi * u
        tips.append(np.array([110 * math.cos(a), 110 * math.sin(a), 100.0]))     # mm, on the block's top face
        tilt = math.radians(40 * math.sin(math.pi * u))
        axes.append(np.array([math.sin(tilt) * math.cos(a), math.sin(tilt) * math.sin(a), math.cos(tilt)]))
    _compare("axis_path " + name, cell, lambda: robot.axis_path(cell, tips, axes, spindle, place,
                                                                  spin_deg=tuple(range(-180, 180, 15))))
