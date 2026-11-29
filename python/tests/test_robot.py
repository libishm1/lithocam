# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Robot cells in Tesseract: kinematics checks and wire-ruling reachability (needs tesseract-robotics)."""
import math
from pathlib import Path

import pytest
from needs_core import needs_core  # noqa: E402

np = pytest.importorskip("numpy")
robot = pytest.importorskip("lithocam.robot", reason="tesseract-robotics not installed", exc_type=ImportError)

DATA = Path(__file__).resolve().parent / "data"
UR = dict(d1=0.1807, a2=-0.6127, a3=-0.57155, d4=0.17415, d5=0.11985, d6=0.11655)


@pytest.fixture(scope="module")
def ur():
    return robot.Cell("ur10e")


@pytest.fixture(scope="module")
def kr():
    return robot.Cell("kr120")


def test_ur10e_zero_pose_matches_published_dh(ur):
    """At zero joints the UR flange sits at (-(a2+a3), d4+d6, d1-d5) in the ROS base_link frame."""
    p = ur.fk(np.zeros(6))[:3, 3]
    assert p == pytest.approx([-(UR["a2"] + UR["a3"]), UR["d4"] + UR["d6"], UR["d1"] - UR["d5"]], abs=1e-9)


def test_kr120_zero_pose(kr):
    """KR120 R2500 PRO at zero joints has the upper arm horizontal (A2 = -90 degrees is upright), so the flange is at
    x = 0.35 + 1.15 + 1.0 + 0.215, z = 0.675 - 0.041."""
    p = kr.fk(np.zeros(6))[:3, 3]
    assert p == pytest.approx([0.35 + 1.15 + 1.0 + 0.215, 0.0, 0.675 - 0.041], abs=1e-9)


@pytest.mark.parametrize("name", ["ur10e", "kr120"])
def test_verified_ik_round_trip(name, ur, kr):
    """Every returned IK solution reproduces the pose and lies inside the joint limits."""
    cell = ur if name == "ur10e" else kr
    rng = np.random.default_rng(11)
    found = 0
    for _ in range(60):
        # The inner 80 % of each range. The old sampler (0.8 * lower + 0.8 * span * u) scaled from zero and left a
        # range that does not straddle zero: KR120 A2 is -140/-5 deg (KUKA Typenuebersicht RR/DE/10/0416, PDF page 3, column 21 'KR QUANTEC pro', 120 kg row;
        # tests/data/robot_corrections.csv), so it sampled A2 up to -4 deg.
        lo, hi = cell.limits[:, 0], cell.limits[:, 1]
        q = lo + (0.1 + 0.8 * rng.random(6)) * (hi - lo)
        T = cell.fk(q)
        sols = cell.ik(T, q)
        found += bool(sols)
        for s in sols:
            assert np.linalg.norm(cell.fk(s) - T) < 1e-6
            assert cell.within_limits(s)
    assert found == 60
    # Each joint pinned at either end of its range, the others mid-range: 12 poses on the range boundary.
    mid = 0.5 * (lo + hi)
    for j in range(6):
        for v in (lo[j], hi[j]):
            q = mid.copy()
            q[j] = v
            T = cell.fk(q)
            sols = cell.ik(T, q)
            assert sols, (name, j, np.degrees(v))
            for s in sols:
                assert np.linalg.norm(cell.fk(s) - T) < 1e-6
                assert cell.within_limits(s)


def test_wire_target_puts_the_wire_on_the_kerf_offset_line():
    p0, p1, n = np.array([0.5, 0.0, 0.1]), np.array([0.5, 0.3, 0.1]), np.array([0.0, 0.0, 1.0])
    for roll in (-0.7, 0.0, 0.9):
        T = robot.wire_target(p0, p1, n, 0.0035, roll, 0.25)
        R, t = T[:3, :3], T[:3, 3]
        assert R @ R.T == pytest.approx(np.eye(3), abs=1e-12)
        wire_mid = t + R[:, 2] * 0.25
        assert wire_mid == pytest.approx(0.5 * (p0 + p1) + n * 0.0035, abs=1e-12)   # kerf offset by the radius
        assert abs(R[:, 0] @ (p1 - p0)) == pytest.approx(np.linalg.norm(p1 - p0), abs=1e-12)   # wire along x


def test_twisted_column_fully_reachable_on_both_robots(ur, kr):
    rep = robot.load_ruled_json(str(DATA / "ruled_json" / "twisted_column.json"))
    assert robot.wire_reach(ur, rep, (0.5, -0.3, 0.0), bow_depth=0.25).fraction == 1.0
    # The column stands on a 0.2 m table for the KR120. Its maker A2 range -140/-5 deg (was -155/+35;
    # KUKA Typenuebersicht RR/DE/10/0416, PDF page 3, column 21 'KR QUANTEC pro', 120 kg row) keeps the upper arm above horizontal:
    # on the floor (z = 0, the placement before the 2026-11-25 correction) 89 % of the rulings are in reach.
    assert robot.wire_reach(kr, rep, (1.4, -0.5, 0.2), bow_depth=0.6).fraction == 1.0
    # The loss from the corrected A2 range, kept visible: on the floor 41 of 46 rulings (0.89) are in reach.
    floor = robot.wire_reach(kr, rep, (1.4, -0.5, 0.0), bow_depth=0.6).fraction
    assert floor < 1.0 and floor == pytest.approx(41 / 46, abs=0.03)


def test_part_far_out_of_reach_is_unreachable(ur):
    rep = robot.load_ruled_json(str(DATA / "ruled_json" / "twisted_column.json"))
    assert robot.wire_reach(ur, rep, (5.0, 0.0, 0.0)).fraction == 0.0


@needs_core
def test_wire_face_path_is_continuous_and_exact(ur, kr):
    """Sweeping one twisted-column side: every configuration reproduces its target; joint steps stay small."""
    rep = robot.load_ruled_json(str(DATA / "ruled_json" / "twisted_column.json"))
    face = next(f for f in rep.faces if f.label == "wire" and len(f.rulings) >= 5)
    for cell, place, bow in ((ur, (0.5, -0.3, 0.0), 0.25), (kr, (1.4, -0.5, 0.0), 0.6)):
        jp = robot.wire_face_path(cell, face, 0.0035, place, bow_depth=bow)
        assert not jp.missing and len(jp.joints) == len(face.rulings)
        for q, T in zip(jp.joints, jp.targets):
            assert np.linalg.norm(cell.fk(q) - T) < 1e-6
        assert jp.max_step < math.radians(45), math.degrees(jp.max_step)


def test_exporters_write_every_configuration():
    from lithocam import export
    qs = [[0.1 * i, -1.0, 1.2, -0.3, 1.5, 0.0] for i in range(4)]
    ur_prog = export.urscript(qs, home=[0, -1.57, 1.57, -1.57, -1.57, 0], digital_out=0)
    assert ur_prog.count("movej(") == 6 and "set_standard_digital_out(0, True)" in ur_prog
    assert ur_prog.strip().endswith("lithocam()")
    k = export.krl(qs, output=12)
    assert k.count("PTP {AXIS:") == 4 and "$OUT[12] = TRUE" in k and k.strip().endswith("END")
    assert "A1 17.1887" in k                                 # 0.3 rad on the fourth point


def test_turntable_brings_the_far_side_into_reach(ur):
    """On a fixed table the panel's far side is out of the UR10e's reach; a turntable (0/90/180/270) brings every
    wire ruling of the panel into reach."""
    rep = robot.load_ruled_json(str(DATA / "ruled_json" / "cladding_panel.json"))
    fixed = robot.wire_reach_ext(ur, rep, (0.0, 0.0, 0.0), robot.Positioners(table_center=(0.5, -0.3, 0.0)))
    turn = robot.wire_reach_ext(ur, rep, (-0.3, -0.2, 0.0),
                                robot.Positioners(table_deg=(0, 90, 180, 270), table_center=(0.8, -0.1, 0.0)))
    assert fixed.fraction < 0.9          # 0.85 at the time of writing
    assert turn.fraction == 1.0


def test_track_extends_the_kr120(kr):
    """A part 3.6 m out is beyond the fixed KR120; on a 0..3 m track it is reachable."""
    rep = robot.load_ruled_json(str(DATA / "ruled_json" / "twisted_column.json"))
    # Table 0.2 m high at y = -0.3 (was z = 0, y = -0.15). With the maker A2 range -140/-5 deg (was -155/+35;
    # KUKA Typenuebersicht RR/DE/10/0416, PDF page 3, column 21 'KR QUANTEC pro', 120 kg row) the floor-level part reaches 89 % from the track.
    # The table also moved in y: at y = -0.15 the 0.2 m table alone reaches 97.8 % (45 of 46 rulings); at y = -0.3
    # every ruling is in reach from some track position.
    far = robot.Positioners(table_center=(3.6, -0.3, 0.2))
    assert robot.wire_reach_ext(kr, rep, (0.0, 0.0, 0.0), far, bow_depth=0.6).fraction == 0.0
    track = robot.Positioners(track=(0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0), table_center=(3.6, -0.3, 0.2))
    got = robot.wire_reach_ext(kr, rep, (0.0, 0.0, 0.0), track, bow_depth=0.6)
    assert got.fraction == 1.0
    assert all(c[0] > 0 for c in got.choices)


@needs_core
def test_collision_checking_rejects_paths_through_the_part():
    """Without obstacles the UR10e path over the twisted column's face 1 runs the arm through the column; with the
    column (its STL) and a table in the scene and the turntable turning the face to the robot, every ruling is solved
    with no colliding configuration."""
    rep = robot.load_ruled_json(str(DATA / "ruled_json" / "twisted_column.json"))
    face = next(f for f in rep.faces if f.index == 1)
    place = (0.5, -0.3, 0.0)
    blind = robot.wire_face_path(robot.Cell("ur10e"), face, 0.0035, place, bow_depth=0.25)
    probe = robot.Cell("ur10e")
    probe.add_mesh_obstacle("part", str(DATA / "stl" / "twisted_column.stl"), 1e-3, place)
    assert sum(probe.in_collision(q) for q in blind.joints) > 0
    yaw = robot.facing_yaw(face, place)
    cell = robot.Cell("ur10e")
    cell.add_mesh_obstacle("part", str(DATA / "stl" / "twisted_column.stl"), 1e-3, place, yaw)
    cell.add_box_obstacle("table", (0.8, 0.8, 0.04), (place[0], place[1], -0.021))
    jp = robot.wire_face_path(cell, robot.turned_face(face, yaw), 0.0035, place, bow_depth=0.25,
                              roll_deg=tuple(range(-90, 91, 10)))
    assert not jp.missing and len(jp.joints) == len(face.rulings)
    assert not any(cell.in_collision(q) for q in jp.joints)


def test_far_side_face_is_out_of_reach(ur):
    """The panel spans x = 0.5 .. 1.1 m. On its far side (normal +x) the bow's flange would sit at x = 1.35 m,
    beyond the UR10e's 1.3 m reach; the near side (normal -x) is fully reachable. (No collision check yet, so the
    bottom face is kinematically reachable too.)"""
    rep = robot.load_ruled_json(str(DATA / "ruled_json" / "cladding_panel.json"))
    out = robot.wire_reach(ur, rep, (0.5, -0.3, 0.0), bow_depth=0.25)
    by_face = {f.index: f for f in out.faces}
    far = [f.index for f in rep.faces if f.label == "wire" and f.rulings and f.rulings[0].normal[0] > 0.99]
    near = [f.index for f in rep.faces if f.label == "wire" and f.rulings and f.rulings[0].normal[0] < -0.99]
    assert far and all(by_face[i].reachable == 0 for i in far)
    assert near and all(by_face[i].reachable == by_face[i].rulings for i in near)
