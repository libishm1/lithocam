# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""A FANUC R-2000iC/165F kinematic model for the FANUC TP writer tests, labelled: geometry only (no meshes), built
from public data. Joint origins and axes: ros-industrial/fanuc fanuc_r2000ic_support/urdf/r2000ic165f_macro.xacro
(BSD-3-Clause, branch noetic-devel; the same numbers as lithocam.robotlib descriptor fanuc_r2000ic_165f, OPW a1 0.312,
c1 0.67, c2 1.075, a2 0.225, c3 1.28, c4 0.215). Joint limits: the robotlib descriptor (the same xacro; FANUC catalog
RR-2000iC(E)-09a for the spans). Not a cell for collision checks: tests plan with collisions off."""
import math
from pathlib import Path

ROBOT = "fanuc_r2000ic_165f"
LIMITS = [(-185, 185), (-60, 76), (-132, 180), (-360, 360), (-125, 125), (-360, 360)]
VEL = [130, 115, 125, 180, 180, 260]
JOINTS = [((0, 0, 0.670), (0, 0, 1)), ((0.312, 0, 0), (0, 1, 0)), ((0, 0, 1.075), (0, -1, 0)),
          ((0, 0, 0.225), (-1, 0, 0)), ((1.280, 0, 0), (0, -1, 0)), ((0.215, 0, 0), (-1, 0, 0))]


def urdf_text() -> str:
    links = ["base_link"] + ["link_{}".format(k) for k in range(1, 7)] + ["tool0", "base"]
    out = ['<?xml version="1.0"?>', '<robot name="r2000ic165f_kinematic_model">']
    out += ['  <link name="{}"/>'.format(n) for n in links]
    for k, ((x, y, z), (ax, ay, az)) in enumerate(JOINTS):
        lo, hi = LIMITS[k]
        out += ['  <joint name="joint_{}" type="revolute">'.format(k + 1),
                '    <origin xyz="{} {} {}" rpy="0 0 0"/>'.format(x, y, z),
                '    <parent link="{}"/>'.format("base_link" if k == 0 else "link_{}".format(k)),
                '    <child link="link_{}"/>'.format(k + 1),
                '    <axis xyz="{} {} {}"/>'.format(ax, ay, az),
                '    <limit lower="{:.9f}" upper="{:.9f}" effort="0" velocity="{:.6f}"/>'.format(
                    math.radians(lo), math.radians(hi), math.radians(VEL[k])),
                '  </joint>']
    out += ['  <joint name="link_6-tool0" type="fixed">', '    <origin xyz="0 0 0" rpy="{} {} 0"/>'.format(
        math.pi, -math.pi / 2), '    <parent link="link_6"/>', '    <child link="tool0"/>', '  </joint>',
            '  <joint name="base_link-base" type="fixed">', '    <origin xyz="0 0 0.670" rpy="0 0 0"/>',
            '    <parent link="base_link"/>', '    <child link="base"/>', '  </joint>', '</robot>']
    return "\n".join(out) + "\n"


def register(folder: Path, monkeypatch) -> str:
    """Make the model a station robot for this test (program.ROBOTS, HOME, POST_OPTIONS), native dialect fanuc."""
    from lithocam.studio import program
    p = Path(folder) / "r2000ic165f_kinematic.urdf"
    p.write_text(urdf_text(), encoding="ascii")
    monkeypatch.setitem(program.ROBOTS, ROBOT, ("FANUC R-2000iC/165F (kinematic model, public data)", str(p),
                                                "fanuc"))
    # home with the tool 30 deg below horizontal (axis 5 -30 deg). Until 2026-12-07 axis 5 was +30 deg: the tool 30 deg
    # above horizontal (the tool-upright rule refuses the move there) and the other wrist configuration than the dome's
    # cuts, so the transit to the first cut flipped the wrist with the spindle running (both refused, correctly)
    monkeypatch.setitem(program.HOME, ROBOT, [0.0, 0.0, 0.0, 0.0, -0.523599, 0.0])
    monkeypatch.setitem(program.POST_OPTIONS, ROBOT, {})
    # the robot's data file (URDF joint speeds) where the cell checklist and the rate check read it: this model's
    # URDF in the test folder (ratecheck reads cells/<robot>.urdf; the model is not a shipped cell)
    from lithocam import ratecheck
    (Path(folder) / "{}.urdf".format(ROBOT)).write_text(urdf_text(), encoding="ascii")
    real = ratecheck.robot_limits

    def robot_limits(robot, acceleration=None, cells_dir=None):
        return real(robot, acceleration, folder if robot == ROBOT and cells_dir is None else cells_dir)
    monkeypatch.setattr(ratecheck, "robot_limits", robot_limits)
    return ROBOT


def enter_cell(station) -> None:
    """The cell data a machine post asks of this model that the shared fixtures do not hold for it (they know the
    shipped robots only), entered by the test: the joint acceleration and the unwind pose with the spindle run-down.
    TEST values, not the values of any cell."""
    from cable_example import FIXTURE_NOTE
    if getattr(station, "joint_accel", None) is None:
        station.joint_accel = 3.0
    if getattr(station, "unwind", None) is None:
        station.unwind = {"pose_deg": [0.0, 0.0, 0.0, 0.0, -30.0, 0.0], "spindle_rundown_s": 10.0, "note": FIXTURE_NOTE}
