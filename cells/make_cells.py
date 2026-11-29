# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Write the URDF, SRDF and kinematics-plugin files for the lithocam robot cells.

    python cells/make_cells.py            (needs the tesseract-robotics wheel: the collision exclusions are sampled)

Writes the URDF and kinematics files, then samples the self-collision exclusions of each cell and writes its SRDF
(see SELF_COLLISION below). The sampling is seeded, so the files are the same on every run.

Robots
- UR10e: kinematics from Universal Robots' published DH parameters (d1 0.1807, a2 -0.6127, a3 -0.57155,
  d4 0.17415, d5 0.11985, d6 0.11655), in the joint-frame layout of the ROS ur_description. Ranges and speeds: see
  ur10e_body.
- KUKA KR120 R2500 PRO: joint origins and axes from ROS-Industrial kuka_experimental
  (kuka_kr120_support/urdf/kr120r2500pro_macro.xacro, BSD). Its axis ranges and speeds are NOT taken from there:
  that file carries another model's values (the KR 16-2 row of the KUKA table, every range and speed). Ours are
  the KUKA axis data of the KR 120 R2500 pro (KR_LIMITS below).
- ABB IRB 6700-200/2.60: joint origins, axes, limits and meshes from ROS-Industrial abb
  (abb_irb6700_support/urdf/irb6700_200_260_macro.xacro, Apache-2.0).

Collision geometry is primitive (cylinders and boxes) sized to enclose each link roughly. It is for reachability
and gross collision checks, not for clearance work near the robot; swap in the vendor meshes for that.

Cells (each arm on a fixed base, with its diamond-wire bow on tool0)
- ur10e, kr120, kr480_r3330_mt, kr500_r2830_mt, irb6700

cells/maker_data.json (MAKER_DATA below) names the maker document behind each cell's ranges and speeds. A cell file
is for one robot variant only.

The turntable is not in these files: its place is the station's work frame, so it is added at run time. With the
table driven as a coordinated external axis E1 (KUKA, ABB) lithocam.robot.Cell.add_rotary_table puts it into the
Tesseract scene graph as a revolute joint `turntable_e1` about world z, carrying the table top and the part
(lithocam.studio.planner.CellBackend); otherwise the part is a fixed obstacle turned per setup. A UR10e has no
external axis.
"""
import argparse
import math
import re
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PI = math.pi


def cyl(r, l, xyz="0 0 0", rpy="0 0 0"):
    return ('<collision><origin xyz="{}" rpy="{}"/><geometry><cylinder radius="{}" length="{}"/></geometry></collision>'
            '<visual><origin xyz="{}" rpy="{}"/><geometry><cylinder radius="{}" length="{}"/></geometry></visual>'
            ).format(xyz, rpy, r, l, xyz, rpy, r, l)


def box(sx, sy, sz, xyz="0 0 0", rpy="0 0 0"):
    return ('<collision><origin xyz="{}" rpy="{}"/><geometry><box size="{} {} {}"/></geometry></collision>'
            '<visual><origin xyz="{}" rpy="{}"/><geometry><box size="{} {} {}"/></geometry></visual>'
            ).format(xyz, rpy, sx, sy, sz, xyz, rpy, sx, sy, sz)


def link(name, geom=""):
    return '  <link name="{}">{}</link>\n'.format(name, geom)


VISUAL_STL = ("irb6700",)   # robots whose official visual meshes are STL, not COLLADA


def visual_path(collision_path):
    """cells/meshes/<robot>/<name>.stl (collision) -> cells/meshes/<robot>/visual/<name>.dae (visual; .stl for the
    robots in VISUAL_STL)."""
    robot, name = collision_path.split("/")
    return "{}/visual/{}.{}".format(robot, name.rsplit(".", 1)[0], "stl" if robot in VISUAL_STL else "dae")


def mesh(path, xyz="0 0 0", rpy="0 0 0"):
    """Official meshes at the official offset: the visual COLLADA mesh for display, the collision STL for
    calculation (Tesseract uses the collision geometry, as convex hulls, for contact checks)."""
    o = '<origin xyz="{}" rpy="{}"/>'.format(xyz, rpy)
    gv = '<geometry><mesh filename="package://cells/meshes/{}"/></geometry>'.format(visual_path(path))
    gc = '<geometry><mesh filename="package://cells/meshes/{}"/></geometry>'.format(path)
    return "<visual>{}{}</visual><collision>{}{}</collision>".format(o, gv, o, gc)


D90 = math.radians(90)
# UR10e mesh offsets from Universal_Robots_ROS2_Description config/ur10e/visual_parameters.yaml, expressed in this
# file's link frames (our base_link already includes the base_link_inertia yaw of pi, so the base mesh's own yaw of
# pi cancels it).
UR_MESH = {
    "base_link": ("ur10e/base.stl", "0 0 0", "0 0 0"),
    "shoulder_link": ("ur10e/shoulder.stl", "0 0 0", "0 0 {}".format(PI)),
    "upper_arm_link": ("ur10e/upperarm.stl", "0 0 0.1762", "{} 0 {}".format(D90, -D90)),
    "forearm_link": ("ur10e/forearm.stl", "0 0 0.0393", "{} 0 {}".format(D90, -D90)),
    "wrist_1_link": ("ur10e/wrist1.stl", "0 0 -0.135", "{} 0 0".format(D90)),
    "wrist_2_link": ("ur10e/wrist2.stl", "0 0 -0.12", "0 0 0"),
    "wrist_3_link": ("ur10e/wrist3.stl", "0 -0.0005 -0.1168", "{} 0 0".format(D90)),
}
KR_MESH = {n: ("kr120/{}.stl".format(n), "0 0 0", "0 0 0")
           for n in ("base_link", "link_1", "link_2", "link_3", "link_4", "link_5", "link_6")}


def joint(name, typ, parent, child, xyz="0 0 0", rpy="0 0 0", axis=None, lo=None, hi=None, vel=None):
    s = '  <joint name="{}" type="{}"><parent link="{}"/><child link="{}"/><origin xyz="{}" rpy="{}"/>'.format(
        name, typ, parent, child, xyz, rpy)
    if axis:
        s += '<axis xyz="{}"/>'.format(axis)
    if lo is not None:
        s += '<limit effort="0" lower="{:.6f}" upper="{:.6f}" velocity="{:.6f}"/>'.format(lo, hi, vel)
    return s + "</joint>\n"


# ---------------------------------------------------------------- UR10e
UR = dict(d1=0.1807, a2=-0.6127, a3=-0.57155, d4=0.17415, d5=0.11985, d6=0.11655)


def ur10e_body(prefix=""):
    p = prefix
    d1, a2, a3, d4, d5, d6 = (UR[k] for k in ("d1", "a2", "a3", "d4", "d5", "d6"))
    s = ""
    for n in UR_LINKS:
        s += link(p + n, mesh(*UR_MESH[n]))
    s += link(p + "tool0")
    lim = math.radians(360)
    # Ranges and speeds: UR10e User Manual, PolyScope 5, 711-039-00 (Software 5.26, Document 10.17.215), section 3.1,
    # printed p. 18: '+-360 deg for all joints except Elbow +-160 deg'; base and shoulder 120 deg/s, all other
    # joints 180 deg/s. The owner chose the elbow +-160 deg on 2026-11-25. The UR10e data sheet (Nov 2026) and the
    # PolyScope X manual 718-688-00 (p. 16) give the elbow +-360 deg; a controller on PolyScope X may allow more.
    elbow = math.radians(160)
    # base_link is turned 180 degrees about z from the DH base, as base_link -> base_link_inertia in the ROS 2
    # ur_description; with it Tesseract's analytic UR solver matches KDL on most poses (see robot.py: every IK
    # solution is checked against forward kinematics anyway)
    s += joint(p + "shoulder_pan_joint", "revolute", p + "base_link", p + "shoulder_link", "0 0 {}".format(d1),
               rpy="0 0 {}".format(PI), axis="0 0 1", lo=-lim, hi=lim, vel=math.radians(120))
    s += joint(p + "shoulder_lift_joint", "revolute", p + "shoulder_link", p + "upper_arm_link",
               rpy="{} 0 0".format(PI / 2), axis="0 0 1", lo=-lim, hi=lim, vel=math.radians(120))
    s += joint(p + "elbow_joint", "revolute", p + "upper_arm_link", p + "forearm_link", "{} 0 0".format(a2),
               axis="0 0 1", lo=-elbow, hi=elbow, vel=math.radians(180))
    s += joint(p + "wrist_1_joint", "revolute", p + "forearm_link", p + "wrist_1_link", "{} 0 {}".format(a3, d4),
               axis="0 0 1", lo=-lim, hi=lim, vel=math.radians(180))
    s += joint(p + "wrist_2_joint", "revolute", p + "wrist_1_link", p + "wrist_2_link", "0 {} 0".format(-d5),
               rpy="{} 0 0".format(PI / 2), axis="0 0 1", lo=-lim, hi=lim, vel=math.radians(180))
    s += joint(p + "wrist_3_joint", "revolute", p + "wrist_2_link", p + "wrist_3_link", "0 {} 0".format(d6),
               rpy="{} {} {}".format(PI / 2, PI, PI), axis="0 0 1", lo=-lim, hi=lim, vel=math.radians(180))
    s += joint(p + "wrist_3-tool0", "fixed", p + "wrist_3_link", p + "tool0")
    return s


UR_LINKS = ["base_link", "shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link",
            "wrist_3_link"]

# ---------------------------------------------------------------- KR120 R2500 PRO
# Axis ranges (deg) and speeds with rated payload (deg/s) of the KR 120 R2500 pro, standard floor version: KUKA
# Robotik Typenuebersicht, axis data table, RR/DE/10/0416, edition April 2016, PDF page 3, column 21 'KR QUANTEC
# pro', first row (120 kg, 2496 mm): A1 +-185, A2 -5/-140, A3 +155/-120, A4 +-350, A5 +-125, A6 +-350 deg;
# 136, 130, 120, 292, 258, 284 deg/s. (Until 2026-11-25 this table held the KR 16-2 values that the upstream
# kr120r2500pro_macro.xacro carries: A2 -155/+35, A3 -130/+154, A5 +-130; 156, 156, 156, 330, 330, 615 deg/s.)
# Convention: this URDF uses KUKA's zero and signs. At zero the upper arm (A2 to A3) lies along +x, horizontal, and
# the forearm continues it; A2 and A3 turn about +y, so a positive angle lowers the arm, and A2 = -90 with A3 = +90
# is KUKA's upper-arm-vertical, forearm-horizontal pose. The maker's numbers apply directly.
KR_LIMITS = [(-185, 185, 136), (-140, -5, 130), (-120, 155, 120), (-350, 350, 292), (-125, 125, 258),
             (-350, 350, 284)]


def kr120_body(prefix=""):
    p = prefix
    s = ""
    for n in KR_LINKS:
        s += link(p + n, mesh(*KR_MESH[n]))
    s += link(p + "flange") + link(p + "tool0")
    org = ["0 0 0.675", "0.35 0 0", "1.150 0 0", "1.0 0 -0.041", "0 0 0", "0 0 0"]
    axes = ["0 0 -1", "0 1 0", "0 1 0", "-1 0 0", "0 1 0", "-1 0 0"]
    parents = ["base_link", "link_1", "link_2", "link_3", "link_4", "link_5"]
    for i in range(6):
        lo, hi, v = KR_LIMITS[i]
        s += joint(p + "joint_a{}".format(i + 1), "revolute", p + parents[i], p + "link_{}".format(i + 1), org[i],
                   axis=axes[i], lo=math.radians(lo), hi=math.radians(hi), vel=math.radians(v))
    s += joint(p + "joint_a6-flange", "fixed", p + "link_6", p + "flange", "0.215 0 0")
    s += joint(p + "flange-tool0", "fixed", p + "flange", p + "tool0", rpy="0 {} 0".format(PI / 2))
    return s


KR_LINKS = ["base_link", "link_1", "link_2", "link_3", "link_4", "link_5", "link_6"]

# ---------------------------------------------------------------- KUKA KR 480 R3330 MT and KR 500 R2830 MT
# Dimensions from the KUKA KR 500 FORTEC operating instructions (BA KR 500 FORTEC V2, 16.04.2014, section 4,
# "Working envelope" figures, public PDF at
# http://supportwop.com/IntegrationRobot/content/2-Robots/Charges_lourdes(300-1300kg)/Fortec/BA_KR_500_FORTEC_en.pdf):
#   Fig. 4-2, KR 500 R2830:  A1-A2 offset 500, base to A2 1045, A2 to A3 1300, A3 to A4/A5 point 1025,
#                            A4/A5 point to flange 290, A3-to-wrist offset 55, maximum reach 2826
#   Fig. 4-27, KR 340 R3330: same except A3 to A4/A5 point 1525, maximum reach 3326
# Maximum reach is measured to the A4/A5 intersection (the working-envelope reference point), not to the flange.
# The MT (machine tool) variants are not in that manual: it does not mention them. The KUKA product page and the
# KUKA table RR/DE/10/0416 (April 2016) give the KR 500 R2830 MT 500 kg and 2826 mm and the KR 480 R3330 MT 480 kg
# and 3326 mm, the reaches of the R2830 and R3330 arms, so the arm dimensions above are used for them.
# Axis data of the MT arms: KUKA data sheet 'KR 500 MT FORTEC' (KR 500 R2830 MT and KR 480 R3330 MT, page 1, 'Axis
# data'; no document number printed; file of May 2014, from the KUKA download centre), the same values in KUKA
# RR/DE/10/0416, PDF page 3, column 31 'KR 500 FORTEC MT': A1 +-185, A2 +20/-130, A3 +144/-100, A4 +-350,
# A5 +-120, A6 +-350 deg; speeds with rated payload 45, 45, 45, 90, 83, 130 deg/s. The MT arm does NOT have the
# standard arm's A1 to A3 speeds (90, 80, 75 deg/s in BA KR 500 FORTEC V2); those were used here until 2026-11-25.
# Convention: KUKA's zero and signs, as the KR120 above. The figure gives the 55 mm offset
# without a visible sign; its sign (A4/A5 point 55 mm ABOVE the A3 axis in the L pose, opposite to the KR120) is
# taken from the Q-LAB KR500 link meshes read at run time (tests/test_robomove.py checks it when the clone is
# present). Link shapes are primitive boxes and cylinders (no public meshes).
KR_FORTEC_LIMITS = [(-185, 185, 45), (-130, 20, 45), (-100, 144, 45), (-350, 350, 90), (-120, 120, 83),
                    (-350, 350, 130)]
KR_FORTEC = {
    "kr500_r2830_mt": dict(label="KUKA KR 500 R2830 MT", a1=0.500, a2=0.055, c1=1.045, c2=1.300, c3=1.025,
                           c4=0.290),
    "kr480_r3330_mt": dict(label="KUKA KR 480 R3330 MT", a1=0.500, a2=0.055, c1=1.045, c2=1.300, c3=1.525,
                           c4=0.290),
}


def fortec_body(p_):
    """URDF body of a KR QUANTEC/FORTEC-class arm from the dimensions in KR_FORTEC[...] (joint layout as kr120)."""
    a1, a2, c1, c2, c3, c4 = (p_[k] for k in ("a1", "a2", "c1", "c2", "c3", "c4"))
    X = "0 {} 0".format(PI / 2)            # cylinder axis z -> x
    Y = "{} 0 0".format(PI / 2)            # cylinder axis z -> y
    geom = {
        "base_link": cyl(0.50, 0.40, "0 0 0.20"),
        "link_1": cyl(0.42, c1, "0 0 {}".format(-c1 / 2)) + cyl(0.33, 0.70, "{} 0 0".format(a1), Y),
        "link_2": box(c2, 0.36, 0.40, "{} 0 0".format(c2 / 2)),
        "link_3": box(c3, 0.30, 0.30, "{} 0 {}".format(c3 / 2, a2 / 2)) + cyl(0.26, 0.50, "0 0 0", Y),
        "link_4": cyl(0.16, 0.30, "0 0 0", X),
        "link_5": cyl(0.15, 0.24, "0 0 0", Y),
        "link_6": cyl(0.13, 0.12, "0.06 0 0", X),
    }
    s = ""
    for n in KR_LINKS:
        s += link(n, geom[n])
    s += link("flange") + link("tool0")
    org = ["0 0 {}".format(c1), "{} 0 0".format(a1), "{} 0 0".format(c2), "{} 0 {}".format(c3, a2), "0 0 0", "0 0 0"]
    axes = ["0 0 -1", "0 1 0", "0 1 0", "-1 0 0", "0 1 0", "-1 0 0"]
    parents = ["base_link", "link_1", "link_2", "link_3", "link_4", "link_5"]
    for i in range(6):
        lo, hi, v = KR_FORTEC_LIMITS[i]
        s += joint("joint_a{}".format(i + 1), "revolute", parents[i], "link_{}".format(i + 1), org[i], axis=axes[i],
                   lo=math.radians(lo), hi=math.radians(hi), vel=math.radians(v))
    s += joint("joint_a6-flange", "fixed", "link_6", "flange", "{} 0 0".format(c4))
    s += joint("flange-tool0", "fixed", "flange", "tool0", rpy="0 {} 0".format(PI / 2))
    return s


def fortec_plugins(p_):
    """OPW parameters for the same arm (same joint conventions as the KR120)."""
    opw = KR_OPW
    for k, old in (("a1", "0.350"), ("a2", "0.041"), ("c1", "0.675"), ("c2", "1.150"), ("c3", "1.000"),
                   ("c4", "0.215")):
        v = -p_[k] if k == "a2" else p_[k]   # OPW a2 is the negative of the wrist height above the A3 axis
        opw = opw.replace("{}: {}".format(k, old), "{}: {:.3f}".format(k, v))
    return KR_PLUGINS.replace(KR_OPW, opw)


# ---------------------------------------------------------------- ABB IRB 6700-200/2.60
# Joint origins, axes and limits from ROS-Industrial abb (Apache-2.0), abb_irb6700_support,
# urdf/irb6700_200_260_macro.xacro, expanded here by hand (prefix "", no xacro tool): A1 on z at 0.78 m, A2 offset
# 0.32 m, A2 to A3 1.125 m, A3 to the wrist offset 0.2 m up and 1.1425 m along the forearm, wrist to flange 0.2 m.
# Limits (deg, deg/s) are the xacro's, and equal the ABB IRB 6700 product specification for the 200/2.60 variant:
# A1 +-170, A2 +85/-65, A3 +70/-180, A4 +-300, A5 +-130, A6 +-360; 110, 110, 110, 190, 150, 210 deg/s.
# The xacro also has two mimic joints (cylinder_joint, piston_joint) that animate the A2 balancer. Both are
# left out: Tesseract's kinematic group and the studio's chain take no mimic joints, and a balancer frozen at the zero
# pose would be wrong at every other pose. Their meshes are not copied.
IRB_LIMITS = [(-170, 170, 110), (-65, 85, 110), (-180, 70, 110), (-300, 300, 190), (-130, 130, 150),
              (-360, 360, 210)]
IRB_MESH = {n: ("irb6700/{}.stl".format(n), "0 0 0", "0 0 0") for n in KR_LINKS}
IRB = dict(c1=0.78, a1=0.32, c2=1.125, a2=0.2, c3=1.1425, c4=0.2)


def irb6700_body():
    s = ""
    for n in KR_LINKS:
        s += link(n, mesh(*IRB_MESH[n]))
    s += link("flange") + link("tool0")
    org = ["0 0 {}".format(IRB["c1"]), "{} 0 0".format(IRB["a1"]), "0 0 {}".format(IRB["c2"]),
           "0 0 {}".format(IRB["a2"]), "{} 0 0".format(IRB["c3"]), "{} 0 0".format(IRB["c4"])]
    axes = ["0 0 1", "0 1 0", "0 1 0", "1 0 0", "0 1 0", "1 0 0"]
    parents = ["base_link", "link_1", "link_2", "link_3", "link_4", "link_5"]
    for i in range(6):
        lo, hi, v = IRB_LIMITS[i]
        s += joint("joint_{}".format(i + 1), "revolute", parents[i], "link_{}".format(i + 1), org[i], axis=axes[i],
                   lo=math.radians(lo), hi=math.radians(hi), vel=math.radians(v))
    s += joint("joint_6-flange", "fixed", "link_6", "flange")
    s += joint("link_6-tool0", "fixed", "flange", "tool0", rpy="0 {} 0".format(PI / 2))
    return s


# OPW parameters (spherical wrist, offset arm): a1 shoulder offset, a2 = minus the wrist height above the A3 axis,
# c1..c4 link lengths. The URDF has the forearm along +x at zero joints, OPW has it up, hence the A3 offset of
# -pi/2 (found by trying the offset and sign combinations against forward kinematics, as for the KR120). Checked against KDL forward kinematics by tests/test_irb6700.py.
IRB_OPW = """          class: OPWInvKinFactory
          config:
            base_link: base_link
            tip_link: tool0
            params:
              a1: 0.320
              a2: -0.200
              b: 0.000
              c1: 0.780
              c2: 1.125
              c3: 1.1425
              c4: 0.200
              offsets: [0, 0, -1.57079632679, 0, 0, 0]
              sign_corrections: [1, 1, 1, 1, 1, 1]
"""



# ---------------------------------------------------------------- files

# ---------------------------------------------------------------- wire-saw tools
# A U-shaped diamond-wire bow saw on tool0 (tool x = wire direction, tool z = out of the flange). The wire runs
# along x at z = depth between the bottoms of two pulleys at x = -half and +half; its return run goes back over
# the beam. Frame, pulleys, drive motor and the cutting run of the wire are collision geometry (2026-11-17). The wire
# link `wiresaw_wire` is a cylinder on the wire's centre line between the pulley bottoms, WIRE_LINE_RADIUS thick: a
# line, not a wire size. lithocam.robot.Cell.set_wire_diameter gives it the mounted wire tool's diameter at run time,
# and Cell.set_wire_tool allows its contact with the part (the cut); against the table, the turntable, the robot and
# everything else it is checked.
WIRE_LINE_RADIUS = 0.00005     # m: the centre line (0.1 mm across), replaced by the wire tool's diameter at run time
WIRE_TOOLS = {
    # UR10e (payload 12.5 kg): light aluminium bow, 440 mm wire span, 80 mm pulleys
    "ur10e": dict(half=0.22, depth=0.25, rp=0.04, beam=0.035, plate=(0.10, 0.10, 0.015), motor=(0.07, 0.07, 0.09)),
    # KR120 (payload 120 kg): steel bow, 800 mm span, 180 mm pulleys, larger drive
    "kr120": dict(half=0.40, depth=0.60, rp=0.09, beam=0.07, plate=(0.22, 0.22, 0.03), motor=(0.16, 0.16, 0.20)),
}
# the KR 480 and KR 500 MT cells carry the same steel bow (480 and 500 kg payload)
WIRE_TOOLS["kr480_r3330_mt"] = WIRE_TOOLS["kr500_r2830_mt"] = WIRE_TOOLS["kr120"]
# the IRB 6700-200/2.60 (200 kg payload) carries it too
WIRE_TOOLS["irb6700"] = WIRE_TOOLS["kr120"]


def wire_tool_parts(t):
    """[(name, kind, size, xyz, rpy)] in tool0 coordinates; kind box (size = x y z) or cylinder (radius, length)."""
    h, d, rp, w = t["half"], t["depth"], t["rp"], t["beam"]
    px, py, pz = t["plate"]
    zb = pz + w / 2                                   # beam centre height
    arm_len = (d - rp) - zb
    parts = [
        ("plate", "box", (px, py, pz), (0, 0, pz / 2), (0, 0, 0)),
        ("beam", "box", (2 * h + 2 * rp, w, w), (0, 0, zb), (0, 0, 0)),
        ("arm_a", "box", (w, w, arm_len), (-h, 0, zb + arm_len / 2), (0, 0, 0)),
        ("arm_b", "box", (w, w, arm_len), (h, 0, zb + arm_len / 2), (0, 0, 0)),
        ("pulley_a", "cylinder", (rp, w * 0.8), (-h, 0, d - rp), (PI / 2, 0, 0)),
        ("pulley_b", "cylinder", (rp, w * 0.8), (h, 0, d - rp), (PI / 2, 0, 0)),
        ("motor", "box", t["motor"], (-h * 0.5, 0, zb + w / 2 + t["motor"][2] / 2), (0, 0, 0)),
        ("wire", "cylinder", (WIRE_LINE_RADIUS, 2 * h), (0, 0, d), (0, PI / 2, 0)),   # cylinder z along tool x
    ]
    return parts


def wire_tool_xml(robot_name, parent="tool0"):
    s = ""
    t = WIRE_TOOLS[robot_name]
    for name, kind, size, xyz, rpy in wire_tool_parts(t):
        o = '<origin xyz="{} {} {}" rpy="{} {} {}"/>'.format(*xyz, *rpy)
        g = ('<box size="{} {} {}"/>'.format(*size) if kind == "box"
             else '<cylinder radius="{}" length="{}"/>'.format(*size))
        s += link("wiresaw_" + name, "<visual>{0}<geometry>{1}</geometry></visual>"
                                     "<collision>{0}<geometry>{1}</geometry></collision>".format(o, g))
        s += joint("tool0-wiresaw_" + name, "fixed", parent, "wiresaw_" + name)
    return s


WIRE_TOOL_LINKS = ["wiresaw_" + p[0] for p in wire_tool_parts(WIRE_TOOLS["ur10e"])]


# ---------------------------------------------------------------- maker data (cells/maker_data.json)
# Which maker document stands behind each cell's axis ranges and speeds, checked 2026-11-24 (docs/ROBOT_DATA.md).
# A cell file is for one variant only: a robot of another variant needs its own ranges and speeds.
CHECKED = "2026-11-24"
D_K2016 = dict(title="KUKA Robotik Typenuebersicht / Produktpalette, axis data table (DE)", number="RR/DE/10/0416",
               revision="Edition April 2016", date="2016-04", url="https://wtp.hoechsmann.com/de/lexikon/pdf/kuk_katalog_2016.pdf",
               host="KUKA distributor (Hoechsmann)")
D_KMT = dict(title="KR 500 MT FORTEC data sheet (KR 500 R2830 MT, KR 480 R3330 MT)", number="none printed",
             revision="none printed", date="2014-05 (file date)", page="page 1, 'Axis data'",
             url="not recorded (copy from the KUKA download centre, supplied by the owner)")
D_BA500 = dict(title="KR 500 FORTEC operating instructions (dimensions only)", number="BA KR 500 FORTEC V2",
               revision="V2", date="2014-04-16", page="section 4, working envelope figures 4-2 and 4-27",
               url="http://supportwop.com/IntegrationRobot/content/2-Robots/Charges_lourdes(300-1300kg)/Fortec/"
                   "BA_KR_500_FORTEC_en.pdf")
D_UR5 = dict(title="UR10e User Manual, PolyScope 5, section 3.1 Technical Specifications UR10e", number="711-039-00",
             revision="Software Version 5.26, Document Version 10.17.215", date="2026", page="printed p. 18",
             url="https://www.universal-robots.com/manuals/EN/PDF/SW5_26/user-manual-UR10e-PDF_online/"
                 "711-039-00_UR10e_User_Manual_en_Global.pdf", host="Universal Robots")
D_URX = dict(title="UR10e User Manual, PolyScope X, section 3.1 Technical Specifications", number="718-688-00",
             revision="Software Version 10.15, Document Version 10.20.620", date="2026", page="p. 16",
             url="https://www.universal-robots.com/manuals/EN/PDF/SW10_15/user-manual-UR10e-PolyX-PDF_online/"
                 "718-688-00_UR10e_User_Manual_PolyScopeX_en_Global.pdf", host="Universal Robots")
D_IRB = dict(title="IRB 6700 industrial robot data sheet", number="ROB0252EN", revision="J", date="not recorded",
             page="axis working range and axis max. speed table, variant 200/2.60",
             url="not recorded (distributor-hosted copy supplied by the owner, read in the owner's browser on "
                 "2026-11-24; no copy on disk)")
MAKER_DATA = {
    "ur10e": dict(
        status="verified", variant="UR10e (e-Series)", documents=[D_UR5, D_URX],
        notes=["elbow_joint +-160 deg: the PolyScope 5 manual 711-039-00 p. 18, chosen by the owner on 2026-11-25 "
               "(was +-180 until then); the data sheet and the PolyScope X manual give +-360 deg",
               "other joints +-360 deg; base and shoulder 120 deg/s, other joints 180 deg/s"],
        cable_options=["the arm is cabled inside; PolyScope 'Joint Limits' (safety settings) sets a position range "
                       "and a speed per joint, position accuracy 5 deg (711-039-00 p. 118, p. 132); a tool cable "
                       "outside the arm needs its own allowance"]),
    "kr120": dict(
        status="verified", variant="KR 120 R2500 pro (KR QUANTEC pro), standard floor version",
        documents=[dict(D_K2016, page="PDF page 3, column 21 'KR QUANTEC pro', first row (120 kg)")],
        notes=["until 2026-11-25 the cell held the KR 16-2 values of the upstream kr120r2500pro_macro.xacro",
               "ceiling variants have other axis data (table footnote 3); speeds are with rated payload",
               "the KUKA download centre lists no current KR 120 R2500 pro document (owner, 2026-11-25)"],
        cable_options=["the table states no energy supply system limits; not known for this cell"]),
    "kr500_r2830_mt": dict(
        status="verified", variant="KR 500 R2830 MT (KR 500 FORTEC MT)",
        documents=[D_KMT, dict(D_K2016, page="PDF page 3, column 31 'KR 500 FORTEC MT', first row"), D_BA500],
        notes=["A1 to A3 45 deg/s (were 90, 80, 75 deg/s, the standard arm's, until 2026-11-25)",
               "arm dimensions from BA KR 500 FORTEC V2 (standard KR 500 R2830 arm); the manual does not mention MT"],
        cable_options=["energy supply systems A1-A3 and A3-A6 exist (BA KR 500 FORTEC V2 section 6); no reduced "
                       "ranges are stated; not known for the MT"]),
    "kr480_r3330_mt": dict(
        status="verified", variant="KR 480 R3330 MT (KR 500 FORTEC MT)",
        documents=[D_KMT, dict(D_K2016, page="PDF page 3, column 31 'KR 500 FORTEC MT', second row"), D_BA500],
        notes=["A1 to A3 45 deg/s (were 90, 80, 75 deg/s, the standard arm's, until 2026-11-25)",
               "arm dimensions from BA KR 500 FORTEC V2 (KR 340 R3330 arm); the manual does not mention MT"],
        cable_options=["energy supply systems A1-A3 and A3-A6 exist (BA KR 500 FORTEC V2 section 6); no reduced "
                       "ranges are stated; not known for the MT"]),
    "irb6700": dict(
        status="verified", variant="IRB 6700-200/2.60 (other IRB 6700 variants are slower: 100, 90, 90, 170, 120, "
                                   "190 deg/s)",
        documents=[D_IRB],
        notes=["all six ranges and speeds match ROB0252EN Rev. J for the 200/2.60; no change",
               "axis 1 +-220 deg and axis 6 up to +-93.7 revolutions are options, not used"],
        cable_options=["integrated dress pack option: axis 5 +-120 deg, axis 6 +-220 deg (bare +-130, +-360)"]),
}


def maker_data_json(cells_xml):
    """cells/maker_data.json: per cell, the maker record plus the joint limits as written to its URDF."""
    import json
    out = {"schema": "lithocam.cell_maker_data/1", "date_checked": CHECKED, "cells": {}}
    for name, text in cells_xml.items():
        joints = []
        for m in re.finditer(r'<joint name="([^"]+)" type="revolute">.*?<limit effort="0" lower="([^"]+)" '
                             r'upper="([^"]+)" velocity="([^"]+)"/>', text):
            joints.append(dict(name=m.group(1), lower=float(m.group(2)), upper=float(m.group(3)),
                               velocity=float(m.group(4))))
        rec = dict(MAKER_DATA[name], date_checked=CHECKED, joint_limits=joints)
        out["cells"][name] = rec
    return json.dumps(out, indent=1, ensure_ascii=False) + "\n"


def urdf(name, body):
    return ('<?xml version="1.0"?>\n<robot name="{}" xmlns:tesseract="https://github.com/tesseract-robotics/tesseract"'
            ' tesseract:make_convex="true">\n  <link name="world"/>\n{}</robot>\n').format(name, body)


# ---------------------------------------------------------------- self-collision exclusions (SELF_COLLISION)
# 2026-11-17, approved by the owner: exclusions by sampling instead of the fixed rule "every pair up to two links
# apart". The convention follows the MoveIt Setup Assistant's collision matrix (random robot positions, 10,000 by
# default; pairs always in collision, never in collision, or adjacent are disabled), with deliberate differences
# under lithocam's rule "no contact, ever":
#   - Adjacent: links joined by a joint, and the bow's parts with each other and with the link the flange is on (one
#     bolted body), stay excluded.
#   - Sampled: only the pairs the old rule excluded are candidates (links two apart in the arm, the bow's parts with
#     the link before the last). A candidate that meets in no sample of SAMPLES is excluded with reason "Never"; one
#     that meets in any sample is checked. Pairs three or more apart are always checked: excluding a pair never seen
#     in contact saves time, but a pose the samples missed could still meet.
#   - A candidate that meets in every sample is NOT excluded: that is a hull too fat for its link, to be fixed in
#     the hull, not hidden. main() lists such pairs.
# Samples: uniform within the URDF joint limits, numpy default_rng(SEED), in an oracle copy of the cell without
# exclusions (Tesseract's convex hulls, as the planner checks them).
SAMPLES = 10000
SEED = 20261117


def candidate_pairs(links, extra=()):
    """(adjacent pairs, candidate pairs) of the arm chain `links` (in order) plus the extra tool candidates."""
    adj = {tuple(sorted((links[i], links[i + 1]))) for i in range(len(links) - 1)}
    cand = {tuple(sorted((links[i], links[i + 2]))) for i in range(len(links) - 2)}
    return adj, cand | {tuple(sorted(p)) for p in extra}


def sample_contacts(name, out_dir, pairs, samples=SAMPLES, seed=SEED):
    """{pair: samples in contact} for `pairs`, from an oracle copy of the cell (the URDF as written, an SRDF with no
    exclusions) in a temporary folder. Needs tesseract-robotics and lithocam (python/src of this repository)."""
    src = str(HERE.parent / "python" / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    import numpy as np
    from lithocam.robot import Cell
    from tesseract_robotics.tesseract_collision import (ContactRequest, ContactResultMap, ContactResultVector,
                                                        ContactTestType_ALL)
    tmp = Path(tempfile.mkdtemp(prefix="lithocam_cells_"))
    try:
        shutil.copy(out_dir / (name + ".urdf"), tmp / (name + ".urdf"))
        text = (out_dir / (name + ".srdf")).read_text(encoding="utf-8")
        (tmp / (name + ".srdf")).write_text(re.sub(r"\s*<disable_collisions[^>]*/>", "", text), encoding="utf-8")
        c = Cell(name, cells_dir=tmp)
        c.in_collision(np.zeros(len(c.joint_names)))
        mgr = c.env.getDiscreteContactManager()
        mgr.setActiveCollisionObjects(c.env.getActiveLinkNames())
        rng = np.random.default_rng(seed)
        lim = c.limits
        Q = lim[:, 0] + rng.random((samples, len(lim))) * (lim[:, 1] - lim[:, 0])
        hits = {p: 0 for p in pairs}
        for q in Q:
            c._solver.setState(c.joint_names, q)
            st = c._solver.getState()                      # kept alive while its transforms are used
            mgr.setCollisionObjectsTransform(st.link_transforms)
            res = ContactResultMap()
            mgr.contactTest(res, ContactRequest(ContactTestType_ALL))
            vec = ContactResultVector()
            res.flattenMoveResults(vec)
            seen = {tuple(sorted((str(vec[i].link_names[0]), str(vec[i].link_names[1])))) for i in range(len(vec))}
            for p in seen & set(hits):
                hits[p] += 1
        return hits
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def srdf(name, group_xml, plugins_file, rows=""):
    return ('<?xml version="1.0"?>\n<robot name="{}">\n{}'
            '  <kinematics_plugin_config filename="package://cells/{}"/>\n'
            '  <contact_managers_plugin_config filename="package://cells/contact_manager_plugins.yaml"/>\n'
            '{}</robot>\n').format(name, group_xml, plugins_file, rows)


def write_srdf(name, out_dir, group_xml, plugins_file, links, tool, samples=SAMPLES, seed=SEED):
    """Sample the candidates and write the cell's SRDF. `tool` = (rigid pairs, candidate pairs) of tool_pairs.
    Returns {candidate pair: samples in contact}."""
    tool_rigid, tool_cand = tool
    adj, cand = candidate_pairs(links, tool_cand)
    fixed = adj | {tuple(sorted(p)) for p in tool_rigid}
    (out_dir / (name + ".srdf")).write_text(srdf(name, group_xml, plugins_file), encoding="utf-8")
    hits = sample_contacts(name, out_dir, sorted(cand - fixed), samples, seed)
    rows = ("  <!-- self-collision exclusions (cells/make_cells.py SELF_COLLISION): adjacent links and the bolted bow "
            "are Adjacent; candidates sampled {} times (numpy default_rng({})) are excluded only when they never met "
            "-->\n").format(samples, seed)
    for a, b in sorted(fixed):
        rows += '  <disable_collisions link1="{}" link2="{}" reason="Adjacent"/>\n'.format(a, b)
    for (a, b), n in sorted(hits.items()):
        if n == 0:
            rows += '  <disable_collisions link1="{}" link2="{}" reason="Never"/>\n'.format(a, b)
    (out_dir / (name + ".srdf")).write_text(srdf(name, group_xml, plugins_file, rows), encoding="utf-8")
    return hits


UR_PLUGINS = """kinematic_plugins:
  search_libraries:
    - tesseract_kinematics_ur_factories
    - tesseract_kinematics_kdl_factories
  fwd_kin_plugins:
    manipulator:
      default: KDLFwdKinChain
      plugins:
        KDLFwdKinChain:
          class: KDLFwdKinChainFactory
          config: {base_link: base_link, tip_link: tool0}
  inv_kin_plugins:
    manipulator:
      default: URInvKin
      plugins:
        URInvKin:
          class: URInvKinFactory
          config:
            base_link: base_link
            tip_link: tool0
            params: {d1: 0.1807, a2: -0.6127, a3: -0.57155, d4: 0.17415, d5: 0.11985, d6: 0.11655}
        KDLInvKinChainLMA:
          class: KDLInvKinChainLMAFactory
          config: {base_link: base_link, tip_link: tool0}
"""

# OPW parameters for the KR120 R2500 PRO, checked against KDL forward kinematics by tests/test_cells.py.
KR_OPW = """          class: OPWInvKinFactory
          config:
            base_link: base_link
            tip_link: tool0
            params:
              a1: 0.350
              a2: 0.041
              b: 0.000
              c1: 0.675
              c2: 1.150
              c3: 1.000
              c4: 0.215
              offsets: [0, -1.57079632679, 0, 0, 0, 0]
              sign_corrections: [-1, 1, 1, -1, 1, -1]
"""

KR_PLUGINS = """kinematic_plugins:
  search_libraries:
    - tesseract_kinematics_opw_factories
    - tesseract_kinematics_kdl_factories
  fwd_kin_plugins:
    manipulator:
      default: KDLFwdKinChain
      plugins:
        KDLFwdKinChain:
          class: KDLFwdKinChainFactory
          config: {base_link: base_link, tip_link: tool0}
  inv_kin_plugins:
    manipulator:
      default: OPWInvKin
      plugins:
        KDLInvKinChainLMA:
          class: KDLInvKinChainLMAFactory
          config: {base_link: base_link, tip_link: tool0}
        OPWInvKin:
""" + KR_OPW
IRB_PLUGINS = KR_PLUGINS.replace(KR_OPW, IRB_OPW)

CONTACT = """contact_manager_plugins:
  search_libraries:
    - tesseract_collision_bullet_factories
    - tesseract_collision_fcl_factories
  discrete_plugins:
    default: BulletDiscreteBVHManager
    plugins:
      BulletDiscreteBVHManager:
        class: BulletDiscreteBVHManagerFactory
  continuous_plugins:
    default: BulletCastBVHManager
    plugins:
      BulletCastBVHManager:
        class: BulletCastBVHManagerFactory
"""


def tool_pairs(last_link, wrist_link):
    """(rigid, candidates) of the bow: its parts with each other and with the last link are one bolted body
    (excluded); its parts with the link before the last are sampled candidates."""
    rigid, cand = set(), set()
    for a in WIRE_TOOL_LINKS:
        rigid.add((last_link, a))
        cand.add((wrist_link, a))
        for b in WIRE_TOOL_LINKS:
            if a < b:
                rigid.add((a, b))
    return rigid, cand


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(HERE), help="folder to write the cell files to (default: cells/)")
    ap.add_argument("--samples", type=int, default=SAMPLES, help="self-collision samples per cell")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "contact_manager_plugins.yaml").write_text(CONTACT, encoding="utf-8")
    group = '  <group name="manipulator"><chain base_link="base_link" tip_link="tool0"/></group>\n'
    cells = []
    # UR10e with its wire-saw bow
    (out / "ur10e.urdf").write_text(urdf("ur10e", joint("world-base", "fixed", "world", "base_link") +
                                         ur10e_body() + wire_tool_xml("ur10e")), encoding="utf-8")
    (out / "ur10e_plugins.yaml").write_text(UR_PLUGINS, encoding="utf-8")
    cells.append(("ur10e", "ur10e_plugins.yaml", UR_LINKS, tool_pairs("wrist_3_link", "wrist_2_link")))
    # KR120 with its wire-saw bow
    (out / "kr120.urdf").write_text(urdf("kr120", joint("world-base", "fixed", "world", "base_link") +
                                         kr120_body() + wire_tool_xml("kr120")), encoding="utf-8")
    (out / "kr120_plugins.yaml").write_text(KR_PLUGINS, encoding="utf-8")
    cells.append(("kr120", "kr120_plugins.yaml", KR_LINKS, tool_pairs("link_6", "link_5")))
    # KR 480 R3330 MT and KR 500 R2830 MT with the same bow
    for name, p_ in KR_FORTEC.items():
        (out / (name + ".urdf")).write_text(urdf(name, joint("world-base", "fixed", "world", "base_link") +
                                                 fortec_body(p_) + wire_tool_xml(name)), encoding="utf-8")
        (out / (name + "_plugins.yaml")).write_text(fortec_plugins(p_), encoding="utf-8")
        cells.append((name, name + "_plugins.yaml", KR_LINKS, tool_pairs("link_6", "link_5")))
    # ABB IRB 6700-200/2.60 with the same bow
    (out / "irb6700.urdf").write_text(urdf("irb6700", joint("world-base", "fixed", "world", "base_link") +
                                           irb6700_body() + wire_tool_xml("irb6700")), encoding="utf-8")
    (out / "irb6700_plugins.yaml").write_text(IRB_PLUGINS, encoding="utf-8")
    cells.append(("irb6700", "irb6700_plugins.yaml", KR_LINKS, tool_pairs("link_6", "link_5")))
    (out / "maker_data.json").write_text(maker_data_json(
        {n: (out / (n + ".urdf")).read_text(encoding="utf-8") for n, *_ in cells}), encoding="utf-8")
    for name, plugins, links, tool in cells:
        hits = write_srdf(name, out, group, plugins, links, tool, a.samples)
        met = {p: n for p, n in hits.items() if n}
        print("{}: {} candidates, {} met (checked), {} never met (excluded)".format(
            name, len(hits), len(met), len(hits) - len(met)))
        for (x, y), n in sorted(met.items()):
            flag = "  ALWAYS: a hull too fat for its link, checked, fix the hull" if n == a.samples else ""
            print("   {}-{}: {} of {}{}".format(x, y, n, a.samples, flag))
    print("wrote", sorted(p.name for p in out.iterdir() if p.suffix in (".urdf", ".srdf", ".yaml")))


if __name__ == "__main__":
    main()
