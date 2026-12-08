# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported in part from RG6-URCAP-GH and UR-10e_RG6_stacking_ROS2_wsl_gh (same author), relicensed under Apache-2.0 by
# the author: the grasp sequence (approach, descent, grip, retreat, place, release), the RG6 limits and width range,
# the URCap call form and the MoveIt 2 frame names (base_link, tool0, ur_manipulator).
"""Freed-piece removal with a parallel gripper (the UR10e with RG6 gripper): grasp candidates on the pieces that
lithocam.offcut reports, payload and grip-width checks, approach / grasp / retreat / place poses, a URScript program
for simulation (URSim) and a ROS 2 / MoveIt 2 export of the poses (YAML).

HARDWARE DORMANT. Nothing here talks to a robot. The URScript is for URSim; the gripper commands are cell I/O
PLACEHOLDERS (comments naming the width and force) with the OnRobot URCap call written as a comment, because the
URCap's rg_grip only exists on a pendant with the URCap installed and its tool-I/O ownership differs per cell
(UR-10e_RG6_stacking wiki/rg6_control_mechanisms.md, wiki/rg6_urcap_hardware_pitfalls.md).

Gripper limits (GripperSpec RG6), from the OnRobot RG6 datasheet v1.6 as recorded in the author's robot repos
(RG6-URCAP-GH wiki/mecha/rg6_gripper.md; UR-10e_RG6_stacking wiki/rg6_urcap_hardware_pitfalls.md): payload 6 kg force
fit (friction grip), 10 kg form fit; stroke 150 mm; grip force 25-120 N. The width a cell's RG6 reaches was measured
1.16-153.17 mm (UR-10e_RG6_stacking config/rg6_width_calibration.yaml; one cell, not a datasheet value). The finger
size used for the clearance checks (60 x 12 x 24 mm) is the placeholder of the Mecha plug-in, not a finger SKU: set
the real fingers. UR10e payload 12.5 kg (UR10e datasheet, as in AGENTS.md); the gripper's own mass is an input with no
default (the RG6 mass is not recorded in the sources above).

TCP: the source repos disagree, so there is no default. UR-10e_RG6_stacking uses 241 mm along tool0 z (bracket 51 mm
+ grasp frame 190 mm, tests/play_pickplace.py); RG6-URCAP-GH records the OnRobot default single TCP p[0, 0, 0.2786, 0,
0, 1.5708] (278.6 mm, 90 deg about z). Give `tcp_mm` (and `tcp_yaw_deg`) for the cell.

Grasp model (per piece, vertical approach against gravity, fingers closing horizontally):
  for each closing direction c in the horizontal plane (every `yaw_step_deg`), the contact band is the piece samples
  within `grip_depth` mm below the piece top and within half a finger width of the vertical plane through the centre
  of mass; the grip width is the band's extent along c plus one sample cell. A candidate is kept when the width is in
  the gripper's range with `open_clearance` on each side, the fingers' swept boxes (from the approach height to the
  band bottom) hold no sample of the other material, and the payload checks pass. Candidates are ranked by the
  smaller contact patch (samples within a cell of each jaw), then by the offset of the centre of mass from the jaw
  axis. The friction check (2 mu F >= m g) runs only with a friction coefficient given: none is sourced for a
  gripper pad on sawn stone.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import post

G = 9.80665
UR10E_PAYLOAD_KG = 12.5
UR_JOINTS = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint",
             "wrist_3_joint")
SOURCES = ("OnRobot RG6 datasheet v1.6, as recorded in RG6-URCAP-GH wiki/mecha/rg6_gripper.md and "
           "UR-10e_RG6_stacking_ROS2_wsl_gh wiki/rg6_urcap_hardware_pitfalls.md")


@dataclass(frozen=True)
class GripperSpec:
    name: str
    stroke_mm: float
    force_min_n: float
    force_max_n: float
    payload_force_fit_kg: float
    payload_form_fit_kg: float
    width_min_mm: float = 0.0
    finger_length_mm: float = 60.0      # PLACEHOLDER (Mecha Rg6Tool default), along the approach direction
    finger_thickness_mm: float = 12.0   # PLACEHOLDER, along the closing direction
    finger_width_mm: float = 24.0       # PLACEHOLDER, across the closing direction
    source: str = ""


RG6 = GripperSpec("OnRobot RG6", 150.0, 25.0, 120.0, 6.0, 10.0, 1.164, source=SOURCES)


@dataclass
class Grasp:
    piece: int
    yaw_deg: float                      # closing direction angle in the grid frame plane normal to gravity
    centre: np.ndarray                  # grasp point (mm, grid frame): jaw midpoint at the band's mid height
    width_mm: float                     # object width between the jaws
    open_mm: float                      # jaw opening for approach and release
    band_mm: Tuple[float, float]        # contact band z (bottom, top)
    patch: int                          # samples in the smaller contact patch
    com_offset_mm: float
    mass_kg: Optional[float]
    checks: Dict[str, object] = field(default_factory=dict)
    bottom_mm: float = 0.0              # the piece's lowest point along up
    up: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))

    @property
    def ok(self) -> bool:
        return all(v is True for k, v in self.checks.items() if k.endswith("_ok"))


def _basis(g):
    g = np.asarray(g, float)
    g = g / np.linalg.norm(g)
    a = np.array([1.0, 0, 0]) if abs(g[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = a - g * (a @ g)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(-g, e1), -g                     # e1, e2 horizontal, up


def grasp_candidates(piece, gripper: GripperSpec = RG6, force_n: float = 40.0, grip_depth: float = 0.0,
                     open_clearance: float = 5.0, approach_mm: float = 100.0, yaw_step_deg: float = 15.0,
                     obstacles: Optional[np.ndarray] = None, form_fit: bool = False, friction: Optional[float] = None,
                     gripper_mass_kg: Optional[float] = None, robot_payload_kg: float = UR10E_PAYLOAD_KG
                     ) -> List[Grasp]:
    """Grasp candidates on one lithocam.offcut Piece (or any object with points, cell, com, mass_kg, gravity, id),
    best first; see the module text. obstacles: samples (n, 3) of the other material (anchored stock, other pieces),
    grid frame mm. grip_depth 0 = the finger width (how far the jaws reach below the top)."""
    P = np.asarray(piece.points, float)
    cell = float(getattr(piece, "cell", 0.0) or 0.0)
    e1, e2, up = _basis(getattr(piece, "gravity", (0, 0, -1)))
    h = P @ up
    top, bot = float(h.max()) + cell / 2, float(h.min()) - cell / 2
    depth = float(grip_depth) if grip_depth and grip_depth > 0 else gripper.finger_width_mm
    depth = min(depth, top - bot)
    com = np.asarray(piece.com, float)
    m = getattr(piece, "mass_kg", None)
    O = None if obstacles is None or not len(obstacles) else np.asarray(obstacles, float)
    out = []
    for yaw in np.arange(0.0, 180.0, float(yaw_step_deg)):
        a = math.radians(yaw)
        c = math.cos(a) * e1 + math.sin(a) * e2
        t = np.cross(up, c)
        band = (h >= top - depth - 1e-9) & (np.abs((P - com) @ t) <= gripper.finger_width_mm / 2)
        if band.sum() < 2:
            continue
        s = P[band] @ c
        smin, smax = float(s.min()) - cell / 2, float(s.max()) + cell / 2
        w = smax - smin
        ctr_s = (smin + smax) / 2
        centre = com + (ctr_s - com @ c) * c + ((top - depth / 2) - com @ up) * up
        tol = max(cell, 1e-9)
        patch = int(min(np.sum(s <= s.min() + tol), np.sum(s >= s.max() - tol)))
        ck: Dict[str, object] = {}
        open_w = w + 2 * float(open_clearance)
        ck["width_ok"] = bool(gripper.width_min_mm <= w and open_w <= gripper.stroke_mm)
        ck["width"] = "object {:.1f} mm, opening {:.1f} mm, stroke {:.0f} mm".format(w, open_w, gripper.stroke_mm)
        ck["force_ok"] = bool(gripper.force_min_n <= float(force_n) <= gripper.force_max_n)
        if m is None:
            ck["payload_ok"] = False
            ck["payload"] = "mass unknown (no density): give the material or the density to lithocam.offcut"
        else:
            lim = gripper.payload_form_fit_kg if form_fit else gripper.payload_force_fit_kg
            tot = float(m) + (float(gripper_mass_kg) if gripper_mass_kg is not None else 0.0)
            ck["payload_ok"] = bool(float(m) <= lim and tot <= robot_payload_kg)
            ck["payload"] = "piece {:.2f} kg vs {} {:.0f} kg; robot {:.2f} kg of {:.1f} kg{}".format(
                float(m), "form-fit" if form_fit else "force-fit", lim, tot, robot_payload_kg,
                "" if gripper_mass_kg is not None else " (gripper mass not given: piece only)")
            if friction is not None:
                need = float(m) * G / (2 * float(friction))
                ck["friction_ok"] = bool(float(force_n) >= need)
                ck["friction"] = "needs {:.0f} N per jaw pair at mu {:g}".format(need, float(friction))
            else:
                ck["friction"] = "not checked: no friction coefficient given (none sourced for pads on sawn stone)"
        if O is not None:
            ho, so, to = O @ up, O @ c, (O - com) @ t
            lat = np.abs(to) <= gripper.finger_width_mm / 2
            vert = (ho >= top - depth) & (ho <= top + float(approach_mm))
            ft = gripper.finger_thickness_mm
            left = (so >= ctr_s - open_w / 2 - ft) & (so <= ctr_s - w / 2)
            right = (so <= ctr_s + open_w / 2 + ft) & (so >= ctr_s + w / 2)
            hit = int(np.sum(lat & vert & (left | right)))
            ck["clear_ok"] = hit == 0
            ck["clear"] = "{} samples of other material in the finger paths".format(hit)
        off = float(np.linalg.norm(((com - centre) @ c) * c + ((com - centre) @ t) * t))
        out.append(Grasp(int(getattr(piece, "id", 0)), float(yaw), centre, w, open_w, (top - depth, top), patch, off,
                         None if m is None else float(m), ck, bot, up))
    return sorted(out, key=lambda g: (not g.ok, -g.patch, g.com_offset_mm, g.width_mm))


# ---------------------------------------------------------------- poses and program
@dataclass
class Waypoint:
    name: str
    T: np.ndarray                    # TCP pose, robot base frame, metres
    motion: str                      # movej | movel
    q: Optional[np.ndarray] = None
    ok: bool = True


@dataclass
class RemovalPlan:
    grasp: Grasp
    waypoints: List[Waypoint]
    events: List[Tuple[int, str, float, float]]      # (after waypoint index, "close" | "open", width mm, force N)
    messages: List[str] = field(default_factory=list)


def tcp_transform(tcp_mm: float, tcp_yaw_deg: float = 0.0) -> np.ndarray:
    """TCP in the tool0 frame: tcp_mm along z, turned tcp_yaw_deg about z (metres)."""
    a = math.radians(float(tcp_yaw_deg))
    T = np.eye(4)
    T[:3, :3] = [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]
    T[2, 3] = float(tcp_mm) / 1000.0
    return T


def _pose(work: np.ndarray, p_mm, yaw_rad: float, frame: np.ndarray) -> np.ndarray:
    """TCP pose (m, robot base): tool z down along gravity of the work frame, tool y along the closing direction."""
    Fw = np.asarray(frame, float)
    pw = Fw[:3, :3] @ np.asarray(p_mm, float) + Fw[:3, 3]           # grid -> work frame (mm)
    T = np.eye(4)
    s = -(yaw_rad + math.pi / 2)
    R0 = np.diag([1.0, -1.0, -1.0])
    Rz = np.array([[math.cos(s), -math.sin(s), 0], [math.sin(s), math.cos(s), 0], [0, 0, 1]])
    T[:3, :3] = work[:3, :3] @ Fw[:3, :3] @ R0 @ Rz
    T[:3, 3] = work[:3, :3] @ (pw / 1000.0) + work[:3, 3]
    return T


def plan_removal(grasp: Grasp, place_mm: Sequence[float], work: np.ndarray, robot=None, q0=None,
                 frame: Optional[np.ndarray] = None, approach_mm: float = 100.0, retreat_mm: float = 150.0,
                 force_n: float = 40.0, place_yaw_deg: Optional[float] = None) -> RemovalPlan:
    """Waypoints of one pick and place: above the grasp (approach_mm), the grasp, lifted (retreat_mm), above the
    place point, the place point (the piece's band centre lands at place_mm + the band height above its bottom), and
    lifted again. place_mm: grid-frame mm of the piece's lowest point at the place (e.g. on a pallet). work: work frame
    (4x4, m, robot base). With a robot (lithocam.studio.kinematics.Robot with its TCP offset set) every pose gets joint
    values from the previous ones."""
    F = np.eye(4) if frame is None else np.asarray(frame, float)
    up = np.asarray(grasp.up, float)
    if abs(up[2] - 1.0) > 1e-6:
        raise ValueError("plan_removal needs gravity along -z of the grid frame (a tilted setup: give the frame)")
    yaw = math.radians(grasp.yaw_deg)
    pyaw = yaw if place_yaw_deg is None else math.radians(place_yaw_deg)
    c = grasp.centre
    place_c = np.asarray(place_mm, float) + up * (float(c @ up) - grasp.bottom_mm)   # centre over the place point
    wps = [Waypoint("approach", _pose(work, c + up * approach_mm, yaw, F), "movej"),
           Waypoint("grasp", _pose(work, c, yaw, F), "movel"),
           Waypoint("retreat", _pose(work, c + up * retreat_mm, yaw, F), "movel"),
           Waypoint("place_above", _pose(work, place_c + up * retreat_mm, pyaw, F), "movej"),
           Waypoint("place", _pose(work, place_c, pyaw, F), "movel"),
           Waypoint("leave", _pose(work, place_c + up * approach_mm, pyaw, F), "movel")]
    events = [(1, "close", grasp.width_mm, float(force_n)), (4, "open", grasp.open_mm, float(force_n))]
    msgs = []
    if robot is not None:
        from .studio.program import solve_start
        q = np.asarray(q0 if q0 is not None else np.zeros(robot.dof), float)
        for w in wps:
            qq, ok = solve_start(robot, w.T, q) if w.motion == "movej" else robot.solve_pose(w.T, q)
            if w.motion == "movel" and not ok:
                qq, ok = solve_start(robot, w.T, q)
            w.q, w.ok = np.asarray(qq, float), bool(ok)
            if not ok:
                msgs.append("waypoint {} is not reachable".format(w.name))
            q = w.q
    return RemovalPlan(grasp, wps, events, msgs)


def records(plans: Sequence[RemovalPlan], tcp: np.ndarray, gripper_mass_kg: Optional[float] = None,
            linear_mm_s: float = 100.0, joint_fraction: float = 0.2, name: str = "remove_pieces") -> List[post.Rec]:
    """lithocam.post records of the removal plans (joint targets must be solved: plan_removal with a robot)."""
    recs = [post.Rec("start", {"name": name}),
            post.Rec("comment", {"text": "SIMULATION ONLY (URSim): freed-piece removal with the RG6; hardware dormant"}),
            post.Rec("comment", {"text": "gripper commands are cell I/O placeholders; the URCap call is a comment"}),
            post.Rec("tool", {"id": "RG6", "tcp": np.asarray(tcp, float).tolist(), "mass": gripper_mass_kg or 0.0,
                                  "upright": False}),        # a gripper: not a milling tool (studio.upright)
            post.Rec("speed", {"linear": float(linear_mm_s), "joint": float(joint_fraction)})]
    for k, p in enumerate(plans):
        g = p.grasp
        recs.append(post.Rec("comment", {"text": "piece {}: grip {:.1f} mm at yaw {:.0f} deg, {}".format(
            g.piece, g.width_mm, g.yaw_deg, "mass {:.2f} kg".format(g.mass_kg) if g.mass_kg is not None else
            "mass unknown")}))
        recs.append(post.Rec("gripper", {"width": round(g.open_mm, 1), "force": p.events[0][3]}))
        for i, w in enumerate(p.waypoints):
            if w.q is None:
                raise ValueError("waypoint {} has no joint values: plan with a robot".format(w.name))
            d = {"q": w.q.tolist()}
            if w.motion == "movel":
                d["pose"] = w.T.tolist()
            recs.append(post.Rec(w.motion, d))
            for after, kind, width, force in p.events:
                if after == i:
                    recs.append(post.Rec("gripper", {"width": round(width, 1), "force": force}))
                    if kind == "close" and g.mass_kg is not None:
                        recs.append(post.Rec("comment", {"text": "payload now {:.2f} kg + gripper: set_payload in "
                                                                 "the cell program".format(g.mass_kg)}))
    recs.append(post.Rec("end"))
    return recs


GRIPPER_CALL = ("  # PLACEHOLDER cell I/O: RG6 to {width} mm at {force} N (no gripper output in the cell I/O)\n"
                "  # OnRobot URCap: rg_grip({width}, {force}, tool_index=0, blocking=True, depth_comp=False, "
                "popupmsg=False)")


def urscript(recs: Sequence[post.Rec], base_frame: Optional[np.ndarray] = None) -> str:
    """URScript text (lithocam.post) with the gripper records as placeholders and URCap comments."""
    opt = {"gripper_call": GRIPPER_CALL}
    if base_frame is not None:
        opt["base_frame"] = base_frame
    return post.write(list(recs), "urscript", **opt)


def _quat_xyzw(R: np.ndarray) -> List[float]:
    w, x, y, z = post.quat(np.asarray(R, float))
    return [float(x), float(y), float(z), float(w)]


def moveit_yaml(plans: Sequence[RemovalPlan], tcp: np.ndarray, base_link: str = "base_link",
                group: str = "ur_manipulator", tip_link: str = "tool0") -> str:
    """ROS 2 / MoveIt 2 export of the poses (YAML text, no ROS package needed): per waypoint the TCP pose and the
    tool0 pose in base_link (position m, orientation x y z w), the joint values when solved (UR joint names) and the
    gripper events. For a MoveGroup / Pilz (PTP for movej, LIN for movel) client; nothing is sent."""
    Tinv = np.linalg.inv(np.asarray(tcp, float))
    L = ["# lithocam freed-piece removal: SIMULATION ONLY (MoveIt 2 mock hardware / URSim). Hardware dormant.",
         "frame_id: {}".format(base_link), "group: {}".format(group), "tip_link: {}".format(tip_link),
         "joint_names: [{}]".format(", ".join(UR_JOINTS)), "pieces:"]
    for p in plans:
        g = p.grasp
        L += ["  - piece: {}".format(g.piece), "    grip_width_mm: {:.2f}".format(g.width_mm),
              "    open_width_mm: {:.2f}".format(g.open_mm),
              "    mass_kg: {}".format("null" if g.mass_kg is None else "{:.3f}".format(g.mass_kg)),
              "    waypoints:"]
        for w in p.waypoints:
            T0 = w.T @ Tinv
            L += ["      - name: {}".format(w.name), "        planner: {}".format("PTP" if w.motion == "movej" else
                                                                                   "LIN"),
                  "        tcp: {{position: [{:.6f}, {:.6f}, {:.6f}], orientation: [{:.6f}, {:.6f}, {:.6f}, {:.6f}]}}"
                  .format(*w.T[:3, 3], *_quat_xyzw(w.T[:3, :3])),
                  "        {}: {{position: [{:.6f}, {:.6f}, {:.6f}], orientation: [{:.6f}, {:.6f}, {:.6f}, {:.6f}]}}"
                  .format(tip_link, *T0[:3, 3], *_quat_xyzw(T0[:3, :3]))]
            if w.q is not None:
                L.append("        joints: [{}]".format(", ".join("{:.6f}".format(v) for v in w.q)))
        L.append("    gripper_events:")
        for after, kind, width, force in p.events:
            L.append("      - {{after: {}, action: {}, width_mm: {:.2f}, force_n: {:.1f}}}".format(
                p.waypoints[after].name, kind, width, force))
    return "\n".join(L) + "\n"
