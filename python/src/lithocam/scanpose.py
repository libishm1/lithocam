# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Scan poses for comparing a cut part with its design: a sensor on the robot looks at the part from rings of
viewpoints, every pose reach- and collision-checked.

Viewpoints (`ring_viewpoints`): on rings at given elevations around the part's bounding sphere, at the sensor's
standoff from the sphere, `per_ring` per ring; the optical axis (sensor +z) points at the part centre and the
sensor x axis lies horizontal. This is the fixed "view sphere" layout of the view-planning literature (Scott, Roth
and Rivest 2003, doi:10.1145/641865.641868); it is not a next-best-view planner.

Checks (`plan_scan`): the robot carries the sensor at `sensor_tcp` (sensor frame in tool0). Each viewpoint is
solved with the studio's damped least-squares IK (studio.kinematics.Robot.solve_pose) from the previous joints and
a few seeds, trying rolls about the optical axis (a scanner's roll is free); joint limits are kept. A collision
backend (studio.planner, Tesseract) checks the solution when given; without one the robot's link frames, sampled
along the chain, must stay outside the part box grown by `clearance` and above the floor plane. Viewpoints are
visited ring by ring, alternating direction, so consecutive poses are neighbours.

With the cell's wrist limits (`wrist`, a studio.wrist_poses.WristChoice: the cable allowance in use) every IK branch
and every whole turn of the wrist axes of a view is a candidate, only those inside the limits count, the one with
the least travel from the view before is taken, and the joint move into it must stay inside them too. A view with
solutions inside the joint limits and none inside the wrist limits has the status "cable" and its reason in `why`.

`coverage` estimates which design points the poses see: inside the field-of-view cone, within range, facing the
sensor within `max_incidence_deg`. It does not test self-occlusion, so it is an upper bound.

Units: metres, robot base frame.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """4x4 sensor pose at eye with +z towards target and +x horizontal (perpendicular to up)."""
    eye, target, up = (np.asarray(v, float).reshape(3) for v in (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-9:                      # looking straight along up: any horizontal x
        x = np.cross((1.0, 0.0, 0.0), z)
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(z, x), z, eye
    return T


def bounding_sphere(points) -> tuple:
    """Centre (bounding-box centre) and radius of a point set."""
    P = np.asarray(points, float).reshape(-1, 3)
    c = (P.min(axis=0) + P.max(axis=0)) / 2
    return c, float(np.max(np.linalg.norm(P - c, axis=1)))


def ring_viewpoints(center, radius: float, standoff: float, elevations_deg: Sequence[float] = (20.0, 50.0),
                    per_ring: int = 8, azimuth0_deg: float = 0.0, azimuth_span_deg: float = 360.0
                    ) -> List[np.ndarray]:
    """Sensor poses on rings around a sphere (centre, radius), at `standoff` from its surface, looking at the
    centre. azimuth_span_deg < 360 keeps the ring to a sector (e.g. the side facing the robot), ends included."""
    if per_ring < 1 or standoff <= 0 or radius < 0:
        raise ValueError("per_ring >= 1, standoff > 0 and radius >= 0 are required")
    c = np.asarray(center, float).reshape(3)
    out = []
    full = abs(azimuth_span_deg - 360.0) < 1e-9
    for k, el in enumerate(elevations_deg):
        n = per_ring
        if full:
            az = azimuth0_deg + np.arange(n) * 360.0 / n
        else:
            az = azimuth0_deg + (np.linspace(0, azimuth_span_deg, n) if n > 1 else np.array([azimuth_span_deg / 2]))
        if k % 2:
            az = az[::-1]                               # serpentine: the next ring starts where this one ended
        e = math.radians(el)
        for a in np.radians(az):
            d = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
            out.append(look_at(c + d * (radius + standoff), c))
    return out


def _rot_z(a: float) -> np.ndarray:
    T = np.eye(4)
    T[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    return T


@dataclass
class ScanPlan:
    viewpoints: List[np.ndarray]                    # wanted sensor poses, in visiting order
    poses: List[Optional[np.ndarray]]               # sensor pose reached (roll chosen), None if not reached
    joints: List[Optional[np.ndarray]]
    status: List[str]                               # "ok", "unreachable", "collision" or "cable"
    rolls_deg: List[Optional[float]] = field(default_factory=list)
    why: List[Optional[tuple]] = field(default_factory=list)   # per "cable" view: (text, value, limit), else None

    @property
    def reached(self) -> int:
        return sum(s == "ok" for s in self.status)

    def path(self) -> List[np.ndarray]:
        return [q for q, s in zip(self.joints, self.status) if s == "ok"]

    def summary(self) -> Dict[str, object]:
        return {"viewpoints": len(self.viewpoints), "reached": self.reached,
                "unreachable": self.status.count("unreachable"), "collision": self.status.count("collision"),
                "cable": self.status.count("cable")}


def _link_points(robot, q, samples: int = 4) -> np.ndarray:
    """Points along the arm: the origins of the moving links and points between consecutive ones."""
    tf = robot.link_transforms(q)
    chain = [robot.active[0].parent] + [j.child for j in robot.active] + [robot.tcp_link]
    P = [tf[n][:3, 3] for n in chain if n in tf]
    P.append((tf[robot.tcp_link] @ robot.tcp_offset)[:3, 3])
    out = []
    for a, b in zip(P[:-1], P[1:]):
        for t in np.linspace(0, 1, samples, endpoint=False):
            out.append(a + (b - a) * t)
    out.append(P[-1])
    return np.asarray(out)


def simple_collision(robot, q, part_box=None, clearance: float = 0.05, floor_z: Optional[float] = None,
                     skip_links: int = 2) -> bool:
    """Arm points (after the first `skip_links` link origins, which sit on the base) inside the part box grown by
    clearance, or below the floor. part_box: (min xyz, max xyz) in metres."""
    P = _link_points(robot, q)[skip_links * 4:]
    if floor_z is not None and np.any(P[:, 2] < floor_z):
        return True
    if part_box is not None:
        lo, hi = (np.asarray(v, float) for v in part_box)
        inside = np.all((P > lo - clearance) & (P < hi + clearance), axis=1)
        if np.any(inside):
            return True
    return False


def plan_scan(robot, viewpoints: Sequence[np.ndarray], sensor_tcp=None, seed: Optional[Sequence[float]] = None,
              seeds: Sequence[Sequence[float]] = (), rolls_deg: Sequence[float] = (0, 30, -30, 60, -60, 90, -90, 180),
              backend=None, part_box=None, clearance: float = 0.05, floor_z: Optional[float] = 0.0,
              wrist=None) -> ScanPlan:
    """Joints for each viewpoint (see the module text). robot: studio.kinematics.Robot (not modified);
    sensor_tcp: sensor frame in tool0 (4x4, metres; default identity). wrist: the cell's wrist limits
    (studio.wrist_poses.WristChoice) the joints and the moves between the views must keep, None = the joint limits."""
    r = copy.copy(robot)
    r.tcp_offset = np.eye(4) if sensor_tcp is None else np.asarray(sensor_tcp, float)
    prev = None if seed is None else np.asarray(seed, float)
    extra = [np.asarray(s, float) for s in seeds]
    poses, joints, status, rolls, whys = [], [], [], [], []
    for V in viewpoints:
        found, hit_any, refused = None, False, []
        starts = ([prev] if prev is not None else []) + extra
        if not starts:
            starts = [np.zeros(r.dof)]
        for roll in rolls_deg:
            W = np.asarray(V, float) @ _rot_z(math.radians(roll))
            if wrist is not None:
                # every branch and wrist turn inside the limits, the least travel first; the move in stays inside
                C, R = wrist.candidates(r, W, starts[0])
                if len(R) and not len(C):
                    refused.append(R)
                C = C[np.argsort(wrist.cost(starts[0], C)[0], kind="stable")] if len(C) else C
                if prev is not None and len(C) and not wrist.outside(prev)[0]:
                    keep = wrist.moves_inside(prev[None], C)[0]              # every move in one call
                    if not keep.any():
                        refused.append(None)
                    C = C[keep]
                tries = [(c, True) for c in C]
            else:
                tries = [r.solve_pose(W, s, tol_pos=1e-5, tol_rot=1e-4, iterations=300) for s in starts]
            for q, ok in tries:
                if not ok or np.any(q < r.lower - 1e-9) or np.any(q > r.upper + 1e-9):
                    continue
                if backend is not None and getattr(backend, "checks_collision", False):
                    bad = bool(backend.in_collision(q))
                else:
                    bad = simple_collision(r, q, part_box, clearance, floor_z)
                if bad:
                    hit_any = True
                    continue
                found = (q, W, roll)
                break
            if found:
                break
        if found:
            q, W, roll = found
            poses.append(W)
            joints.append(q)
            status.append("ok")
            rolls.append(float(roll))
            whys.append(None)
            prev = q
        else:
            poses.append(None)
            joints.append(None)
            status.append("collision" if hit_any else "cable" if refused else "unreachable")
            rolls.append(None)
            rows = [x for x in refused if x is not None]
            whys.append(None if hit_any or not refused else
                        wrist.why(np.vstack(rows)) if rows and r.dof == 6 else
                        ("no joint move into it stays inside the allowance", None, None))
    return ScanPlan(list(viewpoints), poses, joints, status, rolls, whys)


def coverage(points, normals, poses: Sequence[np.ndarray], fov_deg: float = 60.0, max_range: float = 1.0,
             max_incidence_deg: float = 70.0) -> np.ndarray:
    """Per point: True when some pose sees it (cone, range, incidence; no occlusion test: an upper bound)."""
    P = np.asarray(points, float).reshape(-1, 3)
    N = np.asarray(normals, float).reshape(-1, 3)
    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    seen = np.zeros(len(P), bool)
    cf, ci = math.cos(math.radians(fov_deg / 2)), math.cos(math.radians(max_incidence_deg))
    for T in poses:
        if T is None:
            continue
        o, z = T[:3, 3], T[:3, 2]
        d = P - o
        dist = np.linalg.norm(d, axis=1)
        u = d / np.maximum(dist[:, None], 1e-12)
        seen |= (u @ z >= cf) & (dist <= max_range) & (-(u * N).sum(axis=1) >= ci)
    return seen
