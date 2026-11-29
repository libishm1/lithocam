# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported from RG6-URCAP-GH (same author), relicensed under Apache-2.0 by the author.
"""Joint-space time laws: trapezoidal velocity and quintic time scaling, with closed-form durations.

**Trapezoid** (one joint, rest to rest, velocity limit v, acceleration limit a, distance D): accelerate at a,
cruise at v, decelerate at a. When D >= v^2 / a the duration is T = D / v + v / a; otherwise the peak speed is
sqrt(a D) (a triangle) and T = 2 sqrt(D / a). **Synchronised** (several joints, `trapezoid_sync`): all joints run
on one normalised trapezoid s(t) from 0 to 1, q_i(t) = q0_i + D_i s(t), so they accelerate, cruise and decelerate
together and the joint path is the straight line from q0 to q1, as a controller's joint move is. Each joint keeps its
own limits: s' <= v_n = min_i v_i / |D_i| and s'' <= a_n = min_i a_i / |D_i|, and T = 1 / v_n + v_n / a_n (or
2 / sqrt(a_n) for a triangle). The phase synchronisation follows the Pilz industrial motion planner's PTP (MoveIt 2,
BSD-3-Clause; moveit_planners/pilz_industrial_motion_planner/src/trajectory_generator_ptp.cpp lines 152-181 and
velocity_profile_atrap.cpp setProfileAllDurations lines 152-205, tag 2.5.9), reimplemented without its code; unlike
Pilz, the strictest joint limit is not applied to every joint. T can exceed the slowest joint's own trapezoid time
when one joint binds the velocity and another the acceleration: that is the price of the straight line. (Until
2026-11-14 each joint was stretched to the slowest joint's time by v k, a k^2: same end time, but the joints changed
phase at different times and the path left the straight line by up to 3.2 deg.)

**Linear move** (`lin_time`): one trapezoid on the longer of the translation and the tool rotation measured as an
arc of the equivalent radius rho = v / v_rot, so neither the tool speed nor the orientation speed limit is exceeded
(the equivalent-radius rule of KDL Path_Line, as Pilz's LIN uses it: trajectory_generator_lin.cpp lines 173-187).

**UR movej** (`movej_time`): the controller's a and v in movej apply to the leading joint, the one with the
largest displacement (URScript manual), so the time is the trapezoid of that joint.

**Quintic** (rest to rest, zero velocity and acceleration at both ends): s(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5
on tau = t / T. Its peaks are max s' = 15/8 at tau = 1/2 and max |s''| = 10 / sqrt(3) at tau = 1/2 -+ sqrt(3)/6,
so the shortest T inside the limits is max(15 D / (8 v), sqrt(10 D / (sqrt(3) a))) over the joints (Lynch and Park
2017, Modern Robotics, section 9.2; Biagiotti and Melchiorri 2009, doi:10.1007/978-3-540-85629-0).

Neither law limits jerk, and a controller blends between moves, so a time from here is an estimate.

Port note: the C# QuinticTimeScaling stored zero velocities at the waypoints and sampled them with a cubic Hermite,
which gives the cubic 3 tau^2 - 2 tau^3 between waypoints, not the quintic; `quintic` here evaluates the quintic.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

QUINTIC_VEL_PEAK = 15.0 / 8.0
QUINTIC_ACC_PEAK = 10.0 / math.sqrt(3.0)


def trapezoid_time(distance: float, v: float, a: float) -> float:
    """Duration of a rest-to-rest trapezoid (or triangle) over |distance|."""
    if v <= 0 or a <= 0:
        raise ValueError("v and a must be positive (got v={}, a={})".format(v, a))
    D = abs(float(distance))
    if D < 1e-15:
        return 0.0
    return D / v + v / a if D >= v * v / a else 2.0 * math.sqrt(D / a)


@dataclass
class Trapezoid:
    q0: float
    q1: float
    v: float          # peak speed reached (v, or sqrt(a D) for a triangle)
    a: float
    t_acc: float
    t_cruise: float

    @property
    def T(self) -> float:
        return 2 * self.t_acc + self.t_cruise

    def __call__(self, t) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(position, velocity, acceleration) at times t."""
        t = np.clip(np.asarray(t, dtype=float), 0.0, self.T)
        sg = 1.0 if self.q1 >= self.q0 else -1.0
        ta, tc, a, v = self.t_acc, self.t_cruise, self.a, self.v
        d_acc = 0.5 * a * ta * ta
        p = np.where(t < ta, 0.5 * a * t * t,
                     np.where(t < ta + tc, d_acc + v * (t - ta),
                              d_acc + v * tc + v * (t - ta - tc) - 0.5 * a * (t - ta - tc) ** 2))
        vel = np.where(t < ta, a * t, np.where(t < ta + tc, v, v - a * (t - ta - tc)))
        acc = np.where(t < ta, a, np.where(t < ta + tc, 0.0, -a))
        acc = np.where(t >= self.T, 0.0, acc)
        p = np.where(t >= self.T, abs(self.q1 - self.q0), p)
        return self.q0 + sg * p, sg * np.maximum(vel, 0.0), sg * acc


def trapezoid(q0: float, q1: float, v: float, a: float) -> Trapezoid:
    """Single joint, rest to rest, under v and a."""
    if v <= 0 or a <= 0:
        raise ValueError("v and a must be positive (got v={}, a={})".format(v, a))
    D = abs(q1 - q0)
    if D < 1e-15:
        return Trapezoid(q0, q1, 0.0, a, 0.0, 0.0)
    if D >= v * v / a:
        return Trapezoid(q0, q1, v, a, v / a, (D - v * v / a) / v)
    vp = math.sqrt(D * a)
    return Trapezoid(q0, q1, vp, a, vp / a, 0.0)


@dataclass
class SyncTrapezoid:
    joints: List[Trapezoid]

    @property
    def T(self) -> float:
        return max((j.T for j in self.joints), default=0.0)

    def __call__(self, t) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(n_t x dof) positions, velocities, accelerations."""
        out = [j(t) for j in self.joints]
        return tuple(np.stack([o[k] for o in out], axis=-1) for k in range(3))


def trapezoid_sync(q0: Sequence[float], q1: Sequence[float], v: Sequence[float], a: Sequence[float]
                   ) -> SyncTrapezoid:
    """Phase-synchronised joint move: every joint on one normalised trapezoid (the straight line in joint space),
    each joint within its own v and a (see the module docstring)."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    if q0.shape != q1.shape:
        raise ValueError("q0 and q1 must have the same length")
    v = np.broadcast_to(np.asarray(v, float), q0.shape)
    a = np.broadcast_to(np.asarray(a, float), q0.shape)
    if np.any(v <= 0) or np.any(a <= 0):
        raise ValueError("v and a must be positive")
    D = np.abs(q1 - q0)
    moving = D > 1e-15
    if not moving.any():
        return SyncTrapezoid([Trapezoid(x, y, 0.0, 0.0, 0.0, 0.0) for x, y in zip(q0, q1)])
    s = trapezoid(0.0, 1.0, float(np.min(v[moving] / D[moving])), float(np.min(a[moving] / D[moving])))
    return SyncTrapezoid([Trapezoid(x, y, s.v * d, s.a * d, s.t_acc, s.t_cruise)
                          for x, y, d in zip(q0, q1, D)])


def lin_time(distance: float, angle: float, v: float, a: float, v_rot: Optional[float] = None,
             a_rot: Optional[float] = None) -> float:
    """Duration of a rest-to-rest linear move that translates `distance` (with tool speed v, acceleration a) and
    turns the tool by `angle` rad. v_rot (rad/s): the orientation speed limit; None = rotation not limited. a_rot:
    the rotational acceleration limit, default a * v_rot / v (the equivalent-radius rule: the rotation runs as an arc
    of radius v / v_rot at the tool's v and a). Both motions share one trapezoid shape, so they start and stop
    together and the slower sets the time."""
    T = trapezoid_time(distance, v, a) if abs(distance) > 1e-15 else 0.0
    if v_rot is not None and abs(angle) > 1e-15:
        ar = float(a_rot) if a_rot is not None else a * v_rot / v
        T = max(T, trapezoid_time(angle, v_rot, ar))
    return T


def rotation_angle(R0, R1) -> float:
    """Angle (rad) of the rotation from R0 to R1 (3x3 or 4x4)."""
    R0, R1 = np.asarray(R0, float)[:3, :3], np.asarray(R1, float)[:3, :3]
    return float(math.acos(max(-1.0, min(1.0, (np.trace(R0.T @ R1) - 1.0) / 2.0))))


def movej_time(q0: Sequence[float], q1: Sequence[float], v: float, a: float) -> float:
    """A UR movej: a and v are the leading joint's (the largest displacement)."""
    return trapezoid_time(float(np.max(np.abs(np.asarray(q1, float) - np.asarray(q0, float)))), v, a)


def quintic_time(q0: Sequence[float], q1: Sequence[float], v: Sequence[float], a: Sequence[float]) -> float:
    """Shortest quintic duration keeping every joint within its v and a."""
    D = np.abs(np.asarray(q1, float) - np.asarray(q0, float))
    v = np.broadcast_to(np.asarray(v, float), D.shape)
    a = np.broadcast_to(np.asarray(a, float), D.shape)
    if np.any(v <= 0) or np.any(a <= 0):
        raise ValueError("v and a must be positive")
    if not len(D) or float(D.max()) < 1e-15:
        return 0.0
    return float(np.max(np.maximum(QUINTIC_VEL_PEAK * D / v, np.sqrt(QUINTIC_ACC_PEAK * D / a))))


def quintic(q0: Sequence[float], q1: Sequence[float], T: float, t) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(positions, velocities, accelerations) of the quintic from q0 to q1 in time T, at times t (n_t x dof)."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    tau = np.clip(np.asarray(t, float) / T, 0.0, 1.0)[..., None] if T > 0 else np.ones(np.shape(t) + (1,))
    s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
    ds = (30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4) / (T if T > 0 else 1.0)
    dds = (60 * tau - 180 * tau ** 2 + 120 * tau ** 3) / ((T * T) if T > 0 else 1.0)
    D = q1 - q0
    return q0 + s * D, ds * D, dds * D


def path_times(path: Sequence[Sequence[float]], v: Sequence[float], a: Sequence[float], law: str = "trapezoid"
               ) -> np.ndarray:
    """Arrival time at each waypoint of a joint path, every segment rest to rest (stop at each waypoint)."""
    P = np.asarray(path, float)
    if P.ndim != 2 or len(P) == 0:
        raise ValueError("path must be a non-empty (n x dof) array")
    if law not in ("trapezoid", "quintic"):
        raise ValueError("law is 'trapezoid' or 'quintic' (got '{}')".format(law))
    seg = [trapezoid_sync(P[i - 1], P[i], v, a).T if law == "trapezoid" else quintic_time(P[i - 1], P[i], v, a)
           for i in range(1, len(P))]
    return np.concatenate([[0.0], np.cumsum(seg)])
