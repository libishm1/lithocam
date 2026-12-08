# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Joint-rate check after planning: slow down where a joint limit binds, instead of refusing.

A planned joint path (samples q_k at times t_k, from the time law: the Cartesian trapezoid of a linear run, a joint
move, ...) is checked sample by sample against each joint's velocity and acceleration limit with the finite
differences a controller-side check uses:

    velocity of step k        v_k = (q_k - q_{k-1}) / dt_k
    acceleration at sample k  a_k = 2 (v_{k+1} - v_k) / (dt_k + dt_{k+1})

(the check of the Pilz industrial motion planner, MoveIt 2, BSD-3-Clause:
moveit_planners/pilz_industrial_motion_planner/src/trajectory_functions.cpp, verifySampleJointLimits, lines 141-200,
tag 2.5.9; reimplemented here without its code). Pilz refuses a motion that fails. lithocam stretches time instead,
only where a limit binds:

1. velocity: dt_k >= max_j |dq_jk| / vmax_j;
2. acceleration: at a sample over the limit, the cheapest of three local stretches is applied (the step before, the
   step after, or both by sqrt(ratio), which divides that sample's acceleration by the ratio exactly); sweeps
   forward and backward repeat until every sample is inside the limits. Slowing one side makes the slowed region
   ramp in and out instead of stepping;
3. durations only grow: the path (the joint samples) is unchanged, only the time law changes.

The report lists every slowed span (sample range, time before and after, the largest stretch = the speed divided by
it, the seconds added, and the binding joint and limit before the slowdown).

Joint limits: velocities from the cell URDF (`<limit velocity>`). URDF has no acceleration limit; none of the cell
URDFs carries one, and no manufacturer value is in the repository. `robot_limits` therefore needs the acceleration
from the caller, or takes the per-robot EXAMPLE value below, which is marked as an example in the result and in every
report. Replace it with the controller's value before relying on a slowdown.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

CELLS = Path(__file__).resolve().parents[3] / "cells"
if not CELLS.is_dir():                       # a wheel bundles cells/ inside the package
    CELLS = Path(__file__).resolve().parent / "cells"

# rad/s2 per joint. EXAMPLE values, not manufacturer data: 3.0 rad/s2 is the test assumption of the Pilz comparison
# (outputs/2026-11-14/pilz_compare/REPORT.txt, section 2). Set the controller's limits for real use.
EXAMPLE_JOINT_ACCEL: Dict[str, float] = {"ur10e": 3.0, "kr120": 3.0, "kr480_r3330_mt": 3.0, "kr500_r2830_mt": 3.0,
                                         "irb6700": 3.0, "ur20": 3.0, "ur30": 3.0}
EXAMPLE_NOTE = "example 3.0 rad/s2 (the Pilz comparison's test assumption; not a manufacturer value)"


@dataclass
class JointLimits:
    names: List[str]
    velocity: np.ndarray                 # rad/s
    acceleration: np.ndarray             # rad/s2
    velocity_source: str = ""
    acceleration_source: str = ""

    @property
    def example(self) -> bool:
        return self.acceleration_source.startswith("example")

    def scaled(self, v: float = 1.0, a: float = 1.0) -> "JointLimits":
        return JointLimits(list(self.names), self.velocity * v, self.acceleration * a,
                           "{} x {:g}".format(self.velocity_source, v) if v != 1 else self.velocity_source,
                           "{} x {:g}".format(self.acceleration_source, a) if a != 1 else self.acceleration_source)


def limits_from_urdf(path: Union[str, Path], acceleration=None, tcp_link: str = "tool0",
                     acceleration_source: str = "given") -> JointLimits:
    """Joint velocity limits of the moving joints from the root to `tcp_link`, and an `acceleration` attribute of
    <limit> when the URDF has one. `acceleration` (scalar or per joint) is required when the URDF has none."""
    root = ET.parse(str(path)).getroot()
    by_child = {}
    for j in root.findall("joint"):
        by_child[j.find("child").get("link")] = j
    chain, link = [], tcp_link
    while link in by_child:
        j = by_child[link]
        if j.get("type") != "fixed":
            chain.append(j)
        link = j.find("parent").get("link")
    chain.reverse()
    names, vel, acc = [], [], []
    for j in chain:
        lim = j.find("limit")
        if lim is None or lim.get("velocity") is None:
            raise ValueError("joint {} in {} has no velocity limit".format(j.get("name"), path))
        names.append(j.get("name"))
        vel.append(float(lim.get("velocity")))
        acc.append(float(lim.get("acceleration")) if lim.get("acceleration") is not None else float("nan"))
    acc = np.asarray(acc, float)
    src = "urdf"
    if np.isnan(acc).any():
        if acceleration is None:
            raise ValueError("{} has no joint acceleration limit: give `acceleration` (rad/s2) from the controller "
                             "(ratecheck.EXAMPLE_JOINT_ACCEL holds marked examples)".format(Path(path).name))
        acc = np.broadcast_to(np.asarray(acceleration, float), acc.shape).copy()
        src = acceleration_source
    return JointLimits(names, np.asarray(vel, float), acc, "urdf {}".format(Path(path).name), src)


def robot_limits(robot: str, acceleration=None, cells_dir=None) -> JointLimits:
    """Limits of a lithocam cell: URDF velocities; the acceleration given, else the robot's EXAMPLE value (marked)."""
    path = Path(cells_dir or CELLS) / "{}.urdf".format(robot)
    if acceleration is not None:
        return limits_from_urdf(path, acceleration, acceleration_source="given")
    if robot not in EXAMPLE_JOINT_ACCEL:
        return limits_from_urdf(path)                       # raises unless the URDF carries accelerations
    return limits_from_urdf(path, EXAMPLE_JOINT_ACCEL[robot], acceleration_source=EXAMPLE_NOTE)


# ---------------------------------------------------------------- the check
def rates(Q, t) -> Tuple[np.ndarray, np.ndarray]:
    """(velocity per step (n-1, dof), acceleration per sample (n, dof)); the end samples get 0 acceleration."""
    Q, t = np.asarray(Q, float), np.asarray(t, float)
    dt = np.diff(t)
    V = np.diff(Q, axis=0) / dt[:, None]
    A = np.zeros_like(Q)
    if len(Q) > 2:
        A[1:-1] = 2.0 * (V[1:] - V[:-1]) / (dt[:-1] + dt[1:])[:, None]
    return V, A


def ratios(Q, t, vmax, amax) -> Tuple[np.ndarray, np.ndarray]:
    """(|v| / vmax per step, |a| / amax per sample), each (rows, dof)."""
    V, A = rates(Q, t)
    return np.abs(V) / np.asarray(vmax, float), np.abs(A) / np.asarray(amax, float)


@dataclass
class Span:
    first: int                 # first slowed step (step k runs from sample k to k+1)
    last: int                  # last slowed step
    t0: float                  # start time before the slowdown
    t1: float                  # end time before
    t0_new: float              # start time after
    t1_new: float              # end time after
    stretch: float             # largest dt_new / dt_old in the span (the speed is divided by it)
    added_s: float             # seconds added by the span
    joint: str                 # binding joint before the slowdown
    limit: str                 # "velocity" or "acceleration"
    ratio: float               # its peak ratio to the limit before

    def text(self) -> str:
        return ("steps {}..{} (t {:.3f}..{:.3f} s -> {:.3f}..{:.3f} s): speed down to {:.0%} at most, +{:.3f} s; "
                "{} {} was {:.2f}x its limit").format(self.first, self.last, self.t0, self.t1, self.t0_new,
                                                      self.t1_new, 1.0 / self.stretch, self.added_s, self.joint,
                                                      self.limit, self.ratio)


@dataclass
class RateReport:
    t: np.ndarray                       # new sample times
    t_in: np.ndarray                    # times before
    peak_before: Tuple[float, float]    # (velocity ratio, acceleration ratio)
    peak_after: Tuple[float, float]
    spans: List[Span] = field(default_factory=list)
    converged: bool = True
    sweeps: int = 0
    limits_note: str = ""

    @property
    def added_s(self) -> float:
        return float(self.t[-1] - self.t_in[-1]) if len(self.t) else 0.0

    @property
    def ok_before(self) -> bool:
        return max(self.peak_before) <= 1.0 + 1e-9

    @property
    def ok_after(self) -> bool:
        return max(self.peak_after) <= 1.0 + 1e-6

    def summary(self) -> str:
        head = ("rate check: before {:.2f}x velocity, {:.2f}x acceleration of the limits; after {:.2f}x, {:.2f}x; "
                "{} slowed span{}, +{:.3f} s ({:.3f} -> {:.3f} s){}").format(
            self.peak_before[0], self.peak_before[1], self.peak_after[0], self.peak_after[1], len(self.spans),
            "" if len(self.spans) == 1 else "s", self.added_s, float(self.t_in[-1] - self.t_in[0]),
            float(self.t[-1] - self.t[0]), "" if self.converged else " (NOT CONVERGED)")
        if self.limits_note:
            head += "; acceleration limits: " + self.limits_note
        return "\n".join([head] + ["  " + s.text() for s in self.spans])


def _sweeps_core():
    """The C++ core when it has rate_sweeps and LITHOCAM_RATE_CXX is not 0, else None (the Python loop)."""
    import os
    if os.environ.get("LITHOCAM_RATE_CXX", "1").strip().lower() in ("0", "off", "no", "false"):
        return None
    try:
        from .studio.core import lc
    except ImportError:
        return None
    return lc if hasattr(lc, "rate_sweeps") else None


def _acc_ratio(dq0, dq1, d0, d1, amax) -> float:
    """Peak |a| / amax at the sample between steps (dq0, d0) and (dq1, d1)."""
    return float(np.max(np.abs(2.0 * (dq1 / d1 - dq0 / d0) / (d0 + d1)) / amax))


def _one_side(dq0, dq1, d0, d1, amax, left: bool) -> float:
    """Smallest stretch c of one step (the one before when `left`) that brings the sample inside the limits."""
    def ok(c):
        return _acc_ratio(dq0, dq1, d0 * c if left else d0, d1 if left else d1 * c, amax) <= 1.0
    lo, hi = 1.0, 1.05
    while not ok(hi):
        lo, hi = hi, hi * 1.5
        if hi > 1e9:
            return math.inf
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi


def slow_down(Q, t, vmax, amax=None, max_sweeps: int = 2000, names: Optional[Sequence[str]] = None,
              limits_note: str = "") -> RateReport:
    """Stretch the time law of the joint path Q (n, dof) at times t (n) where a joint exceeds its velocity or
    acceleration limit (see the module docstring). vmax: per joint, or a JointLimits (then amax comes from it).
    Steps of zero length and zero duration (repeated samples) are kept as they are."""
    if isinstance(vmax, JointLimits):
        lim = vmax
        vmax, amax, names = lim.velocity, lim.acceleration, names or lim.names
        limits_note = limits_note or lim.acceleration_source
    Q, t_in = np.asarray(Q, float), np.asarray(t, float)
    n, dof = Q.shape
    vmax = np.broadcast_to(np.asarray(vmax, float), (dof,))
    amax = np.broadcast_to(np.asarray(amax, float), (dof,))
    names = list(names) if names else ["joint {}".format(j + 1) for j in range(dof)]
    if n < 2:
        return RateReport(t_in.copy(), t_in.copy(), (0.0, 0.0), (0.0, 0.0), limits_note=limits_note)
    dq_all = np.diff(Q, axis=0)
    dt_all = np.diff(t_in)
    if np.any(dt_all < 0):
        raise ValueError("sample times must not decrease")
    still = (np.abs(dq_all).max(axis=1) < 1e-15) & (dt_all <= 0)      # repeated samples
    if np.any((dt_all <= 0) & ~still):
        raise ValueError("a step that moves a joint has zero duration")
    keep = np.flatnonzero(~still)                                      # steps that take part
    dq, d_old = dq_all[keep], dt_all[keep]
    m = len(keep)
    vr0 = np.abs(dq / d_old[:, None]) / vmax
    # before: velocity ratio per step, acceleration ratio per inner sample (between kept steps)
    ar0 = np.abs(2.0 * (dq[1:] / d_old[1:, None] - dq[:-1] / d_old[:-1, None]) /
                 (d_old[:-1] + d_old[1:])[:, None]) / amax if m > 1 else np.zeros((0, dof))
    peak_before = (float(vr0.max()) if m else 0.0, float(ar0.max()) if len(ar0) else 0.0)

    d = np.maximum(d_old, (np.abs(dq) / vmax).max(axis=1))             # 1. velocity
    sweeps, converged = 0, True
    lc = _sweeps_core()
    if lc is not None:            # 2. in C++ (the loop below, bit for bit; LITHOCAM_RATE_CXX=0 keeps the loop)
        d, sweeps, converged = lc.rate_sweeps(np.ascontiguousarray(dq, dtype=float),
                                              np.ascontiguousarray(d, dtype=float),
                                              np.ascontiguousarray(amax, dtype=float), int(max_sweeps))
        d = np.asarray(d)
        max_sweeps = 0                                                 # the Python loop below does not run
    for sweeps in range(1, max_sweeps + 1) if lc is None else ():      # 2. acceleration
        worst = 0.0
        for order in (range(1, m), range(m - 1, 0, -1)):
            for k in order:                                            # sample between steps k-1 and k
                r = _acc_ratio(dq[k - 1], dq[k], d[k - 1], d[k], amax)
                if r <= 1.0 + 1e-9:
                    continue
                worst = max(worst, r)
                c_both = math.sqrt(r) * (1 + 1e-9)
                cost = {"both": (c_both - 1) * (d[k - 1] + d[k])}
                cl = _one_side(dq[k - 1], dq[k], d[k - 1], d[k], amax, True)
                cr = _one_side(dq[k - 1], dq[k], d[k - 1], d[k], amax, False)
                cost["left"] = (cl - 1) * d[k - 1]
                cost["right"] = (cr - 1) * d[k]
                pick = min(cost, key=cost.get)
                if pick == "both":
                    d[k - 1] *= c_both
                    d[k] *= c_both
                elif pick == "left":
                    d[k - 1] *= cl
                else:
                    d[k] *= cr
        if worst <= 1.0 + 1e-9:
            break
    else:
        if lc is None:
            converged = False
    dt_new = dt_all.copy()
    dt_new[keep] = d
    t_new = t_in[0] + np.r_[0.0, np.cumsum(dt_new)]
    vr1 = np.abs(dq / d[:, None]) / vmax
    ar1 = np.abs(2.0 * (dq[1:] / d[1:, None] - dq[:-1] / d[:-1, None]) / (d[:-1] + d[1:])[:, None]) / amax \
        if m > 1 else np.zeros((0, dof))
    peak_after = (float(vr1.max()) if m else 0.0, float(ar1.max()) if len(ar1) else 0.0)
    # 3. spans of slowed steps (in the original step numbering)
    spans: List[Span] = []
    slowed = d > d_old * (1 + 1e-9)
    i = 0
    while i < m:
        if not slowed[i]:
            i += 1
            continue
        j = i
        while j + 1 < m and slowed[j + 1]:
            j += 1
        a, b = int(keep[i]), int(keep[j])
        # binding joint before: the largest ratio over the span's steps (velocity) and inner samples (acceleration)
        v_blk = vr0[i:j + 1]
        a_blk = ar0[max(i - 1, 0):j + 1] if len(ar0) else np.zeros((0, dof))
        vbest = float(v_blk.max())
        abest = float(a_blk.max()) if len(a_blk) else 0.0
        if vbest >= abest:
            jn, lim_kind, rr = int(np.unravel_index(np.argmax(v_blk), v_blk.shape)[1]), "velocity", vbest
        else:
            jn, lim_kind, rr = int(np.unravel_index(np.argmax(a_blk), a_blk.shape)[1]), "acceleration", abest
        spans.append(Span(a, b, float(t_in[a]), float(t_in[b + 1]), float(t_new[a]), float(t_new[b + 1]),
                          float(np.max(d[i:j + 1] / d_old[i:j + 1])), float(np.sum(d[i:j + 1] - d_old[i:j + 1])),
                          names[jn], lim_kind, rr))
        i = j + 1
    return RateReport(t_new, t_in.copy(), peak_before, peak_after, spans, converged, sweeps, limits_note)


CLEAR_MARGIN = 1e-6      # _clearly_within: every ratio at most 1 - CLEAR_MARGIN (rounding is ~1e-15 relative)


def _precheck_on() -> bool:
    import os
    return os.environ.get("LITHOCAM_RATE_PRECHECK", "1").strip().lower() not in ("0", "off", "no", "false")


def _clearly_within(Q, t, lim: JointLimits) -> bool:
    """True when slow_down(Q, t, lim) certainly returns no span, so check_records can skip it (SP3c): every step
    takes time (no repeated sample, no error case), every velocity ratio |dq| / (dt vmax) and every acceleration
    ratio of the inner samples is at most 1 - CLEAR_MARGIN. Then the velocity stretch leaves every duration as it is
    (max(d_old, |dq| / vmax) = d_old), the first acceleration sweep finds no ratio above 1 + 1e-9 and stops, and no
    step ends slower. The margin is far above any rounding difference between this formula and the sweep's, so the
    answer is exact; anything else (NaN, zero or missing limits, a ratio near 1) returns False and slow_down runs."""
    vmax = np.asarray(lim.velocity, float)
    amax = np.asarray(lim.acceleration, float) if lim.acceleration is not None else None
    if amax is None or vmax.shape != (Q.shape[1],) or amax.shape != (Q.shape[1],) or \
            not (np.all(vmax > 0) and np.all(amax > 0) and np.all(np.isfinite(vmax)) and np.all(np.isfinite(amax))):
        return False
    dq = np.diff(Q, axis=0)
    d = np.diff(t)
    if not np.all(d > 0) or not np.all(np.isfinite(dq)) or not np.all(np.isfinite(d)):
        return False
    lim1 = 1.0 - CLEAR_MARGIN
    if not np.all((np.abs(dq) / vmax).max(axis=1) <= d * lim1):
        return False
    if len(d) > 1:
        a = np.abs(2.0 * (dq[1:] / d[1:, None] - dq[:-1] / d[:-1, None]) / (d[:-1] + d[1:])[:, None]) / amax
        if not np.all(a <= lim1):
            return False
    return True


def check_records(recs, joint_limits: JointLimits, limits=None, fk=None):
    """The rate check on an expanded program's records (post.Rec): every linear run is timed by the estimator's
    blended law (estimate.linear_runs, with the corner speeds), checked against `joint_limits` and slowed where a
    limit binds. A slowed move gets the speed ("v", mm/s) of its slowed step: its length over its new duration, never
    above the run speed. Returns (new records, [(record index of the run start, RateReport)] for the runs that were
    slowed). The input records are not changed. Moves without joints ("q") or poses are left alone."""
    from . import estimate as EST
    from .post import Rec
    out = [Rec(r.kind, dict(r.data)) for r in recs]
    reports = []
    pre = _precheck_on()
    for idx, t, v in EST.linear_runs(recs, limits, fk):
        if any(recs[i].data.get("q") is None for i in idx) or len(idx) < 2:
            continue
        Q = np.array([recs[i].data["q"] for i in idx], float)
        if Q.shape[1] != len(joint_limits.velocity):
            continue
        tt = np.asarray(t, float).copy()
        same = np.r_[False, np.diff(tt) <= 0] & np.r_[False, np.abs(np.diff(Q, axis=0)).max(axis=1) > 1e-15]
        if same.any():                       # a joint move with no Cartesian length: give it the velocity bound
            continue
        if pre and _clearly_within(Q, tt, joint_limits):
            continue                         # slow_down would return no span (SP3c)
        rep = slow_down(Q, tt, joint_limits)
        if not rep.spans:
            continue
        reports.append((idx[0], rep))
        dt_old, dt_new = np.diff(tt), np.diff(rep.t)
        for k in range(len(dt_old)):
            if dt_new[k] <= dt_old[k] * (1 + 1e-9):
                continue
            d = out[idx[k + 1]].data
            p0, p1 = recs[idx[k]].data.get("pose"), d.get("pose")
            if p0 is not None and p1 is not None:
                L = float(np.linalg.norm(np.asarray(p1, float)[:3, 3] - np.asarray(p0, float)[:3, 3])) * 1000.0
                vk = L / dt_new[k] if L > 1e-9 else v * dt_old[k] / dt_new[k]
            else:
                vk = v * dt_old[k] / dt_new[k]
            d["v"] = float(min(v, vk))
    return out, reports
