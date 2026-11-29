# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Time and cost of a program, and the comparison of routes (wire, disc, milling, printing, drawing, chisel) for one
part.

Input: the neutral record stream of an expanded program (lithocam.post.Rec; studio.program.expand or api.Session
.simulate(...).expansion.records). Every route the studio expands gives the same records, so one estimator covers
them all.

Time law (lithocam.timelaw, Lynch and Park 2017, Modern Robotics, section 9.2):
  * movej: the controller's trapezoid on the leading joint (UR movej semantics; timelaw.movej_time) at the joint
    speed and acceleration the program posts (Limits; the URScript writer's own values by default);
  * movel runs: consecutive linear moves at one speed form a run. Two bounds are given:
      blended (lower)    the run is one speed profile over its whole length at the linear acceleration, which slows
                         at corners to the corner speed (below) and runs at full speed where the path is straight;
      stop-and-go (upper) every move is its own trapezoid (no blending);
    every move also takes at least max |dq| / joint speed (the joint limit) and, when the table turns with it (E1),
    |de1| / E1 speed;
  * corner speed (Limits.corner_speed, on by default since 2026-11-14): a blend of radius r at a corner that turns
    the path by theta is taken as a circular arc tangent to both moves, of radius rho = r / tan(theta / 2) (rho = r
    at 90 deg); the speed on it is at most sqrt(a_lin rho) (centripetal acceleration), and, with corner_joint_accel,
    at most sqrt(amax_j l / |g2_j - g1_j|) per joint, where g = dq/ds of the moves either side and l = rho theta the
    arc length (the joint velocity turns from v g1 to v g2 over the arc). r = 0 is an exact stop. The radius is the
    record's own "r" (m, as the URScript writer posts it), else Limits.blend_mm (cut runs) or Limits.link_blend_mm
    (link runs), at most 40 % of the shorter move as post.blend_radii caps it. Before this, a run went through every
    corner at full speed, which no controller can do (Pilz comparison, outputs/2026-11-14/pilz_compare, R3). This is
    an estimate of the controller: URSim or the real controller shows the actual corner speed;
  * tool rotation (Limits.rot_speed): a linear move that turns the tool counts as the longer of its translation and
    the rotation as an arc of the equivalent radius v / rot_speed (timelaw.lin_time), so a turn at one point is not
    0 s;
  * dwell and timed pauses: their seconds.
Events: tool changes, table indexes (operator or PLC), operator stops and spindle starts are counted; each takes time
only when the caller gives its duration (Events); otherwise it is listed as untimed. Nothing is assumed: lithocam has
no sourced tool-change, index or stop time.

Cost: only from rates the caller gives (Rates): machine time per hour, operator time per hour, tool wear per metre of
cutting path per tool, power (kW) times energy price, fixed items. A line without its rate is not costed and the report
says so. No rate is built in.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

ROUTES = ("wire", "disc", "milling", "printing", "drawing", "chisel")

# the time laws: lithocam.timelaw only (its old in-file copy for trees without timelaw is gone, ruling D27)
from .timelaw import movej_time as _movej_time, rotation_angle as _rot_angle, trapezoid_time as _trap  # noqa: E402


@dataclass
class Limits:
    """Motion limits the program runs with. Defaults are the values lithocam's URScript writer posts when the
    program sets none (post._urscript: joint_accel 1.0 rad/s2, linear_accel 0.5 m/s2, joint_speed_max 1.0 rad/s, half
    of it for movej without a speed record, 100 mm/s linear). Set them to the controller's own values."""
    joint_speed_max: float = 1.0          # rad/s, the posted joint speed scale
    joint_accel: float = 1.0              # rad/s2
    linear_accel: float = 0.5             # m/s2
    movej_fraction: float = 0.5           # movej speed = fraction x joint_speed_max until a speed record sets it
    linear_speed: float = 100.0           # mm/s until a speed record sets it
    e1_speed_deg_s: Optional[float] = None   # table axis speed (E1); None = E1 motion not timed
    e1_accel_deg_s2: Optional[float] = None
    # corners (see the module docstring). blend_mm: the blend the post writes where a record carries no "r": the
    # UR10e posts 0.5 mm (studio.program.POST_OPTIONS); the KUKA and ABB cells post exact stops (0). link_blend_mm:
    # the blend at corners between two link moves in air (None = blend_mm); LINK_BLEND_EXAMPLE_MM is an example.
    corner_speed: bool = True
    blend_mm: float = 0.0
    link_blend_mm: Optional[float] = None
    corner_joint_accel: Optional[Sequence[float]] = None    # rad/s2 per joint (None = the Cartesian limit only)
    rot_speed: Optional[float] = None     # rad/s, the orientation speed limit of linear moves; None = not timed


# Blend radius (mm) for corners of links in air: an EXAMPLE, not a controller default. 20 mm equals ABB's predefined
# zonedata z20 (TCP zone 20 mm); the Pilz comparison used 20-30 mm (R3). Keep it below the clearance of the link: a
# 90 deg blend of radius r cuts the corner by 0.41 r.
LINK_BLEND_EXAMPLE_MM = 20.0


def corner_speed(theta: float, r_mm: float, a_lin: float, g1=None, g2=None, joint_accel=None) -> float:
    """Speed limit (mm/s) through a corner that turns the path by `theta` rad with a blend of radius r_mm, at the
    linear acceleration a_lin (mm/s2); with joint_accel (rad/s2 per joint) and the joint rates g1, g2 (rad/mm) of the
    moves either side, also the joint limit. inf on a straight joint (theta ~ 0); 0 at a corner without a blend."""
    if theta < 1e-6:
        return math.inf
    if r_mm <= 0:
        return 0.0
    rho = r_mm / math.tan(min(theta, math.pi - 1e-9) / 2.0)
    v = math.sqrt(a_lin * rho)
    if joint_accel is not None and g1 is not None and g2 is not None:
        dg = np.abs(np.asarray(g2, float) - np.asarray(g1, float))
        arc = rho * theta
        amax = np.broadcast_to(np.asarray(joint_accel, float), dg.shape)
        with np.errstate(divide="ignore"):
            vj = np.where(dg > 1e-15, np.sqrt(amax * arc / np.maximum(dg, 1e-300)), math.inf)
        v = min(v, float(vj.min()))
    return v


def profile_time(lengths: Sequence[float], caps: Sequence[float], v: float, a: float) -> float:
    """Time over consecutive segments (mm) from rest to rest at speed v and acceleration a, with the speed at the
    inner vertices at most caps (len(lengths) - 1 values): forward and backward passes, then accelerate, cruise and
    decelerate on each segment. Without caps it is the trapezoid over the summed length."""
    return float(profile_times(lengths, caps, v, a)[-1])


def profile_times(lengths: Sequence[float], caps: Sequence[float], v: float, a: float) -> np.ndarray:
    """Arrival time at every vertex (len(lengths) + 1 values, from 0) of `profile_time`'s law."""
    L = np.asarray(lengths, float)
    m = len(L)
    if m == 0 or L.sum() <= 0:
        return np.zeros(m + 1)
    out = np.zeros(m + 1)
    vv = np.empty(m + 1)
    vv[0] = vv[m] = 0.0
    vv[1:m] = np.minimum(v, np.asarray(caps, float)) if m > 1 else []
    for k in range(1, m + 1):
        vv[k] = min(vv[k], math.sqrt(vv[k - 1] ** 2 + 2 * a * L[k - 1]))
    for k in range(m - 1, -1, -1):
        vv[k] = min(vv[k], math.sqrt(vv[k + 1] ** 2 + 2 * a * L[k]))
    for k in range(m):
        v0, v1, Lk = vv[k], vv[k + 1], L[k]
        dt = 0.0
        if Lk > 0:
            vp = min(v, math.sqrt(max(0.0, (2 * a * Lk + v0 * v0 + v1 * v1) / 2)))
            cruise = Lk - (2 * vp * vp - v0 * v0 - v1 * v1) / (2 * a)
            dt = (vp - v0) / a + (vp - v1) / a + max(0.0, cruise) / vp
        out[k + 1] = out[k] + dt
    return out


def _rate_fast() -> bool:
    """SP3c's exact shortcuts of the rate check's timing law (linear_runs, _corner_caps); LITHOCAM_RATE_PRECHECK=0 off."""
    import os
    return os.environ.get("LITHOCAM_RATE_PRECHECK", "1").strip().lower() not in ("0", "off", "no", "false")


def _corner_caps(run, cut: bool, v: float, a: float, L: "Limits", Le, corners=None) -> List[float]:
    """Speed caps (mm/s) at the inner vertices of a linear run (entries as in `estimate`'s run list)."""
    dflt = L.blend_mm if (cut or L.link_blend_mm is None) else L.link_blend_mm
    caps = []
    # SP3c (LITHOCAM_RATE_PRECHECK=0 restores the old loop): each move's direction computed once (the same array),
    # and the joint rates g1, g2 only when corner_speed uses them (corner_joint_accel set)
    fast = _rate_fast()
    need_g = not fast or L.corner_joint_accel is not None
    dirs: Dict[int, np.ndarray] = {}

    def dirn(k, e):
        if not fast:
            return (e[4] - e[3]) / e[0]
        v_ = dirs.get(k)
        if v_ is None:
            v_ = dirs[k] = (e[4] - e[3]) / e[0]
        return v_
    for k, (e0, e1) in enumerate(zip(run, run[1:])):
        if e0[3] is None or e1[3] is None or e0[0] < 1e-9 or e1[0] < 1e-9:
            caps.append(math.inf)                          # no geometry, or a turn on the spot (timed by rho)
            continue
        d0, d1 = dirn(k, e0), dirn(k + 1, e1)
        theta = math.acos(max(-1.0, min(1.0, float(d0 @ d1))))
        rr = e0[8] if e0[8] is not None else min(dflt, 0.4 * min(e0[0], e1[0]))
        g1 = None if (e0[5] is None or not need_g) else (e0[6] - e0[5]) / max(Le[k], 1e-12)
        g2 = None if (e1[5] is None or not need_g) else (e1[6] - e1[5]) / max(Le[k + 1], 1e-12)
        c = corner_speed(theta, rr, a, g1, g2, L.corner_joint_accel)
        if corners is not None and c < v:
            corners["limited"] += 1
            corners["stops"] += c <= 0.0
            corners["min_mm_s"] = min(corners["min_mm_s"], c)
        caps.append(c)
    return caps


def _entry(d, p, q, R, fk=None, need_ang: bool = True):
    """(run entry, position mm, q, R) of a movel record after the motion state (p, q, R). need_ang=False: the tool
    rotation (entry[7]) and R are not computed (0.0 and None): linear_runs without a rotation speed limit multiplies
    the angle by 0, and the angle is always finite (acos of a clamped value), so its value cannot matter there."""
    pn = _pos(d)
    if pn is None and fk is not None:
        pn = np.asarray(fk(d["q"]), float)
    qn = np.asarray(d["q"], float)
    seg = float(np.linalg.norm(pn - p)) if (pn is not None and p is not None) else 0.0
    if not need_ang:
        return ((seg, 0.0, bool(d.get("cut")), p if (pn is not None and p is not None) else None, pn, q, qn, 0.0,
                 float(d["r"]) * 1000.0 if d.get("r") is not None else None), (pn if pn is not None else p), qn, None)
    Rn = np.asarray(d["pose"], float).reshape(4, 4)[:3, :3] if d.get("pose") is not None else None
    ang = _rot_angle(R, Rn) if (R is not None and Rn is not None) else 0.0
    e = (seg, 0.0, bool(d.get("cut")), p if (pn is not None and p is not None) else None, pn, q, qn, ang,
         float(d["r"]) * 1000.0 if d.get("r") is not None else None)
    return e, (pn if pn is not None else p), qn, (Rn if Rn is not None else R)


def linear_runs(recs, limits: Optional["Limits"] = None, fk=None):
    """The linear runs of a record stream under the blended law: [(record indices, times s, speed mm/s)].
    indices[0] is the motion record the run starts from (a movej or the last move of the run before), then the run's
    movel records; times are the arrival times from the run start (0). Runs split where `estimate` splits them
    (speed, cut flag, any non-movel record). The joint and E1 lower bounds of `estimate` are not applied here."""
    L = limits or Limits()
    a = L.linear_accel * 1000.0
    vl = float(L.linear_speed)
    out = []
    p = q = R = None
    # the tool rotation of a move counts only with a rotation speed limit (rho > 0 below); SP3c skips it otherwise
    # (LITHOCAM_RATE_PRECHECK=0 computes it as before)
    need_ang = bool(L.rot_speed) or not _rate_fast()
    last = None                                  # index of the last motion record with joints
    cur: List[int] = []
    run: List[tuple] = []
    run_v, start = vl, None

    def close():
        nonlocal cur, run
        if run and start is not None:
            rho = run_v / L.rot_speed if L.rot_speed else 0.0
            Le = [max(e[0], rho * e[7]) for e in run]
            caps = _corner_caps(run, run[0][2], run_v, a, L, Le) if L.corner_speed else [math.inf] * (len(run) - 1)
            out.append(([start] + cur, profile_times(Le, caps, run_v, a), run_v))
        cur, run = [], []

    for i, r in enumerate(recs):
        k, d = r.kind, r.data
        if k == "movel":
            v = float(d["v"]) if d.get("v") else vl
            if run and (abs(v - run_v) > 1e-9 or bool(d.get("cut")) != run[0][2]):
                close()
            if not run:
                start = last
            run_v = v
            e, p, q, R = _entry(d, p, q, R, fk, need_ang)
            run.append(e)
            cur.append(i)
            last = i
            continue
        close()
        if k == "movej":
            q = np.asarray(d["q"], float)
            p = _pos(d) if _pos(d) is not None else (np.asarray(fk(q), float) if fk is not None else None)
            R = np.asarray(d["pose"], float).reshape(4, 4)[:3, :3] if d.get("pose") is not None else None
            last = i
        elif k == "speed" and d.get("linear"):
            vl = float(d["linear"])
    close()
    return out


def assign_blends(recs, cut_blend_mm: float, link_blend_mm: float) -> list:
    """Records with a blend radius "r" (m, the URScript writer's unit) on each move that joins two moves: the link
    blend where both moves are links (not cutting), else the cut blend; at most 40 % of the shorter move (the rule
    of post.blend_radii); 0 next to non-motion records, at the first and last move and where a pose is missing.
    Records that carry "r" keep it. Returns new records (the input is not changed)."""
    from .post import Rec
    out = [Rec(r.kind, dict(r.data)) for r in recs]
    moves = [k for k, r in enumerate(out) if r.kind in ("movej", "movel")]
    for a, k, b in zip(moves, moves[1:], moves[2:]):
        d = out[k].data
        if d.get("r") is not None:
            continue
        if b - a != 2 or not all(out[i].data.get("pose") is not None for i in (a, k, b)):
            continue
        p = [np.asarray(out[i].data["pose"], float)[:3, 3] for i in (a, k, b)]
        seg = min(np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[2] - p[1])) * 1000.0
        link = out[k].kind == "movel" and out[b].kind == "movel" and not d.get("cut") and not out[b].data.get("cut")
        r = link_blend_mm if link else cut_blend_mm
        d["r"] = float(min(r, 0.4 * seg)) / 1000.0
    return out


@dataclass
class Events:
    """Durations of the events (s). None = counted but not timed."""
    tool_change_s: Optional[float] = None
    index_s: Optional[float] = None          # a table turn by the operator or a PLC
    stop_s: Optional[float] = None           # an operator stop (pause without seconds)
    spindle_start_s: Optional[float] = None
    setup_s: Optional[float] = None          # once per program


@dataclass
class Rates:
    """Cost rates given by the user. None or missing = not costed."""
    currency: str = ""
    machine_per_h: Optional[float] = None
    operator_per_h: Optional[float] = None
    tool_per_m: Dict[str, float] = field(default_factory=dict)     # tool id -> per metre of cutting path
    power_kw: Optional[float] = None
    energy_per_kwh: Optional[float] = None
    fixed: Dict[str, float] = field(default_factory=dict)          # e.g. {"blank": 120.0}


@dataclass
class Estimate:
    name: str
    seconds: float                     # blended motion + timed events
    seconds_stop_go: float             # stop-and-go motion + timed events
    motion: Dict[str, float]           # cut_s, link_s, joint_s, dwell_s (blended)
    lengths: Dict[str, float]          # cut_mm, link_mm
    cut_by_tool_mm: Dict[str, float]
    events: Dict[str, int]
    event_seconds: float
    untimed: List[str]
    cost: Dict[str, float] = field(default_factory=dict)
    not_costed: List[str] = field(default_factory=list)
    currency: str = ""
    corners: Dict[str, object] = field(default_factory=dict)   # limited (count), stops, min_mm_s (blended law)

    @property
    def total_cost(self) -> Optional[float]:
        return float(sum(self.cost.values())) if self.cost else None

    def to_dict(self) -> Dict[str, object]:
        d = {k: getattr(self, k) for k in ("name", "seconds", "seconds_stop_go", "motion", "lengths", "cut_by_tool_mm",
                                           "events", "event_seconds", "untimed", "cost", "not_costed", "currency",
                                           "corners")}
        d["total_cost"] = self.total_cost
        return d


def _pos(d) -> Optional[np.ndarray]:
    T = d.get("pose")
    if T is None:
        return None
    from .post import _pose_fast, _xyz
    if _pose_fast():                         # SP3c: the translation without the whole 4x4 array (same values)
        return _xyz(T) * 1000.0
    return np.asarray(T, float).reshape(4, 4)[:3, 3] * 1000.0


def estimate(recs, name: str = "", limits: Optional[Limits] = None, events: Optional[Events] = None,
             rates: Optional[Rates] = None, fk=None) -> Estimate:
    """Time (and cost) of a record stream. fk(q) -> TCP position mm, used for linear moves without a pose."""
    L = limits or Limits()
    E = events or Events()
    vj = L.joint_speed_max * L.movej_fraction
    vl = float(L.linear_speed)
    q = None
    p = None
    e1 = None
    tool = ""
    t = {"cut_s": 0.0, "link_s": 0.0, "joint_s": 0.0, "dwell_s": 0.0}
    t_sg = 0.0
    lengths = {"cut_mm": 0.0, "link_mm": 0.0}
    by_tool: Dict[str, float] = {}
    ev = {"tool_change": 0, "index": 0, "stop": 0, "spindle_start": 0, "process_switch": 0}
    # (length mm, min time s from joint / E1 limits, cut, start mm, end mm, q start, q end, tool turn rad, r mm)
    run: List[tuple] = []
    corners = {"limited": 0, "stops": 0, "min_mm_s": math.inf}
    R = None                           # tool orientation of the last move with a pose

    def flush():
        nonlocal run, t_sg
        if not run:
            return
        a = L.linear_accel * 1000.0
        v = run_v
        cut = run[0][2]
        rho = v / L.rot_speed if L.rot_speed else 0.0     # equivalent radius of the tool rotation, mm
        Le = [max(r[0], rho * r[7]) for r in run]
        if L.corner_speed and len(run) > 1:
            prof = profile_time(Le, _corner_caps(run, cut, v, a, L, Le, corners), v, a)
        else:
            total = sum(Le)
            prof = _trap(total, v, a) if total > 0 else 0.0
        blended = max(prof, sum(r[1] for r in run))
        # joint / E1 limits per move: a move never runs faster than its slowest axis allows
        blended = max(blended, sum(max(le / v if v > 0 else 0.0, r[1]) for le, r in zip(Le, run)))
        sg = sum(max(_trap(le, v, a) if le > 0 else 0.0, r[1]) for le, r in zip(Le, run))
        t["cut_s" if cut else "link_s"] += blended
        t_sg += sg
        run = []

    run_v = vl
    for r in recs:
        k, d = r.kind, r.data
        if k == "movel":
            v = float(d["v"]) if d.get("v") else vl
            cut = bool(d.get("cut"))
            if run and (abs(v - run_v) > 1e-9 or cut != run[0][2]):
                flush()
            run_v = v
            pn = _pos(d)
            if pn is None and fk is not None:
                pn = np.asarray(fk(d["q"]), float)
            qn = np.asarray(d["q"], float)
            seg = float(np.linalg.norm(pn - p)) if (pn is not None and p is not None) else 0.0
            tmin = float(np.max(np.abs(qn - q))) / L.joint_speed_max if q is not None else 0.0
            en = d.get("e1")
            if en is not None and e1 is not None and L.e1_speed_deg_s:
                de = abs(float(en) - e1)
                tmin = max(tmin, _trap(de, L.e1_speed_deg_s, L.e1_accel_deg_s2) if L.e1_accel_deg_s2
                           else de / L.e1_speed_deg_s)
            Rn = np.asarray(d["pose"], float).reshape(4, 4)[:3, :3] if d.get("pose") is not None else None
            ang = _rot_angle(R, Rn) if (R is not None and Rn is not None) else 0.0
            run.append((seg, tmin, cut, p if (pn is not None and p is not None) else None, pn, q, qn, ang,
                        float(d["r"]) * 1000.0 if d.get("r") is not None else None))
            lengths["cut_mm" if cut else "link_mm"] += seg
            if cut:
                by_tool[tool] = by_tool.get(tool, 0.0) + seg
            q, p = qn, pn if pn is not None else p
            R = Rn if Rn is not None else R
            e1 = float(en) if en is not None else e1
            continue
        flush()
        if k == "movej":
            qn = np.asarray(d["q"], float)
            v = L.joint_speed_max * float(d["vj"]) if d.get("vj") else vj
            dt = _movej_time(q, qn, v, L.joint_accel) if q is not None else 0.0
            en = d.get("e1")
            if en is not None and e1 is not None and L.e1_speed_deg_s:
                de = abs(float(en) - e1)
                dt = max(dt, _trap(de, L.e1_speed_deg_s, L.e1_accel_deg_s2) if L.e1_accel_deg_s2
                         else de / L.e1_speed_deg_s)
            t["joint_s"] += dt
            t_sg += dt
            q = qn
            p = _pos(d) if _pos(d) is not None else (np.asarray(fk(qn), float) if fk is not None else None)
            R = np.asarray(d["pose"], float).reshape(4, 4)[:3, :3] if d.get("pose") is not None else None
            e1 = float(en) if en is not None else e1
        elif k == "speed":
            if d.get("linear"):
                vl = float(d["linear"])
            if d.get("joint"):
                vj = L.joint_speed_max * float(d["joint"])
        elif k == "dwell":
            t["dwell_s"] += float(d.get("seconds", 0.0))
            t_sg += float(d.get("seconds", 0.0))
        elif k == "pause":
            s = float(d.get("seconds", -1))
            if s >= 0:
                t["dwell_s"] += s
                t_sg += s
            else:
                ev["stop"] += 1
        elif k == "tool_change":
            ev["tool_change"] += 1
            tool = str(d.get("id", tool))
        elif k == "tool":
            tool = str(d.get("id", tool))
        elif k == "table" and d.get("driven") != "e1":
            ev["index"] += 1
        elif k == "spindle" and d.get("on"):
            ev["spindle_start"] += 1
        elif k in ("wire", "extruder", "water", "air"):
            ev["process_switch"] += 1
    flush()
    timed = 0.0
    untimed = []
    for key, attr in (("tool_change", "tool_change_s"), ("index", "index_s"), ("stop", "stop_s"),
                      ("spindle_start", "spindle_start_s")):
        if ev[key]:
            val = getattr(E, attr)
            if val is None:
                untimed.append("{} x {} (no duration given)".format(ev[key], key.replace("_", " ")))
            else:
                timed += ev[key] * float(val)
    if E.setup_s is not None:
        timed += float(E.setup_s)
    motion = sum(t.values())
    est = Estimate(name, motion + timed, t_sg + timed, {k: round(v, 3) for k, v in t.items()},
                   {k: round(v, 3) for k, v in lengths.items()}, {k: round(v, 3) for k, v in by_tool.items()}, ev,
                   timed, untimed)
    est.corners = {"limited": corners["limited"], "stops": corners["stops"],
                   "min_mm_s": None if math.isinf(corners["min_mm_s"]) else round(corners["min_mm_s"], 3)}
    if rates is not None:
        cost_of(est, rates)
    return est


def cost_of(est: Estimate, rates: Rates) -> Estimate:
    """Cost lines from the user's rates (machine time on the blended total; operator time on the timed events)."""
    c: Dict[str, float] = {}
    miss: List[str] = []
    h = est.seconds / 3600.0
    if rates.machine_per_h is not None:
        c["machine"] = h * float(rates.machine_per_h)
    else:
        miss.append("machine time (no machine_per_h)")
    if rates.operator_per_h is not None:
        c["operator"] = est.event_seconds / 3600.0 * float(rates.operator_per_h)
        if est.untimed:
            miss.append("operator time of untimed events")
    else:
        miss.append("operator time (no operator_per_h)")
    for tid, mm in est.cut_by_tool_mm.items():
        if tid in rates.tool_per_m:
            c["tool " + (tid or "(none)")] = mm / 1000.0 * float(rates.tool_per_m[tid])
        elif mm > 0:
            miss.append("tool wear of {} (no rate per metre)".format(tid or "(no tool id)"))
    if rates.power_kw is not None and rates.energy_per_kwh is not None:
        c["energy"] = float(rates.power_kw) * h * float(rates.energy_per_kwh)
    else:
        miss.append("energy (needs power_kw and energy_per_kwh)")
    for k, v in rates.fixed.items():
        c[str(k)] = float(v)
    est.cost = {k: round(v, 4) for k, v in c.items()}
    est.not_costed = miss
    est.currency = rates.currency
    return est


def compare(routes: Dict[str, object], limits: Optional[Limits] = None, events: Optional[Events] = None,
            rates: Optional[Dict[str, Rates]] = None, fk=None) -> List[Estimate]:
    """Estimates of several routes, fastest first. routes: name -> record list (or an object with .records).
    rates: name -> Rates (each route has its own machine and tools)."""
    out = []
    for name, recs in routes.items():
        rr = getattr(recs, "records", recs)
        out.append(estimate(rr, name, limits, events, (rates or {}).get(name), fk))
    return sorted(out, key=lambda e: e.seconds)


def _fmt(s: float) -> str:
    s = float(s)
    return "{}:{:02d}:{:02d}".format(int(s // 3600), int(s % 3600 // 60), int(round(s % 60))) if s >= 60 else \
        "{:.1f} s".format(s)


def table_markdown(ests: Sequence[Estimate]) -> str:
    """A Markdown table of the routes: time (blended .. stop-and-go), cut and link length, events, cost."""
    rows = ["| route | time (blended .. stop-and-go) | cut m | link m | tool changes | indexes | stops | cost | "
            "untimed / not costed |", "|---|---|---|---|---|---|---|---|---|"]
    for e in ests:
        cost = "-" if e.total_cost is None else "{:.2f} {}".format(e.total_cost, e.currency).strip()
        rows.append("| {} | {} .. {} | {:.2f} | {:.2f} | {} | {} | {} | {} | {} |".format(
            e.name, _fmt(e.seconds), _fmt(e.seconds_stop_go), e.lengths["cut_mm"] / 1000, e.lengths["link_mm"] / 1000,
            e.events["tool_change"], e.events["index"], e.events["stop"], cost,
            "; ".join(e.untimed + e.not_costed) or "-"))
    return "\n".join(rows)
