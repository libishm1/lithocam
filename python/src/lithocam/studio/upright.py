# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The tool-upright rule (owner decisions 2026-12-05, plans/PLAN_TOOL_UPRIGHT_LINKS_2026-12-05.md). No Qt.

Rule: the tool axis of a milling tool (the TCP z axis, shank to tip) never points above horizontal: its angle from
world straight down is at most 90 deg, at every instant of every move, cutting or not. It is a fixed rule, not a cell
setting. Disc saws and wire saws are out of scope (their links have their own guards).

World frame: the robot base frame of lithocam (z up). The turntable and a positioner carry the part, not the robot, so
they do not turn the tool axis in the world; the angle is the robot's own TCP z axis. A positioner that carried the
robot would have to enter here.

Proof between samples:
  joint move (movej, a movel posted as joints)  the joints move on a straight line; a revolute joint that turns by dq
      turns any direction by at most |dq|, so the tool axis turns by at most L = sum w_i |dq_i| over the move. Joints
      that cannot change the vertical part of the axis have w_i = 0: a first joint whose axis is world vertical, a
      last joint whose axis is the tool axis, prismatic joints. With the end angles t0, t1 the angle along the move is
      at most (t0 + t1 + L) / 2. A move not proven is halved (exact midpoint) up to HALVINGS times; a midpoint above
      the limit is a violation; a piece still not proven is refused (never assumed).
  linear move (movel with a pose)  the controller turns the orientation about one axis at a uniform rate (SLERP):
      the vertical part of the tool axis is A + B cos(s) + C sin(s), s in [0, phi]; its largest value is exact.

Replacement (linear_route): a joint move that breaks the rule is replaced by linear moves in the owner's fixed order:
retract along the tool axis by the approach distance, up to the safe height, turn the tool straight down, across at
the safe height, turn to the goal's orientation, down to the approach point, in along the tool axis. Where the two
safe points sit on different arm configurations, a joint move between them is kept only when it keeps the rule.

Tool-direction cones (studio.enclosure, owner plan 2026-12-05): the rule is the cone of half-angle 90 deg about world
straight down (RULE). A cell may add its own cone (axis in the world frame, half-angle) and a mirrored controller cone;
each can only narrow, since every cone in force is checked (their intersection). An owner may turn the rule off for an
upward-milling cell; the cell cone is then the only limit. Every check here takes the cones in force from the
context (limits_of(station), set by the expansion and the post gate); without one only RULE applies, exactly as before.
The bounds are the same for every cone: a joint that cannot change the angle to the cone's axis has weight 0 (a first
joint whose axis is parallel to it, a last joint whose axis is the tool axis), the single-axis turn and the linear move
are exact about any axis.
"""
from __future__ import annotations

import contextlib
import contextvars
import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

LIMIT_DEG = 90.0              # the rule: at most this far from world straight down (horizontal is allowed)
# numeric tolerance of the planned poses (the IK acceptance is 1e-6 rad; the posts round to 1e-3 deg): an angle within
# it of the limit is at the limit. It does not widen the rule.
TOL_DEG = 1e-3
HALVINGS = 10                 # a joint move is halved at most this many times (1024 pieces) before it is refused
ROUTE_STEP_MM = 5.0           # sample spacing of the replacement's linear legs (IK and collision samples)
ROUTE_STEP_DEG = 2.0
ROUTE_JUMP_DEG = 10.0         # a joint step above this between two route samples is a branch change: no route

# tool kinds the rule does not cover: wire and disc saws (their own guards), saws, tools that do not turn
EXCLUDED_KINDS = ("DiamondWire", "MultiWireSaw", "DiscSaw", "GangSaw", "ChainSaw", "BandSaw", "ChainMortiser",
                  "Waterjet", "Knife", "Chisel", "BushHammer", "Splitter", "FlameTorch")
FIELDS = ("safe_height_mm", "approach_mm")


def kind_name(tool) -> str:
    k = getattr(tool, "kind", None)
    return str(getattr(k, "name", None) or str(k).split(".")[-1])


def applies(tool) -> bool:
    """The rule covers this tool: a rotating cutter (mills, drills, core bits, profile and form tools, wheels)."""
    return tool is not None and kind_name(tool) not in EXCLUDED_KINDS


def _num(v) -> Optional[float]:
    """A number, or {"mm": number, "note": text} (an EXAMPLE value carries its note); None when not entered."""
    if isinstance(v, dict):
        v = v.get("mm")
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def fields(station, params: Optional[dict] = None) -> Dict[str, Optional[float]]:
    """safe_height_mm (work frame z of the safe plane, mm) and approach_mm (the linear approach and retract along the
    tool axis, mm): the step's own value, else the station's. No default: None = not entered."""
    out = {}
    for k in FIELDS:
        v = _num((params or {}).get(k)) if params else None
        out[k] = v if v is not None else _num(getattr(station, k, None))
    if out["approach_mm"] is not None and out["approach_mm"] < 0:
        out["approach_mm"] = None
    return out


# ------------------------------------------------------------------ the cones in force
@dataclass(frozen=True)
class Cone:
    """A tool-direction limit: the tool axis stays within limit_deg of `axis` (unit, world frame = robot base).
    name: how Problems names it ("the tool-upright rule", "cone 'Tool down'"); source: "global rule", "cell cone" or
    "mirrored controller"."""
    axis: Tuple[float, float, float]
    limit_deg: float
    name: str
    source: str

    @property
    def is_rule(self) -> bool:
        return self.source == "global rule"


RULE = Cone((0.0, 0.0, -1.0), LIMIT_DEG, "the tool-upright rule", "global rule")
_ACTIVE: "contextvars.ContextVar[tuple]" = contextvars.ContextVar("lithocam_tool_direction", default=(RULE,))


def active() -> tuple:
    """The cones in force: (RULE,) unless limits_of(station) set the station's."""
    return _ACTIVE.get()


@contextlib.contextmanager
def limits_of(station):
    """Within it every check of this module uses the station's cones (studio.enclosure.orientation_limits)."""
    from . import enclosure
    tok = _ACTIVE.set(tuple(enclosure.orientation_limits(station)["cones"]))
    try:
        yield
    finally:
        _ACTIVE.reset(tok)


@contextlib.contextmanager
def using(cones):
    """Within it every check of this module uses `cones` (tests, the post gate)."""
    tok = _ACTIVE.set(tuple(cones))
    try:
        yield
    finally:
        _ACTIVE.reset(tok)


def _ax(c: Cone):
    """None for the rule (the original expressions, bit for bit), else the cone's axis."""
    return None if c.is_rule else np.asarray(c.axis, float)


class NoCommonDirection(ValueError):
    """The cones in force have no direction in common (or none the search proves): nothing can be planned under them."""


# common_direction's search: SEARCH_N Fibonacci points on the sphere (covering radius COVER_DEG, measured in
# tests/test_enclosure_fix4.py), then a pattern search from the SEARCH_STARTS best of them on the least slack
SEARCH_N = 40000
SEARCH_STARTS = 16
COVER_DEG = 1.0
_FIB: Dict[int, np.ndarray] = {}
_COMMON: Dict[tuple, Tuple[Optional[Tuple[float, float, float]], str]] = {}


def fibonacci_sphere(n: int) -> np.ndarray:
    if n not in _FIB:
        k = np.arange(n) + 0.5
        z = 1.0 - 2.0 * k / n
        r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
        t = math.pi * (3.0 - math.sqrt(5.0)) * k
        _FIB[n] = np.column_stack([r * np.cos(t), r * np.sin(t), z])
    return _FIB[n]


def _slack(cones, D) -> np.ndarray:
    """rad, per unit direction (rows of D): the least margin to every cone's limit. >= 0: inside every cone. The rule
    is one of the cones (90 deg about down: its margin is the angle below horizontal, asin(-z)); _inside then holds
    z <= 0 exactly, no TOL_DEG slack upward. (A separate asin(-z) term, round 4, was the same value: removed.)"""
    D = np.atleast_2d(np.asarray(D, float))
    A = np.array([np.asarray(c.axis, float) / np.linalg.norm(c.axis) for c in cones])
    L = np.radians([c.limit_deg for c in cones])
    return np.min(L[None, :] - np.arccos(np.clip(D @ A.T, -1.0, 1.0)), axis=1)


def _inside(cones, d) -> bool:
    """d lies in every cone, by the cone's own limit (no tolerance), and at or below horizontal under the rule."""
    d = np.asarray(d, float)
    if any(c.is_rule for c in cones) and not float(d[2]) <= 0.0:
        return False
    # np.clip keeps a NaN (Python's min(1.0, nan) gave 1.0: an angle of 0)
    return all(math.degrees(float(np.arccos(np.clip(float(d @ (np.asarray(c.axis, float) / np.linalg.norm(
        c.axis))), -1.0, 1.0)))) <= c.limit_deg for c in cones)


def _cone_problem(cones) -> str:
    """Why a cone cannot be searched (an axis not finite or of zero length, a limit not a finite angle over 0), or
    "". Such a cone is refused, never searched and never cached (a NaN key never equals itself)."""
    for c in cones:
        a = np.asarray(getattr(c, "axis", None), float).reshape(-1)
        lim = getattr(c, "limit_deg", None)
        if a.shape != (3,) or not np.all(np.isfinite(a)) or float(np.linalg.norm(a)) < 1e-12:
            return "{}: its axis {} is not a finite direction".format(getattr(c, "name", "a cone"), tuple(a))
        if not isinstance(lim, (int, float)) or isinstance(lim, bool) or not math.isfinite(lim) or lim <= 0.0:
            return "{}: its limit {!r} is not a finite angle over 0 deg".format(getattr(c, "name", "a cone"), lim)
    return ""


def common_direction(cones) -> Tuple[Optional[np.ndarray], str]:
    """(a unit direction inside every cone in force, "") or (None, why). First the directions the routes always used:
    a cell cone's axis, then straight down. Else a search for the direction farthest inside every cone (largest least
    slack, _slack): SEARCH_N Fibonacci points (covering radius COVER_DEG), then a pattern search on the sphere from
    the SEARCH_STARTS best points down to 1e-9 rad. It finds every intersection that holds a cap of radius COVER_DEG
    (some point lies in it); a thinner one may be missed and is then refused (fail closed, never a guess). Opposite
    axes (180 deg apart) are no special case. Under the rule a direction is never above horizontal (z <= 0)."""
    cones = tuple(cones)
    if not cones:
        return np.array([0.0, 0.0, -1.0]), ""
    bad = _cone_problem(cones)
    if bad:
        return None, "the tool-direction limits in force cannot be used: " + bad
    if cones in _COMMON:
        d, why = _COMMON[cones]
        return (None if d is None else np.array(d)), why
    cands = [np.asarray(c.axis, float) / np.linalg.norm(c.axis) for c in cones if not c.is_rule]
    found = next((d for d in cands + [np.array([0.0, 0.0, -1.0])] if _inside(cones, d)), None)
    if found is None:
        P = fibonacci_sphere(SEARCH_N)
        s = _slack(cones, P)
        best_d, best_s = None, -np.inf
        for i in np.argsort(-s)[:SEARCH_STARTS]:
            d, sd = P[i].copy(), float(s[i])
            step = math.radians(2.0 * COVER_DEG)
            for _ in range(4000):              # bounded: a level ridge must not walk on rounding noise
                if step <= 1e-9:
                    break
                e1 = np.cross(d, [1.0, 0.0, 0.0] if abs(d[0]) < 0.9 else [0.0, 1.0, 0.0])
                e1 /= np.linalg.norm(e1)
                e2 = np.cross(d, e1)
                ang = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
                Q = d[None] * math.cos(step) + (np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2) * math.sin(step)
                Q /= np.linalg.norm(Q, axis=1)[:, None]
                sq = _slack(cones, Q)
                j = int(np.argmax(sq))
                if sq[j] > sd + 1e-13:
                    d, sd = Q[j], float(sq[j])
                else:
                    step /= 2.0
            if sd > best_s:
                best_d, best_s = d, sd
        if best_d is not None and best_s >= 0.0 and _inside(cones, best_d):
            found = best_d / np.linalg.norm(best_d)
    if found is None:
        why = ("the tool-direction limits in force ({}) have no direction in common (searched to {:g} deg; an "
               "intersection thinner than that is refused too): nothing can be planned under them".format(
                   "; ".join("{} {:g} deg about {}".format(c.name, c.limit_deg, axis_words(c.axis)) for c in cones),
                   COVER_DEG))
        _COMMON[cones] = (None, why)
        return None, why
    _COMMON[cones] = (tuple(float(x) for x in found), "")
    return np.asarray(found, float), ""


def home_direction(cones=None) -> np.ndarray:
    """The direction the linear routes turn the tool to at the safe points (common_direction): a cell cone's axis
    that lies in every cone in force, else straight down when that does, else the direction the search finds farthest
    inside every cone. Raises NoCommonDirection (the reason named) when the cones have none: until 2026-12-07 straight
    down was returned outside the cones, and pairwise midpoints missed three-cone and opposite-axis intersections."""
    cones = active() if cones is None else tuple(cones)
    d, why = common_direction(cones)
    if d is None:
        raise NoCommonDirection(why)
    return d


# ------------------------------------------------------------------ angles
def angles_deg(R, axis=None) -> np.ndarray:
    """Angle (deg) of the tool axis (TCP z, shank to tip) from world straight down (or from the unit `axis`), per
    rotation (n, 3, 3) or (3, 3)."""
    R = np.asarray(R, dtype=float)
    if axis is None:
        return np.degrees(np.arccos(np.clip(-R[..., 2, 2], -1.0, 1.0)))
    return np.degrees(np.arccos(np.clip(R[..., :, 2] @ np.asarray(axis, float), -1.0, 1.0)))


def over(angle_deg, limit: float = LIMIT_DEG) -> np.ndarray:
    return np.asarray(angle_deg, dtype=float) > limit + TOL_DEG


def breaks(R, cones=None) -> bool:
    """True when the rotation R breaks any cone in force."""
    cones = active() if cones is None else tuple(cones)
    return any(bool(over(angles_deg(R, _ax(c)), c.limit_deg)) for c in cones)


def binding(R, cones=None) -> Tuple[Optional[Cone], float]:
    """(the cone with the least margin at R, its angle deg); (None, 0) without cones."""
    cones = active() if cones is None else tuple(cones)
    best, ang = None, 0.0
    for c in cones:
        a = float(angles_deg(R, _ax(c)))
        if best is None or a - c.limit_deg > ang - best.limit_deg:
            best, ang = c, a
    return best, ang


def single_joint_breaks(robot, q, j: int, dq: float, cones=None) -> bool:
    """True when joint j alone turning by dq from q breaks any cone in force (exact)."""
    cones = active() if cones is None else tuple(cones)
    return any(bool(over(single_joint_max(robot, q, j, dq, _ax(c)), c.limit_deg)) for c in cones)


def linear_breaks(Ra, Rb, cones=None) -> bool:
    """True when the linear move (SLERP) Ra -> Rb breaks any cone in force (exact)."""
    cones = active() if cones is None else tuple(cones)
    return any(linear_move_max(Ra, Rb, _ax(c)) > c.limit_deg + TOL_DEG for c in cones)


def turn_widens(Ra, Rb, cones=None) -> bool:
    """True when the turn Ra -> Rb takes the tool further from a cone's axis than both its ends (a turn in place)."""
    cones = active() if cones is None else tuple(cones)
    for c in cones:
        ax = _ax(c)
        if linear_move_max(Ra, Rb, ax) > max(float(angles_deg(Ra, ax)), float(angles_deg(Rb, ax))) + TOL_DEG:
            return True
    return False


def axis_weights(robot, axis=None) -> np.ndarray:
    """w_i of the joint bound: 0 for a joint that cannot change the vertical part of the tool axis (a first joint
    whose axis is world vertical and fixed in the world, a last joint whose axis is the tool axis, a prismatic
    joint), else 1. With `axis` (a cone's): a first joint parallel to that axis."""
    n = robot.dof
    w = np.ones(n)
    for i, j in enumerate(robot.active):
        if j.kind == "prismatic":
            w[i] = 0.0
    if getattr(robot, "carriers", None) is not None or not n:
        return w                                         # an arm on other axes: every joint counts
    tf = robot.link_transforms(np.zeros(n))
    j0 = robot.active[0]
    a0 = (tf[j0.parent] @ j0.origin)[:3, :3] @ (np.asarray(j0.axis, float) / np.linalg.norm(j0.axis))
    par = abs(a0[2]) if axis is None else abs(float(a0 @ np.asarray(axis, float)))
    if j0.kind != "prismatic" and abs(par - 1.0) < 1e-9:
        w[0] = 0.0
    jl = robot.active[-1]
    al = (tf[jl.parent] @ jl.origin)[:3, :3] @ (np.asarray(jl.axis, float) / np.linalg.norm(jl.axis))
    Rt = tf[robot.tcp_link][:3, :3] @ np.asarray(robot.tcp_offset, float)[:3, :3]
    if n > 1 and jl.kind != "prismatic" and abs(abs(float((Rt.T @ al)[2])) - 1.0) < 1e-9:
        w[-1] = 0.0
    return w


def joint_moves(robot, QA, QB, a0=None, a1=None, halvings: int = HALVINGS, weights=None, cones=None):
    """Joint moves QA[k] -> QB[k] (straight in joint space). Returns (bad, worst, proven): bad[k] the move breaks a
    cone in force (the rule) or is not proven within `halvings`; worst[k] the largest angle seen (deg, samples and
    midpoints) from the binding cone's axis; proven[k] the bound proves the whole move. a0, a1: the end angles from
    straight down when known (the rule's; weights too)."""
    bad, worst, proven, _, _ = joint_moves_detail(robot, QA, QB, a0, a1, halvings, weights, cones)
    return bad, worst, proven


def joint_moves_detail(robot, QA, QB, a0=None, a1=None, halvings: int = HALVINGS, weights=None, cones=None):
    """joint_moves plus (which, where): which[k] the index of the binding cone in `cones` (-1 without cones),
    where[k] the move parameter of the first sample found beyond it (NaN: an end, or not proven)."""
    cones = active() if cones is None else tuple(cones)
    QA = np.asarray(QA, dtype=float).reshape(-1, robot.dof)
    QB = np.asarray(QB, dtype=float).reshape(-1, robot.dof)
    m = len(QA)
    if not cones or not m:
        return (np.zeros(m, bool), np.zeros(m), np.ones(m, bool), np.full(m, -1, int), np.full(m, np.nan))
    res = []
    for c in cones:
        ax = _ax(c)
        if ax is None:
            res.append(_joint_moves_one(robot, QA, QB, a0, a1, halvings, weights, None, c.limit_deg))
        else:
            res.append(_joint_moves_one(robot, QA, QB, None, None, halvings, None, ax, c.limit_deg))
    if len(res) == 1:
        b, w_, p, wh = res[0]
        return b, w_, p, np.zeros(m, int), wh
    badm = np.array([r[0] for r in res])
    score = np.array([r[1] - c.limit_deg for r, c in zip(res, cones)]) + np.where(badm, 1e6, 0.0)
    which = np.argmax(score, axis=0)
    idx = np.arange(m)
    worst = np.array([r[1] for r in res])[which, idx]
    where = np.array([r[3] for r in res])[which, idx]
    return badm.any(axis=0), worst, np.array([r[2] for r in res]).all(axis=0), which, where


def _joint_moves_one(robot, QA, QB, a0, a1, halvings, weights, axis, limit):
    """The bound of the module text for one cone (axis None: the rule). Returns (bad, worst, proven, where)."""
    m = len(QA)
    w = axis_weights(robot, axis) if weights is None else np.asarray(weights, float)
    if a0 is None:
        a0 = angles_deg(robot.tcp_many(QA)[:, :3, :3], axis)
    if a1 is None:
        a1 = angles_deg(robot.tcp_many(QB)[:, :3, :3], axis)
    a0, a1 = np.asarray(a0, float), np.asarray(a1, float)
    where = np.full(m, np.nan)
    worst = np.maximum(a0, a1)
    bad = over(a0, limit) | over(a1, limit)
    proven = ~bad
    Ltot = np.degrees(np.abs(QB - QA) @ w)
    lim = limit + TOL_DEG
    # a move that turns one counted joint only (an unwind turn, a single-axis jog): the tool axis turns about that
    # joint's axis, exact (the first axis turns about the vertical and keeps the angle; an uncounted last axis turns
    # the tool about itself)
    moving = (np.abs(QB - QA) > 1e-12) & (w > 0)
    one = np.nonzero(~bad & (moving.sum(axis=1) == 1))[0]
    for m_ in one:
        j = int(np.nonzero(moving[m_])[0][0])
        a = single_joint_max(robot, QA[m_], j, float(QB[m_, j] - QA[m_, j]), axis)
        worst[m_] = max(worst[m_], a)
        bad[m_] = bool(over(a, limit))
    done = np.zeros(m, bool)
    done[one] = True
    proven = ~bad
    # open pieces: (move, t0, t1, angle at t0, angle at t1)
    k = np.nonzero(~bad & ~done)[0]
    t0, t1 = np.zeros(len(k)), np.ones(len(k))
    b0, b1 = a0[k], a1[k]
    for depth in range(halvings + 1):
        if not len(k):
            break
        L = Ltot[k] * (t1 - t0)
        ok = (b0 + b1 + L) / 2.0 <= lim
        k, t0, t1, b0, b1 = k[~ok], t0[~ok], t1[~ok], b0[~ok], b1[~ok]
        if not len(k):
            break
        live = ~bad[k]
        k, t0, t1, b0, b1 = k[live], t0[live], t1[live], b0[live], b1[live]
        if not len(k):
            break
        if depth == halvings:                     # still not proven: refused, never assumed
            bad[k] = True
            proven[k] = False
            break
        tm = (t0 + t1) / 2.0
        Qm = QA[k] + (QB[k] - QA[k]) * tm[:, None]
        am = angles_deg(robot.tcp_many(Qm)[:, :3, :3], axis)
        np.maximum.at(worst, k, am)
        hit = over(am, limit)
        for k_, t_ in zip(k[hit], tm[hit]):
            if np.isnan(where[k_]):
                where[k_] = t_
        bad[k[hit]] = True
        proven[k[hit]] = False
        keep = ~hit
        k, t0, t1, b0, b1, tm, am = k[keep], t0[keep], t1[keep], b0[keep], b1[keep], tm[keep], am[keep]
        k = np.concatenate([k, k])
        t0, t1 = np.concatenate([t0, tm]), np.concatenate([tm, t1])
        b0, b1 = np.concatenate([b0, am]), np.concatenate([am, b1])
    return bad, worst, proven & ~bad, where


def turn_max_z(z0, n, phi: float, u=None) -> float:
    """The largest vertical part (or part along the unit u) of z0 turned about the unit axis n by every angle between
    0 and phi (rad, either sign, any size): A + B cos s + C sin s, exact."""
    z0, n = np.asarray(z0, float), np.asarray(n, float) / np.linalg.norm(n)
    if u is None:
        A = float(n @ z0) * float(n[2])
        B = float(z0[2]) - A
        C = float(np.cross(n, z0)[2])
    else:
        u = np.asarray(u, float)
        A = float(n @ z0) * float(n @ u)
        B = float(z0 @ u) - A
        C = float(np.cross(n, z0) @ u)
    lo, hi = min(0.0, phi), max(0.0, phi)
    best = max(A + B * math.cos(lo) + C * math.sin(lo), A + B * math.cos(hi) + C * math.sin(hi))
    s0 = math.atan2(C, B)                          # the maximum of B cos s + C sin s, every 2 pi
    k = math.ceil((lo - s0) / (2.0 * math.pi))
    if s0 + 2.0 * math.pi * k <= hi:
        best = max(best, A + math.hypot(B, C))
    return best


def single_joint_max(robot, q, j: int, dq: float, axis=None) -> float:
    """The largest angle (deg) from straight down (or from the unit `axis`) while joint j alone turns by dq from q
    (exact)."""
    q = np.asarray(q, float)
    jt = robot.active[j]
    tf = robot.link_transforms(q)
    n = (tf[jt.parent] @ jt.origin)[:3, :3] @ (np.asarray(jt.axis, float) / np.linalg.norm(jt.axis))
    z0 = np.asarray(robot.tcp(q), float)[:3, 2]
    if jt.kind == "prismatic":
        return float(angles_deg(np.asarray(robot.tcp(q), float)[:3, :3], axis))
    zmax = turn_max_z(z0, n, dq, None if axis is None else -np.asarray(axis, float))
    return float(math.degrees(math.acos(max(-1.0, min(1.0, -zmax)))))


def _rot_axis_angle(R) -> Tuple[np.ndarray, float]:
    """Unit axis and angle in [0, pi] of a rotation matrix."""
    R = np.asarray(R, dtype=float)
    c = max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))
    phi = math.acos(c)
    if phi < 1e-12:
        return np.array([0.0, 0.0, 1.0]), 0.0
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if math.pi - phi > 1e-6 and np.linalg.norm(v) > 1e-9:
        return v / np.linalg.norm(v), phi
    # near a half turn: the axis from the symmetric part
    S = (R + np.eye(3)) / 2.0
    i = int(np.argmax(np.diag(S)))
    v = S[:, i] / math.sqrt(max(S[i, i], 1e-300))
    return v / np.linalg.norm(v), phi


def linear_move_max(Ra, Rb, axis=None) -> float:
    """The largest angle (deg) of the tool axis from straight down (or from the unit `axis`) while the orientation
    turns from Ra to Rb about one world axis at a uniform rate (SLERP). Exact. Near a half turn both senses are taken
    (the worse)."""
    return linear_move_argmax(Ra, Rb, axis)[0]


def linear_move_argmax(Ra, Rb, axis=None) -> Tuple[float, float]:
    """(linear_move_max, the move parameter in [0, 1] where it is reached)."""
    Ra, Rb = np.asarray(Ra, float), np.asarray(Rb, float)
    za = Ra[:, 2]
    n, phi = _rot_axis_angle(Rb @ Ra.T)
    if axis is None:
        ua, ub = float(za[2]), float(Rb[2, 2])
    else:
        u = -np.asarray(axis, float)
        ua, ub = float(za @ u), float(Rb[:, 2] @ u)
    ends = max(ua, ub)
    t_at = 0.0 if ua >= ub else 1.0
    if phi < 1e-12:
        return float(math.degrees(math.acos(max(-1.0, min(1.0, -ends))))), t_at
    best = ends
    for nn in ((n,) if math.pi - phi > 1e-6 else (n, -n)):
        if axis is None:
            A = float(nn @ za) * float(nn[2])
            B = float(za[2]) - A
            C = float(np.cross(nn, za)[2])
        else:
            A = float(nn @ za) * float(nn @ u)
            B = float(za @ u) - A
            C = float(np.cross(nn, za) @ u)
        s = math.atan2(C, B) % (2.0 * math.pi)
        if s <= phi and A + math.hypot(B, C) > best:
            best = A + math.hypot(B, C)
            t_at = s / phi
    return float(math.degrees(math.acos(max(-1.0, min(1.0, -best))))), t_at


# ------------------------------------------------------------------ records (the expansion's final check, the post gate)
INHERIT_ROT_RAD = 1e-3        # an approach or retract keeps its cut's orientation within this (posted rounding margin)
INHERIT_DIR = 1e-3            # ... and moves along the tool axis within this sine


def _rot_close(Ra, Rb) -> bool:
    return float(np.linalg.norm(np.asarray(Ra) - np.asarray(Rb))) / (2.0 * math.sqrt(2.0)) <= \
        math.sin(INHERIT_ROT_RAD / 2.0)


def _classify(rows, T, approach_mm: Optional[float]):
    """(inherit, reorient) flags per row. inherit: a non-cutting straight move next to a cut run that keeps the cut's
    orientation and runs along the tool axis, the chain at most approach_mm long (the approach into the cut, the
    retract out of it; owner 2026-12-05: undercuts for 360 deg milling). reorient: a turn in place (no travel) just
    beyond such a chain that turns between the cut's orientation and another (the re-orientation at the safe
    distance from the stone)."""
    n = len(rows)
    # reo: bit REO_CUT_END the turn ENDS at the cut's orientation (before an approach: its start is the transit side),
    # bit REO_CUT_START it STARTS at the cut's orientation (after a retract: its end is the transit side); truthy as before
    inh, reo = np.zeros(n, bool), np.zeros(n, np.int8)
    if isinstance(approach_mm, (list, tuple, np.ndarray)):     # per row: the approach of the row's own step
        lims = [float(a) if a is not None else 0.0 for a in approach_mm]
    else:
        lims = [float(approach_mm) if approach_mm is not None else 0.0] * n
    cut = [r[2] and r[6] for r in rows]
    lin = [(not r[2]) and r[6] and r[1] == "movel" and r[4] is not None for r in rows]

    def move_ok(j, Rref, sense):
        """The move into row j keeps the cut's orientation and runs along the tool axis in `sense` (+1: towards the
        stone, the approach; -1: away from it, the retract). Until 2026-12-06 the sense was not read: a retract that
        came back into the stone, or a plunge past the cut, was taken as the cut's own retract."""
        A, B = T[j - 1], T[j]
        dp = (B[:3, 3] - A[:3, 3]) * 1000.0
        L = float(np.linalg.norm(dp))
        if not (_rot_close(A[:3, :3], Rref) and _rot_close(B[:3, :3], Rref)):
            return None
        if L > 1e-9 and (float(np.linalg.norm(np.cross(dp / L, Rref[:, 2]))) > INHERIT_DIR or
                         sense * float(dp @ Rref[:, 2]) <= 0.0):
            return None
        return L

    def turn_in_place(j):
        return float(np.linalg.norm(T[j][:3, 3] - T[j - 1][:3, 3])) * 1000.0 <= 1e-6

    for s in range(1, n):
        if cut[s] and not cut[s - 1]:                       # a cut run starts at s: its approach before it
            Rref = T[s - 1][:3, :3]
            j, L, lim = s - 1, 0.0, lims[s]
            while j >= 1 and lin[j]:
                m = move_ok(j, Rref, 1.0)
                if m is None or L + m > lim + 1e-6:
                    break
                inh[j] = True
                L += m
                j -= 1
            # the turn in place only at the approach distance (the chain at its full length, never at the stone: a
            # 0 mm chain turned the tool in place at the cut and passed until 2026-12-05)
            if j >= 1 and lin[j] and turn_in_place(j) and _rot_close(T[j][:3, :3], Rref) and _at_distance(L, lim):
                reo[j] |= REO_CUT_END
        if cut[s - 1] and not cut[s]:                       # a cut run ends at s - 1: its retract after it
            Rref = T[s - 1][:3, :3]
            j, L, lim = s, 0.0, lims[s - 1]
            while j < n and lin[j]:
                m = move_ok(j, Rref, -1.0)
                if m is None or L + m > lim + 1e-6:
                    break
                inh[j] = True
                L += m
                j += 1
            if j < n and lin[j] and turn_in_place(j) and _rot_close(T[j - 1][:3, :3], Rref) and _at_distance(L, lim):
                reo[j] |= REO_CUT_START
    return inh, reo


REO_CUT_END, REO_CUT_START = 1, 2


def reo_free_end(flag: int, a_start: float, a_end: float) -> Optional[float]:
    """The angle (deg) of a turn in place's transit end, the end that is not at a cut's orientation (round 6, owner
    rule: the tool never points above horizontal in transits; a turn after a retract ended pointing 150 deg from down
    and passed), or None when both ends are at a cut's orientation."""
    f = int(flag)
    if f == REO_CUT_END:
        return float(a_start)
    if f == REO_CUT_START:
        return float(a_end)
    return None


INHERIT_LEN_MM = 1e-3          # the approach or retract chain reaches approach_mm within this (posted rounding)


def _at_distance(L: float, lim: float) -> bool:
    """A chain of L mm along the tool axis ends at the approach distance lim (mm, > 0): a turn in place there is the
    re-orientation away from the stone."""
    return lim > 0.0 and L > 0.0 and abs(L - lim) <= INHERIT_LEN_MM


def scan_records(robot, records, approach_mm: Optional[float] = None, cones=None) -> dict:
    """Check every motion of `records` that runs with a covered tool mounted (after a tool record whose "upright" is
    not False; a tool record without the flag is covered: fail closed). A movej, and a movel without a pose, is a
    joint move (a movel without a pose is checked as a straight line too: URScript posts it as one); a movel with a
    pose turns its orientation uniformly from where the joints before put the tool. The approach into a cut and the
    retract out of it (_classify: the cut's orientation, along the tool axis, at most approach_mm) inherit the cut and
    are not held to the rule; a turn in place next to them may start or end above horizontal but never turns
    further from straight down than its ends. Returns {"checked", "cut_checked", "inherited", "reoriented",
    "covered": [record index], "bad": [{"index", "cut", "deg", "proven"}]}; "deg" is the largest angle seen."""
    keep = np.asarray(robot.tcp_offset, dtype=float).copy()
    out = {"checked": 0, "cut_checked": 0, "inherited": 0, "reoriented": 0, "bad": [], "covered": []}
    rows = []                                   # (record index, kind, cut, q, pose rotation or None, tcp, covered, pose)
    on, tcp = False, None
    for k, r in enumerate(records):
        d = r.data
        if r.kind == "tool":
            on = d.get("upright", True) is not False
            tcp = np.asarray(d.get("tcp", np.eye(4)), dtype=float)
        elif r.kind in ("movej", "movel"):
            pose = d.get("pose") if r.kind == "movel" else None
            P = None if pose is None else np.asarray(pose, float).reshape(4, 4)
            rows.append((k, r.kind, bool(d.get("cut")) and r.kind == "movel", np.asarray(d["q"], dtype=float),
                         None if P is None else P[:3, :3], tcp, on and tcp is not None, P))
    if not rows:
        return out
    # forward kinematics of every motion's joints under its tool, one batch per TCP
    TF = np.tile(np.eye(4), (len(rows), 1, 1))
    Rb = np.zeros((len(rows), 3, 3))            # the tool before each motion: the joints before, under its own tool
    groups: Dict[bytes, list] = {}
    for n, row in enumerate(rows):
        if row[6]:
            groups.setdefault(row[5].tobytes(), []).append(n)
    try:
        for idx in groups.values():
            robot.tcp_offset = rows[idx[0]][5]
            TF[idx] = robot.tcp_many(np.array([rows[n][3] for n in idx]))
            nb = [n for n in idx if n > 0]
            if nb:
                Rb[nb] = robot.tcp_many(np.array([rows[n - 1][3] for n in nb]))[:, :3, :3]
        R = TF[:, :3, :3]
        T = np.array([row[7] if row[7] is not None else TF[n] for n, row in enumerate(rows)])
        # the approach distance per row: a step's own approach_mm (carried on its records by the expansion), else the
        # one given (until 2026-12-05 the station's alone, also for steps with their own)
        aps = []
        for row in rows:
            a_ = _num(records[row[0]].data.get("approach_mm"))
            aps.append(a_ if a_ is not None and a_ >= 0 else approach_mm)
        inh, reo = _classify(rows, T, aps)
        out["roles"] = {}
        live = []
        for n, (k, kind, cut, q, Rp, tcp_, cov, _) in enumerate(rows):
            if not cov:
                continue
            out["cut_checked" if cut else "checked"] += 1
            out["covered"].append(k)
            if inh[n]:
                out["inherited"] += 1
                out["roles"][k] = "linear approach" if n + 1 < len(rows) and rows[n + 1][2] else "linear retract"
                continue
            if reo[n] and n > 0:
                out["reoriented"] += 1
            live.append(n)
        found: Dict[int, dict] = {}             # record index -> the binding finding

        def keep_(b, c):
            b["cone"] = c
            o = found.get(b["index"])
            if o is None or b["deg"] - c.limit_deg > o["deg"] - o["cone"].limit_deg:
                found[b["index"]] = b
        for c in (active() if cones is None else tuple(cones)):
            ax, lim = _ax(c), c.limit_deg
            Ae, Ab = angles_deg(R, ax), angles_deg(Rb, ax)
            jm = []                             # (row, qa, qb, tcp)
            for n in live:
                k, kind, cut, q, Rp, tcp_, cov, _ = rows[n]
                a_end = float(Ae[n]) if Rp is None else max(float(Ae[n]), float(angles_deg(Rp, ax)))
                if n == 0:                      # where the robot was before the program is not known: its end
                    if over(a_end, lim):
                        keep_({"index": k, "cut": cut, "deg": a_end, "proven": False, "cert": "end pose",
                               "t": 1.0}, c)
                    continue
                Ra = Rb[n]
                if reo[n]:
                    a, t_ = linear_move_argmax(Ra, Rp, ax)
                    # round 6 (tool-upright, owner rule): the transit end of the turn inside the limit too
                    free = reo_free_end(reo[n], float(angles_deg(Ra, ax)), float(angles_deg(Rp, ax)))
                    if a > max(float(angles_deg(Ra, ax)), float(angles_deg(Rp, ax))) + TOL_DEG:
                        keep_({"index": k, "cut": cut, "deg": a, "proven": True, "cert": "SLERP bound (exact)",
                               "t": t_}, c)
                    elif free is not None and over(free, lim):
                        keep_({"index": k, "cut": cut, "deg": free, "proven": True,
                               "cert": "transit end of a turn in place",
                               "t": 0.0 if int(reo[n]) == REO_CUT_END else 1.0}, c)
                    continue
                if kind == "movel":
                    a, t_ = linear_move_argmax(Ra, Rp if Rp is not None else R[n], ax)
                    if a_end > a:
                        a, t_ = a_end, 1.0
                    if over(a, lim):
                        keep_({"index": k, "cut": cut, "deg": a, "proven": True, "cert": "SLERP bound (exact)",
                               "t": t_}, c)
                        continue
                if kind == "movej" or Rp is None:
                    jm.append((n, rows[n - 1][3], q, tcp_))
            # the joint moves, batched per TCP
            by_tcp: Dict[bytes, list] = {}
            for j in jm:
                by_tcp.setdefault(j[3].tobytes(), []).append(j)
            for js in by_tcp.values():
                robot.tcp_offset = js[0][3]
                QA_ = np.array([j[1] for j in js]).reshape(-1, robot.dof)
                QB_ = np.array([j[2] for j in js]).reshape(-1, robot.dof)
                bad, worst, proven, wh = _joint_moves_one(robot, QA_, QB_, Ab[[j[0] for j in js]],
                                                          Ae[[j[0] for j in js]], HALVINGS, None, ax, lim)
                for j, b, wd, pv, w_ in zip(js, bad, worst, proven, wh):
                    if b:
                        row = rows[j[0]]
                        keep_({"index": row[0], "cut": row[2], "deg": float(wd), "proven": bool(pv),
                               "cert": "joint-sum bound ({} halvings)".format(HALVINGS),
                               "t": None if np.isnan(w_) else float(w_)}, c)
        out["bad"] = sorted(found.values(), key=lambda b: b["index"])
    finally:
        robot.tcp_offset = keep
    return out


SKIP_STEP_KINDS = ("wire_ruled", "disc_cut", "disc_comb", "disc_ruled")


def _skip_kind(kind: str) -> bool:
    return kind in SKIP_STEP_KINDS or kind.startswith(("print_", "cal_"))


def final_check(robot, records, segments, program, station, tools, rec_step, why=None, replaced: int = 0) -> dict:
    """The expansion's last check (studio.program._expand): every posted motion (scan_records) and every cutting
    sample of a covered tool. A non-cutting motion that breaks the rule is refused. Cutting moves and samples above
    horizontal are a WARNING only (owner 2026-12-05): counted with their first place, never refused, the cut unchanged.
    rec_step: [(first record index, step index)]; why:
    {(qa bytes, qb bytes): reason} of the joint moves no replacement passed. Returns {"issues": [(code, severity,
    step, text, value, limit)], "messages": [...], "stats": {...}}."""
    import bisect
    import time
    t0 = time.perf_counter()
    why = why or {}
    starts = [s for s, _ in rec_step]

    def step_at(k):
        j = bisect.bisect_right(starts, k) - 1
        return rec_step[j][1] if j >= 0 else None

    cones = active()
    sc = scan_records(robot, records, fields(station)["approach_mm"])
    issues, msgs, recs_out = [], [], []
    groups: Dict[tuple, list] = {}
    for b in sc["bad"]:
        c = b["cone"]
        groups.setdefault((step_at(b["index"]), b["cut"], 0 if c.is_rule else 1, c.name), []).append(b)
        role = "cut" if b["cut"] else (sc.get("roles") or {}).get(b["index"]) or \
            ("transit" if records[b["index"]].kind == "movej" else "transit (linear)")
        recs_out.append({"move_index": int(b["index"]), "step": step_at(b["index"]), "link_role": role,
                         "parameter": b.get("t"), "limit_kind": "rule" if c.is_rule else "cone",
                         "limit_source": "{} ({})".format(c.source, c.name), "pair": "tool axis",
                         "measured": round(float(b["deg"]), 3), "limit": float(c.limit_deg),
                         "margin": round(float(c.limit_deg - b["deg"]), 3), "unit": "deg",
                         "state": "warning" if b["cut"] else "violation", "certificate": b.get("cert", ""),
                         "proven": bool(b.get("proven"))})
    links_refused = cut_moves_warned = 0
    for (i, cut, nr, _), rows in sorted(groups.items(), key=lambda kv: (-1 if kv[0][0] is None else kv[0][0],
                                                                        kv[0][1], kv[0][2], kv[0][3])):
        lead = "step {}: ".format(i + 1) if i is not None else ""
        c = rows[0]["cone"]
        places = []
        for b in rows[:3]:
            k = b["index"]
            kp = next((j for j in range(k - 1, -1, -1) if records[j].kind in ("movej", "movel")), None)
            r_ = why.get((np.asarray(records[kp].data["q"], float).tobytes(),
                          np.asarray(records[k].data["q"], float).tobytes())) if kp is not None else None
            places.append("record {} ({}): {}{}".format(k, records[k].kind, describe(b),
                                                       "; no upright path: " + r_ if r_ else ""))
        worst = max(b["deg"] for b in rows)
        if cut:
            cut_moves_warned += len(rows)
            if not nr:
                text = "WARNING: {}{} cutting move(s) turn the tool above horizontal between their samples (posted, " \
                       "the cut is not changed): {}".format(lead, len(rows), "; ".join(places))
            else:
                text = "WARNING: {}{} cutting move(s) turn the tool beyond {} between their samples (posted, the " \
                       "cut is not changed): {}".format(lead, len(rows), c.name, "; ".join(places))
            msgs.append(text)
            issues.append(("UPRIGHT_CUT_WARNING" if not nr else "CONE_CUT_WARNING", "warning", i, text, worst,
                           c.limit_deg))
        else:
            links_refused += len(rows)
            if not nr:
                text = "{}{} non-cutting move(s) break the tool-upright rule and no upright path replaces them; " \
                       "refused (not posted): {}".format(lead, len(rows), "; ".join(places))
            else:
                text = "{}{} non-cutting move(s) break {} and no path within it replaces them; refused (not " \
                       "posted): {}".format(lead, len(rows), c.name, "; ".join(places))
            issues.append(("UPRIGHT_LINK_REFUSED" if not nr else "CONE_LINK_REFUSED", "error", i, text, worst,
                           c.limit_deg))
    # cutting samples (the segments): a warning where the tool points above horizontal (or beyond a cell cone)
    keep = np.asarray(robot.tcp_offset, dtype=float).copy()
    per_step: Dict[tuple, list] = {}
    try:
        for s in segments:
            if not len(s.q) or not np.asarray(s.feed, bool).any():
                continue
            t = (tools or {}).get(s.tool) if s.tool else None
            if t is None or not applies(t):
                continue
            kind = program.steps[s.step].kind if 0 <= s.step < len(program.steps) else ""
            if _skip_kind(kind):
                continue
            robot.tcp_offset = np.asarray(s.tcp_offset, dtype=float)
            idx = np.nonzero(np.asarray(s.feed, bool))[0]
            Rs = robot.tcp_many(np.asarray(s.q)[idx])[:, :3, :3]
            for ci, c in enumerate(cones):
                a = angles_deg(Rs, _ax(c))
                b = over(a, c.limit_deg)
                if b.any():
                    per_step.setdefault((int(s.step), ci), []).append((int(b.sum()), float(a[b].max()), s.label))
    finally:
        robot.tcp_offset = keep
    cut_warned = 0
    for (i, ci), rows in sorted(per_step.items()):
        n = sum(r[0] for r in rows)
        cut_warned += n
        c = cones[ci]
        if c.is_rule:
            text = ("WARNING: step {}: {} cutting samples point the tool above horizontal (largest {:.1f} deg from "
                    "straight down; first in '{}'); posted, the cut is not changed".format(
                        i + 1, n, max(r[1] for r in rows), rows[0][2]))
        else:
            text = ("WARNING: step {}: {} cutting samples tilt the tool beyond {} (largest {:.1f} deg from its axis, "
                    "limit {:g} deg; first in '{}'); posted, the cut is not changed".format(
                        i + 1, n, c.name, max(r[1] for r in rows), c.limit_deg, rows[0][2]))
        msgs.append(text)
        if not c.is_rule:
            issues.append(("CONE_CUT_WARNING", "warning", i, text, max(r[1] for r in rows), c.limit_deg))
            continue
        issues.append(("UPRIGHT_CUT_WARNING", "warning", i, text, max(r[1] for r in rows), LIMIT_DEG))
    # the safe height and the approach distance of the steps that run a covered tool
    missing, example = set(), set()
    for i in sorted({step_at(k) for k in sc["covered"]} - {None}):
        f = fields(station, program.steps[i].params if 0 <= i < len(program.steps) else {})
        missing |= {k for k, v in f.items() if v is None}
        example |= set(fields_example_of(station, program.steps[i].params if 0 <= i < len(program.steps) else {}))
    missing = sorted(missing)
    example = sorted(example - set(missing))
    if missing:
        text = ("WARNING: no {} entered (station or step fields; no default): a joint move that turns a milling tool "
                "above horizontal cannot be replaced by linear moves, and a machine post is refused (SIMULATION "
                "ONLY)".format(" and no ".join(missing)))
        msgs.append(text)
        issues.append(("UPRIGHT_FIELDS_MISSING", "warning", None, text, None, None))
    stats = {"links_upright_checked": int(sc["checked"]), "links_upright_replaced": int(replaced),
             "links_upright_refused": int(links_refused), "cut_moves_upright_checked": int(sc["cut_checked"]),
             "cut_moves_upright_warned": int(cut_moves_warned), "cut_samples_upright_warned": int(cut_warned),
             "approach_retract_inherited": int(sc["inherited"]), "turns_in_place": int(sc["reoriented"]),
             "fields_missing": missing, "fields_example": example, "check_s": time.perf_counter() - t0}
    if any(not c.is_rule for c in cones) or RULE not in cones:
        stats["limits_in_force"] = [c.name for c in cones]
    msgs.append("tool upright: {} non-cutting moves checked, {} replaced by linear moves, {} refused; {} cutting "
                "moves checked, {} above horizontal; {} cutting samples above horizontal (warnings)".format(
                    sc["checked"], replaced, links_refused, sc["cut_checked"], cut_moves_warned, cut_warned))
    return {"issues": issues, "messages": msgs, "stats": stats, "records": recs_out}


def axis_words(axis) -> str:
    """'down', 'up' or the vector, for a cone's axis."""
    a = np.asarray(axis, float)
    if float(a @ np.array([0.0, 0.0, -1.0])) > 1.0 - 1e-9:
        return "down"
    if float(a[2]) > 1.0 - 1e-9:
        return "up"
    return "[{:.3f}, {:.3f}, {:.3f}]".format(*a)


def describe(bad: dict) -> str:
    """'tool would point 135.0 deg from down' or 'tool not proven to stay at or below horizontal (largest 89.9 deg
    seen)'; for a cell cone: 'the tool tilts 103.0 deg from down; cell limit 60 deg (cone 'Tool down')'."""
    c = bad.get("cone")
    if c is not None and not c.is_rule:
        if over(bad["deg"], c.limit_deg):
            return "the tool tilts {:.1f} deg from {}; cell limit {:g} deg ({})".format(
                bad["deg"], axis_words(c.axis), c.limit_deg, c.name)
        return ("the tool is not proven to stay within {:g} deg of {} between its samples (largest {:.2f} deg seen, "
                "{} halvings; {})".format(c.limit_deg, axis_words(c.axis), bad["deg"], HALVINGS, c.name))
    if over(bad["deg"]):
        return "the tool axis would point {:.1f} deg from straight down (above horizontal)".format(bad["deg"])
    return ("the tool axis is not proven to stay at or below horizontal between its samples (largest {:.2f} deg "
            "seen, {} halvings)".format(bad["deg"], HALVINGS))


def gate_check(station, records, robot=None) -> Optional[str]:
    """The post gate's own check (defence in depth): the refusal text when any non-cutting motion of the records
    breaks the rule or a cone of the station (studio.enclosure), else None (cutting moves are warnings, owner
    2026-12-05). `robot`: loaded from the station when not given."""
    if robot is None:
        from .program import load_robot
        robot = load_robot(station.robot)
    with limits_of(station):
        bad = [b for b in scan_records(robot, records, fields(station)["approach_mm"])["bad"] if not b["cut"]]
    if not bad:
        return None
    b = bad[0]
    if not b["cone"].is_rule:
        return ("not posted: {} non-cutting motion(s) break the tool-direction limits of the cell, first: record {}: "
                "{}".format(len(bad), b["index"], describe(b)))
    return ("not posted: {} non-cutting motion(s) break the tool-upright rule (a milling tool never points above "
            "horizontal), first: record {}: {}".format(len(bad), b["index"], describe(b)))


def fields_missing(stats: Optional[dict]) -> List[str]:
    """The fields (FIELDS) a program with a covered tool ran without (Expansion.stats["upright"])."""
    return list(((stats or {}).get("upright") or {}).get("fields_missing") or [])


def _example_value(v) -> bool:
    # any case and spacing (audit 2026-12-06 round 3: " EXAMPLE" and "example: ..." passed as entered)
    return isinstance(v, dict) and str(v.get("note", "") or "").strip().lower().startswith("example")


def fields_example_of(station, params: Optional[dict] = None) -> List[str]:
    """The FIELDS whose value in force (the step's own, else the station's) is an EXAMPLE value ({"mm", "note":
    "EXAMPLE ..."}): not entered for a machine post (owner decision 2026-12-06)."""
    out = []
    for k in FIELDS:
        own = (params or {}).get(k) if params else None
        v = own if _num(own) is not None else getattr(station, k, None)
        if _num(v) is not None and _example_value(v):
            out.append(k)
    return out


def fields_example(stats: Optional[dict], station=None) -> List[str]:
    """The fields (FIELDS) a program with a covered tool ran with an EXAMPLE value (Expansion.stats["upright"]). A
    plan made before the stats held the list (a cached plan): the station's own values are read (fail closed)."""
    up = (stats or {}).get("upright")
    if not up:
        return []
    if "fields_example" in up:
        return list(up.get("fields_example") or [])
    return [k for k in fields_example_of(station) if k not in (up.get("fields_missing") or [])] if station else []


# ------------------------------------------------------------------ read-back: linear moves post as linear moves
_KIND_RE = {"urscript": re.compile(r"^\s*(movej|movel|movep)\(", re.M),
            "krl": re.compile(r"^\s*(PTP|LIN) \{", re.M),
            "rapid": re.compile(r"^\s*(MoveAbsJ|MoveL) ", re.M)}
KIND_DIALECTS = tuple(_KIND_RE)


def readback_linear(records, text: str, dialect: str) -> Optional[str]:
    """Every movel with a pose posts as a straight-line motion (URScript movel or movep, KRL LIN, RAPID MoveL) and
    every movej as a joint motion, in order. Returns the mismatch text, or None. Dialects without a reader here
    (G-code, CL, plug-ins) return None (not read back by this check)."""
    rx = _KIND_RE.get(dialect)
    if rx is None:
        return None
    got = [m.group(1) in ("movel", "movep", "LIN", "MoveL") for m in rx.finditer(text)]
    want = []
    for r in records:
        if r.kind == "movej":
            want.append(False)
        elif r.kind == "movel":
            want.append(dialect == "urscript" or r.data.get("pose") is not None)
    if len(got) != len(want):
        return "{} motions read back, {} planned".format(len(got), len(want))
    for n, (g, w) in enumerate(zip(got, want)):
        if g != w:
            return "motion {}: posted as a {} move, planned as a {} move".format(
                n + 1, "linear" if g else "joint", "linear" if w else "joint")
    return None


# ------------------------------------------------------------------ the replacement
def _rmin(u, v, about=None) -> np.ndarray:
    """The smallest rotation taking unit u to unit v. u opposite v (a tool straight up turned straight down): a half
    turn about the unit `about` made perpendicular to u (else the world axis least along u); until 2026-12-05 this
    case returned no turn at all and left the tool straight up."""
    u, v = np.asarray(u, float), np.asarray(v, float)
    c = float(np.clip(u @ v, -1.0, 1.0))
    ax = np.cross(u, v)
    s = float(np.linalg.norm(ax))
    from .kinematics import axis_angle
    if s < 1e-12:
        if c > 0.0:
            return np.eye(3)
        w = None
        if about is not None:
            w = np.asarray(about, float) - (np.asarray(about, float) @ u) * u
            w = w if float(np.linalg.norm(w)) > 1e-9 else None
        if w is None:
            e = np.eye(3)[int(np.argmin(np.abs(u)))]
            w = e - (e @ u) * u
        return axis_angle(w / np.linalg.norm(w), math.pi)
    return axis_angle(ax / s, math.atan2(s, c))


def _pose(R, p) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def _leg(A, B) -> List[np.ndarray]:
    """Poses from A to B (excluding A, including B) on the straight line with uniform turn, at most ROUTE_STEP_MM
    and ROUTE_STEP_DEG apart."""
    from .program import interp_pose
    d = float(np.linalg.norm(B[:3, 3] - A[:3, 3])) * 1000.0
    _, phi = _rot_axis_angle(B[:3, :3] @ A[:3, :3].T)
    n = max(1, int(math.ceil(max(d / ROUTE_STEP_MM, math.degrees(phi) / ROUTE_STEP_DEG))))
    return [interp_pose(A, B, t) for t in np.linspace(0, 1, n + 1)[1:]]


def route_poses(robot, qa, qb, work, safe_mm: float, approach_mm: float, turn_down: bool = True):
    """The waypoints (4x4 TCP poses, robot base, m) of the replacement, A side and B side: ([Pa, ...A safe point],
    [B safe point, ..., Pb]). Each side: the retract along the tool axis by approach_mm keeping the orientation (the
    approach or retract of a cut inherits it, owner 2026-12-05); with turn_down the tool then turns straight down in
    place there (away from the stone) and rises to the safe height; else it rises with its own orientation (the move
    across then turns it, checked). Legs of zero length are left out."""
    Pa, Pb = np.asarray(robot.tcp(qa), float), np.asarray(robot.tcp(qb), float)
    W = np.asarray(work, float)
    Wi = np.linalg.inv(W)
    up = W[:3, 2] / np.linalg.norm(W[:3, 2])
    try:
        down = home_direction()              # straight down; a cell cone's axis when one is in force
    except NoCommonDirection:
        # cones with nothing in common: enclosure.orientation_limits makes it an error, so the plan is refused there;
        # the route is still drawn toward straight down
        down = np.array([0.0, 0.0, -1.0])

    def side(P):
        z = P[:3, 2]
        p1 = P[:3, 3] - z * approach_mm / 1000.0          # back along the tool axis (tip to shank)
        h = float((Wi[:3, :3] @ p1 + Wi[:3, 3])[2]) * 1000.0
        p2 = p1 + up * max(0.0, safe_mm - h) / 1000.0     # up to the safe height (work frame z)
        D = _rmin(z, down, P[:3, 0]) @ P[:3, :3]          # turned straight down by the smallest turn
        pts = ([P, _pose(P[:3, :3], p1), _pose(D, p1), _pose(D, p2)] if turn_down else
               [P, _pose(P[:3, :3], p1), _pose(P[:3, :3], p2)])
        out = [pts[0]]
        for T in pts[1:]:
            if np.linalg.norm(T[:3, 3] - out[-1][:3, 3]) > 1e-9 or np.linalg.norm(T[:3, :3] - out[-1][:3, :3]) > 1e-9:
                out.append(T)
        return out

    A = side(Pa)
    B = side(Pb)[::-1]
    return A, B


def linear_route(robot, qa, qb, work, safe_mm: Optional[float], approach_mm: Optional[float]):
    """_route with the tool turned straight down at the safe points (the owner's sequence), else with the tool's own
    orientation kept up to the safe points and turned on the move across (a wrist that changes configuration when
    the tool turns straight down). Returns the first that passes, or (None, the first reason)."""
    if safe_mm is None or approach_mm is None:
        return None, "no safe height or approach distance entered (station or step safe_height_mm, approach_mm)"
    r1, why1 = _route(robot, qa, qb, work, safe_mm, approach_mm, True)
    if r1 is not None:
        return r1, ""
    r2, _ = _route(robot, qa, qb, work, safe_mm, approach_mm, False)
    return (r2, "") if r2 is not None else (None, why1)


def _route(robot, qa, qb, work, safe_mm: float, approach_mm: float, turn_down: bool):
    """Replace the joint move qa -> qb by linear moves (module text). Returns (route, reason): route = {"Q": (n, dof)
    joint samples from qa to qb inclusive, "recs": [(kind, q, pose or None)] the motions to post after qa, "legs":
    number of linear legs, "nA": samples of the start side after qa, "nm": samples inside the middle move, "k_mid":
    index in recs of the middle move}, or (None, why)."""
    from .analytic_ik import solve_path
    qa, qb = np.asarray(qa, float), np.asarray(qb, float)
    A, B = route_poses(robot, qa, qb, work, safe_mm, approach_mm, turn_down)
    jump = math.radians(ROUTE_JUMP_DEG)

    def chain(poses, q0):
        samples, ends = [], []
        for P0, P1 in zip(poses, poses[1:]):
            leg = _leg(P0, P1)
            samples.extend(leg)
            ends.append(len(samples) - 1)
        if not samples:
            return np.zeros((0, robot.dof)), [], True
        Q, ok = solve_path(robot, samples, q0)
        Q = np.asarray(Q, float).reshape(-1, robot.dof)
        good = all(ok) and float(np.max(np.abs(np.diff(np.vstack([q0[None], Q]), axis=0)))) <= jump
        return Q, [(ends[i], poses[i + 1]) for i in range(len(ends))], good

    QA, endsA, okA = chain(A, qa)
    if not okA:
        return None, "the retract and lift from the start has no continuous solution (out of reach or a branch change)"
    QBr, endsBr, okB = chain(B[::-1], qb)               # from the goal backwards: the goal's own configuration
    if not okB:
        return None, "the lift from the goal has no continuous solution (out of reach or a branch change)"
    QB = QBr[::-1]
    qsa = QA[-1] if len(QA) else qa
    qsb = QB[0] if len(QB) else qb
    recs = [("movel", QA[e], P) for e, P in endsA]
    # the middle: across at the safe height (linear), else a joint move between the safe points that keeps the rule
    mid = _leg(A[-1], B[0]) if (np.linalg.norm(A[-1] - B[0]) > 1e-12) else []
    Qm = np.zeros((0, robot.dof))
    if mid:
        Qm_, okm = solve_path(robot, mid, qsa)
        Qm_ = np.asarray(Qm_, float).reshape(-1, robot.dof)
        if all(okm) and float(np.max(np.abs(np.diff(np.vstack([qsa[None], Qm_]), axis=0)))) <= jump and \
                float(np.max(np.abs(Qm_[-1] - qsb))) < 1e-4:
            Qm = Qm_[:-1]
            recs.append(("movel", qsb, B[0]))
            if linear_breaks(A[-1][:3, :3], B[0][:3, :3]):
                return None, "the move across at the safe height turns the tool above horizontal"
        else:
            bad, worst, _ = joint_moves(robot, qsa[None], qsb[None])
            if bad[0]:
                return None, ("the safe points sit on different arm configurations and the joint move between them "
                              "turns the tool to {:.1f} deg from down".format(float(worst[0])))
            n = max(1, int(math.ceil(float(np.max(np.abs(qsb - qsa))) / math.radians(2.0))))
            Qm = np.array([qsa + (qsb - qsa) * t for t in np.linspace(0, 1, n + 1)[1:-1]]).reshape(-1, robot.dof)
            recs.append(("movej", qsb, None))
    elif float(np.max(np.abs(qsa - qsb))) > 1e-4:
        bad, worst, _ = joint_moves(robot, qsa[None], qsb[None])
        if bad[0]:
            return None, "the joint move at the safe point turns the tool to {:.1f} deg from down".format(
                float(worst[0]))
        recs.append(("movej", qsb, None))
    # B side legs (from the safe point down to the goal): targets are the B chain's samples
    nB = len(QB)
    for e, P in endsBr[::-1][1:]:    # the chain's leg ends in the goal-to-safe order, reversed: the forward targets
        recs.append(("movel", QB[nB - 1 - e], P))
    if len(B) > 1:
        recs.append(("movel", qb, B[-1]))
    # each leg by its role (exact): the first and the last leg along the tool axis keep the end's orientation (the
    # retract and the approach); a turn in place never turns further from straight down than its ends; every other
    # move (the transit) keeps the rule
    prevT = np.asarray(robot.tcp(qa), float)
    prevq = qa
    last = len(recs) - 1
    for i, (kind, q, P) in enumerate(recs):
        T = np.asarray(robot.tcp(q), float) if P is None else P
        if kind == "movel":
            moved = float(np.linalg.norm(T[:3, 3] - prevT[:3, 3])) > 1e-9
            turned = not _rot_close(T[:3, :3], prevT[:3, :3])
            if (i == 0 or i == last) and moved and not turned:
                pass                                         # the retract or the approach of a cut: inherited
            elif not moved:
                if turn_widens(prevT[:3, :3], T[:3, :3]):
                    return None, "a turn in place of the route turns the tool further than its ends"
            elif linear_breaks(prevT[:3, :3], T[:3, :3]):
                return None, "a linear leg of the route turns the tool above horizontal"
        elif joint_moves(robot, prevq[None], np.asarray(q)[None])[0][0]:
            return None, "a joint move of the route turns the tool above horizontal"
        prevT, prevq = T, np.asarray(q, float)
    Q = np.vstack([qa[None], QA.reshape(-1, robot.dof), Qm.reshape(-1, robot.dof), QB.reshape(-1, robot.dof),
                   qb[None]])
    return {"Q": Q, "recs": recs, "legs": sum(1 for r in recs if r[0] == "movel"), "nA": len(QA), "nm": len(Qm),
            "k_mid": len(endsA)}, ""
