# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Lead-in and lead-out of a robot wire cut: the wire comes in from outside the stone along the plane of the first
ruling and leaves past the last, clear of the part and the stock by a distance the caller sets.

    res = leads(rulings, normals, stock_points, part_points, wire_radius, LeadRules(clearance=..., step=...,
                tol=...), closed=False, part_sdf=None)
    res.lead_in, res.lead_out      ((2, 3) ruling, normal) or None; res.refusal

Construction (the idea of lithocam.wiresaw_cnc's tangent leads, `_extend` and `_lead_clear`, carried to a straight
wire in 3D): the wire centre line of the first ruling (the ruling moved by the wire radius along its normal) moves
backwards along the sweep as the ruled surface continues: its midpoint along the step from the second ruling's
midpoint to the first's, its direction turned on at the same twist rate (linear extrapolation; on a plane or a
cylinder a pure translation in the plane of the first ruling, on a twisted face the wire stays near the face's
extension instead of cutting into its saddle), until the wire is clear of the stock by `clearance`: its distance from
the stock's convex hull (the stock as points: a box by its corners, a mesh by its vertices) is at least clearance +
wire radius. That distance is exact for a convex stock, computed in the plane normal to the wire (a line's distance
from a convex body is the distance of its projection). The lead-out does the same past the last ruling. A closed chain
leaves through its own lead-in slot (as a closed profile in lithocam.wiresaw_cnc).

Check: the band the wire sweeps along each lead is sampled every `step` along the lead (from one step on: the first
ruling itself is the cut) and every `step` along the wire within the stock's extent (the part lies inside the stock);
the step is made finer so that the margin below stays under tol. A point of the band lies within
m = sqrt((step / 2 (1 + span |turn|))^2 + (step / 2)^2) of a sample (span: half the wire length checked; turn: the
twist rate), so the band keeps wire radius - tol from the part when every sample keeps wire radius - tol + m, and
keeps clear of the fixture when every sample keeps wire radius + m. tol must lie in [0, wire radius). The part and
the fixture are signed distances (lithocam.wireplan._common.mesh_sdf, exact; cylinders, exact). The start of each
lead is clear of the stock box hull, which holds the stone present (a lower bound of the clearance to the stone).
With part sample points only (no part_sdf), the check is sampled and the result notes say it is not proven.
Refusals: `lead_gouges_part`, `lead_hits_fixture`, `lead_not_found` (no clear position within the reach of the search:
the stock is not convex around the ruling or the direction is degenerate).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from ._common import Refusal, _cross2, hull2, point_line_dist, unit


@dataclass
class LeadRules:
    """clearance: gap between the wire at the lead start and the stock or part; step: sampling of the lead for the
    part check; tol: allowance on the wire radius in that check. Model units; set by the caller."""
    clearance: float
    step: float
    tol: float

    def __post_init__(self):
        if self.clearance < 0 or not self.step > 0 or self.tol < 0:
            raise ValueError("LeadRules: clearance >= 0, step > 0, tol >= 0 must be stated")


@dataclass
class Lead:
    ruling: np.ndarray            # (2, 3) the wire's ruling at the lead start (part surface line, before kerf offset)
    normal: np.ndarray
    direction: np.ndarray         # unit, from the cut towards the lead start
    length: float


@dataclass
class LeadResult:
    lead_in: Optional[Lead]
    lead_out: Optional[Lead]
    closed: bool
    refusal: Optional[Refusal] = None
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        def one(L):
            return None if L is None else {"ruling": L.ruling.tolist(), "normal": L.normal.tolist(),
                                           "direction": L.direction.tolist(), "length": L.length}
        return {"lead_in": one(self.lead_in), "lead_out": one(self.lead_out), "closed": self.closed,
                "refusal": self.refusal.to_dict() if self.refusal else None, "notes": self.notes}


def _dist_poly(q: np.ndarray, H: np.ndarray) -> float:
    """Distance of a 2D point from a convex polygon (0 inside)."""
    if len(H) == 1:
        return float(np.linalg.norm(q - H[0]))
    inside = True
    best = math.inf
    for a, b in zip(H, np.roll(H, -1, axis=0)):
        e = b - a
        if _cross2(e, q - a) < 0:
            inside = False
        t = float(np.clip((q - a) @ e / max(float(e @ e), 1e-300), 0.0, 1.0))
        best = min(best, float(np.linalg.norm(q - (a + t * e))))
    return 0.0 if (inside and len(H) >= 3) else best


def line_hull_distance(c, d, stock_points) -> float:
    """Distance of the infinite line c + t d (d unit) from the convex hull of the stock points."""
    d = unit(d)
    a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = unit(np.cross(d, a))
    e2 = np.cross(d, e1)
    P = np.asarray(stock_points, float).reshape(-1, 3)
    H = hull2(np.c_[P @ e1, P @ e2])
    return _dist_poly(np.array([c @ e1, c @ e2]), H)


def _tracks(r, n, r_next):
    """The lead continues the sweep as the ruled surface does: the midpoint moves on along the step from the next
    ruling to this one (unit speed), and the wire direction turns on at the same rate (linear extrapolation of the
    twist; a plane or a cylinder does not twist). A single ruling goes out along its normal."""
    d, dn = unit(r[1] - r[0]), unit(r_next[1] - r_next[0])
    if dn @ d < 0:
        dn = -dn
    em = r.mean(axis=0) - r_next.mean(axis=0)
    L = float(np.linalg.norm(em))
    if L <= 1e-9 * max(float(np.linalg.norm(r.mean(axis=0))), 1.0):
        return n.copy(), np.zeros(3)
    return em / L, (d - dn) / L


def _line(r, n, mv, turn, s, wire_r):
    d = unit(r[1] - r[0])
    return r.mean(axis=0) + mv * s + n * wire_r, unit(d + turn * s)


def _one(r, n, r_next, stock_points, wire_r, rules: LeadRules):
    e0, e1 = _tracks(r, n, r_next)
    c0, _ = _line(r, n, e0, e1, 0.0, wire_r)
    need = rules.clearance + wire_r
    span = float(np.max(np.linalg.norm(np.asarray(stock_points, float) - c0, axis=1))) + need

    def f(s):
        c, d = _line(r, n, e0, e1, s, wire_r)
        return line_hull_distance(c, d, stock_points) - need
    t = unit(e0)
    if f(0.0) >= 0:
        return 0.0, t, (e0, e1)
    hi = None
    for s in np.linspace(0.0, 2 * span, 400)[1:]:
        if f(s) >= 0:
            hi = s
            break
    if hi is None:
        return None, t, (e0, e1)
    lo = hi - 2 * span / 399
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if f(mid) >= 0:
            hi = mid
        else:
            lo = mid
    return hi, t, (e0, e1)


def _margin(step: float, span: float, turn) -> float:
    return math.hypot(0.5 * step * (1.0 + span * float(np.linalg.norm(turn))), 0.5 * step)


def _gouge(r, n, tracks, length, wire_r, part_points, part_sdf, rules: LeadRules, span: float,
           fixture_sdf=None, stock_points=None) -> Optional[Tuple[str, float, float]]:
    """(what, at s, least distance) of the first sample that fails, or None (see the module text). The step is made
    finer when needed so that the margin stays below tol (the wire starts at exactly the wire radius from the cut
    face, so a margin above tol could never pass); with tol 0 the given step is kept and the start cannot pass."""
    e0, e1 = tracks
    k = math.sqrt((1.0 + span * float(np.linalg.norm(e1))) ** 2 + 1.0)
    step = rules.step if rules.tol <= 0 else min(rules.step, 0.9 * rules.tol * 2.0 / k)
    m = _margin(step, span, e1)
    need_part, need_fix = wire_r - rules.tol + m, wire_r + m
    for s in np.arange(step, length + 1e-9, step):
        cc, d = _line(r, n, e0, e1, s, wire_r)
        if stock_points is not None:          # the part lies in the stock: along the wire only the stock's extent
            t = (np.asarray(stock_points, float) - cc) @ d
            u = np.arange(float(t.min()) - step, float(t.max()) + step + 1e-9, step)
        else:
            u = np.arange(-span, span + 1e-9, step)
        P = cc + u[:, None] * d
        if part_sdf is not None:
            f = getattr(part_sdf, "capped_signed", None)
            dd = np.asarray(f(P, need_part + rules.step) if f is not None else part_sdf(P))
            if float(dd.min()) < need_part:
                return "part", float(s), float(dd.min())
        elif part_points is not None and len(part_points):
            dmin = float(point_line_dist(part_points, cc, d).min())
            if dmin < wire_r - rules.tol:
                return "part", float(s), dmin
        if fixture_sdf is not None:
            df = float(np.min(fixture_sdf(P)))
            if df < need_fix:
                return "fixture", float(s), df
    return None


def leads(rulings, normals, stock_points, part_points, wire_radius: float, rules: LeadRules, closed: bool = False,
          part_sdf: Optional[Callable] = None, fixture_sdf: Optional[Callable] = None) -> LeadResult:
    """See the module text. rulings (n, 2, 3) and normals (n, 3) of one group in sweep order (model units)."""
    if not 0 <= rules.tol < wire_radius:
        raise ValueError("lead tol {:g} must lie in [0, wire radius {:g})".format(rules.tol, wire_radius))
    R = np.asarray(rulings, float).reshape(-1, 2, 3)
    N = np.asarray(normals, float).reshape(-1, 3)
    if not len(R):
        return LeadResult(None, None, closed, Refusal("lead_not_found", "the group has no ruling"))
    span = float(np.max(np.ptp(np.asarray(stock_points, float).reshape(-1, 3), axis=0))) * 2
    out = []
    def nxt(order):                    # the first ruling along `order` that is not the same line as the end one
        for i in order[1:]:
            if np.linalg.norm(R[i].mean(axis=0) - R[order[0]].mean(axis=0)) > 1e-9 * max(span, 1.0):
                return R[i]
        return R[order[0]]
    idx = list(range(len(R)))
    ends = [(R[0], N[0], nxt(idx))]
    if not closed:
        ends.append((R[-1], N[-1], nxt(idx[::-1])))
    for k, (r, n, rn) in enumerate(ends):
        s, t, tracks = _one(r, unit(n), rn, stock_points, wire_radius, rules)
        if s is None:
            return LeadResult(None, None, closed, Refusal(
                "lead_not_found", "no position clear of the stock by {:g} found {} the cut".format(
                    rules.clearance, "before" if k == 0 else "after")))
        g = _gouge(r, unit(n), tracks, s, wire_radius, part_points, part_sdf, rules, span, fixture_sdf,
                   stock_points)
        if g is not None:
            what, at, dist = g
            code = "lead_gouges_part" if what == "part" else "lead_hits_fixture"
            return LeadResult(None, None, closed, Refusal(
                code, "the lead-{} comes within {:.3g} of the {} {:.4g} from the {} ruling".format(
                    "in" if k == 0 else "out", dist, "part" if what == "part" else "table or pedestal", at,
                    "first" if k == 0 else "last"), {"at": at, "distance": dist}))
        c, d = _line(r, unit(n), tracks[0], tracks[1], s, 0.0)
        h = float(np.linalg.norm(r[1] - r[0])) / 2
        out.append(Lead(np.array([c - d * h, c + d * h]), unit(n), t, float(s)))
    notes = []
    if part_sdf is None:
        notes.append("part checked against sample points only: not proven, a crossing between samples is not seen")
    if fixture_sdf is None:
        notes.append("fixture not checked along the leads")
    if closed:
        notes.append("closed chain: the wire leaves through its lead-in slot")
        out.append(out[0])
    return LeadResult(out[0], out[1], closed, None, notes)
