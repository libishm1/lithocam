# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
# Source: Frahan.StonePack.Core/Packing/TwoD/ContactNfpHoleNester.cs (the general exact-NFP engine). The C# runs on
# Clipper2 (BSL-1.0); this port runs the same Minkowski sums and booleans on pyclipper (MIT wrapper of Clipper 6.4,
# Boost Software License 1.0), an optional dependency: pip install pyclipper.
"""Slab nesting into holes: hole-aware exact no-fit-polygon bottom-left-fill (NFP-BLF) of 2D parts on a slab.

  NFP(part, obstacle)  = obstacle (+) reflect(part)              (Minkowski sum; the no-fit region of the reference)
  IFP(part, container) = intersection over hull(part) vertices v of (container - v)
  feasible(part)       = IFP(part, sheet) minus the union of NFP(part, placed_j) and NFP(part, sheet_hole_l)
The placement is the bottom-left vertex of the feasible region (Burke et al. 2006, doi:10.1287/opre.1060.0293;
NFP tutorial: Bennell and Oliveira 2008, doi:10.1016/j.ejor.2006.11.038). Lean lean/Lithocam/Nfp.lean proves the
core: a translation outside A - B leaves the parts disjoint (nfp_separation).

Two capabilities on top of plain BLF:
  contact-adaptive rotations  {0, 90, 180, 270} plus edge alignments a(host edge) - a(part edge) over the longest
                              edges of the sheet and of the last placed part, so a part can sit flush on a wall;
  part-in-part-hole nesting   parts with holes are placed first; small parts are then nested into their holes
                              (smallest first) through IFP(part, hole); the rest is placed by NFP-BLF.

The NFP is a pruning device only. Every candidate passes a compound gate on the true geometry: (1) boolean overlap
area under 1e-4 x part area; (2) penetration depth by probes (vertices, edge midpoints, area centroid) against the
other loop's boundary plus proper edge crossings, under eps_depth = max(2 x snap grid, 1e-6 sqrt(part area));
(3) one micro-retreat along the measured penetration vector. Validate() re-runs the gate path-independently.

Spacing (the saw kerf between parts): each part is inflated by `spacing` (mitre offset) before its NFP and checks,
so neighbours and the sheet edge stay at least `spacing` apart.

Not ported (Frahan has them): the all-rectangle shelf fast path, the native batched NFP lane, boundary-hug mode.
Engine space: coordinates x 1000, snapped to a 0.01 grid (= 1e-5 caller units), as in the C#.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

Loop = List[Tuple[float, float]]
SCALE = 1000.0
_INT = 100.0                         # engine units -> Clipper integers (snap grid 0.01 engine units)
_EPS = 1e-6
SNAP = 0.01
DEPTH_FLOOR = 2 * SNAP
DEPTH_REL = 1e-6
VERIFY_REL = 1e-4
MAX_CANDIDATES = 32


def _pc():
    try:
        import pyclipper
    except ImportError as e:                                      # pragma: no cover
        raise ImportError("lithocam.stoneplan.nest needs pyclipper (pip install pyclipper; MIT, Clipper is "
                          "Boost-licensed)") from e
    return pyclipper


@dataclass
class Part:
    outer: Sequence[Tuple[float, float]]
    holes: Sequence[Sequence[Tuple[float, float]]] = ()


@dataclass
class Placement:
    part: int
    angle: float                     # rad, about the caller's origin
    tx: float
    ty: float
    nested: bool = False
    host: int = -1
    host_hole: int = -1
    sheet: int = 0
    outer: Loop = field(default_factory=list)   # the placed outline in caller units


@dataclass
class NestResult:
    placements: List[Placement]
    valid: bool
    used_area: float
    density: float
    holes_filled: int
    elapsed_ms: float
    note: str = ""

    @property
    def placed(self) -> int:
        return len(self.placements)


# ------------------------------------------------------------------ Clipper wrappers (engine-space floats)
def _toi(loop) -> List[List[int]]:
    return [[int(round(x * _INT)), int(round(y * _INT))] for x, y in loop]


def _tof(paths) -> List[Loop]:
    return [[(x / _INT, y / _INT) for x, y in p] for p in paths if len(p) >= 3]


def _boolean(subj: Sequence[Loop], clip: Sequence[Loop], op: str) -> List[Loop]:
    pc = _pc()
    c = pc.Pyclipper()
    subj = [s for s in subj if len(s) >= 3]
    clip = [s for s in clip if len(s) >= 3]
    if not subj:
        return []
    c.AddPaths([_toi(s) for s in subj], pc.PT_SUBJECT, True)
    if clip:
        c.AddPaths([_toi(s) for s in clip], pc.PT_CLIP, True)
    ct = {"union": pc.CT_UNION, "difference": pc.CT_DIFFERENCE, "intersection": pc.CT_INTERSECTION}[op]
    try:
        return _tof(c.Execute(ct, pc.PFT_NONZERO, pc.PFT_NONZERO))
    except pc.ClipperException:
        return []


def _intersect_area(a: Loop, b: Loop) -> float:
    return sum(abs(signed_area(x)) for x in _boolean([a], [b], "intersection"))


def _minkowski(pattern: Loop, path: Loop) -> List[Loop]:
    if len(pattern) < 3 or len(path) < 3:
        return []
    return _tof(_pc().MinkowskiSum(_toi(pattern), _toi(path), True))


def _inflate(loop: Loop, d: float) -> Loop:
    pc = _pc()
    o = pc.PyclipperOffset(4.0)
    o.AddPath(_toi(loop), pc.JT_MITER, pc.ET_CLOSEDPOLYGON)
    r = _tof(o.Execute(d * _INT))
    return max(r, key=lambda q: abs(signed_area(q))) if r else list(loop)


# ------------------------------------------------------------------ geometry helpers
def signed_area(p) -> float:
    a = 0.0
    n = len(p)
    for i in range(n):
        (x0, y0), (x1, y1) = p[i], p[(i + 1) % n]
        a += x0 * y1 - x1 * y0
    return a / 2.0


def _bbox(p):
    P = np.asarray(p, dtype=float)
    return float(P[:, 0].min()), float(P[:, 1].min()), float(P[:, 0].max()), float(P[:, 1].max())


def _rotate(p, a) -> Loop:
    c, s = math.cos(a), math.sin(a)
    return [(x * c - y * s, x * s + y * c) for x, y in p]


def _translate(p, tx, ty) -> Loop:
    return [(x + tx, y + ty) for x, y in p]


def _norm(a: float) -> float:
    a %= 2 * math.pi
    return a + 2 * math.pi if a < 0 else a


def _hull(pts) -> Loop:
    p = sorted(set((float(x), float(y)) for x, y in pts))
    if len(p) < 3:
        return p

    def cr(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lo, hi = [], []
    for q in p:
        while len(lo) >= 2 and cr(lo[-2], lo[-1], q) <= 0:
            lo.pop()
        lo.append(q)
    for q in reversed(p):
        while len(hi) >= 2 and cr(hi[-2], hi[-1], q) <= 0:
            hi.pop()
        hi.append(q)
    return lo[:-1] + hi[:-1]


def _inner_fit(part: Loop, container: Loop) -> List[Loop]:
    ifp = [list(container)]
    for vx, vy in _hull(part):
        ifp = _boolean(ifp, [[(x - vx, y - vy) for x, y in container]], "intersection")
        if not ifp:
            break
    return ifp


def _longest_edge_angles(poly, count) -> List[float]:
    e = []
    n = len(poly)
    for i in range(n):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % n]
        e.append(((x1 - x0) ** 2 + (y1 - y0) ** 2, math.atan2(y1 - y0, x1 - x0)))
    e.sort(key=lambda t: -t[0])
    return [a for _, a in e[:max(1, count)]]


def _contact_angles(part, host, count):
    for a in (0.0, math.pi / 2, math.pi, 3 * math.pi / 2):
        yield a
    for ha in _longest_edge_angles(host, count):
        for pa in _longest_edge_angles(part, count):
            yield _norm(ha - pa)
            yield _norm(ha - pa + math.pi)


def _rotation_set(part, sheet, placed, base, contact) -> List[float]:
    budget = max(4, max(1, base) + 4 + 2 * max(0, contact))
    out: List[float] = []

    def add(a):
        if len(out) >= budget:
            return
        a = _norm(a)
        if all(abs(x - a) >= 1e-4 for x in out):
            out.append(a)

    for r in range(max(1, base)):
        add(2 * math.pi * r / max(1, base))
    for a in _contact_angles(part, sheet, contact):
        if len(out) >= budget:
            break
        add(a)
    if placed:
        for a in _contact_angles(part, placed[-1], contact):
            if len(out) >= budget:
                break
            add(a)
    return out


def _rot_signature(rot) -> Tuple[int, ...]:
    mx, my, _, _ = _bbox(rot)
    return tuple(sorted(int(round((x - mx) * 1000.0)) * 2147483647 + int(round((y - my) * 1000.0)) for x, y in rot))


def _simplify(p: Loop, tol: float) -> Loop:
    """Closed-loop Ramer-Douglas-Peucker, for NFP inputs only."""
    n = len(p)
    if n <= 8 or tol <= 0:
        return p
    keep = [False] * n
    keep[0] = keep[n // 2] = True

    def mark(a, b):
        if b - a < 2:
            return
        pa, pb = p[a], p[b % n]
        dx, dy = pb[0] - pa[0], pb[1] - pa[1]
        L = math.hypot(dx, dy)
        worst, wd = -1, tol
        for i in range(a + 1, b):
            d = (math.hypot(p[i][0] - pa[0], p[i][1] - pa[1]) if L < _EPS
                 else abs(dx * (pa[1] - p[i][1]) - (pa[0] - p[i][0]) * dy) / L)
            if d > wd:
                wd, worst = d, i
        if worst < 0:
            return
        keep[worst] = True
        mark(a, worst)
        mark(worst, b)

    mark(0, n // 2)
    mark(n // 2, n)
    r = [p[i] for i in range(n) if keep[i]]
    return r if len(r) >= 3 else p


def _simplify_tol(p) -> float:
    x0, y0, x1, y1 = _bbox(p)
    return 2e-3 * math.hypot(x1 - x0, y1 - y0)


def _ordered_vertices(loops, cap):
    allv = sorted((v for l in loops for v in l), key=lambda v: (v[1], v[0]))
    return allv[:cap]


# ------------------------------------------------------------------ depth gate
def _depth_tol(area: float) -> float:
    return max(DEPTH_FLOOR, DEPTH_REL * math.sqrt(max(area, 0.0)))


def _probes(p):
    n = len(p)
    for i in range(n):
        yield p[i]
        q = p[(i + 1) % n]
        yield ((p[i][0] + q[0]) / 2, (p[i][1] + q[1]) / 2)
    sa = cx = cy = 0.0
    for i in range(n):
        (x0, y0), (x1, y1) = p[i], p[(i + 1) % n]
        w = x0 * y1 - x1 * y0
        sa += w
        cx += (x0 + x1) * w
        cy += (y0 + y1) * w
    if abs(sa) > _EPS:
        yield (cx / (3 * sa), cy / (3 * sa))


def point_in_loop(x, y, poly) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        (xi, yi), (xj, yj) = poly[i], poly[j]
        if (yi > y) != (yj > y) and x < xj + (y - yj) * (xi - xj) / (yi - yj):
            inside = not inside
        j = i
    return inside


def _dist_boundary(x, y, poly):
    best, q = float("inf"), (x, y)
    n = len(poly)
    for i in range(n):
        (ax, ay), (bx, by) = poly[i], poly[(i + 1) % n]
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        t = 0.0 if l2 < 1e-24 else min(1.0, max(0.0, ((x - ax) * dx + (y - ay) * dy) / l2))
        cx, cy = ax + t * dx, ay + t * dy
        d = math.hypot(x - cx, y - cy)
        if d < best:
            best, q = d, (cx, cy)
    return best, q


def _cz(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _max_cross(A, B) -> float:
    best = 0.0
    na, nb = len(A), len(B)
    for i in range(na):
        a1, a2 = A[i], A[(i + 1) % na]
        for j in range(nb):
            b1, b2 = B[j], B[(j + 1) % nb]
            if (max(b1[0], b2[0]) < min(a1[0], a2[0]) or min(b1[0], b2[0]) > max(a1[0], a2[0]) or
                    max(b1[1], b2[1]) < min(a1[1], a2[1]) or min(b1[1], b2[1]) > max(a1[1], a2[1])):
                continue
            d1, d2 = _cz(b1, b2, a1), _cz(b1, b2, a2)
            if not ((d1 > 0 > d2) or (d1 < 0 < d2)):
                continue
            d3, d4 = _cz(a1, a2, b1), _cz(a1, a2, b2)
            if not ((d3 > 0 > d4) or (d3 < 0 < d4)):
                continue
            la, lb = math.hypot(a2[0] - a1[0], a2[1] - a1[1]), math.hypot(b2[0] - b1[0], b2[1] - b1[1])
            if la < 1e-12 or lb < 1e-12:
                continue
            best = max(best, min(min(abs(d1), abs(d2)) / lb, min(abs(d3), abs(d4)) / la))
    return best


def penetration_depth(A, B) -> Tuple[float, float, float]:
    """Depth of A into B (and B into A) and the push vector that moves A out."""
    depth, px, py = 0.0, 0.0, 0.0
    for x, y in _probes(A):
        if point_in_loop(x, y, B):
            d, q = _dist_boundary(x, y, B)
            if d > depth:
                depth, px, py = d, q[0] - x, q[1] - y
    for x, y in _probes(B):
        if point_in_loop(x, y, A):
            d, q = _dist_boundary(x, y, A)
            if d > depth:
                depth, px, py = d, x - q[0], y - q[1]
    return max(depth, _max_cross(A, B)), px, py


def outside_depth(A, C) -> Tuple[float, float, float]:
    """How far A sticks out of container C, and the vector that pulls it back."""
    depth, px, py = 0.0, 0.0, 0.0
    for x, y in _probes(A):
        if not point_in_loop(x, y, C):
            d, q = _dist_boundary(x, y, C)
            if d > depth:
                depth, px, py = d, q[0] - x, q[1] - y
    return max(depth, _max_cross(A, C)), px, py


def _candidate_ok(loop, sheet, holes, placed):
    a = abs(signed_area(loop))
    tol_a = VERIFY_REL * a + _EPS
    dt = _depth_tol(a)
    if _intersect_area(loop, sheet) < a - tol_a:
        return False, 0.0, 0.0, 0.0
    d, sx, sy = outside_depth(loop, sheet)
    if d > dt:
        return False, d, sx, sy
    x0, y0, x1, y1 = _bbox(loop)
    hsum = 0.0
    for q in holes:
        qx0, qy0, qx1, qy1 = _bbox(q)
        if qx1 < x0 or qx0 > x1 or qy1 < y0 or qy0 > y1:
            continue
        hsum += _intersect_area(loop, q)
        if hsum > tol_a:
            return False, 0.0, 0.0, 0.0
        d, hx, hy = penetration_depth(loop, q)
        if d > dt:
            return False, d, hx, hy
    for m in placed:
        mx0, my0, mx1, my1 = _bbox(m)
        if mx1 < x0 or mx0 > x1 or my1 < y0 or my0 > y1:
            continue
        d, ox, oy = penetration_depth(loop, m)
        if d > dt:
            return False, d, ox, oy
    return True, 0.0, 0.0, 0.0


def _nest_ok(loop, hole, co):
    a = abs(signed_area(loop))
    tol_a = VERIFY_REL * a + _EPS
    dt = _depth_tol(a)
    if _intersect_area(loop, hole) < a - tol_a:
        return False, 0.0, 0.0, 0.0
    d, sx, sy = outside_depth(loop, hole)
    if d > dt:
        return False, d, sx, sy
    for c in co:
        if _intersect_area(loop, c) > tol_a:
            return False, 0.0, 0.0, 0.0
        d, ox, oy = penetration_depth(loop, c)
        if d > dt:
            return False, d, ox, oy
    return True, 0.0, 0.0, 0.0


def _verified(check, rot, tx, ty):
    ok, d, px, py = check(_translate(rot, tx, ty))
    if ok:
        return True, tx, ty
    L = math.hypot(px, py)
    if d <= 0 or L < _EPS:
        return False, tx, ty
    k = (L + SNAP) / L
    ntx, nty = tx + px * k, ty + py * k
    if check(_translate(rot, ntx, nty))[0]:
        return True, ntx, nty
    return False, tx, ty


# ------------------------------------------------------------------ placement
def _place_outer(pi, part: Part, sheet, holes, placed, spacing, base_rot, contact_rot, cache):
    best, by, bx = None, float("inf"), float("inf")
    seen = set()
    for ang in _rotation_set(part.outer, sheet, placed, base_rot, contact_rot):
        rot = _rotate(part.outer, ang)
        sig = _rot_signature(rot)
        if sig in seen:
            continue
        seen.add(sig)
        if spacing > 0:
            rot = _inflate(rot, spacing)
        refl = [(-x, -y) for x, y in rot]
        feas = _inner_fit(rot, sheet)
        if not feas:
            continue
        fx0 = min(x for l in feas for x, _ in l)
        fy0 = min(y for l in feas for _, y in l)
        fx1 = max(x for l in feas for x, _ in l)
        fy1 = max(y for l in feas for _, y in l)
        rx0, ry0, rx1, ry1 = _bbox(rot)
        rs = _simplify(refl, _simplify_tol(rot))
        obst: List[Loop] = []
        for hi, q in enumerate(holes):
            key = (hi, sig)
            if key not in cache:
                cache[key] = _minkowski(_simplify(list(q), _simplify_tol(q)), rs)
            obst += cache[key]
        for mi, m in enumerate(placed):
            mx0, my0, mx1, my1 = _bbox(m)
            if (mx1 - rx0 < fx0 - _EPS or mx0 - rx1 > fx1 + _EPS or my1 - ry0 < fy0 - _EPS or
                    my0 - ry1 > fy1 + _EPS):
                continue
            key = (len(holes) + mi, sig)
            if key not in cache:
                cache[key] = _minkowski(_simplify(m, _simplify_tol(m)), rs)
            obst += cache[key]
        if obst:
            feas = _boolean(feas, _boolean(obst, [], "union"), "difference")
        if not feas:
            continue
        check = lambda L: _candidate_ok(L, sheet, holes, placed)  # noqa: E731
        for tx, ty in _ordered_vertices(feas, max(MAX_CANDIDATES, 16 + 4 * len(placed))):
            if ty > by + _EPS:
                break
            if abs(ty - by) <= _EPS and tx >= bx - _EPS:
                continue
            ok, atx, aty = _verified(check, rot, tx, ty)
            if not ok or aty > by + _EPS or (abs(aty - by) <= _EPS and atx >= bx - _EPS):
                continue
            by, bx = aty, atx
            best = Placement(pi, ang, atx, aty, outer=_translate(_rotate(part.outer, ang), atx, aty))
            break
    return best


def _nest_in_hole(si, small: Part, placements, placed_holes, spacing, contact_rot):
    best, by, bx, host, hidx = None, float("inf"), float("inf"), -1, -1
    area = abs(signed_area(small.outer))
    for h, pl in enumerate(placements):
        hl = placed_holes[h]
        if not hl:
            continue
        for k, hole in enumerate(hl):
            if abs(signed_area(hole)) < area + _EPS:
                continue
            co = [q.outer for q in placements if q.nested and q.host == pl.part and q.host_hole == k]
            for ang in _contact_angles(small.outer, hole, contact_rot):
                rot = _rotate(small.outer, ang)
                if spacing > 0:
                    rot = _inflate(rot, spacing)
                feas = _inner_fit(rot, hole)
                if not feas:
                    continue
                refl = [(-x, -y) for x, y in rot]
                for c in co:
                    feas = _boolean(feas, _minkowski(c, refl), "difference")
                if not feas:
                    continue
                check = lambda L: _nest_ok(L, hole, co)  # noqa: E731
                for tx, ty in _ordered_vertices(feas, MAX_CANDIDATES):
                    if ty > by + _EPS:
                        break
                    if abs(ty - by) <= _EPS and tx >= bx - _EPS:
                        continue
                    ok, atx, aty = _verified(check, rot, tx, ty)
                    if not ok or aty > by + _EPS or (abs(aty - by) <= _EPS and atx >= bx - _EPS):
                        continue
                    by, bx, host, hidx = aty, atx, pl.part, k
                    best = Placement(si, ang, atx, aty, True, host, hidx,
                                     outer=_translate(_rotate(small.outer, ang), atx, aty))
                    break
    return best


def _order(parts: Sequence[Part], order_id: int) -> List[int]:
    def key(p):
        x0, y0, x1, y1 = _bbox(p.outer)
        return {1: max(x1, y1), 2: x1, 3: y1}.get(order_id, abs(signed_area(p.outer)))
    keys = [key(p) for p in parts]
    return sorted(range(len(parts)), key=lambda i: (-keys[i], i))


def _pack_general(sheet, holes, parts, spacing, base_rot, contact_rot, order):
    placements: List[Placement] = []
    placed: List[Loop] = []
    placed_holes: List[Optional[List[Loop]]] = []
    consumed = [False] * len(parts)
    cache: Dict = {}
    filled = 0

    def commit(pl):
        placed.append(pl.outer)
        p = parts[pl.part]
        placed_holes.append([_translate(_rotate(h, pl.angle), pl.tx, pl.ty) for h in p.holes] if p.holes else None)
        placements.append(pl)
        consumed[pl.part] = True

    hosts = [i for i in order if parts[i].holes]
    others = [i for i in order if not parts[i].holes]
    for i in hosts:
        pl = _place_outer(i, parts[i], sheet, holes, placed, spacing, base_rot, contact_rot, cache)
        if pl:
            commit(pl)
    for i in reversed(others):
        if consumed[i]:
            continue
        pl = _nest_in_hole(i, parts[i], placements, placed_holes, spacing, contact_rot)
        if pl:
            commit(pl)
            filled += 1
    for i in others:
        if consumed[i]:
            continue
        pl = _place_outer(i, parts[i], sheet, holes, placed, spacing, base_rot, contact_rot, cache)
        if pl:
            commit(pl)
    return placements, filled


def _validate(placements, parts, sheet, holes) -> Tuple[bool, float, str]:
    used = 0.0
    outers, ids, nested = [], [], []
    for pl in placements:
        o = pl.outer
        a = abs(signed_area(o))
        ta, dt = 1e-3 * a + _EPS, _depth_tol(a)
        if _intersect_area(o, sheet) < a - ta:
            return False, used, "part {} outside the sheet".format(pl.part)
        if outside_depth(o, sheet)[0] > dt:
            return False, used, "part {} pierces the sheet boundary".format(pl.part)
        if pl.nested:
            host = next((q for q in placements if q.part == pl.host), None)
            if host is None or not parts[pl.host].holes or not 0 <= pl.host_hole < len(parts[pl.host].holes):
                return False, used, "nested part {} has no host hole".format(pl.part)
            hw = _translate(_rotate(parts[pl.host].holes[pl.host_hole], host.angle), host.tx, host.ty)
            if outside_depth(o, hw)[0] > dt:
                return False, used, "nested part {} pierces its host hole".format(pl.part)
            for m in nested:
                if _intersect_area(o, m) > ta or penetration_depth(o, m)[0] > dt:
                    return False, used, "nested part {} overlaps another nested part".format(pl.part)
            nested.append(o)
        else:
            hs = 0.0
            for q in holes:
                hs += _intersect_area(o, q)
                if hs > ta or penetration_depth(o, q)[0] > dt:
                    return False, used, "part {} overlaps a sheet defect".format(pl.part)
            for m in outers:
                if _intersect_area(o, m) > ta or penetration_depth(o, m)[0] > dt:
                    return False, used, "part {} overlaps another part".format(pl.part)
            outers.append(o)
            ids.append(pl.part)
        used += a
    for pl in placements:
        if not pl.nested:
            continue
        a = abs(signed_area(pl.outer))
        for m, i in zip(outers, ids):
            if i != pl.host and (_intersect_area(pl.outer, m) > 1e-3 * a + _EPS or
                                 penetration_depth(pl.outer, m)[0] > _depth_tol(a)):
                return False, used, "nested part {} overlaps non-host part {}".format(pl.part, i)
    return True, used, ""


def pack(sheet_outer, parts: Sequence[Part], sheet_holes=(), spacing: float = 0.0, base_rotations: int = 4,
         contact_rotations: int = 6, orders: int = 1) -> NestResult:
    """Nest parts (outer loop + optional holes, caller units) on one sheet with optional defect holes. orders > 1
    tries up to 4 deterministic part orders (area, largest dimension, width, height; descending) and keeps the best
    valid layout (most parts, then density, then the tightest bounding box)."""
    t0 = time.perf_counter()
    sheet = [(x * SCALE, y * SCALE) for x, y in sheet_outer]
    holes = [[(x * SCALE, y * SCALE) for x, y in h] for h in sheet_holes]
    if len(sheet) < 3:
        raise ValueError("the sheet outline needs at least 3 points")
    norm, offs = [], []
    for p in parts:
        so = [(x * SCALE, y * SCALE) for x, y in p.outer]
        if len(so) < 3:
            raise ValueError("every part outline needs at least 3 points")
        bx, by, _, _ = _bbox(so)
        norm.append(Part(_translate(so, -bx, -by),
                         [_translate([(x * SCALE, y * SCALE) for x, y in h], -bx, -by) for h in p.holes]))
        offs.append((bx, by))
    net = max(_EPS, abs(signed_area(sheet)) - sum(abs(signed_area(h)) for h in holes))
    best = None
    for oi in range(max(1, min(4, int(orders)))):
        pls, filled = _pack_general(sheet, holes, norm, spacing * SCALE, base_rotations, contact_rotations,
                                    _order(norm, oi))
        ok, used, note = _validate(pls, norm, sheet, holes)
        diag = 0.0
        if pls:
            P = np.asarray([v for q in pls for v in q.outer])
            diag = float(np.hypot(*(P.max(0) - P.min(0))))
        key = (ok, len(pls), used / net, -diag)
        if best is None or key > best[0]:
            best = (key, pls, filled, ok, used, note)
    _, pls, filled, ok, used, note = best
    out = []
    for pl in pls:
        bx, by = offs[pl.part]
        c, s = math.cos(pl.angle), math.sin(pl.angle)
        out.append(Placement(pl.part, pl.angle, (pl.tx - (c * bx - s * by)) / SCALE, (pl.ty - (s * bx + c * by)) / SCALE,
                             pl.nested, pl.host, pl.host_hole, 0, [(x / SCALE, y / SCALE) for x, y in pl.outer]))
    return NestResult(out, ok, used / SCALE ** 2, used / net, filled, (time.perf_counter() - t0) * 1e3, note)


def pack_sheets(sheets: Sequence[Tuple[Sequence, Sequence]], parts: Sequence[Part], **kw) -> NestResult:
    """Greedy overflow over several sheets [(outer, holes), ...]: fill sheet 0, carry the rest to sheet 1, ..."""
    left = list(range(len(parts)))
    allp: List[Placement] = []
    valid, used, area, filled, ms = True, 0.0, 0.0, 0, 0.0
    for si, (outer, holes) in enumerate(sheets):
        if not left:
            break
        r = pack(outer, [parts[i] for i in left], holes, **kw)
        valid &= r.valid
        used += r.used_area
        area += abs(signed_area(outer)) - sum(abs(signed_area(h)) for h in holes)
        filled += r.holes_filled
        ms += r.elapsed_ms
        done = set()
        for pl in r.placements:
            pl.part, pl.sheet = left[pl.part], si
            if pl.host >= 0:
                pl.host = left[pl.host]
            done.add(pl.part)
            allp.append(pl)
        left = [i for i in left if i not in done]
    return NestResult(allp, valid, used, used / area if area > 0 else 0.0, filled, ms)


def placed_outline(part: Part, pl: Placement) -> Loop:
    """The part's outline in caller units at a placement (R(angle) p + t)."""
    return _translate(_rotate(part.outer, pl.angle), pl.tx, pl.ty)
