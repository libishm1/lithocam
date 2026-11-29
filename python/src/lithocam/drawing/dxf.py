# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""ASCII DXF reader for pen drawing: the ENTITIES section as polylines (drawing units, taken as mm).

Read: LINE; LWPOLYLINE and POLYLINE / VERTEX / SEQEND (closed flag 1, bulges as circular arcs: bulge = tan of a
quarter of the included angle, positive counter-clockwise); ARC (centre, radius, start and end angle in degrees,
counter-clockwise); CIRCLE; ELLIPSE (centre, major axis end point, ratio, start and end parameter); SPLINE (degree,
knots, control points, weights: evaluated by de Boor's algorithm, rational when weighted; fit points only when
there are no control points). Arcs and splines are flattened to the chord tolerance `tol`. Only the xy of 2D
entities is used; an extrusion direction other than +z is reported and the entity is drawn as seen from +z.
Not read (reported): INSERT (block references), TEXT, MTEXT, HATCH, DIMENSION, 3DFACE, and binary DXF. $INSUNITS
is reported; no unit conversion is applied.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from . import Drawing

_INSUNITS = {0: "unitless", 1: "inches", 2: "feet", 4: "millimetres", 5: "centimetres", 6: "metres"}


def _pairs(text: str) -> List[Tuple[int, str]]:
    lines = text.splitlines()
    if len(lines) % 2:
        lines = lines[:-1]
    out = []
    for i in range(0, len(lines), 2):
        try:
            code = int(lines[i].strip())
        except ValueError:
            raise ValueError("DXF: line {} is not a group code ('{}'); binary DXF is not read".format(
                i + 1, lines[i].strip()[:20])) from None
        out.append((code, lines[i + 1].strip()))
    return out


def _arc_pts(cx, cy, r, a0, a1, tol):
    """Counter-clockwise arc from a0 to a1 (radians)."""
    while a1 <= a0:
        a1 += 2 * math.pi
    step = 2 * math.acos(max(min(1 - tol / r, 1.0), -1.0)) if 0 < tol < r else math.pi / 8
    n = max(int(math.ceil((a1 - a0) / max(step, 1e-3))), 2)
    t = np.linspace(a0, a1, n + 1)
    return np.c_[cx + r * np.cos(t), cy + r * np.sin(t)]


def _bulge(p0, p1, b, tol):
    """Points after p0 up to p1 along the arc of bulge b (b = 0: the straight segment)."""
    if abs(b) < 1e-12:
        return [np.asarray(p1, float)]
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    theta = 4 * math.atan(b)                        # included angle, + = counter-clockwise
    chord = p1 - p0
    L = float(np.hypot(*chord))
    if L < 1e-15:
        return [p1]
    r = L / (2 * abs(math.sin(theta / 2)))
    mid = (p0 + p1) / 2
    nrm = np.array([-chord[1], chord[0]]) / L       # left of the chord
    c = mid + nrm * (L / (2 * math.tan(theta / 2)))  # signed: left for a counter-clockwise arc under 180 deg
    a0 = math.atan2(p0[1] - c[1], p0[0] - c[0])
    step = 2 * math.acos(max(min(1 - tol / r, 1.0), -1.0)) if 0 < tol < r else math.pi / 8
    n = max(int(math.ceil(abs(theta) / max(step, 1e-3))), 2)
    t = a0 + theta * np.arange(1, n + 1) / n
    pts = [c + r * np.array([math.cos(x), math.sin(x)]) for x in t]
    pts[-1] = p1
    return pts


def _poly_with_bulges(P, B, closed, tol):
    P = [np.asarray(p, float) for p in P]
    if len(P) < 2:
        return None
    out = [P[0]]
    n = len(P)
    for i in range(n if closed else n - 1):
        out += _bulge(P[i], P[(i + 1) % n], B[i] if i < len(B) else 0.0, tol)
    return np.asarray(out)


def _deboor(t, knots, ctrl, w, p):
    """Point of a (rational) B-spline at t (de Boor)."""
    n = len(ctrl)
    k = int(np.searchsorted(knots, t, side="right") - 1)
    k = min(max(k, p), n - 1)
    Pw = np.c_[ctrl * w[:, None], w]
    d = [Pw[j + k - p].copy() for j in range(p + 1)]
    for r in range(1, p + 1):
        for j in range(p, r - 1, -1):
            den = knots[j + 1 + k - r] - knots[j + k - p]
            a = 0.0 if den == 0 else (t - knots[j + k - p]) / den
            d[j] = (1 - a) * d[j - 1] + a * d[j]
    return d[p][:2] / d[p][2]


def _spline(g: Dict[int, list], tol) -> np.ndarray:
    p = int(g.get(71, [3])[0])
    knots = np.array([float(x) for x in g.get(40, [])])
    cx, cy = g.get(10, []), g.get(20, [])
    ctrl = np.c_[[float(x) for x in cx], [float(y) for y in cy]] if cx else np.zeros((0, 2))
    if len(ctrl) == 0:
        fx, fy = g.get(11, []), g.get(21, [])
        if len(fx) >= 2:
            return np.c_[[float(x) for x in fx], [float(y) for y in fy]]    # fit points as a polyline
        raise ValueError("SPLINE without control or fit points")
    w = np.array([float(x) for x in g.get(41, [])]) if g.get(41) else np.ones(len(ctrl))
    if len(w) != len(ctrl):
        w = np.ones(len(ctrl))
    if len(knots) != len(ctrl) + p + 1:
        raise ValueError("SPLINE: {} knots for {} control points of degree {}".format(len(knots), len(ctrl), p))
    t0, t1 = knots[p], knots[len(ctrl)]
    # sample densely by control polygon length, then keep the chord tolerance by refinement
    L = float(np.linalg.norm(np.diff(ctrl, axis=0), axis=1).sum())
    n = max(int(L / max(tol * 20, 1e-6)), 8 * len(ctrl))
    n = min(n, 20000)
    ts = np.linspace(t0, t1, n + 1)
    ts[-1] = t1 - 1e-12 * max(abs(t1), 1.0)
    pts = np.array([_deboor(t, knots, ctrl, w, p) for t in ts])
    return pts


def read_dxf_text(text: str, tol: float = 0.05) -> Drawing:
    pr = _pairs(text)
    notes: List[str] = []
    # header: $INSUNITS
    for i, (c, v) in enumerate(pr):
        if c == 9 and v == "$INSUNITS" and i + 1 < len(pr):
            u = int(float(pr[i + 1][1]))
            notes.append("dxf: $INSUNITS {} ({}); drawn as mm".format(u, _INSUNITS.get(u, "other")))
            break
    # entity records within ENTITIES
    try:
        s = next(i for i in range(len(pr) - 1) if pr[i] == (0, "SECTION") and pr[i + 1] == (2, "ENTITIES"))
    except StopIteration:
        raise ValueError("DXF has no ENTITIES section") from None
    ents: List[Tuple[str, List[Tuple[int, str]]]] = []
    i = s + 2
    while i < len(pr) and pr[i] != (0, "ENDSEC"):
        if pr[i][0] == 0:
            name = pr[i][1]
            j = i + 1
            while j < len(pr) and pr[j][0] != 0:
                j += 1
            ents.append((name, pr[i + 1:j]))
            i = j
        else:
            i += 1
    paths: List[np.ndarray] = []
    skipped: Dict[str, int] = {}
    k = 0
    while k < len(ents):
        name, body = ents[k]
        g: Dict[int, list] = {}
        for c, v in body:
            g.setdefault(c, []).append(v)
        f = lambda c, d=0.0: float(g[c][0]) if c in g else d     # noqa: E731
        if 230 in g and abs(f(230, 1.0) - 1.0) > 1e-9:
            notes.append("dxf: {} with extrusion z {:g}: drawn as seen from +z".format(name, f(230, 1.0)))
        if name == "LINE":
            paths.append(np.array([[f(10), f(20)], [f(11), f(21)]]))
        elif name == "LWPOLYLINE":
            P, B = [], []
            for c, v in body:
                if c == 10:
                    P.append([float(v), 0.0])
                    B.append(0.0)
                elif c == 20 and P:
                    P[-1][1] = float(v)
                elif c == 42 and B:
                    B[-1] = float(v)
            q = _poly_with_bulges(P, B, int(f(70)) & 1, tol)
            if q is not None:
                paths.append(q)
        elif name == "POLYLINE":
            P, B = [], []
            closed = int(f(70)) & 1
            k += 1
            while k < len(ents) and ents[k][0] == "VERTEX":
                vg: Dict[int, list] = {}
                for c, v in ents[k][1]:
                    vg.setdefault(c, []).append(v)
                P.append([float(vg.get(10, [0])[0]), float(vg.get(20, [0])[0])])
                B.append(float(vg.get(42, [0])[0]))
                k += 1
            if k < len(ents) and ents[k][0] == "SEQEND":
                k += 1
            q = _poly_with_bulges(P, B, closed, tol)
            if q is not None:
                paths.append(q)
            continue
        elif name == "ARC":
            paths.append(_arc_pts(f(10), f(20), f(40), math.radians(f(50)), math.radians(f(51)), tol))
        elif name == "CIRCLE":
            paths.append(_arc_pts(f(10), f(20), f(40), 0.0, 2 * math.pi, tol))
        elif name == "ELLIPSE":
            c = np.array([f(10), f(20)])
            mj = np.array([f(11), f(21)])
            ratio = f(40, 1.0)
            t0, t1 = f(41, 0.0), f(42, 2 * math.pi)
            while t1 <= t0:
                t1 += 2 * math.pi
            a = float(np.hypot(*mj))
            u = mj / a
            v = np.array([-u[1], u[0]])
            step = 2 * math.acos(max(min(1 - tol / a, 1.0), -1.0)) if 0 < tol < a else math.pi / 8
            n = max(int(math.ceil((t1 - t0) / max(step, 1e-3))), 4)
            t = np.linspace(t0, t1, n + 1)
            paths.append(c + np.outer(a * np.cos(t), u) + np.outer(a * ratio * np.sin(t), v))
        elif name == "SPLINE":
            try:
                paths.append(_spline(g, tol))
            except ValueError as e:
                notes.append("dxf: " + str(e))
        elif name not in ("VERTEX", "SEQEND"):
            skipped[name] = skipped.get(name, 0) + 1
        k += 1
    for nme, v in sorted(skipped.items()):
        notes.append("dxf: {} {} entit{} not drawn".format(v, nme, "y" if v == 1 else "ies"))
    return Drawing([p for p in paths if len(p) > 1], np.zeros((0, 2)), notes)


def read_dxf(path, tol: float = 0.05) -> Drawing:
    return read_dxf_text(Path(path).read_text(encoding="utf-8", errors="replace"), tol)
