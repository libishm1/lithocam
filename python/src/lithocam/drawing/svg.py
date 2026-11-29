# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""SVG reader for pen drawing: every shape becomes polylines (mm, y up).

Read: path (M L H V C S Q T A Z, absolute and relative, implicit repeats), line, polyline, polygon, rect (with rx,
ry), circle, ellipse; the transform attribute (matrix, translate, scale, rotate with a centre, skewX, skewY) nested
through groups. Curves are flattened to the chord tolerance `tol` (mm): Beziers by recursive subdivision until the
control points lie within tol of the chord, elliptical arcs by the endpoint-to-centre conversion of the SVG 1.1
specification (appendix F.6.5) and an angle step from the sagitta. Not read (reported in Drawing.notes): text, use,
image, clipping, masks, stroke widths, fills (a fill can be hatched with hatch.hatch_polygon).

Units: the root width / height with a unit (mm, cm, in, pt, pc, px at 96 per inch) and the viewBox give mm per user
unit; without them a user unit is taken as 1 mm (or `unit_mm`). SVG y runs down; the result has y up (flipped about
the viewBox or drawing height), so the drawing reads the same on the surface as on screen.
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Optional

import numpy as np

from . import Drawing

_UNITS = {"mm": 1.0, "cm": 10.0, "in": 25.4, "pt": 25.4 / 72, "pc": 25.4 / 6, "px": 25.4 / 96, "": None}
_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_CMD = re.compile(r"([MmLlHhVvCcSsQqTtAaZz])|([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)")


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _length(s: Optional[str]):
    if s is None:
        return None, None
    m = re.match(r"\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*([a-z%]*)", s)
    if not m:
        return None, None
    return float(m.group(1)), m.group(2)


def parse_transform(text: Optional[str]) -> np.ndarray:
    """3x3 matrix of an SVG transform list (applied right to left, as SVG composes them)."""
    M = np.eye(3)
    if not text:
        return M
    for name, args in re.findall(r"(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)", text):
        v = [float(x) for x in _NUM.findall(args)]
        T = np.eye(3)
        if name == "matrix" and len(v) == 6:
            T[:2, :] = [[v[0], v[2], v[4]], [v[1], v[3], v[5]]]
        elif name == "translate" and v:
            T[0, 2], T[1, 2] = v[0], (v[1] if len(v) > 1 else 0.0)
        elif name == "scale" and v:
            T[0, 0], T[1, 1] = v[0], (v[1] if len(v) > 1 else v[0])
        elif name == "rotate" and v:
            a = math.radians(v[0])
            R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
            if len(v) >= 3:
                A, B = np.eye(3), np.eye(3)
                A[:2, 2], B[:2, 2] = [v[1], v[2]], [-v[1], -v[2]]
                R = A @ R @ B
            T = R
        elif name == "skewX" and v:
            T[0, 1] = math.tan(math.radians(v[0]))
        elif name == "skewY" and v:
            T[1, 0] = math.tan(math.radians(v[0]))
        else:
            raise ValueError("bad SVG transform '{}({})'".format(name, args))
        M = M @ T
    return M


def _cubic(p0, p1, p2, p3, tol, depth=0) -> List[np.ndarray]:
    """Points after p0 up to p3 of a cubic Bezier, flat within tol."""
    d = p3 - p0
    L = float(np.hypot(*d))
    if L > 1e-12:
        e1, e2 = p1 - p0, p2 - p0
        dist = max(abs(d[0] * e1[1] - d[1] * e1[0]), abs(d[0] * e2[1] - d[1] * e2[0])) / L
    else:
        dist = max(np.hypot(*(p1 - p0)), np.hypot(*(p2 - p0)))
    if dist <= tol or depth > 18:
        return [p3]
    a, b, c = (p0 + p1) / 2, (p1 + p2) / 2, (p2 + p3) / 2
    e, f = (a + b) / 2, (b + c) / 2
    m = (e + f) / 2
    return _cubic(p0, a, e, m, tol, depth + 1) + _cubic(m, f, c, p3, tol, depth + 1)


def _arc(p0, rx, ry, phi_deg, large, sweep, p1, tol) -> List[np.ndarray]:
    """Points after p0 up to p1 of an SVG elliptical arc (endpoint parameterisation, SVG 1.1 F.6.5 and F.6.6)."""
    if np.allclose(p0, p1):
        return []
    rx, ry = abs(rx), abs(ry)
    if rx < 1e-12 or ry < 1e-12:
        return [p1]
    phi = math.radians(phi_deg)
    c, s = math.cos(phi), math.sin(phi)
    dx, dy = (p0 - p1) / 2
    x1 = c * dx + s * dy
    y1 = -s * dx + c * dy
    lam = (x1 / rx) ** 2 + (y1 / ry) ** 2
    if lam > 1:                                   # radii too small: scale up (F.6.6)
        rx, ry = rx * math.sqrt(lam), ry * math.sqrt(lam)
    num = rx * rx * ry * ry - rx * rx * y1 * y1 - ry * ry * x1 * x1
    den = rx * rx * y1 * y1 + ry * ry * x1 * x1
    k = math.sqrt(max(num / den, 0.0)) if den > 0 else 0.0
    if bool(large) == bool(sweep):
        k = -k
    cx1, cy1 = k * rx * y1 / ry, -k * ry * x1 / rx
    cx = c * cx1 - s * cy1 + (p0[0] + p1[0]) / 2
    cy = s * cx1 + c * cy1 + (p0[1] + p1[1]) / 2

    def ang(u, v):
        a = math.atan2(u[0] * v[1] - u[1] * v[0], u[0] * v[0] + u[1] * v[1])
        return a
    u = ((x1 - cx1) / rx, (y1 - cy1) / ry)
    v = ((-x1 - cx1) / rx, (-y1 - cy1) / ry)
    t1 = ang((1.0, 0.0), u)
    dt = ang(u, v)
    if not sweep and dt > 0:
        dt -= 2 * math.pi
    elif sweep and dt < 0:
        dt += 2 * math.pi
    r = max(rx, ry)
    step = 2 * math.acos(max(min(1 - tol / r, 1.0), -1.0)) if tol < r else math.pi / 4
    n = max(int(math.ceil(abs(dt) / max(step, 1e-3))), 2)
    out = []
    for t in t1 + dt * np.arange(1, n + 1) / n:
        ex, ey = rx * math.cos(t), ry * math.sin(t)
        out.append(np.array([c * ex - s * ey + cx, s * ex + c * ey + cy]))
    out[-1] = np.asarray(p1, float)
    return out


def path_polylines(d: str, tol: float = 0.05) -> List[np.ndarray]:
    """Polylines (user units, y down) of an SVG path d string."""
    toks = _CMD.findall(d or "")
    out: List[np.ndarray] = []
    cur, start = np.zeros(2), np.zeros(2)
    pts: List[np.ndarray] = []
    last_c = None          # previous cubic control (for S)
    last_q = None          # previous quadratic control (for T)
    i, cmd = 0, None

    def nums(k):
        nonlocal i
        vals = []
        while len(vals) < k:
            if i >= len(toks) or toks[i][0]:
                raise ValueError("SVG path: command {} needs {} numbers".format(cmd, k))
            vals.append(float(toks[i][1]))
            i += 1
        return vals

    def flush():
        nonlocal pts
        if len(pts) > 1:
            out.append(np.asarray(pts))
        pts = []
    while i < len(toks):
        if toks[i][0]:
            cmd = toks[i][0]
            i += 1
        elif cmd is None:
            raise ValueError("SVG path must start with a moveto")
        rel = cmd.islower()
        C = cmd.upper()
        base = cur if rel else np.zeros(2)
        if C == "Z":
            if pts and not np.allclose(pts[-1], start):
                pts.append(start.copy())
            flush()
            cur = start.copy()
            pts = [cur.copy()]
            last_c = last_q = None
            continue
        if C == "M":
            flush()
            cur = base + nums(2)
            start = cur.copy()
            pts = [cur.copy()]
            cmd = "l" if rel else "L"                  # later pairs are implicit linetos
            last_c = last_q = None
            continue
        if C == "L":
            cur = base + nums(2)
            pts.append(cur.copy())
            last_c = last_q = None
        elif C == "H":
            x = nums(1)[0]
            cur = np.array([cur[0] + x if rel else x, cur[1]])
            pts.append(cur.copy())
            last_c = last_q = None
        elif C == "V":
            y = nums(1)[0]
            cur = np.array([cur[0], cur[1] + y if rel else y])
            pts.append(cur.copy())
            last_c = last_q = None
        elif C in ("C", "S"):
            if C == "C":
                v = nums(6)
                c1, c2, p = base + v[0:2], base + v[2:4], base + v[4:6]
            else:
                v = nums(4)
                c1 = 2 * cur - last_c if last_c is not None else cur.copy()
                c2, p = base + v[0:2], base + v[2:4]
            pts += _cubic(cur, c1, c2, p, tol)
            last_c, last_q = c2, None
            cur = p
        elif C in ("Q", "T"):
            if C == "Q":
                v = nums(4)
                q, p = base + v[0:2], base + v[2:4]
            else:
                v = nums(2)
                q = 2 * cur - last_q if last_q is not None else cur.copy()
                p = base + v[0:2]
            c1, c2 = cur + 2.0 / 3.0 * (q - cur), p + 2.0 / 3.0 * (q - p)    # exact degree elevation
            pts += _cubic(cur, c1, c2, p, tol)
            last_q, last_c = q, None
            cur = p
        elif C == "A":
            v = nums(7)
            p = base + v[5:7]
            pts += _arc(cur, v[0], v[1], v[2], v[3] != 0, v[4] != 0, p, tol)
            cur = p
            last_c = last_q = None
        else:
            raise ValueError("SVG path: unknown command {}".format(cmd))
    flush()
    return out


def _ellipse(cx, cy, rx, ry, tol):
    r = max(rx, ry)
    step = 2 * math.acos(max(min(1 - tol / r, 1.0), -1.0)) if 0 < tol < r else math.pi / 8
    n = max(int(math.ceil(2 * math.pi / max(step, 1e-3))), 8)
    t = np.linspace(0, 2 * math.pi, n + 1)
    return np.c_[cx + rx * np.cos(t), cy + ry * np.sin(t)]


def _shape(el, tol) -> List[np.ndarray]:
    tag = _local(el.tag)
    g = lambda k, d=0.0: float(_length(el.get(k))[0] if el.get(k) is not None else d)   # noqa: E731
    if tag == "path":
        return path_polylines(el.get("d", ""), tol)
    if tag == "line":
        return [np.array([[g("x1"), g("y1")], [g("x2"), g("y2")]])]
    if tag in ("polyline", "polygon"):
        v = [float(x) for x in _NUM.findall(el.get("points", ""))]
        P = np.asarray(v[: len(v) // 2 * 2]).reshape(-1, 2)
        if tag == "polygon" and len(P) > 2:
            P = np.vstack([P, P[:1]])
        return [P] if len(P) > 1 else []
    if tag == "rect":
        x, y, w, h = g("x"), g("y"), g("width"), g("height")
        rx = g("rx", -1.0)
        ry = g("ry", -1.0)
        if rx < 0 and ry < 0:
            rx = ry = 0.0
        rx = ry if rx < 0 else rx
        ry = rx if ry < 0 else ry
        rx, ry = min(rx, w / 2), min(ry, h / 2)
        if w <= 0 or h <= 0:
            return []
        if rx <= 0 or ry <= 0:
            return [np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]])]
        d = ("M{0},{1} H{2} A{3},{4} 0 0 1 {5},{6} V{7} A{3},{4} 0 0 1 {2},{8} H{0} A{3},{4} 0 0 1 {9},{7} "
             "V{6} A{3},{4} 0 0 1 {0},{1} Z").format(x + rx, y, x + w - rx, rx, ry, x + w, y + ry, y + h - ry,
                                                    y + h, x)
        return path_polylines(d, tol)
    if tag == "circle":
        r = g("r")
        return [_ellipse(g("cx"), g("cy"), r, r, tol)] if r > 0 else []
    if tag == "ellipse":
        rx, ry = g("rx"), g("ry")
        return [_ellipse(g("cx"), g("cy"), rx, ry, tol)] if rx > 0 and ry > 0 else []
    return []


def read_svg_text(text: str, tol: float = 0.05, unit_mm: float = 0.0) -> Drawing:
    """Drawing (mm, y up) from SVG text. tol: chord tolerance in mm."""
    root = ET.fromstring(text)
    if _local(root.tag) != "svg":
        raise ValueError("not an SVG document (root <{}>)".format(_local(root.tag)))
    notes: List[str] = []
    vb = [float(x) for x in _NUM.findall(root.get("viewBox", "") or "")]
    wv, wu = _length(root.get("width"))
    hv, hu = _length(root.get("height"))
    s = float(unit_mm) if unit_mm and unit_mm > 0 else None
    if s is None and wv and wu in _UNITS and _UNITS[wu] and len(vb) == 4 and vb[2] > 0:
        s = wv * _UNITS[wu] / vb[2]
    elif s is None and wv and wu in _UNITS and _UNITS[wu] and len(vb) != 4:
        s = _UNITS[wu]
    if s is None:
        s = 1.0
        notes.append("svg: no absolute size; 1 user unit = 1 mm")
    else:
        notes.append("svg: {:g} mm per user unit".format(s))
    y_top = vb[1] if len(vb) == 4 else 0.0
    y_h = vb[3] if len(vb) == 4 else (hv or 0.0)
    tol_u = tol / s
    paths: List[np.ndarray] = []
    skipped = {}

    def walk(el, M):
        tag = _local(el.tag)
        M = M @ parse_transform(el.get("transform"))
        if tag in ("defs", "clipPath", "mask", "symbol", "marker", "pattern", "metadata", "title", "desc", "style"):
            return
        if tag in ("text", "use", "image", "foreignObject"):
            skipped[tag] = skipped.get(tag, 0) + 1
            return
        for P in _shape(el, tol_u):
            Q = P @ M[:2, :2].T + M[:2, 2]
            paths.append(Q)
        for ch in el:
            walk(ch, M)
    walk(root, np.eye(3))
    for k, v in skipped.items():
        notes.append("svg: {} <{}> element(s) not drawn".format(v, k))
    out = []
    for P in paths:
        Q = P.copy()
        Q[:, 1] = (y_top + y_h) - Q[:, 1] if y_h else -Q[:, 1]     # y up
        out.append(Q * s)
    return Drawing(out, np.zeros((0, 2)), notes)


def read_svg(path, tol: float = 0.05, unit_mm: float = 0.0) -> Drawing:
    return read_svg_text(Path(path).read_text(encoding="utf-8"), tol, unit_mm)
