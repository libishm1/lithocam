# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Robot drawing with a pen (docs/DRAWING.md).

A Drawing is plain data: polylines (each an (n, 2) array, mm, y up) and dots ((k, 2), mm). Sources:

  svg.read_svg      SVG paths (lines, cubic and quadratic Beziers, elliptical arcs, all relative and absolute
                    commands), line, polyline, polygon, rect, circle, ellipse, nested transforms
  dxf.read_dxf      ASCII DXF: LINE, LWPOLYLINE and POLYLINE (bulges as arcs), ARC, CIRCLE, ELLIPSE, SPLINE
  stipple.stipple   an image as dots: weighted Voronoi stippling (Secord 2002, doi 10.1145/508530.508537)
  hatch.hatch_image an image as hatching: one family of parallel lines per tone level
  text.text_strokes single-stroke text in a Hershey font (the font data and its notice ship in drawing/data)

surface.py lays a drawing on a 3D surface through a conformal map (lithocam.conformal) and turns it into pen moves:
the pen axis along the surface normal, a press depth for a spring-loaded pen, pen-up links above the surface. Dots
keep their spacing in 3D: the map's local scale is divided out (surface.dots_on_surface).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class Drawing:
    paths: List[np.ndarray] = field(default_factory=list)    # polylines (n, 2), mm
    dots: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    notes: List[str] = field(default_factory=list)           # what a reader skipped, units, ...

    def bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        pts = [p for p in self.paths if len(p)] + ([self.dots] if len(self.dots) else [])
        if not pts:
            return np.zeros(2), np.zeros(2)
        P = np.concatenate(pts)
        return P.min(0), P.max(0)

    def transformed(self, M: np.ndarray) -> "Drawing":
        """A copy under the 2D affine map M (3x3 or 2x3)."""
        M = np.asarray(M, float)

        def f(P):
            P = np.asarray(P, float).reshape(-1, 2)
            return P @ M[:2, :2].T + M[:2, 2]
        return Drawing([f(p) for p in self.paths], f(self.dots), list(self.notes))

    def placed(self, centre=(0.0, 0.0), width: float = 0.0, rotation_deg: float = 0.0,
               height: float = 0.0) -> "Drawing":
        """Scaled (uniformly) to `width` mm (or `height` mm when width is 0; 0 and 0 = as is), turned by
        rotation_deg about its centre, centred on `centre`."""
        lo, hi = self.bounds()
        size = hi - lo
        s = 1.0
        if width and width > 0 and size[0] > 0:
            s = float(width) / size[0]
        elif height and height > 0 and size[1] > 0:
            s = float(height) / size[1]
        c = (lo + hi) / 2
        a = np.radians(rotation_deg)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * s
        M = np.eye(3)
        M[:2, :2] = R
        M[:2, 2] = np.asarray(centre, float) - R @ c
        return self.transformed(M)

    def length(self) -> float:
        return float(sum(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in self.paths if len(p) > 1))

    def merged(self, other: "Drawing") -> "Drawing":
        return Drawing(self.paths + other.paths, np.concatenate([self.dots, other.dots]), self.notes + other.notes)


def order_paths(paths: List[np.ndarray], start=(0.0, 0.0), reverse_ok: bool = True) -> List[np.ndarray]:
    """Greedy nearest-end ordering (pen-up travel shortened); a path may be drawn backwards when reverse_ok."""
    left = [np.asarray(p, float) for p in paths if len(p)]
    out = []
    cur = np.asarray(start, float)
    while left:
        heads = np.array([p[0] for p in left])
        tails = np.array([p[-1] for p in left])
        dh = np.linalg.norm(heads - cur, axis=1)
        dt = np.linalg.norm(tails - cur, axis=1) if reverse_ok else np.full(len(left), np.inf)
        i = int(np.argmin(np.minimum(dh, dt)))
        p = left.pop(i)
        if dt[i] < dh[i]:
            p = p[::-1]
        out.append(p)
        cur = p[-1]
    return out


def order_dots(P: np.ndarray, start=(0.0, 0.0)) -> np.ndarray:
    """Nearest-neighbour tour through the dots (a greedy travelling-salesman order on a grid hash)."""
    P = np.asarray(P, float).reshape(-1, 2)
    n = len(P)
    if n < 2:
        return P
    h = max(float(np.sqrt(np.prod(np.ptp(P, axis=0) + 1e-9) / n)) * 2, 1e-9)
    key = np.floor((P - P.min(0)) / h).astype(np.int64)
    cells = {}
    for i, k in enumerate(map(tuple, key)):
        cells.setdefault(k, []).append(i)
    used = np.zeros(n, bool)
    cur = np.asarray(start, float)
    out = []
    for _ in range(n):
        ck = tuple(np.floor((cur - P.min(0)) / h).astype(np.int64))
        best, bd = -1, np.inf
        r = 0
        while best < 0 or r <= 1 + int(bd / h):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    if max(abs(dx), abs(dy)) != r:
                        continue
                    for i in cells.get((ck[0] + dx, ck[1] + dy), ()):
                        if not used[i]:
                            d = float(np.hypot(*(P[i] - cur)))
                            if d < bd:
                                best, bd = i, d
            r += 1
            if r > 4 * (int(np.ptp(key[:, 0])) + int(np.ptp(key[:, 1])) + 4):
                break
        used[best] = True
        out.append(best)
        cur = P[best]
    return P[out]
