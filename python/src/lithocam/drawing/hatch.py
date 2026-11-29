# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Hatching: an image as families of parallel lines, and a closed polygon filled with parallel lines.

hatch_image: tone levels l_1 < l_2 < ... each add one family of parallel lines (angles 45, 135, 0, 90 deg by
default, a classic cross-hatch); a line of family k is drawn where the image darkness exceeds l_k, so dark areas get
denser cross-hatching. Lines are sampled at the image's pixel pitch and kept where the darkness exceeds the level;
runs shorter than `min_run` mm are dropped (a pen dab is not a line).

hatch_polygon: lines at `spacing` and `angle` clipped to a polygon by the even-odd rule (holes allowed).
"""
from __future__ import annotations

import math
from typing import List, Sequence

import numpy as np


def _lines(extent, spacing, angle_deg):
    """Parallel line segments (start, end) covering the extent rectangle."""
    x0, y0, x1, y1 = extent
    a = math.radians(angle_deg)
    d = np.array([math.cos(a), math.sin(a)])
    nrm = np.array([-d[1], d[0]])
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    R = 0.5 * math.hypot(x1 - x0, y1 - y0)
    offs = np.arange(-R, R + 1e-9, spacing)
    return [(c + nrm * o - d * R, c + nrm * o + d * R) for o in offs]


def hatch_image(darkness: np.ndarray, width_mm: float, spacing: float = 1.5,
                levels: Sequence[float] = (0.2, 0.4, 0.6, 0.8), angles: Sequence[float] = (45, 135, 0, 90),
                min_run: float = 1.0) -> List[np.ndarray]:
    """Polylines (mm) of a hatching of the darkness raster (rows from the bottom up, values 0..1), the raster
    `width_mm` wide from (0, 0)."""
    D = np.asarray(darkness, float)
    rows, cols = D.shape
    h = float(width_mm) * rows / cols
    px = float(width_mm) / cols
    ext = (0.0, 0.0, float(width_mm), h)
    out: List[np.ndarray] = []
    for k, lev in enumerate(levels):
        ang = angles[k % len(angles)]
        for flip, (a, b) in enumerate(_lines(ext, spacing, ang)):
            L = float(np.linalg.norm(b - a))
            n = max(int(L / (px / 2)), 2)
            t = np.linspace(0, 1, n)
            P = a + t[:, None] * (b - a)
            ci = np.floor(P[:, 0] / px).astype(int)
            ri = np.floor(P[:, 1] / px).astype(int)
            ins = (ci >= 0) & (ci < cols) & (ri >= 0) & (ri < rows)
            on = np.zeros(n, bool)
            on[ins] = D[ri[ins], ci[ins]] > lev
            # runs of consecutive on samples
            dif = np.diff(np.r_[0, on.astype(np.int8), 0])
            for s, e in zip(np.nonzero(dif == 1)[0], np.nonzero(dif == -1)[0]):
                seg = P[[s, e - 1]]
                if np.linalg.norm(seg[1] - seg[0]) >= min_run:
                    out.append(seg if flip % 2 == 0 else seg[::-1])    # boustrophedon
    return out


def hatch_polygon(rings: Sequence[np.ndarray], spacing: float, angle_deg: float = 45.0) -> List[np.ndarray]:
    """Segments filling the region bounded by the closed rings (even-odd), at `spacing` mm and `angle_deg`."""
    R = [np.asarray(r, float).reshape(-1, 2) for r in rings if len(r) >= 3]
    if not R:
        return []
    P = np.concatenate(R)
    ext = (*P.min(0), *P.max(0))
    edges = np.concatenate([np.stack([r, np.roll(r, -1, axis=0)], 1) for r in R])
    out = []
    for flip, (a, b) in enumerate(_lines(ext, spacing, angle_deg)):
        d = b - a
        e0, e1 = edges[:, 0], edges[:, 1]
        f = e1 - e0
        den = d[0] * f[:, 1] - d[1] * f[:, 0]
        ok = np.abs(den) > 1e-15
        w = e0 - a
        t = np.where(ok, (w[:, 0] * f[:, 1] - w[:, 1] * f[:, 0]) / np.where(ok, den, 1), np.nan)
        u = np.where(ok, (w[:, 0] * d[1] - w[:, 1] * d[0]) / np.where(ok, den, 1), np.nan)
        hit = ok & (u >= 0) & (u < 1) & (t >= 0) & (t <= 1)
        ts = np.sort(t[hit])
        for i in range(0, len(ts) - 1, 2):
            seg = np.array([a + d * ts[i], a + d * ts[i + 1]])
            out.append(seg if flip % 2 == 0 else seg[::-1])
    return out
