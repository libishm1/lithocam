# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Weighted Voronoi stippling (Secord 2002, "Weighted Voronoi stippling", NPAR, doi 10.1145/508530.508537).

Points are moved by Lloyd's method to the centroids of their Voronoi regions under a density: each raster cell goes
to its nearest point, and the point moves to the density-weighted mean of its cells. Dark image areas get more dots.
The Voronoi regions are computed on the raster (nearest point per cell), not exactly; the raster is the image's own
pixels or a resampling of it (`raster`). Nearest points come from scipy's cKDTree when scipy is installed, else from
a chunked brute-force search (numpy only).

The same routine spreads dots on a surface (drawing/surface.py): there the density is multiplied by the local area
factor of the conformal map so the dots come out evenly spaced in 3D.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np


def load_image(path, invert: bool = False, max_side: int = 0) -> np.ndarray:
    """Darkness in [0, 1] (1 = black) of an image file, rows from the bottom up (row 0 is y = 0). invert: light =
    dense. max_side > 0 shrinks the image (box filter) so its longer side is at most that many pixels. Needs
    Pillow (PIL)."""
    try:
        from PIL import Image
    except ImportError:
        raise ImportError("reading an image needs Pillow (pip install pillow)") from None
    im = Image.open(str(Path(path))).convert("L")
    if max_side and max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((max(int(im.size[0] * s), 1), max(int(im.size[1] * s), 1)), Image.BOX)
    a = np.asarray(im, float) / 255.0
    d = a if invert else 1.0 - a
    return d[::-1].copy()


def _nearest(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Index of the nearest point of P for each query of Q."""
    try:
        from scipy.spatial import cKDTree
        return cKDTree(P).query(Q)[1]
    except ImportError:
        out = np.empty(len(Q), np.int64)
        pp = np.sum(P * P, 1)
        step = max(1, int(4e6 // max(len(P), 1)))
        for s in range(0, len(Q), step):
            q = Q[s:s + step]
            d = pp[None, :] - 2 * q @ P.T
            out[s:s + step] = np.argmin(d, axis=1)
        return out


def weighted_lloyd(density: np.ndarray, extent: Tuple[float, float, float, float], n: int, iterations: int = 30,
                   seed: int = 0, init: Optional[np.ndarray] = None) -> Tuple[np.ndarray, dict]:
    """n points spread by weighted Lloyd iterations over the raster `density` (rows, cols; row 0 at ymin) covering
    extent (xmin, ymin, xmax, ymax). Cells of zero density attract no point. Returns (points (n, 2), info with the
    mean point displacement of the last iteration)."""
    D = np.asarray(density, float)
    if D.ndim != 2 or D.size == 0:
        raise ValueError("density must be a 2D raster")
    D = np.where(np.isfinite(D) & (D > 0), D, 0.0)
    tot = float(D.sum())
    if tot <= 0 or n < 1:
        return np.zeros((0, 2)), {"iterations": 0, "moved": 0.0}
    x0, y0, x1, y1 = map(float, extent)
    rows, cols = D.shape
    xs = x0 + (np.arange(cols) + 0.5) * (x1 - x0) / cols
    ys = y0 + (np.arange(rows) + 0.5) * (y1 - y0) / rows
    X, Y = np.meshgrid(xs, ys)
    on = D.ravel() > 0
    C = np.c_[X.ravel()[on], Y.ravel()[on]]
    w = D.ravel()[on]
    rng = np.random.default_rng(seed)
    cw, ch = (x1 - x0) / cols, (y1 - y0) / rows
    if init is None:
        idx = rng.choice(len(C), size=int(n), p=w / w.sum(), replace=len(C) < n)
        P = C[idx] + (rng.random((int(n), 2)) - 0.5) * [cw, ch]
    else:
        P = np.asarray(init, float).reshape(-1, 2).copy()
    moved = 0.0
    it = 0
    for it in range(1, int(iterations) + 1):
        lab = _nearest(P, C)
        m = np.bincount(lab, w, minlength=len(P))
        cx = np.bincount(lab, w * C[:, 0], minlength=len(P))
        cy = np.bincount(lab, w * C[:, 1], minlength=len(P))
        has = m > 0
        newP = P.copy()
        newP[has] = np.c_[cx[has] / m[has], cy[has] / m[has]]
        if (~has).any():                      # a point that owns no density: reseed it where the density is
            k = int((~has).sum())
            newP[~has] = C[rng.choice(len(C), size=k, p=w / w.sum())]
        moved = float(np.linalg.norm(newP - P, axis=1).mean())
        P = newP
        if moved < 1e-4 * max(cw, ch):
            break
    return P, {"iterations": it, "moved": moved}


def stipple(image, n: int, width_mm: float, iterations: int = 30, seed: int = 0, raster: int = 0,
            gamma: float = 1.0, min_density: float = 0.0) -> Tuple[np.ndarray, dict]:
    """Dots (n, 2) mm of an image (a path or a darkness array, rows from the bottom up), the image `width_mm` wide
    with its lower left corner at (0, 0). gamma > 1 thins the mid tones; min_density lifts the light areas (0 = white
    gets no dot). raster > 0 resamples the darkness to at most that many cells on the longer side."""
    D = load_image(image) if not isinstance(image, np.ndarray) else np.asarray(image, float)
    if raster and max(D.shape) > raster:
        s = raster / max(D.shape)
        r, c = max(int(D.shape[0] * s), 1), max(int(D.shape[1] * s), 1)
        ri = (np.arange(r) * D.shape[0] / r).astype(int)
        ci = (np.arange(c) * D.shape[1] / c).astype(int)
        D = D[np.ix_(ri, ci)]
    D = np.clip(D, 0, 1) ** float(gamma)
    D = np.maximum(D, float(min_density))
    h = float(width_mm) * D.shape[0] / D.shape[1]
    return weighted_lloyd(D, (0.0, 0.0, float(width_mm), h), n, iterations, seed)
