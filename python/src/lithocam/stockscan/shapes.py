# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Closed test shapes with known answers (outward-oriented triangle meshes, numpy only): boxes, spheres,
ellipsoids, and the open-scan damage used by the tests and the example (cut the underside, punch holes, add noise)."""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def box(size, center=(0.0, 0.0, 0.0), divisions: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Axis-aligned box of `size` (sx, sy, sz) with each face split into divisions x divisions squares."""
    sx, sy, sz = (float(x) for x in size)
    n = int(divisions)
    verts = {}
    V = []
    F = []

    def vid(p):
        k = tuple(np.round(p, 9))
        if k not in verts:
            verts[k] = len(V)
            V.append(p)
        return verts[k]

    h = np.array([sx, sy, sz]) / 2
    for axis in range(3):
        for sign in (-1.0, 1.0):
            u, v = (axis + 1) % 3, (axis + 2) % 3
            for i in range(n):
                for j in range(n):
                    corners = []
                    for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        p = np.zeros(3)
                        p[axis] = sign * h[axis]
                        p[u] = -h[u] + 2 * h[u] * (i + di) / n
                        p[v] = -h[v] + 2 * h[v] * (j + dj) / n
                        corners.append(vid(p))
                    a, b, c, d = corners
                    if sign > 0:
                        F += [(a, b, c), (a, c, d)]
                    else:
                        F += [(a, c, b), (a, d, c)]
    V = np.asarray(V) + np.asarray(center, float)
    return V, np.asarray(F, dtype=np.int64)


def icosphere(subdiv: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    t = (1 + 5 ** 0.5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    V = [np.asarray(v, float) / np.linalg.norm(v) for v in V]
    for _ in range(int(subdiv)):
        cache = {}
        NF = []

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = V[a] + V[b]
                V.append(m / np.linalg.norm(m))
                cache[k] = len(V) - 1
            return cache[k]

        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            NF += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = NF
    return np.asarray(V), np.asarray(F, dtype=np.int64)


def ellipsoid(radii, center=(0.0, 0.0, 0.0), subdiv: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    V, F = icosphere(subdiv)
    return V * np.asarray(radii, float) + np.asarray(center, float), F


def open_underside(V, F, z_cut: float) -> Tuple[np.ndarray, np.ndarray]:
    """Remove every face with a vertex below z_cut (the part of the rock the scanner did not see), then the unused
    vertices."""
    keep = (V[F][:, :, 2] >= z_cut).all(1)
    F = F[keep]
    used = np.zeros(len(V), bool)
    used[F.reshape(-1)] = True
    new = np.cumsum(used) - 1
    return V[used], new[F]


def punch_holes(V, F, centres, radius: float) -> Tuple[np.ndarray, np.ndarray]:
    """Remove the faces whose centroid lies within `radius` of any of the given points."""
    c = V[F].mean(1)
    drop = np.zeros(len(F), bool)
    for p in np.asarray(centres, float).reshape(-1, 3):
        drop |= np.linalg.norm(c - p, axis=1) < radius
    F = F[~drop]
    used = np.zeros(len(V), bool)
    used[F.reshape(-1)] = True
    new = np.cumsum(used) - 1
    return V[used], new[F]


def add_noise(V, sigma: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return V + rng.normal(0.0, sigma, V.shape)
