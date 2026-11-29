# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Convex hull of 3D points (quickhull, numpy only) and a test of a convex body against a signed distance function.

    h = convex_hull(P)                 # Hull: vertices, triangles, outward planes n . x <= b
    h.contains(Q, tol)                 # bool per point
    v = hull_vs_sdf(h, sdf, clearance, step, min_step)    # clear / contact / uncertain with the closest sample

What it is: the hull of the given points from lithocam.meshsegment.convex_hull (manifold3d), with its outward planes
through the given points in double precision. What it is not: a hull of a curved body; a curved body enters as points
sampled on it, and the caller states the sampling.

hull_vs_sdf proof rule (exact for a 1-Lipschitz signed distance function, negative inside the solid): the hull is
covered by grid samples of spacing h taken inside the hull grown by r = h sqrt(3) / 2, so every point of the hull lies
within r of a sample. If every sample has sdf > clearance + r, every point of the hull is farther than `clearance`
from the solid: `clear`. A sample inside the hull itself with sdf <= clearance is a point of the hull that is too
close: `contact`. Otherwise the step is halved down to `min_step`; what is still undecided is `uncertain`, which a
caller treats as contact.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class Hull:
    points: np.ndarray              # (m, 3) the input points
    vertices: np.ndarray            # indices of the hull vertices into points
    triangles: np.ndarray           # (k, 3) indices into points, counter-clockwise seen from outside
    normals: np.ndarray             # (k, 3) outward unit normals
    offsets: np.ndarray             # (k,) n . x <= offset inside

    def contains(self, Q, tol: float = 0.0) -> np.ndarray:
        Q = np.atleast_2d(np.asarray(Q, float))
        return np.all(Q @ self.normals.T - self.offsets <= tol, axis=1)

    def outside_by(self, Q) -> np.ndarray:
        """Largest plane distance of each point (<= 0 inside): a lower bound of its distance from the hull."""
        Q = np.atleast_2d(np.asarray(Q, float))
        return np.max(Q @ self.normals.T - self.offsets, axis=1)

    @property
    def lo(self) -> np.ndarray:
        return self.points[self.vertices].min(axis=0)

    @property
    def hi(self) -> np.ndarray:
        return self.points[self.vertices].max(axis=0)

    def volume(self) -> float:
        c = self.points[self.vertices].mean(axis=0)
        A, B, C = (self.points[self.triangles[:, k]] - c for k in range(3))
        return float(np.abs(np.einsum("ij,ij->i", A, np.cross(B, C))).sum() / 6.0)


def convex_hull(P) -> Hull:
    """The hull of lithocam.meshsegment.convex_hull (manifold3d) with its outward planes. Raises ValueError when the
    points do not span 3D."""
    from ..meshsegment import convex_hull as _mesh_hull
    P = np.asarray(P, dtype=float).reshape(-1, 3)
    if len(P) < 4:
        raise ValueError("a 3D hull needs at least 4 points")
    V, F = _mesh_hull(P)
    if len(F) < 4:
        raise ValueError("the points do not span 3D")
    # the hull library stores vertices in single precision: take each vertex back to the input point it came from,
    # so the planes pass through the given points in double precision
    idx = np.array([int(np.argmin(np.linalg.norm(P - v, axis=1))) for v in V])
    V = P[idx]
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    N = np.cross(B - A, C - A)
    ln = np.linalg.norm(N, axis=1)
    keep = ln > 1e-12 * max(float(np.max(np.ptp(V, axis=0))), 1e-300) ** 2
    N = N[keep] / ln[keep, None]
    F = F[keep]
    off = np.einsum("ij,ij->i", N, V[F[:, 0]])
    return Hull(P, idx, idx[F], N, off)


@dataclass
class SdfVerdict:
    verdict: str                     # clear | contact | uncertain
    min_sdf: float                   # smallest sdf over the samples (inside the grown hull)
    step: float                      # the finest grid step used
    samples: int
    closest: Optional[List[float]] = None      # the sample with the smallest sdf
    contact_points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)), repr=False)


def hull_samples(h: Hull, step: float) -> Tuple[np.ndarray, np.ndarray]:
    """(samples, strictly inside) of a grid of spacing `step` over the hull grown by step sqrt(3) / 2."""
    r = step * math.sqrt(3) / 2
    lo, hi = h.lo - r, h.hi + r
    axes = [np.arange(lo[k], hi[k] + step * 0.5, step) for k in range(3)]
    G = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    G = np.vstack([G, h.points[h.vertices]])
    keep = h.contains(G, r)
    G = G[keep]
    return G, h.contains(G, 1e-12 * max(float(np.max(h.hi - h.lo)), 1.0))


def hull_vs_sdf(h: Hull, sdf: Callable[[np.ndarray], np.ndarray], clearance: float, step: float,
                min_step: float, max_samples: int = 2_000_000) -> SdfVerdict:
    """See the module text. `step` and `min_step` are the caller's grid steps (model units)."""
    if not step > 0 or not min_step > 0:
        raise ValueError("state the grid steps (step > 0, min_step > 0)")
    s = float(step)
    while True:
        G, inside = hull_samples(h, s)
        if len(G) > max_samples:
            raise ValueError("hull_vs_sdf: {} samples at step {:g}; give a larger step".format(len(G), s))
        d = np.asarray(sdf(G), dtype=float)
        r = s * math.sqrt(3) / 2
        k = int(np.argmin(d))
        hit = inside & (d <= clearance)
        if hit.any():
            return SdfVerdict("contact", float(d[k]), s, len(G), G[k].tolist(), G[hit])
        if float(d.min()) > clearance + r:
            return SdfVerdict("clear", float(d[k]), s, len(G), G[k].tolist())
        if s / 2 < min_step:
            near = d <= clearance + r
            return SdfVerdict("uncertain", float(d[k]), s, len(G), G[k].tolist(), G[near])
        s /= 2
