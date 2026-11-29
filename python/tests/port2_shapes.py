# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Analytic test meshes with known answers (numpy only): closed, welded, faces counter-clockwise seen from outside.

Used by test_meshsegment.py, test_ruledmesh.py, test_stoneplan_amrr.py and test_stoneplan_formblocks.py."""
from __future__ import annotations

import math

import numpy as np


def _grid(nu: int, nv: int, closed_u: bool = False):
    """Quad grid faces (two triangles each) over an nu x nv vertex lattice, row-major (u fastest)."""
    F = []
    cu = nu if closed_u else nu - 1
    for j in range(nv - 1):
        for i in range(cu):
            a = j * nu + i
            b = j * nu + (i + 1) % nu
            c = (j + 1) * nu + (i + 1) % nu
            d = (j + 1) * nu + i
            F += [(a, b, c), (a, c, d)]
    return np.asarray(F, np.int64)


def weld(V, F, q: float = 1e-9):
    V = np.asarray(V, float)
    d = max(float(np.ptp(V, axis=0).max()), 1e-300)
    K = np.round((V - V.min(0)) / (d * q)).astype(np.int64)
    _, first, inv = np.unique(K, axis=0, return_index=True, return_inverse=True)
    F = np.asarray(inv).reshape(-1)[np.asarray(F)]
    keep = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    return V[first], F[keep]


def signed_volume(V, F) -> float:
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum("ij,ij->i", A, np.cross(B, C)).sum() / 6.0)


def box(lx=100.0, ly=60.0, lz=40.0, n=6, center=(0.0, 0.0, 0.0), R=None):
    """Box with each face split into an n x n grid (2 n^2 triangles per face)."""
    Vs, Fs, off = [], [], 0
    h = np.array([lx, ly, lz]) / 2
    t = np.linspace(-1.0, 1.0, n + 1)
    for ax in range(3):
        for s in (-1.0, 1.0):
            u, v = [(ax + 1) % 3, (ax + 2) % 3]
            U, W = np.meshgrid(t, t, indexing="xy")
            P = np.zeros((U.size, 3))
            P[:, ax] = s
            P[:, u] = U.ravel()
            P[:, v] = W.ravel()
            G = _grid(n + 1, n + 1)
            if s < 0:
                G = G[:, [0, 2, 1]]
            Vs.append(P * h)
            Fs.append(G + off)
            off += len(P)
    V, F = weld(np.vstack(Vs), np.vstack(Fs))
    if R is not None:
        V = V @ np.asarray(R, float).T
    V = V + np.asarray(center, float)
    return _outward(V, F)


def _outward(V, F):
    return (V, F) if signed_volume(V, F) > 0 else (V, F[:, [0, 2, 1]])


def cylinder(r=30.0, h=80.0, nseg=64, nh=8, ncap=4):
    """Cylinder along +z from z=0 to h, side split in nh rings, caps in ncap rings."""
    th = np.linspace(0, 2 * math.pi, nseg, endpoint=False)
    z = np.linspace(0, h, nh + 1)
    side = np.array([(r * math.cos(a), r * math.sin(a), zz) for zz in z for a in th])
    Fs = [_grid(nseg, nh + 1, closed_u=True)]
    Vs = [side]
    off = len(side)
    for zz, up in ((0.0, False), (h, True)):
        rings = [np.array([(rr * math.cos(a), rr * math.sin(a), zz) for a in th]) for rr in np.linspace(r, 0, ncap + 1)[:-1]]
        P = np.vstack(rings + [np.array([[0.0, 0.0, zz]])])
        G = _grid(nseg, ncap, closed_u=True).tolist()
        c = len(P) - 1
        last = (ncap - 1) * nseg
        G += [(last + i, last + (i + 1) % nseg, c) for i in range(nseg)]
        G = np.asarray(G, np.int64)
        if not up:
            G = G[:, [0, 2, 1]]
        Vs.append(P)
        Fs.append(G + off)
        off += len(P)
    V, F = weld(np.vstack(Vs), np.vstack(Fs))
    return _outward(V, F)


def cone(r=40.0, h=60.0, nseg=64, nh=10, ncap=4):
    """Cone with its base disc at z=0 (radius r) and apex at z=h."""
    th = np.linspace(0, 2 * math.pi, nseg, endpoint=False)
    ts = np.linspace(0, 1, nh + 1)[:-1]
    side = np.array([((1 - t) * r * math.cos(a), (1 - t) * r * math.sin(a), t * h) for t in ts for a in th])
    G = _grid(nseg, nh, closed_u=True).tolist()
    apex = len(side)
    last = (nh - 1) * nseg
    G += [(last + i, last + (i + 1) % nseg, apex) for i in range(nseg)]
    Vs = [side, np.array([[0.0, 0.0, h]])]
    Fs = [np.asarray(G, np.int64)]
    off = len(side) + 1
    rings = [np.array([(rr * math.cos(a), rr * math.sin(a), 0.0) for a in th]) for rr in np.linspace(r, 0, ncap + 1)[:-1]]
    P = np.vstack(rings + [np.array([[0.0, 0.0, 0.0]])])
    Gc = _grid(nseg, ncap, closed_u=True).tolist()
    c = len(P) - 1
    lastc = (ncap - 1) * nseg
    Gc += [(lastc + i, lastc + (i + 1) % nseg, c) for i in range(nseg)]
    Vs.append(P)
    Fs.append(np.asarray(Gc, np.int64)[:, [0, 2, 1]] + off)
    V, F = weld(np.vstack(Vs), np.vstack(Fs))
    return _outward(V, F)


def icosphere(r=50.0, sub=3, center=(0.0, 0.0, 0.0)):
    t = (1 + 5 ** 0.5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    for _ in range(sub):
        cache, NF = {}, []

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
    V = np.asarray(V) * r + np.asarray(center, float)
    return _outward(V, np.asarray(F, np.int64))


def hypar(a=50.0, c=50.0, n=24):
    """Open patch z = x y / c over [-a, a]^2: doubly ruled (lines of constant x and of constant y)."""
    t = np.linspace(-a, a, n + 1)
    X, Y = np.meshgrid(t, t, indexing="xy")
    V = np.c_[X.ravel(), Y.ravel(), (X * Y).ravel() / c]
    return V, _grid(n + 1, n + 1)


def cylinder_patch(r=40.0, length=100.0, sweep_deg=120.0, nu=24, nv=12):
    """Open cylindrical patch (axis y): developable and ruled in one family (lines along y)."""
    th = np.radians(np.linspace(-sweep_deg / 2, sweep_deg / 2, nu + 1))
    y = np.linspace(-length / 2, length / 2, nv + 1)
    V = np.array([(r * math.sin(a), yy, r * math.cos(a)) for yy in y for a in th])
    return V, _grid(nu + 1, nv + 1)


def sphere_patch(r=50.0, half_deg=40.0, n=24):
    """Open spherical cap patch around +z (not ruled)."""
    t = np.linspace(-1, 1, n + 1)
    X, Y = np.meshgrid(t, t, indexing="xy")
    s = math.sin(math.radians(half_deg))
    P = np.c_[X.ravel() * s, Y.ravel() * s]
    z = np.sqrt(np.maximum(1 - (P ** 2).sum(1), 0))
    V = np.c_[P, z]
    V = V / np.linalg.norm(V, axis=1, keepdims=True) * r
    return V, _grid(n + 1, n + 1)


def plate_with_hole(side=100.0, hole_r=20.0, k=64, rings=6, z=0.0):
    """Square plate (open, one face up +z) with a centred circular hole: outer polygon a square (k divisible by 8)."""
    th = 2 * math.pi * np.arange(k) / k
    inner = np.c_[hole_r * np.cos(th), hole_r * np.sin(th)]
    d = np.c_[np.cos(th), np.sin(th)]
    s = (side / 2) / np.max(np.abs(d), axis=1)
    outer = d * s[:, None]
    P = np.vstack([inner + (outer - inner) * f for f in np.linspace(0, 1, rings + 1)])
    V = np.c_[P, np.full(len(P), z)]
    return V, _grid(k, rings + 1, closed_u=True)


def wedge(length=100.0, depth=60.0, height=40.0, top=10.0):
    """Prism with a trapezoid section: bottom `length`, top `top`, extruded along y (a steep and a shallow face)."""
    sec = np.array([(0.0, 0.0), (length, 0.0), (top, height), (0.0, height)])
    V = np.r_[np.c_[sec[:, 0], np.zeros(4), sec[:, 1]], np.c_[sec[:, 0], np.full(4, depth), sec[:, 1]]]
    F = [(0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7), (0, 3, 2), (0, 2, 1),
         (4, 5, 6), (4, 6, 7)]
    return _outward(V, np.asarray(F, np.int64))


def prism(section, depth=60.0):
    """Convex polygon section (x, z), counter-clockwise, extruded along +y; triangulated by a fan."""
    sec = np.asarray(section, float)
    n = len(sec)
    V = np.r_[np.c_[sec[:, 0], np.zeros(n), sec[:, 1]], np.c_[sec[:, 0], np.full(n, depth), sec[:, 1]]]
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [(i, j, n + j), (i, n + j, n + i)]
    F += [(0, i + 1, i) for i in range(1, n - 1)]
    F += [(n, n + i, n + i + 1) for i in range(1, n - 1)]
    return _outward(V, np.asarray(F, np.int64))


def dumbbell(r=30.0, bar_r=8.0, gap=120.0, seg=48):
    """Two spheres joined by a bar (manifold3d union); None when manifold3d is missing."""
    try:
        import manifold3d as mf
    except ImportError:
        return None
    a = mf.Manifold.sphere(r, seg).translate([-gap / 2, 0, 0])
    b = mf.Manifold.sphere(r, seg).translate([gap / 2, 0, 0])
    bar = mf.Manifold.cylinder(gap, bar_r, bar_r, seg).rotate([0, 90, 0]).translate([-gap / 2, 0, 0])
    me = (a + b + bar).to_mesh()
    return np.array(me.vert_properties, float)[:, :3], np.array(me.tri_verts, np.int64)


def noisy_box(lx=100.0, ly=80.0, lz=60.0, n=24, rough_sigma=1.5, seed=7):
    """Box whose +z face is split rough (gaussian noise along z, sigma in mm) and the other faces sawn smooth."""
    V, F = box(lx, ly, lz, n)
    rng = np.random.default_rng(seed)
    top = (V[:, 2] > lz / 2 - 1e-9) & (np.abs(V[:, 0]) < lx / 2 - 1e-9) & (np.abs(V[:, 1]) < ly / 2 - 1e-9)
    V = V.copy()
    V[top, 2] += rng.normal(0.0, rough_sigma, int(top.sum()))
    return V, F, top


def rotation(ax=0.3, ay=-0.5, az=0.9):
    cx, sx, cy, sy, cz, sz = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay), math.cos(az), math.sin(az)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx
