# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The cutter guard's inside test uses the exact sign (statue_ops.guard_side: angle-weighted pseudo-normals of the
closest face, edge or vertex; 2026-11-22). On a mesh with sharp thin folds every point's side agrees with ray
parity, where the sign of interpolated vertex normals (statue.MeshQuery.signed) calls points outside the stone
inside. A tool beside a thin fold, its chain centres outside the stone, is not refused for being inside."""
import math

import numpy as np
import pytest

from lithocam import statue as S
from lithocam.studio import statue_ops as O


def _fins(n=9, r0=20.0, r1=34.0, h=30.0):
    """A closed star prism: a cylinder of radius r0 with n thin sharp fins out to r1 (apex angle about 7 deg),
    height h, coarse triangles. Faces outward."""
    ring = []
    for k in range(n):
        a = 2 * math.pi * k / n
        w = 2 * math.pi / n
        ring.append((r0 * math.cos(a - 0.47 * w), r0 * math.sin(a - 0.47 * w)))
        ring.append((r0 * math.cos(a - 0.06 * w), r0 * math.sin(a - 0.06 * w)))
        ring.append((r1 * math.cos(a), r1 * math.sin(a)))                      # the fin's edge
        ring.append((r0 * math.cos(a + 0.06 * w), r0 * math.sin(a + 0.06 * w)))
    m = len(ring)
    V = np.array([[x, y, 0.0] for x, y in ring] + [[x, y, h] for x, y in ring] + [[0, 0, 0.0], [0, 0, h]], float)
    F = []
    for i in range(m):
        j = (i + 1) % m
        F += [[i, j, j + m], [i, j + m, i + m]]                 # the side
        F += [[2 * m, j, i], [2 * m + 1, i + m, j + m]]         # bottom and top fans
    F = np.array(F)
    T = V[F]
    if np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])).sum() < 0:
        F = F[:, ::-1]
    return V, F


def _inside_by_rays(V, F, P):
    """Ray parity along +z and along +x; (inside, the two rays agree)."""
    out = []
    T = V[F]
    for axis in (2, 0):
        a, b = [k for k in range(3) if k != axis]
        v0, v1, v2 = T[:, 0], T[:, 1], T[:, 2]
        d = (v1[:, b] - v2[:, b]) * (v0[:, a] - v2[:, a]) + (v2[:, a] - v1[:, a]) * (v0[:, b] - v2[:, b])
        ok = np.abs(d) > 1e-14
        d = np.where(ok, d, 1.0)
        ins = np.zeros(len(P), bool)
        for i, p in enumerate(P):
            w0 = ((v1[:, b] - v2[:, b]) * (p[a] - v2[:, a]) + (v2[:, a] - v1[:, a]) * (p[b] - v2[:, b])) / d
            w1 = ((v2[:, b] - v0[:, b]) * (p[a] - v2[:, a]) + (v0[:, a] - v2[:, a]) * (p[b] - v2[:, b])) / d
            w2 = 1.0 - w0 - w1
            hit = ok & (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            hgt = w0 * v0[:, axis] + w1 * v1[:, axis] + w2 * v2[:, axis]
            ins[i] = (int((hit & (hgt > p[axis])).sum()) % 2) == 1
        out.append(ins)
    return out[0], out[0] == out[1]


@pytest.fixture(scope="module")
def fins():
    V, F = _fins()
    return S.make_model(V, F, table_radius=0.0, field_cell=1.0, field_max=20.0)


def test_exact_side_agrees_with_ray_parity_where_the_interpolated_sign_does_not(fins):
    rng = np.random.default_rng(4)
    n = 4000
    ang = rng.uniform(0, 2 * math.pi, n)
    rad = rng.uniform(15.0, 38.0, n)
    P = np.c_[rad * np.cos(ang), rad * np.sin(ang), rng.uniform(1.0, 29.0, n)]       # in and around the fins
    q = fins.query
    d, Q, fid, W = O.guard_closest(q, P, 6.0)
    near = np.isfinite(d) & (d <= 6.0) & (d > 1e-6)
    ins, agree = _inside_by_rays(fins.V, fins.F, P)
    use = near & agree
    assert use.sum() > 2000 and ins[use].any() and (~ins[use]).any()
    exact = O.guard_side(q, P[use], d[use], fid[use], W[use]) < 0
    assert np.array_equal(exact, ins[use])                                # every point on its true side
    interp, _ = q.signed(P[use], 6.0)
    wrong = (interp < 0) != ins[use]
    assert wrong.sum() > 0                                                # the interpolated sign misreads some
    assert ((interp < 0) & ~ins[use]).sum() > 0                           # outside points it calls inside


def test_a_tool_beside_a_fin_is_not_refused_as_inside(fins):
    """A ball tool standing beside a fin, 0.5 mm clear of it, axis along the fin: every chain centre is outside
    the stone (ray parity). The guard passes it and the bound is finite."""
    c = S.Cutter("ball", 1.0, 1.0, 14.0, 1.0, 40.0)
    g = O.CutterGuard(None, None, np.eye(4), np.eye(4), 0.0, fins, c, ball_tol=0.3, body=False)
    V, F = fins.V, fins.F
    rng = np.random.default_rng(8)
    T, A = [], []
    for _ in range(300):
        k = rng.integers(0, 9)
        a = 2 * math.pi * k / 9
        u = np.array([math.cos(a), math.sin(a), 0.0])                  # along the fin, outward
        v = np.array([-math.sin(a), math.cos(a), 0.0])                 # across it
        r = rng.uniform(22.0, 30.0)
        half = (34.0 - r) * math.tan(math.radians(3.6))               # the fin's half thickness there, about
        side = rng.choice([-1.0, 1.0])
        T.append(u * r + v * side * (half + 1.0 + rng.uniform(0.5, 1.5)) + np.array([0, 0, rng.uniform(8.0, 12.0)]))
        A.append(u * 0.6 + np.array([0, 0, 0.8]))                      # leaning outward along the fin
    T, A = np.array(T), np.array(A)
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    t = np.arange(1.0, 14.0 + 1e-9, 0.25)
    clear = np.ones(len(T), bool)
    for i in range(len(T)):
        ins, agree = _inside_by_rays(V, F, T[i][None] + A[i][None] * t[:, None])
        d = O.guard_closest(fins.query, T[i][None] + A[i][None] * t[:, None], 3.0)[0]
        clear[i] = (not ins.any()) and agree.all() and np.all(~np.isfinite(d) | (d > 1.0 + 0.35))
    assert clear.sum() > 100                                           # poses with every centre well clear
    ref = g.cutting_refused(T[clear], A[clear])
    assert not ref.any()
    assert np.isfinite(g.pen_bound(T[clear], A[clear])).all()
