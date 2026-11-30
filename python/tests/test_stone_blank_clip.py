# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The clip of the stone model to the blank (studio.stock_guard: BlankClip; planner round 11, model skin).

All stone lies in the blank the roughing starts from, so outside the blank the distance to the stone is at least the
distance to the blank. The clip is checked one-sided against brute force (the distance to every face, the sign by
the winding number): it never credits a point inside the blank, it never credits more than the true distance to the
blank, and outside it gives that distance. Inside the blank the stone model is unchanged (the fin rule stays)."""
import math

import numpy as np
import pytest

from lithocam.studio import stock_guard as SG


def _orient_out(V, F):
    T = V[F]
    vol = float(np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])).sum())
    return F if vol > 0 else F[:, ::-1].copy()


def _l_prism():
    """An L-shaped prism (not convex), 40 x 30 x 20 mm."""
    poly = np.array([[0, 0], [40, 0], [40, 10], [10, 10], [10, 30], [0, 30]], float)
    n = len(poly)
    V = np.array([[x, y, 0.0] for x, y in poly] + [[x, y, 20.0] for x, y in poly])
    F = [[0, i + 1, i] for i in range(1, n - 1)] + [[n, n + i, n + i + 1] for i in range(1, n - 1)]
    for k in range(n):
        k1 = (k + 1) % n
        F += [[k, k1, n + k1], [k, n + k1, n + k]]
    return V, _orient_out(V, np.array(F))


def _torus(R=30.0, r=10.0, nu=24, nv=12):
    """A torus (not convex, a hole through it): rays and closest points see faces on both sides."""
    V = np.array([[(R + r * math.cos(2 * math.pi * j / nv)) * math.cos(2 * math.pi * i / nu),
                   (R + r * math.cos(2 * math.pi * j / nv)) * math.sin(2 * math.pi * i / nu),
                   r * math.sin(2 * math.pi * j / nv)] for i in range(nu) for j in range(nv)])
    F = []
    for i in range(nu):
        for j in range(nv):
            a, b = i * nv + j, ((i + 1) % nu) * nv + j
            c, d = ((i + 1) % nu) * nv + (j + 1) % nv, i * nv + (j + 1) % nv
            F += [[a, b, c], [a, c, d]]
    return V, _orient_out(V, np.array(F))


def _rotated(V, F, seed):
    Q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return V @ Q.T + np.array([3.1, -7.3, 11.9]), F


def _brute(V, F, P):
    """Signed distance to the mesh by brute force: the least distance to every face (plane inside the face, else
    the three edges), the sign by the winding number (solid angles; negative inside)."""
    d = np.full(len(P), np.inf)
    w = np.zeros(len(P))
    for a, b, c in V[F]:
        n = np.cross(b - a, c - a)
        n = n / np.linalg.norm(n)
        h = (P - a) @ n
        X = P - h[:, None] * n
        ins = ((np.cross(b - a, X - a) @ n) >= 0) & ((np.cross(c - b, X - b) @ n) >= 0) & \
              ((np.cross(a - c, X - c) @ n) >= 0)
        d = np.minimum(d, np.where(ins, np.abs(h), np.inf))
        for p, q in ((a, b), (b, c), (c, a)):
            e = q - p
            t = np.clip(((P - p) @ e) / (e @ e), 0.0, 1.0)
            d = np.minimum(d, np.linalg.norm(P - (p + t[:, None] * e), axis=1))
        A, B, C = a - P, b - P, c - P
        la, lb, lc = (np.linalg.norm(x, axis=1) for x in (A, B, C))
        num = np.einsum("ij,ij->i", A, np.cross(B, C))
        den = la * lb * lc + np.einsum("ij,ij->i", A, B) * lc + np.einsum("ij,ij->i", A, C) * lb + \
            np.einsum("ij,ij->i", B, C) * la
        w += 2.0 * np.arctan2(num, den)
    inside = np.abs(w / (4 * math.pi)) > 0.5
    return np.where(inside, -d, d), inside


def _points(V, F, rng, n=3000):
    """Random points in the box around the mesh, points just off the faces (both sides, 1e-4 to 4 mm) and points
    on the vertices' vertical lines (rays through vertices and edges)."""
    lo, hi = V.min(0) - 12.0, V.max(0) + 12.0
    P = [rng.uniform(lo, hi, size=(n, 3))]
    T = V[F]
    k = rng.integers(0, len(F), n)
    u = rng.random((n, 2))
    u = np.where(u.sum(1, keepdims=True) > 1, 1 - u, u)
    S = T[k, 0] + u[:, :1] * (T[k, 1] - T[k, 0]) + u[:, 1:] * (T[k, 2] - T[k, 0])
    N = np.cross(T[k, 1] - T[k, 0], T[k, 2] - T[k, 0])
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    off = np.exp(rng.uniform(np.log(1e-4), np.log(4.0), n)) * rng.choice([-1.0, 1.0], n)
    P.append(S + off[:, None] * N)
    j = rng.integers(0, len(V), n)
    Pv = V[j].copy()
    Pv[:, 2] += rng.uniform(-15.0, 15.0, n)
    P.append(Pv)
    return np.concatenate(P)


MESHES = {"l_prism": _l_prism(), "l_prism_turned": _rotated(*_l_prism(), 3), "torus": _torus(),
          "torus_turned": _rotated(*_torus(), 5)}


@pytest.mark.parametrize("name", sorted(MESHES))
def test_the_clip_is_one_sided_against_brute_force(name):
    V, F = MESHES[name]
    clip = SG.BlankClip(V, F)
    assert clip.ok
    rng = np.random.default_rng(11)
    P = _points(V, F, rng)
    sd, inside = _brute(V, F, P)
    need = 10.0
    b = clip.bound(P, np.full(len(P), need))
    credited = np.isfinite(b)
    assert not (credited & inside).any(), "a point inside the blank was credited"
    assert np.all(b[credited] <= sd[credited] + 1e-9)
    assert np.all(b[credited] > 0)
    # tight outside: every point outside, farther than MIN_MM and within the reach gets its distance
    want = ~inside & (sd > SG.BlankClip.MIN_MM + 1e-6) & (sd <= need + 1.0 - 1e-6)
    assert want.sum() > 1000
    assert np.all(credited[want])
    assert np.allclose(b[want], sd[want], atol=1e-6)
    # a small need: the second reach credits the points the ray puts outside up to MISS_MM farther
    b1 = clip.bound(P, 1.0)
    c1 = np.isfinite(b1)
    assert not (c1 & inside).any() and np.all(b1[c1] <= sd[c1] + 1e-9)
    w1 = ~inside & (sd > SG.BlankClip.MIN_MM + 1e-6) & (sd <= 2.0 + SG.BlankClip.MISS_MM - 1e-6)
    assert w1.sum() > 1000 and np.all(c1[w1]) and np.allclose(b1[w1], sd[w1], atol=1e-6)
    # the ray test alone agrees with the winding number off the surface
    far = np.abs(sd) > 1e-3
    assert np.array_equal(clip.outside_parity(P[far]), ~inside[far])


def test_the_clip_reads_both_windings_and_refuses_an_open_or_twisted_mesh():
    V, F = MESHES["torus"]
    P = _points(V, F, np.random.default_rng(2), 500)
    b = SG.BlankClip(V, F).bound(P, 10.0)
    bi = SG.BlankClip(V, F[:, ::-1]).bound(P, 10.0)                             # faces wound inward
    assert np.array_equal(np.isfinite(bi), np.isfinite(b)) and np.isfinite(b).sum() > 100
    assert np.allclose(bi[np.isfinite(b)], b[np.isfinite(b)], atol=1e-9)
    assert not SG.BlankClip(V, F[1:]).ok                                        # a face missing: open
    G = F.copy()
    G[0] = G[0, ::-1]
    assert not SG.BlankClip(V, G).ok                                            # one face turned
    W = V.copy()
    W[F[0, 1]] = W[F[0, 0]]
    assert not SG.BlankClip(W, F).ok                                            # a face of no area
    assert np.all(SG.BlankClip(V, F[1:]).bound(P, 10.0) == -np.inf)
    with np.errstate(invalid="ignore"):
        assert SG.BlankClip(V, F).bound(np.array([[np.nan, 0.0, 50.0]]), 10.0)[0] == -np.inf


def test_the_stock_model_is_clipped_outside_the_blank_and_unchanged_inside():
    """StockModel(blank=): outside the blank the larger of the grid bound and the distance to the blank, asked
    where the caller needs more; inside the blank, without a need, and for NaN nothing changes."""
    lo, hi = np.array([-60.0, -50.0, 0.0]), np.array([60.0, 50.0, 60.0])
    V = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    F = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3],
                  [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]])
    sdf = np.full((5, 5, 5), 1.0, np.float32)                  # every node stone by the fin rule (value < h)
    m0 = SG.StockModel(sdf, lo, 30.0)
    m = SG.StockModel(sdf, lo, 30.0, blank=SG.BlankClip(V, F))
    P = np.array([[0.0, 0.0, 63.0], [0.0, 53.0, 30.0], [0.0, 0.0, 30.0], [59.5, 0.0, 30.0]])
    need = np.full(len(P), 10.0)
    assert np.all(m0.lower_bound(P, need) < 0)
    lb = m.lower_bound(P, need)
    assert lb[0] == pytest.approx(3.0, abs=1e-6) and lb[1] == pytest.approx(3.0, abs=1e-6)
    assert np.array_equal(lb[2:], m0.lower_bound(P[2:], need[2:]))
    rng = np.random.default_rng(4)
    X = rng.uniform(lo, hi, size=(20000, 3))                   # inside the blank: the model as it was
    nx = np.full(len(X), 50.0)
    assert np.array_equal(m.lower_bound(X, nx), m0.lower_bound(X, nx))
    assert np.array_equal(m.lower_bound(P), m0.lower_bound(P))
    with np.errstate(invalid="ignore"):
        assert not (m.lower_bound(np.array([[np.nan, 0.0, 63.0]]), np.array([10.0]))[0] >= 0.0)
    assert SG.StockModel(sdf, lo, 30.0, blank=SG.BlankClip(V, F[1:])).blank is None
