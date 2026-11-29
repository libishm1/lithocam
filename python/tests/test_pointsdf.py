# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam.pointsdf (port of points-as-tori, MIT): exact k-NN; tori from exact forms (sphere, cylinder, plane,
saddle); signed distance against analytic shapes (sphere, box, torus); noise, holes, unoriented clouds; the SdfStock
built from a cloud against SdfStock.from_mesh and scanblank; the ZeMA angle criterion and rework regions; PAT's
network when its converted weights are given (LITHOCAM_PAT_WEIGHTS=<.npz>, LITHOCAM_PAT_PICKLE=<.pkl>); timing."""
import math
import os
import time

import numpy as np
import pytest

from lithocam import pointsdf as ps
from lithocam import scanblank
from lithocam import surfcompare as sc
from lithocam.sdfstock import SdfStock

WEIGHTS = os.environ.get("LITHOCAM_PAT_WEIGHTS", "")
PICKLE = os.environ.get("LITHOCAM_PAT_PICKLE", "")


def _sphere(n, R=10.0, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v * R, v


def _shell(n, lo, hi, seed=1):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, 3))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q * rng.uniform(lo, hi, (n, 1))


def _box_cloud(n, h=(10.0, 6.0, 4.0), seed=0):
    rng = np.random.default_rng(seed)
    h = np.asarray(h)
    area = np.array([h[1] * h[2]] * 2 + [h[0] * h[2]] * 2 + [h[0] * h[1]] * 2)
    face = rng.choice(6, n, p=area / area.sum())
    P = rng.uniform(-1, 1, (n, 3)) * h
    N = np.zeros((n, 3))
    ax, sg = face // 2, np.where(face % 2 == 0, 1.0, -1.0)
    P[np.arange(n), ax] = sg * h[ax]
    N[np.arange(n), ax] = sg
    return P, N


def _box_sdf(Q, h=(10.0, 6.0, 4.0)):
    q = np.abs(Q) - np.asarray(h)
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)


def _torus_cloud(n, R=10.0, r=3.0, seed=0):
    rng = np.random.default_rng(seed)
    u, v = rng.uniform(0, 2 * np.pi, n), rng.uniform(0, 2 * np.pi, n)
    keep = rng.uniform(0, R + r, n) < R + r * np.cos(v)              # area-uniform
    u, v = u[keep], v[keep]
    P = np.column_stack([(R + r * np.cos(v)) * np.cos(u), (R + r * np.cos(v)) * np.sin(u), r * np.sin(v)])
    N = np.column_stack([np.cos(v) * np.cos(u), np.cos(v) * np.sin(u), np.sin(v)])
    return P, N


def _icosphere(sub):
    t = (1 + 5 ** 0.5) / 2
    V = [np.array(p, float) / np.linalg.norm(p) for p in
         [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
          [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]]
    F = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6],
         [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10],
         [8, 6, 7], [9, 8, 1]]
    for _ in range(sub):
        cache, NF = {}, []

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = (V[a] + V[b]) / 2
                V.append(m / np.linalg.norm(m))
                cache[key] = len(V) - 1
            return cache[key]
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            NF += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        F = NF
    return np.array(V), np.array(F)


def _rms(e):
    return float(np.sqrt(np.mean(np.square(e))))


# ---------------------------------------------------------------- neighbours
def test_knn_is_exact_near_and_far():
    P, _ = _sphere(3000)
    rng = np.random.default_rng(3)
    Q = np.vstack([P[:200] + rng.normal(0, 0.2, (200, 3)), rng.uniform(-30, 30, (100, 3))])
    for k in (1, 8, 32):
        D, I = ps.knn(P, Q, k)
        B = np.linalg.norm(Q[:, None] - P[None], axis=2)
        assert np.allclose(D, np.sort(B, 1)[:, :k])
        assert np.allclose(np.linalg.norm(Q[:, None] - P[I], axis=2), D)
    inside = ps.within(P, Q, 0.5)
    assert np.array_equal(inside, B.min(1) <= 0.5)


# ---------------------------------------------------------------- tori from exact forms
def _one_torus(forms, centre):
    P, N = np.zeros((1, 3)), np.array([[0.0, 0.0, 1.0]])
    c, a, R, r = ps.tori_from_forms(P, N, np.asarray([forms], float), 1e-9, centre)
    return lambda q: ps.torus_sdf(np.asarray(q, float), c[0], a[0], R[0], r[0])


@pytest.mark.parametrize("name, a20, a02", [("sphere", -1 / 10, -1 / 10), ("cylinder", -1 / 10, 0.0),
                                            ("plane", 0.0, 0.0), ("cup", 1 / 16, 1 / 30),
                                            ("saddle", -1 / 4, 1 / 20)])
def test_torus_osculates_and_signs_along_the_normal(name, a20, a02):
    # forms in PAT order (a00, a01, a10, a11, a02, a20); outward normal +z, so a < 0 is convex
    g = _one_torus([0, 0, 0, 0, a02, a20], "geometric")
    for d in (-0.2, -0.05, 0.05, 0.2):
        assert g([0, 0, d]) == pytest.approx(d, abs=2e-3), (name, d)
    assert abs(g([0, 0, 0])) < 1e-9
    gp = _one_torus([0, 0, 0, 0, a02, a20], "pat")
    if name == "saddle":                    # PAT's centre rule puts the axis on the wrong side at a saddle
        assert gp([0, 0, 0.1]) == pytest.approx(-0.1, abs=2e-3)
    else:
        assert gp([0, 0, 0.1]) == pytest.approx(0.1, abs=2e-3)


# ---------------------------------------------------------------- signed distance against analytic shapes
def test_sphere_distance_sign_and_gradient():
    P, N = _sphere(4000)
    f = ps.PointSdf(P, N)
    Q = _shell(20000, 7.0, 13.0)
    t = np.linalg.norm(Q, axis=1) - 10.0
    d, G = f.distance_and_gradient(Q)
    assert _rms(d - t) < 1e-3 and np.abs(d - t).max() < 5e-3
    off = np.abs(t) > 5e-3
    assert np.all(np.sign(d[off]) == np.sign(t[off]))
    cosang = np.sum(G * Q, 1) / (np.linalg.norm(G, axis=1) * np.linalg.norm(Q, axis=1))
    assert np.degrees(np.arccos(np.clip(cosang, -1, 1))).max() < 1.0
    X = f.project(Q[:500])
    assert np.abs(np.linalg.norm(X, axis=1) - 10.0).max() < 5e-3


def test_box_faces_exact_edges_rounded():
    P, N = _box_cloud(8000)
    f = ps.PointSdf(P, N)
    rng = np.random.default_rng(2)
    Q = rng.uniform(-13, 13, (40000, 3)) * np.array([1, 0.75, 0.6])
    t = _box_sdf(Q)
    Q, t = Q[np.abs(t) < 2], t[np.abs(t) < 2]
    d = f.signed_distance(Q)
    q = np.abs(Q) - np.array([10.0, 6.0, 4.0])
    edge = (q > -1.5).sum(1) >= 2       # within 1.5 mm of two face planes (the 32-point fit spans ~1.1 mm)
    e = d - t
    assert _rms(e[~edge]) < 5e-3 and np.abs(e[~edge]).max() < 0.05
    wrong = np.sign(d) != np.sign(t)
    assert wrong.mean() < 0.01 and (not wrong.any() or np.abs(t[wrong]).max() < 1.0)
    # at the edges the blend rounds the corner over about one fit radius, as the nearest-sample point-to-plane
    # distance does (both are within a few tenths of a mm there; flat faces are exact for both)
    s, _ = sc.distances(Q, P, N)
    assert _rms(e[edge]) < 2.0 * _rms((s - t)[edge])


def test_torus_saddles_need_the_geometric_centre_rule():
    P, N = _torus_cloud(14000)
    rng = np.random.default_rng(4)
    Q = rng.uniform(-15, 15, (40000, 3)) * np.array([1, 1, 0.4])
    t = np.hypot(np.hypot(Q[:, 0], Q[:, 1]) - 10.0, Q[:, 2]) - 3.0
    Q, t = Q[np.abs(t) < 1.5], t[np.abs(t) < 1.5]
    inner = np.hypot(Q[:, 0], Q[:, 1]) < 10.0           # the saddle half
    d = ps.PointSdf(P, N).signed_distance(Q)
    assert _rms((d - t)[inner]) < 2e-3 and _rms((d - t)[~inner]) < 2e-3
    dp = ps.PointSdf(P, N, centre="pat").signed_distance(Q)
    assert np.mean(np.sign(dp[inner]) != np.sign(t[inner])) > 0.5


def test_noise_is_averaged_out():
    P, N = _sphere(6000)
    P = P + np.random.default_rng(5).normal(0, 0.05, P.shape)        # 0.5 % of the radius per axis
    Q = _shell(10000, 8.0, 12.0)
    t = np.linalg.norm(Q, axis=1) - 10.0
    d = ps.PointSdf(P, N).signed_distance(Q)
    s, _ = sc.distances(Q, P, N)
    assert _rms(d - t) < 0.02 and _rms(d - t) < 0.5 * _rms(s - t)
    d64 = ps.PointSdf(P, N, k_fit=64).signed_distance(Q)              # a wider fit averages more
    assert _rms(d64 - t) < _rms(d - t)


def test_holes_are_bridged_and_flagged():
    P, N = _sphere(8000)
    keep = P[:, 2] < 10.0 * math.cos(math.radians(25))              # a 25 deg cap is missing
    f = ps.PointSdf(P[keep], N[keep])
    Q = _shell(10000, 7.0, 13.0)
    t = np.linalg.norm(Q, axis=1) - 10.0
    d = f.signed_distance(Q)
    cone = Q[:, 2] / np.linalg.norm(Q, axis=1) > math.cos(math.radians(25))
    assert _rms((d - t)[~cone]) < 1e-3
    off = cone & (np.abs(t) > 0.05)
    assert np.all(np.sign(d[off]) == np.sign(t[off]))
    pole = np.array([[0.0, 0.0, 10.0]])
    assert abs(f.signed_distance(pole)[0]) < 0.05                    # the rim tori close the cap smoothly
    assert not f.covered(pole, 2.0)[0] and f.coverage(pole)[0] > 4.0


def test_unoriented_cloud():
    P, _ = _sphere(5000)
    P = P + np.random.default_rng(6).normal(0, 0.02, P.shape)
    f = ps.PointSdf(P, None)                                        # estimate, orient outward, clean flips
    Q = _shell(10000, 8.0, 12.0)
    t = np.linalg.norm(Q, axis=1) - 10.0
    d = f.signed_distance(Q)
    assert np.mean(np.sign(d) != np.sign(t)) < 0.01 and _rms(d - t) < 0.02


def test_consistent_normals_repairs_isolated_flips():
    P, N = _sphere(3000)
    bad = np.random.default_rng(7).choice(3000, 60, replace=False)
    M = N.copy()
    M[bad] *= -1
    fixed, n = ps.consistent_normals(P, M)
    assert n >= 60 and np.all(np.sum(fixed * N, 1) > 0)


# ---------------------------------------------------------------- SdfStock from the cloud
def test_sdf_stock_beats_the_mesh_route_in_the_band():
    V, F = _icosphere(4)
    V = V * 10.0
    cell = 1.0
    st_mesh = SdfStock.from_mesh(V, F, cell)
    st_pts, info = ps.sdf_stock(ps.PointSdf(V, V / 10.0), cell)
    vt = 4.0 / 3.0 * math.pi * 1000.0
    errs = {}
    for name, st in (("mesh", st_mesh), ("points", st_pts)):
        X = st.origin + cell * np.stack(np.meshgrid(*[np.arange(s) for s in st.shape], indexing="ij"), -1)
        t = np.linalg.norm(X.reshape(-1, 3), axis=1) - 10.0
        band = np.abs(t) < 2 * cell
        errs[name] = _rms(st.sdf.reshape(-1)[band] - t[band])
        assert np.all(np.sign(st.sdf.reshape(-1)[np.abs(t) > cell]) == np.sign(t[np.abs(t) > cell]))
        assert abs(st.volume() / vt - 1) < 0.01
    assert errs["points"] < 0.25 * errs["mesh"]
    blank = scanblank.blank_from_cloud(V, cell)                     # the voxel-closing route, for scale
    assert abs(st_pts.volume() / vt - 1) < abs(blank.stock.volume() / vt - 1)
    assert info["far_voxels_signed_by_growth"] == 0


def test_sdf_stock_open_scan_closed_by_a_box():
    rng = np.random.default_rng(8)
    xy = rng.uniform(0, 40, (12000, 2))
    def h(x, y):
        return 10.0 + 3.0 * np.exp(-((x - 20) ** 2 + (y - 20) ** 2) / 50.0)
    z = h(xy[:, 0], xy[:, 1])
    gx = -3.0 * np.exp(-((xy[:, 0] - 20) ** 2 + (xy[:, 1] - 20) ** 2) / 50.0) * (xy[:, 0] - 20) / 25.0
    gy = -3.0 * np.exp(-((xy[:, 0] - 20) ** 2 + (xy[:, 1] - 20) ** 2) / 50.0) * (xy[:, 1] - 20) / 25.0
    P = np.column_stack([xy, z])
    N = np.column_stack([-gx, -gy, np.ones(len(z))])
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    lo, hi = np.array([5.0, 5.0, 0.0]), np.array([35.0, 35.0, 16.0])
    st, info = ps.sdf_stock(ps.PointSdf(P, N), 0.5, lo=lo, hi=hi, box=(lo, hi))
    g = np.linspace(5, 35, 601)
    X, Y = np.meshgrid(g, g)
    v_true = float(np.trapezoid(np.trapezoid(h(X, Y), g, axis=1), g))
    assert abs(st.volume() / v_true - 1) < 0.005
    Ts = np.column_stack([X.ravel(), Y.ravel(), h(X, Y).ravel()])[::7]
    Ts = Ts[(Ts[:, 0] > 6) & (Ts[:, 0] < 34) & (Ts[:, 1] > 6) & (Ts[:, 1] < 34)]
    assert np.nanmax(np.abs(ps.sample_grid(st, Ts))) < 0.05          # zero level on the true surface (trilinear)


# ---------------------------------------------------------------- scan to rework (ZeMA)
def test_angle_criterion_finds_the_rim():
    rng = np.random.default_rng(9)
    g = np.arange(-10, 10.01, 0.5)
    X, Y = np.meshgrid(g, g)
    P = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)]) + rng.normal(0, 0.03, (X.size, 3))
    P = P[np.hypot(P[:, 0], P[:, 1]) < 10.0]
    m, gap = ps.boundary_points(P, 16, 90.0)
    r = np.hypot(P[:, 0], P[:, 1])
    assert m[r > 9.6].mean() > 0.8 and m[r < 8.0].mean() < 0.01
    assert gap[r < 8.0].max() < 90.0


def test_rework_region_on_a_bumped_scan():
    rng = np.random.default_rng(10)
    g = np.arange(0, 60.01, 0.6)
    X, Y = np.meshgrid(g, g)
    bump = 0.4 * np.exp(-((X - 20) ** 2 + (Y - 35) ** 2) / 20.0)      # leftover material, 0.4 mm high
    S = np.column_stack([X.ravel(), Y.ravel(), bump.ravel()]) + rng.normal(0, 0.01, (X.size, 3))
    S = S[np.hypot(S[:, 0] - 45, S[:, 1] - 15) > 6.0]                   # an occluded spot
    f = ps.PointSdf(S, None, viewpoint=(30.0, 30.0, 500.0))
    gd = np.arange(1, 59.01, 0.5)
    XD, YD = np.meshgrid(gd, gd)
    D = np.column_stack([XD.ravel(), YD.ravel(), np.zeros(XD.size)])  # the design: the plane z = 0
    dev = -f.signed_distance(D)
    truth = 0.4 * np.exp(-((D[:, 0] - 20) ** 2 + (D[:, 1] - 35) ** 2) / 20.0)
    covered = f.covered(D, 2.0)
    edge, _ = ps.boundary_points(f.points, 16, 90.0)
    near_edge = ps.within(f.points[edge], D, 2.0)
    m = ps.rework_mask(dev, 0.1, covered, near_edge)
    ref = truth > 0.1
    tp = (m & ref).sum()
    assert tp / m.sum() > 0.95 and tp / ref.sum() > 0.9
    lab, regs = ps.regions(D, m, 1.5, 10)
    assert len(regs) == 1
    c = (np.array(regs[0]["lo"]) + np.array(regs[0]["hi"])) / 2
    assert np.hypot(c[0] - 20, c[1] - 35) < 1.0
    assert not covered[np.hypot(D[:, 0] - 45, D[:, 1] - 15) < 3.0].any()


# ---------------------------------------------------------------- PAT's network
@pytest.mark.skipif(not WEIGHTS or not os.path.isfile(WEIGHTS), reason="LITHOCAM_PAT_WEIGHTS (.npz) not set")
def test_pat_network_forms_on_a_sphere():
    P, N = _sphere(512, 1.0)
    W = ps.load_pat_weights(WEIGHTS)
    C = ps.PatNetwork(W).forms(P, N)
    a02, a20 = np.median(C[:, 4]), np.median(C[:, 5])
    # exact: -0.5 for a unit sphere; 512 points is a quarter of the training density (2048), so within 30 %
    assert -0.65 < a02 < -0.35 and -0.65 < a20 < -0.35
    f = ps.PointSdf(P, N, forms=C, centre="pat")
    Q = _shell(4000, 0.7, 1.3)
    t = np.linalg.norm(Q, axis=1) - 1.0
    d = f.signed_distance(Q)
    assert _rms(d - t) < 0.01 and np.mean(np.sign(d) != np.sign(t)) < 0.005


@pytest.mark.skipif(not PICKLE or not os.path.isfile(PICKLE), reason="LITHOCAM_PAT_PICKLE (.pkl) not set")
def test_pat_pickle_converts_without_flax(tmp_path):
    W = ps.pat_weights_from_pickle(PICKLE, tmp_path / "w.npz")
    assert int(W["meta/k_neighbors"]) == 64 and int(W["meta/n_layers"]) == 8
    assert W["params/blocks/0/attention/query/kernel"].shape == (128, 8, 16)
    assert set(ps.load_pat_weights(tmp_path / "w.npz")) == set(W)


# ---------------------------------------------------------------- timing (reported, loose bound)
def test_timing():
    P, N = _sphere(20000)
    t0 = time.perf_counter()
    f = ps.PointSdf(P, N)
    t1 = time.perf_counter()
    Q = P[:20000] + np.random.default_rng(11).normal(0, 0.2, (20000, 3))
    f.signed_distance(Q)
    t2 = time.perf_counter()
    us_build, us_query = 1e6 * (t1 - t0) / len(P), 1e6 * (t2 - t1) / len(Q)
    print("pointsdf: build {:.0f} us/point, query {:.0f} us/point (numpy)".format(us_build, us_query))
    assert us_build < 2000 and us_query < 2000
