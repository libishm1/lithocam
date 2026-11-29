# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
"""Joint sets from a cloud: Frahan PlaneFitTests (T1, T2) and ClusteringTests (hard invariants) as seeded random
tests, plus absolute set recovery on a synthetic jointed cloud (no field data)."""
import math

import numpy as np
import pytest

from lithocam.stoneplan import joints as J
from lithocam.stoneplan.orientation import axial_angle_deg, normal_from_dip_dipdir


def _basis(rng):
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return Q[:, 0], Q[:, 1], Q[:, 2]


def _pca(P):
    c = P.mean(0)
    w, v = np.linalg.eigh((P - c).T @ (P - c))
    return v[:, 0], c


@pytest.mark.parametrize("scale", [1e-2, 1.0, 1e2])
def test_T1_plane_fit_minimizes_squared_residuals(scale):
    rng = np.random.default_rng(20260725)
    for _ in range(300):
        u, v, n0 = _basis(rng)
        c0 = rng.uniform(-1, 1, 3) * scale * 10
        m = int(rng.integers(8, 48))
        a, b, e = rng.uniform(-1, 1, (3, m)) * scale
        P = c0 + a[:, None] * u + b[:, None] * v + 0.05 * e[:, None] * n0
        n, c = _pca(P)
        sse = float((((P - c) @ n) ** 2).sum())
        for _ in range(12):
            ax = rng.normal(size=3)
            ax /= np.linalg.norm(ax)
            ang = math.radians(rng.uniform(0.5, 20.5))
            nP = n * math.cos(ang) + np.cross(ax, n) * math.sin(ang) + ax * (ax @ n) * (1 - math.cos(ang))
            off = rng.uniform(-0.3, 0.3) * scale
            assert sse <= float((((P - (c + off * nP)) @ nP) ** 2).sum()) + 1e-9 * sse + 1e-300


def test_T2_exact_plane_recovered_by_point_normals():
    rng = np.random.default_rng(77)
    u, v, n0 = _basis(rng)
    g = np.linspace(-50, 50, 30)
    A, B = np.meshgrid(g, g)
    P = A.reshape(-1, 1) * u + B.reshape(-1, 1) * v + rng.uniform(-10, 10, 3)
    nrm, eta, _, spacing = J.point_normals(P, 24)
    assert np.all(np.abs(np.abs(nrm @ n0) - 1) < 1e-9)
    assert np.all(nrm[:, 2] <= 1e-12) and float(eta.max()) < 1e-12 and spacing > 0


def _facet(n, count, rng):
    return J.Facet(np.asarray(n, float), rng.uniform(-5, 5, 3), 0.0, 0.0, np.zeros(count, dtype=int), 0.0)


def test_clustering_hard_invariants_seeded():
    """T1 partition, T2 minimum size, T3 merge separation (Lean mergeKeep_separated), T5 point share."""
    rng = np.random.default_rng(20260724)
    for _ in range(60):
        k = int(rng.integers(1, 8))
        opt = J.JointOptions(bandwidth_deg=float(rng.uniform(8, 20)), merge_deg=float(rng.uniform(5, 12)),
                             min_set_facets=int(rng.integers(2, 6)), min_point_share=0.0)
        facets = []
        for _ in range(k):
            g = normal_from_dip_dipdir(rng.uniform(5, 85), rng.uniform(0, 360))
            for _ in range(int(rng.integers(1, 41))):
                t = np.cross(g, rng.normal(size=3))
                t /= np.linalg.norm(t)
                ang = math.radians(min(abs(rng.normal()) * rng.uniform(1, 10), opt.bandwidth_deg / 2 * 0.95))
                facets.append(_facet(g * math.cos(ang) + t * math.sin(ang), int(rng.integers(0, 201)), rng))
        rng.shuffle(facets)
        sets = J.cluster_sets(facets, 1.0, opt)
        seen = [i for s in sets for i in s.facets]
        assert len(seen) == len(set(seen)) and all(0 <= i < len(facets) for i in seen)
        assert all(len(s.facets) >= opt.min_set_facets for s in sets)
        for a in range(len(sets)):
            for b in range(a + 1, len(sets)):
                assert axial_angle_deg(sets[a].pole, sets[b].pole) >= opt.merge_deg - 1e-9
        assert all(-1e-9 <= s.point_share <= 1 + 1e-9 for s in sets)
        assert sum(s.point_share for s in sets) <= 1 + 1e-4


def test_synthetic_cloud_sets_absolute_dip_direction():
    P = J.synthetic_jointed_cloud(((60.0, 90.0), (30.0, 270.0)), size=500.0, spacing=150.0, density=12.0,
                                  noise=0.3, seed=3)
    r = J.joint_sets(P)
    found = [(s.dip, s.dipdir) for s in r.sets]
    for dip, dd in ((60.0, 90.0), (30.0, 270.0)):
        assert any(abs(a - dip) < 2 and abs((b - dd + 540) % 360 - 180) < 2 for a, b in found), (dip, dd, found)
    assert "dip direction" in r.summary()


def test_fisher_stats_tight_cluster():
    rng = np.random.default_rng(5)
    g = normal_from_dip_dipdir(40, 120)
    V = []
    for _ in range(50):
        t = np.cross(g, rng.normal(size=3))
        t /= np.linalg.norm(t)
        a = math.radians(rng.uniform(0, 3))
        V.append((g * math.cos(a) + t * math.sin(a)) * (1 if rng.random() < 0.5 else -1))
    f = J.fisher_stats(V)
    assert f["K"] > 500 and f["alpha_deg"] < 1.0 and axial_angle_deg(f["mean"], g) < 0.5


def test_isrm_spacing():
    # three joints 100 apart, each with three facets: spacing = extent / joints = 200 / 3
    offs = [0, 0.5, 1.0, 100, 100.4, 101, 200, 200.3, 200.9]
    assert J.isrm_spacing(offs, 1.0) == pytest.approx(200.9 / 3)
    assert J.isrm_spacing([5.0], 1.0) == 0.0
