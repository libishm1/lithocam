# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
"""BlockCutOpt, RecoveryCascade and the convex clip: Frahan ClipTests / HrepTests (CsCheck properties, mirrored by
lean/Lithocam/Clip.lean) as seeded random tests, and RecoveryCascadeTests on the same synthetic DFN recipe."""
import math

import numpy as np
import pytest

from lithocam.stoneplan import blockcut as B
from lithocam.stoneplan.polyhedron import ConvexPolyhedron, OrientedBlock

N = 3000


def _block(rng):
    return OrientedBlock.yawed(*rng.uniform(-5, 5, 3), rng.uniform(0, 2 * math.pi), *rng.uniform(0.1, 3, 3))


def _plane(rng):
    return rng.uniform(-7, 7, 3), rng.uniform(-1, 1, 3)


def test_unclipped_volume_matches_box():
    rng = np.random.default_rng(1)
    for _ in range(N):
        b = _block(rng)
        assert ConvexPolyhedron.from_oriented_block(b).volume() == pytest.approx(b.volume, rel=1e-9)


def test_single_clip_measure_le_subset_feasible():
    """clip_measure_le, clip_subset, and the kept side of the plane."""
    rng = np.random.default_rng(2)
    for _ in range(N):
        b, (p, n) = _block(rng), _plane(rng)
        if n @ n < 1e-4:
            continue
        P = ConvexPolyhedron.from_oriented_block(b)
        v0 = P.volume()
        C = P.clip(p, n)
        assert C.volume() <= v0 + 1e-6 * v0 + 1e-9
        tol = 1e-6 * max(b.half) + 1e-9
        u = n / np.linalg.norm(n)
        for x in C.verts:
            assert np.all(np.abs(b.local(x)) <= np.asarray(b.half) + tol)
            assert (x - p) @ u <= tol


def test_clip_chain_non_increasing():
    rng = np.random.default_rng(3)
    for _ in range(N // 3):
        P = ConvexPolyhedron.from_oriented_block(_block(rng))
        for _ in range(3):
            p, n = _plane(rng)
            if n @ n < 1e-4:
                continue
            Q = P.clip(p, n)
            assert Q.volume() <= P.volume() + 1e-6 * P.volume() + 1e-9
            P = Q


def test_clip_idempotent_break_rate_zero():
    """clip_idempotent: Frahan's pre-guard kernel broke on ~2.8 % of repeated cuts; the guarded port on 0."""
    rng = np.random.default_rng(20260724)
    breaks = 0
    for _ in range(N):
        b, (p, n) = _block(rng), _plane(rng)
        if n @ n < 1e-4:
            continue
        once = ConvexPolyhedron.from_oriented_block(b).clip(p, n)
        twice = once.clip(p, n)
        if abs(once.volume() - twice.volume()) > 1e-6 * max(once.volume(), 1e-9) + 1e-9:
            breaks += 1
    assert breaks == 0


def test_clip_both_conserves_material():
    rng = np.random.default_rng(4)
    for _ in range(N):
        b, (p, n) = _block(rng), _plane(rng)
        if n @ n < 1e-4:
            continue
        P = ConvexPolyhedron.from_oriented_block(b)
        k, d = P.clip_both(p, n)
        assert k.volume() + d.volume() == pytest.approx(P.volume(), rel=1e-6, abs=1e-9)


def test_hrep_round_trip():
    """HrepTests: box -> inequalities -> vertex enumeration gives the same volume and contains its centre."""
    rng = np.random.default_rng(5)
    for _ in range(200):
        b = _block(rng)
        P = ConvexPolyhedron.from_oriented_block(b)
        Q = ConvexPolyhedron.from_inequalities(P.inequalities())
        assert Q is not None and Q.volume() == pytest.approx(P.volume(), rel=1e-6)
        assert Q.contains(b.center, 1e-9) and Q.signed_gap(b.center) < 0


# ---------------------------------------------------------------- BlockCutOpt + cascade (metres, as in Frahan)
AREA = (0.0, 0.0, 0.0, 27.0, 65.0, 0.8)


def dfn(n, area, seed):
    """Random triangle facets in the area (the RecoveryCascadeTests DFN recipe; numpy RNG, not .NET's)."""
    rng = np.random.default_rng(seed)
    T = []
    for _ in range(n):
        c = np.asarray(area[:3]) + rng.random(3) * (np.asarray(area[3:]) - np.asarray(area[:3]))
        r = 0.5 + rng.random() * 2.5
        tri = []
        for j in range(3):
            a = 2 * math.pi * (j + rng.random()) / 3
            tri.append((c[0] + r * math.cos(a), c[1] + r * math.sin(a), c[2] + (rng.random() - 0.5) * r))
        T.append(tri)
    return np.asarray(T)


def opt(bx, by, bz, kerf=0.05):
    return B.BlockCutOptions(bx, by, bz, kerf, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)


def test_cascade_reduces_to_baseline_single_scale():
    F = dfn(180, AREA, 11)
    base = B.solve(AREA, F, opt(3, 2, 0.8))
    c = B.run_cascade(AREA, F, [B.ScaleSpec(opt(3, 2, 0.8), 0.0)])
    assert c.tiers[0].count == base.intact and c.cracked_routed == 0
    assert c.total_volume == pytest.approx(base.intact * 3 * 2 * 0.8)


def test_cascade_crack_routing_monotone_and_threshold():
    F = dfn(180, AREA, 11)
    b, sl, ti = (B.ScaleSpec(opt(3, 2, 0.8), 0.0), B.ScaleSpec(opt(1, 1, 0.4), 0.0), B.ScaleSpec(opt(.5, .5, .2), 0.0))
    c1, c2, c3 = (B.run_cascade(AREA, F, s) for s in ([b], [b, sl], [b, sl, ti]))
    assert c2.tiers[1].count > 0 and c2.total_volume > c1.total_volume
    assert c3.total_volume >= c2.total_volume - 1e-9 and c3.residual_volume <= c2.residual_volume + 1e-9
    assert c2.residual_volume <= c1.residual_volume + 1e-9
    hi = B.run_cascade(AREA, F, [b, B.ScaleSpec(opt(1, 1, 0.4), 1e6)])
    assert hi.tiers[1].count == 0 and hi.cracked_routed == 0
    again = B.run_cascade(AREA, F, [b, sl])
    assert (again.total_count, again.total_volume, again.cracked_routed) == (c2.total_count, c2.total_volume,
                                                                              c2.cracked_routed)


def test_cascade_zero_fracture_full_recovery():
    far = np.asarray([[(1000, 1000, 1000), (1001, 1000, 1000), (1000, 1001, 1000)]], float)
    c = B.run_cascade(AREA, far, [B.ScaleSpec(opt(3, 2, 0.8), 0.0), B.ScaleSpec(opt(1, 1, 0.4), 0.0)])
    assert c.cracked_routed == 0 and c.residual_count == 0
    assert c.tiers[0].count == B.count_intact(AREA, np.zeros((0, 3, 3)), opt(3, 2, 0.8), 0.0) > 0


def test_solve_rotates_to_avoid_a_fracture_grid():
    """Fractures every 2 m along x tilted 30 deg: the sweep finds a yaw with more intact blocks than psi = 0."""
    area = (0.0, 0.0, 0.0, 12.0, 12.0, 1.0)
    F = np.concatenate([B.plane_fracture(area, (x, 6.0, 0.5), (math.cos(math.radians(30)),
                                                                 math.sin(math.radians(30)), 0.0))
                        for x in np.arange(1.0, 12.0, 2.0)])
    o = B.BlockCutOptions(1.8, 0.9, 1.0, 0.01, 0.0, math.radians(90), math.radians(5), 0.5, 0.25, 0.5, 0.25)
    r = B.solve(area, F, o)
    assert r.intact >= B.count_intact(area, F, o, 0.0) and r.evaluations == 19 * 5 * 5
    assert 0 < r.recovery_percent < 100
