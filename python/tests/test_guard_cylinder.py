# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""O72: the tool bodies read as exact finite cylinders against the voxel stone nodes (stock_guard.cylinder_distance,
cylinder_gap), not only as balls about the axis (a ball at an end face reaches about r past the face)."""
import math

import numpy as np

from lithocam.studio import stock_guard as SG


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _in_cylinder(rng, tip, a, r, t0, t1, n):
    """n points uniform in the solid cylinder (and n on its surface: rims, faces, side)."""
    x = _unit(np.cross(a, [1.0, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1.0, 0]))
    y = np.cross(a, x)
    th = rng.uniform(0, 2 * math.pi, n)
    rho = r * np.sqrt(rng.uniform(0, 1, n))
    t = rng.uniform(t0, t1, n)
    # surface: half on the side, a quarter on each face
    rs = np.where(rng.uniform(size=n) < 0.5, r, r * np.sqrt(rng.uniform(0, 1, n)))
    ts = np.where(rs == r, rng.uniform(t0, t1, n), np.where(rng.uniform(size=n) < 0.5, t0, t1))
    ths = rng.uniform(0, 2 * math.pi, n)

    def pts(rho_, th_, t_):
        return tip + t_[:, None] * a + (rho_ * np.cos(th_))[:, None] * x + (rho_ * np.sin(th_))[:, None] * y
    return pts(rho, th, t), pts(rs, ths, ts)


def test_cylinder_distance_is_never_larger_than_the_exact_distance():
    """Property (many random cylinders and points): no point of the solid cylinder is nearer to p than
    cylinder_distance(p) (so it is a lower bound of the exact distance), and a dense sample of the surface comes
    within its spacing of it (tight). Inside points read negative."""
    rng = np.random.default_rng(72)
    for _ in range(60):
        tip = rng.uniform(-50, 50, 3)
        a = _unit(rng.normal(size=3))
        r = rng.uniform(2, 80)
        t0 = rng.uniform(0, 100)
        t1 = t0 + rng.uniform(5, 300)
        P = tip + rng.uniform(-1.5, 1.5, (400, 3)) * (t1 + r)
        d = SG.cylinder_distance(P, tip, a, r, t0, t1)
        Y, S = _in_cylinder(rng, tip, a, r, t0, t1, 6000)
        # lower bound: every cylinder point is at least d away (outside points)
        D = np.linalg.norm(P[:, None, :] - Y[None, :, :], axis=2).min(axis=1)
        out = d > 0
        assert np.all(d[out] <= D[out] + 1e-9)
        Ds = np.linalg.norm(P[:, None, :] - S[None, :, :], axis=2).min(axis=1)
        assert np.all(d[out] <= Ds[out] + 1e-9)
        # tight: within the surface sample's spacing (loose: a few mm on the largest cylinders)
        sp = 3.0 * math.sqrt((2 * math.pi * r * (t1 - t0) + 2 * math.pi * r * r) / 6000.0)
        assert np.all(Ds[out] - d[out] <= sp)
        # inside: negative, and minus the distance to the nearest face
        v = P - tip
        t = v @ a
        rho = np.linalg.norm(v - t[:, None] * a, axis=1)
        ins = (rho < r) & (t > t0) & (t < t1)
        assert np.all(d[ins] < 0)
        assert np.allclose(-d[ins], np.minimum.reduce([r - rho[ins], t[ins] - t0, t1 - t[ins]]))


def _stone_model(rng, cell=6.0):
    """A random voxel stone: a block with random pits (the stock values are distances, so the stone set is f < h)."""
    n = 40
    X = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).astype(float) * cell
    f = np.maximum.reduce([np.abs(X[..., 0] - 120) - 70, np.abs(X[..., 1] - 120) - 70, X[..., 2] - 90])
    for _ in range(6):
        c = rng.uniform(40, 200, 3)
        f = np.maximum(f, rng.uniform(10, 30) - np.linalg.norm(X - c, axis=-1))
    return SG.StockModel(f.astype(np.float32), np.zeros(3), cell, band=3.0)


def _cube_samples(C, half, n):
    """Dense points of a cube (centre C, half side): an n x n grid on each face (edges and corners included) and an
    interior grid."""
    s = np.linspace(-half, half, n)
    U, V = [x.ravel() for x in np.meshgrid(s, s, indexing="ij")]
    out = []
    for ax in range(3):
        for side in (-half, half):
            P = np.empty((len(U), 3))
            P[:, ax] = side
            P[:, (ax + 1) % 3], P[:, (ax + 2) % 3] = U, V
            out.append(P)
    m = np.linspace(-half, half, 7)
    out.append(np.stack(np.meshgrid(m, m, m, indexing="ij"), -1).reshape(-1, 3))
    return np.asarray(C, float) + np.concatenate(out)


def _box_distance(P, C, half):
    """Exact distance from points P (n, 3) to the cubes C (m, 3) of half side `half`: (n, m)."""
    e = np.maximum(np.abs(P[:, None, :] - C[None, :, :]) - half, 0.0)
    return np.linalg.norm(e, axis=2)


def test_cylinder_cube_distance_is_a_bound_never_under_the_ball():
    """Property (many random cylinders and cubes): the cube read is never above the brute-force least cylinder
    distance over a dense sample of the cube (41 x 41 per face), never above the least distance from a dense sample
    of the cylinder to the cube, never under the ball bound (cylinder_distance(centre) - half sqrt 3), and close to
    the dense referee (tight)."""
    rng = np.random.default_rng(1202)
    slack, lifted = [], 0
    for case in range(400):
        a = _unit(rng.normal(size=3)) if case % 3 else np.eye(3)[case % 9 // 3] * rng.choice([-1.0, 1.0])
        tip = rng.uniform(-50, 50, 3)
        r = rng.uniform(2, 80)
        t0 = rng.uniform(0, 50)
        t1 = t0 + rng.uniform(5, 300)
        half = 3.0 if case % 2 else rng.uniform(0.5, 10.0)
        x = _unit(np.cross(a, [1.0, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1.0, 0]))
        y = np.cross(a, x)
        th = rng.uniform(0, 2 * math.pi)
        t = rng.uniform(t0 - 25, t1 + 25)
        rho = rng.uniform(0, r + 25)
        C = tip + t * a + rho * (math.cos(th) * x + math.sin(th) * y)
        b = SG.cylinder_cube_distance(C[None], half, tip, a, r, t0, t1)[0]
        ball = SG.cylinder_distance(C[None], tip, a, r, t0, t1)[0] - half * math.sqrt(3.0)
        assert b >= ball - 1e-9
        lifted += b > ball + 1e-6
        dense = SG.cylinder_distance(_cube_samples(C, half, 41), tip, a, r, t0, t1).min()
        assert b <= dense + 1e-9
        Y, S = _in_cylinder(rng, tip, a, r, t0, t1, 4000)
        assert b <= _box_distance(np.concatenate([Y, S]), C[None], half).min() + 1e-9
        if dense > 0:                                # tightness on separated pairs (an overlap is refused anyway)
            slack.append(dense - b)
    slack = np.asarray(slack)
    assert lifted > 300                              # not vacuous: the cube read lifts most cases over the ball
    assert len(slack) > 100
    # the dense referee itself sits up to about a sample spacing (2 half / 40) above the exact distance
    assert np.median(slack) < 0.01 and slack.max() < 0.5


def test_cylinder_gap_bounds_the_voxel_stone_and_beats_the_balls_by_at_most_the_bulge():
    """The guard's body gap with the cylinder read: never larger than the exact distance from the cylinder to the
    voxel stone (union of the stone nodes' cubes, side one cell; brute force over dense cube samples and over
    cylinder points), never under the old ball bound, and never above it by more than the balls' reach past the
    body (the bulge, r_ball) plus the bound grid's own slack (a cell diagonal)."""
    rng = np.random.default_rng(5)
    m = _stone_model(rng)
    N = m.origin + np.argwhere(m.stone) * m.cell
    stack = [("shank", "shank", 10.0, 45.0, 80.0), ("nose", "spindle", 25.0, 80.0, 125.0),
             ("body", "spindle", 75.0, 125.0, 455.0)]
    clear = {"shank": 10.0, "spindle": 10.0}
    g = SG.StockGuard(None, None, np.eye(4), np.eye(4), 0.0, m, stack, clear)
    tips = rng.uniform([40, 40, 60], [200, 200, 160], (40, 3))
    axes = _unit(rng.normal(size=(40, 3)) * [0.4, 0.4, 1.0] + [0, 0, 1.2])
    old = g.body_gaps(tips, axes, refine=False)
    new = g.body_gaps(tips, axes)
    pad = g._pad_of()
    refined = 0
    for k, (nm, cls, r, t0, t1) in enumerate(stack):
        rb = float(g._r[g._body == k].max())
        pk = float(pad[g._body == k].max())
        for i in range(len(tips)):
            assert new[i, k] >= old[i, k] - 1e-9
            assert new[i, k] <= old[i, k] + rb + m.cell * math.sqrt(3) + 1e-6
            if new[i, k] > old[i, k]:
                refined += 1
            # the cube read is never under the old node read (least distance to a node less h)
            d = SG.cylinder_distance(N, tips[i], axes[i], r, t0, t1)
            c = SG.cylinder_gap(m, tips[i], axes[i], r, t0, t1, 250.0)
            assert c >= min(250.0, d.min()) - m.h - 1e-9
            # exact voxel (cube) distance of the cylinder, by brute force over the cubes near it
            near = np.argsort(d)[:12]
            dense = min(SG.cylinder_distance(_cube_samples(N[j], m.cell / 2, 13), tips[i], axes[i], r, t0, t1).min()
                        for j in near) - pk
            assert new[i, k] <= dense + 1e-6
            Y, S = _in_cylinder(rng, tips[i], axes[i], r, t0, t1, 1500)
            near = np.argsort(d)[:200]
            brute = _box_distance(np.concatenate([Y, S]), N[near], m.cell / 2).min() - pk
            assert new[i, k] <= brute + 1e-6
    assert refined > 0                                   # not vacuous: the cylinder read lifted some gaps


def test_end_face_no_longer_bulges():
    """A wide body (r 75) hovering 20 mm over a flat stone top face: the balls read it some 50 mm inside, the
    cylinder read gives the true gap to the top cubes (half a cell over the top nodes) less the pad."""
    cell = 6.0
    n = 50
    X = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).astype(float) * cell
    f = X[..., 2] - 120.0                                  # stone below z = 120 (nodes at 0, 6, ..., 120)
    m = SG.StockModel(f.astype(np.float32), np.zeros(3), cell, band=3.0)
    g = SG.StockGuard(None, None, np.eye(4), np.eye(4), 0.0, m, [("body", "spindle", 75.0, 125.0, 455.0)],
                      {"spindle": 10.0})
    z = np.array([[0, 0, 1.0]])
    pk = float(g._pad_of().max())
    # 12 mm over the top nodes: the exact read, under the 10 mm clearance once h and the pad are taken
    tip = np.array([150.0, 150.0, 120.0 + 12.0 - 125.0])
    old = g.body_gaps(tip[None], z, refine=False)[0, 0]
    new = g.body_gaps(tip[None], z)[0, 0]
    assert old < -30.0
    # (the cubes under the rim of the face converge to it by alternating projections: within 0.01 mm, never above)
    assert 12.0 - cell / 2 - pk - 0.01 <= new <= 12.0 - cell / 2 - pk + 1e-9
    mm, gap, b = g.gaps_at(tip[None], z)
    assert mm[0] == new - 10.0 and gap[0] == new and b[0] == 0
    # 20 mm over: no node within the read's reach, the bound of the reach decides it clear
    tip = np.array([150.0, 150.0, 120.0 + 20.0 - 125.0])
    assert g.body_gaps(tip[None], z, refine=False)[0, 0] < -30.0
    mm, gap, b = g.gaps_at(tip[None], z)
    assert mm[0] >= 0 and gap[0] <= 20.0 - cell / 2 - pk
