# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The gouge rule of the roughing (statue.rough_setup, round 11, rind): the conservative raster (zbuffer_max), the
exact square-to-square growth (dilate_square), and the straight link test (_segment_ok) together keep the tool
centre, anywhere in an allowed pixel's square, at least radius + allowance off every point of the part higher than
the tip less the allowance. Checked one-sided against an exact brute force: no pixel lets the tool into the part or
the allowance."""
import math

import numpy as np
import pytest

from lithocam import statue as S
from lithocam.sdfstock import SdfStock

from test_rough_floor import BLANK, CELL, FLUTE, RHO, STEPDOWN, STEPOVER, _box


def _soup(seed, n=40, span=60.0):
    """Triangles of every kind: small and large, flat, steep, seen edge on (vertical), and degenerate slivers."""
    rng = np.random.default_rng(seed)
    T = []
    for k in range(n):
        c = rng.uniform(-span / 2, span / 2, 2)
        s = rng.choice([0.7, 3.0, 9.0, 25.0])
        P = np.c_[c + rng.normal(0, s, (3, 2)), rng.uniform(-20, 20, 3)]
        if k % 7 == 0:                                   # vertical: the xy of the three on one line
            d = rng.normal(0, 1, 2)
            P[:, :2] = c + np.outer([0.0, s, -0.5 * s], d / np.linalg.norm(d))
        if k % 11 == 0:                                  # steep
            P[2, 2] = P[0, 2] + 80.0
        T.append(P)
    V = np.concatenate(T)
    F = np.arange(len(V)).reshape(-1, 3)
    return V, F


def _sq_dist(x, y, cx, cy, h):
    return np.hypot(np.maximum(np.abs(x - cx) - h, 0.0), np.maximum(np.abs(y - cy) - h, 0.0))


def _exact_max(V, F, cx, cy, h, R):
    """Per pixel (cx, cy arrays), the highest z of the triangles over the points whose xy lies within R of the
    closed square of half side h about (cx, cy): the most of the linear z over a convex set is at a triangle vertex
    inside, a triangle edge where it leaves the set (bisection on the convex distance along the edge), or the
    support point of the set in the direction of the slope (corner + R along it) when it lies in the triangle."""
    out = np.full(len(cx), -np.inf)
    Pt = np.asarray(V, float)[np.asarray(F)]
    for P in Pt:
        for a in range(3):                               # vertices inside
            m = _sq_dist(P[a, 0], P[a, 1], cx, cy, h) <= R
            out[m] = np.maximum(out[m], P[a, 2])
        for a, b in ((0, 1), (1, 2), (2, 0)):            # edges: the ends of the interval within R
            A, B = P[a], P[b]

            def f(t):
                X = A[None, :] + t[:, None] * (B - A)[None, :]
                return _sq_dist(X[:, 0], X[:, 1], cx, cy, h), X[:, 2]
            lo, hi = np.zeros(len(cx)), np.ones(len(cx))
            for _ in range(80):                          # ternary search of the least distance
                m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
                d1, d2 = f(m1)[0], f(m2)[0]
                lo, hi = np.where(d1 > d2, m1, lo), np.where(d1 > d2, hi, m2)
            tm = 0.5 * (lo + hi)
            inside = f(tm)[0] <= R
            for end in (0.0, 1.0):                       # bisect between the nearest point and each end
                a_, b_ = tm.copy(), np.full(len(cx), end)
                for _ in range(80):
                    mid = 0.5 * (a_ + b_)
                    ok = f(mid)[0] <= R
                    a_, b_ = np.where(ok, mid, a_), np.where(ok, b_, mid)
                z = f(a_)[1]
                out[inside] = np.maximum(out[inside], z[inside])
        u1, u2 = P[1] - P[0], P[2] - P[0]               # slope of the plane, if seen from above
        det = u1[0] * u2[1] - u2[0] * u1[1]
        if abs(det) < 1e-12:
            continue
        g = np.array([u1[2] * u2[1] - u2[2] * u1[1], u1[0] * u2[2] - u2[0] * u1[2]]) / det
        if np.linalg.norm(g) < 1e-12:
            continue
        gh = g / np.linalg.norm(g)
        sx = cx + np.where(g[0] >= 0, h, -h) + R * gh[0]
        sy = cy + np.where(g[1] >= 0, h, -h) + R * gh[1]
        w1 = ((sx - P[0, 0]) * u2[1] - u2[0] * (sy - P[0, 1])) / det
        w2 = (u1[0] * (sy - P[0, 1]) - (sx - P[0, 0]) * u1[1]) / det
        m = (w1 >= -1e-12) & (w2 >= -1e-12) & (w1 + w2 <= 1 + 1e-12)
        z = P[0, 2] + w1 * u1[2] + w2 * u2[2]
        out[m] = np.maximum(out[m], z[m])
    return out


@pytest.mark.parametrize("seed,cell,radius,allowance", [(1, 6.0, 10.0, 3.0), (2, 3.0, 10.0, 3.0),
                                                       (3, 6.0, 4.0, 1.5), (4, 2.5, 7.0, 0.0)])
def test_no_pixel_lets_the_tool_into_the_part_or_the_allowance(seed, cell, radius, allowance):
    """For every pixel: the highest part point within radius + allowance of the pixel's square, + allowance, is at
    most the rule's least tip height (exact brute force on a soup of flat, steep, vertical and sliver triangles)."""
    V, F = _soup(seed)
    rng = np.random.default_rng(seed + 100)
    g = S.Grid2.around(V[:, :2].min(0) + rng.uniform(-1, 1, 2), V[:, :2].max(0), cell, pad=6)
    Hc = S.dilate_square(S.zbuffer_max(V, F, g), (radius + allowance) / cell) + allowance
    ii, jj = np.meshgrid(np.arange(g.shape[0]), np.arange(g.shape[1]), indexing="ij")
    xy = g.xy(ii.ravel(), jj.ravel())
    M = _exact_max(V, F, xy[:, 0], xy[:, 1], 0.5 * cell, radius + allowance)
    H = Hc.ravel()
    seen = np.isfinite(M)
    assert seen.sum() > 100
    assert np.all(M[seen] + allowance <= H[seen] + 1e-7)


def test_the_raster_holds_every_point_of_a_triangle_over_its_square():
    V, F = _soup(7, n=60)
    g = S.Grid2.around(V[:, :2].min(0), V[:, :2].max(0), 4.0, pad=3)
    Hs = S.zbuffer_max(V, F, g)
    rng = np.random.default_rng(0)
    for P in V[F]:
        w = rng.dirichlet([1, 1, 1], 400)
        X = w @ P
        X = np.r_[X, P]
        for di in (-1e-9, 1e-9):                          # a point on a side counts in both squares
            i = np.floor((X[:, 0] - g.lo[0]) / g.cell + 0.5 + di).astype(int)
            j = np.floor((X[:, 1] - g.lo[1]) / g.cell + 0.5 + di).astype(int)
            assert np.all(X[:, 2] <= Hs[i, j] + 1e-7)


def test_the_square_growth_is_exact():
    """dilate_square takes a pixel exactly when the two closed squares lie within the radius."""
    for R in (0.0, 0.4, 1.0, 2.1666, 4.3333, 3.0):
        A = np.full((31, 31), -np.inf)
        A[15, 15] = 1.0
        D = S.dilate_square(A, R)
        ii, jj = np.meshgrid(np.arange(31) - 15, np.arange(31) - 15, indexing="ij")
        want = np.hypot(np.maximum(np.abs(ii) - 1, 0), np.maximum(np.abs(jj) - 1, 0)) <= R + 1e-12
        assert np.array_equal(D == 1.0, want)


def test_a_straight_link_tests_every_square_it_passes():
    g = S.Grid2(np.array([0.0, 0.0]), 3.0, (40, 40))
    rng = np.random.default_rng(5)
    for _ in range(300):
        p, q = g.xy(*rng.integers(2, 38, (2, 2)).T)
        t = np.linspace(0, 1, 20001)[:, None]
        X = p[None] * (1 - t) + q[None] * t
        u = (X - g.lo) / g.cell + 0.5
        inner = np.all(np.abs(u - np.rint(u)) > 1e-6, axis=1)       # off the sides
        sq = np.unique(np.floor(u[inner]).astype(int), axis=0)
        for i, j in sq:
            mask = np.ones(g.shape, bool)
            mask[i, j] = False
            assert not S._segment_ok(mask, g, p, q)
        assert S._segment_ok(np.ones(g.shape, bool), g, p, q)


def _posts():
    """A closed part: a square post and a block turned 30 degrees about z (two disjoint closed boxes)."""
    Vr, Fr = _box([-15, -30, -10], [15, 30, 80])
    a = math.radians(30.0)
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    V, F = S.merge_meshes(_box([-20, -20, -10], [20, 20, 100]), (Vr @ Rz.T + [55.0, 40.0, 0.0], Fr))
    return V, F[:, ::-1].copy()                          # outward faces (the box helper turns them in)


@pytest.mark.parametrize("tilt", [0.0, 60.0])
def test_the_cuts_keep_the_allowance_by_the_exact_distance(tilt):
    """Two closed posts: every cutting sample at least the allowance off the part mesh (exact distance), and the
    tool cuts more, and comes no farther, than under the rule before (centre z-buffer grown by one pixel more)."""
    V, F = _posts()
    ax = S.facing_axis(30.0, tilt, 180.0)
    cutter = S.Cutter("flat", RHO, RHO, FLUTE, RHO, 80.0)
    q = S.MeshQuery(V, F, 2 * CELL)

    def run():
        st = SdfStock.from_box(BLANK[0], BLANK[1], CELL)
        return S.rough_setup(V, F, S.Setup(30.0, tilt, ax, S.frame_z(ax)), st, cutter, STEPDOWN, STEPOVER, 3.0, 20.0,
                             CELL, query=q, check_step=1.0)
    r = run()
    assert r.gouge_mm == 0.0
    assert r.min_clearance_mm >= 3.0 - 1e-6
    zm, ds = S.zbuffer_max, S.dilate_square
    try:                                                 # the rule before round 11, rind
        S.zbuffer_max, S.dilate_square = S.zbuffer, (lambda A, R_: S.dilate(A, R_ + 1.0))
        r0 = run()
    finally:
        S.zbuffer_max, S.dilate_square = zm, ds
    assert r.min_clearance_mm <= r0.min_clearance_mm + 1e-9
    assert r.cut_area_mm2 > r0.cut_area_mm2 and r.carved_mm3 > r0.carved_mm3


def _old_segment_ok(mask, g, p, q):
    """_segment_ok before round 11, rind: samples every half cell, the nearest pixel of each."""
    L = float(np.hypot(*(np.asarray(q) - np.asarray(p))))
    n = max(int(math.ceil(L / (0.5 * g.cell))), 1)
    t = np.linspace(0.0, 1.0, n + 1)[:, None]
    i, j, ok = g.ij(np.asarray(p)[None, :] * (1 - t) + np.asarray(q)[None, :] * t)
    return bool(ok.all() and mask[i, j].all())


@pytest.mark.parametrize("tilt", [0.0, 60.0])
def test_the_rule_before_gives_the_pinned_cuts_of_before(tilt, monkeypatch):
    """With the raster, the growth, the link test and the boundary passes of before, the pocket setups give the
    cutting moves and the stock of 29c7fc6 bit for bit: these four are all that changed the cuts in this round."""
    from test_rough_ends import _cut_digest, _rough, _stock_digest
    monkeypatch.setattr(S, "zbuffer_max", S.zbuffer)
    monkeypatch.setattr(S, "dilate_square", lambda A, R_: S.dilate(A, R_ + 1.0))
    monkeypatch.setattr(S, "_segment_ok", _old_segment_ok)
    monkeypatch.setattr(S, "ROUGH_BOUNDARY_PASSES", False)
    _, st, r = _rough(tilt=tilt)
    assert (_cut_digest(r.moves), _stock_digest(st)) == AT_29C7FC6_BEFORE[tilt]


AT_29C7FC6_BEFORE = {0.0: ("58a026f8443c63df1a47cdf98b2e4840a3d2ab442e003150bb95fefa2adef095",
                           "f4b2e729c8969ab98284219b8bc65c0250c5b165e37c6ea8592f2ec21b9ac326"),
                     60.0: ("1d50a5834331c361aafbb348b7e95b7bab49c8ae8820d6acaaed1a8a398755b1",
                            "ee25507c42152846f3352f7d43a13f14dacba75f79d787b033d95b9fcb1b21c8")}


def _carved_off_the_moves(passes, tilt):
    """Stock nodes the carve of one setup marks cut that lie farther from every feed move at a level whose flutes
    hold them than the carve's own reach (the footprint's staircase kernel at its farthest, plus a node's offset
    from its pixel, half a pixel diagonal): the stock model claims stone that no move cut."""
    old = S.ROUGH_BOUNDARY_PASSES
    S.ROUGH_BOUNDARY_PASSES = passes
    try:
        V, F = _posts()
        st = SdfStock.from_box(BLANK[0], BLANK[1], CELL)
        before = st.sdf.copy()
        ax = S.facing_axis(30.0, tilt, 180.0)
        cutter = S.Cutter("flat", RHO, RHO, FLUTE, RHO, 80.0)
        r = S.rough_setup(V, F, S.Setup(30.0, tilt, ax, S.frame_z(ax)), st, cutter, STEPDOWN, STEPOVER, 3.0, 20.0,
                          CELL)
    finally:
        S.ROUGH_BOUNDARY_PASSES = old
    R = np.asarray(r.setup.frame, float)
    gone = np.argwhere((before < 0) & (st.sdf >= 0))
    Q = (st.origin + gone * st.cell) @ R.T
    one = np.zeros((15, 15), bool)
    one[7, 7] = True
    k = np.argwhere(S.dilate(one, RHO / CELL)) - 7                  # the footprint kernel, as the carve grows it
    reach = CELL * (float(np.hypot(k[:, 0], k[:, 1]).max()) + math.sqrt(2) / 2) + 1e-6
    near = np.zeros(len(Q), bool)
    tips = [np.asarray(m[1], float) @ R.T for m in r.moves]
    for k in range(1, len(r.moves)):
        a, b = tips[k - 1], tips[k]
        if r.moves[k][0] == "plunge":                    # the tool stands at the plunge's end
            a = b
        elif r.moves[k][0] != "feed" or abs(a[2] - b[2]) > 1e-9:
            continue
        d = b[:2] - a[:2]
        L2 = float(d @ d)
        t = np.clip(((Q[:, :2] - a[:2]) @ d) / L2, 0, 1) if L2 > 0 else np.zeros(len(Q))
        dist = np.linalg.norm(Q[:, :2] - (a[:2] + t[:, None] * d), axis=1)
        near |= (dist <= reach) & (Q[:, 2] >= a[2] - 1e-9) & (Q[:, 2] <= a[2] + FLUTE + 1e-9)
    return int((~near).sum()), r


@pytest.mark.parametrize("tilt", [0.0, 60.0])
def test_boundary_passes_visit_what_the_carve_claims(tilt):
    """Without the boundary passes the stock model marks nodes cut beside cut pixels off the rows that no move
    reaches; with them, none."""
    n_off, r_off = _carved_off_the_moves(False, tilt)
    n_on, r_on = _carved_off_the_moves(True, tilt)
    assert r_off.boundary_mm2 == 0.0 and r_on.boundary_mm2 > 0.0
    assert n_off > 0
    assert n_on == 0
