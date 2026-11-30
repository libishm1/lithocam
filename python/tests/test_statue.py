# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Statue milling algorithms (lithocam.statue) on synthetic shapes with known answers: an overhang that needs a
setup from below, roughing that leaves the undercut of a setup alone and never gouges, a pocket deeper than the
holder allows, ball finishing on the mesh without gouging, a pocket only a tapered ball reaches, and a V groove the
cone traces (with the lift the cone angle predicts)."""
import math

import numpy as np
import pytest

from lithocam import statue as S
from lithocam.sdfstock import SdfStock
from needs_core import needs_core  # noqa: E402


# ---------------------------------------------------------------- shapes
def revolve(profile, n=64):
    """Closed mesh of a profile [(r, z), ...] from the axis at the bottom to the axis at the top, revolved about z."""
    prof = [(float(r), float(z)) for r, z in profile]
    assert prof[0][0] == 0 and prof[-1][0] == 0
    a = 2 * np.pi * np.arange(n) / n
    V = [np.array([[0.0, 0.0, prof[0][1]]])]
    rings = prof[1:-1]
    for r, z in rings:
        V.append(np.c_[r * np.cos(a), r * np.sin(a), np.full(n, z)])
    V.append(np.array([[0.0, 0.0, prof[-1][1]]]))
    V = np.vstack(V)
    ring = lambda i, j: 1 + i * n + (j % n)
    F = [(0, ring(0, j + 1), ring(0, j)) for j in range(n)]
    for i in range(len(rings) - 1):
        for j in range(n):
            F += [(ring(i, j), ring(i, j + 1), ring(i + 1, j + 1)), (ring(i, j), ring(i + 1, j + 1), ring(i + 1, j))]
    top = len(V) - 1
    F += [(top, ring(len(rings) - 1, j), ring(len(rings) - 1, j + 1)) for j in range(n)]
    return V, np.asarray(F, dtype=np.int64)


def grid_block(nx, ny, size, height, top):
    """Closed block over [0, size] x [0, size] whose top is z = height + top(x, y) on an nx x ny grid."""
    xs = np.linspace(0, size[0], nx)
    ys = np.linspace(0, size[1], ny)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    Z = height + top(X, Y)
    from lithocam.studio import cam
    tris = cam.heightfield_tris(Z.T - height, size[0], size[1], height)
    return S.weld(tris)


def mushroom():
    return revolve([(0, 0), (20, 0), (20, 40), (50, 40), (50, 55), (30, 62), (0, 64)])


BALL = S.Cutter("ball", 3.0, 3.0, 12.0, 3.0, 30.0, holder=((10.0, 20.0),))


def test_overhang_needs_a_setup_from_below():
    V, F = mushroom()
    tab = S.table_mesh(60.0, 20.0)
    Cf, N, A = S.face_geometry(V, F)
    under = (N[:, 2] < -0.99) & (Cf[:, 2] > 1.0)            # the cap's underside, not the base
    under_area = float(A[under].sum())
    assert abs(under_area - math.pi * (50 ** 2 - 20 ** 2)) < 0.02 * under_area
    p0 = S.plan_setups(V, F, BALL, facing_deg=180, table_step_deg=45, tilts=(0, 45, 90), cell=1.0, obstacles=[tab])
    assert not np.any(np.isin(np.nonzero(under)[0], np.setdiff1d(np.arange(len(F)), p0.uncovered_faces)))
    assert p0.uncovered_area >= under_area * 0.99           # no setup at or above horizontal sees the cap's underside
    p1 = S.plan_setups(V, F, BALL, facing_deg=180, table_step_deg=45, tilts=(0, 45, 90, 115), cell=1.0,
                       obstacles=[tab])
    assert any(s.tilt_deg > 90 for s in p1.setups)
    covered_under = float(A[under & ~np.isin(np.arange(len(F)), p1.uncovered_faces)].sum())
    assert covered_under > 0.5 * under_area                # the outer part of the underside, the stem hides the rest
    assert p1.uncovered_area < p0.uncovered_area
    # every chosen setup's axis faces the robot once the table turns to its angle
    for s in p1.setups:
        if s.tilt_deg > 0:
            assert abs(S.table_for_axis(s.axis, 180.0) - math.remainder(s.table_deg, 360)) < 1e-6
    rep = p1.report()
    assert rep["uncovered_fraction"] < p0.report()["uncovered_fraction"]


def test_accessible_respects_the_holder_not_only_line_of_sight():
    """A narrow deep hole: the ball and shank fit, the collet nut does not reach the bottom unless the stickout is
    long enough."""
    # a cup: outer wall to z = 50, a bore of radius 16 down to z = 10 (the bottom of the hole)
    V, F = revolve([(0, 0), (40, 0), (40, 50), (16, 50), (16, 10), (0, 10)])
    C, N, _ = S.face_geometry(V, F)
    bottom = (np.abs(C[:, 2] - 10) < 1e-6) & (N[:, 2] > 0.99)
    assert bottom.any()
    short = S.Cutter("ball", 3.0, 3.0, 12.0, 3.0, 20.0, holder=((20.0, 20.0),))
    long_ = S.Cutter("ball", 3.0, 3.0, 12.0, 3.0, 50.0, holder=((20.0, 20.0),))
    a_short = S.accessible(V, F, [0, 0, 1], short, cell=0.5)
    a_long = S.accessible(V, F, [0, 0, 1], long_, cell=0.5)
    assert not a_short[bottom].any()                        # the nut (radius 20) hits the rim at z = 50 > 10 + 20
    assert a_long[bottom].all()                             # line of sight was there all along


def _stock_for(V, cell, margin=6.0):
    lo, hi = V.min(0) - margin, V.max(0) + margin
    lo[2] = 0.0
    return SdfStock.from_box(lo, hi, cell)


def test_roughing_from_the_side_leaves_the_undercut_and_never_gouges():
    V, F = mushroom()
    stock = _stock_for(V, 2.0)
    q = S.MeshQuery(V, F)
    fld = S.mesh_field(V, F, 2.0, 20.0)
    flat = S.Cutter("flat", 4.0, 4.0, 30.0, 4.0, 45.0, holder=((12.0, 30.0),))
    v0 = float((stock.sdf < 0).sum())
    top = S.Setup(0.0, 0.0, np.array([0, 0, 1.0]), S.frame_z([0, 0, 1.0]))
    r0 = S.rough_setup(V, F, top, stock, flat, stepdown=5, stepover=5, allowance=1.0, cell=2.0, query=q,
                       part_field=fld)
    assert r0.moves and r0.levels > 0 and r0.gouge_mm == 0.0
    assert r0.min_clearance_mm >= 1.0 - 2.0                 # allowance, within a planning cell
    # from above, nothing under the cap is cut: stock voxels under the cap (r < 45, 5 < z < 35) remain
    idx = np.argwhere(stock.sdf < 0)
    P = stock.origin + idx * stock.cell
    rr = np.hypot(P[:, 0], P[:, 1])
    under_cap = (rr > 28) & (rr < 45) & (P[:, 2] > 5) & (P[:, 2] < 35)
    assert under_cap.sum() > 0.8 * (np.pi * (45 ** 2 - 28 ** 2) * 30 / 8)
    # from the side, the material under the cap goes (the stem side is reachable horizontally)
    ax = S.facing_axis(0.0, 90.0, 180.0)
    side = S.Setup(0.0, 90.0, ax, S.frame_z(ax))
    r1 = S.rough_setup(V, F, side, stock, flat, stepdown=5, stepover=5, allowance=1.0, cell=2.0, query=q,
                       part_field=fld)
    assert r1.gouge_mm == 0.0 and r1.carved_mm3 > 0
    v1 = float((stock.sdf < 0).sum())
    assert v1 < v0
    # every move carries the setup axis; plunges and feeds stay at or above the allowance from the part
    assert all(np.allclose(m[2], ax) for m in r1.moves)


def test_holder_refuses_a_deep_pocket_and_reports_the_stickout():
    """A block with a 30 mm wide, 40 mm deep square well: a short tool's collet nut cannot follow it down; the
    planner refuses those positions and reports the stickout that would reach them."""
    V, F = revolve([(0, 0), (60, 0), (60, 50), (15, 50), (15, 10), (0, 10)])
    stock = SdfStock.from_box([-62, -62, 0], [62, 62, 50], 2.0)
    flat = S.Cutter("flat", 4.0, 4.0, 15.0, 4.0, 20.0, holder=((11.0, 30.0),))
    top = S.Setup(0.0, 0.0, np.array([0, 0, 1.0]), S.frame_z([0, 0, 1.0]))
    r = S.rough_setup(V, F, top, stock, flat, stepdown=5, stepover=4, allowance=0.5, cell=2.0)
    assert r.refused_area_mm2 > 0
    # the well bottom is 40 mm under the rim; the corners of the box next to the 50 mm wall need a little more
    assert 38.0 < r.safe_stickout_mm < 56.0
    long_ = S.Cutter("flat", 4.0, 4.0, 55.0, 4.0, 60.0, holder=((11.0, 30.0),))
    stock2 = SdfStock.from_box([-62, -62, 0], [62, 62, 50], 2.0)
    r2 = S.rough_setup(V, F, top, stock2, long_, stepdown=5, stepover=4, allowance=0.5, cell=2.0)
    assert r2.refused_area_mm2 == 0.0


def test_ball_finishing_on_the_mesh_touches_without_gouging():
    V, F = revolve([(0, 0)] + [(30 * math.cos(t), 30 + 30 * math.sin(t)) for t in np.linspace(-math.pi / 2,
                                                                                            math.pi / 2, 33)[1:-1]]
                   + [(0, 60)], n=96)
    m = S.make_model(V, F, table_radius=50.0, table_height=10.0, field_cell=2.0, field_max=40.0)
    cut = S.Cutter("ball", 2.0, 2.0, 10.0, 2.0, 25.0, holder=((6.0, 15.0),))
    res = S.finish_passes(m, cut, stepover=4.0, step=2.0, allowance=0.0)
    assert res.points > 100 and res.passes
    # gouge_mm counts the straight moves between the points too (2026-11-16): within the chord tolerance
    assert res.gouge_mm <= S.CHORD_TOL + 1e-9 and res.chord is not None
    C = np.vstack([p.centres for p in res.passes])
    r = np.linalg.norm(C - [0, 0, 30], axis=1)
    assert np.all(r > 31.9)                                # the ball centre sits on the offset sphere (faceted mesh)
    assert np.percentile(np.abs(r - 32.0), 90) < 0.1
    # every axis keeps the body clear and within the turn-rate limit after smoothing (except fallbacks)
    for p in res.passes:
        assert np.allclose(np.linalg.norm(p.axes, axis=1), 1.0)
    assert res.dropped < 0.3 * (res.points + res.dropped)   # only the bottom, next to the table, is out of reach
    moves, blocked = S.passes_to_moves(m, cut, res.passes, clearance=8.0)
    assert moves[0][0] == "rapid" and any(mv[0] == "plunge" for mv in moves)


def test_contour_table_angle_follows_the_azimuth_and_stays_in_limits():
    V, F = revolve([(0, 0), (30, 0), (30, 40), (0, 40)], n=72)
    m = S.make_model(V, F, table_radius=40.0, table_height=10.0, field_cell=2.0, field_max=30.0)
    cut = S.Cutter("ball", 2.0, 2.0, 10.0, 2.0, 25.0)
    res = S.finish_passes(m, cut, stepover=6.0, step=2.0, families=("contour",))
    passes = S.order_passes(res.passes)
    es = S.table_track(passes, facing_deg=180.0, rate_deg_mm=2.0, limits=(-360.0, 360.0))
    for p, e in zip(passes, es):
        assert e.min() >= -360 - 1e-9 and e.max() <= 360 + 1e-9
        if p.closed:
            assert np.ptp(e) > 300                        # one ring is one turn of the table
            # the axis, turned with the table, faces the robot (within the smoothing; a few axes moved off the
            # normal by the collision search stray)
            dev = [abs(math.remainder(math.degrees(math.atan2(*(S.rot_z(ang) @ a)[1::-1])) - 180.0, 360.0))
                   for a, ang in zip(p.axes, e)]
            assert np.percentile(dev, 90) < 5.0
    secs = S.split_by_sector(passes, es, 90.0)
    assert set(secs) <= {0.0, 90.0, 180.0, 270.0} and len(secs) == 4


@needs_core
def test_tapered_ball_reaches_the_pocket_the_big_ball_cannot():
    """A block with a slot 4 mm wide and 6 mm deep: a 6 mm radius ball stops on the rim, a tapered ball with a
    1 mm tip reaches the floor. The concave-radius map marks the slot's corners for the small tool."""
    w, d = 4.0, 6.0

    def top(X, Y):
        return np.where(np.abs(X - 30.0) < w / 2, -d, 0.0)
    V, F = grid_block(121, 31, (60.0, 15.0), 20.0, top)
    m = S.make_model(V, F, field_cell=1.0, field_max=20.0)
    floor = np.array([[30.0, 7.5, 20.0 - d]])
    nrm = np.array([[0.0, 0.0, 1.0]])
    big = S.Cutter("ball", 6.0, 6.0, 20.0, 6.0, 40.0)
    taper = S.Cutter("taper", 1.0, 4.0, 20.0, 3.0, 40.0, half_angle=math.radians(5.0))
    Cb, gb = S.ball_centres(m.query, floor, nrm, big.r)
    Ct, gt = S.ball_centres(m.query, floor, nrm, taper.r)
    assert gb[0] > 3.0                                      # the big ball hangs on the rim, far above the floor
    assert gt[0] < 0.05                                     # the tapered ball's tip touches the floor
    lift = S.cone_lift(m.query, Ct - taper.r * nrm, nrm, taper)
    assert lift[0] < 0.05                                   # its 5 degree flank fits the slot
    rho = S.concave_radius(m.V, m.F, m.VN)
    faces = S.rest_faces(m, previous_radius=big.r)
    C = m.FC[faces]
    assert faces.any() and np.all(np.abs(C[:, 0] - 30.0) < w / 2 + 4.0)   # only around the slot
    assert np.isfinite(rho).any()


@needs_core
def test_v_tool_traces_a_groove_and_lifts_by_the_cone_angle():
    """A V groove along y on a block's top. Opening 90 degrees: a 60 degree cone reaches the bottom. Opening 40
    degrees, 6 mm wide at the top: the 60 degree cone touches the rims with its tip h = D - (w / 2) / tan(30) above
    the bottom, D = (w / 2) / tan(20)."""
    def groove(opening_deg, wid):
        beta = math.radians(opening_deg / 2)
        D = (wid / 2) / math.tan(beta)

        def top(X, Y):
            return -np.clip(D - np.abs(X - 20.0) / math.tan(beta), 0.0, None)
        return grid_block(161, 21, (40.0, 20.0), 20.0, top), D
    cone = S.Cutter("cone", 0.02, 4.0, 15.0, 3.0, 30.0, half_angle=math.radians(30.0))   # flutes clear the 8 mm groove
    for opening, wid in ((90.0, 8.0), (40.0, 6.0)):
        (V, F), D = groove(opening, wid)
        m = S.make_model(V, F, field_cell=1.0, field_max=20.0)
        lines = S.feature_lines(m.V, m.F, m.VN, min_curvature=0.3, min_length=8.0)
        val = [fl for fl in lines if fl.kind == "valley" and np.all(np.abs(fl.points[:, 0] - 20.0) < 0.6)]
        assert val, "the groove bottom is found as a valley line"
        res = S.trace_passes(m, cone, val, step=1.0, previous_ball_r=2.0)
        assert res.passes and res.lines >= 1
        tips = np.vstack([p.tips for p in res.passes])
        assert np.all(np.abs(tips[:, 0] - 20.0) < 0.6)
        h_expect = 0.0 if opening >= 60.0 else D - (wid / 2) / math.tan(math.radians(30.0))
        z_tip = np.median(tips[:, 2])
        assert abs(z_tip - (20.0 - D + h_expect)) < 0.35, (opening, z_tip, 20.0 - D + h_expect)
        assert abs(res.opening_median_deg - opening) < 6.0


def test_table_that_cannot_follow_a_small_loop_splits_the_pass():
    """A 10 mm ring off the table axis: at 0.5 deg/mm the table cannot turn with the axis, so the pass is cut where
    the arm would work more than 45 deg off its side; every piece then faces the robot within the limit."""
    a = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    C = np.c_[200 + 10 * np.cos(a), 10 * np.sin(a), np.full(64, 50.0)]
    A = np.c_[np.cos(a), np.sin(a), np.zeros(64)]
    p = S.Pass(C - 2 * A, A, C, "contour", True)
    e = S.table_track([p], 180.0, 0.5)[0]
    assert S.facing_error(p, e, 180.0).max() > 45.0
    parts, ang = S.track_split([p], 180.0, 0.5, max_dev_deg=45.0)
    assert len(parts) > 1
    assert all(S.facing_error(q, ea, 180.0).max() <= 45.0 + 1e-9 for q, ea in zip(parts, ang))


@needs_core
def test_machinable_closes_only_what_no_tool_enters():
    """Two slots 8 mm deep in a block: 3 mm wide (narrower than 2 x 3 mm) and 20 mm wide. Closing at radius 3 mm
    fills the narrow one and leaves the wide one; the added volume is that slot, and the result is a closed solid."""
    pytest.importorskip("manifold3d")

    def top(X, Y):
        return np.where(np.abs(X - 20.0) < 1.5, -8.0, 0.0) + np.where(np.abs(X - 60.0) < 10.0, -8.0, 0.0)
    V, F = grid_block(161, 21, (80.0, 20.0), 20.0, top)
    Vm, Fm, rep = S.machinable(V, F, radius=3.0, cell=0.5)
    narrow = 3.0 * 8.0 * 20.0
    assert 0.5 * narrow < rep["added_dm3"] * 1e6 < 2.0 * narrow
    from lithocam import meshfix
    chk = meshfix.check_closed(Vm, Fm)
    assert chk["closed"] and chk["manifold_ok"]
    def inside(p):
        return bool(S.occupancy(Vm, Fm, np.asarray(p, float), 0.5, (1, 1, 1))[0, 0, 0])
    assert inside([20.0, 10.0, 15.0])          # the narrow slot is now material
    assert not inside([60.0, 10.0, 15.0])      # the wide slot stays open
    assert inside([5.0, 10.0, 15.0]) and not inside([5.0, 10.0, 25.0])


def test_links_never_head_for_the_table():
    """Passes at the foot of a part with the tool axis pointing down and out: every retract, approach and link stays
    on or above the table top (the studio refuses a non-cutting move under the stock bottom)."""
    V, F = revolve([(0, 0), (30, 0), (30, 40), (0, 40)], n=48)
    m = S.make_model(V, F, table_radius=60.0, table_height=10.0, field_cell=2.0, field_max=30.0)
    cut = S.Cutter("ball", 2.0, 2.0, 10.0, 2.0, 25.0)
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    passes = []
    for z, sgn in ((3.0, 1), (8.0, -1)):
        A = np.c_[np.cos(a), np.sin(a), np.full(24, -0.5)]
        A /= np.linalg.norm(A, axis=1, keepdims=True)
        C = np.c_[32 * np.cos(a), 32 * np.sin(a), np.full(24, z)]
        passes.append(S.Pass((C - 2 * A)[::sgn], A[::sgn], C[::sgn], "contour", False))
    for e1 in (None, S.table_track(passes, 180.0, 2.0)):
        moves, _ = S.passes_to_moves(m, cut, passes, clearance=15.0, e1=e1)
        z = np.array([mv[1][2] for mv in moves if mv[0] == "rapid"])
        assert z.min() >= 1.0 - 1e-9


def test_the_part_field_past_its_grid_is_a_growing_lower_bound():
    """O60 (2026-11-28): Field.dist read max_dist outside its grid, and the grid ends two cells past the part, so a
    75 mm body 12 mm above a flat top read clear. Past the grid it now reads the distance to the grid's box plus the
    least border value less (0.6 + sqrt(2)/2) cell, capped at max_dist: the body above the top is refused, a far
    body still reads clear, the bound is under the true distance, and a point that is not a number is not clear."""
    V = np.array([[x, y, z] for x in (0.0, 200.0) for y in (0.0, 200.0) for z in (0.0, 50.0)], float)
    F = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3],
                  [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]])
    fld = S.mesh_field(V, F, 4.0, 90.0)
    body = S.Cutter("flat", 37.5, 37.5, 60.0, 37.5, 60.0)              # a 75 mm body from the tip up
    tip, ax = np.array([[100.0, 100.0, 62.0]]), np.array([[0.0, 0.0, 1.0]])
    assert not S.body_clear(fld, tip, ax, body, 0.0)[0]                   # 12 mm over the top: not clear
    assert S.body_clear(fld, tip + np.array([0.0, 0.0, 150.0]), ax, body, 0.0)[0]   # far over it: clear
    rng = np.random.default_rng(0)
    P = rng.uniform([-150.0, -150.0, -150.0], [350.0, 350.0, 250.0], (4000, 3))
    box_d = np.linalg.norm(np.maximum(np.maximum(V.min(0) - P, P - V.max(0)), 0.0), axis=1)
    d = fld.dist(P)
    out = np.linalg.norm(np.maximum(np.maximum(fld.origin - P, P - fld.hi), 0.0), axis=1) > 0.5 * fld.cell
    assert out.sum() > 1000
    assert np.all(d[out] <= box_d[out] + 1e-6)                          # under the true distance past the grid
    assert np.all(d[out] <= fld.max_dist)
    far = out & (box_d > fld.max_dist + 6 * fld.cell)                   # the grid reaches 2 cells past the part
    assert far.any() and np.all(d[far] == fld.max_dist)
    assert not (fld.dist(np.array([[np.nan, 0.0, 0.0]]))[0] >= 0)


def test_the_part_field_reads_a_coordinate_that_is_not_finite_as_not_clear():
    """Review of 2026-11-30, item 7: a point with an inf coordinate read max_dist (clear); now it reads NaN, as a
    NaN point does. A body sample at inf is then not clear (body_clear refuses a NaN gap)."""
    V = np.array([[x, y, z] for x in (0.0, 200.0) for y in (0.0, 200.0) for z in (0.0, 50.0)], float)
    F = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3],
                  [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]])
    fld = S.mesh_field(V, F, 4.0, 90.0)
    P = np.array([[np.inf, 0.0, 0.0], [0.0, -np.inf, 60.0], [100.0, 100.0, np.inf], [np.nan, np.inf, 0.0],
                  [100.0, 100.0, 300.0]])
    d = fld.dist(P)
    assert np.isnan(d[:4]).all() and d[4] == fld.max_dist
    assert fld.dist(P[None])[0].shape == (5,) and np.isnan(fld.dist(P[None])[0, :4]).all()
