# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The joined credit of the roughing (studio.stock_guard: CutSolids, FreeCubes, cuts_of; planner round 11).

The depth of a point inside one swept solid is at most the tool radius, under any body radius plus its clearance,
so the stone model joins the free space: the posted sweeps with each other (pair boxes between rows closer than
two radii), across setups, and with the air around the blank. Each step is checked one-sided against brute force:
every credited solid lies in the true sweep of the posted cuts, every free cube holds no stone, and the bound is
under the distance to the cubes that are not free and to the stone the posted cuts leave."""
import math

import numpy as np
import pytest

from lithocam.studio import stock_guard as SG

R, FL = 10.0, 45.0                      # flat D20 tool, flutes 45 mm
TOL = 0.01 + SG.CUT_ROUND_MM
BLANK = (np.array([-60.0, -50.0, 0.0]), np.array([60.0, 50.0, 60.0]))
Z0 = 30.0                               # the level: the tip at z 30, the disc and flutes from 30 to 75


def _box(lo, hi):
    V = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    F = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3],
                  [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]])
    return V, F


def _rows(ys, x0=-50.0, x1=50.0, z=Z0):
    return [[x0, y, z, x1, y, z] for y in ys]


def _swept(X, pieces, r=R, fl=FL):
    """X inside the true sweep of the flat tool (radius r, flutes fl, axis +z) along the pieces: brute force."""
    out = np.zeros(len(X), bool)
    for p in pieces:
        a, b = np.asarray(p[:3], float), np.asarray(p[3:], float)
        d = b[:2] - a[:2]
        L2 = float(d @ d)
        t = np.clip(((X[:, :2] - a[:2]) @ d) / L2, 0.0, 1.0) if L2 > 0 else np.zeros(len(X))
        rr = np.linalg.norm(X[:, :2] - (a[:2] + t[:, None] * d), axis=1)
        out |= (rr <= r) & (X[:, 2] >= a[2]) & (X[:, 2] <= a[2] + fl)
    return out


def _in_blank(X):
    return np.all((X >= BLANK[0]) & (X <= BLANK[1]), axis=1)


def _cubes(pieces, drop=(), levels=(Z0,), cube=2.5, reach=40.0, tol=TOL, R_=None):
    sol = SG.cut_solids([(np.eye(3) if R_ is None else R_, list(levels), pieces, list(drop))], R, FL, 0.0, tol)
    fc = SG.FreeCubes(sol, _box(*BLANK), cube, reach)
    fc.build()
    return sol, fc


def _cube_points(fc, idx, rng, per=9):
    """Points in the cubes idx (k, 3): the 8 corners, the centre and random points."""
    s = fc.s
    C = fc.oc + idx * s
    off = np.array([[a, b, c] for a in (-.5, .5) for b in (-.5, .5) for c in (-.5, .5)] + [[0, 0, 0]]) * s
    rnd = rng.uniform(-0.5, 0.5, (len(C), per, 3)) * s
    return np.concatenate([(C[:, None, :] + off[None]).reshape(-1, 3), (C[:, None, :] + rnd).reshape(-1, 3)])


def test_each_credited_solid_lies_in_the_true_sweep_of_the_posted_cuts():
    """Prisms and pair boxes (rows 18 mm apart, as on the statue; two levels whose flutes meet; a piece across
    the rows): every point a solid holds is in the sweep of the posted pieces at full radius."""
    pieces = _rows([-36.0, -18.0, 0.0, 18.0, 36.0]) + _rows([-27.0, -9.0, 9.0], z=5.0) + \
        [[-40.0, -40.0, Z0, 30.0, 25.0, Z0], [20.0, 0.0, Z0, 20.0, 0.0, Z0]]
    sol = SG.cut_solids([(np.eye(3), [Z0, 5.0], pieces, [])], R, FL, 0.0, TOL)
    kinds = np.array(sol.kind)
    assert (kinds == 0).sum() == len(pieces) and (kinds == 1).sum() >= 4         # pair boxes between the rows
    rng = np.random.default_rng(1)
    for k in range(len(sol)):
        lo, hi = sol.aabb(k)
        X = rng.uniform(lo, hi, (4000, 3))
        ins = sol.inside(k, X)
        assert ins.sum() > 50
        assert _swept(X[ins], pieces).all(), (k, sol.kind[k])
    # a pair box joins two rows: points in the 2 mm overlap and beside it lie in one box
    box = [k for k in range(len(sol)) if sol.kind[k] == 1]
    X = np.array([[0.0, y, 50.0] for y in np.linspace(-17.9, -0.1, 30)])
    assert np.any([sol.inside(k, X).all() for k in box])


def test_free_cubes_hold_no_stone_and_the_bound_is_under_the_true_distances():
    """Free cubes: dense points in each are in the true sweep or outside the blank. The bound: under the exact
    distance to the union of the cubes that are not free, and under the distance to the stone the posted cuts
    leave (brute force, a 1 mm lattice of the blank). Not vacuous: a body point 12 mm from the roughed wall and
    in the middle of the cleared slab reads at least the 10 mm clearance."""
    pieces = _rows([-36.0, -18.0, 0.0, 18.0, 36.0])
    sol, fc = _cubes(pieces)
    rng = np.random.default_rng(2)
    idx = np.argwhere(fc.free)
    assert len(idx) > 1000
    X = _cube_points(fc, idx[rng.choice(len(idx), 4000, replace=False)], rng)
    assert np.all(_swept(X, pieces) | ~_in_blank(X))
    # the exact distance to the cubes that are not free (closed cubes)
    U = fc.oc + np.argwhere(~fc.free) * fc.s
    Q = np.r_[rng.uniform(BLANK[0] - 30.0, BLANK[1] + 30.0, (1500, 3)),
              rng.uniform([-50.0, -45.0, Z0], [50.0, 45.0, 75.0], (1500, 3))]
    b = fc.bound(Q)
    dU = np.full(len(Q), np.inf)
    for a in range(0, len(U), 4000):
        g = np.maximum(np.abs(Q[:, None, :] - U[None, a:a + 4000, :]) - fc.s / 2, 0.0)
        dU = np.minimum(dU, np.sqrt((g ** 2).sum(-1)).min(1))
    assert np.all(b <= np.minimum(dU, fc.cap) + 1e-6)
    assert np.mean(b >= np.minimum(dU, fc.cap) - fc.s) > 0.9        # tight to about a cube
    # against the stone the posted cuts leave: a 1 mm lattice of the blank
    g = [np.arange(BLANK[0][t], BLANK[1][t] + 0.5, 1.0) for t in range(3)]
    G = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
    stone = G[~_swept(G, pieces)]
    near = stone[(stone[:, 2] >= Z0 - 30.0)]
    W = rng.uniform([-55.0, -48.0, Z0 + 1.0], [55.0, 48.0, 90.0], (800, 3))
    bw = fc.bound(W)
    dS = np.full(len(W), np.inf)
    for a in range(0, len(near), 20000):
        dS = np.minimum(dS, np.sqrt(((W[:, None, :] - near[None, a:a + 20000, :]) ** 2).sum(-1)).min(1))
    assert np.all(bw <= dS + 1e-6)
    # the cleared slab: tip above the level, 12 mm and more from every wall of stone
    P = np.array([[0.0, 0.0, 55.0], [-30.0, 9.0, 52.0], [30.0, -27.0, 60.0]])
    assert np.all(fc.bound(P) >= 10.0)
    # a point that is not a number gets no credit
    assert fc.bound(np.array([[np.nan, 0.0, 50.0]]))[0] == -np.inf


def test_rows_two_radii_apart_need_the_pair_boxes():
    """Without the pair boxes the 2 mm overlap of rows 18 mm apart holds no 2.5 mm cube, so the slab splits into
    strips with stone-unknown seams; with them the seam is free. The rows sit so that no cube face falls in the
    overlap (the lattice's cube faces are at y = -8.75 + 2.5 k; the overlap is y in [-8.49, -6.51])."""
    pieces = _rows([-16.5, 1.5, 19.5])
    sol, fc = _cubes(pieces)
    P = np.array([[x, -7.5, 55.0] for x in np.linspace(-30.0, 30.0, 7)])
    assert np.all(fc.bound(P) > 5.0)
    prisms = SG.CutSolids()
    for k in range(len(sol)):
        if sol.kind[k] == 0:
            prisms.add(0, sol.R[k], sol.o[k], sol.par[k])
    fc0 = SG.FreeCubes(prisms, _box(*BLANK), 2.5, 40.0)
    assert np.all(fc0.bound(P) <= 1e-6)


@pytest.mark.parametrize("gap", [24.0, 21.0, 20.0])
def test_fins_and_touching_rows_stay_stone(gap):
    """Rows 24 and 21 mm apart leave a 4 and a 1 mm fin; rows exactly one diameter apart only touch (after the
    erosion by the tolerance they do not): the plane between them reads no free distance, and the bound there is
    under the true distance to the fin."""
    pieces = _rows([-gap / 2, gap / 2])
    sol, fc = _cubes(pieces)
    assert not any(sol.kind[k] == 1 for k in range(len(sol)))            # no pair box joins them
    X = np.array([[x, 0.0, z] for x in np.linspace(-40.0, 40.0, 9) for z in (35.0, 50.0, 59.0)])
    assert np.all(fc.bound(X) <= 1e-6)                                    # the fin (the blank ends at z 60)
    above = np.array([[0.0, 0.0, 70.0]])                                  # air over the fin: 10 mm from its top
    assert 0.0 < fc.bound(above)[0] <= 10.0 + 1e-6
    side = X[X[:, 2] == 50.0] + np.array([0.0, gap / 2, 0.0])           # on a row's line: free beside the fin
    b = fc.bound(side)
    assert np.all(b > 5.0)
    if gap > 2 * R:
        assert np.all(b <= R + 1e-6)                                      # the fin (or the outer stone) is R away


def test_only_posted_cuts_with_a_stated_flute_and_tolerance_earn_credit():
    """A cut not in the posted list, a posted piece under a dropped run, a piece off the setup's levels or not
    normal to its axis, a value that is not a number: no solid. A roughing without a path tolerance, a tool
    without a flute length: no credit at all."""
    base = _rows([0.0])
    assert len(SG.cut_solids([(np.eye(3), [Z0], base, [])], R, FL, 0.0, TOL)) == 1
    drop = [[-10.0, 0.0, Z0, 10.0, 0.0, Z0]]                               # a sub-run of the posted row
    assert len(SG.cut_solids([(np.eye(3), [Z0], base, drop)], R, FL, 0.0, TOL)) == 0
    # a dropped run on no single posted piece (review of 2026-11-30, item 8; before: the row was credited)
    assert len(SG.cut_solids([(np.eye(3), [Z0], base, [[-10.0, 5.0, Z0, 10.0, 5.0, Z0]])], R, FL, 0.0, TOL)) == 0
    assert len(SG.cut_solids([(np.eye(3), [Z0 + 1.0], base, [])], R, FL, 0.0, TOL)) == 0       # off the level
    assert len(SG.cut_solids([(np.eye(3), [Z0], [[-50.0, 0.0, Z0, 50.0, 0.0, Z0 + 1.0]], [])],
                             R, FL, 0.0, TOL)) == 0                                         # not normal to the axis
    for bad in ([np.nan, 0.0, Z0, 50.0, 0.0, Z0], [-50.0, 0.0, Z0, np.inf, 0.0, Z0]):
        assert len(SG.cut_solids([(np.eye(3), [Z0], [bad], [])], R, FL, 0.0, TOL)) == 0
    assert len(SG.cut_solids([(np.eye(3), [Z0], base, [[np.nan] * 6])], R, FL, 0.0, TOL)) == 0
    for r_, fl_, tol_ in ((R, FL, float("nan")), (R, float("nan"), TOL), (R, FL, -1.0), (TOL / 2, FL, TOL)):
        assert len(SG.cut_solids([(np.eye(3), [Z0], base, [])], r_, fl_, 0.0, tol_)) == 0

    class Tool:
        kind, id, diameter, stickout, shank_diameter = "FlatEndMill", "T", 20.0, 80.0, 20.0

    class Res:
        class setup:
            frame = np.eye(3)
        row_cuts = (None, 3, [(Z0, None)], R, FL, 0.0)
    rec = {"cuts": {"0": {"posted": base, "left": [], "drop": []}}}
    ref = {"rough": {}, "rough_state": {"Rough": rec}, "rough_tol": 0.01}
    t = Tool()
    assert SG.cuts_of(ref, [Res()], t, _box(*BLANK)) is None                  # no flute length stated
    t.flute_length = FL
    fc = SG.cuts_of(ref, [Res()], t, _box(*BLANK))
    assert fc is not None and len(fc.solids) == 1
    assert SG.cuts_of(dict(ref, rough_tol=None), [Res()], t, _box(*BLANK)) is None
    assert SG.cuts_of(dict(ref, rough_tol=float("nan")), [Res()], t, _box(*BLANK)) is None
    assert len(SG.cuts_of(ref, [Res(), Res()], t, _box(*BLANK)).solids) == 1  # setup 1 has no entry: nothing
    assert SG._path_tol([{"tolerance": 0.05}, {"tolerance": 0.02}]) == 0.05
    assert SG._path_tol([{"tolerance": float("nan")}]) is None and SG._path_tol([]) is None


def test_a_dropped_run_on_no_single_posted_piece_takes_the_setups_credit():
    """Review of 2026-11-30, item 8: a dropped run that lies on no single posted piece (across two pieces, or off
    them) leaves stone the record does not place: its setup earns no credit; one on a piece removes that piece."""
    two = [[-50.0, 0.0, Z0, 0.0, 0.0, Z0], [0.0, 0.0, Z0, 50.0, 0.0, Z0], [-50.0, 18.0, Z0, 50.0, 18.0, Z0]]
    P = np.asarray(two, float)
    assert SG._not_dropped(P, np.asarray([[-10.0, 0.0, Z0, 10.0, 0.0, Z0]])) is None       # across two pieces
    assert SG._not_dropped(P, np.asarray([[-10.0, 9.0, Z0, 10.0, 9.0, Z0]])) is None       # on none
    assert SG._not_dropped(P, np.asarray([[-10.0, 18.0, Z0, 10.0, 18.0, Z0]])).tolist() == [True, True, False]
    assert SG._not_dropped(np.zeros((0, 6)), np.asarray([[0.0] * 6])) is None
    assert len(SG.cut_solids([(np.eye(3), [Z0], two, [])], R, FL, 0.0, TOL)) > 0
    assert len(SG.cut_solids([(np.eye(3), [Z0], two, [[-10.0, 0.0, Z0, 10.0, 0.0, Z0]])], R, FL, 0.0, TOL)) == 0


def test_an_open_blank_gives_no_free_cubes():
    """Review of 2026-11-30, item 4: the air test reads the blank's inside by ray parity, sound for a closed,
    consistently oriented mesh only. A blank with a face missing (or one face turned) builds no free cubes: the
    bound gives no credit anywhere, and cuts_of gives none."""
    V, F = _box(*BLANK)
    sol = SG.cut_solids([(np.eye(3), [Z0], _rows([0.0]), [])], R, FL, 0.0, TOL)
    P = np.array([[0.0, 0.0, 50.0], [0.0, 0.0, 90.0], [200.0, 0.0, 30.0]])
    assert np.all(SG.FreeCubes(sol, (V, F), 2.5, 40.0).bound(P) > 0)                # closed: credit (control)
    for bad in (F[:-1], np.r_[F[:-1], F[-1:, ::-1]]):
        fc = SG.FreeCubes(sol, (V, bad), 2.5, 40.0)
        assert np.all(fc.bound(P) == -np.inf) and not fc.ok
        with pytest.raises(ValueError):
            fc.build()

    class Tool:
        kind, id, diameter, stickout, shank_diameter, flute_length = "FlatEndMill", "T", 20.0, 80.0, 20.0, FL

    class Res:
        class setup:
            frame = np.eye(3)
        row_cuts = (None, 3, [(Z0, None)], R, FL, 0.0)
    ref = {"rough": {}, "rough_state": {"Rough": {"cuts": {"0": {"posted": _rows([0.0]), "drop": []}}}},
           "rough_tol": 0.01}
    assert SG.cuts_of(ref, [Res()], Tool(), (V, F)) is not None
    assert SG.cuts_of(ref, [Res()], Tool(), (V, F[:-1])) is None


def test_the_path_tolerance_is_stated_never_defaulted():
    """Review of 2026-11-30, item 2: the joined credit erodes the tool by the bound on the true path's distance from
    a posted move. Before, a roughing step that stated no tolerance read 0.01 mm (the catalogue default); now it
    earns no credit unless the step states `tolerance` or the station states Station.path_accuracy_mm."""
    from lithocam.studio import program
    assert SG._path_tol([{}]) is None and SG._path_tol([{"tolerance": None}]) is None
    assert SG._path_tol([{}], 0.05) == 0.05
    assert SG._path_tol([{"tolerance": 0.02}]) == 0.02 and SG._path_tol([{"tolerance": 0.02}], 0.05) == 0.05
    assert SG._path_tol([{"tolerance": 0.02}, {}]) is None                    # one step states nothing
    for bad in (0.0, -0.1, True, "0.05", float("inf")):
        assert SG._path_tol([{"tolerance": bad}]) is None, bad
        assert SG._path_tol([{"tolerance": 0.02}], bad) is None, bad
    rough = {"tool": "R20", "setups": "0,50", "stepdown": 25.0, "stepover": 16.0, "allowance": 3.0}
    fin = program.Program("Finish", [program.Step("statue_finish5", {"tool": "B16"})])

    def ref_tol(params, **kw):
        st = program.Station(programs=[program.Program("Rough", [program.Step("statue_rough", params)]), fin], **kw)
        return SG.step_ref(st, fin, 0, "statue_finish5")["rough_tol"]
    corner = dict(path_tolerance_mm=0.2, path_tolerance_stated=True)          # the corner tolerance, stated
    assert ref_tol(dict(rough), **corner) is None                             # was 0.01
    assert ref_tol(dict(rough), path_accuracy_mm=0.05, **corner) == pytest.approx(0.25)
    assert ref_tol(dict(rough, tolerance=0.03), **corner) == pytest.approx(0.23)
    st = program.Station(path_accuracy_mm=0.05)
    assert program.Station.from_json(st.to_json()).path_accuracy_mm == 0.05


def test_the_credit_shrinks_by_path_accuracy_plus_the_stated_corner_tolerance():
    """Owner decision 2026-11-30: the joined credit shrinks the credited tool by the path accuracy (the step's
    `tolerance` or Station.path_accuracy_mm) PLUS the corner-cutting tolerance (Station.path_tolerance_mm), the
    latter only when the station states it (Station.path_tolerance_stated). Only the code default: no credit."""
    from lithocam.studio import program
    rough = {"tool": "R20", "setups": "0,50", "stepdown": 25.0, "stepover": 16.0, "allowance": 3.0,
             "tolerance": 0.03}
    fin = program.Program("Finish", [program.Step("statue_finish5", {"tool": "B16"})])

    def ref_tol(**kw):
        st = program.Station(programs=[program.Program("Rough", [program.Step("statue_rough", rough)]), fin], **kw)
        return SG.step_ref(st, fin, 0, "statue_finish5")["rough_tol"]
    assert ref_tol() is None                                                  # path_tolerance_mm is the default
    assert ref_tol(path_tolerance_mm=0.2) is None                             # a value, not marked stated
    assert ref_tol(path_tolerance_stated=True) == pytest.approx(0.53)        # the default, marked stated
    assert ref_tol(path_tolerance_mm=0.2, path_tolerance_stated=True) == pytest.approx(0.23)
    assert ref_tol(path_tolerance_mm=0.0, path_tolerance_stated=True) == pytest.approx(0.03)   # exact stop
    for bad in (float("nan"), -0.1, True, "0.2"):
        assert ref_tol(path_tolerance_mm=bad, path_tolerance_stated=True) is None, bad
    assert ref_tol(path_tolerance_mm=0.2, path_tolerance_stated="yes") is None
    # the credited solid shrinks by the sum: radius and flute band eroded by 0.23 (+ the record's rounding)
    tol = ref_tol(path_tolerance_mm=0.2, path_tolerance_stated=True) + SG.CUT_ROUND_MM
    sol = SG.cut_solids([(np.eye(3), [Z0], _rows([0.0]), [])], R, FL, 0.0, tol)
    assert sol.par[0][1] == pytest.approx(R - 0.23 - SG.CUT_ROUND_MM)
    assert sol.par[0][3] - sol.par[0][2] == pytest.approx(FL - 2 * (0.23 + SG.CUT_ROUND_MM))


def test_a_tilted_setup_and_the_air_around_the_blank_join():
    """A setup tilted 50 degrees: its solids are in its own frame and still lie in the true sweep (brute force in
    that frame). The air outside the blank is free, so a body point near the blank's face over a roughed slab reads
    the distance to the wall it faces, not to the blank's face."""
    a = math.radians(50.0)
    Rt = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(a), -math.sin(a)], [0.0, math.sin(a), math.cos(a)]])
    loc = _rows([0.0, 18.0], x0=-30.0, x1=30.0, z=20.0)
    pieces = [list(np.r_[np.asarray(p[:3]) @ Rt, np.asarray(p[3:]) @ Rt]) for p in loc]
    sol = SG.cut_solids([(Rt, [20.0], pieces, [])], R, FL, 0.0, TOL)
    rng = np.random.default_rng(4)
    for k in range(len(sol)):
        lo, hi = sol.aabb(k)
        X = rng.uniform(lo, hi, (3000, 3))
        ins = sol.inside(k, X)
        assert ins.sum() > 20 and _swept(X[ins] @ Rt.T, loc).all()
    # the air: a slab cut across the whole top of the blank (z 40..60 cleared, tool overhangs the edges)
    top = _rows(np.arange(-54.0, 55.0, 18.0), x0=-70.0, x1=70.0, z=40.0)
    _, fc = _cubes(top, levels=(40.0,))
    P = np.array([[58.0, 0.0, 58.0], [0.0, 48.0, 75.0], [0.0, 0.0, 70.0]])
    b = fc.bound(P)
    assert np.all(b >= np.array([10.0, 10.0, 25.0]))
    g = [np.arange(BLANK[0][t], BLANK[1][t] + 0.5, 1.0) for t in range(3)]
    G = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
    stone = G[~_swept(G, top)]
    d = np.sqrt(((P[:, None, :] - stone[None, :, :]) ** 2).sum(-1)).min(1)
    assert np.all(b <= d + 1e-6)


def test_the_stock_model_takes_the_cube_bound_where_the_grid_is_short():
    """StockModel(cuts=): the larger of the grid bound and the cube bound, asked only where the caller needs more;
    without a need nothing is asked; NaN stays not known."""
    pieces = _rows([-36.0, -18.0, 0.0, 18.0, 36.0])
    _, fc = _cubes(pieces)
    sdf = np.full((5, 5, 5), -1.0, np.float32)                          # every node stone
    m0 = SG.StockModel(sdf, BLANK[0], 30.0)
    m = SG.StockModel(sdf, BLANK[0], 30.0, cuts=fc)
    P = np.array([[0.0, 0.0, 55.0], [0.0, 0.0, 10.0]])
    need = np.array([10.0, 10.0])
    assert np.all(m0.lower_bound(P, need) < 0)
    lb = m.lower_bound(P, need)
    assert lb[0] >= 10.0 and lb[1] <= 0.0
    assert np.array_equal(m.lower_bound(P), m0.lower_bound(P))
    with np.errstate(invalid="ignore"):
        assert not (m.lower_bound(np.array([[np.nan, 0.0, 55.0]]), np.array([10.0]))[0] >= 0.0)
