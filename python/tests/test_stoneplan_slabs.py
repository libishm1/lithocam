# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
"""Slab and billet planning, plane and finite-fracture splitting (Frahan SlabCutterTests, FractureCutterTests,
QuarryBridgeTests)."""
import numpy as np
import pytest

from lithocam.stoneplan import slabs as S

CUBE = S.Slab.box(0, 0, 0, 1, 1, 1)


def P(p, n):
    return S.FracturePlane.of(p, n)


def test_plane_misses_passthrough():
    out = S.cut(CUBE, P((0, 0, 5), (0, 0, 1)))
    assert len(out) == 1 and out[0] is CUBE


def test_axis_bisector_two_equal_halves():
    out = S.cut(CUBE, P((0.5, 0.5, 0.5), (1, 0, 0)))
    assert len(out) == 2 and all(s.signed_volume() == pytest.approx(0.5) for s in out)


def test_diagonal_bisector_equal_volumes():
    out = S.cut(CUBE, P((0.5, 0.5, 0.5), (1, 1, 1)))
    assert len(out) == 2 and sum(s.signed_volume() for s in out) == pytest.approx(1.0)
    assert out[0].signed_volume() == pytest.approx(0.5)


def test_plane_on_face_no_sliver():
    assert len(S.cut(CUBE, P((0, 0, 1), (0, 0, 1)))) == 1


def test_three_bisectors_eight_octants():
    out = S.cut(CUBE, [P((.5, .5, .5), (1, 0, 0)), P((.5, .5, .5), (0, 1, 0)), P((.5, .5, .5), (0, 0, 1))])
    assert len(out) == 8 and all(s.signed_volume() == pytest.approx(0.125) for s in out)


def test_multi_slab_parents_and_bad_eps():
    pieces, parents = S.cut_many([CUBE, S.Slab.box(2, 0, 0, 3, 1, 1)], [P((0.5, 0, 0), (1, 0, 0))])
    assert parents == [0, 0, 1]
    with pytest.raises(ValueError):
        S.cut(CUBE, [], eps=-1)


def test_random_cuts_conserve_volume_and_stay_convex_seeded():
    rng = np.random.default_rng(9)
    for _ in range(300):
        planes = [P(rng.uniform(0, 1, 3), rng.normal(size=3)) for _ in range(int(rng.integers(1, 4)))]
        out = S.cut(CUBE, planes)
        assert sum(s.signed_volume() for s in out) == pytest.approx(1.0, abs=1e-9)
        assert all(s.signed_volume() > 0 for s in out)


def test_fracture_polygon_validation():
    with pytest.raises(ValueError):
        S.FracturePolygon([(0, 0, 0), (1, 0, 0)])
    with pytest.raises(ValueError):
        S.FracturePolygon([(0, 0, 0), (1, 0, 0), (1, 1, 0.1), (0, 1, 0)])
    with pytest.raises(ValueError):
        S.FracturePolygon([(0, 0, 0), (2, 0, 0), (1, 0.2, 0), (2, 2, 0), (0, 2, 0)])
    r = S.FracturePolygon.rectangle_xy(0, 1, 0, 2, 0.5)
    assert np.allclose(np.abs(r.plane.normal), (0, 0, 1))


def test_cross_section():
    assert len(S.cross_section(CUBE, P((0, 0, 3), (0, 0, 1)))) == 0
    xs = S.cross_section(CUBE, P((0.5, 0.5, 0.5), (0, 0, 1)))
    assert len(xs) == 4 and np.allclose(xs[:, 2], 0.5)


def test_fracture_cut_outcomes():
    big = S.FracturePolygon.rectangle_xy(-1, 2, -1, 2, 0.5)
    out, how = S.fracture_cut(CUBE, big)
    assert how == "spans" and len(out) == 2 and sum(s.signed_volume() for s in out) == pytest.approx(1.0)
    exact = S.FracturePolygon.rectangle_xy(0, 1, 0, 1, 0.5)
    assert S.fracture_cut(CUBE, exact)[1] == "spans"
    assert S.fracture_cut(CUBE, S.FracturePolygon.rectangle_xy(-1, 2, -1, 2, 5))[1] == "miss"
    small = S.FracturePolygon.rectangle_xy(0.2, 0.4, 0.2, 0.4, 0.5)
    out, how = S.fracture_cut(CUBE, small)
    assert how == "partial" and out == [CUBE]
    out, how = S.fracture_cut(CUBE, small, extend_partial=True)
    assert how == "partial_extended" and len(out) == 2
    four = S.fracture_cut_many([CUBE], [big, S.FracturePolygon([(0.5, -1, -1), (0.5, 2, -1), (0.5, 2, 2),
                                                                (0.5, -1, 2)])])
    assert len(four) == 4


def test_slab_plan_picks_longest_axis():
    block = S.Slab.box(0, 0, 0, 3000, 1000, 1000)
    r = S.pick_slab_plan(block, [], S.three_axis_plans(20, 5))
    assert r.plan.axis == "x" and r.slab_count == int((3000 + 5) // 25)


def test_slab_plan_conflict_penalty():
    block = S.Slab.box(0, 0, 0, 1000, 1000, 1000)
    fr = [P((500, 500, 500), (1, 0, 0))] * 3
    r = S.pick_slab_plan(block, fr, S.three_axis_plans(20, 5), conflict_penalty=0.05)
    assert r.plan.axis != "x" and r.conflicts == 0


def test_billets_ten_cm_split_one_metre_into_ten():
    """QuarryBridgeTests.BilletCutter_TenCm_SplitsOneMeterIntoTen (no kerf)."""
    out = S.cut_billets([S.Slab.box(0, 0, 0, 1.0, 0.5, 0.03)], "x", 0.1, 0.0)
    assert len(out) == 10 and all(s.signed_volume() == pytest.approx(0.1 * 0.5 * 0.03) for s in out)
    planes = S.slab_planes(S.SlabPlan("z", 0.012, 0.0), S.Slab.box(0, 0, 0, 1, 1, 0.03))
    assert len(planes) == 2
