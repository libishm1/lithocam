# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Statue finishing from a cusp target and the tool ladder driven by what the earlier balls left, on synthetic
shapes with known answers: the plane spacing that keeps a 0.5 mm cusp on a cylinder and on a 50 degree cone (and a
fixed spacing that does not), the strip rule of plane_levels, the ball envelope gap of two passes, and a rest step
that works only where the finishing ball left stone and leaves less behind."""
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from lithocam import statue as S

from test_statue import grid_block, revolve
from needs_core import needs_core  # noqa: E402


def _gap_after(m, res, r):
    return S.envelope_gap(m.FC, m.FN, S.passes_envelope(res.passes, r, 0.5), r, 4.0, "normal")


@needs_core
def test_scallop_formula_is_the_flat_cusp():
    # s = 2 sqrt(h (2R - h)); R 8, h 1 gives 7.746 mm (the 1 mm statue target)
    assert S.scallop_stepover(8.0, 1.0) == pytest.approx(2 * math.sqrt(15.0))
    # and that spacing on a flat face leaves exactly h between two passes
    s = S.scallop_stepover(3.0, 0.5)
    assert 3.0 - math.sqrt(9.0 - (s / 2) ** 2) == pytest.approx(0.5)


def test_plane_levels_keep_every_strip_within_its_faces_spacing():
    V, F = revolve([(0, 0), (40, 0), (40, 20), (10, 60), (10, 80), (0, 80)], n=48)
    FN = S.face_geometry(V, F)[1]
    sp = np.where(np.abs(FN[:, 2]) < 0.2, 6.0, 2.0)            # wide spacing on the walls, narrow on the slope
    mask = np.abs(FN[:, 2]) < 0.99
    hs = S.plane_levels(V, F, np.array([0, 0, 1.0]), sp, mask, True, 0.5)
    s = V[F] @ np.array([0, 0, 1.0])
    fmin, fmax = s.min(1), s.max(1)
    for a, b in zip(hs[1:], hs[:-1]):                         # descending: b above a
        hit = mask & (fmax >= a) & (fmin <= b)
        assert b - a <= sp[hit].min() + 1e-9
    assert np.diff(hs).min() < -5.0 and np.diff(hs).max() > -2.5   # both spacings occur


@needs_core
@pytest.mark.parametrize("shape", ["cylinder", "cone50"])
def test_scallop_spacing_keeps_the_cusp_where_a_fixed_stepover_does_not(shape):
    if shape == "cylinder":
        V, F = revolve([(0, 0), (30, 0)] + [(30, z) for z in np.linspace(2, 58, 29)] + [(30, 60), (0, 60)], n=96)
        zone = lambda m: (np.abs(m.FN[:, 2]) < 0.05) & (m.FC[:, 2] > 8) & (m.FC[:, 2] < 52)
    else:   # side 50 deg from horizontal: the slope factor of the horizontal slices is sin(50 deg)
        t = math.tan(math.radians(50.0))
        prof = [(0, 0)] + [(40 - z / t, z) for z in np.linspace(0, 40, 41)] + [(0, 40)]
        V, F = revolve(prof, n=128)
        zone = lambda m: (np.abs(m.FN[:, 2] - math.cos(math.radians(50.0))) < 0.05) & (m.FC[:, 2] > 6) & \
            (m.FC[:, 2] < 30)
    m = S.make_model(V, F, table_radius=60.0, table_height=10.0, field_cell=2.0, field_max=30.0)
    cut = S.Cutter("ball", 3.0, 3.0, 10.0, 3.0, 30.0)
    h = 0.5
    res = S.finish_passes(m, cut, stepover=1.0, step=1.0, scallop=h, families=("contour",), min_points=2)
    assert res.report()["scallop_mm"] == h
    z = zone(m)
    assert z.sum() > 50
    gap = _gap_after(m, res, cut.r)
    assert np.nanmax(np.where(z, gap, np.nan)) <= h + 0.05       # facets and point spacing: a few hundredths
    # a fixed spacing equal to the flat scallop stepover is right on the wall and too wide on the cone
    flat = float(S.scallop_stepover(cut.r, h))
    fixed = S.finish_passes(m, cut, stepover=flat, step=1.0, families=("contour",), min_points=2)
    gf = np.nanmax(np.where(z, _gap_after(m, fixed, cut.r), np.nan))
    if shape == "cylinder":
        assert gf <= h + 0.05
    else:
        assert gf > h + 0.2


@needs_core
def test_envelope_gap_of_two_passes_is_the_cusp_between_them():
    V, F = grid_block(61, 61, (60.0, 60.0), 10.0, lambda X, Y: 0.0 * X)
    FC, FN, _ = S.face_geometry(V, F)
    r, s = 4.0, 6.0
    xs = np.linspace(5, 55, 101)
    P1 = S.Pass(np.c_[xs, np.full(101, 27.0), np.full(101, 10.0)], np.tile([0, 0, 1.0], (101, 1)),
                np.c_[xs, np.full(101, 27.0), np.full(101, 10.0 + r)])
    P2 = S.Pass(P1.tips + [0, s, 0], P1.axes, P1.centres + [0, s, 0])
    gap = S.envelope_gap(FC, FN, S.passes_envelope([P1, P2], r), r)
    top = (FN[:, 2] > 0.9) & (np.abs(FC[:, 0] - 30) < 10)
    mid = top & (np.abs(FC[:, 1] - 30.0) < 0.6)
    assert np.all(gap[mid] <= math.hypot(r, s / 2) - r + 1e-6)          # how close the ball came (s3 measure)
    assert np.all(gap[mid] > 0.8 * (math.hypot(r, s / 2) - r))
    gn = S.envelope_gap(FC, FN, S.passes_envelope([P1, P2], r), r, 4.0, "normal")
    between = top & (FC[:, 1] > 27.0) & (FC[:, 1] < 33.0)
    dy = np.minimum(FC[between, 1] - 27.0, 33.0 - FC[between, 1])
    want = r - np.sqrt(r * r - dy ** 2)                                  # the stone left along the normal
    assert np.allclose(gn[between], want, atol=0.02)
    assert want.max() <= r - math.sqrt(r * r - (s / 2) ** 2) + 1e-9      # at most the cusp h of the formula
    on = top & (np.abs(FC[:, 1] - 27.0) < 0.3)
    assert np.all(gap[on] < 0.02)
    far = top & (FC[:, 1] > 45.0)
    assert np.all(gap[far] > 2.0)


def _tool(tid, kind, d, **kw):
    base = dict(id=tid, kind=kind, diameter=d, flute_length=20.0, shank_diameter=d, stickout=40.0,
                corner_radius=0.0, taper_angle=0.0, tip_angle=0.0, tip_diameter=0.0)
    base.update(kw)
    return SimpleNamespace(**base)


@needs_core
def test_rest_step_works_where_the_finish_ball_left_stone_and_leaves_less():
    from lithocam.studio import statue_ops as O
    w, d = 5.0, 5.0

    def top(X, Y):
        return np.where(np.abs(X - 30.0) < w / 2, -d, 0.0)
    V, F = grid_block(121, 41, (60.0, 20.0), 20.0, top)
    tris = V[F]
    model = dict(table_radius=0.0, field_cell=1.0, field_max=20.0)
    big = _tool("B12", "BallEndMill", 12.0)
    small = _tool("B4", "BallEndMill", 4.0)
    fin = dict(model, stepover=2.0, step=1.0, scallop=0.3, min_points=2)
    prev = json.dumps([{"kind": "statue_finish5", "tool": O.tool_spec(big), "params": fin}])
    rest = dict(model, previous=prev, mode="rest", step=0.5, scallop=0.3, min_points=2, rings=1)
    p_rest = O._with_defaults("statue_rest", rest)
    passes = O._passes("statue_rest", tris, small, p_rest)
    rep = O.REPORTS["_plan"]["statue_rest"]
    assert rep["rest_from"] == "leftover of B12"
    # O60 (2026-11-30): with the part field read soundly past its old grid the rest step leaves 5.5 of 10.7 cm2 (was
    # 3.1): about 700 samples it posted before had the body 0.5 to 1 mm from the part, under the 1 mm margin, at
    # points past the grid that the field read as clear. The share left is the measured one (0.51), not tuned lower
    assert rep["left_before_cm2"] > 0 and rep["left_after_cm2"] < 0.55 * rep["left_before_cm2"]
    C = np.vstack([p.centres for p in passes])
    # nothing on the flat top the finishing ball already left within the target, away from the slot and the edges
    flat = ((np.abs(C[:, 0] - 30.0) > w / 2 + 8.0) & (C[:, 0] > 8.0) & (C[:, 0] < 52.0) & (C[:, 1] > 6.0)
            & (C[:, 1] < 14.0) & (C[:, 2] > 20.0))
    assert not flat.any()
    assert (np.abs(C[:, 0] - 30.0) < w / 2).any()                   # and the slot is worked
    # the O60 fix itself: posted samples whose B4 body (4 to 40 mm up the axis, r 2; choose_axes's check) comes
    # under the 1 mm margin of the part, by the exact signed mesh distance. Measured 467 with the fix, 1,161 with the
    # old reading (clear past the grid); the bound sits between and fails if the fix is reverted
    T_ = np.vstack([p.tips for p in passes])
    A_ = np.vstack([p.axes for p in passes])
    ts = np.arange(4.0, 40.0 + 1e-9, 0.25)
    sd, _ = O.guard_signed(S.MeshQuery(V, F, 2.0), (T_[:, None, :] + A_[:, None, :] * ts[None, :, None]).reshape(-1, 3),
                           30.0)
    gap = np.where(np.isfinite(sd), sd, 30.0).reshape(len(T_), len(ts)).min(axis=1) - 2.0
    assert int((gap < 1.0).sum()) < 700
    # the concave-radius map stays the rule without `previous`
    p_old = O._with_defaults("statue_rest", dict(model, previous_radius=6.0, mode="rest", step=0.5, stepover=0.6,
                                                 min_points=2))
    O._passes("statue_rest", tris, small, p_old)
    assert O.REPORTS["_plan"]["statue_rest"]["rest_from"] == "concave-radius map"


@needs_core
def test_rung_value_gain_per_hour_and_the_min_gain_scope():
    """statue_ops.rung_value: the finished area a rung adds (left before minus left after, its own report) and its
    machining time (feed length / feed + 2 s per pass); the example's ladder scope keeps a rung only at or above
    MIN_GAIN cm2/h and keeps every rung at 0 (the old ladder)."""
    import importlib.util
    from pathlib import Path
    from lithocam.studio import statue_ops as O
    w, d = 5.0, 5.0

    def top(X, Y):
        return np.where(np.abs(X - 30.0) < w / 2, -d, 0.0)
    V, F = grid_block(121, 41, (60.0, 20.0), 20.0, top)
    tris = V[F]
    model = dict(table_radius=0.0, field_cell=1.0, field_max=20.0)
    big, small = _tool("B12", "BallEndMill", 12.0), _tool("B4", "BallEndMill", 4.0)
    fin = dict(model, stepover=2.0, step=1.0, scallop=0.3, min_points=2)
    prev = json.dumps([{"kind": "statue_finish5", "tool": O.tool_spec(big), "params": fin}])
    rest = dict(model, previous=prev, mode="rest", step=0.5, scallop=0.3, min_points=2, rings=1, feed=300.0)
    v = O.rung_value(tris, small, "statue_rest", **rest)
    assert v["gain_cm2"] == pytest.approx(v["left_before_cm2"] - v["left_after_cm2"], abs=0.051) and v["gain_cm2"] > 0
    passes = O._passes("statue_rest", tris, small, O._with_defaults("statue_rest", rest))
    L = sum(float(np.linalg.norm(np.diff(p.tips, axis=0), axis=1).sum()) for p in passes)
    assert v["hours"] == pytest.approx(L / 300.0 / 60.0 + len(passes) * O.RUNG_PASS_OVERHEAD_S / 3600.0, rel=1e-2)
    assert v["cm2_per_h"] == pytest.approx(v["gain_cm2"] / v["hours"], rel=1e-2)
    with pytest.raises(ValueError):                                   # no feed: no time, no value
        O.rung_value(tris, small, "statue_rest", **dict(rest, feed=0.0))
    # the example's scope (examples/statue_turntable.py _ladder_scope)
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("statue_turntable_ex", root / "examples" / "statue_turntable.py")
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    steps = [{"kind": "statue_rest", "params": dict(rest, tool="B4"), "label": "rung"},
             {"kind": "movej", "params": {}, "label": "Home"}]
    tools = {"B4": small}
    ex.MIN_GAIN = 0.0
    assert ex._ladder_scope(steps, tris, tools) == steps
    ex.MIN_GAIN = v["cm2_per_h"] * 2
    assert [s["kind"] for s in ex._ladder_scope(steps, tris, tools)] == ["movej"]
    assert ex.RUNG_VALUES[-1]["kept"] is False
    ex.MIN_GAIN = v["cm2_per_h"] / 2
    assert ex._ladder_scope(steps, tris, tools) == steps and ex.RUNG_VALUES[-1]["kept"] is True
