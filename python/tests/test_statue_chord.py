# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Chord error of the statue passes (statue.chord_deviation, statue.refine_chords): the robot cuts the straight line
between two posted points, which on a curved surface enters the part (convex) or leaves it (concave) by up to the
sagitta. Unrefined passes on a sphere and a saddle gouge; refined ones stay within the tolerance; a property test on
random curved patches; the posted check (studio.statue_ops.posted_chord_check) raises a CHORD_GOUGE issue with a
value and a limit; cam.simplify measures the ball centre when told its offset."""
import math

import numpy as np
import pytest

from lithocam import statue as S
from test_statue import grid_block, revolve
from needs_core import needs_core  # noqa: E402

TOL = 0.05


def sphere(R=12.0, rings=49, n=128):
    prof = [(0, 0)] + [(R * math.cos(t), R + R * math.sin(t))
                       for t in np.linspace(-math.pi / 2, math.pi / 2, rings)[1:-1]] + [(0, 2 * R)]
    return revolve(prof, n=n)


BALL = S.Cutter("ball", 3.0, 3.0, 10.0, 3.0, 25.0, holder=((6.0, 15.0),))


def _chords(m, passes, cut=BALL):
    pen, lift = [], []
    for p in passes:
        a, b = S.chord_deviation(m.query, p.tips, p.axes, cut.centre_offset(), cut.r, p.closed)
        pen.append(a)
        lift.append(b)
    return np.concatenate(pen), np.concatenate(lift)


def test_sphere_unrefined_gouges_refined_stays_within_tolerance():
    V, F = sphere()
    m = S.make_model(V, F, table_radius=40.0, table_height=10.0, field_cell=1.0, field_max=30.0)
    raw = S.finish_passes(m, BALL, stepover=3.0, step=6.0, chord_tol=0.0, min_points=2)
    pen0, _ = _chords(m, raw.passes)
    # the sagitta of a 6 mm chord on the 15 mm offset sphere is 6^2 / (8 * 15) = 0.30 mm; faceting adds to it
    assert pen0.max() > 0.25
    assert raw.gouge_mm == pytest.approx(raw.chord_gouge_mm) and raw.gouge_mm > 0.25   # no longer silent
    ref = S.finish_passes(m, BALL, stepover=3.0, step=6.0, chord_tol=TOL, min_points=2)
    pen1, _ = _chords(m, ref.passes)
    assert pen1.max() <= TOL + 1e-9
    assert ref.gouge_mm <= TOL + 1e-9
    rep = ref.report()
    assert rep["chord_points_added"] > 0 and rep["chord_pen_before_mm"] > 0.25
    assert rep["chord_pen_after_mm"] <= TOL
    assert ref.points == raw.points + rep["chord_points_added"] - rep["chord_dropped_points"]
    # the inserted centres sit on the offset sphere like the planned ones (faceted mesh)
    C = np.vstack([p.centres for p in ref.passes])
    rr = np.linalg.norm(C - [0, 0, 12.0], axis=1)
    assert np.all(rr > 14.9)


@needs_core
def test_saddle_gouge_and_lift_both_refined():
    """z = 20 + (y^2 - x^2) / 40 on [-30, 30]^2: along x convex (the chord dips in), along y concave (it lifts)."""
    V, F = grid_block(61, 61, (60.0, 60.0), 20.0, lambda X, Y: ((Y - 30) ** 2 - (X - 30) ** 2) / 40.0)
    m = S.make_model(V, F, table_radius=0.0, field_cell=1.0, field_max=30.0)
    top = m.FN[:, 2] > 0.3
    raw = S.finish_passes(m, BALL, stepover=4.0, step=6.0, families=("raster",), face_mask=top, chord_tol=0.0,
                          min_points=2)
    pen0, lift0 = _chords(m, raw.passes)
    assert pen0.max() > 0.1                               # along x: 6^2 / (8 (20 - 3)) and more near the edge
    ref = S.finish_passes(m, BALL, stepover=4.0, step=6.0, families=("raster",), face_mask=top, chord_tol=TOL,
                          min_points=2)
    pen1, lift1 = _chords(m, ref.passes)
    assert pen1.max() <= TOL + 1e-9
    rep = ref.report()
    assert rep["chord_gouge_splits"] == 0
    # a lift over the tolerance is left only where no clear axis was found, and counted
    assert int((lift1 > TOL + 1e-9).sum()) <= rep["chord_lift_left"]


@needs_core
def test_saddle_cross_direction_lifts_are_refined():
    """Passes along y (planes x = const) on the same saddle: concave, so the chord lifts off; refinement brings the
    ball back to the surface."""
    V, F = grid_block(61, 61, (60.0, 60.0), 20.0, lambda X, Y: ((X - 30) ** 2 - (Y - 30) ** 2) / 40.0)
    m = S.make_model(V, F, table_radius=0.0, field_cell=1.0, field_max=30.0)
    top = m.FN[:, 2] > 0.3
    raw = S.finish_passes(m, BALL, stepover=4.0, step=6.0, families=("raster",), face_mask=top, chord_tol=0.0,
                          min_points=2)
    _, lift0 = _chords(m, raw.passes)
    ref = S.finish_passes(m, BALL, stepover=4.0, step=6.0, families=("raster",), face_mask=top, chord_tol=TOL,
                          min_points=2)
    pen1, lift1 = _chords(m, ref.passes)
    assert lift0.max() > 0.1 and pen1.max() <= TOL + 1e-9
    assert int((lift1 > TOL + 1e-9).sum()) <= ref.report()["chord_lift_left"]
    assert lift1.max() < lift0.max()


@needs_core
@pytest.mark.parametrize("seed", range(6))
def test_property_random_curved_patches(seed):
    """Random sums of bumps and dips: whatever the curvature, no refined move enters the part by more than the
    tolerance, and every move still lifted over it is counted."""
    rng = np.random.default_rng(seed)
    k = int(rng.integers(2, 6))
    cx, cy = rng.uniform(5, 55, k), rng.uniform(5, 55, k)
    amp, wid = rng.uniform(-6, 6, k), rng.uniform(5, 15, k)

    def top(X, Y):
        return sum(a * np.exp(-((X - x) ** 2 + (Y - y) ** 2) / (2 * w * w)) for a, x, y, w in zip(amp, cx, cy, wid))
    V, F = grid_block(49, 49, (60.0, 60.0), 20.0, top)
    m = S.make_model(V, F, table_radius=0.0, field_cell=1.0, field_max=30.0)
    up = m.FN[:, 2] > 0.2
    step = float(rng.uniform(3.0, 8.0))
    ref = S.finish_passes(m, BALL, stepover=5.0, step=step, families=("raster",), face_mask=up, chord_tol=TOL,
                          min_points=2)
    if not ref.passes:
        return
    pen, lift = _chords(m, ref.passes)
    rep = ref.report()
    assert pen.max() <= TOL + 1e-9
    assert rep["chord_moves_over_tol_after"] <= rep["chord_lift_left"]
    assert ref.gouge_mm <= TOL + 1e-9


def test_closed_contour_stays_closed_after_refinement():
    V, F = revolve([(0, 0), (20, 0), (20, 40), (0, 40)], n=24)      # a coarse 24-gon prism: edges between facets
    m = S.make_model(V, F, table_radius=0.0, field_cell=1.0, field_max=30.0)
    ref = S.finish_passes(m, BALL, stepover=8.0, step=6.0, families=("contour",), chord_tol=TOL, min_points=2)
    assert ref.passes and all(p.closed for p in ref.passes)
    pen, _ = _chords(m, ref.passes)
    assert pen.max() <= TOL + 1e-9


@needs_core
def test_posted_chords_match_the_blend_when_the_spin_does_not_change():
    V, F = sphere()
    m = S.make_model(V, F, table_radius=40.0, table_height=10.0, field_cell=1.0, field_max=30.0)
    raw = S.finish_passes(m, BALL, stepover=3.0, step=6.0, chord_tol=0.0, min_points=2)
    p = max(raw.passes, key=lambda q: len(q.tips))
    from lithocam.studio import program
    R = program.tool_poses(np.eye(4), p.tips, p.axes, np.zeros(len(p.tips)))[:, :3, :3]
    a, _ = S.posted_chords(m.query, p.tips, R, 3.0, 3.0)
    b, _ = S.chord_deviation(m.query, p.tips, p.axes, 3.0, 3.0, False)
    assert np.allclose(a, b, atol=0.02)
    # a spin change about the axis does not move the ball centre on a straight move with a fixed axis
    T = np.array([[0.0, 0.0, 27.0], [10.0, 0.0, 27.0]])
    A = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    R2 = program.tool_poses(np.eye(4), T, A, np.array([0.0, 2.0]))[:, :3, :3]
    flat_V, flat_F = grid_block(5, 5, (40.0, 40.0), 27.0, lambda X, Y: 0 * X)
    q = S.MeshQuery(flat_V, flat_F)
    T2 = T + [15.0, 15.0, 0.0]
    pen, lift = S.posted_chords(q, T2, R2, 3.0, 3.0)
    assert pen.max() < 1e-6 and lift.max() < 1e-6


@needs_core
def test_posted_check_raises_a_typed_chord_gouge_issue():
    from lithocam.studio import statue_ops as SO
    V, F = sphere()
    m = S.make_model(V, F, table_radius=40.0, table_height=10.0, field_cell=1.0, field_max=30.0)
    moves = []
    for chord_tol in (0.0, TOL):
        res = S.finish_passes(m, BALL, stepover=3.0, step=6.0, chord_tol=chord_tol, min_points=2)
        moves, _ = S.passes_to_moves(m, BALL, res.passes, clearance=8.0)
        SO._LAST_STEP["chord"] = {"query": m.query, "off": 3.0, "r": 3.0, "tol": TOL}
        SO.take_issues()
        chk = SO.posted_chord_check(moves, np.zeros(len(moves)))
        issues = SO.take_issues()
        if chord_tol == 0.0:
            assert chk["over_tol"] > 0 and chk["pen_max_mm"] > 0.25
            assert len(issues) == 1 and issues[0]["code"] == "CHORD_GOUGE" and issues[0]["severity"] == "error"
            assert issues[0]["value"] == pytest.approx(chk["pen_max_mm"], abs=1e-3) and issues[0]["limit"] == TOL
        else:
            assert chk["over_tol"] == 0 and not issues
    SO._LAST_STEP["chord"] = None


@needs_core
def test_simplify_measures_the_ball_centre():
    """Tips on a straight line, the axis tilting back and forth by 0.4 deg: within the tip tolerance the middle
    points go; measured at the ball centre 8 mm up the axis they stay."""
    from lithocam.studio import cam
    moves = [("plunge", np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))]
    for k in range(1, 11):
        a = math.radians(0.4) * (1 if k % 2 else -1) if k < 10 else 0.0
        moves.append(("feed", np.array([2.0 * k, 0.0, 0.0]), np.array([0.0, math.sin(a), math.cos(a)])))
    tip = cam.simplify(moves, 0.02)
    ball = cam.simplify(moves, 0.02, centre_offset=8.0)
    assert len(tip) == 2                                 # 8 sin(0.4 deg) = 0.056 mm at the centre, 0 at the tip
    assert len(ball) == len(moves)
