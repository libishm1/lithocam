# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The cutter guard's inside rule (2026-11-21, planner4 item 3): a chain centre inside the stone is measured (its
depth plus the radius against the same ball_tol), not refused whatever its depth. Both sides of the threshold on a V
tool in a valley with a known exact penetration; a ball with its centre inside stays refused; a centre with no
surface within two field cells stays refused; poses without an inside centre read as under the strict rule."""
import math

import numpy as np
import pytest

from lithocam import statue as S
from lithocam.studio import statue_ops as O

TOL = 0.3
V30 = S.Cutter("cone", 0.1, 3.0, 12.0, 3.0, 40.0, half_angle=math.radians(15.0))
B6 = S.Cutter("ball", 3.0, 3.0, 15.0, 3.0, 42.0)
FLANK = math.radians(30.0)          # the valley's flanks rise at 30 deg from the horizontal (opening 120 deg)
AX = np.array([0.0, 0.0, 1.0])


@pytest.fixture(scope="module")
def notch():
    """A block with a V notch along the y axis on top: the valley line is x = 0, z = 0."""
    h = 10.0 * math.tan(FLANK)
    sec = [(-10.0, -10.0), (10.0, -10.0), (10.0, h), (0.0, 0.0), (-10.0, h)]
    Y = 12.0
    V = np.array([[x, -Y, z] for x, z in sec] + [[x, Y, z] for x, z in sec], float)
    n = len(sec)
    F = []
    for a, b, c in ((3, 4, 0), (3, 0, 1), (3, 1, 2)):
        F.append([a, c, b])
        F.append([a + n, b + n, c + n])
    for i in range(n):
        j = (i + 1) % n
        F += [[i, j, j + n], [i, j + n, i + n]]
    F = np.array(F)
    T = V[F]
    if np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])).sum() < 0:
        F = F[:, ::-1]
    return S.make_model(V, F, table_radius=0.0, field_cell=0.25, field_max=12.0)


def _guard(model, c, rule="depth"):
    g = O.CutterGuard(None, None, np.eye(4), np.eye(4), 0.0, model, c, ball_tol=TOL, body=False)
    g.INSIDE_RULE = rule
    return g


def _tips(depths, y=3.0):
    """V tool on the valley line, axis +z, the tip `depth` mm below the valley bottom."""
    d = np.atleast_1d(np.asarray(depths, float))
    return np.c_[np.zeros(len(d)), np.full(len(d), y), -d], np.repeat(AX[None], len(d), 0)


def _depth2(x, z):
    """Depth (mm, > 0 inside) of the point (x, z) of the section under the valley surface z = |x| tan(flank): the
    distance to the nearer flank (a ray from the valley line) for a point below it, minus the distance above."""
    x = abs(float(x))
    c, s_ = math.cos(FLANK), math.sin(FLANK)
    along = x * c + z * s_                       # along the right flank's ray from the valley line
    d = math.hypot(x, z) if along <= 0 else abs(-x * s_ + z * c)
    return d if z < x * math.tan(FLANK) else -d


def _centre_depth(d):
    """Depth of the tip (the lowest chain centre) d mm under the valley line: the valley line is its nearest
    surface point (a concave edge), so the depth is d."""
    return _depth2(0.0, -d)


def _exact(d):
    """Exact penetration of the V tool (a frustum of tip radius r) at tip depth d: the deepest point of the tip
    disc (the flank of the tool is steeper than the valley's, so nothing above the tip is deeper)."""
    return max(_depth2(x, -d) for x in np.linspace(0.0, V30.r, 51))


def test_inside_centre_under_the_tolerance_passes_and_over_it_is_refused(notch):
    g = _guard(notch, V30)
    # radius + depth of the centre = 0.27 mm: passes. The strict rule refused it (a centre inside).
    d_ok = 0.27 - V30.r
    # radius + depth of the centre = 0.32 mm: refused
    d_bad = 0.32 - V30.r
    T, A = _tips([d_ok, d_bad])
    assert g.cutting_refused(T, A).tolist() == [False, True]
    assert _guard(notch, V30, "strict").cutting_refused(T, A).tolist() == [True, True]
    b = g.pen_bound(T, A)
    assert V30.r + _centre_depth(d_ok) <= b[0] <= TOL                # the bound is at least radius plus depth
    assert b[1] > TOL


def test_threshold_lies_between_the_rule_and_its_stated_excess(notch):
    """The first refused tip depth: radius + centre depth = ball_tol at most, and no earlier than the bound's excess
    over it (h / 2 + h tan(half angle) on the inside chain)."""
    g = _guard(notch, V30)
    depths = np.arange(0.0, 0.6, 0.002)
    T, A = _tips(depths)
    ref = g.cutting_refused(T, A)
    assert ref.any() and not ref[0]
    k = int(np.argmax(ref))
    assert ref[k:].all()                                             # deeper is refused too
    rule_first = V30.r + _centre_depth(depths[k])
    excess = g.INSIDE_STEP_MM / 2 + g.INSIDE_STEP_MM * math.tan(V30.half_angle)
    assert TOL - excess - 0.002 <= rule_first <= TOL + 0.002


def test_a_pass_never_exceeds_the_exact_penetration_tolerance(notch):
    g = _guard(notch, V30)
    depths = np.arange(0.0, 0.6, 0.002)
    T, A = _tips(depths)
    ok = ~g.cutting_refused(T, A)
    assert max(_exact(d) for d in depths[ok]) <= TOL
    b = g.pen_bound(T, A)
    fin = np.isfinite(b) & (depths > 0.01)
    assert np.all(b[fin] >= np.array([_exact(d) for d in depths[fin]]) - 1e-9)   # an upper bound of the exact value


def test_tilted_tool_with_the_tip_inside(notch):
    """The same on a tilted axis: every pose the guard passes has its tip disc no deeper than the tolerance under
    either flank (the rim of the tip disc, sampled)."""
    g = _guard(notch, V30)
    rng = np.random.default_rng(5)
    n = 400
    tilt = np.radians(rng.uniform(-20, 20, n))
    lean = np.radians(rng.uniform(-20, 20, n))
    A = np.c_[np.sin(tilt), np.sin(lean) * np.cos(tilt), np.cos(lean) * np.cos(tilt)]
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    T = np.c_[rng.uniform(-0.2, 0.2, n), rng.uniform(-3, 3, n), rng.uniform(-0.35, 0.3, n)]
    ok = ~g.cutting_refused(T, A)
    assert ok.any() and (~ok).any()
    e1 = S._perp(A)
    e2 = np.cross(A, e1)
    worst = np.full(n, -np.inf)
    for ang in np.linspace(0, 2 * np.pi, 72, endpoint=False):
        P = T + V30.r * (math.cos(ang) * e1 + math.sin(ang) * e2)
        # depth under the surface z = |x| tan(flank): the nearer flank plane (the point is in the valley's wedge)
        dep = (np.abs(P[:, 0]) * math.tan(FLANK) - P[:, 2]) * math.cos(FLANK)
        worst = np.maximum(worst, dep)
    assert np.all(worst[ok] <= TOL + 1e-9)
    # some passing pose has its tip inside the stone: the rule is in use
    assert np.any(ok & (T[:, 2] < np.abs(T[:, 0]) * math.tan(FLANK) - 1e-6))


def test_ball_with_its_centre_inside_stays_refused(notch):
    for rule in ("depth", "strict"):
        g = _guard(notch, B6, rule)
        T = np.array([[4.0, 0.0, 4.0 * math.tan(FLANK) - 3.0 - 0.05]])      # ball centre 0.05 mm under the flank
        assert g.cutting_refused(T, AX[None])[0]


def test_centre_with_no_surface_within_two_cells_is_refused(notch):
    g = _guard(notch, V30)
    T = np.array([[4.0, 0.0, -4.0]])                                       # far inside the block
    assert g.cutting_refused(T, AX[None])[0]
    assert np.isinf(g.pen_bound(T, AX[None])[0])


def test_poses_without_an_inside_centre_read_as_before(notch):
    """Tools whose axis starts above the surface and leans at most 20 deg: no chain centre is inside the stone, so
    the bound and the verdict are the strict rule's, bit for bit."""
    rng = np.random.default_rng(11)
    n = 600
    for c in (V30, B6):
        tilt, lean = np.radians(rng.uniform(-14, 14, n)), np.radians(rng.uniform(-14, 14, n))
        A = np.c_[np.sin(tilt), np.sin(lean) * np.cos(tilt), np.cos(lean) * np.cos(tilt)]
        A /= np.linalg.norm(A, axis=1, keepdims=True)
        x = rng.uniform(-6, 6, n)
        T = np.c_[x, rng.uniform(-6, 6, n), np.abs(x) * math.tan(FLANK) + rng.uniform(0.01, 1.0, n)]
        gd, gs = _guard(notch, c, "depth"), _guard(notch, c, "strict")
        rd, rs = gd.cutting_refused(T, A), gs.cutting_refused(T, A)
        assert rd.any() or c is V30
        assert np.array_equal(rd, rs)
        assert np.array_equal(gd.pen_bound(T, A), gs.pen_bound(T, A))


def test_centre_inside_in_a_free_voxel_is_found(notch):
    """A coarse field (4 mm cells, as the statue steps use): a V tip 0.3 mm under the surface can sit in a voxel
    the field calls free. The strict rule read it as outside at its distance; the depth rule reads the mesh sign."""
    V, F = notch.V, notch.F
    coarse = S.make_model(V, F, table_radius=0.0, field_cell=4.0, field_max=12.0)
    ys = np.linspace(-8, 8, 33)
    xs = np.linspace(-6, 6, 25)
    X, Y = np.meshgrid(xs, ys)
    T = np.c_[X.ravel(), Y.ravel(), np.abs(X.ravel()) * math.tan(FLANK) - 0.3 / math.cos(FLANK)]   # 0.3 mm deep
    A = np.repeat(AX[None], len(T), 0)
    gd, gs = _guard(coarse, V30, "depth"), _guard(coarse, V30, "strict")
    assert gd.cutting_refused(T, A).all()                 # tip radius 0.1 + depth 0.3 > 0.3: refused everywhere
    assert not gs.cutting_refused(T, A).all()             # the strict rule missed some of them (free voxels)
