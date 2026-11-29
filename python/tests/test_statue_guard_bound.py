# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The link guard's cutting-part check is conservative (2026-11-21, TOLERANCE_BUDGET 5.2): a pose the guard passes
has an exact penetration of the cutting part (the Cutter model) of at most ball_tol, per statue tool, the 2 mm
tapered ball included; every pose today's sphere-chain reading refuses stays refused; the fine re-check keeps the
refusals near the threshold."""
import math

import numpy as np
import pytest

from lithocam import statue as S
from lithocam.studio import statue_ops as O

TOL = 0.3
# the statue tools of examples/data/statue_tools.csv (diameter, flute length, shank, stickout, tip radius, taper)
TOOLS = {
    "B16": S.Cutter("ball", 8.0, 8.0, 40.0, 8.0, 80.0),
    "B12": S.Cutter("ball", 6.0, 6.0, 30.0, 6.0, 70.0),
    "B6W": S.Cutter("ball", 3.0, 3.0, 15.0, 3.0, 42.0),
    "TB2L": S.Cutter("taper", 1.0, 3.0, 50.0, 3.0, 90.0, half_angle=math.radians(5.0)),
    "V30": S.Cutter("cone", 0.1, 3.0, 12.0, 3.0, 40.0, half_angle=math.radians(15.0)),
}
HALF = math.radians(30.0)          # the ridge: a wedge of 60 deg whose edge is the y axis, opening towards +x


@pytest.fixture(scope="module")
def ridge():
    L, Y, H = 10.0, 12.0, 10.0 * math.tan(HALF)
    V = np.array([[0, -Y, 0], [L, -Y, -H], [L, -Y, H], [0, Y, 0], [L, Y, -H], [L, Y, H]], float)
    F = np.array([[0, 2, 1], [3, 4, 5], [0, 1, 4], [0, 4, 3], [0, 3, 5], [0, 5, 2], [1, 2, 5], [1, 5, 4]])
    return S.make_model(V, F, table_radius=0.0, field_cell=0.25, field_max=12.0)


def _guard(model, c):
    return O.CutterGuard(None, None, np.eye(4), np.eye(4), 0.0, model, c, ball_tol=TOL, body=False)


def _model_radius(c, z):
    """The tool's cutting radius at height z (mm from the tip), written out here: a ball cutter's flute radius; a
    tapered ball's flank tangent to the ball (r / cos a at the ball centre, + tan a per mm, up to D / 2); a V tool's
    flank from its tip radius (r + z tan a, up to D / 2). The Cutter's 2 mm stack steps are not the tool."""
    if c.kind == "taper":
        return min(c.r / math.cos(c.half_angle) + max(z - c.r, 0.0) * math.tan(c.half_angle), c.radius)
    if c.kind == "cone":
        return min(c.r + z * math.tan(c.half_angle), c.radius)
    return c.radius


def _exact(c, rho, u):
    """Exact penetration (mm) of the cutting part into the wedge whose edge passes the axis at distance rho, height
    u: the deepest wedge point (radial rho + s, height u + w, |w| <= s tan 30 deg), by a fine grid."""
    s = np.linspace(0.0, 3.0, 601)
    best = -np.inf
    for f in np.linspace(-1.0, 1.0, 41):
        x, z = rho + s, u + f * s * math.tan(HALF)
        d = np.full(len(s), -np.inf)
        if c.centre_offset() > 0:
            d = np.maximum(d, c.r - np.hypot(x, z - c.centre_offset()))
            body = (z >= c.centre_offset()) & (z <= c.flute)
        else:
            body = (z >= 0.0) & (z <= c.flute)
        rz = np.array([_model_radius(c, v) for v in z])
        d = np.where(body, np.maximum(d, rz - x), d)          # radial depth (the deepest point of a flank)
        best = max(best, float(d.max()))
    return best


def _cases(c, rng, n):
    """Edge positions (rho, u): heights over the cutting part, radial distance from about 1.2 mm clear to 1 mm in;
    half of them midway between two of today's spheres (where the chain reads short)."""
    lo = c.centre_offset() if c.centre_offset() > 0 else 0.5
    t = np.linspace(lo, c.flute, int(math.ceil((c.flute - lo) / O.CutterGuard.CUTTING_STEP_MM)) + 1)
    u = np.where(np.arange(n) % 2 == 0, rng.uniform(lo, c.flute - 0.5, n),
                 (t[:-1] + t[1:])[rng.integers(0, len(t) - 1, n)] / 2.0)
    rr = np.array([max(_model_radius(c, v), c.r) for v in u])
    rho = rr - rng.uniform(-1.2, 1.0, n)
    keep = rho > 0.05
    return rho[keep], u[keep]


@pytest.mark.parametrize("name", list(TOOLS))
def test_passing_the_guard_bounds_the_exact_penetration(ridge, name):
    """Per tool: every pose whose exact penetration exceeds ball_tol is refused (also where today's reading passes
    it, which happens for every tool midway between spheres); every pose today's reading refuses is refused; a pose
    clear of the threshold by the bound's margin passes."""
    c = TOOLS[name]
    g = _guard(ridge, c)
    rho, u = _cases(c, np.random.default_rng(11), 240)
    tips = np.c_[-rho, np.zeros(len(rho)), -u]
    axes = np.tile([0.0, 0.0, 1.0], (len(rho), 1))
    exact = np.array([_exact(c, a, b) for a, b in zip(rho, u)])
    refused = g.cutting_refused(tips, axes)
    today = g.cutting_pen(tips, axes) > TOL
    bound = g.pen_bound(tips, axes)
    assert (bound >= exact - 1e-6).all(), np.max(exact - bound)            # an upper bound, every case
    assert refused[exact > TOL + 1e-6].all()                                # the claim: pass => exact <= tol
    assert refused[today].all()                                             # never passes what today refuses
    missed = (exact > TOL + 1e-6) & ~today
    assert missed.any()                                                     # today's chain passes some of them
    margin = 0.05                                       # the fine chain over-reads by about h^2 / (8 rho)
    assert not (refused & ~today)[exact < TOL - margin].any()                # the fine re-check keeps it tight
    assert g.fine_checks > 0


def test_today_misses_a_penetration_the_budget_quotes(ridge):
    """B16, an edge midway between two spheres 0.36 mm inside the flute radius: today's reading passes it
    (TOLERANCE_BUDGET 5.2: up to 0.365 mm), the guard refuses it; 0.24 mm inside passes both."""
    c = TOOLS["B16"]
    g = _guard(ridge, c)
    u = c.r + 1.0                                     # midway between the first two spheres (h = 2 mm)
    for p, want in ((0.36, True), (0.24, False)):
        tips, axes = np.array([[-(c.r - p), 0.0, -u]]), np.array([[0.0, 0.0, 1.0]])
        assert _exact(c, c.r - p, u) == pytest.approx(p, abs=1e-3)
        assert g.cutting_pen(tips, axes)[0] <= TOL
        assert bool(g.cutting_refused(tips, axes)[0]) == want


@pytest.mark.parametrize("cell", [1.0, 4.0])
def test_cutter_inside_the_stone_is_refused(cell):
    """Spheres inside a solid block read clear (deep: farther from the surface than their radius) or shallow (a
    ball centre 2.8 mm under the top reads 0.2 mm) by surface distance alone; the guard refuses both from the
    field's occupancy confirmed by the mesh. A cutter just outside the block, in voxels of a coarse field that
    reach past the surface, is not refused."""
    from test_statue import grid_block
    V, F = grid_block(41, 41, (40.0, 40.0), 40.0, lambda X, Y: np.zeros_like(X))
    model = S.make_model(V, F, table_radius=0.0, field_cell=cell, field_max=20.0)
    g = _guard(model, TOOLS["B6W"])
    up, down = np.array([[0.0, 0.0, 1.0]]), np.array([[0.0, 0.0, -1.0]])
    for tip, ax in ((np.array([[20.0, 20.0, 5.0]]), up), (np.array([[20.0, 20.0, 40.2]]), down)):
        assert g.cutting_pen(tip, ax)[0] <= TOL                             # today's reading passes it
        assert g.cutting_refused(tip, ax)[0] and np.isinf(g.pen_bound(tip, ax)[0])
    for z in (40.4, 41.0, 42.0):                                            # 0.4 to 2 mm over the top, pointing up
        tip = np.array([[20.0, 20.0, z]])
        assert not g.cutting_refused(tip, up)[0] and g.pen_bound(tip, up)[0] <= 0.0
