# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Bad numbers at the C++ boundary reach Python as ValueError (std::invalid_argument through the bindings), with the
argument named, and the stock is left unchanged (tests/test_bad_input.cpp has the C++ properties)."""
import math
import os

import pytest

core = pytest.importorskip("lithocam.studio.core")
lc = core.lc


def _has_r3_checks():
    """Feature probe: a core with the R3 argument checks (2026-11-25) raises ValueError for cell = inf; an older core
    returns a 1 x 1 grid for it (no undefined behaviour, unlike cell = 0)."""
    try:
        lc.make_stock(0.0, 1.0, 0.0, 1.0, float("inf"), 0.0)
    except ValueError:
        return True
    except Exception:  # noqa: BLE001 - any other outcome: not the R3 checks
        return False
    return False


needs_r3 = pytest.mark.skipif(not _has_r3_checks(),
                                reason="the loaded core lacks the R3 argument checks (make_stock accepts cell = inf); "
                                       "build the core from dev/review-fixes or later")


@needs_r3
@pytest.mark.parametrize("cell", [0.0, -1.0, math.nan, 1e-9])
def test_make_stock_bad_cell_is_a_value_error(cell):
    with pytest.raises(ValueError, match="cell"):
        lc.make_stock(0.0, 10.0, 0.0, 10.0, cell, 5.0)


@needs_r3
def test_make_stock_max_below_min_and_paths_with_zero_steps():
    with pytest.raises(ValueError, match="xmax"):
        lc.make_stock(0.0, -10.0, 0.0, 10.0, 1.0, 5.0)
    pts = []
    for x, y in ((0.0, 0.0), (10.0, 0.0), (0.0, 10.0)):
        q = lc.P3()
        q.x, q.y, q.z = x, y, 0.0
        pts.append(q)
    tri = lc.Tri()
    tri.a, tri.b, tri.c = pts
    mesh = lc.TriMesh([tri], 0.0)
    ball = lc.Cutter()
    ball.kind, ball.radius = lc.CutterKind.Ball, 2.0
    for bad in (0.0, -1.0, math.nan):
        p = lc.PathParams()
        p.max_step = bad
        with pytest.raises(ValueError, match="max_step"):
            lc.adaptive_line(ball, mesh, 0.0, 1.0, 9.0, 1.0, p)
        with pytest.raises(ValueError, match="stepover"):
            lc.zigzag(ball, mesh, 0.0, 9.0, 0.0, 9.0, bad, lc.PathParams())


@needs_r3
def test_inconsistent_zmap_is_refused_and_unchanged():
    zm = lc.make_stock(0.0, 10.0, 0.0, 10.0, 0.5, 5.0)
    before = list(zm.z)
    ball = lc.Cutter()
    ball.kind, ball.radius = lc.CutterKind.Ball, 2.0
    a, b = lc.CLPoint(), lc.CLPoint()
    a.x, a.y, a.z, a.contact = 1.0, 1.0, 0.0, True
    b.x, b.y, b.z, b.contact = math.nan, 6.0, 0.0, True
    with pytest.raises(ValueError, match="CL point"):
        lc.cut_move(zm, ball, a, b)
    zm.nx = 40                                   # z no longer holds nx * ny heights
    b.x = 8.0
    with pytest.raises(ValueError, match="stock.z.size"):
        lc.cut_move(zm, ball, a, b)
    assert list(zm.z) == before


def test_review_fix_core_has_the_r3_checks():
    """Not gated on the probe: on a core built from dev/review-fixes (folder name core_reviewfix*) the probe itself
    must find the checks, so a regression of the inf check fails here instead of skipping the tests above."""
    if "core_reviewfix" not in os.environ.get("LITHOCAM_CORE", ""):
        pytest.skip("LITHOCAM_CORE does not name a core built from dev/review-fixes")
    assert _has_r3_checks(), "make_stock accepted cell = inf on a review-fix core"


@needs_r3
@pytest.mark.parametrize("cell", [math.nan, math.inf])
def test_trimesh_bad_cell_is_a_value_error(cell):
    q = lc.P3()
    q.x, q.y, q.z = 0.0, 0.0, 0.0
    tri = lc.Tri()
    tri.a, tri.b, tri.c = q, q, q
    with pytest.raises(ValueError, match="cell"):
        lc.TriMesh([tri], cell)
