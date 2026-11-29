# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""AMRR plane sequence (lithocam.stoneplan.amrr, port of Frahan AmrrPlanner with a convex-hull target)."""
import numpy as np
import pytest

import port2_shapes as S
from lithocam.stoneplan import amrr as AM
from lithocam.stoneplan.polyhedron import ConvexPolyhedron

pytest.importorskip("manifold3d")


def _blank(V, margin=10.0):
    lo, hi = V.min(0) - margin, V.max(0) + margin
    return ConvexPolyhedron.box(*lo, *hi)


@pytest.mark.parametrize("shape", ["ico1", "cone", "wedge"])
def test_hull_plan_converges_monotonically(shape):
    V, F = {"ico1": lambda: S.icosphere(50.0, 1), "cone": S.cone, "wedge": S.wedge}[shape]()
    hull = AM.HullTarget.of_points(V)
    plan = AM.plan_cuts(_blank(V), hull, feed_mm_per_min=50.0)
    v = np.array(plan.volumes)
    assert np.all(np.diff(v) < 0)                                   # every cut removes material
    assert plan.stop.startswith("converged") or plan.stop.startswith("no vertex")
    assert 0.0 <= plan.excess_fraction < AM.CONVERGENCE_FRACTION     # within Frahan's 1e-3 of the blank
    assert plan.final.volume() >= hull.volume * (1 - 1e-9)
    for s in plan.steps:                                             # no cut enters the part
        assert ((V - s.point) @ s.normal).max() <= 1e-9 * 100
        assert s.time_min == pytest.approx(s.section_diameter / 50.0)
        assert s.removed_volume > 0 and s.section_area > 0
    assert plan.removed_total == pytest.approx(plan.blank_volume - plan.final.volume())


def test_wedge_ends_exactly_on_its_hull():
    V, F = S.wedge()
    plan = AM.plan_cuts(_blank(V), AM.HullTarget.of_points(V))
    assert len(plan.steps) == 6 and plan.final.volume() == pytest.approx(132000.0, rel=1e-9)


def test_no_feed_no_times():
    V, F = S.wedge()
    plan = AM.plan_cuts(_blank(V), AM.HullTarget.of_points(V))
    assert plan.time_total is None and plan.amrr is None and all(s.time_min is None for s in plan.steps)
    with pytest.raises(ValueError):
        AM.plan_cuts(_blank(V), AM.HullTarget.of_points(V), feed_mm_per_min=0.0)


def test_sphere_target_port():
    plan = AM.plan_cuts(ConvexPolyhedron.box(-60, -60, -60, 60, 60, 60), AM.SphereTarget([0, 0, 0], 50.0))
    v = np.array(plan.volumes)
    assert np.all(np.diff(v) < 0) and len(plan.steps) == AM.MAX_CUTS
    for s in plan.steps:                                             # every plane is tangent to the sphere
        assert np.linalg.norm(s.point) == pytest.approx(50.0) and s.point @ s.normal == pytest.approx(50.0)
    assert plan.final.volume() > 4 / 3 * np.pi * 50 ** 3


@pytest.mark.parametrize("s", [0.1, 10.0])
def test_scale_invariance(s):
    V, F = S.cone()
    a = AM.plan_cuts(_blank(V), AM.HullTarget.of_points(V))
    b = AM.plan_cuts(_blank(V * s, 10.0 * s), AM.HullTarget.of_points(V * s))
    assert len(a.steps) == len(b.steps)
    for x, y in zip(a.steps, b.steps):
        assert np.allclose(x.normal, y.normal, atol=1e-9)
        assert y.removed_volume == pytest.approx(x.removed_volume * s ** 3, rel=1e-9)
