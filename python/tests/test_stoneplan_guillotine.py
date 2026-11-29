# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
"""Staged guillotine wire-saw sequencing (the pyfrahan self-tests a-d, synthetic beds only)."""
import numpy as np
import pytest

from lithocam.stoneplan import guillotine as G

BENCH = (0.0, 0.0, 0.0, 6000.0, 4000.0, 3000.0)        # mm


def test_no_fracture_reproduces_the_analytic_grid():
    """Self-test b: on a fracture-free exact-multiple bench the pack equals the analytic grid count."""
    kerf = 10.0
    bench = (0, 0, 0, 3 * 1010.0, 2 * 1010.0, 2 * 760.0)
    r = G.pack_guillotine(bench, None, 1000.0, 1000.0, 750.0, kerf, factors=[1.0])
    assert r.block_count == G.analytic_grid_count(bench, 1000.0, 1000.0, 750.0, kerf) == 12


def test_separable_fraction_is_one():
    """Self-test a: full-span stage cuts make every slab guillotine-separable (Lean GuillotineTree)."""
    beds = [G.plane_surface(BENCH, 1800.0, 8.0, 45.0), G.plane_surface(BENCH, 900.0, 4.0, 200.0)]
    r = G.pack_guillotine(BENCH, beds, 1200.0, 900.0, 600.0, 8.0, slab_grid_res=14)
    assert r.block_count > 0 and r.min_separable_fraction == 1.0
    assert 0 < r.recovery_fraction < 1


def test_blocks_never_cross_a_bed():
    """Fracture following: no block straddles a mapped bed (a joint is a free cut)."""
    z0 = 1500.0
    beds = [G.plane_surface(BENCH, z0, 10.0, 90.0)]
    r = G.pack_guillotine(BENCH, beds, 1000.0, 800.0, 500.0, 8.0, slab_grid_res=16)
    t = np.tan(np.radians(10.0))
    for b in r.blocks:
        xs = (b[0], b[3])
        zbed = [z0 - t * (x - 3000.0) for x in xs]            # dipping east: z falls with x
        above = b[2] >= max(zbed) - 1e-6
        below = b[5] <= min(zbed) + 1e-6
        assert above or below, b


def test_kerf_gap_between_neighbours():
    r = G.pack_guillotine(BENCH, None, 1000.0, 1000.0, 1000.0, 10.0, factors=[1.0])
    B = np.asarray(r.blocks)
    for i in range(len(B)):
        for j in range(i + 1, len(B)):
            ov = [min(B[i][a + 3], B[j][a + 3]) - max(B[i][a], B[j][a]) for a in range(3)]
            assert min(ov) <= -10.0 + 1e-6, (B[i], B[j])       # separated by at least the kerf on some axis


def test_saw_pass_lines_and_cut_planes_axis_aligned():
    r = G.pack_guillotine(BENCH, None, 1000.0, 1000.0, 1000.0, 10.0, factors=[1.0])
    xs, ys = G.saw_pass_lines(r.blocks, 10.0)
    assert len(xs) >= 2 and len(ys) >= 2 and all(lo < hi for _, lo, hi in xs + ys)
    a, planes = G.cut_face_area(r.blocks, 10.0)
    assert a > 0 and planes > 0


def test_mesh_inside_parity():
    m = G.MeshInside(G._stitch_slab(np.full((5, 5), 10.0), np.zeros((5, 5)), 0, 0, 10, 10, 5, 5, 0.5)[0])
    assert m.contains([[5, 5, 5]])[0] and not m.contains([[5, 5, 11]])[0] and not m.contains([[11, 5, 5]])[0]


def test_bad_input():
    with pytest.raises(ValueError):
        G.pack_guillotine(BENCH, None, 0.0, 1.0, 1.0, 1.0)
