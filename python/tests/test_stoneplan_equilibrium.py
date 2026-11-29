# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
"""RBE and CRA (Frahan CraStabilityCheckerTests and CraStabilityTests; Lean lean/Lithocam/Equilibrium.lean).
mu values here are TEST inputs, not material data: the library has no default friction."""
import math

import numpy as np
import pytest

from lithocam.stoneplan import equilibrium as E

pytest.importorskip("scipy")


def blk(i, box, fixed=False):
    return E.Block(i, E.box_tris(*box), 2400.0, fixed)


def stack2():
    return [blk("g", (0, 0, 0, 1, 1, .5), True), blk("u", (0, 0, .5, 1, 1, 1))]


def hmodel():
    return [blk("L", (0, 0, 0, .4, .4, 1.2), True), blk("R", (1, 0, 0, 1.4, .4, 1.2), True),
            blk("B", (.4, 0, .6, 1, .4, .9))]


def test_two_box_stack_certified():
    b = stack2()
    r = E.cra(b, E.detect_interfaces(b), 0.6)
    assert r.stable and r.certified


def test_cantilever_unstable():
    b = [blk("g", (0, 0, 0, 1, 1, .5), True), blk("u", (.8, 0, .5, 1.8, 1, 1))]
    r = E.cra(b, E.detect_interfaces(b), 0.6)
    assert not r.stable and r.rbe.status == "infeasible"


def test_hmodel_rbe_accepts_cra_rejects():
    """Kao 2022's counterexample: a beam between two columns touching only vertical faces."""
    b = hmodel()
    ifs = E.detect_interfaces(b)
    assert len(ifs) == 2
    assert E.rbe(b, ifs, 0.7).stable
    assert not E.cra(b, ifs, 0.7).stable


@pytest.mark.parametrize("ang,mu,stable", [(10, 0.3, True), (20, 0.3, False), (20, 0.6, True), (30, 0.6, False),
                                           (30, 0.8, True)])
def test_sliding_threshold_inscribed_pyramid(ang, mu, stable):
    """Tilted gravity on a resting block: slides iff tan(angle) > mu cos(pi/8) (the inscribed 8-face pyramid)."""
    b = stack2()
    g = (9.80665 * math.sin(math.radians(ang)), 0, -9.80665 * math.cos(math.radians(ang)))
    assert E.cra(b, E.detect_interfaces(b), mu, gravity=g).stable is stable


def test_certificate_satisfies_equilibrium_and_cone():
    """cra_farkas: a stable verdict's forces are a feasible point of {A f = g, f in K}, re-derived independently."""
    for b, mu in ((stack2(), 0.7), (hmodel(), 0.7)):
        ifs = E.detect_interfaces(b)
        r = E.rbe(b, ifs, mu)
        assert r.stable
        F = r.forces
        com = {x.id: x.volume_com()[1] for x in b}
        W = {x.id: 2400.0 * abs(x.volume_com()[0]) for x in b}
        tot = {x.id: [np.zeros(3), np.zeros(3)] for x in b if not x.fixed}
        j = 0
        for f in ifs:
            for p in f.polygon:
                fn = F[j, 0] - F[j, 1]
                assert fn >= -1e-6 * r.max_compression
                assert math.hypot(F[j, 2], F[j, 3]) <= mu * max(fn, 0) + 1e-6 * r.max_compression
                vec = fn * f.normal + F[j, 2] * f.t1 + F[j, 3] * f.t2
                for bid, s in ((f.b, 1.0), (f.a, -1.0)):
                    if bid in tot:
                        tot[bid][0] += s * vec
                        tot[bid][1] += np.cross(p - com[bid], s * vec)
                j += 1
        for bid, (force, mom) in tot.items():
            force = force + W[bid] * np.array([0, 0, -9.80665])
            assert np.abs(force).max() <= 1e-4 * W[bid] * 9.80665
            assert np.abs(mom).max() <= 1e-4 * W[bid] * 9.80665


def test_admissible_set_convex_midpoint():
    """admissibleSet_convex: the midpoint of two admissible force states is admissible."""
    b = stack2()
    ifs = E.detect_interfaces(b)
    S = E.build_system(b, ifs)
    G, _ = E.friction_pyramid(len(S.cols), 0.6)
    f1 = E.rbe(b, ifs, 0.6).forces.ravel()
    f2 = E._feasible_point(S.A, -S.w, G, np.where(np.arange(len(f1)) % 4 < 2, 0.0, -np.inf), np.full(len(f1), np.inf))
    m = 0.5 * (f1 + f2)
    assert np.abs(S.A @ m + S.w).max() < 1e-6 * np.abs(S.w).max() and np.all(G @ m <= 1e-6 * np.abs(S.w).max())


def test_mu_required_and_floating_block():
    b = stack2()
    with pytest.raises(ValueError):
        E.rbe(b, E.detect_interfaces(b), None)
    lone = [blk("g", (0, 0, 0, 1, 1, .5), True), blk("u", (0, 0, 2, 1, 1, 3))]
    assert not E.rbe(lone, [], 0.5).stable


def test_resting_piece_helper():
    piece = E.box_tris(0, 0, 0, 0.4, 0.3, 0.2)
    sup = [np.array([(0, 0, 0), (0.4, 0, 0), (0.4, 0.3, 0), (0, 0.3, 0)], float)]
    assert E.resting_piece(piece, sup, mu=0.5).stable
    sup_edge = [np.array([(0.35, 0, 0), (0.4, 0, 0), (0.4, 0.3, 0), (0.35, 0.3, 0)], float)]
    assert not E.resting_piece(E.box_tris(-0.4, 0, 0, 0.4, 0.3, 0.2), sup_edge, mu=0.5).stable


def test_sourced_friction_none_or_positive():
    s = E.sourced_friction("granite")
    assert s is None or s["mu"] > 0
    lime = E.sourced_friction("limestone")
    if lime is not None:                                   # the low end of every saw-cut row (conservative)
        from lithocam import materials_mechanics as mm
        lows = [r["low"] for r in mm.lookup("limestone", "friction_coefficient") if r["low"] is not None]
        assert lime["mu"] == pytest.approx(min(lows))
