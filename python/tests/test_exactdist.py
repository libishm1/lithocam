# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Exact-reference verifier (lithocam.verify.exactdist): known distances, forged certificates, rounding of the
direction, exact convex weights. CPU only, numpy and the standard library."""
import itertools
import math
from fractions import Fraction

import numpy as np
import pytest

from lithocam.verify import exactdist as X


def box(lo, hi):
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)


def exact_box_dist2(la, ha, lb, hb):
    """Exact squared distance of two axis-aligned boxes (floats taken exactly)."""
    s = Fraction(0)
    for k in range(3):
        g = max(Fraction(lb[k]) - Fraction(ha[k]), Fraction(la[k]) - Fraction(hb[k]), Fraction(0))
        s += g * g
    return s


TET = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)


def test_known_distances_boxes_and_tetrahedra():
    A = box((0, 0, 0), (1, 1, 1))
    for shift, d in (((3, 0, 0), 2.0), ((2, 2, 2), math.sqrt(3.0)), ((0.25, 0.5, 1.75), 0.75)):
        B = A + np.array(shift)
        pb = X.bound_pair(A, A, B, B)
        assert pb.lb <= d <= pb.ub
        assert pb.ub - pb.lb < 1e-12
    # tetrahedron against a point-like tetrahedron face: the plane x+y+z = 1, distance of (1,1,1) is 2/sqrt(3)
    far = TET * 0.01 + np.array([1.0, 1.0, 1.0])
    pb = X.bound_pair(TET, TET, far, far)
    exact = 2.0 / math.sqrt(3.0)     # (1,1,1) to the face x+y+z=1
    assert pb.lb <= exact + 1e-15 and pb.ub >= exact - 1e-15
    assert pb.ub - pb.lb < 1e-12


def test_decide_pair_sides_and_the_tie():
    A = box((0, 0, 0), (1, 1, 1))
    B = A + np.array([3.0, 0, 0])
    assert X.decide_pair(A, A, B, B, 1.9)[0] == X.CLEAR
    assert X.decide_pair(A, A, B, B, 2.1)[0] == X.UNDER
    assert X.decide_pair(A, A, B, B, 2.0)[0] == X.UNDECIDED       # exactly at the clearance: not proven either way


def test_overlap_needs_an_exact_witness_at_zero_clearance():
    A = box((0, 0, 0), (1, 1, 1))
    B = A + np.array([0.5, 0.25, 0.125])
    s, pb = X.decide_pair(A, A, B, B, 0.0)
    assert s == X.UNDER and pb.overlap_proven and pb.ub == 0.0
    # contained shape
    C = box((0.4, 0.4, 0.4), (0.6, 0.6, 0.6))
    s, pb = X.decide_pair(A, A, C, C, 0.0)
    assert s == X.UNDER and pb.overlap_proven


def test_forged_clear_certificates_are_rejected():
    A = box((0, 0, 0), (1, 1, 1))
    B = A + np.array([3.0, 0, 0])
    assert X.verify_clear(A, B, (1, 0, 0), 1.9)
    assert not X.verify_clear(A, B, (1, 0, 0), 2.0)           # gap = 2: not greater than c = 2
    assert not X.verify_clear(A, B, (0, 1, 0), 0.0)           # does not separate
    assert not X.verify_clear(A, B, (-1, 0, 0), 0.0)          # wrong side
    assert not X.verify_clear(A, B, (0, 0, 0), 0.0)           # zero vector
    assert not X.verify_clear(A, B, (1, 0, 0), 2.5)           # claims more than the plane proves
    O = A + np.array([0.5, 0, 0])
    for v in itertools.product((-1, 0, 1), repeat=3):          # overlapping shapes: no direction proves anything
        assert not X.verify_clear(A, O, v, 0.0)
    assert X.clear_lower_bound(A, O, (1, 0, 0)) == 0.0


def test_forged_witnesses_are_rejected():
    A = box((0, 0, 0), (1, 1, 1))
    B = A + np.array([3.0, 0, 0])
    one = Fraction(1)
    good_a, good_b = [(7, one)], [(0, one)]                     # (1,1,1) and (3,0,0): |x-y|^2 = 4 + 1 + 1
    assert X.witness_dist2(A, B, good_a, good_b) == 6
    assert not X.verify_under(A, B, good_a, good_b, 2.0)        # 6 < 4 is false
    assert X.verify_under(A, B, good_a, good_b, 2.5)
    assert X.witness_dist2(A, B, [(0, Fraction(3, 2)), (7, Fraction(-1, 2))], good_b) is None      # negative weight
    assert X.witness_dist2(A, B, [(0, Fraction(1, 2)), (7, Fraction(1, 2) + Fraction(1, 10 ** 9))], good_b) is None  # sum != 1
    assert X.witness_dist2(A, B, [(0, Fraction(1, 2))], good_b) is None
    assert X.witness_dist2(A, B, [], good_b) is None
    assert X.witness_upper_bound(A, B, [(0, Fraction(2))], good_b) == math.inf
    # c = 0 needs x = y exactly
    assert not X.verify_under(A, B, good_a, good_b, 0.0)


def test_rounding_of_v_never_gives_a_false_proof():
    rng = np.random.default_rng(3)
    proofs = 0
    for _ in range(150):
        la, lb_ = rng.uniform(-1, 1, 3), rng.uniform(-1, 1, 3)
        ha, hb = la + rng.uniform(0.1, 1, 3), lb_ + rng.uniform(0.1, 1, 3)
        A, B = box(la, ha), box(lb_, hb)
        d2 = exact_box_dist2(la, ha, lb_, hb)
        prop = X.gjk(A, B)
        v = -prop.v
        c = float(math.sqrt(float(d2))) * rng.uniform(0.0, 1.2) if d2 > 0 else 0.0
        for den in (1, 2, 3, 7, 10, 100, 10 ** 6):
            vr = tuple(Fraction(float(x)).limit_denominator(den) for x in v)
            if X.verify_clear(A, B, vr, c):
                proofs += 1
                assert d2 > Fraction(c) ** 2
                lbv = X.clear_lower_bound(A, B, vr)
                assert Fraction(lbv) ** 2 <= d2
        # a random perturbed direction is also never a false proof
        for _ in range(5):
            vp = v + rng.normal(0, 0.3, 3)
            if X.verify_clear(A, B, vp, c):
                assert d2 > Fraction(c) ** 2
    assert proofs > 100


def test_float_screen_matches_brute_force_extremes():
    rng = np.random.default_rng(5)
    V = rng.normal(size=(400, 3))
    V[:20] = V[0]                      # ties
    for _ in range(20):
        v = rng.normal(size=3)
        ve = [Fraction(float(x)) for x in v]
        vals = [sum(Fraction(float(V[i, k])) * ve[k] for k in range(3)) for i in range(len(V))]
        assert X.extreme(V, v, True)[0] == max(vals)
        assert X.extreme(V, v, False)[0] == min(vals)


def test_witness_weights_are_exact_convex_combinations():
    rng = np.random.default_rng(11)
    for _ in range(60):
        A = rng.normal(size=(30, 3))
        B = rng.normal(size=(40, 3)) + np.array([3.0, 0, 0])
        p = X.gjk(A, B)
        wa = X.rationalise_weights([a for a, _ in p.simplex], p.lam)
        wb = X.rationalise_weights([b for _, b in p.simplex], p.lam)
        for ws in (wa, wb):
            assert all(w >= 0 for _, w in ws)
            assert sum((w for _, w in ws), Fraction(0)) == 1          # exactly, not to a tolerance
        pb = X.bound_pair(A, A, B, B)
        assert pb.lb <= pb.ub and pb.ub - pb.lb < 1e-9
    # overlap weights solve the system exactly
    A = box((0, 0, 0), (1, 1, 1))
    B = A + np.array([0.3, 0.2, 0.1])
    p = X.gjk(A, B)
    assert p.overlap
    lam = X.solve_overlap([X._row(A, a) for a, _ in p.simplex], [X._row(B, b) for _, b in p.simplex])
    assert lam is not None and sum(lam) == 1 and all(x >= 0 for x in lam)


def test_axis_boxes_equal_the_exact_certificate():
    rng = np.random.default_rng(2)
    for _ in range(200):
        la, lb_ = rng.uniform(-1, 1, 3), rng.uniform(-1, 1, 3)
        ha, hb = la + rng.uniform(0, 0.5, 3), lb_ + rng.uniform(0, 0.5, 3)
        c = float(rng.uniform(0, 0.8))
        bulk = bool(X.axis_clear_boxes(la, ha, lb_, hb, c))
        exact = any(X.verify_clear(box(la, ha), box(lb_, hb), e, c) or X.verify_clear(box(la, ha), box(lb_, hb), tuple(-x for x in e), c)
                    for e in ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
        if bulk:
            assert exact                      # a bulk proof is always an exact proof
    assert X.axis_clear_boxes(np.zeros(3), np.ones(3), np.array([2.0, 0, 0]), np.array([3.0, 1, 1]), 0.999)
    assert not X.axis_clear_boxes(np.zeros(3), np.ones(3), np.array([2.0, 0, 0]), np.array([3.0, 1, 1]), 1.0)


def test_cylinder_polygons_contain_and_lie_inside_the_cylinder():
    r, h = 0.37, 0.11
    out, inn = X.cylinder_polytopes(r, h)
    n = X.CYL_SEGMENTS
    # inner: every vertex inside the circle, exactly
    for p in inn[:n]:
        assert Fraction(float(p[0])) ** 2 + Fraction(float(p[1])) ** 2 <= Fraction(r) ** 2
    assert abs(inn[0, 2]) <= h
    # outer: every edge line is at distance >= r from the axis, exactly (cross^2 / |q-p|^2 >= r^2)
    for i in range(n):
        p, q = out[i], out[(i + 1) % n]
        px, py, qx, qy = (Fraction(float(t)) for t in (p[0], p[1], q[0], q[1]))
        cross = px * qy - py * qx
        assert cross * cross >= Fraction(r) ** 2 * ((qx - px) ** 2 + (qy - py) ** 2)
    assert out[0, 2] >= h
    # a cylinder against a box: both outer and inner brackets hold, gap about r (1/cos(pi/n) - 1)
    A = X.Convex(out, inn)
    B = X.Convex(box((1, -0.2, -0.2), (1.2, 0.2, 0.2)))
    pb = X.bound_pair(A.outer, A.inner, B.outer, B.inner)
    assert pb.lb <= 1 - r <= pb.ub + 1e-12
    assert pb.ub - pb.lb < 1e-5


def _rot(axis, ang):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def test_cylinder_polygons_follow_a_rotated_pose():
    """A pose T moves the local polygons by x -> R x + t (its axis is R e_z). A rotation that is not its own inverse,
    so R and R^T differ."""
    r, h = 0.37, 0.11
    T = np.eye(4)
    T[:3, :3] = _rot((1.0, 2.0, 0.5), 1.1)
    T[:3, 3] = (0.3, -0.2, 0.9)
    R, t = T[:3, :3], T[:3, 3]
    assert np.abs(R - R.T).max() > 0.5
    out0, inn0 = X.cylinder_polytopes(r, h)
    out, inn = X.cylinder_polytopes(r, h, T)
    assert np.allclose(out, out0 @ R.T + t, atol=1e-14) and np.allclose(inn, inn0 @ R.T + t, atol=1e-14)
    # a small box 0.3 beyond the +z cap, on the cylinder's axis R e_z: the gap is 0.3 less the box's reach toward the cap
    p = t + R[:, 2] * (h + 0.3)
    hb = 0.01
    B = box(p - hb, p + hb)
    pb = X.bound_pair(out, inn, B, B)
    reach = hb * np.abs(R[:, 2]).sum()                     # the box's support along the axis
    assert pb.lb <= 0.3 - reach + 1e-9 and pb.ub >= 0.3 - reach - X.CYL_EPS - 1e-9
    assert pb.ub - pb.lb < 1e-5


def test_box_lower_bound_never_exceeds_the_exact_box_gap_and_is_tight():
    rng = np.random.default_rng(7)
    n_gap = 0
    for _ in range(300):
        la, lb_ = rng.uniform(-1, 1, 3), rng.uniform(-1, 1, 3)
        ha, hb = la + rng.uniform(0, 0.6, 3), lb_ + rng.uniform(0, 0.6, 3)
        d2 = exact_box_dist2(la, ha, lb_, hb)
        lbb = float(X.box_lower_bound(la, ha, lb_, hb))
        assert Fraction(lbb) ** 2 <= d2                                    # never above the exact distance
        assert lbb >= math.sqrt(float(d2)) * (1 - 1e-8)                   # and only the stated scale below it
        n_gap += d2 > 0
    assert n_gap > 100
    # rows broadcast (the bulk use in tools/verify_engines.py)
    lo = np.array([[0.0, 0, 0], [3.0, 0, 0]])
    got = X.box_lower_bound(lo, lo + 1, np.array([[2.0, 0, 0]]), np.array([[2.5, 1, 1]]))
    assert got.shape == (2,) and abs(got[0] - 1.0) < 1e-8 and abs(got[1] - 0.5) < 1e-8


def test_sqrt_rounding_is_outward():
    for q in (Fraction(2), Fraction(1, 3), Fraction(10 ** 20 + 1), Fraction(4), Fraction(0)):
        lo, hi = X.sqrt_down(q), X.sqrt_up(q)
        assert Fraction(lo) ** 2 <= q <= Fraction(hi) ** 2
        assert lo == hi or math.nextafter(lo, math.inf) == hi


def test_sample_verdict_stops_on_first_proven_contact():
    A = box((0, 0, 0), (1, 1, 1))
    far = A + np.array([5.0, 0, 0])
    near = A + np.array([1.005, 0, 0])
    pairs = [(A, A, far, far, 0.01), (A, A, near, near, 0.01), (A, A, far, far, 0.01)]
    r = X.sample_verdict(pairs)
    assert r == dict(verdict="contact", n_clear=1, n_under=1, n_undecided=0)      # stopped: the third pair not read
    r = X.sample_verdict(pairs, stop_on_under=False)
    assert r == dict(verdict="contact", n_clear=2, n_under=1, n_undecided=0)      # every pair read
    assert X.sample_verdict([pairs[0], pairs[2]]) == dict(verdict="clear", n_clear=2, n_under=0, n_undecided=0)


def test_sample_verdict_never_turns_an_undecided_pair_into_clear():
    """A pair exactly at its clearance is UNDECIDED (test_decide_pair_sides_and_the_tie). A sample with such a pair and
    no proven contact is 'undecided', never 'clear' (a false clear); a proven contact still wins."""
    A = box((0, 0, 0), (1, 1, 1))
    far, tie, near = A + np.array([5.0, 0, 0]), A + np.array([3.0, 0, 0]), A + np.array([1.005, 0, 0])
    clr, und, hit = (A, A, far, far, 0.01), (A, A, tie, tie, 2.0), (A, A, near, near, 0.01)
    assert X.decide_pair(*und)[0] == X.UNDECIDED
    assert X.sample_verdict([und]) == dict(verdict="undecided", n_clear=0, n_under=0, n_undecided=1)
    assert X.sample_verdict([clr, und, clr]) == dict(verdict="undecided", n_clear=2, n_under=0, n_undecided=1)
    assert X.sample_verdict([und, hit, clr]) == dict(verdict="contact", n_clear=0, n_under=1, n_undecided=1)
    assert X.sample_verdict([])["verdict"] == "clear"                              # nothing to prove wrong
