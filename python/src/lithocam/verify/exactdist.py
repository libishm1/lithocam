# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Exact-reference verifier for convex distance and clearance checks (pure Python and numpy).

Question. For two convex shapes A and B, each the convex hull of a float64 vertex set, and a clearance c >= 0: is
dist(A, B) > c (CLEAR), is dist(A, B) < c (UNDER, c = 0: the hulls touch or overlap), or neither proven (UNDECIDED)?

Method. A float64 GJK only PROPOSES a certificate. The certificate is then checked in exact rational arithmetic
(fractions.Fraction of the float64 inputs). The proposer is not trusted: a wrong proposal fails the check and the pair
is UNDECIDED, it never becomes a wrong verdict.

CLEAR certificate: a direction v (any three rationals; floats are taken exactly). With
    gap = min over b in B of v.b  -  max over a in A of v.a
every a in A and b in B has |b - a| |v| >= v.(b - a) >= gap, so dist(A, B) >= gap / |v|. The check is
    gap > 0  and  gap^2 > c^2 |v|^2          (squared comparison, rational, no square root, no rounding).
The extremes are found exactly: a float64 dot product screens the vertices with a rigorous error bound (10 u sum |v_i||x_i|
per vertex, u = 2^-53), and only the vertices that can still be the extreme are evaluated in rationals.

UNDER certificate: witness points x = sum w_i a_i and y = sum u_j b_j with rational weights w, u >= 0 that sum to
exactly 1 (checked). Then x is in A, y is in B and dist(A, B) <= |x - y|. The check is |x - y|^2 < c^2 in rationals
(c = 0: |x - y|^2 = 0). Weights come from the GJK barycentrics, rounded to rationals and renormalised exactly. For an
overlap the weights are solved exactly (4 x 4 rational system) so that x = y.

Interval. LB = gap / |v| rounded DOWN and UB = |x - y| rounded UP to floats (integer square roots of rationals are
checked by squaring in rationals). lb <= dist <= ub is a theorem, not a measurement.

Cylinders are not polytopes. `cylinder_polytopes` returns an outer polygon prism (contains the cylinder) and an inner one
(inside it). CLEAR is proven on the outer vertex set, UNDER on the inner one, so both verdicts hold for the true cylinder.
The polygons carry an absolute margin of CYL_EPS m, far above the float64 rounding of a vertex (1e-16 m).

Axis boxes. `axis_clear_boxes` is the bulk form of the CLEAR certificate for v = a coordinate axis: the extremes of a
vertex set along an axis are its box faces, exact floats; one float subtraction has a relative error below 2^-53 and
the threshold carries a 2^-50 relative margin.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import List, Optional, Sequence, Tuple

import numpy as np

_U = 2.0 ** -53
INF = math.inf
CYL_EPS = 1e-9          # absolute margin of the cylinder polygons (m)
CYL_SEGMENTS = 1024     # polygon sides of a cylinder; the outer/inner gap is r (1/cos(pi/n) - 1), about 5e-6 r


# --------------------------------------------------------------------------------------------- exact helpers
def sqrt_down(q: Fraction) -> float:
    """Largest float s with s*s <= q (q a Fraction >= 0)."""
    q = Fraction(q)
    if q <= 0:
        return 0.0
    s = math.sqrt(float(q))
    while Fraction(s) ** 2 > q:
        s = math.nextafter(s, 0.0)
    while True:
        n = math.nextafter(s, INF)
        if Fraction(n) ** 2 <= q:
            s = n
        else:
            return s


def sqrt_up(q: Fraction) -> float:
    """Smallest float s with s*s >= q."""
    q = Fraction(q)
    s = sqrt_down(q)
    return s if Fraction(s) ** 2 >= q else math.nextafter(s, INF)


def _frac3(v) -> Tuple[Fraction, Fraction, Fraction]:
    return (Fraction(v[0]), Fraction(v[1]), Fraction(v[2]))


def _row(V: np.ndarray, i: int) -> Tuple[Fraction, Fraction, Fraction]:
    return (Fraction(float(V[i, 0])), Fraction(float(V[i, 1])), Fraction(float(V[i, 2])))


def extreme(V: np.ndarray, v: Sequence, largest: bool) -> Tuple[Fraction, int]:
    """Exact max (largest) or min of v.x over the rows of V (float64), v rational. Returns (value, row index)."""
    ve = _frac3(v)
    vf = np.array([float(x) for x in ve])
    d = V @ vf
    err = 10.0 * _U * (np.abs(V) @ np.abs(vf)) + 1e-290
    if largest:
        cand = np.nonzero(d + err >= np.max(d - err))[0]
    else:
        cand = np.nonzero(d - err <= np.min(d + err))[0]
    best, bi = None, -1
    for i in cand:
        x = _row(V, int(i))
        val = x[0] * ve[0] + x[1] * ve[1] + x[2] * ve[2]
        if best is None or (val > best if largest else val < best):
            best, bi = val, int(i)
    return best, bi


def clear_gap(A: np.ndarray, B: np.ndarray, v: Sequence) -> Tuple[Fraction, Fraction]:
    """(gap, |v|^2) exactly: gap = min_b v.b - max_a v.a."""
    ve = _frac3(v)
    v2 = ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2]
    hi, _ = extreme(A, ve, True)
    lo, _ = extreme(B, ve, False)
    return lo - hi, v2


def verify_clear(A: np.ndarray, B: np.ndarray, v: Sequence, c) -> bool:
    """True iff the certificate v proves dist(conv A, conv B) > c (c >= 0): gap > 0 and gap^2 > c^2 |v|^2, exactly."""
    gap, v2 = clear_gap(A, B, v)
    if v2 == 0 or gap <= 0:
        return False
    c = Fraction(c)
    return gap * gap > c * c * v2


def clear_lower_bound(A: np.ndarray, B: np.ndarray, v: Sequence) -> float:
    """dist(conv A, conv B) >= the returned float (rounded down); 0.0 when v does not separate."""
    gap, v2 = clear_gap(A, B, v)
    if v2 == 0 or gap <= 0:
        return 0.0
    return sqrt_down(gap * gap / v2)


def witness_dist2(A: np.ndarray, B: np.ndarray, wa: Sequence[Tuple[int, Fraction]],
                  wb: Sequence[Tuple[int, Fraction]]) -> Optional[Fraction]:
    """|x - y|^2 exactly for x = sum w_i A[i], y = sum u_j B[j]; None unless every weight is >= 0 and each set of
    weights sums to exactly 1 (so x is in conv A and y in conv B)."""
    for ws in (wa, wb):
        if not ws or any(Fraction(w) < 0 for _, w in ws) or sum((Fraction(w) for _, w in ws), Fraction(0)) != 1:
            return None
    x = [Fraction(0)] * 3
    y = [Fraction(0)] * 3
    for i, w in wa:
        r = _row(A, i)
        for k in range(3):
            x[k] += Fraction(w) * r[k]
    for j, w in wb:
        r = _row(B, j)
        for k in range(3):
            y[k] += Fraction(w) * r[k]
    return sum(((x[k] - y[k]) ** 2 for k in range(3)), Fraction(0))


def verify_under(A: np.ndarray, B: np.ndarray, wa, wb, c) -> bool:
    """True iff the witness weights prove dist(conv A, conv B) < c (c > 0) or = 0 (c = 0), exactly."""
    d2 = witness_dist2(A, B, wa, wb)
    if d2 is None:
        return False
    c = Fraction(c)
    return d2 == 0 if c == 0 else d2 < c * c


def witness_upper_bound(A: np.ndarray, B: np.ndarray, wa, wb) -> float:
    """dist(conv A, conv B) <= the returned float (rounded up); inf when the weights are not a convex combination."""
    d2 = witness_dist2(A, B, wa, wb)
    return INF if d2 is None else sqrt_up(d2)


def rationalise_weights(idx: Sequence[int], lam: Sequence[float]) -> List[Tuple[int, Fraction]]:
    """Float barycentrics to exact rationals that are >= 0 and sum to exactly 1 (negatives clipped, then the sum is
    divided out exactly). Indices that repeat are merged."""
    acc = {}
    for i, l in zip(idx, lam):
        l = float(l)
        if l > 0.0 and math.isfinite(l):
            acc[int(i)] = acc.get(int(i), Fraction(0)) + Fraction(l)
    tot = sum(acc.values(), Fraction(0))
    if tot == 0:
        return []
    return [(i, w / tot) for i, w in acc.items()]


def solve_overlap(PA: Sequence, PB: Sequence) -> Optional[List[Fraction]]:
    """Exact lambda >= 0 with sum lambda = 1 and sum lambda_k (PA_k - PB_k) = 0, for four point pairs (rational 3-vectors);
    None when the system is singular or a lambda is negative."""
    n = len(PA)
    if n != 4:
        return None
    rows = []
    for k in range(3):
        rows.append([Fraction(PA[j][k]) - Fraction(PB[j][k]) for j in range(4)] + [Fraction(0)])
    rows.append([Fraction(1)] * 4 + [Fraction(1)])
    for col in range(4):
        piv = next((r for r in range(col, 4) if rows[r][col] != 0), None)
        if piv is None:
            return None
        rows[col], rows[piv] = rows[piv], rows[col]
        p = rows[col][col]
        rows[col] = [x / p for x in rows[col]]
        for r in range(4):
            if r != col and rows[r][col] != 0:
                f = rows[r][col]
                rows[r] = [a - f * b for a, b in zip(rows[r], rows[col])]
    lam = [rows[r][4] for r in range(4)]
    return lam if all(x >= 0 for x in lam) else None


_DIRS = np.array([d for d in itertools.product((-1.0, 0.0, 1.0), repeat=3) if any(d)])
_COMBOS = np.array(list(itertools.combinations(range(len(_DIRS)), 4)))


def overlap_witness(Ai: np.ndarray, Bi: np.ndarray):
    """Exact proof that conv Ai and conv Bi overlap (x = y), for the case where the origin lies deep inside the Minkowski
    difference. Takes the support points of A - B in 26 fixed directions, picks the tetrahedron whose float barycentrics
    of the origin are most interior, and solves it in rationals. Returns (weights over A, weights over B) or None."""
    pts, pa, pb = [], [], []
    for d in _DIRS:
        ia, ib = int(np.argmax(Ai @ d)), int(np.argmax(Bi @ -d))
        pa.append(ia)
        pb.append(ib)
        pts.append(Ai[ia] - Bi[ib])
    P = np.array(pts)
    M = np.concatenate([P[_COMBOS].transpose(0, 2, 1), np.ones((len(_COMBOS), 1, 4))], axis=1)     # (n, 4, 4)
    det = np.linalg.det(M)
    ok = np.abs(det) > 1e-14
    if not ok.any():
        return None
    rhs = np.array([0.0, 0.0, 0.0, 1.0])
    lam = np.full((len(_COMBOS), 4), -1.0)
    lam[ok] = np.linalg.solve(M[ok], np.broadcast_to(rhs[:, None], (ok.sum(), 4, 1)))[..., 0]
    score = lam.min(axis=1)
    for j in np.argsort(-score)[:3]:
        if score[j] <= 0:
            break
        idx = _COMBOS[j]
        PA = [_row(Ai, pa[i]) for i in idx]
        PB = [_row(Bi, pb[i]) for i in idx]
        sol = solve_overlap(PA, PB)
        if sol is not None:
            return _merge([(pa[i], s) for i, s in zip(idx, sol)]), _merge([(pb[i], s) for i, s in zip(idx, sol)])
    return None

# ----------------------------------------------------------------------------------------------- GJK proposer
@dataclass
class Proposal:
    """What the float64 GJK proposes. Nothing here is trusted."""
    v: np.ndarray                 # closest point of A - B (a* - b*); the CLEAR direction is -v
    simplex: List[Tuple[int, int]]  # (index in A, index in B) of the Minkowski vertices
    lam: np.ndarray               # float barycentrics of the closest point over the simplex
    overlap: bool                 # origin inside a tetrahedron of the Minkowski difference
    iterations: int = 0


def _closest_with_new(P: List[np.ndarray]):
    """Closest point to the origin of conv(P) among the faces that contain the last point (Johnson). Returns
    (point, lam over P, overlap flag)."""
    k = len(P)
    last = k - 1
    if k == 4:
        W = np.array(P).T
        M = np.vstack([W, np.ones(4)])
        try:
            lam = np.linalg.solve(M, np.array([0.0, 0.0, 0.0, 1.0]))
            if np.all(np.isfinite(lam)) and lam.min() >= -1e-13:
                return np.zeros(3), np.clip(lam, 0.0, None), True
        except np.linalg.LinAlgError:
            pass
    best = None
    others = list(range(last))
    for mask in range(1 << last):
        idx = [others[i] for i in range(last) if mask >> i & 1] + [last]
        Q = np.array([P[i] for i in idx])
        m = len(idx)
        if m == 4:
            continue            # a full tetrahedron was tested for overlap above
        if m == 1:
            lam = np.array([1.0])
        else:
            G = Q @ Q.T
            Mx = np.zeros((m + 1, m + 1))
            Mx[:m, :m] = G
            Mx[:m, m] = 1.0
            Mx[m, :m] = 1.0
            rhs = np.zeros(m + 1)
            rhs[m] = 1.0
            try:
                sol = np.linalg.solve(Mx, rhs)
            except np.linalg.LinAlgError:
                continue
            lam = sol[:m]
            if not np.all(np.isfinite(lam)) or lam.min() < -1e-13:
                continue
            lam = np.clip(lam, 0.0, None)
            lam = lam / lam.sum()
        pt = lam @ Q
        n2 = float(pt @ pt)
        if best is None or n2 < best[0]:
            full = np.zeros(k)
            for i, ii in enumerate(idx):
                full[ii] = lam[i]
            best = (n2, pt, full)
    if best is None:
        return None
    return best[1], best[2], False


def gjk(A: np.ndarray, B: np.ndarray, maxit: int = 120, tol: float = 1e-14) -> Proposal:
    """Float64 GJK distance proposal between conv A and conv B (rows of float64 vertices)."""
    d0 = B.mean(0) - A.mean(0)
    if not np.linalg.norm(d0) > 1e-12:
        d0 = np.array([1.0, 0.0, 0.0])
    ia, ib = int(np.argmax(A @ d0)), int(np.argmax(B @ -d0))
    S = [(ia, ib)]
    P = [A[ia] - B[ib]]
    lam = np.array([1.0])
    v = P[0].copy()
    it = 0
    for it in range(1, maxit + 1):
        nv = float(np.linalg.norm(v))
        if nv < 1e-300:
            return Proposal(v, S, lam, True, it)
        u = v / nv
        ia, ib = int(np.argmax(A @ -u)), int(np.argmax(B @ u))
        w = A[ia] - B[ib]
        lb = float(u @ w)
        if nv - lb <= tol * (1.0 + nv) or (ia, ib) in S:
            break
        res = _closest_with_new(P + [w])
        if res is None:
            break
        vn, lamn, ov = res
        S2, P2 = S + [(ia, ib)], P + [w]
        if ov:
            return Proposal(vn, S2, lamn, True, it)
        if float(np.linalg.norm(vn)) >= nv * (1.0 - 1e-16):
            break
        keep = [i for i in range(len(S2)) if lamn[i] > 0.0]
        S = [S2[i] for i in keep]
        P = [P2[i] for i in keep]
        lam = lamn[keep]
        v = vn
    return Proposal(v, S, lam, False, it)


# ------------------------------------------------------------------------------------------ pair certificates
@dataclass
class PairBound:
    """Certified bracket lb <= dist <= ub (floats rounded outward); ub = inf when no witness was verified."""
    lb: float
    ub: float
    overlap_proven: bool = False
    iterations: int = 0


def _witness_ub(prop: Proposal, Ai: np.ndarray, Bi: np.ndarray) -> Tuple[float, bool]:
    """Verified upper bound from a proposal on (Ai, Bi); True when it is an exact overlap (x = y)."""
    if prop.overlap and len(prop.simplex) == 4:
        PA = [_row(Ai, a) for a, _ in prop.simplex]
        PB = [_row(Bi, b) for _, b in prop.simplex]
        lam = solve_overlap(PA, PB)
        if lam is not None:
            wa = [(a, l) for (a, _), l in zip(prop.simplex, lam)]
            wb = [(b, l) for (_, b), l in zip(prop.simplex, lam)]
            wa = _merge(wa)
            wb = _merge(wb)
            ub = witness_upper_bound(Ai, Bi, wa, wb)
            return ub, ub == 0.0
    wa = rationalise_weights([a for a, _ in prop.simplex], prop.lam)
    wb = rationalise_weights([b for _, b in prop.simplex], prop.lam)
    # the weights of A and B come from the same barycentrics, merged by index, renormalised separately (each sums to 1)
    ub = witness_upper_bound(Ai, Bi, wa, wb)
    if ub < 1e-9:                       # origin on a face of the simplex: look for an interior tetrahedron instead
        ov = overlap_witness(Ai, Bi)
        if ov is not None and witness_upper_bound(Ai, Bi, ov[0], ov[1]) == 0.0:     # re-verified, not trusted
            return 0.0, True
    return ub, False


def _merge(ws):
    acc = {}
    for i, w in ws:
        acc[i] = acc.get(i, Fraction(0)) + Fraction(w)
    return list(acc.items())


def bound_pair(Ao: np.ndarray, Ai: np.ndarray, Bo: np.ndarray, Bi: np.ndarray, want_ub: bool = True) -> PairBound:
    """Certified bracket of dist between two convex shapes. (Ao, Bo) are vertex sets that contain the shapes (CLEAR proofs
    run on them), (Ai, Bi) sets inside the shapes (witnesses run on them). For a polytope pass the same array twice."""
    po = gjk(Ao, Bo)
    lb = 0.0 if po.overlap else clear_lower_bound(Ao, Bo, -po.v)
    ub, ov, it = INF, False, po.iterations
    if want_ub:
        if Ai is Ao and Bi is Bo:
            pi = po
        else:
            pi = gjk(Ai, Bi)
            it += pi.iterations
        ub, ov = _witness_ub(pi, Ai, Bi)
    return PairBound(lb, ub, ov, it)


CLEAR, UNDER, UNDECIDED = "clear", "under", "undecided"


def decide_pair(Ao, Ai, Bo, Bi, c: float) -> Tuple[str, PairBound]:
    """CLEAR when a verified certificate proves dist > c, UNDER when a verified witness proves dist < c (c = 0: touch or
    overlap), else UNDECIDED."""
    po = gjk(Ao, Bo)
    lb = 0.0 if po.overlap else clear_lower_bound(Ao, Bo, -po.v)
    if lb > c:
        return CLEAR, PairBound(lb, INF, False, po.iterations)
    pi = po if (Ai is Ao and Bi is Bo) else gjk(Ai, Bi)
    ub, ov = _witness_ub(pi, Ai, Bi)
    pb = PairBound(lb, ub, ov, po.iterations + (0 if pi is po else pi.iterations))
    under = (ub == 0.0) if c == 0 else (ub < c)
    return (UNDER if under else UNDECIDED), pb


# -------------------------------------------------------------------------------------------- axis boxes (bulk)
def axis_clear_boxes(loA: np.ndarray, hiA: np.ndarray, loB: np.ndarray, hiB: np.ndarray, c) -> np.ndarray:
    """Boolean array: True where the boxes (rows broadcast, last axis 3) are proven more than c apart along some
    coordinate axis. Equal to the exact CLEAR certificate with v = an axis (see the module doc)."""
    gap = np.maximum(loB - hiA, loA - hiB).max(axis=-1)
    return gap > np.asarray(c, dtype=np.float64) * (1.0 + 2.0 ** -50)


def box_lower_bound(loA, hiA, loB, hiB) -> np.ndarray:
    """Euclidean distance of boxes, scaled by (1 - 1e-9) so float error cannot make it exceed the exact value."""
    g = np.maximum(np.maximum(loB - hiA, loA - hiB), 0.0)
    return np.sqrt((g * g).sum(axis=-1)) * (1.0 - 1e-9)


# ------------------------------------------------------------------------------------------------- shapes
class Convex:
    """A convex shape for the verifier: `outer` contains it, `inner` lies inside it (the same array for a polytope)."""
    __slots__ = ("outer", "inner", "lo", "hi")

    def __init__(self, outer: np.ndarray, inner: Optional[np.ndarray] = None):
        self.outer = np.ascontiguousarray(outer, dtype=np.float64).reshape(-1, 3)
        self.inner = self.outer if inner is None else np.ascontiguousarray(inner, dtype=np.float64).reshape(-1, 3)
        self.lo = self.outer.min(0)
        self.hi = self.outer.max(0)


def cylinder_polytopes(radius: float, half_length: float, T: Optional[np.ndarray] = None,
                       n: int = CYL_SEGMENTS) -> Tuple[np.ndarray, np.ndarray]:
    """(outer, inner) float64 vertex sets of a cylinder (axis z, centred) moved by the 4x4 float64 pose T. The outer
    prism has apothem >= radius + CYL_EPS and half length + CYL_EPS; the inner one has circumradius radius - CYL_EPS
    and half length - CYL_EPS."""
    k = np.arange(n) * (2.0 * math.pi / n)
    ro = (radius + CYL_EPS) / math.cos(math.pi / n) * (1.0 + 1e-12)
    ri = radius - CYL_EPS
    ho, hi_ = half_length + CYL_EPS, half_length - CYL_EPS

    def ring(r, h):
        return np.concatenate([np.stack([r * np.cos(k), r * np.sin(k), np.full(n, h)], 1),
                               np.stack([r * np.cos(k), r * np.sin(k), np.full(n, -h)], 1)])
    out, inn = ring(ro, ho), ring(ri, hi_)
    # outer polygon: vertices at angles k, apothem ro cos(pi/n) >= radius + CYL_EPS
    if T is not None:
        T = np.asarray(T, dtype=np.float64)
        out, inn = out @ T[:3, :3].T + T[:3, 3], inn @ T[:3, :3].T + T[:3, 3]
    return out, inn


def sample_verdict(pairs, stop_on_under: bool = True) -> dict:
    """Verdict over an iterable of (Ao, Ai, Bo, Bi, c) in the order given. 'contact' as soon as one pair is UNDER
    (when stop_on_under), 'clear' when every pair is CLEAR, 'undecided' when no pair is UNDER and some is undecided."""
    n_clear = n_under = n_und = 0
    for Ao, Ai, Bo, Bi, c in pairs:
        s, _ = decide_pair(Ao, Ai, Bo, Bi, c)
        if s == CLEAR:
            n_clear += 1
        elif s == UNDER:
            n_under += 1
            if stop_on_under:
                break
        else:
            n_und += 1
    verdict = "contact" if n_under else ("undecided" if n_und else "clear")
    return dict(verdict=verdict, n_clear=n_clear, n_under=n_under, n_undecided=n_und)
