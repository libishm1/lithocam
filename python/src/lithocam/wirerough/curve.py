# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Smooth planar wire curve around an outer contour (numpy only).

    wc = fit_wire_curve(contour, allowance=4.0, kerf=7.2, min_radius=10.0)
    wc.ok, wc.reasons                 False with the reasons when a hard constraint is not met (the cut is refused)
    wc.pieces                         B-splines (degree 3, knots, control points) and polylines, view plane mm
    wc.least_distance                 certified least distance from the kerf edge to the part (>= allowance)
    wc.area_between                   area between the curve's kerf edge and the allowance offset (stone left, mm2)
    wc.bridged                        pockets the curve bridges, with area and depth

The curve is the path of the WIRE AXIS. Its kerf edge (the stone surface the cut leaves) lies kerf / 2 inside it.
Hard constraints, all caller data:
* clearance: every point of the curve keeps at least allowance + kerf / 2 from the projected part, so the stone
  left after the cut is at least `allowance` thick in this view; the curve stays outside the filled outline (it never
  enters a hole of the projection);
* smoothness: the curve's radius of curvature is at least `min_radius` (concave and convex) at every point of a
  dense sample (4 x the clearance samples): a SAMPLED check, not a bound between the samples;
* fixtures (for example the turntable): the wire keeps at least `fixture_clearance` (caller data) from every
  fixture; a curve that comes that close to a fixture ends there (an open curve). There is no run-on into a fixture.

Method (own formulation; the objective follows Zhang et al. 2025, arXiv 2509.00840: a smooth enclosing curve close to
the outer contour, collision free as a hard constraint):
1. Target region. On the contour raster, the filled part is grown by the clearance and then CLOSED by a disc of
   min_radius (grow by min_radius, shrink by min_radius): concave pockets narrower than the wire can follow are
   bridged. Fixtures, grown by fixture_clearance + kerf / 2, join the region (no wire line may pass through or near
   them) and enclosed gaps are filled. Every bridged area is reported as a pocket. Convex tips sharper than
   1.25 x min_radius bulge outward (the region is made a union of discs of that radius).
2. Fit. A cubic B-spline (control points every max(2 * resolution, 2 * sqrt(min_radius * resolution)) mm along the
   target) is fitted by least squares to the target boundary with a second-difference fairing term. The ends of an
   open curve are trimmed back to where the exact fixture distance is at least the fixture clearance plus one pixel.
3. Correction loop. The EXACT distance of the curve to the projected part (contour.Contour.distance) is measured at
   dense samples. Where the curve hugs the offset (no bridging), target points move so the curve sits at the
   clearance; anywhere the clearance is violated they move outward. Where the radius of curvature is below
   min_radius the fairing weight of the control points there is raised, and those targets may only move outward.
   The loop ends when every sample meets both constraints and the hugging part is within 0.1 resolution of the
   clearance, or after `max_iter` rounds.
4. Verification. The curve is sampled at uniform parameter steps dt, refined until the chords are at most
   `check_step` (default resolution / 2); c is the longest chord ACTUALLY produced (if the refinement stops early,
   the longer chord is used). With d0 the least sampled distance and M an upper bound of |C''(t)| over the whole
   curve (the largest second-derivative control point: C'' of a cubic is a degree-1 B-spline), every point between
   two samples keeps at least sqrt(d0^2 - c^2 / 4) - M dt^2 / 8 from the part (the chord between two points at
   distance >= d0 from a convex obstacle piece, less the largest deviation of the curve from its chord). That
   certified bound minus kerf / 2 is `least_distance`; it must be >= allowance. The same bound against the fixtures
   must be >= fixture_clearance + kerf / 2. The radius of curvature is checked at four times the sample density
   (sampled, not bounded between the samples); the fit loop accepts at 1.01 x min_radius on the same samples, so
   the final check (>= min_radius) never refuses a curve the loop accepted. The kept region must hold the whole filled outline. Any failure refuses the
   curve with its reason.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from . import _grid as G
from .bspline import BSpline2, basis, closed_knots, open_knots
from .contour import Contour

SAG_PIXELS = 0.01        # bound of the curve's deviation from its sample chords, pixels (numerical)
END_WEIGHT = 1e4         # least-squares weight of the two end targets of an open curve (numerical)
MU_MAX = 64.0            # cap of the local fairing weight: more only straightens and moves the turn elsewhere
TARGET_MARGIN = 1.25     # target region radius / caller's minimum radius (method constant, stated in the docs)
_DEBUG = bool(__import__("os").environ.get("LITHOCAM_WIRE_DEBUG"))


@dataclass
class CurvePiece:
    spline: BSpline2
    polyline: np.ndarray                 # (k, 2) samples, mm, spacing <= check_step
    least_centre_distance: float         # least sampled distance of the wire axis to the part, mm
    min_radius: float                    # least radius of curvature at the samples, mm
    length: float
    max_chord: float = 0.0               # longest chord between consecutive samples, mm
    sag: float = 0.0                     # bound of the curve's deviation from those chords, mm
    least_fixture_distance: float = float("inf")   # least sampled distance of the wire axis to a fixture, mm

    @property
    def closed(self) -> bool:
        return self.spline.closed


@dataclass
class WireCurve:
    ok: bool
    reasons: List[str]
    pieces: List[CurvePiece]
    allowance: float
    kerf: float
    min_radius_required: float
    check_step: float
    least_distance: float                # certified, kerf edge to part (mm)
    least_distance_sampled: float        # sampled, kerf edge to part (mm)
    min_radius: float                    # achieved (mm)
    area_curve: float                    # area inside the wire axis curve, fixtures excluded (mm2)
    area_offset: float                   # area of the part grown by the clearance, fixtures excluded (mm2)
    area_between: float                  # stone left by this cut in projection between kerf edge and allowance (mm2)
    bridged: List[dict]
    kept: Optional[np.ndarray] = field(default=None, repr=False)   # raster: pixel centres kept (inside the axis)
    iterations: int = 0

    def as_dict(self, frame=None, depth: float = 0.0, polyline: bool = True) -> dict:
        d = {"ok": self.ok, "reasons": list(self.reasons), "allowance_mm": self.allowance, "kerf_mm": self.kerf,
             "min_radius_required_mm": self.min_radius_required, "check_step_mm": self.check_step,
             "least_distance_mm": _r(self.least_distance), "least_distance_sampled_mm": _r(self.least_distance_sampled),
             "min_radius_mm": _r(self.min_radius), "area_inside_curve_mm2": _r(self.area_curve),
             "area_offset_contour_mm2": _r(self.area_offset), "area_between_mm2": _r(self.area_between),
             "bridged_pockets": self.bridged, "iterations": self.iterations, "pieces": [],
             "least_fixture_distance_mm": _r(getattr(self, "least_fixture_distance", None)),
             "fixture_clearance_mm": getattr(self, "fixture_clearance", None)}
        for pc in self.pieces:
            e = {"closed": pc.closed, "length_mm": _r(pc.length), "min_radius_mm": _r(pc.min_radius),
                 "max_chord_mm": _r(pc.max_chord), "sag_bound_mm": _r(pc.sag, 6),
                 "least_axis_distance_mm": _r(pc.least_centre_distance), "bspline": pc.spline.as_dict(frame, depth)}
            if polyline:
                e["polyline_uv"] = [[round(float(x), 4), round(float(y), 4)] for x, y in pc.polyline]
            d["pieces"].append(e)
        return d


def _r(x, n=4):
    return None if x is None or not math.isfinite(x) else round(float(x), n)


# ---------------------------------------------------------------- target region
def _target_region(con: Contour, clear: float, R: float):
    """(K kept mask, added-by-closing mask, added-by-fill mask, tight field D - c_t, fixture distance field)."""
    h = con.grid.h
    ct = clear + 0.5 * h                         # level on the distance to filled pixel CENTRES
    D = con.dist_field(clear + R + 6 * h)
    grown = D <= ct
    A = D <= ct + R
    if con.fixture.any():
        DF = G.edt(con.fixture, h, R + 6 * h)
        A |= DF <= R
    else:
        DF = np.full(D.shape, np.inf)
    DE = G.edt(~A, h, R + 6 * h)

    # an arc of radius R leaves a straight outline by 1.5 pixels within sqrt(3 R h) of the point where it touches
    joint = math.sqrt(3.0 * R * h) + h

    def real(region, base):
        # raster rounding adds single pixels along a straight outline: keep additions only where they reach more
        # than 1.5 pixels beyond the grown part, plus their tails back to the outline (within `joint`)
        add = region & ~base
        deep = add & (D > ct + 1.5 * h) & (DF > 1.5 * h)
        return base | (add & _dilate(deep, h, joint)) if deep.any() else base

    S = real(DE >= R + 0.5 * h, grown)
    K0 = S | con.fixture
    K, filled_add = G.fill_holes(K0)
    closing_add = S & ~grown & ~con.fixture
    # convex parts: the region must be a union of discs of radius R (convex radius >= R) and still contain K
    ignore = DF <= 2 * h
    Kc = _cover_by_discs(K, ignore, h, R)
    Kc = real(_closing(Kc | con.fixture, h, R) | K, K)
    Kc, more = G.fill_holes(Kc)
    return Kc, closing_add, (filled_add | more) & ~con.fixture, D - ct, DF, grown


def _erode(M, h, R):
    """Erosion by a disc of radius R; beyond the raster border counts as outside (padded)."""
    p = int(math.ceil(R / h)) + 3
    out = G.edt(~np.pad(M, p), h, R + 3 * h) >= R + 0.5 * h
    return out[p:-p, p:-p]


def _dilate(M, h, R):
    return G.edt(M, h, R + 3 * h) <= R + 0.5 * h


def raster_pad(clear: float, min_radius: float, resolution: float) -> float:
    """Margin (mm) the contour raster needs around the part so the target region (grown by the clearance, closed
    and rounded with TARGET_MARGIN x min_radius) never reaches the raster border."""
    return clear + 2.5 * TARGET_MARGIN * min_radius + 8.0 * resolution


def _closing(M, h, R):
    return _erode(_dilate(M, h, R), h, R)


def _cover_by_discs(S, ignore, h, R):
    """A superset of S (outside `ignore`) that is a union of discs of radius R, so its convex parts bend no tighter
    than R. Disc centres are collected in stages t = 0, dt, 2 dt, ...: the centres of the R-discs that fit in S
    grown by t (erode(dilate(S, t), R)), kept only within R of the pixels of S still uncovered. A convex tip
    sharper than R thus bulges outward by the least stage that covers it, and the rest of the outline stays where it
    is. Stage t = R covers every pixel (erode(dilate(S, R), R) contains S), so the loop ends."""
    DS = G.edt(S, h, 2 * R + 4 * h)
    Z = _erode(S, h, R)
    cov = _dilate(Z, h, R) if Z.any() else np.zeros_like(S)
    # a pixel within 1.5 pixels of the cover counts as covered (raster rounding, not a convex tip)
    miss = S & ~_dilate(cov, h, 1.5 * h) & ~ignore
    dt = max(2.0 * h, R / 8.0)
    t = 0.0
    while miss.any() and t < R + dt:
        t += dt
        E = _erode(DS <= t + 0.5 * h, h, R)
        near = G.edt(miss, h, R + 3 * h) <= R + h
        Z |= E & near
        cov = _dilate(Z, h, R)
        miss = S & ~_dilate(cov, h, 1.5 * h) & ~ignore
    return cov | S


def _pockets(con: Contour, closing_add, filled_add, D, clear, min_area):
    h = con.grid.h
    mask = closing_add | filled_add
    out = []
    if not mask.any():
        return out
    lab, n = G.label4(mask)
    uc, vc = con.grid.centres_u(), con.grid.centres_v()
    for k in range(n):
        I, J = np.nonzero(lab == k)
        area = len(I) * h * h
        if area < min_area:
            continue
        enclosed = int(filled_add[I, J].sum())
        out.append({"kind": "enclosed (the wire cannot enter)" if enclosed * 2 > len(I)
                    else "pocket narrower than the minimum radius",
                    "area_mm2": round(area, 2),
                    "centroid_uv_mm": [round(float(uc[I].mean()), 3), round(float(vc[J].mean()), 3)],
                    "depth_mm": round(float(D[I, J].max() + 0.5 * h), 3),
                    "bbox_uv_mm": [round(float(uc[I].min()), 3), round(float(vc[J].min()), 3),
                                   round(float(uc[I].max()), 3), round(float(vc[J].max()), 3)]})
    out.sort(key=lambda e: -e["area_mm2"])
    return out


def _resample(P: np.ndarray, step: float, closed: bool) -> np.ndarray:
    Q = np.vstack([P, P[:1]]) if closed else P
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    L = s[-1]
    n = max(int(math.ceil(L / step)), 8)
    t = np.linspace(0.0, L, n, endpoint=not closed)
    return np.stack([np.interp(t, s, Q[:, 0]), np.interp(t, s, Q[:, 1])], axis=1)


def _pieces_of_loop(L: np.ndarray, near_fix: np.ndarray, h: float):
    """Split a loop at its fixture-adjacent points: [(points, closed)]."""
    if not near_fix.any():
        return [(L, True)]
    n = len(L)
    k = int(np.argmax(near_fix))                 # rotate to start on a fixture point
    L, near = np.roll(L, -k, axis=0), np.roll(near_fix, -k)
    runs = []
    i = 0
    while i < n:
        if near[i]:
            i += 1
            continue
        j = i
        while j < n and not near[j]:
            j += 1
        runs.append((max(i - 1, 0), min(j, n - 1)))          # include one fixture point at each end
        i = j
    out = []
    for a, b in runs:
        P = L[a:b + 1]
        if len(P) >= 2 and np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)) >= 4 * h:
            out.append((P, False))
    return out


# ---------------------------------------------------------------- fitting
class _Fitter:
    def __init__(self, target: np.ndarray, closed: bool, spacing_ctrl: float, step: float, h: float):
        self.closed = closed
        self.q0 = target.copy()
        Q = np.vstack([target, target[:1]]) if closed else target
        seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
        s = np.r_[0.0, np.cumsum(seg)]
        self.L = float(s[-1])
        p = 3
        if closed:
            m = max(8, int(math.ceil(self.L / spacing_ctrl)))
            self.m = m
            self.U = closed_knots(m, p)
            self.tq = p + m * s[:len(target)] / self.L
        else:
            m = max(4, int(math.ceil(self.L / spacing_ctrl)) + 3)
            self.m = m
            self.U = open_knots(m, p)
            self.tq = s / self.L
        self.step = step
        self.h = h
        self.mu = np.ones(self.m)
        span, N = basis(self.U, p, self.tq)
        self.cols = self._cols(span)
        self.N = N
        self.w = np.ones(len(target))
        if not closed:
            self.w[0] = self.w[-1] = END_WEIGHT

    def _cols(self, span):
        c = span[:, None] - 3 + np.arange(4)[None, :]
        return c % self.m if self.closed else c

    def spline(self, P: np.ndarray) -> BSpline2:
        if self.closed:
            return BSpline2(3, self.U, np.vstack([P, P[:3]]), True)
        return BSpline2(3, self.U, P, False)

    def solve(self, q: np.ndarray, lam: float) -> np.ndarray:
        m = self.m
        A = np.zeros((m, m))
        b = np.zeros((m, 2))
        wN = self.N * self.w[:, None]
        for r in range(4):
            np.add.at(b, self.cols[:, r], wN[:, r:r + 1] * q)
            for s in range(4):
                np.add.at(A, (self.cols[:, r], self.cols[:, s]), wN[:, r] * self.N[:, s])
        # second-difference fairing, weighted per control point
        if self.closed:
            j = np.arange(m)
            rows = [((j - 1) % m, 1.0), (j, -2.0), ((j + 1) % m, 1.0)]
            wj = self.mu
        else:
            j = np.arange(1, m - 1)
            rows = [(j - 1, 1.0), (j, -2.0), (j + 1, 1.0)]
            wj = self.mu[1:-1]
        scale = lam * len(q) / m
        for ia, ca in rows:
            for ib, cb in rows:
                np.add.at(A, (ia, ib), scale * wj * ca * cb)
        return G.solve_spd_banded(A, b, 3, cyclic=self.closed)

    def samples(self, P: np.ndarray):
        sp = self.spline(P)
        t, X, self.max_chord, self.dt = sample_spline(sp, self.L, self.step, self.h)
        return sp, t, X


def sample_spline(sp: BSpline2, length: float, step: float, h: float):
    """Dense uniform parameters with chord spacing <= step and a parameter step dt small enough that the sag bound
    M dt^2 / 8 stays within SAG_PIXELS pixel: (t, points, longest chord produced, dt). A closed curve drops the
    repeated last point."""
    a, b = sp.domain
    n = max(int(math.ceil(1.3 * length / step)), 16)
    M = sp.second_derivative_bound()
    if M > 0:
        n = max(n, int(math.ceil((b - a) / math.sqrt(8.0 * SAG_PIXELS * h / M))))
    for _ in range(6):
        t = np.linspace(a, b, n + 1)
        X = sp.evaluate(t)
        mx = float(np.max(np.linalg.norm(np.diff(X, axis=0), axis=1)))
        if mx <= step:
            break
        n = int(math.ceil(n * mx / step * 1.1))
    dt = float(t[1] - t[0])
    if sp.closed:
        t, X = t[:-1], X[:-1]
    return t, X, mx, dt


def radius_params(sp: BSpline2, n_samples: int) -> np.ndarray:
    """The parameters of the radius check: 4 x the sample count, uniform over the whole domain. The fit loop and
    the final check use the same set, so a curve the loop accepts (radius >= 1.01 min_radius there) passes."""
    a, b = sp.domain
    return np.linspace(a, b, 4 * n_samples + 1)


def fit_wire_curve(con: Contour, allowance: float, kerf: float, min_radius: float,
                   fixture_clearance: Optional[float] = None, check_step: Optional[float] = None, max_iter: int = 40,
                   min_pocket_area: Optional[float] = None) -> WireCurve:
    """Fit the wire axis curve for one view (see the module text). allowance, kerf, min_radius and (when the contour
    holds fixtures) fixture_clearance are caller data (mm), with no default. check_step: the sampling step of the
    verification (a numerical value; default resolution / 2, which the certificate accounts for)."""
    h = con.grid.h
    for name, v in (("allowance", allowance), ("kerf", kerf), ("min_radius", min_radius)):
        if not (isinstance(v, (int, float, np.floating, np.integer)) and math.isfinite(float(v))):
            raise ValueError("{} must be a finite number".format(name))
    if allowance < 0 or kerf < 0 or min_radius <= 0:
        raise ValueError("allowance and kerf must be >= 0 and min_radius > 0")
    if con.has_fixtures:
        if fixture_clearance is None or not math.isfinite(float(fixture_clearance)) or fixture_clearance < 0:
            raise ValueError("fixtures are given: fixture_clearance (mm, >= 0) is required")
    clear = allowance + 0.5 * kerf
    fz = (float(fixture_clearance) + 0.5 * kerf) if con.has_fixtures else 0.0
    con0 = con
    if con.has_fixtures:
        # the zone no wire axis may enter: the fixture grown by fixture_clearance + kerf / 2 (pixel centres within
        # fz of a fixture pixel centre, plus half a pixel); the exact check after the fit decides
        from dataclasses import replace
        DF0 = G.edt(con.fixture, h, fz + 2.5 * TARGET_MARGIN * min_radius + 10 * h)
        con = replace(con, fixture=DF0 <= fz + 0.5 * h)
        con_bar = replace(con0, fixture=DF0 <= fz + 3.5 * h)
    else:
        con_bar = con
    if h > 0.5 * clear:
        raise ValueError("resolution {:g} mm is coarser than half the clearance allowance + kerf / 2 = {:g} mm"
                         .format(h, clear))
    step = 0.5 * h if check_step is None else float(check_step)
    # slack over the clearance: covers the certified bound's chord and sag terms (step^2 / 8 (1 / clear + 1 / R))
    slack = _slack(h, step, clear, min_radius)
    # the target region is built with a radius TARGET_MARGIN x min_radius, so the spline's small position error
    # (curvature error about 8 error / spacing^2) stays inside the caller's bound
    Rt = TARGET_MARGIN * min_radius
    K, closing_add, filled_add, Dt, DF, grown = _target_region(con, clear, Rt)
    edge = np.zeros(K.shape, dtype=bool)
    edge[[0, -1], :] = True
    edge[:, [0, -1]] = True
    if (K & ~con.fixture & edge & (DF > Rt + 3 * h)).any():          # next to a fixture: closing onto it
        raise ValueError("the contour raster is too small for this minimum radius: the target region reaches its "
                         "border; build the contour with pad_mm >= raster_pad(...) = {:.1f} mm".format(
                             raster_pad(clear, min_radius, h)))
    pockets = _pockets(con, closing_add, filled_add, Dt, clear, (4 * h * h) if min_pocket_area is None
                       else min_pocket_area)
    # target loops: zero level of a field that is the smooth offset distance where the region is the offset, and a
    # signed raster distance where it was bridged or filled; blurred by one pixel so the raster steps do not become
    # curvature
    added = K & ~grown
    sK = G.signed_field(K, h, 6 * h)
    phi = np.where(added, np.minimum(sK, -1e-6), np.where(K, np.minimum(Dt, -1e-6), np.maximum(Dt, 1e-6)))
    phi = np.clip(phi, -6 * h, 6 * h)
    sm = G.blur(phi, 1.0)
    keep_sign = np.sign(sm) == np.sign(phi)
    phi = np.where(keep_sign | (np.abs(phi) > 2 * h), sm, phi)
    phi = np.where(K, np.minimum(phi, -1e-9), np.maximum(phi, 1e-9))
    loops = [L for L in G.iso_loops(phi, con.grid) if G.polygon_area(L) > 0]
    DA = G.edt(added & ~con.fixture, h, Rt + 3 * h)
    reasons: List[str] = []
    pieces: List[CurvePiece] = []
    iters = 0
    spacing_ctrl = max(2.0 * h, 2.0 * math.sqrt(min_radius * h))
    for L in loops:
        L = _resample(L, 0.5 * h, True)
        # a loop point next to a fixture, or on the raster border (where the region runs off the raster, which only a
        # fixture can do), is not cut
        g = con.grid
        f = (L - g.origin) / h
        on_border = np.any((f < 1.5) | (f > np.array(g.shape) - 1.5), axis=1)
        near_fix = (g.lookup(DF, L, 0.0) <= 2.5 * h) | on_border
        for P0, closed in _pieces_of_loop(L, near_fix, h):
            tgt = _resample(P0, 0.5 * h, closed)
            if not closed and fz > 0:
                okf = con0.fixture_distance(tgt) >= fz + h
                if not okf.any():
                    continue
                i0, i1 = int(np.argmax(okf)), len(okf) - int(np.argmax(okf[::-1]))
                tgt = tgt[i0:i1]
                if len(tgt) < 4:
                    continue
            pc, it, why = _fit_piece(con, tgt, closed, clear, min_radius, spacing_ctrl, step, slack, max_iter,
                                     Dt, DF, DA)
            iters = max(iters, it)
            reasons += why
            if pc is not None:
                pieces.append(pc)
    if not pieces:
        reasons.append("no curve: the outline gave no loop")
    # verification over all pieces
    least_c, least_s, rmin, least_f = math.inf, math.inf, math.inf, math.inf
    for pc in pieces:
        if fz > 0:
            pc.least_fixture_distance = float(con0.fixture_distance(pc.polyline).min())
        d0 = pc.least_centre_distance
        cert = math.sqrt(max(d0 * d0 - pc.max_chord ** 2 / 4.0, 0.0)) - pc.sag
        least_c = min(least_c, cert)
        least_s = min(least_s, d0)
        rmin = min(rmin, pc.min_radius)
        df = pc.least_fixture_distance
        if math.isfinite(df):
            least_f = min(least_f, math.sqrt(max(df * df - pc.max_chord ** 2 / 4.0, 0.0)) - pc.sag)
    least = least_c - 0.5 * kerf
    if pieces and least < allowance:
        reasons.append("clearance: the certified least distance of the kerf edge to the part is {:.4f} mm, below the "
                       "allowance {:g} mm".format(least, allowance))
    if pieces and fz > 0 and least_f - 0.5 * kerf < float(fixture_clearance):
        reasons.append("fixture: the certified least distance of the wire to a fixture is {:.4f} mm, below the "
                       "fixture clearance {:g} mm".format(least_f - 0.5 * kerf, fixture_clearance))
    if pieces and rmin < min_radius:
        reasons.append("curvature: the least radius of curvature is {:.3f} mm, below the minimum radius {:g} mm"
                       .format(rmin, min_radius))
    kept = _kept_raster(con_bar, pieces)
    leak = con.filled & ~kept
    if pieces and leak.any():
        reasons.append("enclosure: {} pixel(s) of the part fall outside the region the curve keeps (an open curve "
                       "does not close onto the fixture)".format(int(leak.sum())))
    con = con_bar
    notfix = ~con.fixture
    area_curve = float((kept & notfix).sum()) * h * h
    wc = WireCurve(ok=not reasons and bool(pieces), reasons=reasons, pieces=pieces, allowance=float(allowance),
                   kerf=float(kerf), min_radius_required=float(min_radius), check_step=step, least_distance=least,
                   least_distance_sampled=least_s - 0.5 * kerf, min_radius=rmin, area_curve=area_curve,
                   area_offset=0.0, area_between=0.0, bridged=pockets, kept=kept, iterations=iters)
    wc.least_fixture_distance = (least_f - 0.5 * kerf) if math.isfinite(least_f) else None
    wc.fixture_clearance = None if fixture_clearance is None else float(fixture_clearance)
    # stone left by this cut in projection: kerf edge region minus the allowance offset of the part
    edge = signed_axis_field(con, wc, 4.0 * h + kerf) + 0.5 * kerf <= 0.0
    off = offset_field(con, allowance) <= allowance
    wc.area_offset = float((off & notfix).sum()) * h * h
    wc.area_between = float((edge & notfix).sum()) * h * h - wc.area_offset
    return wc


def _slack(h: float, step: float, clear: float, R: float) -> float:
    """Distance the fit keeps beyond the clearance so the certificate passes: 0.02 pixel plus the chord and sag terms
    step^2 / 8 (1 / clear + 1 / R) (numerical, not physical)."""
    return (0.02 + SAG_PIXELS) * h + step * step / 8.0 * (1.0 / clear + 1.0 / R)


def offset_field(con: Contour, level: float) -> np.ndarray:
    """Distance (mm) of the pixel centres to the projected part, exact within 2 pixels of `level` (raster
    elsewhere, clamped at level + 4 pixels)."""
    h = con.grid.h
    D = con.dist_field(level + 4 * h).copy()
    near = np.abs(D - level) <= 2 * h
    I, J = np.nonzero(near)
    if len(I):
        C = np.stack([con.grid.centres_u()[I], con.grid.centres_v()[J]], axis=1)
        o = np.lexsort((C[:, 1], C[:, 0]))
        d = np.empty(len(I))
        d[o] = con.distance(C[o])
        D[I, J] = d
    return D


def _smooth_along(x: np.ndarray, half: int, closed: bool) -> np.ndarray:
    """Moving average over 2 half + 1 neighbours along a loop or a run."""
    if half <= 0:
        return x
    k = np.ones(2 * half + 1) / (2 * half + 1)
    if closed:
        xx = np.concatenate([x[-half:], x, x[:half]])
    else:
        xx = np.concatenate([np.full(half, x[0]), x, np.full(half, x[-1])])
    return np.convolve(xx, k, mode="valid")


def _fit_piece(con, tgt, closed, clear, R, spacing_ctrl, step, slack, max_iter, Dt, DF, DA):
    """Fit one piece. (1) The target points move along their normals to the exact clearance: both ways where the
    target follows the grown outline, outward only where it was bridged or rounded; the move is smoothed along the
    target over one control spacing, so it adds no kink. (2) Least-squares fit. (3) Loop: where a sample is closer
    than the clearance, the targets around it move outward by the deficit (smoothed the same way); where the radius
    is below R, the fairing weight of the control points there doubles; then refit."""
    h = con.grid.h
    f = _Fitter(tgt, closed, spacing_ctrl, step, h)
    d = np.gradient(tgt, axis=0) if not closed else (np.roll(tgt, -1, axis=0) - np.roll(tgt, 1, axis=0))
    nrm = np.stack([d[:, 1], -d[:, 0]], axis=1)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    # a target point follows the grown outline (and may move both ways) when it is on it and at least one target
    # radius away from any bridged or rounded addition: the transitions into those keep their raster shape
    tight = con.grid.lookup(Dt, tgt, np.inf) <= 1.5 * h
    tight &= con.grid.lookup(DF, tgt, np.inf) > 3 * h
    tight &= con.grid.lookup(DA, tgt, np.inf) > TARGET_MARGIN * R
    seg = np.linalg.norm(np.diff(tgt, axis=0), axis=1)
    half = max(int(round(0.5 * spacing_ctrl / max(float(np.median(seg)), 1e-9))), 1)
    q = tgt.copy()
    for _ in range(2):
        e = clear + slack - con.distance(q)
        mv = np.where(tight, e, np.maximum(e, 0.0))
        mv = np.maximum(_smooth_along(mv, half, closed), np.where(tight, -np.inf, np.maximum(e, 0.0)))
        q = q + np.clip(mv, -3 * h, 3 * h)[:, None] * nrm
    lam = 0.02
    reasons = []
    P = f.solve(q, lam)
    ok = False
    it = 0
    best = (math.inf, None)               # (score, control points): the iterate closest to meeting both checks
    for it in range(1, max_iter + 1):
        sp, ts, X = f.samples(P)
        dist = con.distance(X)
        # curvature at the verification density (4 x the samples), with a 1 percent margin
        tk = radius_params(sp, len(ts))
        kap = sp.curvature(tk)
        bad_r = np.abs(kap) * R > 1.0 / 1.01
        viol = dist < clear + 0.5 * slack
        if _DEBUG:
            print("  it {:2d}: m {} min dist {:.3f} viol {} bad_r {} (max k*R {:.2f})".format(
                it, f.m, float(dist.min()), int(viol.sum()), int(bad_r.sum()), float(np.max(np.abs(kap)) * R)))
        if not viol.any() and not bad_r.any():
            ok = True
            break
        score = (float(np.max(np.maximum(clear - dist, 0.0))) / max(clear, 1e-9)
                 + max(float(np.max(np.abs(kap))) * R - 1.0, 0.0))
        if score < best[0]:
            best = (score, P.copy())
        if viol.any():
            kq = np.clip(np.searchsorted(f.tq, ts[viol]), 0, len(q) - 1)
            add = np.zeros(len(q))
            np.maximum.at(add, kq, clear + 2 * slack - dist[viol])
            np.maximum.at(add, np.maximum(kq - 1, 0), clear + 2 * slack - dist[viol])
            add = np.maximum(_smooth_along(add, half, closed) * (2 * half + 1) / 3.0, add)
            q = q + np.clip(add, 0.0, 2 * h)[:, None] * nrm
        if bad_r.any():
            span, _ = basis(f.U, 3, tk[bad_r])
            cols = np.unique(f._cols(span).ravel())
            nb = np.unique(np.concatenate([(cols + k) % f.m if closed else np.clip(cols + k, 0, f.m - 1)
                                           for k in (-1, 0, 1)]))
            f.mu[nb] = np.minimum(f.mu[nb] * 2.0, MU_MAX)
        P = f.solve(q, lam)
    if not ok and best[1] is not None:
        P = best[1]                       # refused anyway if it fails; but the report shows the nearest curve
    sp, ts, X = f.samples(P)
    dist = con.distance(X)
    kap = sp.curvature(radius_params(sp, len(ts)))
    rmin = 1.0 / max(float(np.max(np.abs(kap))), 1e-12)
    seg = np.linalg.norm(np.diff(X, axis=0), axis=1)
    pc = CurvePiece(sp, X, float(dist.min()), rmin, float(seg.sum()))
    pc.max_chord = max(float(f.max_chord), float(seg.max()) if len(seg) else 0.0)
    pc.sag = sp.second_derivative_bound() * f.dt ** 2 / 8.0
    if not ok and (float(dist.min()) < clear or rmin < R):      # the hard checks after the fit decide
        reasons.append("fit did not converge in {} rounds (least axis distance {:.3f} mm, least radius {:.3f} mm)"
                       .format(max_iter, float(dist.min()), rmin))
    return pc, it, reasons


def _kept_raster(con: Contour, pieces: List[CurvePiece]) -> np.ndarray:
    """Pixel centres on the kept side of the wire axis: inside the closed curves, or enclosed by the open curves and
    the fixtures. The curves are rasterised as a 4-connected barrier; the background part that touches the grid
    border is removed; barrier pixels are classified by the side of their centre."""
    g = con.grid
    h = g.h
    if not pieces:
        return np.zeros(g.shape, dtype=bool)
    segs = []
    for pc in pieces:
        P = pc.polyline
        if pc.closed:
            P = np.vstack([P, P[:1]])
        segs.append(np.stack([P[:-1], P[1:]], axis=1))
    S = np.concatenate(segs)
    bar = G._raster_segments_px((S - g.origin) / h, g.shape)
    free = ~(bar | con.fixture)
    lab, n = G.label4(free)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    border = border[border >= 0]
    outside = np.isin(lab, border) & free
    kept = ~outside
    I, J = np.nonzero(bar & ~con.fixture)
    if len(I):
        C = np.stack([g.centres_u()[I], g.centres_v()[J]], axis=1)
        side = _side(C, S)
        kept[I, J] = side
    return kept


def _side(C: np.ndarray, S: np.ndarray) -> np.ndarray:
    """True where a point lies on the left of its nearest segment (the kept side)."""
    out = np.zeros(len(C), dtype=bool)
    slo, shi = S.min(axis=1), S.max(axis=1)
    for s in range(0, len(C), 512):
        P = C[s:s + 512]
        r = 4.0 * float(np.max(np.linalg.norm(S[:, 1] - S[:, 0], axis=1))) + 1e-9
        lo, hi = P.min(axis=0) - r, P.max(axis=0) + r
        sel = np.nonzero(np.all((shi >= lo) & (slo <= hi), axis=1))[0]
        if not len(sel):
            continue
        D = G.seg_dist(P, S[sel])
        k = sel[np.argmin(D, axis=1)]
        a, b = S[k, 0], S[k, 1]
        cr = (b[:, 0] - a[:, 0]) * (P[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (P[:, 0] - a[:, 0])
        out[s:s + 512] = cr > 0
    return out


def signed_axis_field(con: Contour, wc: WireCurve, dmax: float, exact_band: Optional[float] = None) -> np.ndarray:
    """Signed distance (mm) of the pixel centres to the wire axis curve, negative on the kept side, clamped to
    +-dmax. Within `exact_band` (default 2 pixels) of the curve the distance is the exact distance to the polyline."""
    g = con.grid
    h = g.h
    kept = wc.kept if wc.kept is not None else _kept_raster(con, wc.pieces)
    sd = G.signed_field(kept, h, dmax)
    band = 2.0 * h if exact_band is None else exact_band
    near = np.abs(sd) <= band + h
    I, J = np.nonzero(near)
    if len(I) and wc.pieces:
        segs = []
        for pc in wc.pieces:
            P = np.vstack([pc.polyline, pc.polyline[:1]]) if pc.closed else pc.polyline
            segs.append(np.stack([P[:-1], P[1:]], axis=1))
        S = np.concatenate(segs)
        C = np.stack([g.centres_u()[I], g.centres_v()[J]], axis=1)
        dist = _near_dist(C, S, band + 3 * h)
        ok = np.isfinite(dist)
        sgn = np.where(kept[I, J], -1.0, 1.0)
        # pixels next to a fixture boundary keep the raster value (the fixture edge is not a cut)
        vals = np.where(ok, sgn * dist, sd[I, J])
        sd[I[ok], J[ok]] = vals[ok]
    return np.clip(sd, -dmax, dmax)


def _near_dist(C: np.ndarray, S: np.ndarray, r: float) -> np.ndarray:
    out = np.full(len(C), np.inf)
    slo, shi = S.min(axis=1), S.max(axis=1)
    o = np.lexsort((C[:, 1], C[:, 0]))
    for s in range(0, len(C), 512):
        k = o[s:s + 512]
        P = C[k]
        lo, hi = P.min(axis=0) - r, P.max(axis=0) + r
        sel = np.all((shi >= lo) & (slo <= hi), axis=1)
        if not sel.any():
            continue
        D = G.seg_dist(P, S[sel]).min(axis=1)
        out[k] = np.where(D <= r, D, np.inf)
    return out
