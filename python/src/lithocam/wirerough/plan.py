# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Wire roughing plan of a free-form mesh: ordered planar wire cuts as plain data (stage W2a).

    rep = plan(V, F, stock_box, allowance=4.0, kerf=7.2, min_radius=10.0, resolution=1.0, cell=4.0,
               turntable_axis=(0, 0, 1), zero_direction=(1, 0, 0), table_angles_deg=range(0, 180, 15),
               tilts_deg=[0.0], max_cuts=12, min_gain_mm3=5e4, patch_threshold_mm=15.0, fixtures=[table_mesh],
               fixture_clearance=5.0)
    json.dumps(rep)                       # everything is JSON data

Every value above is the caller's: there are no defaults for the allowance, kerf, minimum radius, resolution, cell,
table angles, tilts, stop rules, patch threshold or (with fixtures) fixture clearance. Non-finite input is refused
at the door (WireRoughInputError). The method (contour.py, curve.py, views.py):
1. For every candidate view (views.candidate_views) the outer contour of the part is taken (contour.outer_contour)
   and a smooth wire curve is fitted outside it (curve.fit_wire_curve). A curve that fails a hard constraint is
   REFUSED with its reasons and never cut. The curve of a view does not depend on the stock, so it is fitted once.
2. Optional seed cuts: the caller's own closed wire-axis curves, each given as the control points (3D points on a
   plane across the wire direction, at least 4) of a closed uniform cubic B-spline, the representation the planner
   outputs. The checked and cut curve is that spline, so the checks do not depend on how a polygon is sampled. They
   pass exactly the checks of a view curve (certified clearance with the real chord and the sag bound, sampled
   minimum radius, fixture clearance against the fixture geometry, enclosure of the whole outline, and the 3D stone
   check before the cut) and are applied first; a failing seed is refused with its reasons. An outline that is
   only to be measured, not cut, goes to evaluate_outlines(), whose result holds no cuts.
3. Greedy loop: each remaining view is scored by the stone volume its cut would remove from the stock left
   (views.WireStock); the best is cut. Stop on max_cuts, on a best gain below min_gain_mm3, or when the stone left
   (stock minus part volume) reaches target_left_mm3. Ties go to the lower view index (deterministic).
4. After each cut the stone-left thickness over the part is measured at the triangle centroids (area weighted): the
   distance from the part point to the nearest stock face, which for a box cut by prisms is exactly the least of the
   box depth and the in-plane distances to each cut's kerf edge (computed on the view rasters, +-0.5 resolution).
5. Where the wire cannot help: part triangles whose final thickness exceeds patch_threshold_mm are joined into
   patches over shared edges, each with its area. A triangle is hole-adjacent when a vertex projects within
   max(2 resolution, patch_threshold_mm) of a hole of the projection in a probe view (the candidate views, the
   turntable axis and the part's three principal axes); a patch whose hole-adjacent area is at least half its area is
   labelled a through hole, any other a concave or unreachable region (with its hole-adjacent area).

Refusals: a cut is never reported as planned when its certified least distance from the kerf edge to the part is
below the allowance, its radius of curvature is below min_radius, its kept region does not hold the whole outline,
or the 3D stone check just before it is applied finds a part point with less than the allowance (less half a
pixel); it is listed in `refused` with the reason.
"""
from __future__ import annotations

import math
import time
from typing import Callable, List, Optional, Sequence

import numpy as np

from . import _grid as G
from .contour import Contour, MeshEdges, mesh_edges, outer_contour, view_frame, _unit
from .bspline import BSpline2, closed_knots
from .curve import WireCurve, fit_wire_curve, radius_params, raster_pad, sample_spline, signed_axis_field, _near_dist
from .views import View, WireStock, candidate_views


class WireRoughInputError(ValueError):
    """Input the planner cannot use (non-finite numbers, missing caller data)."""


def _finite(name, x):
    a = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(a)):
        raise WireRoughInputError("{} holds a non-finite number".format(name))
    return a


def _box(stock_box):
    if isinstance(stock_box, dict):
        lo = [stock_box["xmin"], stock_box["ymin"], stock_box["zmin"]]
        hi = [stock_box["xmax"], stock_box["ymax"], stock_box["zmax"]]
    else:
        lo, hi = stock_box
    lo, hi = _finite("stock box", lo).reshape(3), _finite("stock box", hi).reshape(3)
    if np.any(hi <= lo):
        raise ValueError("stock box with no volume")
    return lo, hi


def _corners(lo, hi):
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def wpercentile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    """Weighted percentile (q in 0..100): the smallest x whose cumulative weight reaches q percent."""
    o = np.argsort(x, kind="stable")
    cw = np.cumsum(w[o])
    k = int(np.searchsorted(cw, q / 100.0 * cw[-1], side="left"))
    return float(x[o][min(k, len(x) - 1)])


def thickness_stats(th: np.ndarray, area: np.ndarray) -> dict:
    return {"p50_mm": round(wpercentile(th, area, 50), 3), "p90_mm": round(wpercentile(th, area, 90), 3),
            "max_mm": round(float(th.max()), 3), "min_mm": round(float(th.min()), 3),
            "mean_mm": round(float(np.sum(th * area) / np.sum(area)), 3)}


def _signed_volume(V, F) -> float:
    T = V[F]
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    cr = np.stack([b[:, 1] * c[:, 2] - b[:, 2] * c[:, 1], b[:, 2] * c[:, 0] - b[:, 0] * c[:, 2],
                   b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]], axis=1)
    return float(np.sum(a * cr) / 6.0)


def _components(n: int, pairs: np.ndarray) -> np.ndarray:
    lab = np.arange(n)
    if not len(pairs):
        return lab
    a, b = pairs[:, 0], pairs[:, 1]
    while True:
        before = lab.copy()
        m = np.minimum(lab[a], lab[b])
        np.minimum.at(lab, a, m)
        np.minimum.at(lab, b, m)
        while True:
            nxt = lab[lab]
            if np.array_equal(nxt, lab):
                break
            lab = nxt
        if np.array_equal(lab, before):
            return lab


class _Cut:
    """One planned or candidate cut: its view, contour raster, curve and fields."""

    def __init__(self, view: View, con: Contour, wc: Optional[WireCurve], source: str, label: str = ""):
        self.view, self.con, self.wc, self.source, self.label = view, con, wc, source, label
        self.score_field = None
        self.kept = None          # kept raster of the kerf edge region (centres)
        self.segs = None          # kerf edge or axis polyline segments, for the exact band
        self.edge_offset = 0.0    # field of the kerf edge = axis field + edge_offset


def _field_from_kept(con: Contour, kept: np.ndarray, segs: np.ndarray, dmax: float, shift: float,
                     band: float = 0.0) -> np.ndarray:
    """Signed distance field (negative on the kept side) of a kept raster, exact within max(3 pixels, band) of the
    boundary segments, then shifted by `shift` (kerf / 2 for a wire axis curve)."""
    h = con.grid.h
    sd = G.signed_field(kept, h, dmax + abs(shift) + h)
    band = max(3 * h, band)
    near = np.abs(sd) <= band
    I, J = np.nonzero(near)
    if len(I) and len(segs):
        C = np.stack([con.grid.centres_u()[I], con.grid.centres_v()[J]], axis=1)
        d = _near_dist(C, segs, band + 2 * h)
        ok = np.isfinite(d)
        sgn = np.where(kept[I, J], -1.0, 1.0)
        sd[I[ok], J[ok]] = sgn[ok] * d[ok]
    return np.clip(sd + shift, -dmax, dmax)


def _axis_segments(wc: WireCurve) -> np.ndarray:
    segs = []
    for pc in wc.pieces:
        P = np.vstack([pc.polyline, pc.polyline[:1]]) if pc.closed else pc.polyline
        segs.append(np.stack([P[:-1], P[1:]], axis=1))
    return np.concatenate(segs) if segs else np.zeros((0, 2, 2))


def _loop_samples(loops: List[np.ndarray], step: float):
    """Samples every <= step along each edge of closed polylines, and the longest chord actually produced."""
    pts, chord = [], 0.0
    for L in loops:
        A, B = L, np.roll(L, -1, axis=0)
        for a, b in zip(A, B):
            ln = float(np.linalg.norm(b - a))
            n = max(int(math.ceil(ln / step)), 1)
            chord = max(chord, ln / n)
            t = np.arange(n)[:, None] / n
            pts.append(a + t * (b - a))
    return np.concatenate(pts), chord


def _certified(d: np.ndarray, chord: float) -> float:
    """Least distance between samples of a polyline: a chord between points at >= d0 keeps sqrt(d0^2 - c^2 / 4)."""
    d0 = float(np.min(d))
    return math.sqrt(max(d0 * d0 - chord * chord / 4.0, 0.0)) if math.isfinite(d0) else math.inf


def plan(V, F, stock_box, *, allowance: float, kerf: float, min_radius: float, resolution: float, cell: float,
         turntable_axis, zero_direction, table_angles_deg: Sequence[float], max_cuts: int, min_gain_mm3: float,
         patch_threshold_mm: float, tilts_deg: Sequence[float], fixtures=(), fixture_clearance: Optional[float] = None,
         target_left_mm3: Optional[float] = None, seed_cuts: Sequence[dict] = (), check_step: Optional[float] = None,
         keep_stages: Sequence[int] = (), progress: Optional[Callable[[str], None]] = None) -> dict:
    """The wire roughing plan (see the module text). Returns a JSON-serialisable dict. `keep_stages`: cut counts
    after which the per-triangle thickness is stored in rep["_stages"] (numpy arrays, removed before saving), for
    pictures. `progress`: an optional callable receiving one line per step."""
    t_all = time.perf_counter()
    say = progress or (lambda s: None)
    V = np.asarray(V, float).reshape(-1, 3)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    if len(F) == 0 or F.min() < 0 or F.max() >= len(V):
        raise WireRoughInputError("faces must index the vertices")
    if not (isinstance(max_cuts, (int, np.integer)) or (isinstance(max_cuts, float) and float(max_cuts).is_integer())):
        raise WireRoughInputError("max_cuts must be a whole number")
    if check_step is not None:
        _finite("check_step", check_step)
        if not check_step > 0:
            raise WireRoughInputError("check_step must be > 0")
    for k, sc in enumerate(seed_cuts):
        if "loops_xyz" not in sc or "direction" not in sc:
            raise WireRoughInputError("seed {} needs 'direction' and 'loops_xyz'".format(k + 1))
        _finite("seed direction", sc["direction"])
        if "up" in sc:
            _finite("seed up", sc["up"])
        for L in sc["loops_xyz"]:
            a_ = _finite("seed loop", L)
            if a_.ndim != 2 or a_.shape[1] != 3 or len(a_) < 4:
                raise WireRoughInputError("a seed loop needs at least 4 control points (n, 3)")
    _finite("part vertices", V[np.unique(F)])
    lo, hi = _box(stock_box)
    for name, v in (("allowance", allowance), ("kerf", kerf), ("min_radius", min_radius),
                    ("resolution", resolution), ("cell", cell), ("min_gain_mm3", min_gain_mm3),
                    ("patch_threshold_mm", patch_threshold_mm), ("turntable_axis", turntable_axis),
                    ("zero_direction", zero_direction), ("table_angles_deg", list(table_angles_deg)),
                    ("tilts_deg", list(tilts_deg))):
        _finite(name, v)
    if target_left_mm3 is not None:
        _finite("target_left_mm3", target_left_mm3)
    if len(fixtures):
        if fixture_clearance is None:
            raise WireRoughInputError("fixtures are given: fixture_clearance (mm) is required")
        _finite("fixture_clearance", fixture_clearance)
        if fixture_clearance < 0:
            raise WireRoughInputError("fixture_clearance must be >= 0")
        for k, (a_, b_) in enumerate(fixtures):
            _finite("fixture {} vertices".format(k), a_)
            fb = np.asarray(b_)
            if fb.size == 0 or fb.min() < 0 or fb.max() >= len(np.asarray(a_).reshape(-1, 3)):
                raise WireRoughInputError("fixture {} faces must index its vertices".format(k))
    for name, v in (("allowance", allowance), ("kerf", kerf)):
        if not (v >= 0):
            raise ValueError("{} must be >= 0".format(name))
    if not (min_radius > 0 and resolution > 0 and cell > 0 and patch_threshold_mm > 0):
        raise ValueError("min_radius, resolution, cell and patch_threshold_mm must be > 0")
    if int(max_cuts) < 0 or not (min_gain_mm3 >= 0):
        raise ValueError("max_cuts and min_gain_mm3 must be >= 0")
    clear = allowance + 0.5 * kerf
    if resolution > 0.5 * clear:
        raise ValueError("resolution {:g} mm must be at most half of allowance + kerf / 2 = {:g} mm".format(
            resolution, 0.5 * clear))
    used = np.unique(F)
    Vu = V[used]
    if np.any(Vu < lo - 1e-9) or np.any(Vu > hi + 1e-9):
        raise ValueError("the part is not inside the stock box")
    step = 0.5 * resolution if check_step is None else float(check_step)
    me = mesh_edges(F)
    closed = not bool(me.always.any())
    part_vol = abs(_signed_volume(V, F))
    T = V[F]
    cen = T.mean(axis=1)
    area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    views, dropped = candidate_views(turntable_axis, zero_direction, table_angles_deg, tilts_deg)
    corners = _corners(lo, hi)
    pad = raster_pad(clear, min_radius, resolution)
    fixtures = [(np.asarray(a, float), np.asarray(b, np.int64)) for a, b in fixtures]
    timings = {}

    # ---- 1. contours and curves per view (independent of the stock)
    t0 = time.perf_counter()
    cands: List[_Cut] = []
    refused: List[dict] = []
    holes_seen: List[dict] = []
    dmax_s = 2.0 * cell + 0.5 * kerf + 2 * resolution
    for v in views:
        con = outer_contour(V, F, v.frame, resolution, pad, extent_points=corners, fixtures=fixtures, edges=me)
        for L in con.holes:
            holes_seen.append({"view": v.index, "table_angle_deg": v.table_angle_deg, "tilt_deg": v.tilt_deg,
                               "area_mm2": round(abs(G.polygon_area(L)), 2),
                               "centroid_uv_mm": [round(float(x), 3) for x in np.mean(L, axis=0)]})
        wc = fit_wire_curve(con, allowance, kerf, min_radius, fixture_clearance=fixture_clearance, check_step=step)
        say("view {:2d} table {:6.1f} tilt {:5.1f}: {} (least {:.3f} mm, radius {:.2f} mm, {} pocket(s))".format(
            v.index, v.table_angle_deg, v.tilt_deg, "ok" if wc.ok else "REFUSED", wc.least_distance,
            wc.min_radius, len(wc.bridged)))
        if not wc.ok:
            refused.append({"source": "view", **v.as_dict(), "reasons": wc.reasons,
                            "least_distance_mm": None if not math.isfinite(wc.least_distance)
                            else round(wc.least_distance, 4)})
            continue
        c = _Cut(v, con, wc, "view")
        c.segs = _axis_segments(wc)
        c.kept = wc.kept
        c.edge_offset = 0.5 * kerf
        c.score_field = _field_from_kept(con, c.kept, c.segs, dmax_s, c.edge_offset)
        cands.append(c)
    timings["views_and_curves_s"] = round(time.perf_counter() - t0, 2)

    # ---- 2. stock and seed cuts
    stock = WireStock(lo, hi, cell)
    v0 = stock.volume()
    th = stock.box_depth(cen)
    planned: List[dict] = []
    stages = {}
    if 0 in keep_stages:
        stages[0] = th.copy()

    def full_field(c: _Cut) -> np.ndarray:
        if getattr(c, "full", None) is None:
            diag = float(np.linalg.norm(hi - lo))
            c.full = _field_from_kept(c.con, c.kept, c.segs, diag, c.edge_offset, band=clear + 4 * resolution)
        return c.full

    def record(c: _Cut, removed: float):
        nonlocal th
        ff = full_field(c)
        dist_in = -c.con.grid.bilinear(ff, c.view.frame.to_plane(cen), -1e12)
        th = np.minimum(th, dist_in)
        left = stock.volume() - part_vol
        e = {"index": len(planned) + 1, "source": c.source, "label": c.label, "view": c.view.as_dict(),
             "table_angle_deg": c.view.table_angle_deg, "tilt_deg": c.view.tilt_deg,
             "wire_direction": [round(float(x), 9) for x in c.view.direction],
             "removed_mm3": round(removed, 1), "stone_left_mm3": round(left, 1),
             "stock_volume_mm3": round(stock.volume(), 1),
             "thickness_after": thickness_stats(th, area)}
        dc = float(np.mean(corners @ c.view.direction))
        dd = corners @ c.view.direction - dc
        e["plane_depth_mm"] = round(dc, 4)
        e["extrude_depth_mm"] = [round(float(dd.min()), 4), round(float(dd.max()), 4)]
        if c.wc is not None:
            e["least_distance_mm"] = round(c.wc.least_distance, 4)
            e["curve"] = c.wc.as_dict(c.view.frame, dc)
            # pieces that lie wholly outside the stock seen along the view cut no stone: listed apart, not cut
            hull = G.hull2d(c.view.frame.to_plane(corners))
            keep, out = [], []
            for pc, pd in zip(c.wc.pieces, e["curve"]["pieces"]):
                (keep if G.in_convex(pc.polyline, hull, 0.5 * kerf).any() else out).append(pd)
            e["curve"]["pieces"] = keep
            e["curve"]["pieces_outside_stock"] = len(out)
        else:
            e["least_distance_mm"] = round(c.least, 4)
            e["kept_outline_uv"] = [[[round(float(x), 4), round(float(y), 4)] for x, y in L] for L in c.loops]
            e["seed_bsplines"] = [sp.as_dict(c.view.frame, dc) for sp in getattr(c, "splines", [])]
        planned.append(e)
        if len(planned) in keep_stages:
            stages[len(planned)] = th.copy()
        say("cut {:2d} ({} {}): removed {:.0f} mm3, stone left {:.0f} mm3, thickness p50 {:.1f} p90 {:.1f} max "
            "{:.1f} mm".format(len(planned), c.source, c.label or "table {:g} tilt {:g}".format(
                c.view.table_angle_deg, c.view.tilt_deg), removed, left, e["thickness_after"]["p50_mm"],
                e["thickness_after"]["p90_mm"], e["thickness_after"]["max_mm"]))

    inner = stock.box_depth(cen) > resolution          # part points off the stock faces (not on the base)

    def check_after(c: _Cut) -> str:
        """Independent 3D check before a cut is applied: the kerf edge of the cut must keep at least the allowance
        (less half a pixel of the view raster) over every part centroid that is not on a stock face."""
        ff = full_field(c)
        dist_in = -c.con.grid.bilinear(ff, c.view.frame.to_plane(cen), -1e12)
        low = inner & (dist_in < allowance - 0.5 * resolution)
        if low.any():
            return ("stone check: {} part point(s) would keep less than the allowance (least {:.3f} mm)".format(
                int(low.sum()), float(dist_in[inner].min())))
        return ""

    t0 = time.perf_counter()
    ax = _unit(turntable_axis)
    for k, sc in enumerate(seed_cuts):
        if "evaluate_only" in sc:
            raise WireRoughInputError("seed cut option 'evaluate_only' was removed: measure an outline with "
                                      "evaluate_outlines(), which makes no cut")
        d = _unit(_finite("seed direction", sc["direction"]))
        fr = view_frame(d, sc.get("up", ax))
        vw = View(-1 - k, float("nan"), float("nan"), d, fr)
        con = outer_contour(V, F, fr, resolution, pad, extent_points=corners, fixtures=fixtures, edges=me)
        lab = str(sc.get("label", "seed {}".format(k + 1)))
        why = []
        polys, least, least_f, rmin, splines = [], math.inf, math.inf, math.inf, []
        cusp = False
        for L in sc["loops_xyz"]:
            Pc = fr.to_plane(_finite("seed loop", L))
            sp = BSpline2(3, closed_knots(len(Pc)), np.vstack([Pc, Pc[:3]]), True)
            per = float(np.sum(np.linalg.norm(np.roll(Pc, -1, axis=0) - Pc, axis=1)))
            ts, X, chord, dt = sample_spline(sp, per, step, resolution)
            sag = sp.second_derivative_bound() * dt * dt / 8.0
            least = min(least, _certified(con.distance(X), chord) - sag - 0.5 * kerf)
            if fixtures:
                least_f = min(least_f, _certified(con.fixture_distance(X), chord) - sag - 0.5 * kerf)
            kap = sp.curvature(radius_params(sp, len(ts)))
            rmin = min(rmin, 1.0 / max(float(np.max(np.abs(kap))), 1e-12))
            if sp.speed_may_vanish():
                cusp = True
            polys.append(X)
            splines.append(sp)
        loops = polys
        if least < allowance:
            why.append("clearance: the certified least distance of the kerf edge to the part is {:.4f} mm, below the "
                       "allowance {:g} mm".format(least, allowance))
        if cusp:
            why.append("cusp: the seed spline's speed can reach 0 (repeated or back-tracking control points), so its "
                       "radius is not bounded below")
        if rmin < min_radius:
            why.append("curvature: the least radius of the seed spline is {:.3f} mm, below the minimum radius {:g} mm"
                       .format(rmin, min_radius))
        if fixtures and least_f < fixture_clearance:
            why.append("fixture: the certified least distance of the wire to a fixture is {:.4f} mm, below the "
                       "fixture clearance {:g} mm".format(least_f, fixture_clearance))
        kept = G.raster_polygons(loops, con.grid)
        leak = con.filled & ~kept
        if leak.any():
            why.append("enclosure: {} pixel(s) of the part fall outside the loop".format(int(leak.sum())))
        c = _Cut(vw, con, None, "seed", lab)
        c.loops = loops
        c.splines = splines
        c.least = least
        c.kept = kept
        c.segs = np.concatenate([np.stack([L, np.roll(L, -1, axis=0)], axis=1) for L in loops])
        c.edge_offset = 0.5 * kerf
        if not why:
            w3 = check_after(c)
            if w3:
                why.append(w3)
        if why:
            refused.append({"source": "seed", "label": lab, "wire_direction": [float(x) for x in d],
                            "least_distance_mm": round(least, 4) if math.isfinite(least) else None,
                            "reasons": why})
            say("seed {} REFUSED: {}".format(lab, "; ".join(why)))
            continue
        c.score_field = _field_from_kept(con, c.kept, c.segs, dmax_s, c.edge_offset)
        removed = stock.apply(fr, con.grid, c.score_field)
        record(c, removed)
    timings["seed_cuts_s"] = round(time.perf_counter() - t0, 2)

    # ---- 3. greedy choice
    t0 = time.perf_counter()
    stop = "max_cuts reached ({})".format(int(max_cuts))
    remaining = list(cands)
    n_greedy = 0
    score_log = []
    while n_greedy < int(max_cuts):
        if target_left_mm3 is not None and stock.volume() - part_vol <= target_left_mm3:
            stop = "target stone-left volume reached ({:g} mm3)".format(target_left_mm3)
            break
        if not remaining:
            stop = "no candidate view left"
            break
        scores = [stock.removal(c.view.frame, c.con.grid, c.score_field) for c in remaining]
        k = int(np.argmax(scores))
        score_log.append([{"view": c.view.index, "removed_mm3": round(s, 1)} for c, s in zip(remaining, scores)])
        if scores[k] < min_gain_mm3:
            stop = "best gain {:.0f} mm3 below min_gain_mm3 {:g}".format(scores[k], min_gain_mm3)
            break
        c = remaining.pop(k)
        why = check_after(c)
        if why:
            refused.append({"source": "view", **c.view.as_dict(), "reasons": [why],
                            "least_distance_mm": round(c.wc.least_distance, 4)})
            say("view {} REFUSED after the stone check: {}".format(c.view.index, why))
            continue
        removed = stock.apply(c.view.frame, c.con.grid, c.score_field)
        n_greedy += 1
        record(c, removed)
    else:
        if target_left_mm3 is not None and stock.volume() - part_vol <= target_left_mm3:
            stop = "target stone-left volume reached ({:g} mm3)".format(target_left_mm3)
    timings["greedy_s"] = round(time.perf_counter() - t0, 2)

    # ---- 4. where the wire could not help
    t0 = time.perf_counter()
    hole_face = np.zeros(len(F), dtype=bool)
    probes = [(c.view.frame, c.con) for c in cands]
    pr_dirs = [ax]
    X = Vu - Vu.mean(axis=0)
    w_, U_ = np.linalg.eigh(np.einsum("ni,nj->ij", X, X))
    for k in range(3):
        u = U_[:, k]
        u = u * (1.0 if u[int(np.argmax(np.abs(u)))] > 0 else -1.0)
        pr_dirs.append(u)
    for d in pr_dirs:
        if any(abs(float(fr.d @ d)) > 1 - 1e-9 for fr, _ in probes):
            continue
        fr = view_frame(d, ax if abs(float(ax @ d)) < 0.99 else np.eye(3)[int(np.argmin(np.abs(d)))])
        probes.append((fr, outer_contour(V, F, fr, resolution, 4 * resolution, edges=me)))
    n_hole_views = 0
    for fr, con in probes:
        if not con.hole_mask.any():
            continue
        n_hole_views += 1
        reach = max(2 * con.grid.h, patch_threshold_mm)
        Dh = G.edt(con.hole_mask, con.grid.h, reach + 2 * con.grid.h)
        Q = fr.to_plane(V)
        near_v = con.grid.lookup(Dh, Q, np.inf) <= reach
        hole_face |= near_v[F].any(axis=1)
    over = th > patch_threshold_mm
    two = me.faces[:, 0] >= 0
    pf = me.faces[two]
    pf = pf[over[pf[:, 0]] & over[pf[:, 1]]]
    lab = _components(len(F), pf)
    patches = []
    if over.any():
        roots = np.unique(lab[over])
        for r in roots:
            fs = np.nonzero((lab == r) & over)[0]
            a = float(area[fs].sum())
            ha = float(area[fs][hole_face[fs]].sum())
            patches.append({"kind": "through hole" if ha >= 0.5 * a else "concave or unreachable",
                            "area_mm2": round(a, 2), "hole_adjacent_area_mm2": round(ha, 2), "faces": int(len(fs)),
                            "thickness_max_mm": round(float(th[fs].max()), 3),
                            "thickness_mean_mm": round(float(np.sum(th[fs] * area[fs]) / max(a, 1e-300)), 3),
                            "centroid_mm": [round(float(x), 3) for x in
                                            (np.sum(cen[fs] * area[fs, None], axis=0) / max(a, 1e-300))],
                            "bbox_mm": [round(float(x), 3) for x in np.r_[cen[fs].min(axis=0), cen[fs].max(axis=0)]]})
        patches.sort(key=lambda p: (-p["area_mm2"], p["centroid_mm"]))
    timings["patches_s"] = round(time.perf_counter() - t0, 2)
    timings["total_s"] = round(time.perf_counter() - t_all, 2)

    rep = {
        "stage": "W2a wire roughing (planar wire curves from a mesh)",
        "method": "Zhang et al. 2025, arXiv 2509.00840 (outer contour, smooth enclosing curve, greedy view); "
                  "views limited to the cell's table angles and tilts; cut score = stone removed; hard refusal",
        "inputs": {"allowance_mm": allowance, "kerf_mm": kerf, "min_radius_mm": min_radius,
                   "resolution_mm": resolution, "cell_mm": cell, "check_step_mm": step,
                   "turntable_axis": [float(x) for x in ax], "zero_direction": [float(x) for x in zero_direction],
                   "table_angles_deg": [float(a) for a in table_angles_deg],
                   "tilts_deg": [float(t) for t in tilts_deg], "max_cuts": int(max_cuts),
                   "min_gain_mm3": float(min_gain_mm3), "target_left_mm3": target_left_mm3,
                   "patch_threshold_mm": patch_threshold_mm, "fixtures": len(fixtures),
                   "fixture_clearance_mm": fixture_clearance,
                   "seed_cuts": len(seed_cuts)},
        "stock_box": {"lo": [float(x) for x in lo], "hi": [float(x) for x in hi],
                      "volume_mm3": round(float(np.prod(hi - lo)), 1)},
        "part": {"triangles": int(len(F)), "closed": closed, "volume_mm3": round(part_vol, 1),
                 "volume_note": "signed volume of the mesh" + ("" if closed else
                                                               "; the mesh is not closed, the value is approximate"),
                 "area_mm2": round(float(area.sum()), 1)},
        "grid": {"stock_cell_mm": cell, "stock_nodes": [int(x) for x in stock.s.shape],
                 "stock_grid_volume_mm3": round(v0, 1),
                 "volume_error_bound": "per cut: lateral cut area inside the stock x (resolution / 2 + cell / 8)",
                 "thickness_error_bound_mm": round(0.5 * resolution, 4)},
        "views": [v.as_dict() for v in views],
        "views_dropped": dropped,
        "cuts": planned,
        "refused": refused,
        "stop_reason": stop,
        "stone_left_mm3": round(stock.volume() - part_vol, 1),
        "thickness_final": thickness_stats(th, area),
        "wire_cannot_help": {"patch_threshold_mm": patch_threshold_mm,
                             "patches": patches[:50], "patches_total": len(patches),
                             "area_total_mm2": round(float(sum(p["area_mm2"] for p in patches)), 2),
                             "through_hole_area_mm2": round(float(sum(p["area_mm2"] for p in patches
                                                                     if p["kind"] == "through hole")), 2),
                             "probe_views_with_holes": n_hole_views,
                             "holes_in_candidate_views": holes_seen},
        "score_log": score_log,
        "timings": timings,
    }
    if keep_stages:
        rep["_stages"] = stages
        rep["_thickness"] = th
        rep["_cuts"] = [cands, stock]
    return rep


def evaluate_outlines(V, F, stock_box, outlines: Sequence[dict], *, cell: float, resolution: float) -> dict:
    """Measure the stone left by kept outlines taken as the stone surface (no kerf), for comparison only. Nothing
    is checked or refused and the result holds NO cuts: it is not a plan. outlines: [{"direction", "loops_xyz",
    "label"}]. Returns the stone left, the thickness statistics and, per outline, the certified least distance to
    the part (for information)."""
    V = np.asarray(V, float).reshape(-1, 3)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    _finite("part vertices", V[np.unique(F)])
    _finite("cell", cell)
    _finite("resolution", resolution)
    lo, hi = _box(stock_box)
    me = mesh_edges(F)
    part_vol = abs(_signed_volume(V, F))
    T = V[F]
    cen = T.mean(axis=1)
    area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    corners = _corners(lo, hi)
    stock = WireStock(lo, hi, cell)
    th = stock.box_depth(cen)
    diag = float(np.linalg.norm(hi - lo))
    rows = []
    for k, oc in enumerate(outlines):
        d = _unit(_finite("outline direction", oc["direction"]))
        fr = view_frame(d, oc.get("up", (0.0, 0.0, 1.0)))
        con = outer_contour(V, F, fr, resolution, 8 * resolution, extent_points=corners, edges=me)
        loops = [fr.to_plane(_finite("outline loop", L)) for L in oc["loops_xyz"]]
        Qs, chord = _loop_samples(loops, 0.5 * resolution)
        kept = G.raster_polygons(loops, con.grid)
        segs = np.concatenate([np.stack([L, np.roll(L, -1, axis=0)], axis=1) for L in loops])
        f_s = _field_from_kept(con, kept, segs, 2.0 * cell + 2 * resolution, 0.0)
        removed = stock.apply(fr, con.grid, f_s)
        ff = _field_from_kept(con, kept, segs, diag, 0.0, band=8 * resolution)
        th = np.minimum(th, -con.grid.bilinear(ff, fr.to_plane(cen), -1e12))
        rows.append({"label": str(oc.get("label", "outline {}".format(k + 1))),
                     "least_distance_mm": round(_certified(con.distance(Qs), chord), 4),
                     "removed_mm3": round(removed, 1), "stone_left_mm3": round(stock.volume() - part_vol, 1),
                     "thickness_after": thickness_stats(th, area)})
    return {"evaluation_only": True, "note": "measured, not planned: no check was applied and no cut is made",
            "outlines": rows, "stone_left_mm3": round(stock.volume() - part_vol, 1),
            "thickness_final": thickness_stats(th, area), "part": {"volume_mm3": round(part_vol, 1)}}


def strip_private(rep: dict) -> dict:
    """The report without the in-memory extras (numpy arrays, cut objects)."""
    return {k: v for k, v in rep.items() if not k.startswith("_")}
