# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Contours of a scan on a plane or a family of parallel planes (numpy only): docs/EDGE_DETECT.md, "Scan contours".

Two routes, one output.

Point cloud (`contours_cloud`): the signed distance of the cloud is lithocam.pointsdf.PointSdf (the numpy port of the
torus blend; its MIT notice is in pointsdf.py). This module only calls its Python entry points (signed_distance,
distance_and_gradient, covered, coverage), so a faster kernel behind them needs no change here.
  1. plane frame (origin, unit normal n, in-plane axes u, v); a family is origin + k spacing n for every integer k
     whose plane lies inside the extent of the samples along n (`levels`);
  2. a grid of the caller's `cell` on each plane; a node is evaluated only when a sample lies within
     coverage + sqrt(2) cell of it (every cell that holds a contour point within `coverage` of a sample is then
     complete); the other nodes are masked;
  3. marching squares on the cells whose four nodes were evaluated; a crossing is keyed by its grid edge, so the
     segments chain exactly; a saddle cell is decided by the mean of its four nodes;
  4. every vertex moves onto the zero set by Newton steps along the field gradient projected into the plane (a
     step is at most one cell long);
  5. a vertex whose nearest sample is farther than `coverage` is masked and the polyline is cut there. An open
     scan gives open contours: the contour ends where the data ends, it is never closed by a guess.
Measured and reported per contour: the largest |field| at its vertices (its deviation from the zero set, mm) and
the masked length, the length of traced contour that step 5 dropped (there the field is the tori's smooth bridge,
not data). Contour that lies farther than coverage + sqrt(2) cell from every sample is never traced, so it is in no
length; each open end reports the straight gap to the nearest other open end of its level instead.

Mesh (`contours_mesh`): lithocam.meshslice.slice_plane, the exact intersection of the triangles with the plane.
No cell is used. An open mesh gives open polylines that end on its border. Nothing is masked.

`cell` has no default (the caller's, or a tolerance stage through lithocam.modelstack.resolve_cell). `coverage` has
no default either: a radius in mm, or "support", the measured median distance from a sample to its k_eval-th
nearest sample (the neighbourhood the blend reads at a surface point); the result states the value used.

Output: an edgedetect.EdgeSet of edgedetect.EdgeChain, kind "section": points, unit tangents, the closed flag,
normal_left = the slice plane normal, normal_right = the surface normal there (the unit field gradient, or the
mesh's interpolated vertex normal). Ids are geometric (the edgedetect recipe), so edgeselect picking, growth,
named selections and edgedetect.to_operation / edgeselect.fill take them. Closed chains run counter-clockwise seen
against the plane normal. A section chain drives a plan operation (an outline or a path in xy) only when its
plane is normal to z (extra["plan_section"]).
"""
from __future__ import annotations

import hashlib
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import edgedetect as ED
from . import meshslice

KIND = "section"
SQRT2 = math.sqrt(2.0)
QUANTUM = 1e-6                      # of the diagonal: the end-point quantum of lithocam.edgeselect


class ContourError(ValueError):
    """A contour request that cannot be met; the text says what to change."""


# ---------------------------------------------------------------- planes
def plane_frame(normal, origin=(0.0, 0.0, 0.0)) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(origin, n, u, v): unit normal and two unit in-plane axes with u x v = n (u from meshslice.perpendicular)."""
    n = np.asarray(normal, float).reshape(-1)
    o = np.asarray(origin, float).reshape(-1)
    if n.shape != (3,) or o.shape != (3,) or not np.all(np.isfinite(n)) or not np.all(np.isfinite(o)):
        raise ContourError("the plane needs a normal and an origin of three finite numbers each")
    L = float(np.linalg.norm(n))
    if not L > 0:
        raise ContourError("the plane normal must not be zero")
    n = n / L
    u = meshslice.perpendicular(n)
    return o, n, u, np.cross(n, u)


def levels(points: np.ndarray, normal, origin=(0.0, 0.0, 0.0), spacing: Optional[float] = None,
           offsets: Optional[Sequence[float]] = None) -> np.ndarray:
    """Signed distances from the origin along the normal of the planes to slice: `offsets` as given; else with
    `spacing` every k * spacing (k integer) strictly inside the extent of `points` along the normal; else the one
    plane through the origin."""
    o, n, _, _ = plane_frame(normal, origin)
    if offsets is not None:
        d = np.asarray(list(offsets), float).reshape(-1)
        if not len(d) or not np.all(np.isfinite(d)):
            raise ContourError("offsets must be finite numbers (mm along the plane normal)")
        return d
    if spacing is None or float(spacing) == 0.0:
        return np.zeros(1)
    s = float(spacing)
    if not (s > 0 and math.isfinite(s)):
        raise ContourError("spacing must be > 0 mm (got {!r})".format(spacing))
    h = (np.asarray(points, float).reshape(-1, 3) - o) @ n
    k0, k1 = math.floor(float(h.min()) / s) + 1, math.ceil(float(h.max()) / s) - 1
    if k1 < k0:
        raise ContourError("no plane of spacing {:g} mm through the origin lies inside the scan (extent {:.6g} .. "
                           "{:.6g} mm along the normal)".format(s, float(h.min()), float(h.max())))
    return s * np.arange(k0, k1 + 1, dtype=float)


# ---------------------------------------------------------------- marching squares
# per case (bit k set: corner k is >= 0; corners (i,j), (i+1,j), (i+1,j+1), (i,j+1)) the cell edges each segment
# joins; edges 0: c0-c1, 1: c1-c2, 2: c3-c2, 3: c0-c3. Cases 5 and 10 are the saddles (decided by the cell mean).
_SEG = {1: ((3, 0),), 2: ((0, 1),), 3: ((3, 1),), 4: ((1, 2),), 6: ((0, 2),), 7: ((3, 2),), 8: ((2, 3),),
        9: ((0, 2),), 11: ((1, 2),), 12: ((3, 1),), 13: ((0, 1),), 14: ((3, 0),)}
_SADDLE = {5: (((0, 1), (2, 3)), ((3, 0), (1, 2))),        # (centre >= 0, centre < 0)
           10: (((3, 0), (1, 2)), ((0, 1), (2, 3)))}


def marching_squares(S: np.ndarray, valid: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[Tuple[np.ndarray, bool]]]:
    """Zero lines of a node grid S (ni, nj) where `valid` marks the evaluated nodes. Only cells with four valid
    nodes are read. Returns (ij (k, 2) fractional node coordinates of the crossings, their grid-edge keys (k,),
    polylines [(indices into ij, closed)]); a closed polyline does not repeat its first index."""
    S = np.asarray(S, float)
    valid = np.asarray(valid, bool)
    ni, nj = S.shape
    if ni < 2 or nj < 2:
        return np.zeros((0, 2)), np.zeros(0, np.int64), []
    ok = valid[:-1, :-1] & valid[1:, :-1] & valid[1:, 1:] & valid[:-1, 1:]
    pos = S >= 0.0                                     # a node on the line counts as positive (no degeneracy)
    case = (pos[:-1, :-1].astype(np.int64) + 2 * pos[1:, :-1] + 4 * pos[1:, 1:] + 8 * pos[:-1, 1:])
    case = np.where(ok, case, 0)
    centre = 0.25 * (S[:-1, :-1] + S[1:, :-1] + S[1:, 1:] + S[:-1, 1:])
    ii, jj = np.meshgrid(np.arange(ni - 1), np.arange(nj - 1), indexing="ij")
    hid = lambda i, j: i * nj + j                      # noqa: E731  edge (i,j)-(i+1,j)
    vid = lambda i, j: ni * nj + i * nj + j            # noqa: E731  edge (i,j)-(i,j+1)
    eid = (hid(ii, jj), vid(ii + 1, jj), hid(ii, jj + 1), vid(ii, jj))
    A, B = [], []

    def emit(mask, pairs):
        if mask.any():
            for a, b in pairs:
                A.append(eid[a][mask])
                B.append(eid[b][mask])

    for c, pairs in _SEG.items():
        emit(case == c, pairs)
    for c, (hi, lo) in _SADDLE.items():
        m = case == c
        emit(m & (centre >= 0.0), hi)
        emit(m & (centre < 0.0), lo)
    if not A:
        return np.zeros((0, 2)), np.zeros(0, np.int64), []
    A, B = np.concatenate(A), np.concatenate(B)
    keys, inv = np.unique(np.concatenate([A, B]), return_inverse=True)
    a, b = inv[:len(A)], inv[len(A):]
    # crossing positions, linear along the grid edge
    horiz = keys < ni * nj
    k = np.where(horiz, keys, keys - ni * nj)
    i0, j0 = k // nj, k % nj
    i1, j1 = i0 + horiz, j0 + ~horiz
    s0, s1 = S[i0, j0], S[i1, j1]
    den = s0 - s1
    t = np.where(den != 0.0, s0 / np.where(den != 0.0, den, 1.0), 0.5)
    t = np.clip(t, 0.0, 1.0)
    ij = np.stack([i0 + t * (i1 - i0), j0 + t * (j1 - j0)], 1)
    # chain: every crossing has at most two segments (one per cell beside its edge)
    n = len(keys)
    nb = np.full((n, 2), -1, np.int64)
    deg = np.zeros(n, np.int64)
    for x, y in ((a, b), (b, a)):
        for p, q in zip(x.tolist(), y.tolist()):
            if deg[p] < 2:
                nb[p, deg[p]] = q
            deg[p] += 1
    if int(deg.max()) > 2:                               # cannot happen on a grid; kept as a hard check
        raise ContourError("marching squares: a crossing with more than two segments")
    seen = np.zeros(n, bool)
    polys: List[Tuple[np.ndarray, bool]] = []
    for s0_ in np.r_[np.flatnonzero(deg == 1), np.flatnonzero(deg == 2)].tolist():
        if seen[s0_]:
            continue
        chain, prev, cur = [s0_], -1, s0_
        seen[s0_] = True
        closed = False
        while True:
            nx = [int(q) for q in nb[cur, :deg[cur]] if q != prev]
            if len(nx) == 2 and prev == -1:
                nx = nx[:1]
            if not nx:
                break
            q = nx[0]
            if q == s0_ and len(chain) > 2:
                closed = True
                break
            if seen[q]:
                break
            seen[q] = True
            chain.append(q)
            prev, cur = cur, q
        if len(chain) >= 2:
            polys.append((np.asarray(chain, np.int64), closed))
    return ij, keys, polys


# ---------------------------------------------------------------- chains
def _length(P: np.ndarray, closed: bool) -> float:
    Q = np.vstack([P, P[:1]]) if closed else P
    return float(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()) if len(Q) > 1 else 0.0


def _tangents(P: np.ndarray, closed: bool) -> np.ndarray:
    if closed:
        T = np.roll(P, -1, axis=0) - np.roll(P, 1, axis=0)
    else:
        T = np.empty_like(P)
        T[1:-1] = P[2:] - P[:-2]
        T[0], T[-1] = P[1] - P[0], P[-1] - P[-2]
    return T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-300)


def _dedupe(P: np.ndarray, *cols, closed: bool, tol: float):
    """Drop a vertex closer than tol to the one kept before it (and a closed chain's last one on its first)."""
    keep = np.ones(len(P), bool)
    last = 0
    for k in range(1, len(P)):
        if np.linalg.norm(P[k] - P[last]) <= tol:
            keep[k] = False
        else:
            last = k
    if closed and keep.sum() > 2 and np.linalg.norm(P[last] - P[0]) <= tol:
        keep[last] = False
    return (P[keep],) + tuple(c[keep] for c in cols)


def _orient(P, cols, closed: bool, o, n, u, v):
    """A deterministic travel direction and start: closed chains counter-clockwise seen against n, starting at the
    vertex smallest in (u, v); open chains from the end smaller in (u, v)."""
    a, b = (P - o) @ u, (P - o) @ v
    if closed:
        area = 0.5 * float(np.sum(a * np.roll(b, -1) - np.roll(a, -1) * b))
        if area < 0:
            P, cols, a, b = P[::-1], [c[::-1] for c in cols], a[::-1], b[::-1]
        k = int(np.lexsort((b, a))[0])
        return np.roll(P, -k, axis=0), [np.roll(c, -k, axis=0) for c in cols]
    if (a[-1], b[-1]) < (a[0], b[0]):
        return P[::-1], [c[::-1] for c in cols]
    return P, list(cols)


def _chain(P, NR, closed, o, n, u, v, plan: bool, extra: Dict[str, object]) -> ED.EdgeChain:
    P, (NR,) = _orient(P, [NR], closed, o, n, u, v)
    NR = NR / np.maximum(np.linalg.norm(NR, axis=1, keepdims=True), 1e-300)
    ex = {"top_edge": False, "planar_normal_to_axis": bool(closed and plan), "plan_section": bool(plan),
          "open_ends": 0 if closed else 2}
    ex.update(extra)
    c = ED.EdgeChain("", KIND, P, _tangents(P, closed), np.tile(n, (len(P), 1)), NR, bool(closed),
                     _length(P, closed), 0.0, 0.0, 0.0, np.full(len(P), -1, np.int64), extra=ex)
    if plan and closed:
        c.op, c.alternatives = "disc_cut", ["engrave"]
        c.note = "closed section normal to z: an outline in plan (saw, wire or waterjet contour), or a 2.5D trace"
    elif plan:
        c.op, c.alternatives = "engrave", []
        c.note = "open section normal to z: a 2.5D trace along it; it ends where the scan has no data"
    else:
        c.op, c.alternatives = "none", []
        c.note = "section on a plane that is not normal to z: reported, no plan operation takes it"
    return c


def _finish(chains: List[ED.EdgeChain], lo, hi, params: Dict[str, object], stats: Dict[str, object], source: str,
            V=None, F=None) -> ED.EdgeSet:
    """Geometric ids (the recipe of edgedetect._finish) and the EdgeSet. Order: level, then start point."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    diag = float(np.linalg.norm(hi - lo))
    keyed = []
    for c in chains:
        s, e = ED._qkey(c.points[0], lo, diag), ED._qkey(c.points[-1], lo, diag)
        keyed.append(((int(c.extra["level"]), s, e, round(c.length / diag, 6), len(c.points)), c))
    keyed.sort(key=lambda kc: kc[0])
    seen: Dict[str, int] = {}
    out = []
    for key, c in keyed:
        mid = ED._arc_point(c.closed_points(), 0.5)
        h = hashlib.sha1(repr((c.kind, c.closed, key[1], key[2], ED._qkey(mid, lo, diag, 1e-4),
                               round(c.length / diag, 4))).encode()).hexdigest()[:10]
        cid = "SE-{}".format(h)
        if cid in seen:
            seen[cid] += 1
            cid = "{}.{}".format(cid, seen[cid])
        else:
            seen[cid] = 0
        c.id = cid
        out.append(c)
    stats["chains"] = len(out)
    stats["by_kind"] = {KIND: len(out)} if out else {}
    stats["closed"] = sum(1 for c in out if c.closed)
    stats["open"] = sum(1 for c in out if not c.closed)
    es = ED.EdgeSet(out, diag, (tuple(map(float, lo)), tuple(map(float, hi))), params, stats, source)
    if V is not None and F is not None:
        es.V, es.F = np.asarray(V, float), np.asarray(F, np.int64)
        es.face_group = np.zeros(len(es.F), np.int64)
    return es


def _end_gaps(chains: List[ED.EdgeChain]) -> None:
    """Per open chain: the straight distance from each end to the nearest other open end of the same level."""
    by: Dict[int, List[Tuple[ED.EdgeChain, int]]] = {}
    for c in chains:
        if not c.closed:
            by.setdefault(int(c.extra["level"]), []).extend([(c, 0), (c, 1)])
    for ends in by.values():
        P = np.array([c.points[0] if e == 0 else c.points[-1] for c, e in ends])
        for k, (c, e) in enumerate(ends):
            d = np.linalg.norm(P - P[k], axis=1)
            d[k] = np.inf
            gaps = c.extra.setdefault("end_gap_mm", [None, None])
            gaps[e] = round(float(d.min()), 6) if np.isfinite(d.min()) else None


def _plan(n: np.ndarray) -> bool:
    return abs(float(n[2])) >= math.cos(math.radians(ED.Params().top_deg))


# ---------------------------------------------------------------- point cloud
def support_radius(field, sample: int = 2000) -> float:
    """The median distance from a sample to its k_eval-th nearest sample (itself counted): the neighbourhood the
    blend reads at a surface point. Measured on up to `sample` points (a fixed subset)."""
    from . import pointsdf
    P = field.points
    S = P if len(P) <= sample else P[np.random.default_rng(0).choice(len(P), sample, replace=False)]
    D, _ = pointsdf.knn(P, S, field.k_eval, field.nn)
    return float(np.median(D[:, -1]))


def resolve_coverage(field, coverage) -> Tuple[float, str]:
    """(radius mm, how it was found). No default: a number, or "support" (`support_radius`)."""
    if isinstance(coverage, str) and coverage.strip().lower() == "support":
        r = support_radius(field)
        return r, "measured: median distance to the {}th nearest sample".format(field.k_eval)
    try:
        r = float(coverage)
    except (TypeError, ValueError):
        r = float("nan")
    if not (r > 0 and math.isfinite(r)):
        raise ContourError("give coverage: the radius (mm) within which a sample must lie for the contour to count "
                           "as scanned, or 'support' (measured from the cloud); there is no default (got {!r})"
                           .format(coverage))
    return r, "given by the caller"


def project_in_plane(field, X: np.ndarray, n: np.ndarray, iterations: int, max_step: float
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Newton steps onto the zero set along the gradient projected into the plane normal to n; a step is at most
    max_step long. Returns (points, field value there, gradient there)."""
    X = np.asarray(X, float).copy()
    for _ in range(int(iterations)):
        d, G = field.distance_and_gradient(X)
        Gp = G - (G @ n)[:, None] * n
        g2 = np.sum(Gp * Gp, 1)
        step = np.where((g2 > 1e-12) & np.isfinite(d), d / np.maximum(g2, 1e-12), 0.0)[:, None] * Gp
        L = np.linalg.norm(step, axis=1)
        step *= np.minimum(1.0, max_step / np.maximum(L, 1e-300))[:, None]
        X -= step
    d, G = field.distance_and_gradient(X)
    return X, d, G


def _runs(keep: np.ndarray, closed: bool) -> List[np.ndarray]:
    """Index runs of kept vertices along a polyline; a closed one whose kept part wraps is joined over the seam."""
    n = len(keep)
    if keep.all():
        return [np.arange(n)]
    idx = np.flatnonzero(keep)
    if not len(idx):
        return []
    cut = np.flatnonzero(np.diff(idx) > 1) + 1
    runs = np.split(idx, cut)
    if closed and len(runs) > 1 and keep[0] and keep[-1]:
        runs = [np.r_[runs[-1], runs[0]]] + runs[1:-1]
    return runs


def contours_cloud(field, normal, origin=(0.0, 0.0, 0.0), *, cell: Optional[float] = None, coverage=None,
                   spacing: Optional[float] = None, offsets: Optional[Sequence[float]] = None,
                   iterations: int = 3, max_nodes: Optional[int] = None) -> ED.EdgeSet:
    """Contours of a point cloud's signed distance (a pointsdf.PointSdf) on the plane(s): see the module text.
    cell (mm) and coverage (mm or "support") are required. max_nodes: grid nodes allowed in all planes together
    (default lithocam.finestock.max_voxels())."""
    if cell is None or not (float(cell) > 0 and math.isfinite(float(cell))):
        raise ContourError("give cell (mm), the slice grid spacing; there is no default (got {!r})".format(cell))
    cell = float(cell)
    o, n, u, v = plane_frame(normal, origin)
    P = np.asarray(field.points, float)
    lo, hi = P.min(0), P.max(0)
    diag = float(np.linalg.norm(hi - lo))
    cov, cov_from = resolve_coverage(field, coverage)
    offs = levels(P, n, o, spacing, offsets)
    reach = cov + SQRT2 * cell
    a, b = (P - o) @ u, (P - o) @ v
    i0, i1 = math.floor((float(a.min()) - reach) / cell), math.ceil((float(a.max()) + reach) / cell)
    j0, j1 = math.floor((float(b.min()) - reach) / cell), math.ceil((float(b.max()) + reach) / cell)
    ni, nj = i1 - i0 + 1, j1 - j0 + 1
    if max_nodes is None:
        from . import finestock
        max_nodes = int(finestock.max_voxels())
    if ni * nj * len(offs) > max_nodes:
        raise ContourError("the slice grid has {} x {} nodes on {} planes at a {:g} mm cell, above the cap of {}; "
                           "use a larger cell or fewer planes".format(ni, nj, len(offs), cell, max_nodes))
    gu = (np.arange(i0, i1 + 1) * cell)[:, None] * u[None, :]
    gv = (np.arange(j0, j1 + 1) * cell)[:, None] * v[None, :]
    plan = _plan(n)
    chains: List[ED.EdgeChain] = []
    rows = []
    evaluated = 0
    for lev, off in enumerate(offs.tolist()):
        po = o + off * n
        G = po + gu[:, None, :] + gv[None, :, :]                       # (ni, nj, 3) nodes of this plane
        valid = field.covered(G.reshape(-1, 3), reach).reshape(ni, nj)
        S = np.zeros((ni, nj))
        if valid.any():
            S[valid] = field.signed_distance(G[valid])
            valid &= np.isfinite(S)
        evaluated += int(valid.sum())
        ij, _, polys = marching_squares(S, valid)
        traced = masked = 0.0
        n_before = len(chains)
        if len(ij):
            X0 = po + ((ij[:, 0] + i0) * cell)[:, None] * u + ((ij[:, 1] + j0) * cell)[:, None] * v
            X, d, Gr = project_in_plane(field, X0, n, iterations, cell)
            near = field.coverage(X)
            good = np.isfinite(d) & (near <= cov)
            for idx, closed in polys:
                Q, keep = X[idx], good[idx]
                full = _length(Q, closed)
                traced += full
                kept = 0.0
                made = []
                for run in _runs(keep, closed):
                    whole = closed and len(run) == len(idx)
                    R, dev, nr, cv = _dedupe(Q[run], np.abs(d[idx][run]), Gr[idx][run], near[idx][run],
                                             closed=whole, tol=QUANTUM * diag)
                    if len(R) < (3 if whole else 2):
                        continue
                    c = _chain(R, nr, whole, po, n, u, v, plan, {
                        "level": lev, "offset_mm": round(float(off), 9),
                        "plane_normal": [float(t) for t in n], "plane_origin": [float(t) for t in po],
                        "zero_dev_max_mm": float(dev.max()), "zero_dev_mean_mm": float(dev.mean()),
                        "sample_distance_max_mm": float(cv.max())})
                    kept += c.length
                    made.append(c)
                lost = max(full - kept, 0.0)
                masked += lost
                for c in made:
                    c.extra["masked_length_mm"] = round(lost, 6)       # of the traced polyline it was cut from
                chains += made
        rows.append({"level": lev, "offset_mm": float(off), "nodes_evaluated": int(valid.sum()),
                     "contours": len(chains) - n_before, "traced_length_mm": round(traced, 6),
                     "masked_length_mm": round(masked, 6)})
    _end_gaps(chains)
    params = {"contour": {"route": "cloud", "normal": [float(t) for t in n], "origin": [float(t) for t in o],
                          "spacing": None if not spacing else float(spacing),
                          "offsets": None if offsets is None else [float(t) for t in offs],
                          "cell": cell, "coverage": cov, "iterations": int(iterations)}}
    devs = [c.extra["zero_dev_max_mm"] for c in chains]
    stats = {"route": "cloud", "units": "mm", "points": int(len(P)), "cell_mm": cell, "coverage_mm": cov,
             "coverage_from": cov_from, "node_reach_mm": reach, "planes": len(offs), "levels": rows,
             "nodes_evaluated": evaluated, "grid": [int(ni), int(nj)], "iterations": int(iterations),
             "zero_dev_max_mm": max(devs) if devs else None,
             "masked_length_mm": round(sum(r["masked_length_mm"] for r in rows), 6),
             "traced_length_mm": round(sum(r["traced_length_mm"] for r in rows), 6),
             "open_scan_rule": "a vertex farther than coverage from every sample is masked; contours end there"}
    return _finish(chains, lo, hi, params, stats, "scan cloud")


# ---------------------------------------------------------------- mesh
def contours_mesh(V, F, normal, origin=(0.0, 0.0, 0.0), *, spacing: Optional[float] = None,
                  offsets: Optional[Sequence[float]] = None) -> ED.EdgeSet:
    """Contours of a triangle mesh on the plane(s) by lithocam.meshslice.slice_plane: exact edge and plane
    intersections, no cell. An open mesh gives open polylines ending on its border; nothing is masked."""
    V = np.asarray(V, float).reshape(-1, 3)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    if not len(V) or not len(F):
        raise ContourError("the mesh has no triangles")
    o, n, u, v = plane_frame(normal, origin)
    lo, hi = V.min(0), V.max(0)
    diag = float(np.linalg.norm(hi - lo))
    offs = levels(V, n, o, spacing, offsets)
    N = meshslice.vertex_normals(V, F)
    plan = _plan(n)
    chains: List[ED.EdgeChain] = []
    rows = []
    for lev, off in enumerate(offs.tolist()):
        po = o + off * n
        d = float(po @ n)
        before = len(chains)
        total = 0.0
        for Q, NR in meshslice.slice_plane(V, F, N, n, d):
            closed = len(Q) > 3 and bool(np.all(Q[0] == Q[-1]))
            if closed:
                Q, NR = Q[:-1], NR[:-1]
            Q, NR = _dedupe(Q, NR, closed=closed, tol=QUANTUM * diag)
            if len(Q) < (3 if closed else 2):
                continue
            c = _chain(Q, NR, closed, po, n, u, v, plan, {
                "level": lev, "offset_mm": round(float(off), 9), "plane_normal": [float(t) for t in n],
                "plane_origin": [float(t) for t in po], "zero_dev_max_mm": 0.0, "zero_dev_mean_mm": 0.0,
                "plane_dev_max_mm": float(np.abs(Q @ n - d).max()), "masked_length_mm": 0.0})
            total += c.length
            chains.append(c)
        rows.append({"level": lev, "offset_mm": float(off), "contours": len(chains) - before,
                     "traced_length_mm": round(total, 6), "masked_length_mm": 0.0})
    _end_gaps(chains)
    params = {"contour": {"route": "mesh", "normal": [float(t) for t in n], "origin": [float(t) for t in o],
                          "spacing": None if not spacing else float(spacing),
                          "offsets": None if offsets is None else [float(t) for t in offs]}}
    stats = {"route": "mesh", "units": "mm", "triangles": int(len(F)), "cell_mm": None, "coverage_mm": None,
             "planes": len(offs), "levels": rows, "zero_dev_max_mm": 0.0 if chains else None,
             "zero_dev_note": "vertices are edge and plane intersections of the mesh (exact by construction)",
             "masked_length_mm": 0.0, "traced_length_mm": round(sum(r["traced_length_mm"] for r in rows), 6),
             "open_scan_rule": "an open mesh gives open contours that end on its border"}
    return _finish(chains, lo, hi, params, stats, "scan mesh", V, F)


# ---------------------------------------------------------------- files and reports
def load_scan(path, voxel: float = 0.0) -> Dict[str, object]:
    """A scan file as {"route": "mesh", "V", "F"} or {"route": "cloud", "points", "normals" (or None)}; mm.
    STL, OBJ, PLY and GLB through lithocam.scanreg.load_surface (a file with faces is a mesh); other cloud formats
    (E57, LAS, XYZ, PTS, CSV, TXT) through lithocam.scanblank.stream_cloud, whose normals are then estimated by
    PointSdf. voxel (mm) downsamples a cloud read that way."""
    from pathlib import Path
    p = Path(path)
    if not p.is_file():
        raise ContourError("scan file not found: {}".format(p))
    s = p.suffix.lower()
    try:
        if s in (".stl", ".obj", ".ply", ".glb"):
            from . import scanreg
            sf = scanreg.load_surface(p)
            if sf.F is not None and len(sf.F):
                return {"route": "mesh", "V": np.asarray(sf.V, float), "F": np.asarray(sf.F, np.int64), "file": str(p)}
            return {"route": "cloud", "points": np.asarray(sf.points, float),
                    "normals": np.asarray(sf.normals, float), "file": str(p)}
        from . import scanblank
        P, _ = scanblank.stream_cloud(p, float(voxel))
    except (ValueError, OSError) as e:
        raise ContourError("scan file {}: {}".format(p.name, e)) from None
    return {"route": "cloud", "points": np.asarray(P, float), "normals": None, "file": str(p)}


def report(es: ED.EdgeSet) -> Dict[str, object]:
    """The contour result as plain data: the totals of es.stats and one row per contour (id, level, plane offset,
    closed, length, vertices, deviation from the zero set, masked length, open-end gaps)."""
    rows = []
    for c in es.chains:
        x = c.extra
        rows.append({"id": c.id, "level": x.get("level"), "offset_mm": x.get("offset_mm"), "closed": c.closed,
                     "length_mm": round(c.length, 6), "vertices": int(len(c.points)),
                     "zero_dev_max_mm": x.get("zero_dev_max_mm"), "zero_dev_mean_mm": x.get("zero_dev_mean_mm"),
                     "masked_length_mm": x.get("masked_length_mm"), "open_ends": x.get("open_ends"),
                     "end_gap_mm": x.get("end_gap_mm"), "op": c.op, "plan_section": x.get("plan_section")})
    out = {k: v for k, v in es.stats.items()}
    out["source"] = es.source
    out["contours"] = rows
    return out
