# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Clean reimplementation of an idea: the plane-slicing pass generator of the ROS-Industrial "bezier" grinding planner
# (Institut Maupertuis; F. Lasson, K. Bollore, P. L. Sow, V. Lamoine; github.com/ros-industrial-attic/bezier,
# src/bezier_library.cpp and src/surfacing.cpp at 834917c; package.xml licence "BSD", no LICENSE file). No bezier
# code is copied: the method below is re-derived from its description, and its known faults are fixed (noted inline).
"""Tool passes on an arbitrary triangle mesh by slicing it with parallel planes.

lithocam's polish.surface_passes and studio.cam.surfacing5 project straight lanes along one `up` direction, so the
patch must be a height field in that direction. Slicing the mesh itself has no such limit: a pass is the intersection
of the mesh with a plane, so walls, overhangs and closed scans of a carved part all get passes. Use: polishing,
grinding and sanding passes on scanned or carved stone.

Method:
  1. weld the triangle soup to indexed vertices; area-weighted vertex normals;
  2. global normal = area-weighted mean face normal (bezier fits a RANSAC plane whose inlier threshold is the
     bounding-box size, so every point is an inlier and the first random triple wins; the mean normal is
     deterministic). The slicing direction u is perpendicular to it (given, or the axis least aligned with it);
  3. plane offsets every `stepover` (at most) across the extent of the mesh along u, centred, exact count (bezier
     adds planes by a +1 'FIXME' loop and can miss or overshoot the ends);
  4. each plane cuts the mesh: every triangle whose vertices change sign gives one segment between two edge points;
     edge points are keyed by their edge, so segments chain exactly into polylines. A plane may give several
     polylines (holes, separate islands); bezier stops with 'mesh has a hole. Not implemented yet';
  5. normals at the edge points interpolate the vertex normals; points are resampled every `step` along the polyline;
  6. every pass runs along t = u x n_global (or its reverse on alternate planes, zigzag), as bezier's
     harmonizeLineOrientation does; `region` (a callable on points) splits passes, as polish.surface_passes does.

Output: [(points (k,3), normals (k,3))] in the format of polish.surface_passes, so polish.passes_to_moves,
polish.predict_removal and polish.coverage take it unchanged. `frames` gives orthonormal tool frames (z = -normal,
x along the travel projected off z; bezier leaves x unprojected, so its rotation matrices are not orthonormal).
`tool_moves` turns the passes into studio cutter-location moves (kind, tip mm, tool axis) with a lead angle: the
studio step `slice_passes` (studio/cam.py, studio/catalog.py).

`excess_mask` is a region rule for scan-to-rework: a sample is reworked only where the scan lies outside the design
by more than `min_excess` and the scan and design normals agree within `max_angle_deg` (where they disagree the
distance is a registration or scan artefact, not material). One reading of a published angle criterion; not verified
against its source.
"""
from __future__ import annotations

import math
from typing import Callable, List, Optional, Tuple

import numpy as np

Pass = Tuple[np.ndarray, np.ndarray]


def weld(tris: np.ndarray, tol: float = 1e-9) -> Tuple[np.ndarray, np.ndarray]:
    """(V (n,3), F (m,3)) from a triangle soup (m,3,3); vertices closer than `tol` merge (grid rounding)."""
    T = np.asarray(tris, dtype=float).reshape(-1, 3)
    key = np.round(T / max(tol, 1e-12)).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    V = T[first]
    F = np.asarray(inv).reshape(-1, 3)
    keep = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    return V, F[keep]


def face_normals(V, F) -> Tuple[np.ndarray, np.ndarray]:
    """Unit face normals and face areas."""
    c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    a = np.linalg.norm(c, axis=1)
    return c / np.maximum(a, 1e-300)[:, None], 0.5 * a


def vertex_normals(V, F) -> np.ndarray:
    """Area-weighted vertex normals."""
    c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])     # |c| = 2 area: area weighting
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], c)
    return N / np.maximum(np.linalg.norm(N, axis=1), 1e-300)[:, None]


def global_normal(V, F) -> np.ndarray:
    """Area-weighted mean face normal; raises on a closed or symmetric mesh (no dominant normal)."""
    n, a = face_normals(V, F)
    g = (n * a[:, None]).sum(0)
    L = np.linalg.norm(g)
    if L < 1e-12:
        raise ValueError("the mesh has no dominant normal (closed or symmetric): give the slicing direction")
    return g / L


def perpendicular(n: np.ndarray) -> np.ndarray:
    """A unit vector perpendicular to n: the coordinate axis least aligned with n, made orthogonal. (bezier's
    (n_z, 0, -n_x) is the zero vector when n is along y.)"""
    n = np.asarray(n, float) / np.linalg.norm(n)
    e = np.eye(3)[int(np.argmin(np.abs(n)))]
    u = e - n * (e @ n)
    return u / np.linalg.norm(u)


def slice_plane(V, F, N, u, d) -> List[Pass]:
    """Polylines of the mesh cut by the plane u . x = d, each with interpolated unit normals."""
    s = V @ u - d
    pos = s >= 0.0                                     # a vertex on the plane counts as positive (no degeneracy)
    P = pos[F]
    mixed = P.any(1) & ~P.all(1)
    edges = {}                                         # (i, j) with i < j -> point index
    pts, nrm = [], []
    adj = {}

    def edge_point(i, j):
        k = (i, j) if i < j else (j, i)
        if k not in edges:
            t = s[k[0]] / (s[k[0]] - s[k[1]])
            pts.append(V[k[0]] + t * (V[k[1]] - V[k[0]]))
            n = N[k[0]] + t * (N[k[1]] - N[k[0]])
            nrm.append(n / max(np.linalg.norm(n), 1e-300))
            edges[k] = len(pts) - 1
        return edges[k]

    for f in F[mixed]:
        e = [edge_point(f[a], f[b]) for a, b in ((0, 1), (1, 2), (2, 0)) if pos[f[a]] != pos[f[b]]]
        if len(e) != 2 or e[0] == e[1]:
            continue
        adj.setdefault(e[0], []).append(e[1])
        adj.setdefault(e[1], []).append(e[0])
    if not adj:
        return []
    pts, nrm = np.asarray(pts), np.asarray(nrm)
    seen, out = set(), []
    starts = [k for k, v in adj.items() if len(v) == 1] + list(adj)   # open chains first, then loops
    for s0 in starts:
        if s0 in seen:
            continue
        chain, prev, cur = [s0], None, s0
        seen.add(s0)
        while True:
            nxt = [k for k in adj[cur] if k != prev and k not in seen]
            if not nxt:
                if len(chain) > 2 and s0 in adj[cur] and prev is not None:
                    chain.append(s0)                   # closed loop
                break
            prev, cur = cur, nxt[0]
            seen.add(cur)
            chain.append(cur)
        if len(chain) >= 2:
            out.append((pts[chain], nrm[chain]))
    return out


def resample(P, N, step: float) -> Pass:
    """Points every `step` along the polyline (ends kept), normals interpolated and renormalised."""
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    if s[-1] <= 0:
        return P[:1], N[:1]
    q = np.linspace(0.0, s[-1], max(2, int(math.ceil(s[-1] / step)) + 1))
    Pq = np.stack([np.interp(q, s, P[:, j]) for j in range(3)], 1)
    Nq = np.stack([np.interp(q, s, N[:, j]) for j in range(3)], 1)
    return Pq, Nq / np.linalg.norm(Nq, axis=1, keepdims=True)


def slice_offsets(V, u, stepover: float) -> np.ndarray:
    """Plane offsets across the mesh along u: n = ceil(extent / stepover) planes at the centres of n equal bands,
    so the spacing is at most `stepover` and no band edge is farther than spacing / 2 from a plane."""
    if stepover <= 0:
        raise ValueError("stepover must be positive")
    p = V @ u
    lo, hi = float(p.min()), float(p.max())
    n = max(1, int(math.ceil((hi - lo) / stepover)))
    return lo + (np.arange(n) + 0.5) * (hi - lo) / n


def slice_passes(tris, *, stepover: float, step: float = 0.0, direction=None, normal=None, zigzag: bool = True,
                 region: Optional[Callable[[np.ndarray], np.ndarray]] = None, weld_tol: float = 1e-6
                 ) -> List[Pass]:
    """Passes [(points, normals)] over a triangle soup `tris` (m,3,3) by parallel plane slices.

    stepover: plane spacing (mm, along `direction`); step: point spacing along a pass (0 = stepover / 4);
    direction: plane normal u (default: perpendicular to the global normal); normal: the global normal (default:
    area-weighted mean); zigzag: alternate the travel direction plane to plane; region: f(points) -> bool mask."""
    V, F = weld(tris, weld_tol)
    if len(F) == 0:
        return []
    N = vertex_normals(V, F)
    g = global_normal(V, F) if normal is None else np.asarray(normal, float) / np.linalg.norm(normal)
    u = perpendicular(g) if direction is None else np.asarray(direction, float) / np.linalg.norm(direction)
    t_ref = np.cross(u, g)
    if np.linalg.norm(t_ref) < 1e-9:
        raise ValueError("the slicing direction is parallel to the global normal")
    t_ref /= np.linalg.norm(t_ref)
    ds = float(step) if step and step > 0 else stepover / 4.0
    out: List[Pass] = []
    lanes = 0                                          # non-empty planes so far (zigzag parity per plane, not pass)
    for d in slice_offsets(V, u, stepover):
        lane = []
        for P, Nn in slice_plane(V, F, N, u, d):
            if float((P[-1] - P[0]) @ t_ref) < 0:     # harmonise: every pass along t_ref
                P, Nn = P[::-1], Nn[::-1]
            lane.append(resample(P, Nn, ds))
        if not lane:
            continue
        lane.sort(key=lambda pn: float(pn[0][0] @ t_ref))
        if zigzag and lanes % 2 == 1:
            lane = [(P[::-1], Nn[::-1]) for P, Nn in reversed(lane)]
        lanes += 1
        if region is not None:
            kept = []
            for P, Nn in lane:
                kept += _runs(P, Nn, np.asarray(region(P), bool))
            lane = kept
        out += [pn for pn in lane if len(pn[0]) >= 2]
    return out


def _runs(P, N, m) -> List[Pass]:
    out, i, n = [], 0, len(m)
    while i < n:
        if not m[i]:
            i += 1
            continue
        j = i
        while j < n and m[j]:
            j += 1
        out.append((P[i:j], N[i:j]))
        i = j
    return out


def frames(P, N, lean_deg: float = 0.0) -> np.ndarray:
    """(k,4,4) orthonormal tool frames along a pass: z = -normal (into the surface), x = travel projected off z,
    y = z x x; `lean_deg` tilts the tool about its y axis."""
    P, N = np.asarray(P, float), np.asarray(N, float)
    t = np.gradient(P, axis=0) if len(P) > 1 else np.array([[1.0, 0.0, 0.0]])
    z = -N
    x = t - z * np.sum(t * z, axis=1, keepdims=True)
    bad = np.linalg.norm(x, axis=1) < 1e-12
    if bad.any():
        x[bad] = np.array([perpendicular(v) for v in z[bad]])
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.cross(z, x)
    T = np.zeros((len(P), 4, 4))
    T[:, :3, 0], T[:, :3, 1], T[:, :3, 2], T[:, :3, 3], T[:, 3, 3] = x, y, z, P, 1.0
    if lean_deg:
        a = math.radians(lean_deg)
        Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        T[:, :3, :3] = T[:, :3, :3] @ Ry
    return T


def excess_mask(signed_dist, n_scan, n_design, *, min_excess: float, max_angle_deg: float) -> np.ndarray:
    """Rework where the scan is outside the design by more than min_excess (signed distance +, as lithocam.surfcompare
    signs it) and the scan and design normals agree within max_angle_deg."""
    d = np.asarray(signed_dist, float)
    a, b = np.asarray(n_scan, float), np.asarray(n_design, float)
    c = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return (d > min_excess) & (c >= math.cos(math.radians(max_angle_deg)))


# ---------------------------------------------------------------- studio moves (step "slice_passes")
def lead_axes(P, N, lead_deg: float) -> np.ndarray:
    """Tool axes (tip to holder) along a pass: the surface normal leaned back against the travel by `lead_deg`
    (the same rule as studio.cam.surfacing5; a negative lead pushes)."""
    P, N = np.asarray(P, float), np.asarray(N, float)
    if not lead_deg or len(P) < 2:
        return N.copy()
    lam = math.radians(lead_deg)
    f = np.gradient(P, axis=0)
    f = f - N * np.sum(f * N, axis=1, keepdims=True)
    nf = np.linalg.norm(f, axis=1, keepdims=True)
    A = np.where(nf > 1e-9, math.cos(lam) * N - math.sin(lam) * f / np.maximum(nf, 1e-300), N)
    return A / np.linalg.norm(A, axis=1, keepdims=True)


def limit_axis_rate(A: np.ndarray, P: np.ndarray, rate_deg_per_mm: float) -> np.ndarray:
    """Turn the axis at most `rate_deg_per_mm` per mm of travel, forward then backward along the pass (the contact
    points stay; a sudden normal change, such as an edge of the part, is spread over a length the robot can follow).
    The rule of studio.cam._limit_axis_rate."""
    rate = math.radians(rate_deg_per_mm)
    if rate <= 0 or len(A) < 2:
        return A
    A = np.array(A, float)
    ds = np.r_[0.0, np.linalg.norm(np.diff(P, axis=0), axis=1)]
    for fwd in (True, False):
        order = range(1, len(A)) if fwd else range(len(A) - 2, -1, -1)
        for k in order:
            j = k - 1 if fwd else k + 1
            lim = rate * max(ds[k] if fwd else ds[j], 1e-6)
            c = float(np.clip(A[k] @ A[j], -1.0, 1.0))
            if math.acos(c) > lim:
                w = A[k] - A[j] * c
                w /= max(np.linalg.norm(w), 1e-12)
                A[k] = math.cos(lim) * A[j] + math.sin(lim) * w
    return A


def _parse_direction(direction):
    if direction is None or (isinstance(direction, str) and direction.strip().lower() in ("", "auto")):
        return None
    if isinstance(direction, str):
        s = direction.strip().lower()
        if s in ("x", "y", "z"):
            return np.eye(3)["xyz".index(s)]
        v = [float(t) for t in s.replace(";", ",").split(",") if t.strip()]
        if len(v) != 3:
            raise ValueError("direction is auto, x, y, z or 'a,b,c' (got '{}')".format(direction))
        return np.asarray(v, float)
    return np.asarray(direction, float)


def _parse_region(region):
    """None, a callable, or text 'xmin,ymin,zmin,xmax,ymax,zmax' (mm) -> a points -> mask callable."""
    if region is None or callable(region):
        return region
    s = str(region).strip()
    if not s:
        return None
    v = [float(t) for t in s.replace(";", ",").split(",") if t.strip()]
    if len(v) != 6:
        raise ValueError("region is 'xmin,ymin,zmin,xmax,ymax,zmax' mm (got '{}')".format(region))
    lo, hi = np.asarray(v[:3]), np.asarray(v[3:])
    return lambda P: np.all((P >= lo) & (P <= hi), axis=1)


def tool_moves(tris, *, stepover: float = 10.0, step: float = 0.0, direction="auto", lead: float = 0.0,
               zigzag: bool = True, allowance: float = 0.0, axis_rate: float = 2.0, flip_normals: bool = False,
               region=None, clear_z: float, entry_height: float = 5.0, **_) -> list:
    """Studio cutter-location moves (kind, tip point mm, tool axis tip -> holder) for plane-slice passes.

    Per pass: rapid to the clearance height over the start, rapid to `entry_height` above the start along the tool
    axis, plunge onto the surface, feed along the pass, retreat along the tool axis, rapid up to the clearance height.
    The tool axis is the surface normal leaned back against the travel by `lead` (deg), then limited to `axis_rate`
    deg per mm of travel. `allowance` offsets the tip along the normal. Normals follow the triangle winding (outward
    for a consistently oriented closed mesh); `flip_normals` reverses them. The links are not checked against the part
    here: the robot planner checks the cell for collisions, and a link over an overhang needs a clearance that clears
    it."""
    u = _parse_direction(direction)
    passes = slice_passes(tris, stepover=float(stepover), step=float(step or 0.0), direction=u,
                          zigzag=bool(zigzag), region=_parse_region(region))
    zax = np.array([0.0, 0.0, 1.0])
    moves: list = []
    for P, N in passes:
        if len(P) < 2:
            continue
        N = -N if flip_normals else N
        A = limit_axis_rate(lead_axes(P, N, float(lead)), P, float(axis_rate))
        tips = P + N * float(allowance)
        moves.append(("rapid", np.array([tips[0, 0], tips[0, 1], clear_z]), zax))
        moves.append(("rapid", tips[0] + A[0] * entry_height, A[0]))
        moves.append(("plunge", tips[0], A[0]))
        moves += [("feed", t, a) for t, a in zip(tips[1:], A[1:])]
        moves.append(("rapid", tips[-1] + A[-1] * entry_height, A[-1]))
        moves.append(("rapid", np.array([tips[-1, 0], tips[-1, 1], clear_z]), zax))
    return moves
