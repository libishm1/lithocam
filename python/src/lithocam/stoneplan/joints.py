# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
# Sources: Frahan.StonePack.Core/Discontinuity/{PointCloudFacetExtractor,DiscontinuitySetClusterer,FisherStats,
# OrientationMath}.cs and native/discontinuity_worker/frahan_discontinuity_worker.cpp (clean-room), with the
# 180 degree dip-direction fix (see orientation.py).
"""Joint and vein sets from a scanned point cloud.

Pipeline (the C++ worker's algorithm; include/lithocam/discontinuity.hpp is the same algorithm in C++):
  1. per-point normal and surface variation eta = l0 / (l0 + l1 + l2) by PCA over the k nearest neighbours
     (Pauly, Gross and Kobbelt 2002, doi:10.1109/VISUAL.2002.1183771);
  2. FACETS-style region growing of planar facets from the most planar seeds, gated by the axial normal angle and
     the distance band to the facet's running least-squares plane (Dewez et al. 2016,
     doi:10.5194/isprs-archives-XLI-B5-799-2016);
  3. joint sets by mean shift of the facet poles on the sphere with an axial Watson kernel exp(kappa (m.x)^2), so a
     set never splits across the equator; the number of sets is found, not preset (after the DSE set step,
     Riquelme et al. 2014, doi:10.1016/j.cageo.2014.03.014);
  4. per set: mean pole, dip and dip direction (fixed convention), facet count, point share, ISRM set spacing
     (facet offsets along the pole grouped into distinct joints; spacing = extent / joints);
  5. Fisher (1953) statistics of a set: K = (N-1)/(N-R), alpha95, angular SD 81/sqrt(K) (Butler 1992).

Units are the cloud's (mm in lithocam). The kNN uses scipy's cKDTree when scipy is present, else a numpy grid.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .orientation import axial_angle_deg, dip_dipdir, lower_hemisphere


@dataclass
class JointOptions:
    k: int = 24                    # neighbours for normals and connectivity
    max_normal_angle_deg: float = 12.0
    band_factor: float = 2.5       # plane band = factor * point spacing
    seed_eta_max: float = 0.06     # seeds only from planar points
    min_facet_points: int = 40
    bandwidth_deg: float = 15.0    # mean-shift kernel width
    merge_deg: float = 8.0         # converged modes closer than this are one set
    min_set_facets: int = 4
    min_point_share: float = 0.02  # a set must hold this share of the facet points
    fibonacci_seeds: int = 96
    max_strided_seeds: int = 160


@dataclass
class Facet:
    normal: np.ndarray             # unit lower-hemisphere pole
    centroid: np.ndarray
    dip: float
    dipdir: float
    points: np.ndarray             # indices into the cloud
    rms: float

    @property
    def count(self) -> int:
        return int(len(self.points))


@dataclass
class JointSet:
    pole: np.ndarray
    dip: float
    dipdir: float
    facets: List[int]
    point_share: float
    spacing: float                 # ISRM set spacing, cloud units (0 when the set has one joint)
    fisher: Dict[str, float] = field(default_factory=dict)


@dataclass
class JointResult:
    spacing: float                 # median nearest-neighbour point spacing
    normals: np.ndarray
    eta: np.ndarray
    facets: List[Facet]
    sets: List[JointSet]

    def summary(self) -> str:
        s = ["{} facets, {} sets (point spacing {:.3g})".format(len(self.facets), len(self.sets), self.spacing)]
        for i, j in enumerate(self.sets):
            s.append("  set {}: dip {:.1f} / dip direction {:03.0f}, {} facets, share {:.2f}, spacing {:.3g}".format(
                i + 1, j.dip, j.dipdir, len(j.facets), j.point_share, j.spacing))
        return "\n".join(s)


# ------------------------------------------------------------------ kNN
def _knn(P: np.ndarray, k: int):
    try:
        from scipy.spatial import cKDTree
        d, i = cKDTree(P).query(P, k=k + 1)
        return d[:, 1:], i[:, 1:]
    except ImportError:                                   # numpy fallback: chunked brute force
        n = len(P)
        D = np.empty((n, k))
        I = np.empty((n, k), dtype=np.int64)
        for s in range(0, n, 512):
            e = min(n, s + 512)
            d2 = ((P[s:e, None, :] - P[None, :, :]) ** 2).sum(-1)
            d2[np.arange(e - s), np.arange(s, e)] = np.inf
            j = np.argpartition(d2, k, axis=1)[:, :k]
            dd = np.take_along_axis(d2, j, 1)
            o = np.argsort(dd, axis=1)
            I[s:e] = np.take_along_axis(j, o, 1)
            D[s:e] = np.sqrt(np.take_along_axis(dd, o, 1))
        return D, I


def _smallest_eig(C: np.ndarray):
    """Batched smallest eigenpair of symmetric 3x3 matrices: (l0, vector, trace)."""
    w, v = np.linalg.eigh(C)
    return w[..., 0], v[..., :, 0], w.sum(-1)


def point_normals(P: np.ndarray, k: int = 24):
    """Per-point lower-hemisphere PCA normals, surface variation eta, the kNN table and the median point spacing."""
    P = np.asarray(P, dtype=float)
    if len(P) < k + 1:
        raise ValueError("need more than k = {} points (got {})".format(k, len(P)))
    D, I = _knn(P, k)
    spacing = float(np.median(D[:, 0]))
    nb = np.concatenate([np.arange(len(P))[:, None], I], 1)
    Q = P[nb]
    Q = Q - Q.mean(1, keepdims=True)
    C = np.einsum("nki,nkj->nij", Q, Q)
    l0, v, tr = _smallest_eig(C)
    eta = np.where(tr > 1e-300, l0 / np.maximum(tr, 1e-300), 0.0)
    flip = (v[:, 2] > 1e-12) | ((np.abs(v[:, 2]) <= 1e-12) & ((v[:, 0] < -1e-12) |
                                                              ((np.abs(v[:, 0]) <= 1e-12) & (v[:, 1] < 0))))
    v[flip] *= -1.0
    return v, eta, I, spacing


# ------------------------------------------------------------------ facets
def extract_facets(P, opt: Optional[JointOptions] = None):
    """FACETS-style planar facets. Returns (facets, normals, eta, spacing)."""
    opt = opt or JointOptions()
    P = np.asarray(P, dtype=float)
    nrm, eta, knn, spacing = point_normals(P, opt.k)
    n = len(P)
    cos_max = math.cos(math.radians(opt.max_normal_angle_deg))
    band = opt.band_factor * spacing
    order = np.lexsort((np.arange(n), eta))               # most planar first, index tie-break (total order)
    vis = np.zeros(n, dtype=bool)
    facets: List[Facet] = []
    for seed in order:
        if vis[seed] or eta[seed] > opt.seed_eta_max:
            continue
        ref = P[seed]
        fn, fc = nrm[seed].copy(), P[seed].copy()
        S = np.zeros(3)
        SS = np.zeros((3, 3))
        mc = 0
        mem: List[int] = []
        q = [int(seed)]
        vis[seed] = True
        head = since = 0
        while head < len(q):
            j = q[head]
            head += 1
            mem.append(j)
            d = P[j] - ref                                 # seed-relative covariance: translation invariant
            S += d
            SS += np.outer(d, d)
            mc += 1
            since += 1
            if since >= 64 and mc >= 16:
                c = S / mc
                l0, v, _ = _smallest_eig((SS - mc * np.outer(c, c))[None])
                fn, fc = lower_hemisphere(v[0]), ref + c
                since = 0
            for x in knn[j]:
                if vis[x] or abs(float(nrm[x] @ fn)) < cos_max or abs(float((P[x] - fc) @ fn)) > band:
                    continue
                vis[x] = True
                q.append(int(x))
        if len(mem) < opt.min_facet_points:
            continue
        idx = np.asarray(mem)
        c = P[idx].mean(0)
        Q = P[idx] - c
        _, v, _ = _smallest_eig((Q.T @ Q)[None])
        pole = lower_hemisphere(v[0])
        dip, dd = dip_dipdir(pole)
        facets.append(Facet(pole, c, dip, dd, idx, float(np.sqrt(np.mean((Q @ pole) ** 2)))))
    return facets, nrm, eta, spacing


# ------------------------------------------------------------------ sets
def _fibonacci_lower(m: int) -> np.ndarray:
    ga = math.pi * (3.0 - math.sqrt(5.0))
    out = []
    for k in range(m):
        z = 1.0 - (k + 0.5) * 2.0 / m
        r = math.sqrt(max(0.0, 1.0 - z * z))
        out.append(lower_hemisphere((r * math.cos(ga * k), r * math.sin(ga * k), z)))
    return np.asarray(out)


def _mean_shift(m: np.ndarray, poles: np.ndarray, wt: np.ndarray, kappa: float) -> np.ndarray:
    for _ in range(60):
        d = poles @ m
        w = wt * np.exp(kappa * (d * d - 1.0)) * np.where(d >= 0, 1.0, -1.0)
        s = (w[:, None] * poles).sum(0)
        L = float(np.linalg.norm(s))
        if L < 1e-12:
            break
        mn = s / L
        if axial_angle_deg(mn, m) < 0.02:
            m = mn
            break
        m = mn
    return lower_hemisphere(m)


def isrm_spacing(offsets: Sequence[float], point_spacing: float) -> float:
    """ISRM set spacing from facet offsets along the set pole: gaps larger than max(8 x median gap, 2 x point spacing)
    start a new joint; spacing = extent / number of joints (0 for fewer than two facets)."""
    o = np.sort(np.asarray(offsets, dtype=float))
    if len(o) < 2:
        return 0.0
    g = np.diff(o)
    g = g[g > 1e-9]
    thr = 2.0 * point_spacing
    if len(g):
        thr = max(8.0 * float(np.sort(g)[len(g) // 2]), 2.0 * point_spacing)
    joints = 1 + int((g > thr).sum())
    return float((o[-1] - o[0]) / joints)


def fisher_stats(vectors, p: float = 0.05) -> Dict[str, float]:
    """Fisher (1953) statistics of unit axes (n and -n the same plane): fold to the mean's hemisphere (iterated),
    resultant R, K = (N-1)/(N-R), half-apex alpha_(1-p) of the confidence cone, angular SD 81/sqrt(K)
    (port of FisherStats.cs)."""
    V = np.asarray(vectors, dtype=float).reshape(-1, 3)
    N = len(V)
    if N < 2:
        raise ValueError("Fisher statistics need at least two vectors")
    V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-300)
    m = V.mean(0)
    m /= max(float(np.linalg.norm(m)), 1e-300)
    R = 0.0
    for _ in range(10):
        s = np.where(V @ m >= 0, 1.0, -1.0)
        S = (s[:, None] * V).sum(0)
        R = float(np.linalg.norm(S))
        m2 = S / R
        conv = float(m2 @ m)
        m = m2
        if conv > 1 - 1e-12:
            break
    K = (N - 1.0) / max(N - R, 1e-300)
    cosA = 1.0 - ((N - R) / R) * ((1.0 / p) ** (1.0 / (N - 1.0)) - 1.0)
    alpha = math.degrees(math.acos(max(-1.0, min(1.0, cosA))))
    return {"N": N, "R": R, "K": K, "p": p, "alpha_deg": alpha, "angular_sd_deg": 81.0 / math.sqrt(K), "mean": m}


def cluster_sets(facets: Sequence[Facet], point_spacing: float = 0.0,
                 opt: Optional[JointOptions] = None) -> List[JointSet]:
    """Joint sets from facets: Watson mean shift (strided facet-pole seeds plus a Fibonacci grid), greedy merge of
    modes within merge_deg (kept modes are pairwise >= merge_deg apart: Lean Lithocam.JointSets.mergeKeep_separated),
    nearest-pole assignment, sets kept with >= min_set_facets facets and >= min_point_share of the facet points."""
    opt = opt or JointOptions()
    F = len(facets)
    if F == 0:
        return []
    poles = np.asarray([lower_hemisphere(f.normal) for f in facets])
    wt = np.asarray([max(1, f.count) for f in facets], dtype=float)
    sinbw = max(1e-4, math.sin(math.radians(opt.bandwidth_deg)))
    kappa = 1.0 / (sinbw * sinbw)
    stride = max(1, -(-F // opt.max_strided_seeds))
    seeds = list(poles[::stride]) + list(_fibonacci_lower(opt.fibonacci_seeds))
    modes = [_mean_shift(np.asarray(s, dtype=float), poles, wt, kappa) for s in seeds]
    kept: List[np.ndarray] = []
    for md in modes:
        if all(axial_angle_deg(md, s) >= opt.merge_deg for s in kept):
            kept.append(md)
    K = np.asarray(kept)
    asg = np.argmax(np.abs(poles @ K.T), axis=1)           # smallest axial angle
    counts = np.bincount(asg, minlength=len(K))
    pts = np.bincount(asg, weights=wt, minlength=len(K))
    total = float(wt.sum())
    sets: List[JointSet] = []
    for k in range(len(K)):
        share = float(pts[k] / total) if total > 0 else 0.0
        if counts[k] < opt.min_set_facets or (total > 0 and share < opt.min_point_share):
            continue
        idx = np.nonzero(asg == k)[0]
        sg = np.where(poles[idx] @ K[k] >= 0, 1.0, -1.0)
        pole = lower_hemisphere(((wt[idx] * sg)[:, None] * poles[idx]).sum(0))
        dip, dd = dip_dipdir(pole)
        offs = [float(facets[i].centroid @ pole) for i in idx]
        fs = fisher_stats(poles[idx]) if len(idx) >= 2 else {}
        sets.append(JointSet(pole, dip, dd, [int(i) for i in idx], share, isrm_spacing(offs, point_spacing), fs))
    sets.sort(key=lambda s: -s.point_share)
    return sets


def joint_sets(points, opt: Optional[JointOptions] = None) -> JointResult:
    """Facets and joint sets of a point cloud (N x 3)."""
    opt = opt or JointOptions()
    facets, nrm, eta, spacing = extract_facets(points, opt)
    return JointResult(spacing, nrm, eta, facets, cluster_sets(facets, spacing, opt))


def synthetic_jointed_cloud(sets=((60.0, 90.0), (30.0, 270.0)), size: float = 1000.0, spacing: float = 150.0,
                            density: float = 25.0, noise: float = 1.0, seed: int = 0) -> np.ndarray:
    """Points sampled on parallel planes of known dip / dip direction inside a cube (mm). For tests and examples:
    no field data. Each set gets planes every `spacing` through the cube centre; points every ~`density` mm."""
    rng = np.random.default_rng(seed)
    c = np.full(3, size / 2.0)
    out = []
    for dip, dd in sets:
        n = -normal_pole_up(dip, dd)
        a = np.cross(n, [0, 0, 1.0]) if abs(n[2]) < 0.9 else np.cross(n, [1.0, 0, 0])
        a /= np.linalg.norm(a)
        b = np.cross(n, a)
        m = int(size / density)
        u, v = np.meshgrid(np.linspace(-size, size, 2 * m), np.linspace(-size, size, 2 * m))
        for off in np.arange(-size, size + 1e-9, spacing):
            Q = c + off * n + u.reshape(-1, 1) * a + v.reshape(-1, 1) * b
            Q = Q[np.all((Q >= 0) & (Q <= size), axis=1)]
            Q = Q + rng.normal(0.0, noise, Q.shape)
            out.append(Q)
    return np.concatenate(out, 0)


def normal_pole_up(dip: float, dipdir: float) -> np.ndarray:
    """Upward unit normal of a plane (horizontal part along the dip direction)."""
    d, a = math.radians(dip), math.radians(dipdir)
    return np.array([math.sin(d) * math.sin(a), math.sin(d) * math.cos(a), math.cos(d)])
