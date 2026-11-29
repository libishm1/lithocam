# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Health report of a scanned mesh: what is wrong with it as the boundary of a solid, measured, nothing changed.

    rep = health_report(V, F)            # mm
    rep.watertight, rep.volume_mm3, rep.as_dict()

What is measured, and how:
- counts: vertices, faces, vertices no face uses;
- components: faces joined across shared edges; per component the face count, area, box diagonal and whether it is
  closed;
- open boundary loops: chains of edges with one face; per loop the edge count, length, the least-squares plane and
  the largest distance of the loop from it; `near_planar` when that distance is at most `planar_rel` times the loop's
  box diagonal (a method threshold, stated in the report). A large near-planar loop is the usual open underside;
- non-manifold edges (more than two faces) and non-manifold vertices (the faces around the vertex form more than one
  fan across manifold edges);
- duplicate faces (same three vertices, either winding), degenerate faces (a repeated vertex, or area at most
  `area_rel` times the squared mean edge);
- orientation: edges walked the same way by both faces (inconsistent); per closed component the sign of the volume
  (negative = inside out, flipped);
- self-intersections: face pairs that share no vertex, whose boxes meet, where an edge of one properly crosses the
  other. Exact on every candidate pair up to `max_pairs`; above that a seeded random sample of `max_pairs` pairs is
  tested and the report says so. Coplanar overlaps are not detected;
- noise: per interior vertex the distance along its normal from the mean of its neighbours (the umbrella offset).
  It includes the true curvature at the scale of one edge, so it is an upper bound of the scan noise at that scale;
  reported as median, RMS and 95th percentile, also relative to the mean edge;
- watertight: no boundary edge, no non-manifold edge or vertex, consistent orientation; volume when watertight.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import List, Optional

import numpy as np

from . import _geom as G


@dataclass
class LoopInfo:
    edges: int
    length_mm: float
    centroid: List[float]
    normal: List[float]
    plane_rms_mm: float
    plane_max_mm: float
    diag_mm: float
    near_planar: bool


@dataclass
class ComponentInfo:
    faces: int
    area_mm2: float
    diag_mm: float
    closed: bool
    volume_mm3: Optional[float]


@dataclass
class HealthReport:
    vertices: int
    faces: int
    unused_vertices: int
    mean_edge_mm: float
    components: List[ComponentInfo]
    boundary_edges: int
    loops: List[LoopInfo]
    nonmanifold_edges: int
    nonmanifold_vertices: int
    duplicate_faces: int
    degenerate_faces: int
    inconsistent_edges: int
    flipped_components: int
    self_intersecting_pairs: int
    self_intersection_method: str
    noise: dict
    watertight: bool
    volume_mm3: Optional[float]
    thresholds: dict = field(default_factory=dict)
    manifold3d: Optional[str] = None

    def as_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        bits = ["{} faces, {} components".format(self.faces, len(self.components))]
        bits.append("{} open loops".format(len(self.loops)) if self.loops else "no open loops")
        for name, n in (("non-manifold edges", self.nonmanifold_edges), ("non-manifold vertices", self.nonmanifold_vertices),
                        ("duplicate faces", self.duplicate_faces), ("degenerate faces", self.degenerate_faces),
                        ("inconsistent edges", self.inconsistent_edges), ("flipped components", self.flipped_components),
                        ("self-intersecting pairs", self.self_intersecting_pairs)):
            if n:
                bits.append("{} {}".format(n, name))
        bits.append("watertight" if self.watertight else "not watertight")
        if self.volume_mm3 is not None:
            bits.append("volume {:.4g} mm3".format(self.volume_mm3))
        return "; ".join(bits)


def _nonmanifold_vertices(V, F, et: G.EdgeTable) -> int:
    """Vertices whose incident faces form more than one fan across manifold edges."""
    nF = len(F)
    corner_v = F.reshape(-1)                         # corner id = 3 f + k
    pairs = []
    two = np.nonzero(et.count == 2)[0]
    s = et.starts[two]
    h1, h2 = et.order[s], et.order[s + 1]
    for ha, hb in ((h1, h2),):
        fa, ka = ha // 3, ha % 3
        fb, kb = hb // 3, hb % 3
        # edge endpoints of half-edge a: corners (fa, ka) and (fa, ka+1); join corners with the same vertex
        ca0, ca1 = 3 * fa + ka, 3 * fa + (ka + 1) % 3
        cb0, cb1 = 3 * fb + kb, 3 * fb + (kb + 1) % 3
        for x in (ca0, ca1):
            for y in (cb0, cb1):
                m = corner_v[x] == corner_v[y]
                pairs.append(np.stack([x[m], y[m]], axis=1))
    P = np.concatenate(pairs) if pairs else np.zeros((0, 2), np.int64)
    lab = G.components(3 * nF, P)
    fans = np.unique(np.stack([corner_v, lab], axis=1), axis=0)
    per_v = np.bincount(fans[:, 0], minlength=len(V))
    return int((per_v > 1).sum())


def noise_estimate(V, F, et: Optional[G.EdgeTable] = None) -> dict:
    et = et or G.edge_table(F)
    E = et.edges
    nb_sum = np.zeros_like(V)
    nb_cnt = np.zeros(len(V))
    np.add.at(nb_sum, E[:, 0], V[E[:, 1]])
    np.add.at(nb_sum, E[:, 1], V[E[:, 0]])
    np.add.at(nb_cnt, E[:, 0], 1)
    np.add.at(nb_cnt, E[:, 1], 1)
    bverts = np.unique(E[et.count != 2].reshape(-1))
    interior = nb_cnt > 0
    interior[bverts] = False
    Nv = G.vertex_normals(V, F)
    idx = np.nonzero(interior)[0]
    me = G.mean_edge(V, F)
    if len(idx) == 0:
        return {"vertices_used": 0, "median_mm": None, "rms_mm": None, "p95_mm": None, "mean_edge_mm": me}
    d = np.abs(np.einsum("ij,ij->i", V[idx] - nb_sum[idx] / nb_cnt[idx, None], Nv[idx]))
    med, rms, p95 = float(np.median(d)), float(np.sqrt(np.mean(d * d))), float(np.percentile(d, 95))
    return {"vertices_used": int(len(idx)), "median_mm": med, "rms_mm": rms, "p95_mm": p95, "mean_edge_mm": me,
            "median_over_mean_edge": med / me if me > 0 else None,
            "method": "umbrella offset along the vertex normal; includes curvature at the edge scale (upper bound)"}


def self_intersections(V, F, max_pairs: int = 2_000_000, seed: int = 0, only=None):
    """(number of crossing pairs found, method text, crossing pairs array)."""
    pairs, raw = G.candidate_face_pairs(V, F, only=only, max_pairs=50 * max_pairs)
    n = len(pairs)
    if n > max_pairs:
        rng = np.random.default_rng(seed)
        pick = np.sort(rng.choice(n, size=max_pairs, replace=False))
        hit = G.triangle_pairs_cross(V, F, pairs[pick])
        found = pairs[pick][hit]
        return int(len(found)), "sampled: {} of {} candidate pairs (seed {}); coplanar overlaps not detected".format(
            max_pairs, n, seed), found
    hit = np.zeros(0, bool)
    out = []
    for i in range(0, n, 500_000):
        h = G.triangle_pairs_cross(V, F, pairs[i:i + 500_000])
        out.append(pairs[i:i + 500_000][h])
    found = np.concatenate(out) if out else np.zeros((0, 2), np.int64)
    return int(len(found)), "exact on all {} candidate pairs; coplanar overlaps not detected".format(n), found


def loop_info(V, loop, planar_rel: float) -> LoopInfo:
    P = V[loop]
    c, n, rms, mx = G.fit_plane(P)
    seg = np.linalg.norm(P - np.roll(P, -1, axis=0), axis=1)
    diag = G.bbox_diag(P)
    return LoopInfo(int(len(loop)), float(seg.sum()), c.tolist(), n.tolist(), rms, mx, diag,
                    bool(mx <= planar_rel * diag))


class HealthRefused(ValueError):
    """Codes: EMPTY, NON_FINITE, FORMAT."""

    def __init__(self, code: str, message: str):
        super().__init__("{}: {}".format(code, message))
        self.code = code
        self.message = message


def health_report(V, F, planar_rel: float = 0.02, area_rel: float = 1e-10, max_pairs: int = 2_000_000,
                  seed: int = 0) -> HealthReport:
    Va, Fa = np.asarray(V, dtype=np.float64), np.asarray(F)
    if Va.size == 0 or Fa.size == 0:
        raise HealthRefused("EMPTY", "the mesh has no vertices or no faces")
    if not np.all(np.isfinite(Va)):
        raise HealthRefused("NON_FINITE", "the mesh has non-finite coordinates")
    try:
        V, F = G.as_mesh(Va, Fa)
    except ValueError as e:
        raise HealthRefused("FORMAT", str(e))
    used = np.zeros(len(V), dtype=bool)
    used[F.reshape(-1)] = True
    me = G.mean_edge(V, F)
    et = G.edge_table(F)
    # degenerate and duplicate faces
    rep_idx = (F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 0] == F[:, 2])
    _, ar = G.face_normals(V, F)
    degenerate = rep_idx | (ar <= area_rel * me * me)
    sf = np.sort(F, axis=1)
    _, first, cnt = np.unique(sf, axis=0, return_index=True, return_counts=True)
    duplicates = int(len(F) - len(first))
    # edges
    boundary = int((et.count == 1).sum())
    nm_edges = int((et.count > 2).sum())
    two = et.count == 2
    inconsistent = int((two & (et.forward != 1)).sum())
    nm_verts = _nonmanifold_vertices(V, F, et)
    # components
    lab = G.face_components(F, et)
    comps = []
    flipped = 0
    for c in range(int(lab.max()) + 1 if len(lab) else 0):
        fi = np.nonzero(lab == c)[0]
        sub = F[fi]
        e2 = G.edge_table(sub)
        closed = bool(np.all(e2.count == 2) and np.all(e2.forward == 1))
        vol = G.signed_volume(V, sub) if closed else None
        if closed and vol < 0:
            flipped += 1
        vv = V[np.unique(sub)]
        comps.append(ComponentInfo(int(len(fi)), float(ar[fi].sum()), G.bbox_diag(vv), closed, vol))
    comps.sort(key=lambda c: -c.faces)
    loops = [loop_info(V, L, planar_rel) for L in G.boundary_loops(F, et)]
    loops.sort(key=lambda L: -L.length_mm)
    nsi, method, _ = self_intersections(V, F, max_pairs=max_pairs, seed=seed)
    watertight = boundary == 0 and nm_edges == 0 and nm_verts == 0 and inconsistent == 0
    vol = G.signed_volume(V, F) if watertight else None
    mf_status = None
    try:
        import manifold3d as mf
        if watertight and not degenerate.any():
            m = mf.Manifold(mf.Mesh(vert_properties=V.astype(np.float32), tri_verts=F.astype(np.uint32)))
            mf_status = str(m.status())
    except ImportError:
        mf_status = "manifold3d not installed: no second check"
    except Exception as e:                                    # a mesh manifold3d rejects is a finding, not a crash
        mf_status = "manifold3d rejected the mesh: {}".format(e)
    return HealthReport(
        vertices=int(len(V)), faces=int(len(F)), unused_vertices=int((~used).sum()), mean_edge_mm=me,
        components=comps, boundary_edges=boundary, loops=loops, nonmanifold_edges=nm_edges,
        nonmanifold_vertices=nm_verts, duplicate_faces=duplicates, degenerate_faces=int(degenerate.sum()),
        inconsistent_edges=inconsistent, flipped_components=flipped, self_intersecting_pairs=nsi,
        self_intersection_method=method, noise=noise_estimate(V, F, et), watertight=watertight, volume_mm3=vol,
        thresholds={"planar_rel": planar_rel, "area_rel": area_rel, "max_pairs": max_pairs, "seed": seed},
        manifold3d=mf_status)
