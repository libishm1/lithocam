# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
# Ported parts: roughness segmentation (Frahan.StonePack.GH/Kintsugi/FacetMatchComponent.cs 1096-1342), outer loop
# and holes (Frahan.StonePack.Core/Masonry/Geometry/MeshPlanarPolygonExtractor.cs 45-204), cuboid block frame
# (Frahan.StonePack.Core/Discontinuity/CuboidFrameFit.cs 60-292 with the Horn solver of
# Masonry/Geometry/RigidTransformRecovery.cs 205-255) and stable resting faces (idea of Masonry/Nbo/StoneShape.cs).
# Clean-room from the papers (no third-party source read): variational shape approximation (Cohen-Steiner, Alliez,
# Desbrun 2004) and the shape diameter function (Shapira, Shamir, Cohen-Or 2008). Primitive fits are new.
"""Mesh segmentation into selectable face groups, with a primitive label per group (numpy; manifold3d optional).

    seg = segment(V, F)                              # crease-bounded groups (lithocam.edgedetect) + primitive labels
    seg = segment(V, F, method="vsa", k=6)           # planar proxies, variational shape approximation
    seg = segment(V, F, method="roughness")          # rough split faces vs sawn / smooth faces on scanned stone
    seg = segment(V, F, method="sdf")                # thick and thin parts by the shape diameter function
    for g in seg.groups: print(g.id, g.kind, g.area, g.primitive)
    hit = edgeselect.pick_group(seg.es, eye, ray)    # seg.es is an edgedetect.EdgeSet: picking, growing, saved
    sel = edgeselect.make_selection(seg.es, [hit.id], op="disc_cut")   # selections and the operation table work
    poly = group_polygons(seg, hit.id)               # outer loop + holes in the group's plane
    frame = block_frame(seg)                         # cut-plane normals of a roughly cuboid blank
    rest = rest_faces(V, F)                          # stable resting faces of an irregular blank

Methods (`segment(method=...)`):

- `crease`: the face groups of lithocam.edgedetect (regions bounded by convex, concave and border chains).
- `vsa`: planar proxies by variational shape approximation with the L2,1 metric (Cohen-Steiner, Alliez and Desbrun
  2004, ACM TOG 23(3) 905-914). Lloyd iterations of a flooding E-step (a global priority queue keyed by the L2,1 error
  of a face against each proxy, seeded at each region's best face) and an M-step (area-weighted mean normal and
  centroid). Proxies are inserted one at a time at the worst face of the region with the largest error, until `k`
  proxies or until every proxy's largest vertex distance from its plane is at most `tol` (fraction of the diagonal);
  then adjacent proxies whose union still meets `tol` are merged. Each group states its L2,1 error per area and its
  largest plane distance.
- `roughness`: Frahan's scan segmentation. Per face the area-weighted normal dispersion 1 - |sum A n| / sum A over
  the faces within `radius_factor * sqrt(total area)` (breadth-first over face adjacency, at most 80 faces), one ring
  mean, an area-weighted 64-bin Otsu threshold with escalation when one rough component exceeds 30 % of the area, and a
  second lower Otsu over the smooth class (true skin). The default `radius_factor` 0.02 was MEASURED on fracture
  fragments (Frahan FB 00002 sweep: chip fracture region Jaccard 0.65 at 0.02; 0.05 fattened the host blob), not on
  quarry blocks. Rough faces form one group per connected component; the smooth faces are split where the crease
  angle reaches `crease_deg` (an addition: Frahan kept only the rough components). Frahan's measure also scores
  the band along a sharp arris above a split face; `measure="tensor"` (an addition, the default) does not, and
  `min_rough_frac` demotes rough components as small as a corner. Otsu takes the upper edge of the best bin
  (Frahan took its centre). docs/MESH_SEGMENT.md states the measured limits.
- `sdf`: shape diameter function (Shapira, Shamir and Cohen-Or 2008, The Visual Computer 24(4) 249-259): rays in a
  cone of `cone_deg` about the inward normal, hits on a wall that faces the ray discarded, the lengths within one
  standard deviation of the median averaged with weights 1/angle; log-normalised (alpha 4); a 1D Gaussian mixture
  (EM, k by BIC among mixtures whose means are at least `min_sep` apart, unless given); labels by iterated conditional modes on data cost plus a boundary cost that is cheaper
  across concave edges. Simplified: the paper's graph cut is replaced by ICM, and SDF is sampled on at most
  `max_samples` faces and spread over the rest. Needs a closed mesh; rays use manifold3d when present.

Primitive labels (`fit_primitive`): plane (PCA), sphere (algebraic fit, then Gauss-Newton), cylinder (axis = the
direction the face normals are orthogonal to, then a circle), cone (axis = the direction the normals keep a constant
angle to, apex = least-squares point on every face's tangent plane), each refined by Gauss-Newton on the vertex
distances. A group takes the model with the fewest parameters whose RMS vertex distance is at most `fit_tol` times
the part diagonal (plane, sphere, cylinder, cone); `primitive` holds the parameters and the RMS and largest distance
(mm and relative). Otherwise the group keeps its method kind (`smooth`, `rough`, `proxy`, `part`).

Scale. Every threshold is an angle or a fraction of the bounding-box diagonal or of sqrt(area). Ids hash geometry
normalised by the bounding box, so a part scaled by 0.1 or 10 gives the same groups and ids.
"""
from __future__ import annotations

import hashlib
import heapq
import json
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import edgedetect as ED

METHODS = ("crease", "vsa", "roughness", "sdf")
PRIMITIVES = ("plane", "sphere", "cylinder", "cone")
_PREFIX = {"crease": "SC", "vsa": "SV", "roughness": "SR", "sdf": "SD"}


# ---------------------------------------------------------------- mesh topology

@dataclass
class Mesh:
    """A triangle mesh with its face adjacency. `adj[f, k]` is the face across edge k = (F[f, k], F[f, k+1]) or -1."""
    V: np.ndarray
    F: np.ndarray
    FN: np.ndarray            # unit face normals
    FA: np.ndarray            # face areas
    FC: np.ndarray            # face centroids
    adj: np.ndarray           # (nf, 3)
    edges: np.ndarray         # (ne, 2) vertex pairs, sorted
    ef: np.ndarray            # (ne, 2) faces of each edge, -1 when missing
    fe: np.ndarray            # (nf, 3) edge id of each face side
    lo: np.ndarray
    hi: np.ndarray
    diag: float
    closed: bool
    nonmanifold: int


def prepare(V, F) -> Mesh:
    """Topology and face geometry. Faces are oriented consistently (lithocam.meshfix.orient_faces) and a closed
    mesh is turned outward; the face order is kept."""
    V = np.asarray(V, dtype=float)
    F = np.asarray(F, dtype=np.int64)
    if len(F) == 0 or len(V) < 3:
        raise ValueError("empty mesh")
    m = _topology(V, F)
    if not _consistent(m):
        from .meshfix import orient_faces  # noqa: PLC0415
        m = _topology(V, orient_faces(F))
    if m.closed and _signed_volume(m.V, m.F) < 0:
        m = _topology(V, m.F[:, [0, 2, 1]])
    return m


def _topology(V, F) -> Mesh:
    nv, nf = len(V), len(F)
    a, b = F.reshape(-1), np.roll(F, -1, axis=1).reshape(-1)
    key = np.minimum(a, b) * nv + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    uniq, start, count = np.unique(ks, return_index=True, return_counts=True)
    edges = np.c_[uniq // nv, uniq % nv]
    hf, hs = order // 3, order % 3
    ef = -np.ones((len(uniq), 2), np.int64)
    ef[:, 0] = hf[start]
    two = count >= 2
    ef[two, 1] = hf[start[two] + 1]
    adj = -np.ones((nf, 3), np.int64)
    pair = count == 2
    s0, s1 = start[pair], start[pair] + 1
    adj[hf[s0], hs[s0]] = hf[s1]
    adj[hf[s1], hs[s1]] = hf[s0]
    fe = np.empty(3 * nf, np.int64)
    fe[order] = np.repeat(np.arange(len(uniq)), count)
    P = V[F]
    C = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    L = np.linalg.norm(C, axis=1)
    FN = C / np.maximum(L, 1e-300)[:, None]
    lo, hi = V.min(0), V.max(0)
    return Mesh(V, F, FN, 0.5 * L, P.mean(1), adj, edges, ef, fe.reshape(nf, 3), lo, hi,
                float(np.linalg.norm(hi - lo)), bool(np.all(count == 2)), int(np.sum(count > 2)))


def _consistent(m: Mesh) -> bool:
    """Every two-face edge is used in opposite directions."""
    f = np.nonzero(m.adj >= 0)
    if not len(f[0]):
        return True
    fa, k = f
    u, v = m.F[fa, k], m.F[fa, (k + 1) % 3]
    g = m.adj[fa, k]
    # the neighbour must contain the directed edge v -> u
    G = m.F[g]
    has = ((G[:, 0] == v) & (G[:, 1] == u)) | ((G[:, 1] == v) & (G[:, 2] == u)) | ((G[:, 2] == v) & (G[:, 0] == u))
    return bool(np.all(has))


def _signed_volume(V, F) -> float:
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum("ij,ij->i", A, np.cross(B, C)).sum() / 6.0)


def volume_centroid(V, F) -> np.ndarray:
    """Centre of a closed, outward mesh's volume (homogeneous solid)."""
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    v6 = np.einsum("ij,ij->i", A, np.cross(B, C))
    vol = v6.sum()
    if abs(vol) < 1e-300:
        raise ValueError("zero volume")
    return ((A + B + C) * v6[:, None]).sum(0) / (4.0 * vol)


def _components(n: int, pairs: np.ndarray) -> np.ndarray:
    """Connected-component label (smallest member) of n items joined by the pairs (hook and jump)."""
    lab = np.arange(n)
    if not len(pairs):
        return lab
    a0, b0 = pairs[:, 0], pairs[:, 1]
    while True:
        a, b = lab[a0], lab[b0]
        if np.array_equal(a, b):
            return lab
        lo = np.minimum(a, b)
        np.minimum.at(lab, a, lo)
        np.minimum.at(lab, b, lo)
        while True:
            nl = lab[lab]
            if np.array_equal(nl, lab):
                break
            lab = nl


def _face_pairs(m: Mesh) -> np.ndarray:
    """Interior edges as (face, face) pairs."""
    sel = m.ef[:, 1] >= 0
    return m.ef[sel]


def _relabel(lab: np.ndarray) -> np.ndarray:
    _, inv = np.unique(lab, return_inverse=True)
    return inv.reshape(-1)


def _absorb_small(m: Mesh, labels: np.ndarray, min_area: float) -> np.ndarray:
    """Merge groups smaller than min_area into the neighbour group with which they share the longest border."""
    if min_area <= 0:
        return labels
    labels = labels.copy()
    pairs = _face_pairs(m)
    el = np.linalg.norm(m.V[m.edges[:, 0]] - m.V[m.edges[:, 1]], axis=1)[m.ef[:, 1] >= 0]
    for _ in range(64):
        ng = int(labels.max()) + 1
        area = np.bincount(labels, weights=m.FA, minlength=ng)
        small = np.nonzero(area < min_area)[0]
        if not len(small) or ng <= 1:
            return _relabel(labels)
        la, lb = labels[pairs[:, 0]], labels[pairs[:, 1]]
        d = la != lb
        if not d.any():
            return _relabel(labels)
        changed = False
        # one pass: each small group (smallest first) joins the neighbour of the longest shared border
        for g in small[np.argsort(area[small], kind="stable")]:
            s = d & ((la == g) | (lb == g))
            if not s.any():
                continue
            other = np.where(la[s] == g, lb[s], la[s])
            w = np.bincount(other, weights=el[s], minlength=ng)
            w[g] = -1
            tgt = int(np.argmax(w))
            if w[tgt] <= 0:
                continue
            labels[labels == g] = tgt
            la, lb = labels[pairs[:, 0]], labels[pairs[:, 1]]
            d = la != lb
            changed = True
        labels = _relabel(labels)
        if not changed:
            return labels
    return labels


# ---------------------------------------------------------------- groups and the edgedetect adapter

@dataclass
class SegmentGroup(ED.FaceGroup):
    """An edgedetect.FaceGroup with what the segmentation knows about it."""
    method: str = ""
    primitive: Optional[Dict[str, object]] = None     # fitted model: type, parameters, rms, max (mm and relative)
    residual: Dict[str, float] = field(default_factory=dict)   # the method's own residual (VSA: l21, plane distance)
    score: float = float("nan")                       # roughness or shape diameter (mm), mean over the group

    def to_dict(self, decimals: int = 6) -> Dict[str, object]:
        d = super().to_dict(decimals)
        d.update({"method": self.method, "primitive": _round_tree(self.primitive, decimals),
                  "residual": _round_tree(self.residual, decimals),
                  "score": None if not math.isfinite(self.score) else round(float(self.score), decimals)})
        return d


def _round_tree(x, decimals):
    if isinstance(x, dict):
        return {k: _round_tree(v, decimals) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_round_tree(v, decimals) for v in (x.tolist() if isinstance(x, np.ndarray) else x)]
    if isinstance(x, (float, np.floating)):
        return round(float(x), decimals) if math.isfinite(float(x)) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


@dataclass
class Segmentation:
    method: str
    labels: np.ndarray                 # (nf,) index into groups
    groups: List[SegmentGroup]
    es: ED.EdgeSet                     # adapter: edgeselect picking, growing, selections and fill work on it
    params: Dict[str, object]
    stats: Dict[str, object]
    face_score: Optional[np.ndarray] = None   # per face: roughness or shape diameter (mm)

    @property
    def V(self) -> np.ndarray:
        return self.es.V

    @property
    def F(self) -> np.ndarray:
        return self.es.F

    def group(self, gid: str) -> SegmentGroup:
        return self.es.group(gid)        # type: ignore[return-value]

    def kinds(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for g in self.groups:
            out[g.kind] = out.get(g.kind, 0) + 1
        return out

    def to_json(self, decimals: int = 6) -> str:
        return json.dumps({"method": self.method, "params": self.params, "stats": self.stats,
                           "diagonal": self.es.diagonal, "bbox": self.es.bbox,
                           "groups": [g.to_dict(decimals) for g in self.groups],
                           "chains": [c.to_dict(decimals) for c in self.es.chains]}, indent=1)


def _qkey(P, lo, diag, q):
    return tuple(np.round((np.asarray(P, float) - lo) / diag / q).astype(np.int64).tolist())


def _build(m: Mesh, labels: np.ndarray, method: str, params: Dict[str, object], stats: Dict[str, object],
           base_kind: str, fit_tol: float, fits: bool = True, residuals: Optional[List[Dict[str, float]]] = None,
           face_score: Optional[np.ndarray] = None, soft_deg: float = 15.0) -> Segmentation:
    """Groups from labels: geometry, primitive label, deterministic order and ids, seam chains, EdgeSet adapter."""
    labels = _relabel(np.asarray(labels, np.int64))
    ng = int(labels.max()) + 1 if len(labels) else 0
    order = np.argsort(labels, kind="stable")
    starts = np.r_[0, np.cumsum(np.bincount(labels, minlength=ng))]
    diag, lo = m.diag, m.lo
    raw = []
    for g in range(ng):
        faces = order[starts[g]:starts[g + 1]]
        A = m.FA[faces]
        area = float(A.sum())
        cen = (m.FC[faces] * A[:, None]).sum(0) / max(area, 1e-300)
        n = (m.FN[faces] * A[:, None]).sum(0)
        nn = float(np.linalg.norm(n))
        n = n / nn if nn > 1e-300 else n
        vid = np.unique(m.F[faces])
        P = m.V[vid]
        flat = 0.0
        if len(P) >= 3:
            Q = P - P.mean(0)
            w = np.linalg.svd(Q, full_matrices=False)[2][-1]
            flat = float(np.ptp(Q @ w)) / diag
        prim = fit_primitive(m, faces, fit_tol) if fits else None
        kind = prim["type"] if prim is not None else base_kind
        res = residuals[g] if residuals is not None else {}
        score = float(np.average(face_score[faces], weights=A)) if face_score is not None and area > 0 else float("nan")
        raw.append(SegmentGroup("", kind, faces, area, cen, n, kind == "plane", flat, method=method, primitive=prim,
                                residual=dict(res), score=score))
    srt = sorted(range(ng), key=lambda i: (_qkey(raw[i].centroid, lo, diag, 1e-5), round(raw[i].area / diag ** 2, 9)))
    remap = np.empty(ng, np.int64)
    groups, seen = [], {}
    for new, i in enumerate(srt):
        g = raw[i]
        remap[i] = new
        h = hashlib.sha1(repr((method, g.kind, _qkey(g.centroid, lo, diag, 1e-4), round(g.area / diag ** 2, 4)))
                         .encode()).hexdigest()[:10]
        gid = "{}-{}".format(_PREFIX[method], h)
        if gid in seen:
            seen[gid] += 1
            gid = "{}.{}".format(gid, seen[gid])
        else:
            seen[gid] = 0
        g.id = gid
        groups.append(g)
    labels = remap[labels] if len(labels) else labels
    chains = _seam_chains(m, labels, groups, soft_deg)
    es = ED.EdgeSet(chains, diag, (tuple(map(float, m.lo)), tuple(map(float, m.hi))), dict(params), stats, "mesh",
                    groups, m.V, m.F, labels)
    stats["groups"] = len(groups)
    stats["chains"] = len(chains)
    return Segmentation(method, labels, groups, es, dict(params), stats, face_score)


def _seam_chains(m: Mesh, labels: np.ndarray, groups: List[SegmentGroup], soft_deg: float) -> List[ED.EdgeChain]:
    """Border polylines between groups (and open mesh borders) as edgedetect.EdgeChain objects. A chain runs
    counter-clockwise around the lower-numbered group seen from outside (that group on its left). Kind: boundary
    (open border), convex or concave by the sign of the crease; extra["soft"] when its mean crease angle is below
    soft_deg (a seam inside a smooth surface)."""
    nf = len(m.F)
    fa = np.repeat(np.arange(nf), 3)
    k = np.tile(np.arange(3), nf)
    g = m.adj.reshape(-1)
    la = labels[fa]
    lb = np.where(g >= 0, labels[np.maximum(g, 0)], -1)
    cut = la != lb
    # keep the half-edge on the side of the lower group index; borders (lb == -1) always
    keep = cut & ((lb < 0) | (la < lb))
    fa, k, g, la, lb = fa[keep], k[keep], g[keep], la[keep], lb[keep]
    u, v = m.F[fa, k], m.F[fa, (k + 1) % 3]
    chains: List[ED.EdgeChain] = []
    diag, lo = m.diag, m.lo
    keyp = la * (len(groups) + 1) + (lb + 1)
    order = np.lexsort((u, keyp))
    keyp, u, v, fa, g, la, lb = keyp[order], u[order], v[order], fa[order], g[order], la[order], lb[order]
    bounds = np.r_[0, np.nonzero(np.diff(keyp))[0] + 1, len(keyp)]
    gid_of = {i: grp.id for i, grp in enumerate(groups)}
    for s, e in zip(bounds[:-1], bounds[1:]):
        nxt: Dict[int, List[int]] = {}
        indeg: Dict[int, int] = {}
        for j in range(s, e):
            nxt.setdefault(int(u[j]), []).append(j)
            indeg[int(v[j])] = indeg.get(int(v[j]), 0) + 1
        used = set()
        starts = sorted(x for x in nxt if indeg.get(x, 0) < len(nxt[x])) + sorted(nxt)
        for st in starts:
            while any(j not in used for j in nxt.get(st, [])):
                seq = []
                cur = st
                while True:
                    cand = [j for j in nxt.get(cur, []) if j not in used]
                    if not cand:
                        break
                    j = cand[0]
                    used.add(j)
                    seq.append(j)
                    cur = int(v[j])
                    if cur == st:
                        break
                if seq:
                    c = _chain_of(m, seq, u, v, fa, g, int(la[s]), int(lb[s]), gid_of, soft_deg)
                    if c is not None:
                        chains.append(c)
    # deterministic order and ids
    chains.sort(key=lambda c: (c.kind, _qkey(c.points[0], lo, diag, 1e-5), round(c.length / diag, 9)))
    seen: Dict[str, int] = {}
    for c in chains:
        mid = ED._arc_point(c.closed_points(), 0.5) if len(c.points) > 1 else c.points[0]
        h = hashlib.sha1(repr((c.kind, tuple(c.extra["groups"]), _qkey(c.points[0], lo, diag, 1e-4),
                               _qkey(mid, lo, diag, 1e-4), round(c.length / diag, 4))).encode()).hexdigest()[:10]
        cid = "SE-" + h
        if cid in seen:
            seen[cid] += 1
            cid = "{}.{}".format(cid, seen[cid])
        else:
            seen[cid] = 0
        c.id = cid
        for x in c.extra["groups"]:
            for grp in groups:
                if grp.id == x:
                    grp.chains.append(cid)
    return chains


def _chain_of(m, seq, u, v, fa, g, a, b, gid_of, soft_deg) -> Optional[ED.EdgeChain]:
    seq = np.asarray(seq)
    verts = np.r_[u[seq], v[seq[-1]]]
    closed = bool(verts[0] == verts[-1]) and len(seq) >= 3
    if closed:
        verts = verts[:-1]
        P0 = m.V[verts]
        s = int(np.lexsort(P0.T[::-1])[0])
        verts = np.roll(verts, -s)
        seq = np.roll(seq, -s)
    P = m.V[verts]
    nl = m.FN[fa[seq]]
    border = b < 0
    nr = nl.copy() if border else m.FN[g[seq]]
    cosang = np.clip(np.einsum("ij,ij->i", nl, nr), -1, 1)
    ang = np.degrees(np.arccos(cosang))
    conv = np.einsum("ij,ij->i", m.FC[g[seq]] - m.FC[fa[seq]], nr - nl) > 0 if not border else np.ones(len(seq), bool)
    seg = np.diff(np.vstack([P, P[:1]]) if closed else P, axis=0)
    L = np.linalg.norm(seg, axis=1)
    length = float(L.sum())
    if length <= 0:
        return None
    T = seg / np.maximum(L, 1e-300)[:, None]

    def per_point(E):                     # edge values -> point values (closed: average of the two edges)
        if closed:
            Q = E + np.roll(E, 1, axis=0)
        else:
            Q = np.vstack([E[:1], E[:-1] + E[1:], E[-1:]])
        return Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-300)

    kind = "boundary" if border else ("convex" if conv.mean() >= 0.5 else "concave")
    groups = sorted([gid_of[a]] + ([] if border else [gid_of[b]]))
    extra = {"groups": groups, "soft": bool(not border and float(ang.mean()) < soft_deg), "left_group": gid_of[a],
             "right_group": None if border else gid_of[b]}
    return ED.EdgeChain("", kind, P, per_point(T), per_point(nl), per_point(nr), closed, length,
                        float(ang.mean()), float(ang.min()), float(ang.max()), verts.astype(np.int64), extra=extra)


# ---------------------------------------------------------------- entry point

def segment(V, F=None, method: str = "crease", fit_tol: float = 1e-3, **kw) -> Segmentation:
    """Segment a mesh (V, F) or a triangle soup (n, 3, 3) into face groups. See the module text for the methods.
    `fit_tol`: largest RMS vertex distance of a primitive label, fraction of the part's bounding-box diagonal."""
    if method not in METHODS:
        raise ValueError("method must be one of {}".format(", ".join(METHODS)))
    if F is None:
        V, F = ED.weld(V)
    fn = {"crease": _seg_crease, "vsa": _seg_vsa, "roughness": _seg_roughness, "sdf": _seg_sdf}[method]
    t0 = time.perf_counter()
    seg = fn(V, F, fit_tol=fit_tol, **kw)
    seg.stats["time_s"] = round(time.perf_counter() - t0, 4)
    return seg


def resolve_part(sel, V, F=None):
    """Re-segment a (reloaded) part with a saved selection's parameters, then edgeselect.resolve.
    Returns (Resolution, Segmentation). edgeselect.resolve_part re-runs edgedetect, not this module."""
    from . import edgeselect as SEL  # noqa: PLC0415
    p = dict(sel.params)
    method = p.pop("segment")
    seg = segment(V, F, method=method, **p)
    return SEL.resolve(sel, seg.es), seg


def _params(method: str, fit_tol: float, **kw) -> Dict[str, object]:
    out: Dict[str, object] = {"segment": method, "fit_tol": float(fit_tol)}
    for k, v in kw.items():
        out[k] = list(v) if isinstance(v, tuple) else v
    return json.loads(json.dumps(out))


def _seg_crease(V, F, fit_tol: float, **kw) -> Segmentation:
    es = ED.detect(np.asarray(V, float), np.asarray(F, np.int64), **kw)
    m = prepare(es.V, es.F)
    stats = {"faces": len(m.F), "closed": m.closed, "edgedetect": es.counts()}
    return _build(m, es.face_group, "crease", _params("crease", fit_tol, **kw), stats, "smooth", fit_tol)


# ---------------------------------------------------------------- A1: variational shape approximation (L2,1)

def _flood(m: Mesh, seeds: Sequence[int], N: np.ndarray) -> np.ndarray:
    """Distortion-minimising flooding (VSA E-step): a global priority queue of (L2,1 error of face t against proxy
    i, t, i); the smallest pops first and claims t for i when t is free, then pushes t's free neighbours."""
    nf = len(m.F)
    lab = -np.ones(nf, np.int64)
    En = _qe(m, m.FA[:, None] * np.maximum(2.0 - 2.0 * (m.FN @ N.T), 0.0))   # (nf, k): A |n - N|^2
    adj = m.adj.tolist()
    En_l = En.tolist()
    heap: List[Tuple[float, int, int]] = []
    for i, s in enumerate(seeds):
        lab[s] = i
    labl = lab.tolist()
    for i, s in enumerate(seeds):
        for t in adj[s]:
            if t >= 0 and labl[t] < 0:
                heapq.heappush(heap, (En_l[t][i], t, i))
    while heap:
        e, t, i = heapq.heappop(heap)
        if labl[t] >= 0:
            continue
        labl[t] = i
        for nb in adj[t]:
            if nb >= 0 and labl[nb] < 0:
                heapq.heappush(heap, (En_l[nb][i], nb, i))
    return np.asarray(labl, np.int64)


def _fit_proxies(m: Mesh, lab: np.ndarray, k: int, prev: Optional[np.ndarray] = None):
    """VSA M-step for L2,1: normal = normalised area-weighted mean normal, point = area-weighted centroid."""
    W = np.zeros((k, 3))
    np.add.at(W, lab, m.FN * m.FA[:, None])
    X = np.zeros((k, 3))
    np.add.at(X, lab, m.FC * m.FA[:, None])
    A = np.bincount(lab, weights=m.FA, minlength=k)
    L = np.linalg.norm(W, axis=1)
    N = W / np.maximum(L, 1e-300)[:, None]
    bad = L < 1e-12 * np.maximum(A, 1e-300)
    if bad.any():                          # a closed region's normals cancel: keep the previous normal
        N[bad] = prev[bad] if prev is not None else np.array([0.0, 0.0, 1.0])
    return N, X / np.maximum(A, 1e-300)[:, None], A


def _proxy_errors(m: Mesh, lab: np.ndarray, N: np.ndarray, X: np.ndarray, k: int):
    """Per proxy: L2,1 error, area, and largest vertex distance from the proxy plane."""
    e = m.FA * np.maximum(2.0 - 2.0 * np.einsum("ij,ij->i", m.FN, N[lab]), 0.0)
    E = np.bincount(lab, weights=e, minlength=k)
    A = np.bincount(lab, weights=m.FA, minlength=k)
    d = np.abs(np.einsum("fvj,fj->fv", m.V[m.F] - X[lab][:, None, :], N[lab])).max(1)
    D = np.zeros(k)
    np.maximum.at(D, lab, d)
    return E, A, D, e


def vsa(V, F, k: Optional[int] = None, tol: float = 1e-3, max_k: int = 64, iters: int = 12, merge: bool = True):
    """Variational shape approximation (L2,1) on a mesh: (labels, proxy normals, proxy points, info per proxy,
    Mesh). `k` fixes the number of proxies; else proxies are added until every largest plane distance is at most
    `tol` x diagonal (capped at max_k). See the module text."""
    m = V if isinstance(V, Mesh) else prepare(V, F)
    nf = len(m.F)
    comp = _relabel(_components(nf, _face_pairs(m)))
    ncomp = int(comp.max()) + 1
    # one seed per connected part: its largest face (lowest index on ties)
    seeds = []
    for c in range(ncomp):
        idx = np.nonzero(comp == c)[0]
        seeds.append(int(idx[np.lexsort((idx, -_qe(m, m.FA[idx])))[0]]))
    N = m.FN[seeds].copy()
    lim = tol * m.diag
    target = k if k is not None else max_k
    if k is not None and k < ncomp:
        raise ValueError("k={} is below the number of connected parts ({})".format(k, ncomp))
    lab = None
    history = []
    round_iters = min(iters, 4)                # short Lloyd rounds while proxies are added, a full one at the end
    while True:
        lab, N, X = _lloyd(m, seeds, N, round_iters)
        E, A, D, e = _proxy_errors(m, lab, N, X, len(seeds))
        history.append((len(seeds), float(E.sum() / max(A.sum(), 1e-300)), float(D.max() / m.diag)))
        if len(seeds) >= target:
            break
        if k is None and D.max() <= lim:
            break
        # k given: one proxy per round (the paper's incremental insertion) in the region of largest L2,1 error.
        # tolerance mode: one proxy in every region over tolerance, largest error first, up to max_k.
        E, e = _qe(m, E), _qe(m, e)
        if k is not None:
            regions = [int(np.argmax(E))]
        else:
            over = np.nonzero(D > lim)[0]
            regions = over[np.argsort(-E[over], kind="stable")][:target - len(seeds)].tolist()
        base = _seeds_of(m, lab, N, len(seeds))
        new = []
        for r in regions:
            cand = np.nonzero(lab == r)[0]
            if not len(cand) or E[r] <= 0:
                continue
            t = int(cand[np.lexsort((cand, -e[cand]))[0]])
            if t not in base and t not in new:
                new.append(t)
        if not new:
            break
        seeds = base + new
        N = np.vstack([N, m.FN[new]])
    if round_iters < iters:
        lab, N, X = _lloyd(m, _seeds_of(m, lab, N, int(lab.max()) + 1), N, iters)
    merged = 0
    if merge and k is None:
        lab, N, X, merged = _merge_proxies(m, lab, N, X, lim)
    kk = int(lab.max()) + 1
    E, A, D, _ = _proxy_errors(m, lab, N, X, kk)
    info = [{"l21": float(E[i]), "l21_per_area": float(E[i] / max(A[i], 1e-300)), "plane_dist_mm": float(D[i]),
             "plane_dist_rel": float(D[i] / m.diag)} for i in range(kk)]
    return lab, N, X, info, m, {"history": history, "merged": merged}


def _qe(m: Mesh, x):
    """An error as a share of the part's area, rounded to 12 decimals: comparisons (heap order, seeds, worst
    region) then tie the same way when the part is scaled or moved (rounding noise of 1e-16 would not)."""
    return np.round(np.asarray(x, float) / float(m.FA.sum()), 12)


def _seeds_of(m: Mesh, lab: np.ndarray, N: np.ndarray, k: int) -> List[int]:
    """Per region the face with the smallest L2,1 error against its proxy (lowest index on ties)."""
    e = _qe(m, m.FA * np.maximum(2.0 - 2.0 * np.einsum("ij,ij->i", m.FN, N[lab]), 0.0))
    order = np.lexsort((np.arange(len(lab)), e, lab))
    first = np.r_[0, np.nonzero(np.diff(lab[order]))[0] + 1]
    out = [-1] * k
    for j in first:
        out[int(lab[order[j]])] = int(order[j])
    return out


def _lloyd(m: Mesh, seeds: List[int], N: np.ndarray, iters: int):
    k = len(seeds)
    lab = _flood(m, seeds, N)
    N, X, _ = _fit_proxies(m, lab, k, N)
    for _ in range(iters):
        s2 = _seeds_of(m, lab, N, k)
        if any(s < 0 for s in s2):
            break
        lab2 = _flood(m, s2, N)
        N2, X2, _ = _fit_proxies(m, lab2, k, N)
        done = np.array_equal(lab2, lab)
        lab, N, X = lab2, N2, X2
        if done:
            break
    return lab, N, X


def _merge_proxies(m: Mesh, lab, N, X, lim):
    """Greedy merge of adjacent proxies whose union keeps the largest plane distance within lim (smallest L2,1
    increase first)."""
    merged = 0
    pairs = _face_pairs(m)
    while True:
        k = int(lab.max()) + 1
        if k <= 1:
            break
        la, lb = lab[pairs[:, 0]], lab[pairs[:, 1]]
        d = la != lb
        if not d.any():
            break
        cand = np.unique(np.sort(np.c_[la[d], lb[d]], axis=1), axis=0)
        E0, _, _, _ = _proxy_errors(m, lab, N, X, k)
        best = None
        for a, b in cand:
            sel = (lab == a) | (lab == b)
            A = m.FA[sel]
            w = (m.FN[sel] * A[:, None]).sum(0)
            if np.linalg.norm(w) < 1e-12:
                continue
            n = w / np.linalg.norm(w)
            x = (m.FC[sel] * A[:, None]).sum(0) / A.sum()
            dist = float(np.abs((m.V[np.unique(m.F[sel])] - x) @ n).max())
            if dist > lim:
                continue
            e = float(_qe(m, float((A * np.maximum(2 - 2 * (m.FN[sel] @ n), 0)).sum()) - E0[a] - E0[b]))
            if best is None or e < best[0]:
                best = (e, int(a), int(b), n, x)
        if best is None:
            break
        _, a, b, n, x = best
        lab = np.where(lab == b, a, lab)
        lab = _relabel(lab)
        N, X, _ = _fit_proxies(m, lab, int(lab.max()) + 1, None)
        merged += 1
    return lab, N, X, merged


def _seg_vsa(V, F, fit_tol: float, k: Optional[int] = None, tol: float = 1e-3, max_k: int = 64, iters: int = 12,
             merge: bool = True) -> Segmentation:
    lab, N, X, info, m, hist = vsa(V, F, k, tol, max_k, iters, merge)
    stats = {"faces": len(m.F), "closed": m.closed, "proxies": int(lab.max()) + 1, "merged": hist["merged"],
             "history": hist["history"]}
    params = _params("vsa", fit_tol, k=k, tol=tol, max_k=max_k, iters=iters, merge=merge)
    seg = _build(m, lab, "vsa", params, stats, "proxy", fit_tol, residuals=info)
    return seg


# ---------------------------------------------------------------- A2: roughness (port of Frahan)

def _ring_neighbourhoods(m: Mesh, radius: float, cap: int, rows: Sequence[int]) -> np.ndarray:
    """For each face in rows, up to `cap` faces reached breadth-first over face adjacency whose centroids lie
    within `radius` of the face's centroid (the face first; -1 pads). Ring by ring; inside the last ring the nearest
    faces are kept. Vectorised form of Frahan's per-face queue."""
    rows = np.asarray(rows, np.int64)
    n = len(rows)
    r2 = radius * radius
    S = -np.ones((n, cap), np.int64)
    S[:, 0] = rows
    cnt = np.ones(n, np.int64)
    front = rows[:, None]
    while True:
        cand = m.adj[np.maximum(front, 0)].reshape(n, -1)
        cand = np.where(np.repeat(front, 3, axis=1) >= 0, cand, -1)
        ok = cand >= 0
        dd = np.where(ok, ((m.FC[np.maximum(cand, 0)] - m.FC[rows][:, None, :]) ** 2).sum(-1), np.inf)
        cand = np.where(dd <= r2, cand, -1)
        # drop candidates already in S or repeated within the candidates
        big = np.concatenate([S, cand], axis=1)
        mark = np.concatenate([np.zeros_like(S), np.ones_like(cand)], axis=1)
        key = np.where(big >= 0, big * 2 + mark, np.iinfo(np.int64).max)
        srt = np.sort(key, axis=1)
        val, mk = srt // 2, srt % 2
        prev = np.concatenate([np.full((n, 1), -2), val[:, :-1]], axis=1)
        new = (srt != np.iinfo(np.int64).max) & (mk == 1) & (val != prev)
        if not new.any():
            break
        newv = np.where(new, val, -1)
        # nearest first inside the ring
        dn = np.where(newv >= 0, ((m.FC[np.maximum(newv, 0)] - m.FC[rows][:, None, :]) ** 2).sum(-1), np.inf)
        o = np.argsort(dn, axis=1, kind="stable")
        newv = np.take_along_axis(newv, o, axis=1)
        room = cap - cnt
        nn = (newv >= 0).sum(1)
        take = np.minimum(nn, room)
        width = int(take.max()) if len(take) else 0
        if width == 0:
            break
        cols = np.arange(width)[None, :]
        put = cols < take[:, None]
        r_idx, c_idx = np.nonzero(put)
        S[r_idx, cnt[r_idx] + c_idx] = newv[r_idx, c_idx]
        cnt = cnt + take
        front = np.where(put, newv[:, :width], -1)
        if not (front >= 0).any():
            break
    return S


def roughness_scores(V, F=None, radius_factor: float = 0.02, cap: int = 80, chunk: int = 4096,
                     measure: str = "tensor"):
    """Per-face roughness over the neighbourhood of radius radius_factor * sqrt(total area), then one ring-1 mean.
    measure "dispersion" (Frahan): 1 - |sum A n| / sum A, in [0, 1]. It also scores the band along a sharp arris
    (two planes: 1 - cos(angle / 2)), so on sawn blocks the arrises rank above a split face.
    measure "tensor" (an addition, not in Frahan): the square root of the smallest eigenvalue of the area-weighted
    normal tensor sum A n n^T / sum A, in [0, 0.577] (about the angular spread in radians out of the main plane).
    Planes, arrises and cylinders give 0 (their normals span at most a plane); scattered normals of a rough face and
    the few faces at a three-plane corner do not.
    Returns (rough, radius, Mesh)."""
    if measure not in ("dispersion", "tensor"):
        raise ValueError("measure must be 'dispersion' or 'tensor'")
    m = V if isinstance(V, Mesh) else prepare(V, F)
    nf = len(m.F)
    radius = radius_factor * math.sqrt(max(float(m.FA.sum()), 1e-24))
    W = m.FN * m.FA[:, None]
    rough = np.zeros(nf)
    for s in range(0, nf, chunk):
        rows = np.arange(s, min(nf, s + chunk))
        S = _ring_neighbourhoods(m, radius, cap, rows)
        ok = S >= 0
        Si = np.maximum(S, 0)
        w = (m.FA[Si] * ok).sum(1)
        if measure == "dispersion":
            acc = (W[Si] * ok[..., None]).sum(1)
            rough[rows] = np.where(w > 1e-300, 1.0 - np.linalg.norm(acc, axis=1) / np.maximum(w, 1e-300), 0.0)
        else:
            Nn = m.FN[Si] * (m.FA[Si] * ok)[..., None]
            T = np.einsum("rki,rkj->rij", Nn, m.FN[Si]) / np.maximum(w, 1e-300)[:, None, None]
            rough[rows] = np.sqrt(np.maximum(np.linalg.eigvalsh(T)[:, 0], 0.0))
    ok = m.adj >= 0
    sm = (rough + (rough[np.maximum(m.adj, 0)] * ok).sum(1)) / (1 + ok.sum(1))
    return sm, radius, m


def otsu(values: np.ndarray, weights: np.ndarray, bins: int = 64) -> float:
    """Area-weighted Otsu threshold on a `bins`-bin histogram over [0, max] (Frahan's OtsuOver). Frahan returns the
    centre of the best bin, (b + 0.5) / (bins - 1) * max, which puts the upper half of that bin in the high class;
    here the threshold is the bin's upper edge, (b + 1) / (bins - 1) * max, so the classes are the bins <= b and > b."""
    values = np.asarray(values, float)
    if not len(values):
        return 0.0
    rmax = max(float(values.max()), 1e-9)
    b = np.minimum(bins - 1, (values / rmax * (bins - 1)).astype(np.int64))
    hist = np.bincount(b, weights=weights, minlength=bins)
    total, sum_all = hist.sum(), float((np.arange(bins) * hist).sum())
    wb = sb = 0.0
    best_var, best_bin = -1.0, bins // 2
    for i in range(bins):
        wb += hist[i]
        if wb <= 0:
            continue
        wf = total - wb
        if wf <= 0:
            break
        sb += i * hist[i]
        mb, mf = sb / wb, (sum_all - sb) / wf
        v = wb * wf * (mb - mf) ** 2
        if v > best_var:
            best_var, best_bin = v, i
    return (best_bin + 1.0) / (bins - 1) * rmax


def _seg_roughness(V, F, fit_tol: float, radius_factor: float = 0.02, threshold: Optional[float] = None,
                   crease_deg: float = 30.0, min_area_frac: float = 0.0, cap: int = 80,
                   measure: str = "tensor", min_rough_frac: float = 0.0) -> Segmentation:
    rough, radius, m = roughness_scores(V, F, radius_factor, cap, measure=measure)
    A = m.FA
    tot = float(A.sum())
    pairs = _face_pairs(m)
    auto = threshold is None or threshold <= 0
    thr = otsu(rough, A) if auto else float(threshold)

    def build(t):
        is_r = rough >= t
        both = is_r[pairs[:, 0]] & is_r[pairs[:, 1]]
        lab = _components(len(rough), pairs[both])
        lab = np.where(is_r, lab, -1)
        areas = np.bincount(lab[is_r], weights=A[is_r]) if is_r.any() else np.zeros(1)
        return is_r, float(areas.max()) if len(areas) else 0.0

    is_r, largest = build(thr)
    escalations = 0
    if auto:                                  # Frahan: a rough component over 30 % of the part is bleed
        for _ in range(3):
            if largest <= 0.30 * tot:
                break
            cur = thr
            sel = rough >= cur
            t2 = otsu(rough[sel], A[sel])
            if t2 <= thr * 1.05:
                break
            thr = t2
            is_r, largest = build(thr)
            escalations += 1
    low = thr
    sel = rough < thr
    if sel.any():
        t2 = otsu(rough[sel], A[sel])
        if 1e-9 < t2 < thr:
            low = t2
    demoted = 0
    if min_rough_frac > 0:                    # addition: a rough component this small (a corner, a chip) is not a face
        both = is_r[pairs[:, 0]] & is_r[pairs[:, 1]]
        lab_r = _relabel(_components(len(rough), pairs[both]))
        ar = np.bincount(lab_r, weights=A * is_r)
        small = is_r & (ar[lab_r] < min_rough_frac * tot)
        demoted = int(len(np.unique(lab_r[small])))
        is_r = is_r & ~small
    # groups: rough faces by connectivity alone; smooth faces split where the crease reaches crease_deg
    cos_c = math.cos(math.radians(crease_deg))
    same = is_r[pairs[:, 0]] == is_r[pairs[:, 1]]
    smooth_ok = ~is_r[pairs[:, 0]] & (np.einsum("ij,ij->i", m.FN[pairs[:, 0]], m.FN[pairs[:, 1]]) > cos_c)
    join = same & (is_r[pairs[:, 0]] | smooth_ok)
    lab = _relabel(_components(len(rough), pairs[join]))
    lab = _absorb_small(m, lab, min_area_frac * tot)
    ng = int(lab.max()) + 1
    rshare = np.bincount(lab, weights=A * is_r, minlength=ng) / np.maximum(np.bincount(lab, weights=A, minlength=ng),
                                                                         1e-300)
    hi_c = rough >= thr
    mu_t = float(np.average(rough, weights=A))
    var_t = float(np.average((rough - mu_t) ** 2, weights=A))
    w1 = float(A[hi_c].sum() / tot)
    sep = 0.0
    if 0 < w1 < 1 and var_t > 0:              # Otsu's effectiveness: between-class variance / total variance
        m1 = float(np.average(rough[hi_c], weights=A[hi_c]))
        m0 = float(np.average(rough[~hi_c], weights=A[~hi_c]))
        sep = w1 * (1 - w1) * (m1 - m0) ** 2 / var_t
    stats = {"faces": len(m.F), "closed": m.closed, "radius_mm": radius, "threshold": thr, "skin_threshold": low,
             "separation": sep,
             "escalations": escalations, "demoted": demoted, "rough_area_share": float(A[is_r].sum() / tot),
             "skin_area_share": float(A[rough < low].sum() / tot)}
    params = _params("roughness", fit_tol, radius_factor=radius_factor, threshold=threshold, crease_deg=crease_deg,
                     min_area_frac=min_area_frac, cap=cap, measure=measure, min_rough_frac=min_rough_frac)
    seg = _build(m, lab, "roughness", params, stats, "smooth", fit_tol,
                 residuals=[{"rough_share": float(r)} for r in rshare], face_score=rough)
    for g in seg.groups:                       # a group that is mostly rough is a split face, whatever it fits
        if g.residual.get("rough_share", 0.0) >= 0.5:
            g.kind, g.planar = "rough", False
    return seg


# ---------------------------------------------------------------- A3: shape diameter function

def _cone_dirs(n_rays: int, cone_deg: float) -> np.ndarray:
    """Unit directions in a cone about +z (golden-angle spiral, the axis first)."""
    half = math.radians(cone_deg) / 2
    out = [np.array([0.0, 0.0, 1.0])]
    ga = math.pi * (3 - math.sqrt(5))
    for i in range(1, n_rays):
        c = 1 - (1 - math.cos(half)) * i / (n_rays - 1)
        s = math.sqrt(max(0.0, 1 - c * c))
        out.append(np.array([s * math.cos(i * ga), s * math.sin(i * ga), c]))
    return np.asarray(out)


def _frame(n: np.ndarray):
    a = np.where(np.abs(n[:, :1]) < 0.9, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    return e1, np.cross(n, e1)


def _ray_mesh_bruteforce(V, F, O, D, chunk=256):
    """(t, hit normal) of the first hit with t > 0 for each ray (Moller-Trumbore, both sides); inf when none."""
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1, e2 = B - A, C - A
    Nn = np.cross(e1, e2)
    Nn /= np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-300)
    T = np.full(len(O), np.inf)
    H = np.zeros((len(O), 3))
    for s in range(0, len(O), chunk):
        o, d = O[s:s + chunk, None, :], D[s:s + chunk, None, :]
        p = np.cross(d, e2[None])
        det = (e1[None] * p).sum(-1)
        ok = np.abs(det) > 1e-14
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = o - A[None]
        u = (tv * p).sum(-1) * inv
        q = np.cross(tv, e1[None])
        v = (d * q).sum(-1) * inv
        t = (e2[None] * q).sum(-1) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9)
        t = np.where(hit, t, np.inf)
        j = np.argmin(t, axis=1)
        T[s:s + chunk] = t[np.arange(len(j)), j]
        H[s:s + chunk] = Nn[j]
    return T, H


def shape_diameter(V, F=None, n_rays: int = 30, cone_deg: float = 120.0, max_samples: int = 1000,
                   use_manifold: bool = True):
    """Shape diameter (mm) per face of a closed mesh, and the Mesh. See the module text."""
    m = V if isinstance(V, Mesh) else prepare(V, F)
    if not m.closed:
        raise ValueError("the shape diameter needs a closed mesh")
    nf = len(m.F)
    if nf > max_samples:                       # even in area: faces at equal steps of cumulative area along a
        q = np.floor((m.FC - m.lo) / m.diag * 1023).astype(np.int64)     # spatial order (large faces always in)
        key = np.lexsort((q[:, 0], q[:, 1], q[:, 2]))
        cum = np.cumsum(m.FA[key])
        pos = (np.arange(max_samples) + 0.5) / max_samples * cum[-1]
        samp = np.unique(key[np.minimum(np.searchsorted(cum, pos), nf - 1)])
    else:
        samp = np.arange(nf)
    dirs = _cone_dirs(n_rays, cone_deg)
    ang = np.arccos(np.clip(dirs[:, 2], -1, 1))
    wts = 1.0 / np.maximum(ang, ang[1] / 2 if len(ang) > 1 else 1.0)
    nin = -m.FN[samp]
    e1, e2 = _frame(nin)
    D = (dirs[None, :, 0:1] * e1[:, None, :] + dirs[None, :, 1:2] * e2[:, None, :] + dirs[None, :, 2:3] *
         nin[:, None, :]).reshape(-1, 3)
    O = np.repeat(m.FC[samp] + nin * 1e-7 * m.diag, n_rays, axis=0)
    T, Hn = None, None
    if use_manifold:
        try:
            T, Hn = _ray_manifold(m, O, D)
        except Exception:                      # manifold3d missing or the mesh is not a manifold
            T = None
    if T is None:
        if len(O) * len(m.F) > 4e8:
            raise RuntimeError("shape diameter: manifold3d ray casting failed and the brute-force fallback is too "
                               "large ({} rays x {} faces)".format(len(O), len(m.F)))
        T, Hn = _ray_mesh_bruteforce(m.V, m.F, O, D)
    valid = np.isfinite(T) & (np.einsum("ij,ij->i", Hn, D) > 0)   # the hit wall faces away from the origin
    T = np.where(valid, T, np.nan).reshape(len(samp), n_rays)
    sdf_s = np.full(len(samp), np.nan)
    for i in range(len(samp)):
        t = T[i]
        ok = np.isfinite(t)
        if not ok.any():
            continue
        med, sd = float(np.median(t[ok])), float(np.std(t[ok]))
        keep = ok & (np.abs(t - med) <= sd + 1e-12 * m.diag)
        sdf_s[i] = float(np.average(t[keep], weights=wts[keep])) if keep.any() else med
    sdf = np.full(nf, np.nan)
    sdf[samp] = sdf_s
    sdf = _diffuse_fill(m, sdf)
    return sdf, m


def _ray_manifold(m: Mesh, O, D):
    import manifold3d as mf  # noqa: PLC0415
    M = mf.Manifold(mf.Mesh(np.array(m.V, dtype=np.float32), np.array(m.F, dtype=np.uint32)))
    if M.status().name != "NoError":
        raise ValueError("not a manifold")
    L = 2.0 * m.diag
    T = np.full(len(O), np.inf)
    H = np.zeros((len(O), 3))
    E = O + D * L
    for i in range(len(O)):
        hits = M.ray_cast(O[i].tolist(), E[i].tolist())
        for h in hits:
            t = float(h.distance) * L
            if t > 1e-6 * m.diag:
                T[i] = t
                H[i] = np.asarray(h.normal, float)
                break
    return T, H


def _diffuse_fill(m: Mesh, x: np.ndarray, iters: int = 2) -> np.ndarray:
    """Fill NaN faces from their neighbours (area-weighted, repeated), then `iters` passes of an area-weighted
    ring-1 mean."""
    x = x.copy()
    ok = m.adj >= 0
    An = m.FA[np.maximum(m.adj, 0)] * ok
    for _ in range(len(x)):
        miss = ~np.isfinite(x)
        if not miss.any():
            break
        nb = x[np.maximum(m.adj, 0)]
        good = ok & np.isfinite(nb)
        s = np.where(good, nb * An, 0.0).sum(1)
        c = np.where(good, An, 0.0).sum(1)
        fill = miss & (c > 0)
        if not fill.any():
            x[miss] = np.nanmedian(x) if np.isfinite(x).any() else 0.0
            break
        x[fill] = s[fill] / c[fill]
    for _ in range(iters):
        nb = x[np.maximum(m.adj, 0)]
        x = (x * m.FA + (nb * An).sum(1)) / (m.FA + An.sum(1))
    return x


def _gmm_1d(x: np.ndarray, w: np.ndarray, k: int, iters: int = 200):
    """Weighted 1D Gaussian mixture by EM; deterministic init at weighted quantiles. (means, sds, weights, loglik)."""
    o = np.argsort(x, kind="stable")
    cw = np.cumsum(w[o]) / w.sum()
    mu = np.array([x[o][np.searchsorted(cw, (i + 0.5) / k)] for i in range(k)], float)
    sd = np.full(k, max(float(np.sqrt(np.average((x - np.average(x, weights=w)) ** 2, weights=w))), 1e-6) / k)
    pi = np.full(k, 1.0 / k)
    ll_prev = -np.inf
    for _ in range(iters):
        sd = np.maximum(sd, 1e-4)
        p = pi * np.exp(-0.5 * ((x[:, None] - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi)) + 1e-300
        tot = p.sum(1, keepdims=True)
        r = p / tot * w[:, None]
        ll = float((w * np.log(tot[:, 0])).sum())
        nk = r.sum(0) + 1e-300
        mu = (r * x[:, None]).sum(0) / nk
        sd = np.sqrt((r * (x[:, None] - mu) ** 2).sum(0) / nk)
        pi = nk / nk.sum()
        if ll - ll_prev < 1e-9 * abs(ll):
            break
        ll_prev = ll
    o = np.argsort(mu)
    return mu[o], np.maximum(sd[o], 1e-4), pi[o], ll


def _seg_sdf(V, F, fit_tol: float, k: Optional[int] = None, max_k: int = 5, n_rays: int = 30,
             cone_deg: float = 120.0, smoothness: float = 1.0, max_samples: int = 1000, alpha: float = 4.0,
             min_area_frac: float = 0.005, min_sep: float = 0.1) -> Segmentation:
    sdf, m = shape_diameter(V, F, n_rays, cone_deg, max_samples)
    lo_, hi_ = float(np.nanmin(sdf)), float(np.nanmax(sdf))
    span = max(hi_ - lo_, 1e-12 * m.diag)
    x = np.log((sdf - lo_) / span * alpha + 1.0) / math.log(alpha + 1.0)
    w = m.FA / m.FA.sum()
    if k is None:                              # Bayesian information criterion over 1..max_k
        best = None
        neff = len(x)
        for kk in range(1, max_k + 1):
            mu, sd, pi, ll = _gmm_1d(x, w * neff, kk)
            if kk > 1 and np.min(np.diff(mu)) < min_sep:   # addition: means closer than min_sep are one part
                continue
            bic = -2 * ll + (3 * kk - 1) * math.log(neff)
            if best is None or bic < best[0] - 1e-9:
                best = (bic, kk, mu, sd, pi)
        _, k, mu, sd, pi = best
    else:
        mu, sd, pi, _ = _gmm_1d(x, w * len(x), k)
    P = pi * np.exp(-0.5 * ((x[:, None] - mu) / sd) ** 2) / sd + 1e-300
    data = -np.log(P / P.sum(1, keepdims=True)) * (m.FA / m.FA.mean())[:, None]
    lab = np.argmax(P, axis=1)
    # boundary cost: edge length, cheaper across concave edges (parts meet in concave creases)
    pairs = _face_pairs(m)
    el = np.linalg.norm(m.V[m.edges[:, 0]] - m.V[m.edges[:, 1]], axis=1)[m.ef[:, 1] >= 0]
    f1, f2 = pairs[:, 0], pairs[:, 1]
    th = np.arccos(np.clip(np.einsum("ij,ij->i", m.FN[f1], m.FN[f2]), -1, 1))
    concave = np.einsum("ij,ij->i", m.FC[f2] - m.FC[f1], m.FN[f2] - m.FN[f1]) < 0
    wedge = smoothness * el / el.mean() * np.where(concave, 1.0 - th / math.pi, 1.0)
    nbrs: List[List[Tuple[int, float]]] = [[] for _ in range(len(m.F))]
    for a, b, c in zip(f1.tolist(), f2.tolist(), wedge.tolist()):
        nbrs[a].append((b, c))
        nbrs[b].append((a, c))
    labl = lab.tolist()
    dl = data.tolist()
    for _ in range(10):                        # iterated conditional modes, fixed face order
        changed = 0
        for f in range(len(labl)):
            cost = list(dl[f])
            for g, c in nbrs[f]:
                lg = labl[g]
                for j in range(k):
                    if j != lg:
                        cost[j] += c
            j = min(range(k), key=lambda q: (cost[q], q))
            if j != labl[f]:
                labl[f] = j
                changed += 1
        if not changed:
            break
    lab = np.asarray(labl, np.int64)
    same = lab[f1] == lab[f2]
    comp = _relabel(_components(len(lab), pairs[same]))
    comp = _absorb_small(m, comp, min_area_frac * float(m.FA.sum()))
    stats = {"faces": len(m.F), "clusters": int(k), "means_norm": mu.tolist(), "sdf_min_mm": lo_, "sdf_max_mm": hi_,
             "samples": int(min(len(m.F), max_samples))}
    params = _params("sdf", fit_tol, k=k, max_k=max_k, n_rays=n_rays, cone_deg=cone_deg, smoothness=smoothness,
                     max_samples=max_samples, alpha=alpha, min_area_frac=min_area_frac, min_sep=min_sep)
    return _build(m, comp, "sdf", params, stats, "part", fit_tol, face_score=sdf)


# ---------------------------------------------------------------- A4: primitive fits

def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-300)


def _dist(model: str, p: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Distances of points to a primitive. plane (x, n), sphere (c, r), cylinder (x, a, r), cone (apex, a, half)."""
    if model == "plane":
        return (P - p[:3]) @ _unit(p[3:6])
    if model == "sphere":
        return np.linalg.norm(P - p[:3], axis=1) - p[3]
    if model == "cylinder":
        a = _unit(p[3:6])
        Q = P - p[:3]
        return np.linalg.norm(Q - np.outer(Q @ a, a), axis=1) - p[6]
    a = _unit(p[3:6])
    Q = P - p[:3]
    h = Q @ a
    rho = np.linalg.norm(Q - np.outer(h, a), axis=1)
    return rho * math.cos(p[6]) - h * math.sin(p[6])


def _refine(model: str, p: np.ndarray, P: np.ndarray, iters: int = 20) -> np.ndarray:
    """Levenberg-Marquardt on the point distances with a numerical Jacobian."""
    p = np.asarray(p, float).copy()
    lam = 1e-3
    r = _dist(model, p, P)
    cost = float(r @ r)
    scale = max(float(np.ptp(P, axis=0).max()), 1e-12)
    for _ in range(iters):
        J = np.empty((len(P), len(p)))
        for j in range(len(p)):
            h = 1e-7 * (scale if j < 3 or (model != "cone" and j == 6) or (model == "sphere" and j == 3) else 1.0)
            q = p.copy()
            q[j] += h
            J[:, j] = (_dist(model, q, P) - r) / h
        Hm = J.T @ J
        g = J.T @ r
        ok = False
        for _ in range(8):
            try:
                step = np.linalg.solve(Hm + lam * np.diag(np.diag(Hm) + 1e-12), -g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            q = p + step
            rq = _dist(model, q, P)
            cq = float(rq @ rq)
            if cq < cost:
                p, r, cost, lam, ok = q, rq, cq, lam * 0.3, True
                break
            lam *= 10
        if not ok or cost < 1e-30:
            break
    return p


def _fit_models(P: np.ndarray, Nf: np.ndarray, Af: np.ndarray, Cf: np.ndarray) -> Dict[str, np.ndarray]:
    """Initial fits of every model (before refinement)."""
    out: Dict[str, np.ndarray] = {}
    c0 = P.mean(0)
    Q = P - c0
    w = np.linalg.svd(Q, full_matrices=False)[2][-1]
    out["plane"] = np.r_[c0, w]
    # sphere: |p|^2 = 2 c.p + k
    Am = np.c_[2 * P, np.ones(len(P))]
    sol = np.linalg.lstsq(Am, (P ** 2).sum(1), rcond=None)[0]
    c = sol[:3]
    r2 = sol[3] + c @ c
    if r2 > 0:
        out["sphere"] = np.r_[c, math.sqrt(r2)]
    Wn = Af / Af.sum()
    # cylinder: axis = the direction the normals are orthogonal to
    M = (Nf * Wn[:, None]).T @ Nf
    ev, evec = np.linalg.eigh(M)
    a = evec[:, 0]
    e1 = _unit(np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0]))
    e2 = np.cross(a, e1)
    X = np.c_[Q @ e1, Q @ e2]
    Ac = np.c_[2 * X, np.ones(len(X))]
    s2 = np.linalg.lstsq(Ac, (X ** 2).sum(1), rcond=None)[0]
    rc2 = s2[2] + s2[:2] @ s2[:2]
    if rc2 > 0:
        out["cylinder"] = np.r_[c0 + s2[0] * e1 + s2[1] * e2, a, math.sqrt(rc2)]
    # cone: axis = the direction the normals keep a constant angle to; apex on every tangent plane
    nm = (Nf * Wn[:, None]).sum(0)
    Mc = ((Nf - nm) * Wn[:, None]).T @ (Nf - nm)
    ev2, evec2 = np.linalg.eigh(Mc)
    ac = evec2[:, 0]
    Hm = (Nf * Wn[:, None]).T @ Nf
    rhs = (Nf * Wn[:, None]).T @ np.einsum("ij,ij->i", Nf, Cf)
    try:
        apex = np.linalg.lstsq(Hm, rhs, rcond=None)[0]
        if (P.mean(0) - apex) @ ac < 0:
            ac = -ac
        s = float(np.clip(-(Nf @ ac) @ Wn, -1, 1))       # outward normals lean away from the axis by the half angle
        half = math.asin(abs(s))
        out["cone"] = np.r_[apex, ac, half]
    except np.linalg.LinAlgError:
        pass
    return out


NPARAMS = {"plane": 3, "sphere": 4, "cylinder": 5, "cone": 6}


def fit_primitive(m: Mesh, faces: np.ndarray, fit_tol: float = 1e-3, max_points: int = 4000
                  ) -> Optional[Dict[str, object]]:
    """The simplest primitive (plane, sphere, cylinder, cone) whose RMS vertex distance is at most fit_tol x the
    part diagonal, with its parameters and residuals; None when none fits."""
    faces = np.asarray(faces, np.int64)
    vid = np.unique(m.F[faces])
    P = m.V[vid]
    if len(P) < 4:
        return None
    if len(P) > max_points:
        P = P[np.linspace(0, len(P) - 1, max_points).astype(np.int64)]
    tol = fit_tol * m.diag
    size = float(np.linalg.norm(np.ptp(P, axis=0)))
    init = _fit_models(P, m.FN[faces], m.FA[faces], m.FC[faces])
    for model in PRIMITIVES:
        if model not in init:
            continue
        p = init[model] if model == "plane" else _refine(model, init[model], P)
        d = _dist(model, p, P)
        rms, mx = float(np.sqrt(np.mean(d * d))), float(np.abs(d).max())
        if not rms <= tol:
            continue
        info = _describe(model, p, P, m, faces, size)
        if info is None:
            continue
        info.update({"rms_mm": rms, "max_mm": mx, "rms_rel": rms / m.diag, "max_rel": mx / m.diag,
                     "tol_mm": tol, "params": NPARAMS[model]})
        return info
    return None


def _describe(model, p, P, m: Mesh, faces, size) -> Optional[Dict[str, object]]:
    """Parameters in named form; rejects degenerate fits (a radius far beyond the group, a cone that is a plane)."""
    A = m.FA[faces]
    nmean = _unit((m.FN[faces] * A[:, None]).sum(0))
    if model == "plane":
        n = _unit(p[3:6])
        if n @ nmean < 0:
            n = -n
        return {"type": "plane", "point": p[:3].tolist(), "normal": n.tolist()}
    if model == "sphere":
        if p[3] > 100 * size:
            return None
        return {"type": "sphere", "center": p[:3].tolist(), "radius": float(p[3])}
    a = _unit(p[3:6])
    if model == "cylinder":
        if p[6] > 100 * size:
            return None
        Q = P - p[:3]
        h = Q @ a
        base = p[:3] + a * h.min()
        return {"type": "cylinder", "axis_point": base.tolist(), "axis": a.tolist(), "radius": float(abs(p[6])),
                "length": float(np.ptp(h))}
    half = float(p[6])
    if not (math.radians(0.5) < abs(half) < math.radians(89.5)):
        return None
    if half < 0:
        a, half = -a, -half
    return {"type": "cone", "apex": p[:3].tolist(), "axis": a.tolist(), "half_angle_deg": math.degrees(half)}


# ---------------------------------------------------------------- A5: outer loop and holes (port)

@dataclass
class GroupPolygons:
    outer: np.ndarray                     # (n, 2) counter-clockwise in (u, v)
    holes: List[np.ndarray]               # each (m, 2) clockwise
    origin: np.ndarray
    u: np.ndarray
    v: np.ndarray
    normal: np.ndarray
    loops3d: List[np.ndarray]             # the loops in 3D, outer first
    warnings: List[str]

    @property
    def area(self) -> float:
        return _area2(self.outer) + sum(_area2(h) for h in self.holes)


def _area2(P) -> float:
    P = np.asarray(P, float)
    if len(P) < 3:
        return 0.0
    return 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))


def group_polygons(seg_or_mesh, gid_or_faces, plane=None, F=None) -> GroupPolygons:
    """Boundary loops of a face group projected into a plane (origin, u, v): the largest-area loop as the outer
    (counter-clockwise), the rest as holes (clockwise). Port of Frahan's MeshPlanarPolygonExtractor; Frahan dropped
    open chains silently, here each one is a warning. `plane`: (origin, u, v), default the group's best-fit plane
    with its normal along the group's mean normal. Accepts (Segmentation, group id) or (V, faces, F=F)."""
    if isinstance(seg_or_mesh, Segmentation):
        g = seg_or_mesh.group(gid_or_faces)
        V, Fm, faces = seg_or_mesh.V, seg_or_mesh.F, g.faces
    else:
        V, Fm, faces = np.asarray(seg_or_mesh, float), np.asarray(F, np.int64), np.asarray(gid_or_faces, np.int64)
    T = Fm[faces]
    warnings: List[str] = []
    if plane is None:
        P = V[np.unique(T)]
        o = P.mean(0)
        n = np.linalg.svd(P - o, full_matrices=False)[2][-1]
        A = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]).sum(0)
        if n @ A < 0:
            n = -n
        u = _unit(np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0]))
        v = np.cross(n, u)
    else:
        o, u, v = (np.asarray(x, float) for x in plane)
        u, v = _unit(u), _unit(v)
        n = _unit(np.cross(u, v))
    # directed half-edges; an edge used once (either direction) is a boundary edge
    he = np.r_[T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]
    key = np.minimum(he[:, 0], he[:, 1]) * (len(V) + 1) + np.maximum(he[:, 0], he[:, 1])
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    bd = he[cnt[inv] == 1]
    nxt: Dict[int, List[int]] = {}
    for a, b in bd.tolist():
        nxt.setdefault(a, []).append(b)
    consumed = set()
    loops: List[List[int]] = []
    open_chains = 0
    for a, b in sorted(map(tuple, bd.tolist())):
        if (a, b) in consumed:
            continue
        loop = []
        cur = (a, b)
        closed = False
        while True:
            if cur in consumed:
                closed = cur == (a, b)
                break
            consumed.add(cur)
            loop.append(cur[0])
            outs = [w for w in nxt.get(cur[1], []) if (cur[1], w) not in consumed]
            if not outs:
                closed = cur[1] == a
                break
            cur = (cur[1], min(outs))
        if not closed:
            open_chains += 1
            warnings.append("open boundary chain of {} vertices from vertex {} (non-manifold or pinched border); "
                            "dropped".format(len(loop), loop[0] if loop else -1))
            continue
        if len(loop) >= 3:
            loops.append(loop)
    proj = [np.c_[(V[L] - o) @ u, (V[L] - o) @ v] for L in loops]
    if not proj:
        warnings.append("no closed boundary loop")
        return GroupPolygons(np.zeros((0, 2)), [], o, u, v, n, [], warnings)
    areas = [abs(_area2(p)) for p in proj]
    oi = int(np.argmax(areas))
    outer = proj[oi] if _area2(proj[oi]) > 0 else proj[oi][::-1]
    holes, l3 = [], [V[loops[oi]]]
    for i, p in enumerate(proj):
        if i == oi:
            continue
        holes.append(p if _area2(p) < 0 else p[::-1])
        l3.append(V[loops[i]])
    off = np.abs((V[np.unique(T)] - o) @ n).max()
    if off > 1e-3 * max(float(np.ptp(V[np.unique(T)], axis=0).max()), 1e-300):
        warnings.append("the group is not planar: largest distance {:.4g} from the projection plane".format(off))
    return GroupPolygons(outer, holes, o, u, v, n, l3, warnings)


# ---------------------------------------------------------------- A6: cuboid block frame (port)

_PERMS6 = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))


def _lower_hemisphere(n) -> np.ndarray:
    n = np.asarray(n, float)
    nn = float(np.linalg.norm(n))
    x, y, z = (n / nn) if nn > 0 else n
    flip = z > 1e-12 or (abs(z) <= 1e-12 and (x < -1e-12 or (abs(x) <= 1e-12 and y < 0)))
    return -np.array([x, y, z]) if flip else np.array([x, y, z])


def axial_angle_deg(a, b) -> float:
    a, b = _unit(a), _unit(b)
    return math.degrees(math.acos(min(1.0, abs(float(a @ b)))))


def rotation_from_correlation(M) -> np.ndarray:
    """Horn (1987) unit quaternion: the rotation R maximising sum b.(R a) for M = sum a b^T."""
    S = np.asarray(M, float)
    (Sxx, Sxy, Sxz), (Syx, Syy, Syz), (Szx, Szy, Szz) = S
    Nm = np.array([[Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx],
                   [Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz],
                   [Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy],
                   [Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz]])
    w, vec = np.linalg.eigh(Nm)
    q = vec[:, int(np.argmax(w))]
    q0, q1, q2, q3 = q / np.linalg.norm(q)
    return np.array([[q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)],
                     [2 * (q1 * q2 + q0 * q3), q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3, 2 * (q2 * q3 - q0 * q1)],
                     [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3]])


@dataclass
class FrameFit:
    mode: str                         # cuboid | fallback | unconstrained
    R: Optional[np.ndarray]           # 3x3, columns = the three cut-plane normals; None unless cuboid
    misfits_deg: Optional[List[float]]
    axis_of: Optional[List[int]]
    max_misfit_deg: float
    theta_max_deg: float
    families: List[np.ndarray] = field(default_factory=list)
    weights: List[float] = field(default_factory=list)
    R_attempt: Optional[np.ndarray] = None


def fit_frame(poles, weights=None, iters: int = 3):
    """Port of CuboidFrameFit.Fit: (R, misfits_deg, axis_of). Seeds with the 6-permutation Wahba problem on the three
    strongest families, then refines nearest-axis assignment and signs over all families."""
    m = len(poles)
    if m < 2:
        raise ValueError("a cuboid frame needs at least 2 family poles")
    P = [_lower_hemisphere(p) for p in poles]
    w = [1.0] * m if weights is None else [float(x) for x in weights]
    order = sorted(range(m), key=lambda i: (-w[i], i))
    if m == 2:
        top = [P[order[0]], P[order[1]], _lower_hemisphere(np.cross(P[order[0]], P[order[1]]))]
        wtop = [w[order[0]], w[order[1]], 1e-6]
    else:
        top = [P[order[i]] for i in range(3)]
        wtop = [w[order[i]] for i in range(3)]
    best_R, best_score = None, math.inf
    for perm in _PERMS6:
        sgn = [1.0 if top[i][perm[i]] >= 0 else -1.0 for i in range(3)]
        Rp = None
        for _ in range(iters):
            M = np.zeros((3, 3))
            for i in range(3):
                M[perm[i]] += wtop[i] * sgn[i] * top[i]
            Rp = rotation_from_correlation(M)
            sgn = [1.0 if top[i] @ Rp[:, perm[i]] >= 0 else -1.0 for i in range(3)]
        score = max(axial_angle_deg(top[i], Rp[:, perm[i]]) for i in range(3))
        if score < best_score:
            best_score, best_R = score, Rp
    R = best_R
    for _ in range(iters):
        M = 1e-6 * R.T.copy()
        for i in range(m):
            j = min(range(3), key=lambda kk: (axial_angle_deg(P[i], R[:, kk]), kk))
            s = 1.0 if P[i] @ R[:, j] >= 0 else -1.0
            M[j] += w[i] * s * P[i]
        R = rotation_from_correlation(M)
    mis, ax = [], []
    for i in range(m):
        a = [axial_angle_deg(P[i], R[:, kk]) for kk in range(3)]
        j = int(np.argmin(a))
        mis.append(a[j])
        ax.append(j)
    return R, mis, ax


def cuboid_frame(poles, weights=None, alpha95_deg=None, theta_max_deg: float = 15.0, iters: int = 3) -> FrameFit:
    """Port of CuboidFrameFit.FitWithGate: keep the cube when every family misfit is at most
    max(theta_max_deg, 2 alpha95); else `fallback` with no frame. The 15 degree gate was tuned for joint sets in rock
    (Frahan G12), not for sawn blanks."""
    m = len(poles)
    if m < 3:
        return FrameFit("unconstrained", None, None, None, float("nan"), theta_max_deg)
    R, mf, ax = fit_frame(poles, weights, iters)
    keep = True
    for i in range(m):
        a95 = alpha95_deg[i] if alpha95_deg is not None and i < len(alpha95_deg) else float("nan")
        guard = theta_max_deg if not math.isfinite(a95) else max(theta_max_deg, 2.0 * a95)
        if mf[i] > guard:
            keep = False
    return FrameFit("cuboid" if keep else "fallback", R if keep else None, mf, ax, max(mf), theta_max_deg,
                    R_attempt=R)


def normal_families(normals, weights, cluster_deg: float = 10.0):
    """Greedy axial clustering of normals (heaviest first): (family poles, family weights). A normal joins the first
    family within cluster_deg (axial), and the family pole is the weighted mean of its sign-aligned members."""
    N = [_unit(n) for n in normals]
    w = [float(x) for x in weights]
    order = sorted(range(len(N)), key=lambda i: (-w[i], i))
    fams: List[List[int]] = []
    poles: List[np.ndarray] = []
    for i in order:
        for f, p in enumerate(poles):
            if axial_angle_deg(N[i], p) <= cluster_deg:
                fams[f].append(i)
                acc = sum(w[j] * (N[j] if N[j] @ poles[f] >= 0 else -N[j]) for j in fams[f])
                poles[f] = _unit(acc)
                break
        else:
            fams.append([i])
            poles.append(N[i])
    return poles, [sum(w[j] for j in f) for f in fams]


def block_frame(seg: Segmentation, kinds: Sequence[str] = ("plane",), min_area_frac: float = 0.01,
                cluster_deg: float = 10.0, theta_max_deg: float = 15.0) -> FrameFit:
    """Block frame of a roughly cuboid blank from its face groups: the normals of the groups of the given kinds
    (area at least min_area_frac of the part's area) are clustered into families (cluster_deg), weighted by area,
    and fitted with the gated cuboid frame. On a scan, use the roughness or VSA groups and kinds=None for all."""
    tot = sum(g.area for g in seg.groups)
    gs = [g for g in seg.groups if (kinds is None or g.kind in kinds) and g.area >= min_area_frac * tot]
    poles, w = normal_families([g.normal for g in gs], [g.area for g in gs], cluster_deg)
    fit = cuboid_frame(poles, w, theta_max_deg=theta_max_deg)
    fit.families, fit.weights = poles, w
    return fit


# ---------------------------------------------------------------- A7: stable resting faces (port of the idea)

@dataclass
class RestFace:
    normal: np.ndarray                # outward unit normal of the merged hull facet
    centroid: np.ndarray
    area: float
    area_fraction: float
    triangles: np.ndarray             # hull triangle ids
    stable: bool
    margin_mm: float                  # CoM distance inside (> 0) or outside (< 0) the support polygon
    margin_rel: float                 # margin / sqrt(area) (Frahan's ComMargin)
    tip_dir: Optional[np.ndarray] = None


@dataclass
class RestAnalysis:
    hull_V: np.ndarray
    hull_F: np.ndarray
    com: np.ndarray
    com_source: str
    hull_area: float
    hull_volume: float
    faces: List[RestFace]             # by descending area
    axes: np.ndarray                  # rows: long, mid, thin principal axes of the hull vertices
    extents: np.ndarray               # spans along long, mid, thin

    @property
    def stable(self) -> List[RestFace]:
        return [f for f in self.faces if f.stable]

    def best(self) -> Optional[RestFace]:
        """The largest stable face (margin breaks ties); else the largest face (Frahan BestRestingFace)."""
        st = self.stable
        if st:
            return max(st, key=lambda f: (f.area, f.margin_rel))
        return self.faces[0] if self.faces else None


def convex_hull(P) -> Tuple[np.ndarray, np.ndarray]:
    """Convex hull (V, F outward) by manifold3d (Apache-2.0)."""
    import manifold3d as mf  # noqa: PLC0415
    h = mf.Manifold.hull_points(np.ascontiguousarray(np.asarray(P, float)))
    me = h.to_mesh()
    V = np.array(me.vert_properties, dtype=float)[:, :3]
    F = np.array(me.tri_verts, dtype=np.int64)
    if len(F) and _signed_volume(V, F) < 0:
        F = F[:, [0, 2, 1]]
    return V, F


def rest_faces(V, F, merge_dot: float = 0.94, min_area_frac: float = 0.04, com=None) -> RestAnalysis:
    """Stable resting faces of a blank (Frahan StoneShape): hull triangles grown into facets while their normal is
    within acos(merge_dot) (about 20 degrees) of the seed's, seeds by descending area; facets of at least
    min_area_frac of the hull area are kept; a facet is stable when the centre of mass lies over its support polygon
    (lithocam.offcut._stability on the facet's vertices, gravity along the facet normal). CoM: given, else the
    part's own volume centroid when the mesh is closed (Frahan used the hull's centroid), else the hull's."""
    from .offcut import _stability  # noqa: PLC0415
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    HV, HF = convex_hull(V)
    hm = _topology(HV, HF)
    if com is not None:
        c, src = np.asarray(com, float), "given"
    else:
        try:
            m = prepare(V, F)
            if not m.closed:
                raise ValueError
            c, src = volume_centroid(m.V, m.F), "part volume centroid"
        except ValueError:
            c, src = volume_centroid(HV, HF), "hull volume centroid"
    tot = float(hm.FA.sum())
    order = np.lexsort((np.arange(len(HF)), -hm.FA))
    assigned = -np.ones(len(HF), np.int64)
    facets: List[List[int]] = []
    for s in order.tolist():
        if assigned[s] >= 0:
            continue
        fid = len(facets)
        assigned[s] = fid
        q, out = [s], []
        while q:
            t = q.pop(0)
            out.append(t)
            for nb in hm.adj[t].tolist():
                if nb >= 0 and assigned[nb] < 0 and hm.FN[nb] @ hm.FN[s] >= merge_dot:
                    assigned[nb] = fid
                    q.append(nb)
        facets.append(sorted(out))
    faces: List[RestFace] = []
    for tri in facets:
        tri = np.asarray(tri, np.int64)
        A = hm.FA[tri]
        area = float(A.sum())
        if area < min_area_frac * tot:
            continue
        n = _unit((hm.FN[tri] * A[:, None]).sum(0))
        cen = (hm.FC[tri] * A[:, None]).sum(0) / area
        pts = HV[np.unique(HF[tri])]
        margin, tip, _, _ = _stability(pts, c, n)        # resting on this facet: gravity along its outward normal
        margin = float(margin)
        faces.append(RestFace(n, cen, area, area / tot, tri, margin > 0, margin, margin / max(math.sqrt(area), 1e-9),
                              None if tip is None else np.asarray(tip, float)))
    faces.sort(key=lambda f: -f.area)
    Q = HV - HV.mean(0)
    w, vec = np.linalg.eigh(Q.T @ Q)
    axes = vec[:, ::-1].T
    ext = np.array([float(np.ptp(HV @ a)) for a in axes])
    return RestAnalysis(HV, HF, c, src, tot, _signed_volume(HV, HF), faces, axes, ext)
