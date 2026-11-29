# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Automatic edge detection for machining operations (numpy only; OCP for STEP).

Finds the edges a machinist picks by hand on a part and returns them as ordered, oriented polylines that drive an
existing operation without hand picking:

    es = detect(V, F)                                  # or detect("part.stl"), detect("part.step")
    for c in es.chains: print(c.id, c.kind, c.op, round(c.length, 1))
    inp = to_operation(es.select(kind="convex", op="chamfer"), "chamfer", width=2.0)
    moves = studio.ops.chamfer(tris, mesh, tool, stock, **inp["params"])

Classes (`EdgeChain.kind`):

- `convex`: a sharp outside edge (arris). The normal turns by at least `angle_hi` across the edge and the other
  face lies below the plane of the first.
- `concave`: a sharp inside edge (valley, inside corner, groove bottom).
- `boundary`: an open border of the mesh (or a B-rep edge with one face).
- `silhouette`: for a tool axis a, the edges between a face that faces the tool (n.a > sin(silhouette_deg)) and one
  that does not. Only with `silhouette=True`.
- `ridge`, `valley`: smooth feature lines on scanned or organic meshes, where the radius of curvature across the line
  is below `radius_max` (lithocam.statue.feature_lines, with thresholds made relative here).
- `tangent`: STEP only, a G1 edge between two faces (a fillet boundary). Reported with `include_tangent=True`.

Method. Face normals of the consistently oriented mesh (lithocam.meshfix.orient_faces when needed), optionally
smoothed by bilateral normal filtering (Zheng, Fu, Au and Tai 2011, "Bilateral normal filtering for mesh denoising",
IEEE TVCG 17(10) 1521-1530) for scanned meshes. The angle between the two face normals of an edge is its crease angle;
the edge is convex when (c2 - c1).(n2 - n1) > 0 for the face centroids c and normals n. Hysteresis: an edge of at least
`angle_lo` is kept only when its connected run of the same class holds an edge of at least `angle_hi`. Chaining joins
edges of one class through vertices of degree 2 and splits at junctions and at turns above `corner_deg`; short spurs
at junctions (noise) are pruned and the chains rebuilt. STEP: each B-rep edge is sampled to a chord tolerance, both
face normals are evaluated on it (BRepGProp_Face, orientation-aware) and the edge is convex when the second normal
points away from the first face's material side; edges of one class that meet tangentially are joined.

Scale. Every threshold is an angle, a fraction of the part's bounding-box diagonal, or a machining length the caller
states (`tool_radius`, `min_length_mm`). No absolute constant enters, so a part scaled by 0.1 or 10 gives the same
chains (and the same ids: they hash the geometry normalised by the bounding box).

Orientation. A chain runs with the material on its right seen from the reference axis (default +z), the climb
direction of a clockwise spindle (as studio.ops.top_outline). An edge along the axis runs towards +axis. Closed
chains start at their lexicographically smallest point. `normal_left` and `normal_right` are the face normals on the
left and right of the travel direction, seen from outside the part.

    python -m lithocam.edgedetect part.stl [--json edges.json] [--axis 0,0,1] [--silhouette]
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import fastnp as _fastnp

KINDS = ("convex", "concave", "boundary", "silhouette", "ridge", "valley", "tangent")
_ORDER = {k: i for i, k in enumerate(KINDS)}

# Operations a chain can drive. "planned" steps exist in the studio catalog without a generator.
OPS = {
    "chamfer": "studio step `chamfer` (studio.ops.chamfer, paths); edge easing with a V-bit or chamfer bit",
    "engrave": "studio step `engrave` (studio.ops.engrave, paths); 2.5D V-bit trace",
    "disc_cut": "studio step `disc_cut` (lithocam.discsaw.profile_cuts, outline); saw cut along a closed outline",
    "statue_trace": "statue.trace_passes (FeatureLine list); V-tool trace of a valley or groove",
    "statue_rest": "statue.pencil_passes (FeatureLine list); ball or tapered-ball pencil along a valley",
    "edge_profile": "studio step `edge_profile` (planned, no generator); profile wheel on a non-top arris",
    "none": "reported only",
}


@dataclass
class Params:
    """Detection parameters. Angles in degrees; `min_length`, `radius_max` and `chord` are fractions of the
    bounding-box diagonal; `min_length_mm` and `tool_radius` are in model units (mm) and override the fractions."""

    angle_hi: float = 30.0          # crease angle that seeds a chain (normal change across the edge)
    angle_lo: float = 15.0          # hysteresis floor: weaker edges join only a run that holds a seed
    corner_deg: float = 50.0        # a turn above this splits a chain
    fold_deg: float = 175.0         # mesh: a crease above this is a fold of the tessellation (a defect), not an edge
    min_length: float = 0.01        # shortest chain kept, fraction of the diagonal
    min_length_mm: float = 0.0      # shortest chain kept, mm (overrides min_length when > 0)
    tool_radius: float = 0.0        # mm; > 0 sets min_length_mm = 2 tool_radius and radius_max = tool_radius (unless given)
    radius_max: float = 0.02        # smooth lines: curvature radius below this, fraction of the diagonal
    radius_max_mm: float = 0.0      # smooth lines: the same in mm (overrides radius_max when > 0)
    denoise: int = 0                # bilateral normal filtering iterations (scanned meshes: 3 to 10)
    sigma_r: float = 0.35           # bilateral filter range width on |n_i - n_j|
    axis: Tuple[float, float, float] = (0.0, 0.0, 1.0)   # tool axis for silhouettes, top edges and orientation
    silhouette: bool = False        # report silhouette chains for `axis`
    silhouette_deg: float = 1.0     # a face faces the tool when n.a > sin(silhouette_deg)
    smooth_lines: bool = True       # report ridge and valley lines (curvature)
    include_tangent: bool = False   # STEP: report G1 edges
    top_deg: float = 1.0            # an edge is a top edge when one face is within top_deg of the axis
    chord: float = 1e-4             # STEP: chord tolerance of the edge sampling, fraction of the diagonal
    sample_deg: float = 5.0         # STEP: largest tangent turn between two samples of an edge, deg
    weld: float = 1e-9              # soup welding quantum, fraction of the diagonal
    prune_spurs: bool = True

    def lengths(self, diag: float) -> Tuple[float, float]:
        """(shortest chain, smooth-line radius) in model units."""
        lmin = self.min_length_mm if self.min_length_mm > 0 else (
            2.0 * self.tool_radius if self.tool_radius > 0 else self.min_length * diag)
        rmax = self.radius_max_mm if self.radius_max_mm > 0 else (
            self.tool_radius if self.tool_radius > 0 else self.radius_max * diag)
        return float(lmin), float(rmax)


@dataclass
class EdgeChain:
    id: str
    kind: str
    points: np.ndarray               # (n, 3), closed chains do not repeat the first point
    tangents: np.ndarray             # (n, 3) unit, along the travel direction
    normal_left: np.ndarray          # (n, 3) unit face normal left of the travel (seen from outside)
    normal_right: np.ndarray         # (n, 3)
    closed: bool
    length: float
    angle_deg: float                 # mean crease angle (normal change); smooth lines: 0
    angle_min_deg: float
    angle_max_deg: float
    vertices: np.ndarray             # mesh vertex ids along the chain (-1 for STEP)
    op: str = "none"                 # suggested operation (a key of OPS)
    alternatives: List[str] = field(default_factory=list)
    note: str = ""
    extra: Dict[str, object] = field(default_factory=dict)   # top_edge, planar, opening_deg, radius_min, brep kinds

    @property
    def bisector(self) -> np.ndarray:
        """Unit vectors between the two face normals (the outward direction of the edge, the trace tool axis)."""
        b = self.normal_left + self.normal_right
        return b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-30)

    def closed_points(self) -> np.ndarray:
        return np.vstack([self.points, self.points[:1]]) if self.closed else self.points

    def to_dict(self, decimals: int = 6) -> Dict[str, object]:
        r = lambda a: np.round(np.asarray(a, float), decimals).tolist()   # noqa: E731
        return {"id": self.id, "kind": self.kind, "closed": self.closed, "length": round(self.length, decimals),
                "angle_deg": round(self.angle_deg, 3), "angle_min_deg": round(self.angle_min_deg, 3),
                "angle_max_deg": round(self.angle_max_deg, 3), "op": self.op, "alternatives": self.alternatives,
                "note": self.note, "extra": self.extra, "points": r(self.points), "tangents": r(self.tangents),
                "normal_left": r(self.normal_left), "normal_right": r(self.normal_right),
                "vertices": np.asarray(self.vertices).astype(int).tolist()}


@dataclass
class FaceGroup:
    """A face region bounded by detected creases and borders (mesh), or one B-rep face (STEP)."""
    id: str
    kind: str                        # "planar" or "smooth" (mesh); the B-rep surface type (STEP)
    faces: np.ndarray                # triangle indices into EdgeSet.F
    area: float
    centroid: np.ndarray
    normal: np.ndarray               # area-weighted mean unit normal
    planar: bool
    flatness: float                  # largest vertex distance from the best-fit plane, fraction of the diagonal
    chains: List[str] = field(default_factory=list)   # ids of the chains on its border or inside it
    brep_face: Optional[int] = None  # STEP: the face's index in the file's face order

    def to_dict(self, decimals: int = 6) -> Dict[str, object]:
        return {"id": self.id, "kind": self.kind, "triangles": int(len(self.faces)),
                "area": round(self.area, decimals), "centroid": np.round(self.centroid, decimals).tolist(),
                "normal": np.round(self.normal, decimals).tolist(), "planar": self.planar,
                "flatness": round(self.flatness, 9), "chains": self.chains, "brep_face": self.brep_face}


@dataclass
class EdgeSet:
    chains: List[EdgeChain]
    diagonal: float
    bbox: Tuple[Tuple[float, float, float], Tuple[float, float, float]]
    params: Dict[str, object]
    stats: Dict[str, object]
    source: str = "mesh"
    groups: List[FaceGroup] = field(default_factory=list)
    V: Optional[np.ndarray] = None           # the mesh the chains and groups refer to (STEP: its tessellation)
    F: Optional[np.ndarray] = None
    face_group: Optional[np.ndarray] = None  # (len(F),) index into groups

    def group(self, gid: str) -> FaceGroup:
        for g in self.groups:
            if g.id == gid:
                return g
        raise KeyError(gid)

    def select_groups(self, kind=None, planar=None, ids=None) -> List[FaceGroup]:
        kinds = {kind} if isinstance(kind, str) else (set(kind) if kind else None)
        want = set(ids) if ids else None
        return [g for g in self.groups if (kinds is None or g.kind in kinds) and (planar is None or g.planar == planar)
                and (want is None or g.id in want)]

    def select(self, kind=None, op=None, min_length: float = 0.0, ids=None) -> List[EdgeChain]:
        """Chains of the given kind(s) / suggested op(s) / ids, at least `min_length` long."""
        kinds = {kind} if isinstance(kind, str) else (set(kind) if kind else None)
        ops = {op} if isinstance(op, str) else (set(op) if op else None)
        want = set(ids) if ids else None
        return [c for c in self.chains if (kinds is None or c.kind in kinds) and (ops is None or c.op in ops)
                and (want is None or c.id in want) and c.length >= min_length]

    def get(self, cid: str) -> EdgeChain:
        for c in self.chains:
            if c.id == cid:
                return c
        raise KeyError(cid)

    def counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for c in self.chains:
            out[c.kind] = out.get(c.kind, 0) + 1
        return out

    def to_json(self, decimals: int = 6) -> str:
        return json.dumps({"source": self.source, "diagonal": self.diagonal, "bbox": self.bbox,
                           "params": self.params, "stats": self.stats,
                           "chains": [c.to_dict(decimals) for c in self.chains],
                           "groups": [g.to_dict(decimals) for g in self.groups]}, indent=1)


# ---------------------------------------------------------------- entry points

def detect(part, F=None, params: Optional[Params] = None, **kw) -> EdgeSet:
    """Edges of a part: detect(V, F), detect(tris (n, 3, 3)), detect("part.stl"), detect("part.step").
    Keyword arguments override `params` fields."""
    if isinstance(part, str) or hasattr(part, "__fspath__"):
        p = str(part)
        if p.lower().endswith((".step", ".stp")):
            return detect_step(p, params, **kw)
        from .viz import read_stl  # noqa: PLC0415
        return detect_tris(read_stl(p), params, **kw)
    if F is not None:
        return detect_mesh(part, F, params, **kw)
    return detect_tris(part, params, **kw)


def _params(params: Optional[Params], kw) -> Params:
    p = Params(**asdict(params)) if params is not None else Params()
    for k, v in kw.items():
        if not hasattr(p, k):
            raise TypeError("unknown parameter '{}'".format(k))
        setattr(p, k, v)
    if not (0.0 < p.angle_lo <= p.angle_hi < 180.0):
        raise ValueError("need 0 < angle_lo <= angle_hi < 180 degrees")
    return p


def weld(tris, quantum_rel: float = 1e-9) -> Tuple[np.ndarray, np.ndarray]:
    """Shared vertices of a triangle soup (n, 3, 3), with a quantum relative to the bounding-box diagonal;
    degenerate faces dropped."""
    P = np.asarray(tris, dtype=float).reshape(-1, 3)
    if not len(P):
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    lo = P.min(0)
    q = max(float(np.linalg.norm(P.max(0) - lo)), 1e-300) * float(quantum_rel)
    K = np.round((P - lo) / q).astype(np.int64)
    _, first, inv = np.unique(K, axis=0, return_index=True, return_inverse=True)
    V = P[first]
    F = np.asarray(inv).reshape(-1, 3)
    keep = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    return V, F[keep]


def detect_tris(tris, params: Optional[Params] = None, **kw) -> EdgeSet:
    p = _params(params, kw)
    V, F = weld(tris, p.weld)
    return detect_mesh(V, F, p)


# ---------------------------------------------------------------- mesh topology

def _edge_table(F: np.ndarray, nv: int):
    """Undirected edges (E, 2) with their faces (E, 2) (-1: none) and face counts; the edge of each face corner
    (m, 3) (corner k is the edge from vertex k to vertex k+1)."""
    m = len(F)
    a = F.reshape(-1)
    b = F[:, [1, 2, 0]].reshape(-1)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key = lo.astype(np.int64) * nv + hi
    order = np.argsort(key, kind="stable")
    ks = key[order]
    start = np.r_[True, ks[1:] != ks[:-1]]
    eid_sorted = np.cumsum(start) - 1
    eid = np.empty_like(eid_sorted)
    eid[order] = eid_sorted
    starts = np.nonzero(start)[0]
    E = len(starts)
    first = order[start]
    edges = np.stack([lo[first], hi[first]], 1)
    count = np.bincount(eid, minlength=E)
    # first and second face of each edge (in face order: the sort is stable)
    face_of = np.repeat(np.arange(m), 3)
    rank = np.arange(len(order)) - starts[eid_sorted]
    sel = rank < 2
    ef = np.full((E, 2), -1, np.int64)
    ef[eid_sorted[sel], rank[sel]] = face_of[order[sel]]
    # direction of each half-edge relative to (lo, hi): +1 forward
    hd = np.where(a < b, 1, -1)
    return edges, ef, count, eid.reshape(m, 3), hd.reshape(m, 3)


def _consistent(ef, count, corner_eid, hdir) -> bool:
    """True when every manifold interior edge is used in opposite directions by its two faces."""
    E = len(ef)
    s = np.zeros(E, np.int64)
    np.add.at(s, corner_eid.reshape(-1), hdir.reshape(-1))
    inner = count == 2
    return bool(np.all(s[inner] == 0))


def _face_geometry(V, F):
    A = V[F]
    c = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0])
    ln = np.linalg.norm(c, axis=1)
    return A.mean(1), c / np.maximum(ln, 1e-300)[:, None], 0.5 * ln


def _signed_volume(V, F) -> float:
    A = V[F]
    return float(np.einsum("ij,ij->i", A[:, 0], np.cross(A[:, 1], A[:, 2])).sum() / 6.0)


def bilateral_normals(FN, FC, FA, pairs, iters: int, sigma_r: float = 0.35) -> np.ndarray:
    """Bilateral normal filtering (Zheng et al. 2011) over edge-adjacent faces: each normal becomes the area-, distance-
    and normal-weighted mean of itself and its neighbours; sigma_s is the mean centroid distance of the pairs."""
    N = FN.copy()
    if iters <= 0 or not len(pairs):
        return N
    i, j = pairs[:, 0], pairs[:, 1]
    d2 = np.einsum("ij,ij->i", FC[i] - FC[j], FC[i] - FC[j])
    ss2 = 2.0 * max(float(np.mean(np.sqrt(d2))) ** 2, 1e-300)
    ws = np.exp(-d2 / ss2)
    sr2 = 2.0 * float(sigma_r) ** 2
    for _ in range(int(iters)):
        dn = N[i] - N[j]
        w = ws * np.exp(-np.einsum("ij,ij->i", dn, dn) / sr2)
        acc = N * FA[:, None]
        for k in range(3):
            acc[:, k] += np.bincount(i, w * FA[j] * N[j, k], len(N)) + np.bincount(j, w * FA[i] * N[i, k], len(N))
        N = acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-300)
    return N


# ---------------------------------------------------------------- chaining (shared by the mesh and STEP paths)

class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        p = self.p
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.p[rb] = ra
            else:
                self.p[ra] = rb


def _walk(na: np.ndarray, nb: np.ndarray, d_a: np.ndarray, d_b: np.ndarray, corner_deg: float):
    """Chains of pieces. Piece i joins node na[i] to node nb[i]; d_a[i] is its unit direction leaving na[i], d_b[i]
    its unit direction arriving at nb[i]. Returns [(pieces, reversed flags, closed)]. A node splits a chain when its
    degree is not 2 or the turn through it exceeds corner_deg."""
    n = len(na)
    if n == 0:
        return []
    nodes = np.concatenate([na, nb])
    pid = np.concatenate([np.arange(n), np.arange(n)])
    end = np.concatenate([np.zeros(n, np.int64), np.ones(n, np.int64)])   # 0: piece leaves this node at its start
    order = np.lexsort((end, pid, nodes))
    nodes_s, pid_s, end_s = nodes[order], pid[order], end[order]
    uniq, st, deg = np.unique(nodes_s, return_index=True, return_counts=True)
    inc: Dict[int, List[Tuple[int, int]]] = {}
    for u, s, d in zip(uniq.tolist(), st.tolist(), deg.tolist()):
        inc[u] = list(zip(pid_s[s:s + d].tolist(), end_s[s:s + d].tolist()))
    cos_c = math.cos(math.radians(corner_deg))

    def out_dir(p, e):            # direction leaving the node along piece p (e: which end sits at the node)
        return d_a[p] if e == 0 else -d_b[p]

    brk = set()
    for u, lst in inc.items():
        if len(lst) != 2:
            brk.add(u)
            continue
        (p1, e1), (p2, e2) = lst
        if p1 == p2:              # a piece that closes on itself
            brk.add(u)
            continue
        # arriving along p1 then leaving along p2: turn = angle(-out1, out2)
        if float(np.dot(-out_dir(p1, e1), out_dir(p2, e2))) < cos_c:
            brk.add(u)
    used = np.zeros(n, bool)
    out = []
    for p in range(n):            # a piece that closes on itself and touches nothing else: a closed loop
        if na[p] == nb[p] and len(inc[int(na[p])]) == 2:
            used[p] = True
            out.append(([p], [False], True))

    def follow(p, e):             # start at piece p from its end e (0: forward)
        seq, rev = [], []
        while True:
            used[p] = True
            seq.append(p)
            rev.append(e == 1)
            far = nb[p] if e == 0 else na[p]
            if far in brk:
                return seq, rev, False
            nxt = [(q, f) for q, f in inc[far] if q != p]
            if not nxt:
                return seq, rev, False
            q, f = nxt[0]
            if used[q]:
                return seq, rev, True
            p, e = q, f

    for u in sorted(brk):
        for p, e in inc[u]:
            if not used[p]:
                seq, rev, _ = follow(p, e)
                out.append((seq, rev, False))
    for p in range(n):            # loops without a break node
        if not used[p]:
            seq, rev, closed = follow(p, 0)
            out.append((seq, rev, closed))
    return out


def _chain_length(P: np.ndarray, closed: bool) -> float:
    Q = np.vstack([P, P[:1]]) if closed else P
    return float(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()) if len(Q) > 1 else 0.0


# ---------------------------------------------------------------- mesh detection

@dataclass
class _Pieces:
    """Per-piece data, rows of two points (mesh edges) or a list of polylines (STEP edges)."""
    kind: str
    na: np.ndarray
    nb: np.ndarray
    P: list                         # per piece (k, 3)
    NA: list
    NB: list
    SA: list                        # side of face A: a vector from the edge into face A
    ANG: list                       # per piece (k,) crease angle, deg
    VID: list                       # per piece (k,) vertex ids or -1
    extra: list                     # per piece dict


def detect_mesh(V, F, params: Optional[Params] = None, **kw) -> EdgeSet:
    """Edges of a triangle mesh (V (n, 3), F (m, 3)). See the module text."""
    p = _params(params, kw)
    t0 = time.perf_counter()
    V = np.asarray(V, dtype=float)
    F = np.asarray(F, dtype=np.int64)
    lo, hi = V.min(0), V.max(0)
    diag = float(np.linalg.norm(hi - lo))
    if not diag > 0:
        raise ValueError("empty or degenerate mesh")
    stats: Dict[str, object] = {"vertices": int(len(V)), "faces": int(len(F))}
    edges, ef, count, ceid, hdir = _edge_table(F, len(V))
    if not _consistent(ef, count, ceid, hdir):
        from .meshfix import orient_faces  # noqa: PLC0415
        F = orient_faces(F)
        edges, ef, count, ceid, hdir = _edge_table(F, len(V))
        stats["reoriented"] = True
    closed = bool(np.all(count == 2))
    if closed and _signed_volume(V, F) < 0:
        F = F[:, [0, 2, 1]]
        edges, ef, count, ceid, hdir = _edge_table(F, len(V))
        stats["flipped"] = True
    stats["closed"] = closed
    stats["nonmanifold_edges"] = int(np.sum(count > 2))
    FC, FN, FA = _face_geometry(V, F)
    inner = np.nonzero(count == 2)[0]
    pairs = ef[inner]
    if p.denoise > 0:
        FN = bilateral_normals(FN, FC, FA, pairs, p.denoise, p.sigma_r)
    t1 = time.perf_counter()

    f1, f2 = pairs[:, 0], pairs[:, 1]
    cosang = np.clip(np.einsum("ij,ij->i", FN[f1], FN[f2]), -1.0, 1.0)
    ang = np.degrees(np.arccos(cosang))
    convex = np.einsum("ij,ij->i", FC[f2] - FC[f1], FN[f2] - FN[f1]) > 0
    lmin, rmax = p.lengths(diag)
    pieces: List[_Pieces] = []
    fold = ang > p.fold_deg                # the two faces back to back: a folded (defective) tessellation
    stats["folds"] = int(fold.sum())
    cand_all = (ang >= p.angle_lo) & ~fold
    for kind, sel in (("convex", cand_all & convex), ("concave", cand_all & ~convex)):
        idx = inner[sel]
        a_sel = ang[sel]
        keep = _hysteresis(edges[idx], a_sel, p.angle_hi)
        pieces.append(_mesh_pieces(kind, idx[keep], edges, ef, V, FN, FC, ang_full=_scatter(inner, ang, len(edges))))
    bnd = np.nonzero(count == 1)[0]
    if len(bnd):
        pieces.append(_mesh_pieces("boundary", bnd, edges, ef, V, FN, FC, None))
    if p.silhouette:
        a = _unit(np.asarray(p.axis, float))
        up = FN @ a > math.sin(math.radians(p.silhouette_deg))
        sil = inner[up[f1] != up[f2]]
        sb = bnd[up[ef[bnd, 0]]]
        pieces.append(_mesh_pieces("silhouette", np.concatenate([sil, sb]), edges, ef, V, FN, FC,
                                   _scatter(inner, ang, len(edges))))
    t2 = time.perf_counter()
    chains: List[EdgeChain] = []
    for pc in pieces:
        chains += _build_chains(pc, p, lmin, V)
    t3 = time.perf_counter()
    if p.smooth_lines:
        crease_v = np.zeros(len(V), bool)
        crease_v[edges[inner[cand_all]].reshape(-1)] = True
        crease_v[edges[bnd].reshape(-1)] = True
        chains += _smooth_chains(V, F, FN, FC, FA, crease_v, lmin, rmax, p, edges)
    t4 = time.perf_counter()
    es = _finish(chains, lo, hi, diag, p, stats, "mesh")
    _mesh_groups(es, V, F, FN, FC, FA, edges, ef, count)
    stats["timing_s"] = {"topology": round(t1 - t0, 4), "classify": round(t2 - t1, 4), "chain": round(t3 - t2, 4),
                         "smooth": round(t4 - t3, 4), "groups": round(time.perf_counter() - t4, 4)}
    return es


# ---------------------------------------------------------------- face groups

def _components(m: int, pairs: np.ndarray) -> np.ndarray:
    """Connected-component label (the smallest member index) of m items joined by the pairs (hook and jump)."""
    lab = np.arange(m)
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


def _chain_pairs(c: EdgeChain) -> np.ndarray:
    v = np.asarray(c.vertices, np.int64)
    if len(v) < 2 or np.any(v < 0):
        return np.zeros((0, 2), np.int64)
    P = np.c_[v[:-1], v[1:]]
    return np.vstack([P, [[v[-1], v[0]]]]) if c.closed else P


def _group_geometry(V, F, faces, FN, FA, diag):
    A = FA[faces]
    area = float(A.sum())
    C = V[F[faces]].mean(1)
    cen = (C * A[:, None]).sum(0) / max(area, 1e-300)
    n = (FN[faces] * A[:, None]).sum(0)
    n = n / max(float(np.linalg.norm(n)), 1e-300)
    P = V[np.unique(F[faces])]
    Q = P - P.mean(0)
    if len(P) >= 3:
        w = np.linalg.svd(Q, full_matrices=False)[2][-1]
        flat = float(np.ptp(Q @ w)) / diag
    else:
        flat = 0.0
    return area, cen, n, flat


def _group_id(prefix, kind, cen, area, lo, diag) -> str:
    h = hashlib.sha1(repr((kind, _qkey(cen, lo, diag, 1e-4), round(area / diag ** 2, 4))).encode()).hexdigest()[:10]
    return "{}-{}".format(prefix, h)


def _set_groups(es: EdgeSet, groups: List[FaceGroup], label: np.ndarray, chain_groups: Dict[str, set]) -> None:
    """Sort groups deterministically, give ids, and link chains and groups both ways."""
    lo = np.asarray(es.bbox[0], float)
    diag = es.diagonal
    order = sorted(range(len(groups)), key=lambda i: (_qkey(groups[i].centroid, lo, diag), round(groups[i].area / diag ** 2, 9)))
    remap = np.empty(len(groups), np.int64)
    out, seen = [], {}
    for new, i in enumerate(order):
        g = groups[i]
        remap[i] = new
        gid = _group_id("FB" if g.brep_face is not None else "FG", g.kind, g.centroid, g.area, lo, diag)
        if gid in seen:
            seen[gid] += 1
            gid = "{}.{}".format(gid, seen[gid])
        else:
            seen[gid] = 0
        g.id = gid
        out.append(g)
    es.groups = out
    es.face_group = remap[label] if len(label) else label
    for c in es.chains:
        ids = sorted(out[int(remap[k])].id for k in chain_groups.get(c.id, ()))
        c.extra["groups"] = ids
        for gid in ids:
            es.group(gid).chains.append(c.id)


def _mesh_groups(es: EdgeSet, V, F, FN, FC, FA, edges, ef, count) -> None:
    """Face groups of a mesh: faces joined across interior edges that no crease or border chain runs along."""
    nv = len(V)
    ekey = edges[:, 0] * nv + edges[:, 1]
    sep = np.zeros(len(edges), bool)
    chain_edges: Dict[str, np.ndarray] = {}
    for c in es.chains:
        P = _chain_pairs(c)
        if not len(P):
            continue
        k = np.minimum(P[:, 0], P[:, 1]) * nv + np.maximum(P[:, 0], P[:, 1])
        idx = np.searchsorted(ekey, k)
        idx = idx[(idx < len(ekey)) & (ekey[np.minimum(idx, len(ekey) - 1)] == k)]
        chain_edges[c.id] = idx
        if c.kind in ("convex", "concave", "boundary"):
            sep[idx] = True
    join = (count == 2) & ~sep
    label = _components(len(F), ef[join])
    roots, label = np.unique(label, return_inverse=True)
    order = np.argsort(label, kind="stable")
    starts = np.r_[0, np.cumsum(np.bincount(label, minlength=len(roots)))]
    diag = es.diagonal
    groups = []
    for r in range(len(roots)):
        faces = order[starts[r]:starts[r + 1]]
        area, cen, n, flat = _group_geometry(V, F, faces, FN, FA, diag)
        planar = flat <= 1e-3
        groups.append(FaceGroup("", "planar" if planar else "smooth", faces, area, cen, n, planar, flat))
    ptr, vf = _vertex_faces(F, nv)
    cg: Dict[str, set] = {}
    for c in es.chains:
        idx = chain_edges.get(c.id)
        if idx is not None and len(idx) and c.kind not in ("ridge", "valley"):
            fs = ef[idx].reshape(-1)
            fs = fs[fs >= 0]
        else:                                   # a smooth line: the faces around its vertices
            v = np.asarray(c.vertices, np.int64)
            v = v[v >= 0]
            fs = np.concatenate([vf[ptr[x]:ptr[x + 1]] for x in v]) if len(v) else np.zeros(0, np.int64)
        cg[c.id] = set(np.unique(label[fs]).tolist())
    es.V, es.F = V, F
    _set_groups(es, groups, label, cg)


def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-300)


def _scatter(inner, ang, E):
    a = np.zeros(E)
    a[inner] = ang
    return a


def _hysteresis(e: np.ndarray, ang: np.ndarray, hi: float) -> np.ndarray:
    """Keep the edges whose connected run (through shared vertices) holds an edge of at least `hi` degrees."""
    if not len(e):
        return np.zeros(0, bool)
    vs, inv = np.unique(e.reshape(-1), return_inverse=True)
    inv = inv.reshape(-1, 2)
    uf = _UF(len(vs))
    for a, b in inv.tolist():
        uf.union(a, b)
    root = np.array([uf.find(i) for i in range(len(vs))])
    r = root[inv[:, 0]]
    strong = np.zeros(len(vs), bool)
    strong[r[ang >= hi]] = True
    return strong[r]


def _mesh_pieces(kind, idx, edges, ef, V, FN, FC, ang_full) -> _Pieces:
    idx = np.asarray(idx, np.int64)
    u, v = edges[idx, 0], edges[idx, 1]
    fa, fb = ef[idx, 0], ef[idx, 1]
    fb = np.where(fb < 0, fa, fb)
    P = np.stack([V[u], V[v]], 1)
    mid = P.mean(1)
    t = _unit(V[v] - V[u])
    s = FC[fa] - mid
    s = s - np.einsum("ij,ij->i", s, t)[:, None] * t
    A = np.repeat(FN[fa][:, None], 2, 1)
    B = np.repeat(FN[fb][:, None], 2, 1)
    S = np.repeat(s[:, None], 2, 1)
    ang = np.zeros(len(idx)) if ang_full is None else ang_full[idx]
    ANG = np.repeat(ang[:, None], 2, 1)
    VID = np.stack([u, v], 1)
    return _Pieces(kind, u, v, P, A, B, S, ANG, VID, [None] * len(idx))


def _piece_dirs(pc: _Pieces):
    n = len(pc.na)
    da, db = np.zeros((n, 3)), np.zeros((n, 3))
    for i in range(n):
        P = pc.P[i]
        da[i] = _unit(P[1] - P[0])
        db[i] = _unit(P[-1] - P[-2])
    return da, db


def _build_chains(pc: _Pieces, p: Params, lmin: float, V) -> List[EdgeChain]:
    n = len(pc.na)
    if n == 0:
        return []
    if isinstance(pc.P, np.ndarray):
        da = _unit(pc.P[:, 1] - pc.P[:, 0])
        db = da
    else:
        da, db = _piece_dirs(pc)
    alive = np.ones(n, bool)
    for _ in range(4 if p.prune_spurs else 1):
        ids = np.nonzero(alive)[0]
        walks = _walk(pc.na[ids], pc.nb[ids], da[ids], db[ids], p.corner_deg)
        if not p.prune_spurs:
            break
        # node degrees among the live pieces
        nodes, deg = np.unique(np.concatenate([pc.na[ids], pc.nb[ids]]), return_counts=True)
        dmap = dict(zip(nodes.tolist(), deg.tolist()))
        removed = False
        for seq, rev, closed in walks:
            if closed:
                continue
            g = ids[seq]
            first = pc.na[g[0]] if not rev[0] else pc.nb[g[0]]
            last = pc.nb[g[-1]] if not rev[-1] else pc.na[g[-1]]
            d0, d1 = dmap[int(first)], dmap[int(last)]
            if (d0 == 1) != (d1 == 1) and max(d0, d1) >= 3:       # a spur: one free end, one junction
                L = sum(_chain_length(pc.P[k], False) for k in g)
                if L < lmin:
                    alive[g] = False
                    removed = True
        if not removed:
            break
    ids = np.nonzero(alive)[0]
    walks = _walk(pc.na[ids], pc.nb[ids], da[ids], db[ids], p.corner_deg)
    out = []
    for seq, rev, closed in walks:
        c = _assemble(pc, ids[seq], rev, closed, p)
        if c is not None and c.length >= lmin:
            out.append(c)
    return out


def _rows(pc: _Pieces, seq, rev):
    """Rows of the pieces in chain order (each piece flipped where reversed) and the piece lengths."""
    seq = np.asarray(seq, np.int64)
    rev = np.asarray(rev, bool)
    if isinstance(pc.P, np.ndarray):                     # mesh edges: (E, 2, ...) arrays, gathered at once
        def g(X):
            Y = X[seq].copy()
            Y[rev] = Y[rev][:, ::-1]
            return Y.reshape((-1,) + X.shape[2:])
        R = {"P": g(pc.P), "A": g(pc.NA), "B": g(pc.NB), "S": g(pc.SA), "G": g(pc.ANG), "I": g(pc.VID)}
        return R, [2] * len(seq)
    rows = {k: [] for k in ("P", "A", "B", "S", "G", "I")}
    for k, r in zip(seq.tolist(), rev.tolist()):
        sl = slice(None, None, -1) if r else slice(None)
        for key, X in (("P", pc.P), ("A", pc.NA), ("B", pc.NB), ("S", pc.SA), ("G", pc.ANG), ("I", pc.VID)):
            rows[key].append(np.asarray(X[k])[sl])
    return {k: np.concatenate(v) for k, v in rows.items()}, [len(x) for x in rows["P"]]


def _row_tangents(P, lens):
    """Unit direction of each row: its own piece's forward difference (the last row of a piece: backward)."""
    T = np.zeros_like(P)
    o = 0
    for L in lens:
        d = np.diff(P[o:o + L], axis=0)
        T[o:o + L - 1] = d
        T[o + L - 1] = d[-1]
        o += L
    return _unit(T)


def _material(R):
    """A vector into the material at each row: -(nA + nB) on a crease, the face side on a border."""
    m = -(R["A"] + R["B"])
    bnd = np.linalg.norm(R["A"] - R["B"], axis=1) < 1e-12
    m[bnd] = R["S"][bnd]
    return m


def _orientation(P, T, m, axis) -> float:
    """> 0 when the travel keeps the material on the right seen from the axis (else upward along the axis, else
    from the lower to the higher end point)."""
    a = _unit(np.asarray(axis, float))
    m = m - (m @ a)[:, None] * a
    segl = np.r_[np.linalg.norm(np.diff(P, axis=0), axis=1), 0.0]
    tot = float(segl.sum()) * 1e-6 + 1e-300
    score = float(np.sum(segl * np.einsum("ij,ij->i", np.cross(T, a), m)))
    if abs(score) <= tot:
        score = float(np.sum(segl * (T @ a)))
        if abs(score) <= tot:
            score = 1.0 if tuple(np.round(P[0], 9)) <= tuple(np.round(P[-1], 9)) else -1.0
    return score


def _assemble(pc: _Pieces, seq, rev, closed: bool, p: Params) -> Optional[EdgeChain]:
    seq, rev = list(seq), list(rev)
    R, lens = _rows(pc, seq, rev)
    T = _row_tangents(R["P"], lens)
    if _orientation(R["P"], T, _material(R), p.axis) < 0:
        seq, rev = seq[::-1], [not r for r in rev[::-1]]
        R, lens = _rows(pc, seq, rev)
        T = _row_tangents(R["P"], lens)
    P, A, B, S = R["P"], R["A"], R["B"], R["S"]
    # left and right normals per row (left = bisector x tangent; the face whose side vector points there)
    b = A + B
    bn = np.linalg.norm(b, axis=1, keepdims=True)
    b = np.where(bn > 1e-9, b / np.maximum(bn, 1e-300), S)
    swap = np.einsum("ij,ij->i", S, np.cross(b, T)) < 0
    NL = np.where(swap[:, None], B, A)
    NR = np.where(swap[:, None], A, B)
    # the first row of every later piece repeats the previous row: fold it into that row
    dup = np.zeros(len(P), bool)
    dup[np.cumsum(lens)[:-1]] = True
    prev = np.nonzero(dup)[0] - 1
    for X in (NL, NR, T):
        X[prev] = X[prev] + X[dup]
    keep = ~dup
    P, T, NL, NR, G, I = P[keep], T[keep], NL[keep], NR[keep], R["G"][keep], R["I"][keep]
    if closed and len(P) > 2 and float(np.linalg.norm(P[0] - P[-1])) <= 1e-9 * float(np.ptp(P, axis=0).max()):
        NL[0] += NL[-1]
        NR[0] += NR[-1]
        T[0] += T[-1]
        P, T, NL, NR, G, I = P[:-1], T[:-1], NL[:-1], NR[:-1], G[:-1], I[:-1]
    if len(P) < 2:
        return None
    T, NL, NR = _unit(T), _unit(NL), _unit(NR)
    if closed:
        # start at the lexicographically smallest point (rounded to 1e-9 of the chain's extent)
        qs = max(float(np.ptp(P, axis=0).max()), 1e-300) * 1e-9
        k0 = int(np.lexsort(np.round((P - P.min(0)) / qs).T[::-1])[0])
        P, T, NL, NR, G, I = (np.roll(X, -k0, axis=0) for X in (P, T, NL, NR, G, I))
    g = G if pc.kind in ("convex", "concave", "silhouette", "tangent") else np.zeros(1)
    extra = {}
    if pc.extra[seq[0]]:
        extra["brep"] = _brep_summary([pc.extra[k] for k in seq])
    return EdgeChain("", pc.kind, P, T, NL, NR, bool(closed), _chain_length(P, closed), float(np.mean(g)),
                     float(np.min(g)), float(np.max(g)), np.asarray(I, np.int64), extra=extra)


def _brep_summary(items) -> Dict[str, object]:
    curves, surfs, edges, faces = set(), set(), [], set()
    for it in items:
        if not it:
            continue
        curves.add(it["curve"])
        surfs.update(it["surfaces"])
        edges.append(it["edge"])
        faces.update(it.get("faces", ()))
    return {"curves": sorted(curves), "surfaces": sorted(surfs), "edges": edges, "faces": sorted(faces)}


# ---------------------------------------------------------------- smooth ridge and valley lines

def _vertex_faces(F, nv):
    f = np.repeat(np.arange(len(F)), 3)
    v = F.reshape(-1)
    order = np.argsort(v, kind="stable")
    ptr = np.r_[0, np.cumsum(np.bincount(v, minlength=nv))]
    return ptr, f[order]


def _smooth_chains(V, F, FN, FC, FA, crease_v, lmin, rmax, p: Params, edges=None) -> List[EdgeChain]:
    """Ridge and valley lines away from creases (statue.feature_lines). edges: the undirected edge table of F
    (_edge_table; the same array as statue.mesh_edges(F)), passed on so it is not recomputed."""
    from . import statue as S  # noqa: PLC0415
    # np.add.at over the corners k = 0, 1, 2 in turn, as ordered bincounts (fastnp.scatter_add: the same sums)
    VN = _unit(_fastnp.scatter_add(len(V), np.asarray(F, np.int64).T.reshape(-1), np.tile(FN * FA[:, None], (3, 1))))
    # stay two rings away from sharp creases and borders: their curvature estimate is not a smooth line
    near = crease_v.copy()
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    for _ in range(2):
        hit = near[E[:, 0]] | near[E[:, 1]]
        near[E[hit].reshape(-1)] = True
    region = ~near
    if not region.any():
        return []
    lines = S.feature_lines(V, F, VN, min_curvature=1.0 / max(rmax, 1e-300), min_length=lmin, region=region,
                            E=edges)
    if not lines:
        return []
    ptr, vf = _vertex_faces(F, len(V))
    out = []
    for fl in lines:
        P = np.asarray(fl.points, float)
        vid = np.asarray(fl.vertices, np.int64)
        T = _unit(np.gradient(P, axis=0))
        N = _unit(np.asarray(fl.normals, float))
        left = np.cross(N, T)
        NL, NR = np.zeros_like(P), np.zeros_like(P)
        for r, vv in enumerate(vid.tolist()):
            fs = vf[ptr[vv]:ptr[vv + 1]]
            sgn = (FC[fs] - V[vv]) @ left[r]
            w = FA[fs][:, None] * FN[fs]
            NL[r] = w[sgn > 0].sum(0) if np.any(sgn > 0) else N[r]
            NR[r] = w[sgn <= 0].sum(0) if np.any(sgn <= 0) else N[r]
        closed = len(vid) > 3 and _shares_edge(vf, ptr, vid[0], vid[-1])
        c = EdgeChain("", fl.kind, P, T, _unit(NL), _unit(NR), bool(closed), _chain_length(P, closed), 0.0, 0.0, 0.0,
                      vid, extra={"radius_min": float(1.0 / max(float(np.max(fl.strength)), 1e-300))})
        out.append(_orient_smooth(c, p))
    return out


def _shares_edge(vf, ptr, a, b) -> bool:
    """True when vertices a and b share a face (so an edge), from the vertex-to-face table."""
    return bool(np.intersect1d(vf[ptr[a]:ptr[a + 1]], vf[ptr[b]:ptr[b + 1]]).size)


def _orient_smooth(c: EdgeChain, p: Params) -> EdgeChain:
    a = _unit(np.asarray(p.axis, float))
    seg = np.r_[np.linalg.norm(np.diff(c.points, axis=0), axis=1), 0.0]
    m = -(c.normal_left + c.normal_right)
    m = m - (m @ a)[:, None] * a
    score = float(np.sum(seg * np.einsum("ij,ij->i", np.cross(c.tangents, a), m)))
    if abs(score) <= 1e-9 * c.length:
        score = float(np.sum(seg * (c.tangents @ a)))
    if abs(score) <= 1e-9 * c.length:
        score = 1.0 if tuple(np.round(c.points[0], 9)) <= tuple(np.round(c.points[-1], 9)) else -1.0
    if c.kind == "valley":
        score = -score           # the material of a valley lies on the far side of -(nL + nR)
    if score < 0:
        c.points, c.tangents = c.points[::-1].copy(), -c.tangents[::-1]
        c.normal_left, c.normal_right = c.normal_right[::-1].copy(), c.normal_left[::-1].copy()
        c.vertices = c.vertices[::-1].copy()
    return c


# ---------------------------------------------------------------- ids, order, suggested operations

def _qkey(P, lo, diag, q=1e-5):
    return tuple(np.round((np.asarray(P, float) - lo) / diag / q).astype(np.int64).tolist())


def _finish(chains: List[EdgeChain], lo, hi, diag, p: Params, stats, source) -> EdgeSet:
    lo = np.asarray(lo, float)
    keyed = []
    for c in chains:
        _suggest(c, p, diag)
        s = _qkey(c.points[0], lo, diag)
        e = _qkey(c.points[-1], lo, diag)
        keyed.append(((_ORDER.get(c.kind, 99), s, e, round(c.length / diag, 6), len(c.points)), c))
    keyed.sort(key=lambda kc: kc[0])
    seen: Dict[str, int] = {}
    out = []
    for key, c in keyed:
        mid = _arc_point(c.closed_points(), 0.5)
        h = hashlib.sha1(repr((c.kind, c.closed, key[1], key[2], _qkey(mid, lo, diag, 1e-4),
                               round(c.length / diag, 4))).encode()).hexdigest()[:10]
        cid = "{}-{}".format(c.kind[:2].upper(), h)
        if cid in seen:
            seen[cid] += 1
            cid = "{}.{}".format(cid, seen[cid])
        else:
            seen[cid] = 0
        c.id = cid
        out.append(c)
    stats["chains"] = len(out)
    stats["by_kind"] = {k: sum(1 for c in out if c.kind == k) for k in KINDS if any(c.kind == k for c in out)}
    return EdgeSet(out, diag, (tuple(map(float, lo)), tuple(map(float, hi))), asdict(p), stats, source)


def _arc_point(P: np.ndarray, f: float) -> np.ndarray:
    """The point at fraction f of the arc length of the polyline P."""
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if len(P) < 2 or s[-1] <= 0:
        return P[0]
    t = f * s[-1]
    i = int(np.clip(np.searchsorted(s, t, side="right") - 1, 0, len(P) - 2))
    w = (t - s[i]) / max(s[i + 1] - s[i], 1e-300)
    return P[i] + w * (P[i + 1] - P[i])


def _planar(P, a, tol) -> bool:
    d = (P - P.mean(0)) @ a
    return bool(np.ptp(d) <= tol)


def _suggest(c: EdgeChain, p: Params, diag: float) -> None:
    a = _unit(np.asarray(p.axis, float))
    ct = math.cos(math.radians(p.top_deg))
    up_l, up_r = float(np.min(c.normal_left @ a)), float(np.min(c.normal_right @ a))
    top = max(up_l, up_r) >= ct
    planar = c.closed and _planar(c.points, a, 1e-3 * diag)
    c.extra["top_edge"] = bool(top)
    c.extra["planar_normal_to_axis"] = bool(planar)
    if c.kind in ("convex", "concave", "tangent"):
        c.extra["opening_deg"] = round(180.0 - c.angle_deg, 3) if c.kind == "concave" else None
    if c.kind == "convex":
        if top:
            c.op, c.alternatives = "chamfer", ["edge_profile"] + (["disc_cut"] if planar else [])
            c.note = "top edge: chamfer or arris easing along it"
        else:
            c.op, c.alternatives = "edge_profile", ["chamfer"]
            c.note = "not on a flat top facing the axis: the chamfer step needs a setup that puts a face up"
    elif c.kind in ("concave", "valley"):
        c.op, c.alternatives = "statue_trace", ["statue_rest", "engrave"]
        c.note = "V tool or tapered ball along the valley; a round inside corner needs a ball of a smaller radius"
    elif c.kind == "ridge":
        c.op, c.alternatives = "none", []
        c.note = "ridges are reported, not cut (statue.trace_passes skips them)"
    elif c.kind in ("boundary", "silhouette"):
        if planar:
            c.op, c.alternatives = "disc_cut", ["chamfer"] if (c.kind == "silhouette" and top) else []
            c.note = "closed outline normal to the axis: saw, wire or waterjet contour along it"
        else:
            c.op, c.alternatives, c.note = "none", [], "open or not planar: no contour operation"
    else:
        c.op, c.alternatives, c.note = "none", [], "tangent edge: a fillet boundary, no machining edge"


# ---------------------------------------------------------------- chains to operation input

def join_chains(chains: Sequence[EdgeChain], tol: float = 0.0) -> List[Tuple[np.ndarray, bool]]:
    """Polylines made by joining chains end to end where their ends meet within `tol` (default 1e-6 of the largest
    chain extent). Returns [(points (n, 3), closed)]; closed polylines do not repeat the first point."""
    polys = [(c.closed_points().copy(), c.closed) for c in chains]
    if not polys:
        return []
    ext = max(float(np.ptp(P, axis=0).max()) for P, _ in polys)
    tol = tol if tol > 0 else 1e-6 * max(ext, 1e-300)
    done = [(P[:-1], True) for P, cl in polys if cl]
    open_ = [P for P, cl in polys if not cl]
    while open_:
        cur = open_.pop(0)
        grown = True
        while grown:
            grown = False
            for i, Q in enumerate(open_):
                for flipQ in (False, True):
                    R = Q[::-1] if flipQ else Q
                    if np.linalg.norm(cur[-1] - R[0]) <= tol:
                        cur = np.vstack([cur, R[1:]])
                    elif np.linalg.norm(cur[0] - R[-1]) <= tol:
                        cur = np.vstack([R[:-1], cur])
                    else:
                        continue
                    open_.pop(i)
                    grown = True
                    break
                if grown:
                    break
        if len(cur) > 2 and np.linalg.norm(cur[0] - cur[-1]) <= tol:
            done.append((cur[:-1], True))
        else:
            done.append((cur, False))
    return done


def _drop_collinear(P: np.ndarray) -> np.ndarray:
    """A closed xy polygon without collinear or repeated vertices (discsaw refuses them; its own threshold)."""
    from .discsaw import _SIN_MIN  # noqa: PLC0415
    P = np.asarray(P, float)
    changed = True
    while changed and len(P) > 3:
        E = np.roll(P, -1, axis=0) - P
        L = np.hypot(E[:, 0], E[:, 1])
        if np.any(L <= 1e-12 * max(float(np.ptp(P, axis=0).max()), 1e-300)):
            P = P[L > 1e-12 * max(float(np.ptp(P, axis=0).max()), 1e-300)]
            continue
        T = E / L[:, None]
        Tp = np.roll(T, 1, axis=0)                     # the edge arriving at each vertex
        cr = Tp[:, 0] * T[:, 1] - Tp[:, 1] * T[:, 0]
        bad = np.nonzero((np.abs(cr) < _SIN_MIN) & (np.sum(Tp * T, axis=1) > 0))[0]
        changed = len(bad) > 0
        if changed:
            P = np.delete(P, bad[:1], axis=0)
    return P


def _xy_text(P: np.ndarray, decimals: int) -> str:
    return "; ".join("{},{}".format(round(float(x), decimals), round(float(y), decimals)) for x, y in P[:, :2])


def to_feature_lines(chains: Sequence[EdgeChain]):
    """statue.FeatureLine objects for statue.trace_passes and statue.pencil_passes: kind "valley" for concave and
    valley chains, "ridge" otherwise. The normals are the bisectors of the two faces (the trace tool axis). strength
    is 1 / curvature radius for smooth lines and 0 for sharp edges (informational in statue)."""
    from .statue import FeatureLine  # noqa: PLC0415
    out = []
    for c in chains:
        kind = "valley" if c.kind in ("concave", "valley") else "ridge"
        P = c.closed_points()
        N = c.bisector
        N = np.vstack([N, N[:1]]) if c.closed else N
        vid = c.vertices
        vid = np.r_[vid, vid[:1]] if c.closed else vid
        r = c.extra.get("radius_min")
        out.append(FeatureLine(kind, np.asarray(vid), P.copy(), N.copy(), np.full(len(P), 1.0 / r if r else 0.0)))
    return out


def to_operation(chains, op: str, decimals: int = 4, force: bool = False, **params) -> Dict[str, object]:
    """The input an existing operation takes, built from detected chains (an EdgeChain or a list).

    - "chamfer", "engrave": {"step": op, "params": {"paths": "x,y; x,y | ...", **params}} for studio.ops.chamfer /
      studio.ops.engrave (or a studio step of that id). Chamfer refuses chains that are not top edges (the chamfer
      step reads the top height under each point) unless force=True. The axis must be +z (2.5D steps).
    - "disc_cut": {"step": "disc_cut", "params": {"outline": "x,y; ...", ...}}: the chains joined into one closed
      outline, counter-clockwise in xy (lithocam.discsaw.profile_cuts takes a CCW outline).
    - "statue_trace", "statue_rest": {"step": op, "lines": [statue.FeatureLine]} for statue.trace_passes /
      statue.pencil_passes.
    """
    if isinstance(chains, EdgeChain):
        chains = [chains]
    chains = list(chains)
    if not chains:
        raise ValueError("no chains selected")
    if op in ("chamfer", "engrave"):
        if op == "chamfer" and not force:
            bad = [c.id for c in chains if not c.extra.get("top_edge")]
            if bad:
                raise ValueError("chamfer takes top edges (a face facing +z); not top edges: {}".format(", ".join(bad)))
        text = " | ".join(_xy_text(P if not cl else np.vstack([P, P[:1]]), decimals) for P, cl in join_chains(chains))
        return {"step": op, "params": dict(params, paths=text)}
    if op == "disc_cut":
        polys = join_chains(chains)
        closed = [P for P, cl in polys if cl]
        if len(polys) != 1 or not closed:
            raise ValueError("disc_cut needs the chains to join into one closed outline (got {} polylines, {} closed)"
                             .format(len(polys), len(closed)))
        P = _drop_collinear(closed[0][:, :2])
        area = 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))
        if area < 0:
            P = P[::-1]
        return {"step": "disc_cut", "params": dict(params, outline=_xy_text(P, decimals))}
    if op in ("statue_trace", "statue_rest"):
        return {"step": op, "lines": to_feature_lines(chains), "params": dict(params)}
    raise ValueError("unknown operation '{}'; one of chamfer, engrave, disc_cut, statue_trace, statue_rest".format(op))


# ---------------------------------------------------------------- STEP (B-rep) detection

def detect_step(path: str, params: Optional[Params] = None, **kw) -> EdgeSet:
    """Edges of a STEP B-rep (needs OCP). Each B-rep edge is classified from its two faces' normals sampled along
    it; edges of one class meeting tangentially are joined. extra["brep"] lists the curve and surface types."""
    from OCP.Bnd import Bnd_Box  # noqa: PLC0415
    from OCP.BRep import BRep_Tool  # noqa: PLC0415
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d, BRepAdaptor_Surface  # noqa: PLC0415
    from OCP.BRepBndLib import BRepBndLib  # noqa: PLC0415
    from OCP.BRepGProp import BRepGProp_Face  # noqa: PLC0415
    from OCP.GCPnts import GCPnts_TangentialDeflection  # noqa: PLC0415
    from OCP.gp import gp_Pnt, gp_Vec  # noqa: PLC0415
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED  # noqa: PLC0415
    from OCP.TopExp import TopExp_Explorer  # noqa: PLC0415
    from OCP.TopoDS import TopoDS  # noqa: PLC0415

    from .ruled import read_step  # noqa: PLC0415

    p = _params(params, kw)
    t0 = time.perf_counter()
    shape = read_step(str(path))
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    a0, a1 = box.CornerMin(), box.CornerMax()
    lo = np.array([a0.X(), a0.Y(), a0.Z()])
    hi = np.array([a1.X(), a1.Y(), a1.Z()])
    diag = float(np.linalg.norm(hi - lo))
    defl = p.chord * diag

    faces = []
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        faces.append(TopoDS.Face(ex.Current()))
        ex.Next()
    table: Dict[int, List[Tuple[object, int]]] = {}
    order: List[int] = []
    for fi, f in enumerate(faces):
        ee = TopExp_Explorer(f, TopAbs_EDGE)
        while ee.More():
            e = TopoDS.Edge(ee.Current())
            h = hash(e)
            if h not in table:
                table[h] = []
                order.append(h)
            table[h].append((e, fi))
            ee.Next()

    def surf_name(f):
        return str(BRepAdaptor_Surface(f).GetType()).split(".")[-1].replace("GeomAbs_", "").lower()

    gpf = [BRepGProp_Face(f) for f in faces]
    snames = [surf_name(f) for f in faces]
    lmin, _ = p.lengths(diag)
    data = {k: {"P": [], "A": [], "B": [], "S": [], "G": [], "X": []} for k in ("convex", "concave", "boundary",
                                                                                "tangent")}
    pt, vec = gp_Pnt(), gp_Vec()
    n_seam = n_deg = 0
    for ei, h in enumerate(order):
        uses = table[h]
        e0 = uses[0][0]
        if BRep_Tool.Degenerated_s(e0):
            n_deg += 1
            continue
        if len(uses) == 2 and uses[0][1] == uses[1][1]:
            n_seam += 1
            continue
        cur = BRepAdaptor_Curve(e0)
        u0, u1 = cur.FirstParameter(), cur.LastParameter()
        g = GCPnts_TangentialDeflection(cur, u0, u1, math.radians(p.sample_deg), defl, 2)
        us = sorted(g.Parameter(i) for i in range(1, g.NbPoints() + 1)) if g.NbPoints() >= 2 else \
            list(np.linspace(u0, u1, 9))
        if len(us) < 3:
            us = list(np.linspace(us[0], us[-1], 3))
        P, T = [], []
        for u in us:
            cur.D1(u, pt, vec)
            P.append((pt.X(), pt.Y(), pt.Z()))
            T.append((vec.X(), vec.Y(), vec.Z()))
        P, T = np.asarray(P), _unit(np.asarray(T))
        Ns, Ss = [], []
        for e, fi in uses[:2]:
            c2 = BRepAdaptor_Curve2d(e, faces[fi])
            N = np.zeros((len(us), 3))
            for r, u in enumerate(us):
                uv = c2.Value(u)
                gpf[fi].Normal(uv.X(), uv.Y(), pt, vec)
                N[r] = (vec.X(), vec.Y(), vec.Z())
            N = _unit(N)
            # material of the face lies on the left of the edge as oriented in the face, seen from the face normal
            sgn = -1.0 if e.Orientation() == TopAbs_REVERSED else 1.0
            Ss.append(np.cross(N, sgn * T))
            Ns.append(N)
        info = {"edge": int(ei), "curve": str(cur.GetType()).split(".")[-1].replace("GeomAbs_", "").lower(),
                "surfaces": [snames[fi] for _, fi in uses[:2]], "faces": [int(fi) for _, fi in uses[:2]]}
        if len(uses) == 1:
            kind, A, B, S, G = "boundary", Ns[0], Ns[0], Ss[0], np.zeros(len(us))
        else:
            A, B = Ns
            S = Ss[0]
            G = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", A, B), -1.0, 1.0)))
            sharp = G >= p.angle_lo
            if not sharp.any():
                kind = "tangent"          # G1 within angle_lo everywhere along the edge
            else:
                conv = (np.einsum("ij,ij->i", B, Ss[0]) + np.einsum("ij,ij->i", A, Ss[1]))[sharp]
                kind = "convex" if float(np.sum(conv < 0)) >= 0.5 * len(conv) else "concave"
            info["continuity"] = "G1" if kind == "tangent" else "C0"
        if kind == "tangent" and not p.include_tangent:
            continue
        d = data[kind]
        d["P"].append(P)
        d["A"].append(A)
        d["B"].append(B)
        d["S"].append(S)
        d["G"].append(G)
        d["X"].append(info)
    t1 = time.perf_counter()
    chains: List[EdgeChain] = []
    q = max(diag, 1e-300) * 1e-7
    n_weak = 0
    for kind, d in data.items():
        if not d["P"]:
            continue
        ends = np.array([[P[0], P[-1]] for P in d["P"]]).reshape(-1, 3)
        K = np.round((ends - lo) / q).astype(np.int64)
        _, node = np.unique(K, axis=0, return_inverse=True)
        node = np.asarray(node).reshape(-1, 2)
        keep = np.ones(len(node), bool)
        if kind in ("convex", "concave"):      # hysteresis as on meshes: a weak edge needs a strong neighbour run
            keep = _hysteresis(node, np.array([float(np.max(g)) for g in d["G"]]), p.angle_hi)
            n_weak += int(np.sum(~keep))
        ii = np.nonzero(keep)[0]
        if not len(ii):
            continue
        pc = _Pieces(kind, node[ii, 0], node[ii, 1], [d["P"][i] for i in ii], [d["A"][i] for i in ii],
                     [d["B"][i] for i in ii], [d["S"][i] for i in ii], [d["G"][i] for i in ii],
                     [np.full(len(d["P"][i]), -1, np.int64) for i in ii], [d["X"][i] for i in ii])
        chains += _build_chains(pc, p, lmin, None)
    stats = {"faces": len(faces), "edges": len(order), "seams": n_seam, "degenerated": n_deg, "weak_dropped": n_weak,
             "timing_s": {"sample": round(t1 - t0, 4), "chain": round(time.perf_counter() - t1, 4)}}
    es = _finish(chains, lo, hi, diag, p, stats, "step")
    t2 = time.perf_counter()
    _step_groups(es, shape, faces, snames, p)
    stats["timing_s"]["groups"] = round(time.perf_counter() - t2, 4)
    return es


def _step_groups(es: EdgeSet, shape, faces, snames, p: Params) -> None:
    """One face group per B-rep face, with its own tessellation for picking (lithocam.mesh)."""
    from .mesh import triangles_from_shape  # noqa: PLC0415
    diag = es.diagonal
    defl, ang = 10.0 * p.chord * diag, math.radians(2.0 * p.sample_deg)
    triangles_from_shape(shape, defl, ang)             # mesh the whole shape once, so shared edges match
    tris, lab = [], []
    for fi, f in enumerate(faces):
        t = triangles_from_shape(f, defl, ang)
        tris += t
        lab += [fi] * len(t)
    P = np.asarray(tris, float).reshape(-1, 3)
    lab = np.asarray(lab, np.int64)
    if len(P):
        lo = np.asarray(es.bbox[0], float)
        K = np.round((P - lo) / (diag * p.weld)).astype(np.int64)
        _, first, inv = np.unique(K, axis=0, return_index=True, return_inverse=True)
        V, F = P[first], np.asarray(inv).reshape(-1, 3)
        keep = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
        F, lab = F[keep], lab[keep]
    else:
        V, F = np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    FC, FN, FA = _face_geometry(V, F) if len(F) else (np.zeros((0, 3)),) * 2 + (np.zeros(0),)
    groups = []
    for fi in range(len(faces)):
        idx = np.nonzero(lab == fi)[0]
        if len(idx):
            area, cen, n, flat = _group_geometry(V, F, idx, FN, FA, diag)
        else:
            area, cen, n, flat = 0.0, np.zeros(3), np.zeros(3), 0.0
        groups.append(FaceGroup("", snames[fi], idx, area, cen, n, snames[fi] == "plane", flat, brep_face=fi))
    cg = {c.id: set(c.extra.get("brep", {}).get("faces", [])) for c in es.chains}
    es.V, es.F = V, F
    _set_groups(es, groups, lab, cg)


# ---------------------------------------------------------------- CLI

def _table(es: EdgeSet) -> str:
    rows = ["{:<16} {:<10} {:>9} {:>7} {:>6}  {:<13} {}".format("id", "kind", "length", "angle", "closed", "op",
                                                                "start")]
    for c in es.chains:
        rows.append("{:<16} {:<10} {:>9.2f} {:>7.1f} {:>6}  {:<13} ({:.2f}, {:.2f}, {:.2f})".format(
            c.id, c.kind, c.length, c.angle_deg, "yes" if c.closed else "no", c.op, *c.points[0]))
    rows.append("counts {} | diagonal {:.3f} | {}".format(es.counts(), es.diagonal, es.stats.get("timing_s")))
    return "\n".join(rows)


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse  # noqa: PLC0415

    ap = argparse.ArgumentParser(prog="python -m lithocam.edgedetect", description=__doc__.split("\n\n")[0])
    ap.add_argument("part", help="STL or STEP file")
    ap.add_argument("--json", help="write the chains as JSON to this path")
    ap.add_argument("--axis", default="0,0,1", help="tool axis x,y,z")
    ap.add_argument("--silhouette", action="store_true")
    ap.add_argument("--denoise", type=int, default=0)
    ap.add_argument("--angle", type=float, default=30.0, help="crease angle (deg); the floor is half of it")
    ap.add_argument("--tool-radius", type=float, default=0.0)
    a = ap.parse_args(argv)
    es = detect(a.part, axis=tuple(float(x) for x in a.axis.split(",")), silhouette=a.silhouette,
                denoise=a.denoise, angle_hi=a.angle, angle_lo=a.angle / 2, tool_radius=a.tool_radius)
    print(_table(es))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            f.write(es.to_json())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
