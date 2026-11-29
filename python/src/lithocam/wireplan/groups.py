# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Face grouping for the diamond wire: chains of ruled faces that one continuous sweep of the wire cuts.

    adj = adjacency_from_mesh(V, F, face_triangles)        # or adjacency_from_step(path) (OCP), adjacency_from_json
    res = group_faces(report, adj, GroupRules(angle_tol_deg=..., dist_tol=..., extend=...))
    res.groups      ordered groups; each: faces in sweep order, rulings in sweep order (p0, p1, kerf normal, face)
    res.alone       face index -> why the face stayed alone (or why it is not a wire face)

Rule. Two `wire` faces i and j chain across a shared edge E when, within the caller's tolerances:
  1. E is straight: every sample of E lies within dist_tol of its chord.
  2. E is a ruling of i and of j:
     - a plane holds every line in it, so E is a ruling of a planar face when it lies in the plane (exact);
     - on a non-planar face the ruling direction is fixed: E must lie beyond the face's end ruling (the first or last
       along the sweep) by at most one ruling spacing (+ dist_tol), and the direction extrapolated linearly from the
       two end rulings to E must be within angle_tol of E (sampled: the report's rulings are samples).
  3. The ruling direction is continuous across E: both faces' directions at E agree with E (so with each other within
     twice angle_tol), and the wire keeps its kerf side: with t the travel direction across E and n the outward
     normal, the sign of (t x n) . e is the same on both faces (the part stays on one side of the moving wire).
  4. No ruling of the chain crosses another: two rulings of the chain (each extended by `extend` at both ends) that
     are not parallel within angle_tol come no closer than dist_tol at interior points, except on a joint edge.
A planar face is direction free: its rulings are re-derived. With two joints they are interpolated between the two
joint edges, and the face must be the quadrilateral between them (checked along lines: the face's boundary when the
adjacency carries it, else the report's own rulings as chords of the quadrilateral). With one joint they run parallel
to it across the face, which must be convex across that direction. A non-planar face takes at most one joint at each
end of its sweep. Joints are taken greedily: joints with fewer planar faces first (their direction is fixed by the
geometry), then the smaller angle error, then the longer edge, then the lower face indices; a joint that would break a
rule of the chain is refused and the reason kept. A chain may close on itself (a closed profile).

Adjacency. The ruled-face JSON carries no face adjacency. It comes from the caller: `adjacency_from_mesh` (shared
mesh edges of the face triangle sets), `adjacency_from_step` (B-rep edges with two faces, needs OCP), or a JSON
document (`adjacency_from_json`, as written by `python -m lithocam.wireplan.groups part.step --json adj.json`). With
none, every face stays alone and the result says the adjacency cannot be derived from the report.

What it is not: a fit of ruled surfaces, a choice of the ruling family of a non-planar face (the report's family is
kept), or a reach check (lithocam.wireplan.reach).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._common import (Face, _cross2, align_rulings, hull2, axial_angle_deg, jsonable, load_report, mark_planar, seg_seg,
                      sweep_order, unit)


@dataclass
class GroupRules:
    """Tolerances of the grouping, all set by the caller (no defaults): angle_tol_deg (degrees), dist_tol and extend
    (model units). extend lengthens each ruling at both ends for the crossing test (0: the face rulings only)."""
    angle_tol_deg: float
    dist_tol: float
    extend: float

    def __post_init__(self):
        if not self.angle_tol_deg > 0 or not self.dist_tol > 0 or self.extend < 0:
            raise ValueError("GroupRules: angle_tol_deg > 0, dist_tol > 0 and extend >= 0 must be stated")


# ---------------------------------------------------------------- adjacency

@dataclass
class SharedEdge:
    faces: Tuple[int, int]
    points: np.ndarray                  # (k, 3) samples along the edge, in order


@dataclass
class Adjacency:
    source: str                         # given | mesh | step | none
    edges: List[SharedEdge] = field(default_factory=list)
    boundaries: Dict[int, List[np.ndarray]] = field(default_factory=dict)   # face -> closed loops (k, 3)
    note: str = ""

    def to_dict(self) -> Dict[str, object]:
        return {"source": self.source, "note": self.note,
                "edges": [{"faces": list(e.faces), "points": e.points.tolist()} for e in self.edges],
                "boundaries": {str(k): [l.tolist() for l in v] for k, v in self.boundaries.items()}}


NO_ADJACENCY = "the ruled-face report has no face adjacency and none was given (mesh triangles or B-rep): it cannot " \
               "be derived from the rulings alone"


def adjacency_from_json(doc) -> Adjacency:
    """An adjacency document: {"source", "edges": [{"faces": [i, j], "points": [[x, y, z], ...]}], "boundaries":
    {"i": [[[x, y, z], ...], ...]}}; a path, a JSON string or the dict. A ruled-face report with an "adjacency" key
    works too."""
    if isinstance(doc, (str, Path)) and Path(str(doc)).exists():
        doc = json.loads(Path(doc).read_text(encoding="utf-8"))
    elif isinstance(doc, str):
        doc = json.loads(doc)
    if "adjacency" in doc and "edges" not in doc:
        doc = doc["adjacency"]
    edges = [SharedEdge((int(e["faces"][0]), int(e["faces"][1])), np.asarray(e["points"], float).reshape(-1, 3))
             for e in doc.get("edges", [])]
    bnd = {int(k): [np.asarray(l, float).reshape(-1, 3) for l in v] for k, v in (doc.get("boundaries") or {}).items()}
    return Adjacency(str(doc.get("source", "given")), edges, bnd, str(doc.get("note", "")))


def _chain_edges(pairs: List[Tuple[int, int]]) -> List[List[int]]:
    """Vertex sequences of the polylines (or loops) formed by undirected edges."""
    nb: Dict[int, List[int]] = {}
    for a, b in pairs:
        nb.setdefault(a, []).append(b)
        nb.setdefault(b, []).append(a)
    seen = set()
    out = []
    starts = [v for v, n in nb.items() if len(n) != 2] + [v for v, n in nb.items() if len(n) == 2]
    for s in starts:
        for first in nb[s]:
            e = (min(s, first), max(s, first))
            if e in seen:
                continue
            seq, prev, cur = [s], s, first
            seen.add(e)
            while True:
                seq.append(cur)
                nxt = [v for v in nb[cur] if (min(cur, v), max(cur, v)) not in seen]
                if len(nb[cur]) != 2 or not nxt:
                    break
                v = nxt[0]
                seen.add((min(cur, v), max(cur, v)))
                prev, cur = cur, v
            out.append(seq)
    return out


def adjacency_from_mesh(V, F, face_triangles) -> Adjacency:
    """Shared edges and boundary loops of mesh face groups. face_triangles: {report face index: triangle ids} or a
    list aligned with the report's face indices 0..n-1. Each maximal run of mesh edges between two groups is one
    shared edge (a polyline)."""
    V = np.asarray(V, float).reshape(-1, 3)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    if not isinstance(face_triangles, dict):
        face_triangles = {i: t for i, t in enumerate(face_triangles)}
    owner = np.full(len(F), -1, np.int64)
    for k, tris in face_triangles.items():
        owner[np.asarray(tris, np.int64)] = int(k)
    he = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]
    tri = np.r_[np.arange(len(F)), np.arange(len(F)), np.arange(len(F))]
    key = np.minimum(he[:, 0], he[:, 1]) * len(V) + np.maximum(he[:, 0], he[:, 1])
    order = np.argsort(key, kind="stable")
    key, he, tri = key[order], he[order], tri[order]
    between: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    border: Dict[int, List[Tuple[int, int]]] = {}
    i = 0
    while i < len(key):
        j = i
        while j < len(key) and key[j] == key[i]:
            j += 1
        a, b = int(he[i, 0]), int(he[i, 1])
        groups = sorted({int(owner[t]) for t in tri[i:j]})
        if len(groups) == 2 and -1 not in groups:
            between.setdefault((groups[0], groups[1]), []).append((a, b))
        for g in groups:
            if g < 0:
                continue
            if j - i == 1 or len(groups) > 1:
                border.setdefault(g, []).append((a, b))
        i = j
    edges = [SharedEdge(k, V[seq]) for k, prs in sorted(between.items()) for seq in _chain_edges(prs)]
    bnd = {g: [V[seq] for seq in _chain_edges(prs)] for g, prs in border.items()}
    return Adjacency("mesh", edges, bnd, "shared mesh edges between the face triangle sets")


def adjacency_from_step(shape_or_path, samples: int = 33) -> Adjacency:
    """B-rep adjacency (needs OCP): every edge with two different faces as a shared edge, sampled at `samples` points
    uniform in its parameter; each face's boundary loops from its wires. Face indices follow lithocam.ruled.faces_of
    (the order lithocam.ruled numbers the faces). Seam edges (one face on both sides) are left out."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_WIRE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    from ..ruled import faces_of, read_step

    shape = read_step(str(shape_or_path)) if isinstance(shape_or_path, (str, Path)) else shape_or_path
    faces = faces_of(shape)

    def sample(e, n):
        c = BRepAdaptor_Curve(e)
        t0, t1 = c.FirstParameter(), c.LastParameter()
        P = [c.Value(t0 + (t1 - t0) * k / (n - 1)) for k in range(n)]
        return np.array([[p.X(), p.Y(), p.Z()] for p in P])

    # edges and the faces they bound, by IsSame (no OCP map class: their names differ between OCP builds)
    uniq: List[Tuple[object, set]] = []
    for k, f in enumerate(faces):
        ex = TopExp_Explorer(f, TopAbs_EDGE)
        while ex.More():
            e = TopoDS.Edge(ex.Current())
            for u in uniq:
                if u[0].IsSame(e):
                    u[1].add(k)
                    break
            else:
                uniq.append((e, {k}))
            ex.Next()
    edges = []
    for e, fs in uniq:
        if len(fs) == 2:
            i, j = sorted(fs)
            edges.append(SharedEdge((i, j), sample(e, samples)))
    bnd: Dict[int, List[np.ndarray]] = {}
    for k, f in enumerate(faces):
        loops = []
        wx = TopExp_Explorer(f, TopAbs_WIRE)
        while wx.More():
            w = TopoDS.Wire(wx.Current())
            ex = BRepTools_WireExplorer(w, f)
            pts = []
            while ex.More():
                e = ex.Current()
                s = sample(e, max(5, samples // 3))
                if ex.Orientation() == TopAbs_REVERSED:
                    s = s[::-1]
                pts.extend(s[:-1].tolist())
                ex.Next()
            if pts:
                loops.append(np.asarray(pts))
            wx.Next()
        bnd[k] = loops
    return Adjacency("step", edges, bnd, "B-rep edges shared by two faces (OCP)")


# ---------------------------------------------------------------- results

@dataclass
class GroupRuling:
    p0: np.ndarray
    p1: np.ndarray
    normal: np.ndarray                  # the kerf side: the wire centre is the ruling + wire radius * normal
    face: int
    kind: str                           # face | joint | derived

    def to_dict(self):
        return {"p0": self.p0.tolist(), "p1": self.p1.tolist(), "normal": self.normal.tolist(), "face": self.face,
                "kind": self.kind}


@dataclass
class Group:
    id: int
    faces: List[int]                    # in sweep order
    closed: bool
    rulings: List[GroupRuling]
    joints: List[Dict[str, object]] = field(default_factory=list)

    @property
    def R(self) -> np.ndarray:
        return np.array([[r.p0, r.p1] for r in self.rulings], dtype=float).reshape(-1, 2, 3)

    @property
    def N(self) -> np.ndarray:
        return np.array([r.normal for r in self.rulings], dtype=float).reshape(-1, 3)

    def mean_normal(self) -> np.ndarray:
        n = self.N.sum(axis=0)
        return n / float(np.linalg.norm(n)) if np.linalg.norm(n) > 1e-6 * max(len(self.rulings), 1) else 0 * n

    def mean_direction(self) -> np.ndarray:
        """Mean ruling direction (the rulings are aligned p0 -> p1 along the group)."""
        R = self.R
        d = R[:, 1] - R[:, 0]
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-300)
        m = d.sum(axis=0)
        return m / float(np.linalg.norm(m)) if np.linalg.norm(m) > 1e-6 * max(len(self.rulings), 1) else 0 * m

    def as_face_dict(self) -> Dict[str, object]:
        """The group as one ordered ruled face (lithocam.offcut.rulings_of and lithocam.wirepath read it)."""
        return {"index": self.id, "label": "wire", "ordered": True,
                "rulings": [{"p0": r.p0.tolist(), "p1": r.p1.tolist(), "normal": r.normal.tolist()}
                            for r in self.rulings]}

    def to_dict(self) -> Dict[str, object]:
        return {"id": self.id, "faces": self.faces, "closed": self.closed,
                "rulings": [r.to_dict() for r in self.rulings], "joints": jsonable(self.joints)}


@dataclass
class GroupResult:
    groups: List[Group]
    alone: Dict[int, str]               # face -> why it stayed alone (wire faces) or why it is not cut (others)
    not_wire: Dict[int, str]
    joints_refused: List[Dict[str, object]]
    adjacency_source: str
    notes: List[str] = field(default_factory=list)

    def sweeps(self) -> int:
        return len(self.groups)

    def to_dict(self) -> Dict[str, object]:
        return {"groups": [g.to_dict() for g in self.groups], "alone": {str(k): v for k, v in self.alone.items()},
                "not_wire": {str(k): v for k, v in self.not_wire.items()},
                "joints_refused": jsonable(self.joints_refused), "adjacency_source": self.adjacency_source,
                "notes": list(self.notes)}


# ---------------------------------------------------------------- per-face geometry

class _FaceGeo:
    """Sorted rulings, sweep axis and (planar) polygon of one face."""

    def __init__(self, f: Face, loops: Optional[List[np.ndarray]]):
        self.f = f
        order = sweep_order(f.rulings)
        self.R = align_rulings(f.rulings[order])
        self.N = f.normals[order]
        m = self.R.mean(axis=1)
        self.c = m.mean(axis=0) if len(m) else np.zeros(3)
        if len(m) >= 2:
            self.axis = np.linalg.svd(m - self.c, full_matrices=False)[2][0]
        else:
            self.axis = np.zeros(3)
        self.s = (m - self.c) @ self.axis if len(m) else np.zeros(0)
        self.loops2 = None
        self.from_boundary = False
        if f.planar:
            p, n = f.plane
            a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
            self.e1 = unit(np.cross(n, a))
            self.e2 = np.cross(n, self.e1)
            self.o = p
            if loops:
                self.loops2 = [self.to2(l) for l in loops if len(l) >= 3]
                self.from_boundary = True
            if not self.loops2:
                P2 = self.to2(f.rulings.reshape(-1, 3))
                self.loops2 = [_hull2(P2)] if len(P2) >= 3 else None

    def to2(self, P) -> np.ndarray:
        P = np.atleast_2d(np.asarray(P, float)) - self.o
        return np.c_[P @ self.e1, P @ self.e2]

    def to3(self, Q) -> np.ndarray:
        Q = np.atleast_2d(np.asarray(Q, float))
        return self.o + Q[:, :1] * self.e1 + Q[:, 1:2] * self.e2


_hull2 = hull2


def _chords(loops2: List[np.ndarray], p: np.ndarray, d: np.ndarray) -> List[Tuple[float, float]]:
    """Intervals of the 2D line p + t d (d unit) inside the polygon (even-odd over the loops)."""
    nrm = np.array([-d[1], d[0]])
    ts = []
    for L in loops2:
        A, B = L, np.roll(L, -1, axis=0)
        sa, sb = (A - p) @ nrm, (B - p) @ nrm
        cross = (sa > 0) != (sb > 0)
        if not cross.any():
            continue
        w = sa[cross] / (sa[cross] - sb[cross])
        X = A[cross] + w[:, None] * (B[cross] - A[cross])
        ts.extend(((X - p) @ d).tolist())
    ts.sort()
    return [(ts[k], ts[k + 1]) for k in range(0, len(ts) - 1, 2)]


# ---------------------------------------------------------------- joint test

def _straight(P: np.ndarray, tol: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    a, b = P[0], P[-1]
    L = float(np.linalg.norm(b - a))
    if L <= tol:
        return None
    d = (b - a) / L
    w = P - a
    dev = float(np.max(np.linalg.norm(w - (w @ d)[:, None] * d, axis=1)))
    return (a, b) if dev <= tol else None


def _is_ruling(g: _FaceGeo, a, b, rules: GroupRules) -> Tuple[bool, str, Dict[str, object]]:
    """Whether the straight edge a-b is a ruling of the face (see the module text), with the end it joins (0 or 1 for
    non-planar faces) and the angle error."""
    e = unit(b - a)
    m = (a + b) / 2
    f = g.f
    if f.planar:
        p, n = f.plane
        dev = float(max(abs((a - p) @ n), abs((b - p) @ n)))
        if dev > rules.dist_tol:
            return False, "the edge leaves the plane of face {} by {:.4g}".format(f.index, dev), {}
        return True, "", {"end": None, "angle_deg": 0.0}
    n = len(g.R)
    if n == 0:
        return False, "face {} has no rulings".format(f.index), {}
    d = [unit(r[1] - r[0]) for r in g.R]
    if n == 1:
        ang = axial_angle_deg(d[0], e)
        ok = ang <= rules.angle_tol_deg
        return ok, "" if ok else "the edge is {:.2f} deg from the ruling of face {}".format(ang, f.index), \
            {"end": 1, "angle_deg": ang}
    sE = float((m - g.c) @ g.axis)
    end = 0 if abs(sE - g.s[0]) <= abs(sE - g.s[-1]) else n - 1
    prev = 1 if end == 0 else n - 2
    spacing = abs(g.s[end] - g.s[prev])
    gap = sE - g.s[end]
    outward = g.s[end] - g.s[prev]
    if gap * outward < 0 and abs(gap) > rules.dist_tol:
        return False, "the edge lies between rulings of face {}, not at an end of its sweep".format(f.index), {}
    if abs(gap) > spacing + rules.dist_tol:
        return False, "the edge lies {:.4g} beyond the end ruling of face {} (ruling spacing {:.4g})".format(
            abs(gap), f.index, spacing), {}
    de, dp = d[end], d[prev]
    if de @ dp < 0:
        dp = -dp
    k = abs(gap) / spacing if spacing > 0 else 0.0
    pred = de + (de - dp) * k
    ang = axial_angle_deg(pred, e)
    if ang > rules.angle_tol_deg:
        return False, "the edge is {:.2f} deg from the ruling direction of face {} extrapolated to it (tolerance " \
                      "{:g})".format(ang, f.index, rules.angle_tol_deg), {"angle_deg": ang}
    return True, "", {"end": 0 if end == 0 else 1, "angle_deg": ang}


def _side(g: _FaceGeo, a, b, toward_edge: bool) -> Optional[float]:
    e = unit(b - a)
    m = (a + b) / 2
    f = g.f
    if f.planar:
        c = g.to3(np.mean(np.vstack(g.loops2), axis=0))[0] if g.loops2 is not None else g.c
        n = f.plane[1]
    else:
        k = int(np.argmin(np.linalg.norm(g.R.mean(axis=1) - m, axis=1)))
        c, n = g.R[k].mean(axis=0), g.N[k]
    t = (m - c) if toward_edge else (c - m)
    t = t - (t @ e) * e
    if np.linalg.norm(t) <= 1e-12 * max(np.linalg.norm(m), 1.0):
        return None
    return float(np.cross(unit(t), n) @ e)


def _quad_ok(g: _FaceGeo, E1, E2, rules: GroupRules) -> Tuple[bool, str]:
    """A planar face with two joints must be the quadrilateral between the two joint edges."""
    a1, b1 = E1
    a2, b2 = E2
    if np.linalg.norm(a1 - a2) + np.linalg.norm(b1 - b2) > np.linalg.norm(a1 - b2) + np.linalg.norm(b1 - a2):
        a2, b2 = b2, a2
    k = max(len(g.R), 3)
    tol = rules.dist_tol
    if g.from_boundary:
        for i in range(1, k + 1):
            t = i / (k + 1)
            p, q = a1 + t * (a2 - a1), b1 + t * (b2 - b1)
            P2 = g.to2(np.array([p, q]))
            L = float(np.linalg.norm(P2[1] - P2[0]))
            if L <= tol:
                return False, "the two joint edges of face {} meet: the sweep would pivot".format(g.f.index)
            d = (P2[1] - P2[0]) / L
            ivs = _chords(g.loops2, P2[0], d)
            hit = [iv for iv in ivs if iv[0] - tol <= L / 2 <= iv[1] + tol]
            if not hit or abs(hit[0][0]) > tol or abs(hit[0][1] - L) > tol:
                return False, "face {} is not the quadrilateral between its two joint edges (line {} of {})".format(
                    g.f.index, i, k)
        return True, ""
    # no boundary: the report's rulings must be chords of the quadrilateral
    Q = g.to2(np.array([a1, b1, b2, a2]))
    for r in g.R:
        P2 = g.to2(r)
        L = float(np.linalg.norm(P2[1] - P2[0]))
        if L <= tol:
            continue
        d = (P2[1] - P2[0]) / L
        ivs = _chords([Q], P2[0], d)
        hit = [iv for iv in ivs if iv[0] - tol <= L / 2 <= iv[1] + tol]
        if not hit or abs(hit[0][0]) > tol or abs(hit[0][1] - L) > tol:
            return False, "face {}: its rulings are not chords of the quadrilateral between its joint edges".format(
                g.f.index)
    return True, ""


def _parallel_lines(g: _FaceGeo, a, b, k: int, rules: GroupRules) -> Tuple[Optional[np.ndarray], str]:
    """Lines parallel to the joint edge a-b across a planar face, from the edge to the far side (k lines)."""
    P2 = g.to2(np.array([a, b]))
    L = float(np.linalg.norm(P2[1] - P2[0]))
    d = (P2[1] - P2[0]) / L
    nrm = np.array([-d[1], d[0]])
    allp = np.vstack(g.loops2)
    w = (allp - P2[0]) @ nrm
    if abs(w.max()) < abs(w.min()):
        nrm, w = -nrm, -w
    W = float(w.max())
    if W <= rules.dist_tol:
        return None, "face {} has no width across its joint edge".format(g.f.index)
    out = []
    for i in range(1, k + 1):
        off = W * i / (k + 1)
        p = P2[0] + nrm * off
        ivs = _chords(g.loops2, p, d)
        if len(ivs) != 1:
            return None, "face {} is not convex across its joint edge ({} chords at one offset)".format(
                g.f.index, len(ivs))
        t0, t1 = ivs[0]
        out.append(g.to3(np.array([p + t0 * d, p + t1 * d])))
    return np.array(out), ""


# ---------------------------------------------------------------- grouping

def group_faces(report, adjacency: Optional[Adjacency], rules: GroupRules) -> GroupResult:
    """See the module text. `report`: anything lithocam.wireplan._common.load_report reads."""
    faces, _ = load_report(report)
    mark_planar(faces, rules.dist_tol)
    by = {f.index: f for f in faces}
    adjacency = adjacency or Adjacency("none", note=NO_ADJACENCY)
    notes = []
    if adjacency.source == "none":
        notes.append(adjacency.note or NO_ADJACENCY)
    geo = {f.index: _FaceGeo(f, adjacency.boundaries.get(f.index)) for f in faces}
    wire = [f.index for f in faces if f.label == "wire" and len(f.rulings) >= 1]
    not_wire = {f.index: "label '{}': {}".format(f.label, f.reason) for f in faces if f.index not in wire}
    reasons: Dict[int, List[str]] = {i: [] for i in wire}
    refused: List[Dict[str, object]] = []

    # 1. candidate joints
    cands = []
    for E in adjacency.edges:
        i, j = E.faces
        if i not in by or j not in by:
            continue
        tag = "edge {}-{}".format(i, j)
        if i not in wire or j not in wire:
            other = j if i in wire else i
            for x in (i, j):
                if x in wire:
                    reasons[x].append("{}: face {} is not a wire face".format(tag, other))
            continue
        if by[i].ordered or by[j].ordered:
            for x in (i, j):
                reasons[x].append("{}: an ordered face keeps its own sweep".format(tag))
            continue
        st = _straight(E.points, rules.dist_tol)
        if st is None:
            msg = "{}: the shared edge is not straight within {:g}".format(tag, rules.dist_tol)
            for x in (i, j):
                reasons[x].append(msg)
            refused.append({"faces": [i, j], "reason": msg})
            continue
        a, b = st
        oki, wi, ii = _is_ruling(geo[i], a, b, rules)
        okj, wj, ij = _is_ruling(geo[j], a, b, rules)
        if not (oki and okj):
            msg = "{}: {}".format(tag, wi or wj)
            for x in (i, j):
                reasons[x].append(msg)
            refused.append({"faces": [i, j], "reason": msg})
            continue
        si, sj = _side(geo[i], a, b, True), _side(geo[j], a, b, False)
        if si is None or sj is None or si * sj <= 0:
            msg = "{}: the wire would change its kerf side across the edge".format(tag)
            for x in (i, j):
                reasons[x].append(msg)
            refused.append({"faces": [i, j], "reason": msg})
            continue
        nplanar = int(by[i].planar) + int(by[j].planar)
        ang = max(ii["angle_deg"], ij["angle_deg"])
        cands.append(((nplanar, round(ang, 9), -float(np.linalg.norm(b - a)), i, j),
                      {"faces": (i, j), "a": a, "b": b, "end": {i: ii["end"], j: ij["end"]}, "angle_deg": ang}))
    cands.sort(key=lambda c: c[0])

    # 2. greedy selection
    joints: Dict[int, List[dict]] = {i: [] for i in wire}
    accepted: List[dict] = []
    for _, J in cands:
        i, j = J["faces"]
        tag = "edge {}-{}".format(i, j)
        bad = None
        for x in (i, j):
            if len(joints[x]) >= 2:
                bad = "{}: face {} already joins two faces".format(tag, x)
            elif not by[x].planar and any(o["end"][x] == J["end"][x] for o in joints[x]):
                bad = "{}: face {} already joins another face at that end of its sweep".format(tag, x)
            elif by[x].planar and joints[x]:
                o = joints[x][0]
                ok, why = _quad_ok(geo[x], (o["a"], o["b"]), (J["a"], J["b"]), rules)
                if not ok:
                    bad = "{}: {}".format(tag, why)
            if bad:
                break
        if bad is None and any(o["faces"] == J["faces"] for o in joints[i]):
            bad = "{}: the two faces are joined already".format(tag)
        if bad is None:
            joints[i].append(J)
            joints[j].append(J)
            chain = _walk(i, joints)
            ok, why = _assemble(chain, joints, geo, by, rules)[1:]
            if not ok:
                joints[i].remove(J)
                joints[j].remove(J)
                bad = "{}: {}".format(tag, why)
        if bad:
            for x in (i, j):
                reasons[x].append(bad)
            refused.append({"faces": [i, j], "reason": bad})
        else:
            accepted.append(J)

    # 3. chains
    groups: List[Group] = []
    done = set()
    for i in sorted(wire):
        if i in done:
            continue
        chain = _walk(i, joints)
        done.update(f for f, _, _ in chain[0])
        (seq, closed), ok, why = _assemble(chain, joints, geo, by, rules)
        used = [Jin for _, Jin, _ in chain[0] if Jin is not None]
        groups.append(Group(len(groups), [f for f, _, _ in chain[0]], closed, seq,
                            [{"faces": list(J["faces"]), "a": J["a"].tolist(), "b": J["b"].tolist(),
                              "angle_deg": J["angle_deg"]} for J in used]))
    alone = {}
    for g in groups:
        if len(g.faces) == 1:
            i = g.faces[0]
            alone[i] = "; ".join(dict.fromkeys(reasons[i])) if reasons[i] else (
                adjacency.note if adjacency.source == "none" else "no shared edge with another wire face")
    return GroupResult(groups, alone, not_wire, refused, adjacency.source, notes)


def _walk(start: int, joints: Dict[int, List[dict]]):
    """((face, entry joint, exit joint) in order, closed) of the chain holding `start`."""
    def other(J, f):
        return J["faces"][1] if J["faces"][0] == f else J["faces"][0]
    # walk one way from start: an end of the chain, or back to start (a loop)
    prev, cur = None, start
    members = [start]
    closed = False
    while True:
        nxt = [J for J in joints[cur] if J is not prev]
        if not nxt:
            break
        J = nxt[0]
        f = other(J, cur)
        if f == start:
            closed = True
            break
        members.append(f)
        prev, cur = J, f
    seq = []
    if closed:
        first = min(members)
        J0 = joints[first][0]
        prev_j, cur = J0, first
        while True:
            outs = [J for J in joints[cur] if J is not prev_j]
            out = outs[0]
            seq.append((cur, prev_j, out))
            nxt = other(out, cur)
            if nxt == first:
                break
            prev_j, cur = out, nxt
        return seq, True
    cur, prev_j = cur, None
    while True:
        outs = [J for J in joints[cur] if J is not prev_j]
        out = outs[0] if outs else None
        seq.append((cur, prev_j, out))
        if out is None:
            break
        prev_j, cur = out, other(out, cur)
    return seq, False


def _face_lines(g: _FaceGeo, f: Face, Jin, Jout, rules: GroupRules) -> Tuple[Optional[np.ndarray], List[str], str]:
    """Rulings of one face between its entry and exit joints, entry side first; kinds per ruling."""
    if f.planar:
        k = max(len(g.R), 1)
        if Jin is not None and Jout is not None:
            a1, b1, a2, b2 = Jin["a"], Jin["b"], Jout["a"], Jout["b"]
            if np.linalg.norm(a1 - a2) + np.linalg.norm(b1 - b2) > np.linalg.norm(a1 - b2) + np.linalg.norm(b1 - a2):
                a2, b2 = b2, a2
            L = [np.array([a1 + t * (a2 - a1), b1 + t * (b2 - b1)]) for t in (np.arange(1, k + 1) / (k + 1))]
            R = np.array([[a1, b1]] + L + [[a2, b2]])
            return R, ["joint"] + ["derived"] * k + ["joint"], ""
        if Jin is not None or Jout is not None:
            J = Jin if Jin is not None else Jout
            lines, why = _parallel_lines(g, J["a"], J["b"], k, rules)
            if lines is None:
                return None, [], why
            R = np.concatenate([np.array([[J["a"], J["b"]]]), lines])
            kinds = ["joint"] + ["derived"] * len(lines)
            if Jin is None:
                R, kinds = R[::-1], kinds[::-1]
            return R, kinds, ""
        return g.R.copy(), ["face"] * len(g.R), ""
    R = g.R.copy()
    kinds = ["face"] * len(R)
    rev = (Jin is not None and Jin["end"][f.index] == 1) or (Jout is not None and Jout["end"][f.index] == 0)
    if rev:
        R, kinds = R[::-1], kinds[::-1]
    if Jin is not None:
        R = np.concatenate([np.array([[Jin["a"], Jin["b"]]]), R])
        kinds = ["joint"] + kinds
    if Jout is not None:
        R = np.concatenate([R, np.array([[Jout["a"], Jout["b"]]])])
        kinds = kinds + ["joint"]
    return R, kinds, ""


def _normals(g: _FaceGeo, f: Face, R: np.ndarray) -> np.ndarray:
    if f.planar:
        return np.repeat(f.plane[1][None], len(R), axis=0)
    m = g.R.mean(axis=1)
    out = []
    for r in R:
        k = int(np.argmin(np.linalg.norm(m - r.mean(axis=0), axis=1)))
        out.append(g.N[k])
    return np.array(out)


def _assemble(chain, joints, geo, by, rules: GroupRules):
    """((rulings, closed), ok, why): the chain's rulings in sweep order, and the crossing test."""
    seq, closed = chain
    out: List[GroupRuling] = []
    for f, Jin, Jout in seq:
        R, kinds, why = _face_lines(geo[f], by[f], Jin, Jout, rules)
        if R is None:
            return ([], closed), False, why
        N = _normals(geo[f], by[f], R)
        for r, n, kd in zip(R, N, kinds):
            out.append(GroupRuling(np.asarray(r[0], float), np.asarray(r[1], float), np.asarray(n, float), f, kd))
    # align p0 -> p1 along the chain
    for k in range(1, len(out)):
        if float((out[k].p1 - out[k].p0) @ (out[k - 1].p1 - out[k - 1].p0)) < 0:
            out[k].p0, out[k].p1 = out[k].p1, out[k].p0
    if len(seq) > 1:                                  # a face alone keeps its report rulings: the report decides it
        why = _crossing(out, [J for _, J, _ in seq if J is not None], rules)
        if why:
            return (out, closed), False, why
    return (out, closed), True, ""


def _crossing(out: List[GroupRuling], js: List[dict], rules: GroupRules) -> str:
    tol = rules.dist_tol
    lines = [(J["a"], unit(J["b"] - J["a"])) for J in js if J is not None]
    segs = []
    for r in out:
        d = r.p1 - r.p0
        L = float(np.linalg.norm(d))
        if L <= tol:
            segs.append(None)
            continue
        u = d / L
        segs.append((r.p0 - u * rules.extend, r.p1 + u * rules.extend, L + 2 * rules.extend))
    for a in range(len(out)):
        for b in range(a + 1, len(out)):
            if segs[a] is None or segs[b] is None:
                continue
            if out[a].face == out[b].face and out[a].kind != "face" and out[b].kind != "face":
                continue                                    # derived lines of one plane (quadrilateral checked)
            if axial_angle_deg(out[a].p1 - out[a].p0, out[b].p1 - out[b].p0) <= rules.angle_tol_deg:
                continue
            p0, p1, La = segs[a]
            q0, q1, Lb = segs[b]
            dist, s, t = seg_seg(p0, p1, q0, q1)
            if dist > tol:
                continue
            ea, eb = tol / La, tol / Lb
            if not (ea < s < 1 - ea and eb < t < 1 - eb):
                continue
            x = p0 + s * (p1 - p0)
            if any(float(np.linalg.norm((x - la) - ((x - la) @ lu) * lu)) <= tol for la, lu in lines):
                continue
            return "ruling {} (face {}) crosses ruling {} (face {}) at ({:.4g}, {:.4g}, {:.4g})".format(
                a, out[a].face, b, out[b].face, *x)
    return ""


# ---------------------------------------------------------------- command line: B-rep adjacency to JSON

def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse  # noqa: PLC0415
    ap = argparse.ArgumentParser(prog="python -m lithocam.wireplan.groups",
                                 description="Write the face adjacency of a STEP part (needs OCP) as JSON.")
    ap.add_argument("step")
    ap.add_argument("--json", required=True)
    a = ap.parse_args(argv)
    adj = adjacency_from_step(a.step)
    Path(a.json).write_text(json.dumps(adj.to_dict()), encoding="utf-8")
    print("faces with boundaries {}, shared edges {}".format(len(adj.boundaries), len(adj.edges)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
