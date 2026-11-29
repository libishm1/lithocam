# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Selection backend for detected edges and face groups (numpy only, no GUI): ray picking, growing a selection,
a selection record that a station file can store and re-resolve, and which selection each operation takes.

    es = edgedetect.detect(V, F)
    hit = pick_chain(es, eye, ray_dir, tol=0.005, tol_deg=0.3)      # tolerances in part and view-angle terms
    loop = grow_loop(es, hit.id)                                     # the closed loop through the picked edge
    sel = make_selection(es, loop, kind="closed_loop", op="chamfer")
    text = sel.to_json()                                             # store in the station file
    res = resolve(Selection.from_json(text), edgedetect.detect(V2, F2, **sel.detect_kwargs()))
    if res.ok: step = fill("chamfer", sel, es, width=2.0)            # {"step": "chamfer", "params": {"paths": ...}}

Selection kinds: "edge_chain" (one or more chains), "closed_loop" (chains that join into closed polylines),
"face_group" (one or more face groups). `OP_TABLE` says per operation which kinds it takes and which step parameter a
selection fills; `pickable(op, es)` lists the ids the UI may offer for it.

Pick tolerances are screen independent: `tol` is a fraction of the part's bounding-box diagonal (a tube around the
ray) and `tol_deg` an angle at the ray origin (a cone; a pixel radius r at a focal length f in pixels is
atan(r / f)). A pick accepts an edge within tol * diagonal + t * tan(tol_deg) of the ray, t the distance along it.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import edgedetect as ED

SELECTION_KINDS = ("edge_chain", "closed_loop", "face_group")
CREASES = ("convex", "concave", "boundary")
PLAN_FORMATS = ("paths", "polygon", "points")     # step parameters read in plan (xy)
TIE = 1e-6                                         # two candidates are equally near within the id quantum (of the diagonal)


# ---------------------------------------------------------------- which selection each operation takes

@dataclass(frozen=True)
class OpSelection:
    op: str
    accepts: Dict[str, Tuple[str, str]]       # selection kind -> (step parameter filled, format)
    chain_kinds: Tuple[str, ...] = ()        # chain kinds allowed (empty: any)
    top_edge: bool = False                   # chains must be top edges (one face facing the axis)
    planar_group: bool = False               # face groups must be planar
    note: str = ""


_POLY = {"closed_loop": ("boundary", "polygon"), "face_group": ("boundary", "polygon")}
_BOX = {"face_group": ("region", "box3")}

OP_TABLE: Dict[str, OpSelection] = {o.op: o for o in (
    OpSelection("chamfer", {"edge_chain": ("paths", "paths"), "closed_loop": ("paths", "paths")}, ("convex",), True,
                note="top edges only; the step reads the top height under each point"),
    OpSelection("engrave", {"edge_chain": ("paths", "paths"), "closed_loop": ("paths", "paths")},
                note="2.5D: the tip follows the surface under the xy path"),
    OpSelection("disc_cut", {"closed_loop": ("outline", "polygon"), "face_group": ("outline", "polygon")},
                ("convex", "boundary", "silhouette", "section"), planar_group=True,
                note="one closed outline, counter-clockwise in xy; a face group gives its outer border in plan; "
                     "a scan section (lithocam.scancontour) when its plane is normal to z"),
    OpSelection("disc_comb", {"closed_loop": ("region", "polygon"), "face_group": ("region", "polygon")},
                planar_group=True, note="the region to comb, in plan"),
    OpSelection("raster", dict(_POLY), note="boundary polygon in plan"),
    OpSelection("waterline", dict(_POLY), note="boundary polygon in plan"),
    OpSelection("steep_shallow", dict(_POLY), note="boundary polygon in plan"),
    OpSelection("surfacing5", dict(_POLY), note="boundary polygon in plan"),
    OpSelection("pointing", dict(_POLY), note="boundary polygon in plan"),
    OpSelection("statue_trace", {"edge_chain": ("lines", "lines"), "face_group": ("region", "box3")},
                ("concave", "valley"), note="chains become statue.FeatureLine; a group sets the region box"),
    OpSelection("statue_rest", {"edge_chain": ("lines", "lines"), "face_group": ("region", "box3")},
                ("concave", "valley"), note="chains become statue.FeatureLine; a group sets the region box"),
    OpSelection("statue_finish5", dict(_BOX), note="the group's bounding box as the region"),
    OpSelection("slice_passes", dict(_BOX), note="the group's bounding box as the region"),
    OpSelection("drill", {"closed_loop": ("points", "points")}, ("convex", "concave", "boundary"),
                note="each closed loop (a hole rim) gives its centre and top"),
    OpSelection("core_drill", {"closed_loop": ("points", "points")}, ("convex", "concave", "boundary")),
    OpSelection("tap", {"closed_loop": ("points", "points")}, ("convex", "concave", "boundary")),
    OpSelection("bore", {"closed_loop": ("points", "points")}, ("convex", "concave", "boundary")),
    # steps that take no selection: they find their own geometry or take other inputs
    OpSelection("face", {}, note="stock top"),
    OpSelection("rough_plane", {}, note="whole part"),
    OpSelection("flat_land", {}, note="finds the horizontal lands itself"),
    OpSelection("rest", {}, note="from the stock or the previous tool"),
    OpSelection("pencil", {}, note="finds concave creases on the height field itself"),
    OpSelection("adaptive_raster", {}, note="whole part"),
    OpSelection("polish", {}, note="region in plan u, v; not mapped"),
    OpSelection("wire_ruled", {}, note="face indices of Station.ruled_path (lithocam.ruled), not edgedetect groups"),
    OpSelection("disc_ruled", {}, note="face indices of Station.ruled_path (lithocam.ruled), not edgedetect groups"),
    OpSelection("statue_rough", {}, note="setups and stock"),
)}


def selection_table() -> Dict[str, Dict[str, object]]:
    """OP_TABLE as plain data (JSON-able) for the UI: per op the accepted kinds, the parameter each fills, filters."""
    return {k: {"accepts": {s: {"param": p, "format": f} for s, (p, f) in v.accepts.items()},
                "chain_kinds": list(v.chain_kinds), "top_edge": v.top_edge, "planar_group": v.planar_group,
                "note": v.note} for k, v in sorted(OP_TABLE.items())}


def _spec(op: str) -> OpSelection:
    if op not in OP_TABLE:
        raise ValueError("no selection rule for operation '{}'; known: {}".format(op, ", ".join(sorted(OP_TABLE))))
    return OP_TABLE[op]


def accepts(op: str, kind: str, item) -> Tuple[bool, str]:
    """Whether `op` takes this chain (kind "edge_chain" or "closed_loop") or face group (kind "face_group")."""
    s = _spec(op)
    if kind not in s.accepts:
        return False, "{} takes {}".format(op, ", ".join(s.accepts) or "no selection")
    if isinstance(item, ED.EdgeChain):
        if s.chain_kinds and item.kind not in s.chain_kinds:
            return False, "{} takes {} chains, not {}".format(op, "/".join(s.chain_kinds), item.kind)
        if s.top_edge and not item.extra.get("top_edge"):
            return False, "{} takes top edges only".format(op)
        if item.kind == "section" and s.accepts[kind][1] in PLAN_FORMATS and not item.extra.get("plan_section"):
            # a scan section (lithocam.scancontour) on a tilted or vertical plane has no outline or path in plan
            return False, "{} works in plan (xy): it takes a scan section only when its plane is normal to z".format(op)
        return True, ""
    if isinstance(item, ED.FaceGroup):
        if s.planar_group and not item.planar:
            return False, "{} takes planar face groups".format(op)
        return True, ""
    return False, "not a chain or a face group"


def pickable(op: str, es: ED.EdgeSet) -> Dict[str, List[str]]:
    """Ids the UI may offer for `op`: {"edge_chain": [...], "closed_loop": [...], "face_group": [...]}."""
    s = _spec(op)
    out: Dict[str, List[str]] = {}
    for kind in s.accepts:
        items = es.groups if kind == "face_group" else es.chains
        out[kind] = [x.id for x in items if accepts(op, kind, x)[0]]
    return out


# ---------------------------------------------------------------- picking

@dataclass
class Pick:
    kind: str                      # "edge_chain" or "face_group"
    id: str
    distance: float                # from the ray (0 for a face hit)
    t: float                       # along the ray, model units
    point: np.ndarray              # on the edge or the face


def _ray(origin, direction):
    o = np.asarray(origin, float)
    d = np.asarray(direction, float)
    n = float(np.linalg.norm(d))
    if not n > 0:
        raise ValueError("ray direction must be non-zero")
    return o, d / n


def ray_hit(es: ED.EdgeSet, origin, direction, ids=None) -> Optional[Tuple[int, float, np.ndarray]]:
    """First triangle the ray hits (Moller-Trumbore, both sides): (triangle, t, point), or None. `ids`: only the
    triangles of these face groups."""
    if es.F is None or not len(es.F):
        return None
    o, d = _ray(origin, direction)
    F = es.F
    sel = np.arange(len(F))
    if ids is not None:
        want = np.array([i for i, g in enumerate(es.groups) if g.id in set(ids)], np.int64)
        sel = sel[np.isin(es.face_group, want)]
    A, B, C = es.V[F[sel, 0]], es.V[F[sel, 1]], es.V[F[sel, 2]]
    e1, e2 = B - A, C - A
    p = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-12 * es.diagonal ** 2
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = o - A
    u = np.einsum("ij,ij->i", s, p) * inv
    q = np.cross(s, e1)
    v = (q @ d) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
    if not hit.any():
        return None
    k = int(np.argmin(np.where(hit, t, np.inf)))
    return int(sel[k]), float(t[k]), o + t[k] * d


def _seg_ray(A, B, o, d):
    """Closest distance between segments A-B and the ray o + t d (t >= 0): (distance, t, point on segment)."""
    u = B - A
    w = A - o
    a = np.einsum("ij,ij->i", u, u)
    b = u @ d
    e = w @ d
    s = np.where(a > 0, np.clip(((e * b) - np.einsum("ij,ij->i", u, w)) / np.maximum(a - b * b, 1e-300), 0, 1), 0.0)
    for _ in range(2):           # alternate projections: point on the segment -> ray -> segment
        t = np.maximum(e + s * b, 0.0)
        Q = o + t[:, None] * d
        s = np.where(a > 0, np.clip(np.einsum("ij,ij->i", Q - A, u) / np.maximum(a, 1e-300), 0, 1), 0.0)
    P = A + s[:, None] * u
    t = np.maximum((P - o) @ d, 0.0)
    return np.linalg.norm(P - (o + t[:, None] * d), axis=1), t, P


def pick_chain(es: ED.EdgeSet, origin, direction, tol: float = 0.005, tol_deg: float = 0.0, kinds=None, ids=None,
               visible_only: bool = True) -> Optional[Pick]:
    """The chain nearest the ray within tol * diagonal + t tan(tol_deg). kinds / ids restrict the candidates (for
    example pickable(op, es)["edge_chain"]). visible_only: edges behind the first surface hit are skipped."""
    o, d = _ray(origin, direction)
    want = set(ids) if ids is not None else None
    kinds = {kinds} if isinstance(kinds, str) else (set(kinds) if kinds else None)
    segA, segB, owner = [], [], []
    for i, c in enumerate(es.chains):
        if (want is not None and c.id not in want) or (kinds is not None and c.kind not in kinds):
            continue
        P = c.closed_points()
        segA.append(P[:-1])
        segB.append(P[1:])
        owner.append(np.full(len(P) - 1, i))
    if not segA:
        return None
    A, B, own = np.vstack(segA), np.vstack(segB), np.concatenate(owner)
    dist, t, P = _seg_ray(A, B, o, d)
    lim = tol * es.diagonal + t * math.tan(math.radians(tol_deg))
    ok = dist <= lim
    if visible_only:
        h = ray_hit(es, o, d)
        if h is not None:
            ok &= t <= h[1] + max(tol * es.diagonal, 1e-9 * es.diagonal)
    if not ok.any():
        return None
    idx = np.nonzero(ok)[0]
    k = idx[np.lexsort((t[idx], dist[idx]))[0]]
    return Pick("edge_chain", es.chains[int(own[k])].id, float(dist[k]), float(t[k]), P[k])


def pick_group(es: ED.EdgeSet, origin, direction, ids=None) -> Optional[Pick]:
    """The face group of the first surface the ray hits (only groups in `ids` when given)."""
    h = ray_hit(es, origin, direction, ids)
    if h is None:
        return None
    k, t, p = h
    return Pick("face_group", es.groups[int(es.face_group[k])].id, 0.0, t, p)


# ---------------------------------------------------------------- growing a selection

def chain_groups(es: ED.EdgeSet, cid: str) -> List[str]:
    """Face groups on either side of a chain (one for a border or a smooth line inside a group)."""
    return list(es.get(cid).extra.get("groups", []))


def group_edges(es: ED.EdgeSet, gid: str, kinds=CREASES) -> List[str]:
    """Chains of the given kinds that bound (or lie in) a face group."""
    kinds = set(kinds) if kinds else None
    return [c for c in es.group(gid).chains if kinds is None or es.get(c).kind in kinds]


def _ends(es: ED.EdgeSet, cids):
    """{node: [(chain id, end 0 or 1)]} with nodes at quantised end points (closed chains have none)."""
    q = es.diagonal * 1e-6
    lo = np.asarray(es.bbox[0], float)
    nodes: Dict[tuple, List[Tuple[str, int]]] = {}
    for cid in cids:
        c = es.get(cid)
        if c.closed:
            continue
        for e, P in ((0, c.points[0]), (1, c.points[-1])):
            nodes.setdefault(tuple(np.round((P - lo) / q).astype(np.int64).tolist()), []).append((cid, e))
    return nodes


def _end_key(es, c: ED.EdgeChain, e: int):
    q = es.diagonal * 1e-6
    lo = np.asarray(es.bbox[0], float)
    return tuple(np.round(((c.points[0] if e == 0 else c.points[-1]) - lo) / q).astype(np.int64).tolist())


def grow_tangent(es: ED.EdgeSet, seed: str, max_turn_deg: float = 15.0, same_kind: bool = True) -> List[str]:
    """The tangent-continuous run through a seed chain: from each end, continue on the chain whose direction turns
    the least (at most max_turn_deg) at the shared end point, across junctions. Returns ids in travel order."""
    c0 = es.get(seed)
    if c0.closed:
        return [seed]
    cand = [c.id for c in es.chains if not c.closed and (not same_kind or c.kind == c0.kind)]
    nodes = _ends(es, cand)
    cos_m = math.cos(math.radians(max_turn_deg))
    used = {seed}

    def extend(cid, forward):
        out = []
        c, fwd = es.get(cid), forward
        while True:
            end = 1 if fwd else 0
            arr = c.tangents[-1] if fwd else -c.tangents[0]
            best = None
            for nid, ne in nodes.get(_end_key(es, c, end), []):
                if nid in used:
                    continue
                n = es.get(nid)
                dep = n.tangents[0] if ne == 0 else -n.tangents[-1]
                cs = float(np.dot(arr, dep))
                if cs >= cos_m and (best is None or cs > best[0]):
                    best = (cs, nid, ne == 0)
            if best is None:
                return out
            _, nid, nfwd = best
            used.add(nid)
            out.append(nid)
            c, fwd = es.get(nid), nfwd

    after = extend(seed, True)
    before = extend(seed, False)
    return before[::-1] + [seed] + after


def grow_loop(es: ED.EdgeSet, seed: str, group: Optional[str] = None, axis=None) -> List[str]:
    """The closed loop through a seed chain along the border of an adjacent face group: the given group, else the
    adjacent group whose border loop closes and whose normal faces the axis most (default the detection axis; the
    top outline for a top edge). Returns the loop's chain ids in order, starting at the seed. Raises when no loop
    closes."""
    c0 = es.get(seed)
    if c0.closed:
        return [seed]
    a = ED._unit(np.asarray(axis if axis is not None else es.params.get("axis", (0, 0, 1)), float))
    cands = [group] if group else sorted(chain_groups(es, seed), key=lambda g: -float(es.group(g).normal @ a))
    for gid in cands:
        border = [cid for cid in group_edges(es, gid) if not es.get(cid).closed]
        nodes = _ends(es, border)
        order, cur, end = [seed], seed, 1
        ok = True
        while True:
            key = _end_key(es, es.get(cur), end)
            nxt = [(n, e) for n, e in nodes.get(key, []) if n != cur]
            if len(nxt) != 1:
                ok = False
                break
            n, e = nxt[0]
            if n == seed:
                break
            if n in order:
                ok = False
                break
            order.append(n)
            cur, end = n, 1 - e
        if ok and len(order) >= 2:
            return order
    raise ValueError("no closed loop through {} along {}".format(seed, ", ".join(cands) or "any face group"))


# ---------------------------------------------------------------- selection records

def part_fingerprint(es: ED.EdgeSet) -> Dict[str, object]:
    """A fingerprint of the part geometry the selection refers to, independent of vertex and face order."""
    if es.V is None or not len(es.V):
        return {"diagonal": round(es.diagonal, 9)}
    lo = np.asarray(es.bbox[0], float)
    K = np.round((es.V - lo) / (es.diagonal * 1e-6)).astype(np.int64)
    K = K[np.lexsort(K.T[::-1])]
    h = hashlib.sha1(K.tobytes()).hexdigest()[:16]
    A = es.V[es.F]
    area = 0.5 * float(np.linalg.norm(np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]), axis=1).sum())
    return {"diagonal": float("{:.9g}".format(es.diagonal)), "bbox": [list(map(float, es.bbox[0])), list(map(float, es.bbox[1]))],
            "vertices": int(len(es.V)), "triangles": int(len(es.F)), "area": float("{:.9g}".format(area)),
            "vertex_hash": h, "source": es.source}


def _item_print(es: ED.EdgeSet, x) -> Dict[str, object]:
    r = lambda v: [round(float(t), 6) for t in v]   # noqa: E731
    if isinstance(x, ED.EdgeChain):
        return {"id": x.id, "kind": x.kind, "closed": x.closed, "length": round(x.length, 6), "start": r(x.points[0]),
                "end": r(x.closed_points()[-1]), "mid": r(ED._arc_point(x.closed_points(), 0.5))}
    return {"id": x.id, "kind": x.kind, "area": round(x.area, 6), "centroid": r(x.centroid), "normal": r(x.normal)}


@dataclass
class Selection:
    kind: str                                 # edge_chain, closed_loop or face_group
    ids: List[str]
    params: Dict[str, object]                 # the detection parameters (edgedetect.Params)
    part: Dict[str, object]                   # part_fingerprint at selection time
    items: List[Dict[str, object]]            # per id: kind and geometry, for reporting and re-matching
    op: str = ""
    version: int = 1
    repairs: List[Dict[str, object]] = field(default_factory=list)   # every confirmed repair (`repair`), oldest first

    def to_json(self) -> str:
        d = asdict(self)
        if not d["repairs"]:
            d.pop("repairs")                  # a selection that was never repaired keeps the record it always had
        return json.dumps(d, sort_keys=True)

    @staticmethod
    def from_json(text: str) -> "Selection":
        d = json.loads(text)
        if d.get("version") != 1:
            raise ValueError("unknown selection record version {}".format(d.get("version")))
        return Selection(**d)

    def detect_kwargs(self) -> Dict[str, object]:
        """Keyword arguments for edgedetect.detect that repeat the detection the selection was made on."""
        kw = dict(self.params)
        kw["axis"] = tuple(kw.get("axis", (0.0, 0.0, 1.0)))
        return kw


def make_selection(es: ED.EdgeSet, ids: Sequence[str], kind: Optional[str] = None, op: str = "") -> Selection:
    """A selection of chains or face groups by id. kind defaults to face_group for group ids, else edge_chain;
    closed_loop checks that the chains join into closed polylines. With op, every item must be accepted by it."""
    ids = list(ids)
    if not ids:
        raise ValueError("empty selection")
    gids = {g.id for g in es.groups}
    isgroup = [i in gids for i in ids]
    if kind is None:
        kind = "face_group" if all(isgroup) else "edge_chain"
    if kind not in SELECTION_KINDS:
        raise ValueError("selection kind must be one of {}".format(", ".join(SELECTION_KINDS)))
    items = [es.group(i) for i in ids] if kind == "face_group" else [es.get(i) for i in ids]
    if kind == "closed_loop":
        polys = ED.join_chains(items)
        if not all(cl for _, cl in polys):
            raise ValueError("the chains do not join into closed loops")
    if op:
        for x in items:
            ok, why = accepts(op, kind, x)
            if not ok:
                raise ValueError("{}: {}".format(x.id, why))
    return Selection(kind, ids, json.loads(json.dumps(es.params)), part_fingerprint(es),
                     [_item_print(es, x) for x in items], op)


@dataclass
class Resolution:
    ok: bool                                  # every id resolves
    ids: List[str]                            # the ids that resolve
    missing: List[str]
    part_changed: bool
    params_changed: bool
    message: str
    candidates: Dict[str, Tuple[str, float]] = field(default_factory=dict)   # missing id -> (nearest id, mismatch)
    # missing id -> the nearest items of the same kind, nearest first: [(id, mismatch, moved mm)]
    nearest: Dict[str, List[Tuple[str, float, float]]] = field(default_factory=dict)
    ambiguous: List[str] = field(default_factory=list)   # missing ids whose two nearest candidates are equally near


def _mismatch(a: Dict[str, object], x, es) -> float:
    b = _item_print(es, x)
    if a["kind"] != b["kind"]:
        return math.inf
    D = es.diagonal
    if "length" in a:
        return (abs(a["length"] - b["length"]) + np.linalg.norm(np.subtract(a["start"], b["start"])) +
                np.linalg.norm(np.subtract(a["end"], b["end"])) + np.linalg.norm(np.subtract(a["mid"], b["mid"]))) / D
    return abs(a["area"] - b["area"]) / D ** 2 + float(np.linalg.norm(np.subtract(a["centroid"], b["centroid"]))) / D


def moved_mm(a: Dict[str, object], x, es) -> float:
    """How far a saved item (its record) lies from a detected one, mm: chains by their mid points, face groups by
    their centroids."""
    b = _item_print(es, x)
    k = "mid" if "mid" in a else "centroid"
    return float(np.linalg.norm(np.subtract(a[k], b[k])))


def resolve(sel: Selection, es: ED.EdgeSet, n_nearest: int = 3) -> Resolution:
    """Re-resolve a saved selection on a (re-)detected part. Ids are geometric, so an item resolves when the same
    edge or face group is detected again. Reports whether the part or the detection parameters changed, which ids
    no longer resolve, and for each the nearest items of the same kind (candidates, never applied: `repair` takes
    the caller's choice). `ambiguous` lists the lost ids whose two nearest candidates are equally near (their
    mismatches differ by at most TIE)."""
    pool = es.groups if sel.kind == "face_group" else es.chains
    have = {x.id: x for x in pool}
    ids = [i for i in sel.ids if i in have]
    missing = [i for i in sel.ids if i not in have]
    part_changed = part_fingerprint(es) != sel.part
    params_changed = json.loads(json.dumps(es.params)) != sel.params
    cand: Dict[str, Tuple[str, float]] = {}
    near: Dict[str, List[Tuple[str, float, float]]] = {}
    amb: List[str] = []
    for it in sel.items:
        if it["id"] in missing:
            ranked = sorted(((_mismatch(it, x, es), x.id, x) for x in pool if x.id not in sel.ids),
                            key=lambda t: (t[0], t[1]))
            ranked = [t for t in ranked if math.isfinite(t[0])]
            if ranked:
                cand[it["id"]] = (ranked[0][1], round(float(ranked[0][0]), 6))
                near[it["id"]] = [(i, round(float(m), 6), round(moved_mm(it, x, es), 6))
                                  for m, i, x in ranked[:max(int(n_nearest), 2)]]
                if len(ranked) > 1 and ranked[1][0] - ranked[0][0] <= TIE:
                    amb.append(it["id"])
    what = {"face_group": "face groups", "closed_loop": "loop chains"}.get(sel.kind, "edge chains")
    notes = []
    if params_changed:
        notes.append("the detection parameters differ from the selection's (re-detect with sel.detect_kwargs())")
    if part_changed:
        notes.append("the part changed since the selection was made")
    if missing:
        msg = "{} of {} {} no longer resolve: {}".format(len(missing), len(sel.ids), what, ", ".join(missing))
        if cand:
            msg += "; nearest candidates (not applied): " + ", ".join(
                "{} -> {} ({:.3g})".format(k, v[0], v[1]) for k, v in cand.items())
    else:
        msg = "all {} {} resolve".format(len(sel.ids), what)
    message = "; ".join(notes + [msg])
    if amb:
        message += "; equally near candidates for {}: a choice is needed".format(", ".join(amb))
    return Resolution(not missing, ids, missing, part_changed, params_changed, message, cand, near, amb)


def repair(sel: Selection, es: ED.EdgeSet, choice: Dict[str, str]) -> Tuple[Selection, Dict[str, object]]:
    """A selection whose lost ids are replaced by the caller's chosen items: (new Selection, repair entry).

    `choice` maps every lost id to the id of a detected item of the same kind. It is the caller's decision: nothing
    here picks a candidate, not even a single very near one. ValueError when the selection resolves (nothing to
    repair), when a lost id has no choice, when a chosen id is not on the part or is of another kind, when the
    repaired selection would hold an item twice, or when the repaired chains no longer form what the selection
    was (closed loops; what its operation takes). The entry records the old ids, the new ids and per replaced id
    the mismatch and the distance moved (mm); it is appended to the new record's `repairs`."""
    res = resolve(sel, es)
    if res.ok:
        raise ValueError("the selection resolves on this part: there is nothing to repair")
    pool = {x.id: x for x in (es.groups if sel.kind == "face_group" else es.chains)}
    choice = {str(k): str(v) for k, v in dict(choice or {}).items()}
    extra = [k for k in choice if k not in res.missing]
    if extra:
        raise ValueError("not lost ids of this selection: {} (lost: {})".format(", ".join(extra), ", ".join(res.missing)))
    lacking = [m for m in res.missing if m not in choice]
    if lacking:
        raise ValueError("no candidate chosen for {}; nearest: {}".format(", ".join(lacking), "; ".join(
            "{} -> {}".format(m, ", ".join("{} ({:.3g}, {:.3g} mm)".format(*t) for t in res.nearest.get(m, []))
                              or "none of this kind on the part") for m in lacking)))
    rec = {it["id"]: it for it in sel.items}
    new_ids, moved = [], []
    for i in sel.ids:
        if i not in choice:
            new_ids.append(i)
            continue
        j = choice[i]
        if j not in pool:
            raise ValueError("candidate {} is not a detected {} on this part".format(
                j, "face group" if sel.kind == "face_group" else "chain"))
        mm = _mismatch(rec[i], pool[j], es)
        if not math.isfinite(mm):
            raise ValueError("candidate {} is a {} item, the lost {} was {}".format(
                j, pool[j].kind, i, rec[i]["kind"]))
        new_ids.append(j)
        moved.append({"old": i, "new": j, "mismatch": round(float(mm), 6),
                      "moved_mm": round(moved_mm(rec[i], pool[j], es), 6)})
    if len(set(new_ids)) != len(new_ids):
        raise ValueError("the repaired selection would hold an item twice: {}".format(
            ", ".join(sorted({i for i in new_ids if new_ids.count(i) > 1}))))
    out = make_selection(es, new_ids, sel.kind, sel.op)
    entry = {"old_ids": list(sel.ids), "new_ids": list(new_ids), "replaced": moved,
             "part_before": dict(sel.part), "part_after": dict(out.part),
             "ambiguous": [m for m in res.ambiguous]}
    out.repairs = [dict(r) for r in sel.repairs] + [entry]
    return out, entry


def resolve_part(sel: Selection, part, F=None) -> Tuple[Resolution, ED.EdgeSet]:
    """Detect edges on a (reloaded) part with the selection's parameters, then resolve. A selection made on
    lithocam.meshsegment groups (params["segment"]) is re-segmented by that module instead."""
    if "segment" in sel.params:
        from . import meshsegment  # noqa: PLC0415
        res, seg = meshsegment.resolve_part(sel, part, F)
        return res, seg.es
    if "contour" in sel.params:
        # scan sections (lithocam.scancontour): the mesh route is repeated here on the part; a cloud's sections
        # need the cloud (studio.api.Session.resolve_selection reads it again)
        from . import scancontour  # noqa: PLC0415
        c = dict(sel.params["contour"])
        if c.get("route") != "mesh":
            raise ValueError("a selection of point-cloud sections is resolved with its cloud (Session."
                             "resolve_selection), not on a mesh")
        if F is None:
            part, F = ED.weld(part)
        es = scancontour.contours_mesh(part, F, c["normal"], c["origin"], spacing=c.get("spacing"),
                                       offsets=c.get("offsets"))
        es.params = json.loads(json.dumps(sel.params))       # the same planes: the record's own parameter set
        return resolve(sel, es), es
    es = ED.detect(part, F, **sel.detect_kwargs())
    return resolve(sel, es), es


# ---------------------------------------------------------------- filling an operation's parameter

def group_outline(es: ED.EdgeSet, gid: str) -> np.ndarray:
    """The outer border of a face group projected on the xy plane, counter-clockwise, without collinear points."""
    from .meshfix import boundary_loops  # noqa: PLC0415
    g = es.group(gid)
    loops = boundary_loops(es.F[g.faces])
    best, area = None, 0.0
    for L in loops:
        P = es.V[np.asarray(L)][:, :2]
        a = 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))
        if abs(a) > abs(area):
            best, area = P, a
    if best is None or abs(area) <= 1e-9 * es.diagonal ** 2:
        raise ValueError("face group {} has no area in plan (a wall seen along the axis)".format(gid))
    P = best if area > 0 else best[::-1]
    return ED._drop_collinear(P)


def _box_text(P) -> str:
    lo, hi = P.min(0), P.max(0)
    return ",".join("{:g}".format(round(float(v), 4)) for v in (*lo, *hi))


def _items(sel_or_ids, es: ED.EdgeSet, kind: Optional[str]):
    if isinstance(sel_or_ids, Selection):
        res = resolve(sel_or_ids, es)
        if not res.ok:
            raise ValueError(res.message)
        return sel_or_ids.kind, sel_or_ids.ids
    ids = [sel_or_ids] if isinstance(sel_or_ids, str) else list(sel_or_ids)
    gids = {g.id for g in es.groups}
    return (kind or ("face_group" if all(i in gids for i in ids) else "edge_chain")), ids


def fill(op: str, selection, es: ED.EdgeSet, kind: Optional[str] = None, decimals: int = 4,
         **params) -> Dict[str, object]:
    """The step input from a selection (a Selection, or ids with `kind`): {"step": op, "params": {...}} and, for
    the statue traces, "lines" (statue.FeatureLine). Uses edgedetect.to_operation for paths, outlines and lines."""
    spec = _spec(op)
    kind, ids = _items(selection, es, kind)
    if kind not in spec.accepts:
        raise ValueError("{} takes {} (got {})".format(op, ", ".join(spec.accepts) or "no selection", kind))
    param, fmt = spec.accepts[kind]
    items = [es.group(i) for i in ids] if kind == "face_group" else [es.get(i) for i in ids]
    for x in items:
        ok, why = accepts(op, kind, x)
        if not ok:
            raise ValueError("{}: {}".format(x.id, why))
    out = {"step": op, "params": dict(params)}
    if fmt == "paths":
        out["params"][param] = ED.to_operation(items, "chamfer" if op == "chamfer" else "engrave",
                                               decimals)["params"]["paths"]
    elif fmt == "lines":
        out["lines"] = ED.to_feature_lines(items)
    elif fmt == "polygon":
        if kind == "face_group":
            if len(items) != 1:
                raise ValueError("{} takes one face group for its {}".format(op, param))
            P = group_outline(es, items[0].id)
        else:
            polys = [Q for Q, cl in ED.join_chains(items) if cl]
            if len(polys) != 1:
                raise ValueError("{} takes one closed loop for its {} (got {})".format(op, param, len(polys)))
            P = ED._drop_collinear(polys[0][:, :2])
            if 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])) < 0:
                P = P[::-1]
        out["params"][param] = ED._xy_text(P, decimals)
    elif fmt == "box3":
        P = np.vstack([es.V[np.unique(es.F[g.faces])] for g in items])
        out["params"][param] = _box_text(P)
    elif fmt == "points":
        pts = []
        for Q, cl in ED.join_chains(items):
            if not cl:
                raise ValueError("{} takes closed loops (hole rims)".format(op))
            c = Q.mean(0)
            pts.append("{},{},{}".format(*(round(float(v), decimals) for v in (c[0], c[1], Q[:, 2].max()))))
        out["params"][param] = "; ".join(pts)
    return out
