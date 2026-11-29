# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Repair a scanned stone into a closed, outward-oriented mesh, each step optional and reported, never removing
rock that the scan showed.

    res = repair(V, F, containment_tol_mm=0.5, merge_tol_mm=0.05, keep="largest",
                 underside=Plane(point=(0, 0, 0), normal=(0, 0, 1)), fill_holes_up_to_mm=150.0)
    res.V, res.F, res.steps, res.containment

Steps, in this order (each runs only when asked; each reports what it changed, the volume before and after when the
mesh is closed, and the largest vertex displacement):
1. merge_vertices: vertices within `merge_tol_mm` join (chains join too; the displacement says how far any moved).
2. drop_degenerate: faces with a repeated vertex, faces of area <= `area_rel` x squared mean edge, duplicate faces.
3. keep: "largest" component, or {"min_faces": n}, or {"min_diag_mm": d}. The dropped components are DECLARED NOT
   ROCK by this rule (a table fragment, a floating speck); the containment check then excludes them, and the report
   lists them.
4. orient: one winding across every manifold edge (a flood over the faces), then each component turned outward
   (positive volume, open loops closed by centroid fans for the sign only).
5. underside: the largest open loop (or `underside_loop` index) is closed on a plane: vertical walls from the loop
   down to the plane along its normal, and a flat cap (ear clipping of the loop projected on the plane). The plane is
   the caller's table plane (a point and the normal pointing up into the rock), or "fit": the least-squares plane of
   the loop, lowered along its normal to the lowest scan vertex (the shift is reported) so no scan point is below it.
   Refused when a caller plane has scan vertices below it by more than the containment tolerance (it would cut
   rock), when the loop's projection crosses itself, or when a new wall or cap face crosses the scan.
6. fill_holes: every other open loop of length <= `fill_holes_up_to_mm` is closed (ear clipping in its least-squares
   plane, else a fan to its centroid). The fill is flat: where the unseen rock bulges out of the hole, the solid is
   smaller than the rock there by that bulge, which the scan cannot show; the hole sizes are reported so the user
   can set the scan uncertainty at least that large. Refused when a fill face crosses the scan.
7. smooth: {"iterations": n, "max_displacement_mm": d, "outward_only": bool}: lambda/mu Laplacian smoothing
   (lambda 0.5, mu -0.53, the usual pair that does not shrink a closed surface on average), each vertex's
   displacement clamped to d; with outward_only each vertex keeps only the outward part of its displacement along its
   normal (valleys fill, peaks stay). Refused when the smoothed solid does not contain the scan within the tolerance.

The HARD RULE, checked at the end on every input vertex, edge midpoint and face centroid of the kept scan: the
exact signed distance to the repaired closed surface is at most `containment_tol_mm` (inside, or outside by no more
than the tolerance). If not, `RepairRefused` CONTAINMENT. The output must be watertight (no open edge, manifold,
consistent winding), with positive volume and no crossing faces; otherwise `RepairRefused` NOT_CLOSED (with what is
left open) or SELF_INTERSECTING.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from . import _geom as G
from .health import health_report, self_intersections


class RepairRefused(ValueError):
    """A repair that cannot be done without breaking a rule. `code`: TABLE_PLANE_CUTS_SCAN, UNDERSIDE_NOT_SIMPLE,
    UNDERSIDE_CROSSES_SCAN, NO_OPEN_LOOP, HOLE_FILL_CROSSES_SCAN, SMOOTHING_REMOVES_ROCK, CONTAINMENT, NOT_CLOSED,
    SELF_INTERSECTING, NOT_ORIENTABLE, BAD_ARGUMENT, EMPTY, NON_FINITE."""

    def __init__(self, code: str, message: str, steps=None, details=None):
        super().__init__("{}: {}".format(code, message))
        self.code = code
        self.message = message
        self.steps = steps or []
        self.details = details or {}


@dataclass
class Plane:
    point: Sequence[float]
    normal: Sequence[float]            # unit after construction; points up, into the rock side

    def __post_init__(self):
        n = np.asarray(self.normal, float)
        if np.linalg.norm(n) == 0:
            raise ValueError("plane normal is zero")
        self.normal = (n / np.linalg.norm(n)).tolist()
        self.point = np.asarray(self.point, float).tolist()

    def height(self, P) -> np.ndarray:
        return (np.asarray(P, float) - np.asarray(self.point)) @ np.asarray(self.normal)


@dataclass
class StepReport:
    step: str
    status: str                       # applied, nothing to do, refused
    changed: dict = field(default_factory=dict)
    volume_before_mm3: Optional[float] = None
    volume_after_mm3: Optional[float] = None
    max_displacement_mm: float = 0.0
    note: str = ""


@dataclass
class RepairResult:
    V: np.ndarray
    F: np.ndarray
    steps: List[StepReport]
    containment: dict
    underside: Optional[dict]
    added_faces: Dict[str, np.ndarray]      # "underside_wall", "underside_cap", "hole_fill": bool masks over F
    declared_not_rock: List[dict]
    health: dict
    V_seen: Optional[np.ndarray] = None       # vertex positions before smoothing (what the scan showed)

    def unseen(self) -> dict:
        """The region repair added without seeing it, for ScannedStock: the seen solid (scan faces at their
        pre-smoothing positions, every opening closed by a fan to its loop centroid) and those fans (the closures).
        ScannedStock removes every point within the caller's recess limit of a closure from the certain solid."""
        Vs = self.V if self.V_seen is None else self.V_seen
        scan = ~np.any(np.stack(list(self.added_faces.values())), axis=0) if self.added_faces else \
            np.ones(len(self.F), bool)
        Fs = self.F[scan]
        extra, caps = [], []
        for L in G.boundary_loops(Fs):
            ci = len(Vs) + len(extra)
            extra.append(Vs[L].mean(0))
            Lr = L[::-1]
            caps.append(np.stack([Lr, np.roll(Lr, -1), np.full(len(L), ci)], axis=1))
        Vc = np.vstack([Vs, np.asarray(extra)]) if extra else Vs
        Fc = np.vstack([Fs] + caps) if caps else Fs
        closures = []
        for cap in caps:
            Vh, Fh, _ = _compact(Vc, cap)
            closures.append((Vh, Fh))
        Vc, Fc, _ = _compact(Vc, Fc)
        return {"seen_V": Vc, "seen_F": Fc, "closures": closures,
                "rule": "seen solid = scan faces before smoothing, openings closed flat by fans at their loops; "
                        "minus everything within the caller's recess limit of any closure"}

    def as_dict(self) -> dict:
        return {"steps": [asdict(s) for s in self.steps], "containment": self.containment, "underside": self.underside,
                "added_faces": {k: int(v.sum()) for k, v in self.added_faces.items()},
                "declared_not_rock": self.declared_not_rock, "health": self.health,
                "vertices": int(len(self.V)), "faces": int(len(self.F))}


# ---------------------------------------------------------------- helpers
def _closed_volume(V, F) -> Optional[float]:
    if len(F) == 0:
        return None
    et = G.edge_table(F)
    if np.all(et.count == 2) and np.all(et.forward == 1):
        return G.signed_volume(V, F)
    return None


def _compact(V, F, masks=None):
    used = np.zeros(len(V), dtype=bool)
    used[F.reshape(-1)] = True
    new = np.cumsum(used) - 1
    return V[used], new[F], used


def _hash3(Q):
    return (Q[:, 0] * np.int64(73856093)) ^ (Q[:, 1] * np.int64(19349663)) ^ (Q[:, 2] * np.int64(83492791))


def merge_vertices(V, F, tol: float):
    """Join vertices within tol (cell hashing, 27 neighbour cells, exact distance test). Each cluster keeps its
    lowest-index vertex. Returns (V, F, merged count, largest displacement, map old -> new)."""
    n = len(V)
    q = np.floor(V / tol).astype(np.int64)
    key = _hash3(q)
    o = np.argsort(key, kind="stable")
    ks = key[o]
    pairs = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                k2 = _hash3(q + np.array([dx, dy, dz]))
                lo = np.searchsorted(ks, k2, side="left")
                hi = np.searchsorted(ks, k2, side="right")
                c = hi - lo
                if c.sum() == 0:
                    continue
                i = np.repeat(np.arange(n), c)
                off = np.arange(int(c.sum())) - np.repeat(np.cumsum(c) - c, c)
                j = o[np.repeat(lo, c) + off]
                m = (i < j)
                i, j = i[m], j[m]
                close = np.linalg.norm(V[i] - V[j], axis=1) <= tol
                pairs.append(np.stack([i[close], j[close]], axis=1))
    P = np.unique(np.concatenate(pairs), axis=0) if pairs else np.zeros((0, 2), np.int64)
    lab = G.components(n, P)
    rep = np.full(lab.max() + 1, n, dtype=np.int64)
    np.minimum.at(rep, lab, np.arange(n))
    target = rep[lab]
    disp = float(np.linalg.norm(V - V[target], axis=1).max()) if n else 0.0
    F2 = target[F]
    V2, F2, used = _compact(V, F2)
    remap = (np.cumsum(used) - 1)[target]
    return V2, F2, int(n - len(np.unique(target))), disp, remap


def fan_closed_volume(V, F) -> float:
    """Signed volume of the mesh with every open loop closed by a fan to its centroid (a well-defined volume of an
    open scan, used to measure what a closing step adds)."""
    extra, caps = [], []
    for L in G.boundary_loops(F):
        ci = len(V) + len(extra)
        extra.append(V[L].mean(0))
        Lr = L[::-1]
        caps.append(np.stack([Lr, np.roll(Lr, -1), np.full(len(L), ci)], axis=1))
    Vx = np.vstack([V, np.asarray(extra)]) if extra else V
    return G.signed_volume(Vx, np.vstack([F] + caps) if caps else F)


def orient_faces(V, F):
    """Consistent winding by a flood over manifold edges, then each component outward. Returns (F, flipped count,
    conflicts, components turned inside out)."""
    et = G.edge_table(F)
    two = np.nonzero(et.count == 2)[0]
    s = et.starts[two]
    h1, h2 = et.order[s], et.order[s + 1]
    f1, f2 = h1 // 3, h2 // 3
    d1 = F[f1, h1 % 3] < F[f1, (h1 % 3 + 1) % 3]
    d2 = F[f2, h2 % 3] < F[f2, (h2 % 3 + 1) % 3]
    same = (d1 == d2).astype(np.int8)
    nF = len(F)
    a = np.concatenate([f1, f2])
    b = np.concatenate([f2, f1])
    sm = np.concatenate([same, same])
    o = np.argsort(a, kind="stable")
    a, b, sm = a[o], b[o], sm[o]
    start = np.searchsorted(a, np.arange(nF + 1))
    flip = np.full(nF, -1, dtype=np.int8)
    conflicts = 0
    from collections import deque
    for seed in range(nF):
        if flip[seed] >= 0:
            continue
        flip[seed] = 0
        dq = deque([seed])
        while dq:
            f = dq.popleft()
            for k in range(start[f], start[f + 1]):
                g = b[k]
                want = flip[f] ^ sm[k]
                if flip[g] < 0:
                    flip[g] = want
                    dq.append(g)
                elif flip[g] != want:
                    conflicts += 1
    F2 = F.copy()
    fl = flip == 1
    F2[fl] = F2[fl][:, ::-1]
    # outward per component: volume with every open loop closed by a centroid fan (for the sign only)
    lab = G.face_components(F2)
    turned = 0
    for c in range(int(lab.max()) + 1):
        fi = np.nonzero(lab == c)[0]
        sub = F2[fi]
        caps = []
        Vx = V
        extra = []
        for L in G.boundary_loops(sub):
            cidx = len(V) + len(extra)
            extra.append(V[L].mean(0))
            Lr = L[::-1]
            caps.append(np.stack([Lr, np.roll(Lr, -1), np.full(len(L), cidx)], axis=1))
        if extra:
            Vx = np.vstack([V, np.asarray(extra)])
        allf = np.vstack([sub] + caps) if caps else sub
        if G.signed_volume(Vx, allf) < 0:
            F2[fi] = F2[fi][:, ::-1]
            turned += 1
    return F2, int(fl.sum()), conflicts // 2, turned


def _contained(Vr, Fr, V, F, tol):
    """Exact signed distance of the reference scan's vertices, edge midpoints and face centroids to the closed
    surface (V, F). Returns a dict with the verdict."""
    T = Vr[Fr]
    P = np.vstack([Vr[np.unique(Fr)], T.mean(1), 0.5 * (T[:, 0] + T[:, 1]), 0.5 * (T[:, 1] + T[:, 2]),
                   0.5 * (T[:, 2] + T[:, 0])])
    md = G.MeshDistance(V, F)
    sd, _, _, _ = md.query(P, signed=True)
    out = sd > tol
    i = int(np.argmax(sd))
    return {"tolerance_mm": float(tol), "points_checked": int(len(P)),
            "points": "scan vertices, edge midpoints and face centroids of the kept scan",
            "max_signed_distance_mm": float(sd[i]), "worst_point_mm": P[i].tolist(),
            "points_outside_tolerance": int(out.sum()), "passed": bool(not out.any())}


def _fill_loop(V, Lr):
    """Triangles closing the loop given in fill order (reversed boundary order). Ear clipping in the least-squares
    plane; None when the projection is not simple."""
    c, n, _, _ = G.fit_plane(V[Lr])
    u, v = G.plane_basis(n)
    Q = np.stack([(V[Lr] - c) @ u, (V[Lr] - c) @ v], axis=1)
    tri = G.ear_clip(Q)
    if tri is None:
        return None
    return Lr[tri]


# ---------------------------------------------------------------- the repair
def repair(V, F, *, containment_tol_mm: float, merge_tol_mm: Optional[float] = None, drop_degenerate: bool = True,
           keep: Union[None, str, dict] = None, orient: bool = True, underside: Union[None, str, Plane] = None,
           underside_loop: Union[str, int] = "largest", fill_holes_up_to_mm: Optional[float] = None,
           smooth: Optional[dict] = None, area_rel: float = 1e-10, seed: int = 0) -> RepairResult:
    if containment_tol_mm is None or not np.isfinite(containment_tol_mm) or containment_tol_mm < 0:
        raise RepairRefused("BAD_ARGUMENT", "state containment_tol_mm (>= 0): how far outside the repaired solid a "
                                            "scan point may lie")
    V0, F0 = G.as_mesh(V, F)
    if len(V0) == 0 or len(F0) == 0:
        raise RepairRefused("EMPTY", "the mesh has no vertices or no faces")
    if not np.all(np.isfinite(V0)):
        raise RepairRefused("NON_FINITE", "the mesh has non-finite coordinates")
    V, F = V0.copy(), F0.copy()
    steps: List[StepReport] = []
    ref_faces = np.ones(len(F0), dtype=bool)                # input faces that stay in the containment reference
    face_origin = np.arange(len(F0))                        # current face -> input face (-1: added)
    KINDS = ("scan", "underside_wall", "underside_cap", "hole_fill")
    declared = []
    tol = float(containment_tol_mm)

    def vol():
        return _closed_volume(V, F)

    # 1 merge
    if merge_tol_mm is not None and merge_tol_mm > 0:
        vb = vol()
        V, F, merged, disp, _ = merge_vertices(V, F, float(merge_tol_mm))
        steps.append(StepReport("merge_vertices", "applied" if merged else "nothing to do",
                                {"vertices_merged": merged, "tolerance_mm": float(merge_tol_mm)}, vb, vol(), disp))
    # 2 degenerate + duplicates
    if drop_degenerate:
        vb = vol()
        me = G.mean_edge(V, F)
        rep_idx = (F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 0] == F[:, 2])
        _, ar = G.face_normals(V, F)
        zero = (~rep_idx) & (ar <= area_rel * me * me)
        keepm = ~(rep_idx | zero)
        sf = np.sort(F, axis=1)
        _, first = np.unique(sf, axis=0, return_index=True)
        uniq = np.zeros(len(F), dtype=bool)
        uniq[first] = True
        dup = keepm & ~uniq
        keepm &= uniq
        F, face_origin = F[keepm], face_origin[keepm]
        V, F, _ = _compact(V, F)
        n = int(rep_idx.sum() + zero.sum() + dup.sum())
        steps.append(StepReport("drop_degenerate", "applied" if n else "nothing to do",
                                {"repeated_vertex_faces": int(rep_idx.sum()), "zero_area_faces": int(zero.sum()),
                                 "duplicate_faces": int(dup.sum()), "area_rel": area_rel}, vb, vol(), 0.0))
    # 3 components
    if keep is not None:
        vb = vol()
        lab = G.face_components(F)
        k = int(lab.max()) + 1
        sizes = np.bincount(lab, minlength=k)
        diags = np.array([G.bbox_diag(V[np.unique(F[lab == c])]) for c in range(k)])
        if keep == "largest":
            km = np.zeros(k, bool)
            km[int(np.argmax(sizes))] = True
            rule = "largest component"
        elif isinstance(keep, dict) and "min_faces" in keep:
            km = sizes >= int(keep["min_faces"])
            rule = "components with at least {} faces".format(int(keep["min_faces"]))
        elif isinstance(keep, dict) and "min_diag_mm" in keep:
            km = diags >= float(keep["min_diag_mm"])
            rule = "components with box diagonal at least {} mm".format(float(keep["min_diag_mm"]))
        else:
            raise RepairRefused("BAD_ARGUMENT", "keep must be 'largest', {'min_faces': n} or {'min_diag_mm': d}")
        if not km.any():
            raise RepairRefused("BAD_ARGUMENT", "the keep rule keeps no component", steps)
        for c in np.nonzero(~km)[0]:
            declared.append({"faces": int(sizes[c]), "diag_mm": float(diags[c]), "rule": rule})
        fm = km[lab]
        ref_faces[face_origin[~fm]] = False
        F, face_origin = F[fm], face_origin[fm]
        V, F, _ = _compact(V, F)
        steps.append(StepReport("keep_components", "applied" if (~km).any() else "nothing to do",
                                {"components_before": k, "components_kept": int(km.sum()),
                                 "faces_dropped": int(sizes[~km].sum()), "rule": rule,
                                 "dropped_are_declared_not_rock": True}, vb, vol(), 0.0))
    # 4 orient
    if orient:
        vb = vol()
        F, nflip, conflicts, turned = orient_faces(V, F)
        if conflicts:
            raise RepairRefused("NOT_ORIENTABLE", "{} edges cannot be given one winding (a non-orientable or "
                                                  "non-manifold patch); repair the scan in a mesh editor".format(conflicts), steps)
        steps.append(StepReport("orient", "applied" if (nflip or turned) else "nothing to do",
                                {"faces_flipped_for_consistency": nflip, "components_turned_outward": turned},
                                vb, vol(), 0.0))
    kind = np.zeros(len(F), np.int8)
    # 5 underside
    under = None
    if underside is not None:
        loops = G.boundary_loops(F)
        if not loops:
            raise RepairRefused("NO_OPEN_LOOP", "the scan has no open loop to close on a plane", steps)
        lens = [float(np.linalg.norm(V[L] - V[np.roll(L, -1)], axis=1).sum()) for L in loops]
        li = int(np.argmax(lens)) if underside_loop == "largest" else int(underside_loop)
        L = loops[li]
        used = np.unique(F)
        if isinstance(underside, str) and underside == "fit":
            c, n, rms, mx = G.fit_plane(V[L])
            if (V[used].mean(0) - c) @ n < 0:
                n = -n
            low = float(((V[used] - c) @ n).min())
            shift = -low if low < 0 else 0.0
            plane = Plane(c - shift * n, n)
            source = "fitted to the open loop (rms {:.3f} mm, max {:.3f} mm), lowered {:.3f} mm along its normal to " \
                     "the lowest scan vertex".format(rms, mx, shift)
        elif isinstance(underside, Plane):
            plane = underside
            h = plane.height(V[used])
            below = h < -tol
            if below.any():
                raise RepairRefused("TABLE_PLANE_CUTS_SCAN", "{} scan vertices lie below the table plane by up to "
                                    "{:.3f} mm (tolerance {:.3f} mm): closing on it would cut rock the scan shows. "
                                    "Check the plane or the registration".format(int(below.sum()), float(-h.min()), tol),
                                    steps, {"vertices_below": int(below.sum()), "max_below_mm": float(-h.min())})
            shift = 0.0
            source = "given by the caller"
        else:
            raise RepairRefused("BAD_ARGUMENT", "underside must be 'fit' or a Plane", steps)
        nrm = np.asarray(plane.normal)
        hL = plane.height(V[L])
        Pp = V[L] - hL[:, None] * nrm
        base = len(V)
        V = np.vstack([V, Pp])
        Lp = base + np.arange(len(L))
        # walls: boundary half-edge a->b; the wall walks b->a
        a, b = L, np.roll(L, -1)
        ap, bp = Lp, np.roll(Lp, -1)
        wall = np.vstack([np.stack([b, a, ap], axis=1), np.stack([b, ap, bp], axis=1)])
        u, v = G.plane_basis(nrm)
        Lr = Lp[::-1]
        Q = np.stack([(V[Lr] - plane.point) @ u, (V[Lr] - plane.point) @ v], axis=1)
        tri = G.ear_clip(Q)
        if tri is None:
            raise RepairRefused("UNDERSIDE_NOT_SIMPLE", "the open loop projected on the plane crosses itself; the "
                                "plane may be wrong, or the loop is not the underside", steps)
        cap = Lr[tri]
        vb = vol()
        v_open = fan_closed_volume(V[:base], F)
        nF = len(F)
        F = np.vstack([F, wall, cap])
        face_origin = np.concatenate([face_origin, np.full(len(wall) + len(cap), -1)])
        kind = np.concatenate([kind, np.full(len(wall), 1), np.full(len(cap), 2)]).astype(np.int8)
        new = np.zeros(len(F), bool)
        new[nF:] = True
        nsi, _, found = self_intersections(V, F, only=new)
        if nsi:
            raise RepairRefused("UNDERSIDE_CROSSES_SCAN", "{} new wall or cap faces cross the scan: the plane passes "
                                "through the rock or the loop is not the underside".format(nsi), steps)
        cap_area = G.face_normals(V, cap)[1].sum()
        under = {"plane_point": list(map(float, plane.point)), "plane_normal": list(map(float, plane.normal)),
                 "plane_source": source, "loop_edges": int(len(L)), "loop_length_mm": lens[li],
                 "wall_height_max_mm": float(hL.max()), "wall_height_min_mm": float(hL.min()),
                 "cap_area_mm2": float(cap_area), "shift_mm": float(shift),
                 "unseen_volume_added_mm3": float(fan_closed_volume(V, F) - v_open),
                 "unseen_note": "volume between the scan's open loop (closed flat at its own level) and the table: "
                                "the scanner did not see it; the rock there may be smaller"}
        steps.append(StepReport("close_underside", "applied", {"faces_added": int(len(wall) + len(cap)),
                                                                "vertices_added": int(len(L))}, vb, vol(), 0.0,
                                "plane " + source))
    # 6 holes
    if fill_holes_up_to_mm is not None:
        vb = vol()
        loops = G.boundary_loops(F)
        filled, left = [], []
        newf = []
        for L in loops:
            ln = float(np.linalg.norm(V[L] - V[np.roll(L, -1)], axis=1).sum())
            if ln > fill_holes_up_to_mm:
                left.append(ln)
                continue
            Lr = L[::-1]
            t = _fill_loop(V, Lr)
            how = "ear clipping in the loop plane"
            if t is None:
                ci = len(V)
                V = np.vstack([V, V[L].mean(0)])
                t = np.stack([Lr, np.roll(Lr, -1), np.full(len(L), ci)], axis=1)
                how = "fan to the loop centroid"
            _, _, _, mx = G.fit_plane(V[L])
            filled.append({"edges": int(len(L)), "length_mm": ln, "plane_max_mm": mx, "method": how})
            newf.append(t)
        if newf:
            nF = len(F)
            F = np.vstack([F] + newf)
            face_origin = np.concatenate([face_origin, np.full(len(F) - nF, -1)])
            kind = np.concatenate([kind, np.full(len(F) - nF, 3)]).astype(np.int8)
            new = np.zeros(len(F), bool)
            new[nF:] = True
            nsi, _, _ = self_intersections(V, F, only=new)
            if nsi:
                raise RepairRefused("HOLE_FILL_CROSSES_SCAN", "{} hole-fill faces cross the scan".format(nsi), steps)
        steps.append(StepReport("fill_holes", "applied" if filled else "nothing to do",
                                {"holes_filled": filled, "loops_left_open_mm": left,
                                 "up_to_mm": float(fill_holes_up_to_mm)}, vb, vol(), 0.0,
                                "flat fills: the rock behind a hole may bulge out of the fill by an amount the scan "
                                "does not show"))
    # reference surface for the containment rule
    Fr = F0[ref_faces]
    rep_idx = (Fr[:, 0] == Fr[:, 1]) | (Fr[:, 1] == Fr[:, 2]) | (Fr[:, 0] == Fr[:, 2])
    Fr = Fr[~rep_idx]
    V_seen = V.copy()
    # 7 smooth
    if smooth:
        vb = vol()
        it = int(smooth.get("iterations", 0))
        dmax = float(smooth["max_displacement_mm"])
        outward = bool(smooth.get("outward_only", False))
        et = G.edge_table(F)
        E = et.edges
        pinned = np.zeros(len(V), bool)
        pinned[E[et.count != 2].reshape(-1)] = True
        cnt = np.zeros(len(V))
        np.add.at(cnt, E[:, 0], 1)
        np.add.at(cnt, E[:, 1], 1)
        cnt = np.maximum(cnt, 1)
        W = V.copy()
        for _ in range(it):
            for lam in (0.5, -0.53):
                s = np.zeros_like(W)
                np.add.at(s, E[:, 0], W[E[:, 1]])
                np.add.at(s, E[:, 1], W[E[:, 0]])
                d = s / cnt[:, None] - W
                d[pinned] = 0
                W = W + lam * d
        D = W - V
        ln = np.linalg.norm(D, axis=1)
        D *= np.minimum(1.0, dmax / np.maximum(ln, 1e-300))[:, None]
        if outward:
            Nv = G.vertex_normals(V, F)
            dn = np.einsum("ij,ij->i", D, Nv)
            D = np.maximum(dn, 0.0)[:, None] * Nv
        Vs = V + D
        chk = _contained(V0, Fr, Vs, F, tol)
        disp = float(np.linalg.norm(D, axis=1).max()) if len(D) else 0.0
        if not chk["passed"]:
            steps.append(StepReport("smooth", "refused", {"iterations": it, "outward_only": outward,
                                                          "max_displacement_bound_mm": dmax,
                                                          "scan_outside_by_mm": chk["max_signed_distance_mm"]},
                                    vb, vb, disp, "the smoothed surface would remove rock the scan shows"))
            raise RepairRefused("SMOOTHING_REMOVES_ROCK", "smoothing moves the surface inside the scan by {:.3f} mm "
                                "(tolerance {:.3f} mm); use outward_only or a smaller bound".format(
                                    chk["max_signed_distance_mm"], tol), steps, chk)
        V = Vs
        steps.append(StepReport("smooth", "applied", {"iterations": it, "outward_only": outward,
                                                      "max_displacement_bound_mm": dmax}, vb, vol(), disp))
    # final checks
    rep = health_report(V, F, area_rel=area_rel, seed=seed)
    if not rep.watertight:
        left = [round(L.length_mm, 3) for L in rep.loops]
        raise RepairRefused("NOT_CLOSED", "the result is not closed: {} open loops (lengths mm {}), {} non-manifold "
                            "edges, {} non-manifold vertices, {} inconsistent edges".format(
                                len(rep.loops), left[:10], rep.nonmanifold_edges, rep.nonmanifold_vertices,
                                rep.inconsistent_edges), steps, rep.as_dict())
    if rep.self_intersecting_pairs:
        raise RepairRefused("SELF_INTERSECTING", "{} face pairs cross ({})".format(
            rep.self_intersecting_pairs, rep.self_intersection_method), steps, rep.as_dict())
    if rep.volume_mm3 is None or rep.volume_mm3 <= 0:
        raise RepairRefused("NOT_CLOSED", "the closed result has no positive volume", steps, rep.as_dict())
    cont = _contained(V0, Fr, V, F, tol)
    if not cont["passed"]:
        raise RepairRefused("CONTAINMENT", "{} scan points lie outside the repaired solid by more than {:.3f} mm "
                            "(largest {:.3f} mm): the repair would remove rock the scan shows".format(
                                cont["points_outside_tolerance"], tol, cont["max_signed_distance_mm"]), steps, cont)
    added = {name: kind == i for i, name in enumerate(KINDS) if i}
    return RepairResult(V, F, steps, cont, under, added, declared, rep.as_dict(), V_seen)
