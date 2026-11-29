# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Disc comb roughing of a free-form part: families of parallel blade cuts from a few fixed orientations.

Geometry only (manifold3d solids, numpy). No robot planning, no posts. See docs/DISC_ROUGHING.md.

    blade = Blade(radius=175.0, kerf=3.2, flange_radius=50.0)
    plan = plan_comb((V, F), {"xmin": .., "xmax": .., ...}, blade, [Orientation.of(0, 90), Orientation.of(90, 90)],
                     pitch=20.0, allowance=3.0, stepdown=6.0)
    for o in plan.orientations: o.cuts, o.fins, o.slabs, o.removed_volume, o.stock_after
    plan.remaining, plan.balance_error, remainder((V, F), plan.remaining, 3.0, cell=4.0)
    verify_cuts(plan, (V, F))            # independent exact check; raises CutRefused with the cut index

Frame of an orientation: g the plunge direction (unit, in the blade plane, into the stock), n the blade normal (the
spindle axis), t = g x n the travel direction. Blade-plane coordinates of a point x: u = x . t, w = x . g, and
s = x . n across the comb. All lengths in the caller's unit (mm in lithocam).

The method, per orientation, on the stock the earlier orientations left:

1. Kerf planes at `pitch` along n over the stock: kerf j is the slab |s - s_j| <= kerf / 2, the gaps between kerfs
   are the fins (thickness pitch - kerf).
2. Depth. For kerf j the lower outline H(u) (smallest w per station u) of the model is taken over the kerf slab and
   both neighbouring gaps, widened by c = allowance + break_allowance: a fin is broken at its root and the break is
   not controlled, so the model inside the fins limits the kerf too. The deepest blade centre at station u is the
   disc of radius R + c lowered on that outline along g (first contact):
       w(u) = min over x, |x - u| < R + c, of H(x) - sqrt((R + c)^2 - (x - u)^2).
   Triangle edges clipped to the slab and the slab's two plane sections give H exactly per station bin (the lower
   outline of a convex polygon is the lower outline of its edges). Bins are `resolution` wide; a point is taken
   anywhere in its bin and the centre anywhere in its own bin (one bin of slack on the distance), and each node
   takes the smallest of itself and its two neighbours, so the straight move between two nodes is clear as well.
3. Flange. The flange is wider than the kerf. It is taken as a cylinder of radius flange_radius + clearance that is
   infinitely long along n and must stay outside the outline of the whole stock seen along n (and flange_radius + c
   outside the model's). The outline is continued sideways at its end values, so the blade enters through the
   outline that faces the plunge and never from beside the stock. So the rim is never more than
   R - flange_radius - clearance below the stock outline at the blade centre's station (Cut.depth). The same holds
   for a guard arc when the blade gives one.
4. Table. The rim (and the guard radius) stays table_clearance above the table plane; a station that cannot is not
   cut.
5. Fin height. With max_fin_height the kerf is no deeper than that below the stock's outline over the kerf and its
   two fins.
6. Passes. Levels `stepdown` apart along g from the stock's first point. At a level the blade centre runs straight
   along t over each run of stations whose w(u) reaches the level, trimmed to the stations where the kerf holds
   stock in that level's layer, and enters and leaves each run by a pure plunge along g. First contact along g is monotone, so every plunge is clear of everything above, and a blade that only
   plunges and runs at depths it could plunge to can always retract: no cut traps the blade by geometry.
7. Solids. The area a kerf's passes sweep (discs as inscribed polygons, so the modelled removal lies inside the
   true sweep) is extruded over the kerf and cut from the stock. A fin is the stock in a gap above both
   neighbouring groove bottoms (the intersection of the two swept areas); it is removed after the kerfs. Stock a
   kerf frees completely is a slab.
8. Freed pieces go through lithocam.offcut (support, stability, fall zone). A slab that rests on or leans against
   the kerf (pinch), or that drops or tips onto the workpiece or a caller obstacle, refuses the cut that frees it.

Every refusal is a CutRefused error carrying the orientation and the cut index (on_refusal="skip" collects them and
leaves the kerf uncut). verify_cuts measures the result again by another method: the exact distance from samples of
the model surface to the swept blade solid of every cut, the flange against samples of the stock, the table.

Nothing here is a cutting rate or a strength: pitch, allowance, stepdown, clearances and fin limits are the
caller's. The source of the process (parallel cuts in stepped passes, slices removed by hand, a terraced profile
left for finishing): Garrido Campos, Silva and Saez 2021, doi:10.3390/machines9120327.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["Blade", "Orientation", "Cut", "Fin", "Slab", "OrientationResult", "CombPlan", "CutRefused",
           "plan_comb", "verify_cuts", "remainder", "choose_orientations", "cuts_to_records", "time_estimate"]

_Z = np.array([0.0, 0.0, 1.0])
ARC_SEGMENTS = 24            # chords per quarter circle of the swept-area polygons (inscribed)
DUST = 1e-9                  # pieces below this share of the stock volume are numeric dust (kept in the balance)


class CutRefused(ValueError):
    """A cut that must not be made. `orientation` and `cut_index` name it (Cut.index); `reason` says why."""

    def __init__(self, orientation: int, cut_index: int, reason: str):
        super().__init__("orientation {}, cut {}: {}".format(orientation, cut_index, reason))
        self.orientation = int(orientation)
        self.cut_index = int(cut_index)
        self.reason = reason


@dataclass(frozen=True)
class Blade:
    """A disc blade. clearance: kept between the flange (and guard) and the stock. guard_radius > radius with
    guard_half_angle_deg: a guard that covers the rim within that angle either side of the direction opposite to
    the plunge; 0 = no guard."""
    radius: float
    kerf: float
    flange_radius: float
    clearance: float = 0.0
    guard_radius: float = 0.0
    guard_half_angle_deg: float = 0.0

    def __post_init__(self):
        if not (self.radius > 0 and self.kerf > 0 and 0 <= self.flange_radius < self.radius):
            raise ValueError("need radius > flange_radius >= 0 and kerf > 0")
        if self.clearance < 0 or self.radius - self.flange_radius - self.clearance <= 0:
            raise ValueError("clearance must be >= 0 and leave a positive depth")
        if self.guard_radius and (self.guard_radius < self.radius or not 0 < self.guard_half_angle_deg <= 180):
            raise ValueError("a guard needs guard_radius >= radius and 0 < guard_half_angle_deg <= 180")

    @property
    def max_depth(self) -> float:
        """R - r_f - clearance: the deepest the rim goes below the stock outline."""
        return self.radius - self.flange_radius - self.clearance

    def scaled(self, f: float) -> "Blade":
        return Blade(self.radius * f, self.kerf * f, self.flange_radius * f, self.clearance * f,
                     self.guard_radius * f, self.guard_half_angle_deg)


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float).reshape(3)
    L = float(np.linalg.norm(v))
    if L == 0.0:
        raise ValueError("zero-length direction")
    return v / L


@dataclass(frozen=True)
class Orientation:
    """A blade orientation in the part frame: plunge direction g and blade normal n (perpendicular units)."""
    plunge: Tuple[float, float, float]
    normal: Tuple[float, float, float]
    table_deg: float = 0.0
    tilt_deg: float = 0.0
    roll_deg: float = 0.0

    @staticmethod
    def of(table_deg: float, tilt_deg: float, roll_deg: float = 0.0) -> "Orientation":
        """From a turntable angle, a tilt and a roll. The blade comes from the side of the part at `table_deg`
        about z; tilt as in lithocam.statue.Setup (0 from above, 90 horizontal): the approach direction is
        sin(tilt) r + cos(tilt) z with r = (cos table, sin table, 0), and the plunge is its opposite. roll turns the
        blade about the plunge: 0 = the blade plane holds z (a vertical blade for a horizontal plunge), 90 = the
        blade plane is horizontal for a horizontal plunge."""
        th, ti, ro = (math.radians(float(x)) for x in (table_deg, tilt_deg, roll_deg))
        r = np.array([math.cos(th), math.sin(th), 0.0])
        g = -(math.sin(ti) * r + math.cos(ti) * _Z)
        n0 = np.array([-math.sin(th), math.cos(th), 0.0])
        n = math.cos(ro) * n0 + math.sin(ro) * np.cross(g, n0)
        return Orientation(tuple(g), tuple(n), float(table_deg), float(tilt_deg), float(roll_deg))

    def frame(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(t, g, n): travel, plunge, normal; t = g x n."""
        g, n = _unit(self.plunge), _unit(self.normal)
        if abs(float(g @ n)) > 1e-9:
            raise ValueError("the plunge direction must lie in the blade plane (plunge . normal = 0)")
        return np.cross(g, n), g, n

    def text(self) -> str:
        return "table {:g} deg, tilt {:g} deg, roll {:g} deg".format(self.table_deg, self.tilt_deg, self.roll_deg)


@dataclass
class Cut:
    """One straight pass. start, end, lead_in, lead_out: the BLADE CENTRE (kerf mid-plane). The blade plunges from
    lead_in to start along `plunge`, runs to end, and retracts to lead_out. depth: the rim's lowest point below the
    stock outline seen along the normal (at most Blade.max_depth). level: the pass number of its kerf."""
    index: int
    orientation: int
    kerf: int
    level: int
    plane_point: Tuple[float, float, float]
    normal: Tuple[float, float, float]
    direction: Tuple[float, float, float]
    plunge: Tuple[float, float, float]
    start: Tuple[float, float, float]
    end: Tuple[float, float, float]
    lead_in: Tuple[float, float, float]
    lead_out: Tuple[float, float, float]
    depth: float
    radius: float
    kerf_width: float
    plunge_from: Tuple[float, ...] = ()      # between lead_in and start: above it the kerf is open or air

    @property
    def path(self) -> np.ndarray:
        """The blade centre path, (4, 3): lead_in, start, end, lead_out."""
        return np.array([self.lead_in, self.start, self.end, self.lead_out], float)

    @property
    def length(self) -> float:
        return float(np.linalg.norm(np.subtract(self.end, self.start)))


@dataclass
class Fin:
    """The stock between two kerfs above both groove bottoms: broken off after the orientation's cuts."""
    orientation: int
    gap: int                      # gap i lies between kerf i - 1 and kerf i (0 and the last are the outer strips)
    thickness: float
    height: float                 # extent along the plunge direction
    length: float                 # extent along the travel direction
    volume: float
    centroid: Tuple[float, float, float]
    fate: Dict[str, object] = field(default_factory=dict)
    solid: object = field(default=None, repr=False)


@dataclass
class Slab:
    """A piece a cut frees completely."""
    orientation: int
    cut_index: int                # the cut that frees it (-1: freed when the fins were removed)
    volume: float
    centroid: Tuple[float, float, float]
    fate: Dict[str, object] = field(default_factory=dict)
    solid: object = field(default=None, repr=False)


@dataclass
class OrientationResult:
    index: int
    orientation: Orientation
    cuts: List[Cut] = field(default_factory=list)
    fins: List[Fin] = field(default_factory=list)
    slabs: List[Slab] = field(default_factory=list)
    refused: List[CutRefused] = field(default_factory=list)
    kerf_volume: float = 0.0
    fin_volume: float = 0.0
    slab_volume: float = 0.0
    dust_volume: float = 0.0
    kerfs: int = 0
    stock_before: object = field(default=None, repr=False)
    stock_combed: object = field(default=None, repr=False)     # after the kerfs, the fins still standing
    stock_after: object = field(default=None, repr=False)

    @property
    def removed_volume(self) -> float:
        return self.kerf_volume + self.fin_volume + self.slab_volume + self.dust_volume

    @property
    def cut_length(self) -> float:
        return float(sum(c.length for c in self.cuts))

    def report(self) -> Dict[str, object]:
        fh = [f.height for f in self.fins]
        return {"orientation": self.orientation.text(), "kerfs": self.kerfs, "cuts": len(self.cuts),
                "cut_length": self.cut_length, "max_depth": max((c.depth for c in self.cuts), default=0.0),
                "kerf_volume": self.kerf_volume, "fin_volume": self.fin_volume, "slab_volume": self.slab_volume,
                "removed_volume": self.removed_volume, "fins": len(self.fins), "slabs": len(self.slabs),
                "max_fin_height": max(fh, default=0.0), "refused": [str(e) for e in self.refused]}


@dataclass
class CombPlan:
    blade: Blade
    pitch: float
    allowance: float
    break_allowance: float
    stepdown: float
    resolution: float
    table_z: Optional[float]
    table_clearance: float
    orientations: List[OrientationResult]
    stock_volume: float
    model_volume: float
    remaining: object = field(default=None, repr=False)
    remaining_volume: float = 0.0
    notes: List[str] = field(default_factory=list)

    @property
    def cuts(self) -> List[Cut]:
        return [c for o in self.orientations for c in o.cuts]

    @property
    def removed_volume(self) -> float:
        return float(sum(o.removed_volume for o in self.orientations))

    @property
    def balance_error(self) -> float:
        """(removed pieces + remaining - stock) / stock: the pieces are measured one by one, so this checks the
        solid operations (it is not zero by construction)."""
        return (self.removed_volume + self.remaining_volume - self.stock_volume) / self.stock_volume

    @property
    def ground_fraction(self) -> float:
        """Share of the removed stone that the blade ground away (kerfs); the rest left as fins and slabs."""
        r = self.removed_volume
        return float(sum(o.kerf_volume for o in self.orientations)) / r if r > 0 else 0.0

    def report(self) -> Dict[str, object]:
        return {"stock_volume": self.stock_volume, "model_volume": self.model_volume,
                "removed_volume": self.removed_volume, "remaining_volume": self.remaining_volume,
                "left_over_model": self.remaining_volume - self.model_volume,
                "balance_error": self.balance_error, "ground_fraction": self.ground_fraction,
                "cuts": len(self.cuts), "orientations": [o.report() for o in self.orientations],
                "notes": list(self.notes)}


# ---------------------------------------------------------------------------------------------------------------
# solids
# ---------------------------------------------------------------------------------------------------------------
def _mf():
    import manifold3d as mf  # noqa: PLC0415
    return mf


def _mesh_of(m) -> Tuple[np.ndarray, np.ndarray]:
    me = m.to_mesh64() if hasattr(m, "to_mesh64") else m.to_mesh()
    return np.asarray(me.vert_properties, float)[:, :3], np.asarray(me.tri_verts, np.int64)


def _as_manifold(x, what: str):
    """Manifold from a Manifold, a (V, F) closed mesh, a box dict (xmin..zmax) or (lo, hi)."""
    mf = _mf()
    if hasattr(x, "to_mesh"):
        return x
    if isinstance(x, dict):
        lo = np.array([x["xmin"], x["ymin"], x["zmin"]], float)
        hi = np.array([x["xmax"], x["ymax"], x["zmax"]], float)
        return mf.Manifold.cube(tuple(hi - lo)).translate(tuple(lo))
    a, b = x
    a, b = np.asarray(a), np.asarray(b)
    if a.shape == (3,) and b.shape == (3,):
        return mf.Manifold.cube(tuple(np.asarray(b, float) - a)).translate(tuple(np.asarray(a, float)))
    V = np.ascontiguousarray(a, np.float64).reshape(-1, 3)
    F = np.ascontiguousarray(b, np.uint64).reshape(-1, 3)
    if hasattr(mf, "Mesh64"):
        m = mf.Manifold(mf.Mesh64(vert_properties=V, tri_verts=F))
    else:
        m = mf.Manifold(mf.Mesh(vert_properties=V.astype(np.float32), tri_verts=F.astype(np.uint32)))
    if m.is_empty() or m.volume() <= 0:
        raise ValueError("the {} mesh is not a closed, outward-oriented manifold ({})".format(what, m.status()))
    return m


def _centroid(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    v6 = np.einsum("ij,ij->i", A, np.cross(B, C))
    tot = float(v6.sum())
    if abs(tot) < 1e-300:
        return V.mean(0)
    return ((A + B + C) * v6[:, None]).sum(0) / (4.0 * tot)


# ---------------------------------------------------------------------------------------------------------------
# outlines in the blade plane
# ---------------------------------------------------------------------------------------------------------------
def _slab_segments(P: np.ndarray, F: np.ndarray, lo: float, hi: float):
    """Segments (T0, G0, T1, G1) whose lower outline is the lower outline of the mesh surface inside the slab
    lo <= s <= hi: the triangle edges clipped to the slab and the sections of the triangles by the two planes.
    P: (n, 3) vertices in frame coordinates (u, w, s)."""
    d = P[:, 2]
    dF = d[F]
    tri = F[(dF.min(1) <= hi) & (dF.max(1) >= lo)]
    out = []
    if len(tri) == 0:
        z = np.zeros(0)
        return z, z, z, z
    for i, j in ((0, 1), (1, 2), (2, 0)):
        A, B = P[tri[:, i]], P[tri[:, j]]
        da, db = A[:, 2], B[:, 2]
        dd = db - da
        flat = np.abs(dd) < 1e-300
        safe = np.where(flat, 1.0, dd)
        ta, tb = (lo - da) / safe, (hi - da) / safe
        s0 = np.where(flat, 0.0, np.maximum(np.minimum(ta, tb), 0.0))
        s1 = np.where(flat, 1.0, np.minimum(np.maximum(ta, tb), 1.0))
        ok = np.where(flat, (da >= lo) & (da <= hi), s0 <= s1)
        A, B, s0, s1 = A[ok], B[ok], s0[ok], s1[ok]
        E = B - A
        out.append((A[:, :2] + s0[:, None] * E[:, :2], A[:, :2] + s1[:, None] * E[:, :2]))
    for c in (lo, hi):
        e = d[tri] - c
        neg = e < 0
        cr = neg.any(1) & ~neg.all(1)
        tc, ec, ng = tri[cr], e[cr], neg[cr]
        if len(tc) == 0:
            continue
        pts, flags = [], []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            fl = ng[:, i] != ng[:, j]
            den = np.where(fl, ec[:, i] - ec[:, j], 1.0)
            w = ec[:, i] / den
            pts.append(P[tc[:, i], :2] + w[:, None] * (P[tc[:, j], :2] - P[tc[:, i], :2]))
            flags.append(fl)
        fl = np.stack(flags, 1)
        pt = np.stack(pts, 1)
        first = np.argmax(fl, axis=1)
        last = 2 - np.argmax(fl[:, ::-1], axis=1)
        r = np.arange(len(tc))
        out.append((pt[r, first], pt[r, last]))
    Q0 = np.vstack([o[0] for o in out])
    Q1 = np.vstack([o[1] for o in out])
    return Q0[:, 0], Q0[:, 1], Q1[:, 0], Q1[:, 1]


def _all_edges(P: np.ndarray, F: np.ndarray):
    a = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    b = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    keep = a < b                                        # each edge of a closed mesh once
    a, b = a[keep], b[keep]
    return P[a, 0], P[a, 1], P[b, 0], P[b, 1]


def _envelope(T0, G0, T1, G1, u0: float, du: float, nb: int) -> np.ndarray:
    """H[b] = the smallest w of the segments over the station bin [u0 + b du, u0 + (b + 1) du] (inf: none).
    Exact per bin: a segment's smallest w over a bin is at an end of its part inside the bin."""
    H = np.full(nb, np.inf)
    if len(T0) == 0:
        return H
    sw = T1 < T0
    T0, T1 = np.where(sw, T1, T0), np.where(sw, T0, T1)
    G0, G1 = np.where(sw, G1, G0), np.where(sw, G0, G1)
    keep = (T1 >= u0) & (T0 <= u0 + nb * du)
    T0, G0, T1, G1 = T0[keep], G0[keep], T1[keep], G1[keep]
    if len(T0) == 0:
        return H
    b0 = np.clip(np.floor((T0 - u0) / du).astype(np.int64), 0, nb - 1)
    b1 = np.clip(np.floor((T1 - u0) / du).astype(np.int64), 0, nb - 1)
    cnt = b1 - b0 + 1
    seg = np.repeat(np.arange(len(T0)), cnt)
    b = b0[seg] + (np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    t0, t1, g0, g1 = T0[seg], T1[seg], G0[seg], G1[seg]
    lo = np.maximum(t0, u0 + b * du)
    hi = np.minimum(t1, u0 + (b + 1) * du)
    dT = t1 - t0
    flat = dT <= 1e-12 * max(abs(u0) + nb * du, 1.0)
    safe = np.where(flat, 1.0, dT)
    ga = np.where(flat, np.minimum(g0, g1), g0 + (lo - t0) / safe * (g1 - g0))
    gb = np.where(flat, np.minimum(g0, g1), g0 + (hi - t0) / safe * (g1 - g0))
    np.minimum.at(H, b, np.minimum(ga, gb))
    return H


def _erode(H: np.ndarray, radius: float, du: float) -> np.ndarray:
    """Deepest centre per station of a disc of `radius` lowered along +w onto the outline H (first contact):
    w[i] = min over b of H[b] - sqrt(radius^2 - d^2), d = max(|i - b| - 1, 0) du < radius. inf: no constraint.
    One bin of slack on d: the outline point is anywhere in its bin and the centre anywhere in bin i."""
    M = int(math.ceil(radius / du)) + 1
    off = np.arange(-M, M + 1)
    d = np.maximum(np.abs(off) - 1, 0) * du
    ok = d < radius
    h = np.where(ok, np.sqrt(np.maximum(radius * radius - d * d, 0.0)), 0.0)
    pad = np.concatenate([np.full(M, np.inf), H, np.full(M, np.inf)])
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * M + 1)
    out = np.full(len(H), np.inf)
    step = max(1, 4_000_000 // (2 * M + 1))
    for a in range(0, len(H), step):
        w = win[a:a + step][:, ok] - h[ok][None, :]
        out[a:a + step] = w.min(axis=1)
    return out


def _erode_points(H: np.ndarray, pts: np.ndarray, du: float) -> np.ndarray:
    """Deepest centre per station such that the body points (dt, dg) relative to the centre stay above the
    outline: w[i] <= H[i + round(dt / du) + (-1, 0, 1)] - dg."""
    nb = len(H)
    out = np.full(nb, np.inf)
    idx = np.arange(nb)
    for dt, dg in pts:
        k = int(round(dt / du))
        for kk in (k - 1, k, k + 1):
            j = idx + kk
            ok = (j >= 0) & (j < nb)
            out[ok] = np.minimum(out[ok], H[j[ok]] - dg)
    return out


def _extend(H: np.ndarray) -> np.ndarray:
    """The stock outline continued sideways at its end values: the blade enters through the outline that faces the
    plunge, never past the stock's side (a centre beside the stock would cut into the side at the full lateral
    reach in one pass, whatever the stepdown)."""
    f = np.nonzero(np.isfinite(H))[0]
    if len(f):
        H = H.copy()
        H[:f[0]], H[f[-1] + 1:] = H[f[0]], H[f[-1]]
    return H


def _min3(w: np.ndarray) -> np.ndarray:
    p = np.concatenate([[np.inf], w, [np.inf]])
    return np.minimum(np.minimum(p[:-2], p[1:-1]), p[2:])


def _runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    m = np.r_[False, mask, False].astype(np.int8)
    d = np.diff(m)
    return list(zip(np.nonzero(d == 1)[0].tolist(), (np.nonzero(d == -1)[0] - 1).tolist()))


def _u_polygon(ua: float, ub: float, c: float, R: float, y_far: float, na: int = ARC_SEGMENTS) -> np.ndarray:
    """The area a blade sweeps on a pass: centre from (ua, c) to (ub, c), entered and left by plunges from y_far.
    Counter-clockwise in (u, w); the arcs are inscribed chords, so the polygon lies inside the true sweep."""
    ph = np.linspace(0.0, 0.5 * math.pi, na + 1)
    left = np.c_[ua - R * np.cos(ph), c + R * np.sin(ph)]
    right = np.c_[ub + R * np.sin(ph), c + R * np.cos(ph)]
    P = np.vstack([[ua - R, y_far], left, right, [ub + R, y_far]])
    return P[::-1].copy()


def _guard_points(blade: Blade, du: float) -> np.ndarray:
    """(dt, dg) samples of the guard sector (the arc at guard_radius and its two straight sides), each pushed out
    by its own chord sag so that the samples cover the outline between them."""
    rg, al = blade.guard_radius, math.radians(blade.guard_half_angle_deg)
    n = max(int(math.ceil(2 * al * rg / du)), 2)
    ph = np.linspace(-al, al, n + 1)
    sag = rg * (1 - math.cos(al / n))
    arc = np.c_[(rg + sag) * np.sin(ph), -(rg + sag) * np.cos(ph)]
    m = max(int(math.ceil((rg - blade.flange_radius) / du)), 1)
    rho = np.linspace(blade.flange_radius, rg, m + 1)
    sides = np.vstack([np.c_[rho * math.sin(s * al), -rho * math.cos(s * al)] for s in (-1.0, 1.0)])
    pts = np.vstack([arc, sides])
    pts[:, 1] += blade.clearance              # dg larger = the point counted deeper = kept further out
    return pts


# ---------------------------------------------------------------------------------------------------------------
# freed pieces (lithocam.offcut)
# ---------------------------------------------------------------------------------------------------------------
def _piece_fate(piece, body, *, kerf: float, table_z: float, plane=None, density=None, friction=None,
                obstacles=(), max_cells: int = 96) -> Dict[str, object]:
    """What a freed piece does, by lithocam.offcut on a local voxel window: the piece, the anchored body around it
    and the table. plane = (point s along n, n): the kerf that frees it, for the pinch rule. Returns state,
    support, lands_on, pinch (bool) and the reasons."""
    from . import offcut, statue as S  # noqa: PLC0415
    from .sdfstock import SdfStock  # noqa: PLC0415
    mf = _mf()
    Vp, Fp = _mesh_of(piece)
    lo, hi = Vp.min(0), Vp.max(0)
    ext = hi - lo
    reach = float(ext.max())
    wlo = np.array([lo[0] - reach, lo[1] - reach, min(table_z, lo[2]) - 0.02 * reach])
    whi = np.array([hi[0] + reach, hi[1] + reach, hi[2] + 0.02 * reach])
    out: Dict[str, object] = {"analysed": False, "state": "unknown", "pinch": False, "lands_on": "", "support": [],
                              "reason": ""}
    cell = max(float((whi - wlo).max()) / max_cells, float(ext.min()) / 3.0, 1e-9)
    for _ in range(3):
        origin = wlo - cell
        shape = tuple(int(math.ceil((whi[k] - origin[k]) / cell)) + 2 for k in range(3))
        if int(np.prod(shape)) > 12_000_000:
            out["reason"] = "the piece is too thin for the voxel window ({} cells)".format(int(np.prod(shape)))
            return out
        occ_p = S.occupancy(Vp, Fp, origin, cell, shape)
        if int(occ_p.sum()) >= 4 * offcut.MIN_SAMPLES:
            break
        cell *= 0.5
    else:
        out["reason"] = "the piece holds fewer than {} voxels".format(4 * offcut.MIN_SAMPLES)
        return out
    crop = body ^ mf.Manifold.cube(tuple(whi - wlo + 2 * cell)).translate(tuple(wlo - cell))
    labels = np.full(shape, -1, np.int64)
    if not crop.is_empty():
        Vb, Fb = _mesh_of(crop)
        labels[S.occupancy(Vb, Fb, origin, cell, shape)] = 0
    labels[occ_p] = 1
    occ = offcut.Occupancy(SdfStock(np.where(labels >= 0, -cell, cell), origin, cell))
    sup = offcut.Support(table_z=float(table_z))
    gap = float(kerf) + 2.0 * cell
    pcs = offcut._pieces(occ, labels, 2, sup, (0.0, 0.0, -1.0), density, friction, gap, comps=[1], anchored={0})
    if not pcs:
        out["reason"] = "offcut found no piece"
        return out
    p = pcs[0]
    zone = offcut.fall_zone(p, table=sup, obstacles=obstacles, occupancy=occ, labels=labels, anchored={0})
    out.update(analysed=True, state=p.state(), support=list(p.support), mode=zone.mode, lands_on=zone.lands_on,
               margin=float(p.margin_mm), mass=p.mass_kg, cell=cell, summary=p.summary() + "; " + zone.summary(),
               contacts=[str(c.get("what")) for c in zone.contacts])
    why = []
    if plane is not None:
        s, n = plane
        side = 1.0 if float(_centroid(Vp, Fp) @ n) - s > 0 else -1.0
        if side * float(n[2]) > 1e-6:
            why.append("the piece lies above the kerf and rests on it")
        if "anchored" in p.support and abs(float(n[2])) > 1e-6:
            why.append("the piece rests on the workpiece across a sloping kerf")
        if not p.falls and not p.stable and p.tip_dir is not None and float(p.tip_dir @ (-side * n)) > 1e-6:
            why.append("the piece tips toward the kerf")
    out["pinch"] = bool(why)
    hits = []
    if zone.mode != "stays" and zone.lands_on == "the anchored part":
        hits.append("the piece {} onto the workpiece".format(zone.mode))
    if zone.contacts:
        hits.append("the piece meets {}".format(", ".join(sorted(set(out["contacts"])))))
    out["hits"] = hits
    out["reason"] = "; ".join(why + hits)
    return out


# ---------------------------------------------------------------------------------------------------------------
# the planner
# ---------------------------------------------------------------------------------------------------------------
def _check_number(name: str, v, positive: bool = True) -> float:
    if v is None or isinstance(v, bool) or not np.isfinite(float(v)) or (float(v) <= 0 if positive else float(v) < 0):
        raise ValueError("{} must be given as a {} number (lithocam has no default for it)".format(
            name, "positive" if positive else "non-negative"))
    return float(v)


def plan_comb(model, stock, blade: Blade, orientations: Sequence[Orientation], pitch: float, allowance: float, *,
              stepdown: float, table_z: Optional[float] = None, table_clearance: float = 0.0,
              break_allowance: float = 0.0, max_fin_height: Optional[float] = None,
              min_fin_thickness: Optional[float] = None, resolution: Optional[float] = None,
              lead_clearance: float = 0.0, on_refusal: str = "raise", check_slabs: bool = True,
              fragment_volume: float = 0.0, check_fins: bool = False, fin_fall: str = "report", density=None, friction=None,
              fall_obstacles=()) -> CombPlan:
    """Comb roughing cuts of `model` out of `stock` (see the module text).

    model            closed mesh (V, F) or manifold3d.Manifold, part frame
    stock            Manifold, closed mesh (V, F), box dict (xmin .. zmax) or (lo, hi)
    pitch            kerf plane spacing along the blade normal; fin thickness = pitch - blade.kerf
    allowance        the blade (and every fin root) stays at least this far from the model; no default
    stepdown         pass depth along the plunge; no default
    table_z          the table plane (part frame z); None: no table rule, and freed pieces are checked against a
                     table under the lowest point of the stock
    break_allowance  added to the allowance (damage below a fin root when it is broken off); 0 = unset
    max_fin_height   depth limit below the stock outline over a kerf and its two fins; None = unlimited
    min_fin_thickness  refuses the comb when pitch - kerf is thinner; None = unchecked
    resolution       station bin width along the travel direction; default the stock diagonal / 1000
    on_refusal       "raise": the first refused cut raises CutRefused; "skip": the kerf is left uncut and the error
                     is listed in OrientationResult.refused
    check_slabs      run freed slabs through lithocam.offcut (pinch, fall); False: slabs are only listed
    fragment_volume  freed pieces up to this volume are chips: listed (Slab.fate "fragment") and not checked.
                     0 (the default) checks every piece, so a chip that drops onto the workpiece refuses its cut
    check_fins, fin_fall  run each fin through offcut after it is broken off; fin_fall "refuse" makes a fin that
                     drops or tips onto the workpiece a refusal of its deepest neighbouring cut
    density, friction, fall_obstacles  passed to lithocam.offcut
    """
    pitch = _check_number("pitch", pitch)
    allowance = _check_number("allowance", allowance, positive=False)
    stepdown = _check_number("stepdown", stepdown)
    break_allowance = _check_number("break_allowance", break_allowance, positive=False)
    if on_refusal not in ("raise", "skip"):
        raise ValueError("on_refusal: 'raise' or 'skip'")
    if fin_fall not in ("report", "refuse"):
        raise ValueError("fin_fall: 'report' or 'refuse'")
    if pitch <= blade.kerf:
        raise ValueError("pitch {:g} must exceed the kerf {:g}".format(pitch, blade.kerf))
    if min_fin_thickness is not None and pitch - blade.kerf < float(min_fin_thickness) - 1e-12:
        raise ValueError("fin thickness {:g} (pitch - kerf) is below min_fin_thickness {:g}".format(
            pitch - blade.kerf, float(min_fin_thickness)))
    if not orientations:
        raise ValueError("no orientation given")
    mm = _as_manifold(model, "model")
    st = _as_manifold(stock, "stock")
    V, F = _mesh_of(mm)
    Vs0, _ = _mesh_of(st)
    diag = float(np.linalg.norm(Vs0.max(0) - Vs0.min(0)))
    du = float(resolution) if resolution else diag / 1000.0
    notes = []
    if break_allowance == 0:
        notes.append("break_allowance is 0: no margin for damage below a fin root")
    if max_fin_height is None:
        notes.append("max_fin_height not given: fin height unchecked")
    if min_fin_thickness is None:
        notes.append("min_fin_thickness not given: fin thickness unchecked")
    if table_z is None:
        notes.append("table_z not given: no table rule")
    if fragment_volume > 0:
        notes.append("freed pieces up to {:g} volume units are chips and are not checked".format(fragment_volume))
    notes.append("not checked here: the robot, the arm, the real head shape beyond flange and guard")
    plan = CombPlan(blade, pitch, allowance, break_allowance, stepdown, du, table_z, float(table_clearance), [],
                    float(st.volume()), float(mm.volume()), notes=notes)
    next_index = 0
    for oi, o in enumerate(orientations):
        res = _comb_one(oi, o, mm, V, F, st, blade, pitch, allowance + break_allowance, stepdown, du, table_z,
                        float(table_clearance), max_fin_height, float(lead_clearance), on_refusal, check_slabs,
                        float(fragment_volume), check_fins, fin_fall, density, friction, fall_obstacles, next_index, plan.stock_volume)
        next_index += res._issued
        plan.orientations.append(res)
        st = res.stock_after
    plan.remaining = st
    plan.remaining_volume = float(st.volume())
    return plan


def _comb_one(oi, o, mm, V, F, st, blade, pitch, clear, stepdown, du, table_z, table_clr, max_fin_height, lead,
              on_refusal, check_slabs, fragment_volume, check_fins, fin_fall, density, friction, fall_obstacles, first_index,
              stock_volume) -> OrientationResult:
    mf = _mf()
    t, g, n = o.frame()
    B = np.column_stack([t, g, n])
    R, k, rf = blade.radius, blade.kerf, blade.flange_radius
    res = OrientationResult(oi, o, stock_before=st)
    res._issued = 0
    dust = DUST * stock_volume
    Vs, Fs = _mesh_of(st)
    Ps, Pm = Vs @ B, V @ B
    n_lo, n_hi = float(Ps[:, 2].min()), float(Ps[:, 2].max())
    scale = max(float(np.abs(Ps).max()), 1e-300)
    J = int(math.floor((n_hi - n_lo) / pitch + 1e-9))
    s_k = n_lo + (np.arange(J) + 1) * pitch - 0.5 * k
    gap_lo = np.r_[n_lo, s_k + 0.5 * k]
    gap_hi = np.r_[s_k - 0.5 * k, n_hi]
    r_big = max(R, blade.guard_radius)
    u0 = float(Ps[:, 0].min()) - r_big - 4 * du
    nb = int(math.ceil((float(Ps[:, 0].max()) + r_big + 4 * du - u0) / du))
    uc = u0 + (np.arange(nb) + 0.5) * du
    G0 = float(Ps[:, 1].min())
    Gmax = float(Ps[:, 1].max())
    w_out = G0 - R - lead - du                         # the rim is outside the stock outline here
    y_far = w_out - R - du
    stock_top = _extend(_envelope(*_all_edges(Ps, Fs), u0, du, nb))
    model_top = _envelope(*_all_edges(Pm, F), u0, du, nb)
    w_cap = np.minimum(_erode(stock_top, rf + blade.clearance, du), _erode(model_top, rf + clear, du))
    if blade.guard_radius:
        gp = _guard_points(blade, du)
        w_cap = np.minimum(w_cap, _erode_points(np.minimum(stock_top, model_top), gp, du))
    rho = math.sqrt(max(1.0 - float(n[2]) ** 2, 0.0))
    K: List[object] = [None] * J
    kerf_cuts: List[List[Cut]] = [[] for _ in range(J)]
    m_max = int(math.ceil((Gmax - G0) / stepdown)) + 1
    for j in range(J):
        # a model face exactly `clear` from the fins (on the slab's boundary) is at the allowed distance: the slab
        # is taken 1e-9 of the size narrower so that such a tie falls the same way at any scale
        Hw = _envelope(*_slab_segments(Pm, F, gap_lo[j] - clear + 1e-9 * scale, gap_hi[j + 1] + clear - 1e-9 * scale),
                       u0, du, nb)
        w = np.minimum(_erode(Hw, R + clear, du), w_cap)
        if max_fin_height is not None:
            Tg = _envelope(*_slab_segments(Ps, Fs, gap_lo[j], gap_hi[j + 1]), u0, du, nb)
            w = np.minimum(w, _erode(Tg + float(max_fin_height), R, du))
        feasible = np.ones(nb, bool)
        if table_z is not None:
            zreq = float(table_z) + table_clr + r_big * rho + 0.5 * k * abs(float(n[2]))
            base = (uc + 0.5 * du * np.sign(-t[2])) * t[2] + s_k[j] * n[2]       # the lower end of the station bin
            if g[2] < -1e-9:
                w = np.minimum(w, (base - zreq) / (-g[2]))
            elif g[2] > 1e-9:
                feasible &= base + w_out * g[2] >= zreq
            else:
                feasible &= base >= zreq
        w = np.where(feasible, _min3(w), -np.inf)
        # the stock inside the kerf slab at each station: from TopS (first point along the plunge) to BotS (last)
        sT0, sG0, sT1, sG1 = _slab_segments(Ps, Fs, s_k[j] - 0.5 * k, s_k[j] + 0.5 * k)
        TopS = _envelope(sT0, sG0, sT1, sG1, u0, du, nb)
        BotS = -_envelope(sT0, -sG0, sT1, -sG1, u0, du, nb)
        touch = _erode(TopS, R, du)                    # the blade centre at which the rim first meets the stock
        polys = []
        prev_runs: List[Tuple[int, int]] = []
        for m in range(1, m_max + 1):
            c = G0 + m * stepdown - R
            mask = w >= c - 1e-9 * scale               # a level the blade just reaches counts as reached
            # a pass is made where the kerf holds stock between the level before and this one, at the station of
            # the blade centre; a pass that only grazes the stock is not made
            engaged = (TopS < c + R - 1e-9 * scale) & (BotS > c + R - stepdown + 1e-9 * scale)
            runs_now: List[Tuple[int, int]] = []
            if not (mask & engaged).any():
                prev_runs = runs_now
                continue
            for ia, ib in _runs(mask):
                e = np.nonzero(engaged[ia:ib + 1])[0]
                if len(e) == 0:
                    continue
                ja, jb = ia + int(e[0]), ia + int(e[-1])
                runs_now.append((ja, jb))
                top = stock_top[ja:jb + 1]
                top = top[np.isfinite(top)]
                depth = max(float(c + R - top.min()), 0.0) if len(top) else 0.0
                a3 = uc[ja] * t + c * g + s_k[j] * n
                b3 = uc[jb] * t + c * g + s_k[j] * n
                la, lb = a3 + (w_out - c) * g, b3 + (w_out - c) * g
                rev = (m % 2 == 0)
                p0, p1, l0, l1 = (b3, a3, lb, la) if rev else (a3, b3, la, lb)
                # where the feed plunge starts: the level before when its pass opened the kerf at this station,
                # else the first touch of the stock
                js = jb if rev else ja
                if any(a_ <= js <= b_ for a_, b_ in prev_runs):
                    wf = c - stepdown
                else:
                    wf = min(float(touch[js]) - du, c) if np.isfinite(touch[js]) else c
                pf = p0 + (max(wf, w_out) - c) * g
                kerf_cuts[j].append(Cut(-1, oi, j, m, tuple(s_k[j] * n), tuple(n), tuple(-t if rev else t),
                                        tuple(g), tuple(p0), tuple(p1), tuple(l0), tuple(l1), depth, R, k,
                                        tuple(pf)))
                polys.append(_u_polygon(uc[ja], uc[jb], c, R, y_far))
            prev_runs = runs_now
        if polys:
            K[j] = mf.CrossSection(polys)
    res.kerfs = sum(1 for x in K if x is not None)
    xf = [[t[0], g[0], n[0], 0.0], [t[1], g[1], n[1], 0.0], [t[2], g[2], n[2], 0.0]]

    def prism(cs, s0: float, h: float):
        return cs.extrude(h).translate((0.0, 0.0, s0)).transform(xf)

    tz = float(table_z) if table_z is not None else float(Vs[:, 2].min())
    index = first_index
    for j in range(J):
        if K[j] is None:
            continue
        for c in kerf_cuts[j]:
            c.index = index
            index += 1
        last = kerf_cuts[j][-1].index
        inside, rest = st.split(prism(K[j], s_k[j] - 0.5 * k, k))
        comps = rest.decompose() if not rest.is_empty() else []
        freed, anchor = [], rest
        if len(comps) > 1:
            ov = [float((c ^ mm).volume()) for c in comps]
            a = int(np.argmax(ov)) if max(ov) > 0 else int(np.argmax([c.volume() for c in comps]))
            if sum(1 for v in ov if v > 1e-9 * max(ov)) > 1:
                raise AssertionError("a kerf separated the model: this must not happen")
            anchor = comps[a]
            freed = [c for i, c in enumerate(comps) if i != a]
        refusal = None
        slabs = []
        for pc in freed:
            vol = float(pc.volume())
            if vol <= dust:
                res.dust_volume += vol
                continue
            Vp, Fp = _mesh_of(pc)
            sl = Slab(oi, last, vol, tuple(_centroid(Vp, Fp)), solid=pc)
            if vol <= fragment_volume:
                sl.fate = {"analysed": False, "fragment": True, "reason": "below fragment_volume: not checked"}
            elif check_slabs:
                sl.fate = _piece_fate(pc, anchor, kerf=k, table_z=tz, plane=(float(s_k[j]), n), density=density,
                                      friction=friction, obstacles=fall_obstacles)
                if sl.fate.get("pinch") or sl.fate.get("hits"):
                    refusal = CutRefused(oi, last, "frees a piece of {:.4g} volume units: {}".format(
                        vol, sl.fate["reason"]))
            slabs.append(sl)
        if refusal is not None:
            if on_refusal == "raise":
                raise refusal
            res.refused.append(refusal)
            res.dust_volume -= sum(float(pc.volume()) for pc in freed if float(pc.volume()) <= dust)
            K[j] = None                      # the kerf is left uncut; its neighbours form no fin with it
            kerf_cuts[j] = []
            continue
        res.kerf_volume += float(inside.volume())
        res.slabs += slabs
        res.slab_volume += sum(s.volume for s in slabs)
        res.cuts += kerf_cuts[j]
        st = anchor
    res._issued = index - first_index
    res.stock_combed = st
    # fins: the stock in each gap above both neighbouring groove bottoms
    for i in range(J + 1):
        th = float(gap_hi[i] - gap_lo[i])
        if th <= 1e-9 * scale:
            continue
        a = K[i - 1] if i >= 1 else None
        b = K[i] if i < J else None
        if i == 0:
            reg = b
        elif i == J:
            reg = a
        else:
            reg = (a ^ b) if (a is not None and b is not None) else None
        if reg is None or reg.is_empty():
            continue
        # the cutting prism reaches a quarter kerf into the kerfs either side (already empty, and the region lies
        # inside both), so no face of it coincides with a kerf face: coincident faces can leave a zero-thickness
        # sheet of stock, which would then stand in the next orientation's stock outline
        fin, rest = st.split(prism(reg, float(gap_lo[i]) - 0.25 * k, th + 0.5 * k))
        vol = float(fin.volume()) if not fin.is_empty() else 0.0
        if vol <= dust:
            res.dust_volume += vol
            st = rest
            continue
        Vf, Ff = _mesh_of(fin)
        Pf = Vf @ B
        f = Fin(oi, i, th, float(np.ptp(Pf[:, 1])), float(np.ptp(Pf[:, 0])), vol, tuple(_centroid(Vf, Ff)),
                solid=fin)
        if max_fin_height is not None and f.height > float(max_fin_height) + 2 * du + stepdown:
            near = [c.index for jj in (i - 1, i) if 0 <= jj < J for c in kerf_cuts[jj]]
            raise CutRefused(oi, max(near) if near else -1, "fin {} is {:.4g} high, above max_fin_height".format(
                i, f.height))
        if check_fins:
            f.fate = _piece_fate(fin, rest, kerf=k, table_z=tz, density=density, friction=friction,
                                 obstacles=fall_obstacles)
            if fin_fall == "refuse" and f.fate.get("hits"):
                near = [c.index for jj in (i - 1, i) if 0 <= jj < J for c in kerf_cuts[jj]]
                err = CutRefused(oi, max(near) if near else -1, "fin {}: {}".format(i, f.fate["reason"]))
                if on_refusal == "raise":
                    raise err
                res.refused.append(err)
        res.fins.append(f)
        res.fin_volume += vol
        st = rest
    comps = st.decompose() if not st.is_empty() else []
    if len(comps) > 1:                       # pieces that only the fins held
        ov = [float((c ^ mm).volume()) for c in comps]
        a = int(np.argmax(ov)) if max(ov) > 0 else int(np.argmax([c.volume() for c in comps]))
        for i, pc in enumerate(comps):
            if i == a:
                continue
            vol = float(pc.volume())
            if vol <= dust:
                res.dust_volume += vol
                continue
            Vp, Fp = _mesh_of(pc)
            res.slabs.append(Slab(oi, -1, vol, tuple(_centroid(Vp, Fp)),
                                  fate={"analysed": False, "reason": "freed when the fins were removed"}, solid=pc))
            res.slab_volume += vol
        st = comps[a]
    res.stock_after = st
    return res


# ---------------------------------------------------------------------------------------------------------------
# independent verification
# ---------------------------------------------------------------------------------------------------------------
def _surface_samples(V: np.ndarray, F: np.ndarray, spacing: float) -> np.ndarray:
    """Points on the surface: every vertex and, per triangle, a barycentric grid no coarser than `spacing`."""
    A, Bv, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    L = np.maximum(np.maximum(np.linalg.norm(Bv - A, axis=1), np.linalg.norm(C - Bv, axis=1)),
                   np.linalg.norm(A - C, axis=1))
    nn = np.maximum(np.ceil(L / spacing).astype(np.int64), 1)
    out = [V]
    for m in np.unique(nn):
        if m == 1:
            continue
        sel = nn == m
        ij = [(i, j) for i in range(m + 1) for j in range(m + 1 - i) if (i, j) not in ((0, 0), (m, 0), (0, m))]
        w = np.array([(i / m, j / m, 1.0 - (i + j) / m) for i, j in ij])
        out.append((w[None, :, 0, None] * A[sel][:, None, :] + w[None, :, 1, None] * Bv[sel][:, None, :]
                    + w[None, :, 2, None] * C[sel][:, None, :]).reshape(-1, 3))
    return np.vstack(out)


def _seg_dist(pu, pw, a, b):
    """Distance in the plane from points (m,) to segments a -> b ((c, 2) each): (m, c)."""
    d = b - a
    dd = np.maximum((d * d).sum(1), 1e-300)
    x = pu[:, None] - a[None, :, 0]
    y = pw[:, None] - a[None, :, 1]
    s = np.clip((x * d[None, :, 0] + y * d[None, :, 1]) / dd[None, :], 0.0, 1.0)
    return np.hypot(x - s * d[None, :, 0], y - s * d[None, :, 1])


def verify_cuts(plan: CombPlan, model, *, tol: Optional[float] = None, sample: Optional[float] = None,
                cuts: Optional[Sequence[Cut]] = None) -> Dict[str, object]:
    """Measure every cut again, independently of the planner, and raise CutRefused for the first that fails.

    * part: the exact distance from samples of the model surface (every vertex and a grid of spacing `sample` on
      the triangles; default the planner resolution) to the swept blade solid (a disc of radius R and thickness
      kerf moved lead_in -> start -> end -> lead_out) must be at least allowance + break_allowance - tol;
    * flange: samples of the stock the orientation started from, seen along the blade normal, stay at least
      flange_radius + clearance - tol from the blade centre path, and Cut.depth <= Blade.max_depth + tol;
    * table: the rim stays table_clearance - tol above table_z.
    tol default 1e-6 of the stock size. Returns the smallest part clearance, flange clearance and table clearance
    found, with the cut each belongs to. `cuts` replaces the plan's cuts (to test altered cuts)."""
    mm = _as_manifold(model, "model")
    V, F = _mesh_of(mm)
    bl = plan.blade
    need = plan.allowance + plan.break_allowance
    sample = float(sample) if sample else plan.resolution
    all_cuts = list(plan.cuts if cuts is None else cuts)
    S = _surface_samples(V, F, sample)
    out = {"cuts": len(all_cuts), "model_samples": len(S), "sample_spacing": sample,
           "min_part_clearance": math.inf, "min_part_clearance_cut": -1,
           "min_flange_clearance": math.inf, "min_flange_clearance_cut": -1,
           "min_table_clearance": math.inf, "min_table_clearance_cut": -1,
           "max_depth": max((c.depth for c in all_cuts), default=0.0), "max_depth_allowed": bl.max_depth}
    for ores in plan.orientations:
        mine = [c for c in all_cuts if c.orientation == ores.index]
        if not mine:
            continue
        Vs, Fs = _mesh_of(ores.stock_before)
        if tol is None:
            tol_ = 1e-6 * float(np.linalg.norm(Vs.max(0) - Vs.min(0)))
        else:
            tol_ = float(tol)
        out["tol"] = tol_
        t, g, n = (np.asarray(x, float) for x in ores.orientation.frame())
        Q = S @ np.column_stack([t, g, n])
        order = np.argsort(Q[:, 2])
        Q = Q[order]
        SS = _surface_samples(Vs, Fs, max(0.25 * (bl.flange_radius + bl.clearance), sample))
        QS = SS @ np.column_stack([t, g])
        QS = QS[np.argsort(QS[:, 1])]                    # by depth along the plunge: a cut only meets the first ones
        rho = math.sqrt(max(1.0 - float(n[2]) ** 2, 0.0))
        r_big = max(bl.radius, bl.guard_radius)
        for c in mine:
            if c.depth > bl.max_depth + tol_:
                raise CutRefused(c.orientation, c.index, "depth {:.6g} exceeds R - r_f - clearance = {:.6g}".format(
                    c.depth, bl.max_depth))
            nc = np.asarray(c.normal, float)
            tc = np.cross(np.asarray(c.plunge, float), nc)
            if abs(float(nc @ n)) < 1 - 1e-9 or abs(abs(float(tc @ t)) - 1) > 1e-9:
                raise CutRefused(c.orientation, c.index, "the cut is not in its orientation's frame")
            path = c.path
            P2 = np.c_[path @ t, path @ g]
            sn = path @ n
            if float(np.ptp(sn)) > tol_:
                raise CutRefused(c.orientation, c.index, "the blade centre path leaves the blade plane")
            s = float(sn.mean())
            half = 0.5 * c.kerf_width
            i0 = np.searchsorted(Q[:, 2], s - half - need, side="right")
            i1 = np.searchsorted(Q[:, 2], s + half + need, side="left")
            if i1 > i0:
                q = Q[i0:i1]
                d2 = _seg_dist(q[:, 0], q[:, 1], P2[:-1], P2[1:]).min(axis=1)
                dist = np.hypot(np.maximum(d2 - c.radius, 0.0), np.maximum(np.abs(q[:, 2] - s) - half, 0.0))
                dmin = float(dist.min())
                if dmin < out["min_part_clearance"]:
                    out["min_part_clearance"], out["min_part_clearance_cut"] = dmin, c.index
                if dmin < need - tol_:
                    raise CutRefused(c.orientation, c.index, "the blade comes within {:.6g} of the part, allowance "
                                                             "{:.6g}".format(dmin, need))
            reach = bl.flange_radius + bl.clearance
            near = QS[:np.searchsorted(QS[:, 1], float(P2[:, 1].max()) + reach, side="right")]
            near = near[(near[:, 0] >= float(P2[:, 0].min()) - reach) & (near[:, 0] <= float(P2[:, 0].max()) + reach)]
            fd = float(_seg_dist(near[:, 0], near[:, 1], P2[:-1], P2[1:]).min()) if len(near) else math.inf
            if fd < out["min_flange_clearance"]:
                out["min_flange_clearance"], out["min_flange_clearance_cut"] = fd, c.index
            if fd < bl.flange_radius + bl.clearance - tol_:
                raise CutRefused(c.orientation, c.index, "the flange comes within {:.6g} of the stock outline, "
                                                         "needs {:.6g}".format(fd, bl.flange_radius + bl.clearance))
            if plan.table_z is not None:
                low = float(path[:, 2].min()) - r_big * rho - half * abs(float(n[2])) - plan.table_z
                if low < out["min_table_clearance"]:
                    out["min_table_clearance"], out["min_table_clearance_cut"] = low, c.index
                if low < plan.table_clearance - tol_:
                    raise CutRefused(c.orientation, c.index, "the rim comes within {:.6g} of the table plane, "
                                                             "needs {:.6g}".format(low, plan.table_clearance))
    return out


# ---------------------------------------------------------------------------------------------------------------
# what milling must still take
# ---------------------------------------------------------------------------------------------------------------
def remainder(model, remaining, allowance: float, cell: float) -> Dict[str, float]:
    """Volumes of the remaining stock by distance from the model, on voxels of `cell` (lithocam.statue.occupancy
    and mesh_field; the distance is good to about 0.3 cell, so the split between the shell and the excess is good
    to about cell x the model's area): inside the model, the allowance shell (0 .. allowance), and the excess
    above the allowance surface that milling roughing must still take. `exact_left` is the exact volume of
    remaining minus model (shell + excess) when both are manifolds."""
    from . import statue as S  # noqa: PLC0415
    mm, rm = _as_manifold(model, "model"), _as_manifold(remaining, "remaining stock")
    V, F = _mesh_of(mm)
    Vr, Fr = _mesh_of(rm)
    lo = Vr.min(0) - 2 * cell
    shape = tuple(int(math.ceil((Vr.max(0)[k] - lo[k]) / cell)) + 3 for k in range(3))
    occ = S.occupancy(Vr, Fr, lo, cell, shape)
    idx = np.argwhere(occ)
    fld = S.mesh_field(V, F, cell, allowance + 4 * cell, margin=allowance + 4 * cell)
    d = np.concatenate([fld.dist(lo + idx[a:a + 2_000_000] * cell) for a in range(0, len(idx), 2_000_000)]) \
        if len(idx) else np.zeros(0)
    v = cell ** 3
    inside = float((d < 0).sum()) * v
    shell = float(((d >= 0) & (d <= allowance)).sum()) * v
    excess = float((d > allowance).sum()) * v
    return {"cell": float(cell), "voxel_stock": float(len(idx)) * v, "inside_model": inside, "shell": shell,
            "excess": excess, "exact_left": float(rm.volume() - mm.volume()),
            "hull_minus_model": float(mm.hull().volume() - mm.volume())}


# ---------------------------------------------------------------------------------------------------------------
# orientation choice
# ---------------------------------------------------------------------------------------------------------------
def choose_orientations(model, stock, blade: Blade, candidates: Sequence[Orientation], pitch: float,
                        allowance: float, *, count: int, min_gain: float = 0.0, **kw) -> Tuple[List[Orientation],
                                                                                              List[Dict]]:
    """Greedy choice: at each step the candidate that removes the most volume from the stock the chosen ones left
    (each candidate is planned in full by plan_comb with the same arguments; freed-piece checks are off during the
    search and a candidate with a refusal is not skipped: run plan_comb on the result to see refusals). Stops after
    `count` or when the best gain is below min_gain (a share of the stock volume). Returns (orientations, log)."""
    st = _as_manifold(stock, "stock")
    mm = _as_manifold(model, "model")
    v0 = float(st.volume())
    kw = dict(kw, check_slabs=False, check_fins=False, on_refusal="skip")
    chosen: List[Orientation] = []
    log: List[Dict] = []
    left = list(candidates)
    while left and len(chosen) < count:
        gains = []
        for o in left:
            p = plan_comb(mm, st, blade, [o], pitch, allowance, **kw)
            gains.append((p.removed_volume, p))
        b = int(np.argmax([x[0] for x in gains]))
        log.append({"step": len(chosen), "candidates": [(o.text(), x[0]) for o, x in zip(left, gains)],
                    "chosen": left[b].text(), "gain": gains[b][0], "gain_share": gains[b][0] / v0})
        if gains[b][0] <= min_gain * v0:
            break
        chosen.append(left.pop(b))
        st = gains[b][1].remaining
    return chosen, log


# ---------------------------------------------------------------------------------------------------------------
# time (lithocam.estimate on the cutter-location path; no robot)
# ---------------------------------------------------------------------------------------------------------------
def cuts_to_records(cuts: Sequence[Cut], feed_mm_min: float, plunge_mm_min: float, rapid_mm_s: float) -> list:
    """lithocam.post.Rec stream of the blade centre path for lithocam.estimate: a rapid to each lead-in and on to
    Cut.plunge_from (the kerf is open or air above it), the plunge at plunge_mm_min, the run at feed_mm_min, the
    retract as a rapid. Poses are the blade centre with tool z = the
    blade normal (as lithocam.discsaw.disc_pose); joints are zero, so no joint limit enters the time. The three
    rates are the caller's."""
    from .post import Rec  # noqa: PLC0415
    q = [0.0] * 6
    recs = []

    def pose(p, c: Cut):
        x, z = np.asarray(c.direction, float), np.asarray(c.normal, float)
        T = np.eye(4)
        T[:3, 0], T[:3, 1], T[:3, 2] = x, np.cross(z, x), z
        T[:3, 3] = np.asarray(p, float) / 1000.0
        return T

    for i, c in enumerate(cuts):
        recs.append(Rec("movej" if i == 0 else "movel", {"q": q, "pose": pose(c.lead_in, c), "v": rapid_mm_s,
                                                         "cut": False}))
        if len(c.plunge_from):
            recs.append(Rec("movel", {"q": q, "pose": pose(c.plunge_from, c), "v": rapid_mm_s, "cut": False}))
        recs.append(Rec("movel", {"q": q, "pose": pose(c.start, c), "v": plunge_mm_min / 60.0, "cut": True}))
        recs.append(Rec("movel", {"q": q, "pose": pose(c.end, c), "v": feed_mm_min / 60.0, "cut": True}))
        recs.append(Rec("movel", {"q": q, "pose": pose(c.lead_out, c), "v": rapid_mm_s, "cut": False}))
    return recs


def time_estimate(plan_or_cuts, feed_mm_min: float, plunge_mm_min: float, rapid_mm_s: float, limits=None,
                  name: str = "disc comb"):
    """lithocam.estimate.Estimate of the cuts (blended and stop-and-go seconds, cut and link lengths). Fin breaking,
    table turns and blade changes are not in it."""
    from . import estimate as E  # noqa: PLC0415
    cuts = plan_or_cuts.cuts if isinstance(plan_or_cuts, CombPlan) else list(plan_or_cuts)
    return E.estimate(cuts_to_records(cuts, feed_mm_min, plunge_mm_min, rapid_mm_s), name, limits)
