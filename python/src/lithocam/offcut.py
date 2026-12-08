# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Freed pieces after a cut: which pieces a cut frees, whether each one stands, tips, slides or falls, where it goes
and what it would hit on the way.

Stable API (the studio wire step and lithocam.statue call these; keep the signatures):

    pieces = analyse(occupancy_or_stock, support=None, gravity=(0, 0, -1), density=None, friction=None)
        occupancy_or_stock  Occupancy, SdfStock (lithocam.sdfstock), a manifold3d.Manifold, a (V, F) mesh in mm or
                            a stock box dict {"xmin", "xmax", "ymin", "ymax", "zmin", "zmax"} in mm. The grid frame is
                            the frame of that geometry (the part frame, mm). Occupancy.frame maps it to the world.
        support             None: the table top under the lowest solid sample (grid z); a number: the table top z
                            (grid frame, mm); or Support (table top, table radius, clamp box).
        gravity             direction in the WORLD frame. A turntable angle or a tilted setup enters through
                            Occupancy.frame, so the same stock tips another way in the world.
        density             kg/m3, a material name (sourced rows of lithocam.materials_mechanics, high end of the
                            range: the heavier piece) or None (volume only; the report says so).
        friction            static friction coefficient for the sliding check, a material name (the lowest sourced
                            friction_coefficient row of lithocam.materials_mechanics whose material contains the
                            name: sawn limestone, Rabat et al. 2022; sawn granite, Muhl et al. 2026) or None: the
                            check is skipped and the reason recorded.
        keyword gap_mm      how far below a sample its support may lie (default two cells); on a stock that holds
                            open kerfs give the kerf width plus two cells, or the piece seems to float.
        Returns one Piece per component that is not the anchored body.
    zone = fall_zone(piece, robot=None, configs=(), table=None, floor_z=None, obstacles=(), backend=None)
        robot       RobotModel: capsules around the URDF collision geometry and the wire, from forward kinematics.
        configs     [(q, F)]: joint vectors (rad) and the grid-to-world frame (4x4, mm) at that sample (the table
                    angle); F None = piece.frame.
        Returns FallZone: mode (stays, tips, slides, falls), the swept points, the rest pose, what it lands on, every
        contact and the closest clearance.
    count, planes = slices_for_limit(piece, limit_kg)    extra planar slices along the piece's longest axis
    CutSequence     applies wire cuts (ruled-face rulings) one by one to an occupancy and tracks the freed pieces.

Practice behind the checks (no number below comes from these; they say what to check):
  * secure the blocks that will be cut out "to ensure they cannot overturn or fall out", determine the cutting
    sequence and secure the danger area (WorkSafe Victoria, Industry standard: Safe concrete cutting and drilling,
    Edition 3, 2017);
  * never stand in the fall shadow of a slab; remove supports in a sequence that keeps slabs from shifting (OSHA,
    Hazards of transporting, unloading, storing and handling granite, marble and stone slabs, SHIB 08-12-2008);
  * wedges or shims in the kerf keep a closing cut from pinching the tool (concrete wall and wire sawing practice);
  * robotic wire roughing removes stone in "blocklike formations" (Zhang, Yin, Huang and Huang 2024,
    doi:10.1093/jcde/qwae094): each pass can free a loose block;
  * robot cells: hazard identification is the integrator's task (ISO 10218-1:2025, ISO 10218-2:2025); wire saws:
    EN 15163-1:2022 (stationary) and EN 15163-2:2022 (transportable).

Model, approximations stated once:
  * The stock is a sampled signed distance grid; a sample is solid when its distance is <= 0. Components are
    6-connected. A wire kerf in the grid is at least 1.2 cells wide (else a thin kerf could leave the two sides
    connected through one sample); the real kerf is the wire diameter. Components of fewer than 27 samples are
    slivers of the model where two kerfs meet and are not reported.
  * The kerf closes (wedges) when the piece rests on the anchored body across the kerf, or would tip toward the cut
    without that support. This is the direction of the piece's weight on the kerf faces, not a stiffness model.
  * Support: a piece sample rests on what lies below it along gravity within `gap_mm` (the kerf width plus a cell):
    another component, or the table plane. The support polygon is the convex hull of those samples projected on the
    plane normal to gravity; the stability margin is the signed distance of the projected centre of mass to its
    boundary (negative: it tips). Static rigid-body equilibrium on planar contacts, no adhesion, no ligament strength.
    A piece is `stable` when the margin exceeds one grid cell (the resolution of the model).
  * Sliding: the contact plane is fitted through the contact samples; the piece slides when the plane's slope
    exceeds atan(friction). Only checked with a friction coefficient.
  * Fall zone: a tipping piece turns about its tipping edge in steps until it touches another component, the table
    top or the floor; an unsupported piece drops along gravity; a sliding piece moves down the slope, then drops.
    The swept samples are checked against capsules around the robot links and the wire (numpy), boxes for fences,
    and with a Tesseract cell when one is given. Capsules contain their links, so clearances are conservative.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .sdfstock import SdfStock

TABLE = -1          # contact target of the table top
FLOOR = -2          # contact target of the floor
MIN_SAMPLES = 27    # components with fewer grid samples (3 x 3 x 3) are slivers of the model where kerfs meet


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float).reshape(3)
    n = float(np.linalg.norm(v))
    if n == 0.0:
        raise ValueError("zero-length direction")
    return v / n


def _apply(F: np.ndarray, P: np.ndarray) -> np.ndarray:
    return P @ F[:3, :3].T + F[:3, 3]


# ---------------------------------------------------------------- occupancy

class Occupancy:
    """Solid samples of a stock: an SdfStock (negative inside) and the grid-to-world frame (4x4, mm). Samples with
    a distance <= 0 are solid, so samples lying on a plane face count and grid-aligned faces give exact footprints;
    volumes and centres of mass use SdfStock's smoothed occupancy (exact for planar faces)."""

    def __init__(self, stock: SdfStock, frame=None):
        self.stock = stock
        self.frame = np.eye(4) if frame is None else np.asarray(frame, dtype=float)

    @property
    def cell(self) -> float:
        return self.stock.cell

    @property
    def origin(self) -> np.ndarray:
        return self.stock.origin

    @property
    def shape(self) -> Tuple[int, int, int]:
        return self.stock.shape

    @property
    def solid(self) -> np.ndarray:
        return self.stock.sdf <= 0

    def weight(self) -> np.ndarray:
        return np.clip(0.5 - self.stock.sdf.astype(np.float64) / self.cell, 0.0, 1.0)

    def points(self, idx) -> np.ndarray:
        return self.origin + np.asarray(idx, dtype=float) * self.cell

    def copy(self) -> "Occupancy":
        s = self.stock
        return Occupancy(SdfStock(s.sdf.copy(), s.origin, s.cell, s.band), self.frame.copy())

    @staticmethod
    def of(x, cell: Optional[float] = None, frame=None) -> "Occupancy":
        """Occupancy from an Occupancy, an SdfStock, a manifold3d.Manifold, a (V, F) mesh (mm) or a stock box dict.
        `cell` (mm) for meshes and boxes: default the largest extent / 60."""
        if isinstance(x, Occupancy):
            return x if frame is None else Occupancy(x.stock, frame)
        if isinstance(x, SdfStock):
            return Occupancy(x, frame)
        if isinstance(x, dict):
            lo = np.array([x["xmin"], x["ymin"], x["zmin"]], dtype=float)
            hi = np.array([x["xmax"], x["ymax"], x["zmax"]], dtype=float)
            h = float(cell or max(float(np.max(hi - lo)) / 60.0, 1e-3))
            return Occupancy(SdfStock.from_box(lo, hi, h), frame)
        if hasattr(x, "to_mesh"):                                   # manifold3d.Manifold
            m = x.to_mesh()
            x = (np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts))
        if isinstance(x, (tuple, list)) and len(x) == 2:
            V = np.asarray(x[0], dtype=float).reshape(-1, 3)
            F = np.asarray(x[1], dtype=np.int64).reshape(-1, 3)
            h = float(cell or max(float(np.max(V.max(0) - V.min(0))) / 60.0, 1e-3))
            return Occupancy(SdfStock.from_mesh(V, F, h), frame)
        raise TypeError("offcut needs an Occupancy, an SdfStock, a Manifold, a (V, F) mesh or a stock box dict")


def label(solid: np.ndarray) -> Tuple[np.ndarray, int]:
    """6-connected components: (labels int64, -1 where empty; count). scipy.ndimage when it imports, else numpy
    min-label propagation with pointer jumping."""
    try:
        from scipy import ndimage
        lab, n = ndimage.label(solid)
        return lab.astype(np.int64) - 1, int(n)
    except ImportError:
        pass
    N = solid.size
    L = np.where(solid.ravel(), np.arange(N, dtype=np.int64), N).reshape(solid.shape)
    while True:
        before = L.copy()
        for ax in range(3):
            a = [slice(None)] * 3
            b = [slice(None)] * 3
            a[ax], b[ax] = slice(0, -1), slice(1, None)
            A, B = L[tuple(a)], L[tuple(b)]
            M = np.where((A < N) & (B < N), np.minimum(A, B), N)
            L[tuple(a)] = np.minimum(L[tuple(a)], M)
            L[tuple(b)] = np.minimum(L[tuple(b)], M)
        flat = L.ravel()
        s = flat < N
        while True:                                            # pointer jumping: label = label of the label
            nxt = flat.copy()
            nxt[s] = flat[flat[s]]
            if np.array_equal(nxt, flat):
                break
            flat = nxt
        L = flat.reshape(solid.shape)
        if np.array_equal(L, before):
            break
    out = np.full(solid.shape, -1, dtype=np.int64)
    roots, inv = np.unique(L[solid], return_inverse=True)
    out[solid] = inv
    return out, int(len(roots))


# ---------------------------------------------------------------- support and density

@dataclass
class Support:
    """Where the stock is held. table_z: the table top in the grid frame (mm; None = under the lowest solid
    sample); table_radius: the table disc radius about the grid z axis (mm; None = the table extends everywhere);
    clamp: a box (lo, hi) in the grid frame: every component reaching into it is held. Without a clamp the anchored
    body is the component with the most samples on the table."""
    table_z: Optional[float] = None
    table_radius: Optional[float] = None
    clamp: Optional[Tuple[Sequence[float], Sequence[float]]] = None

    @staticmethod
    def of(s) -> "Support":
        if s is None:
            return Support()
        if isinstance(s, Support):
            return s
        if isinstance(s, (int, float)):
            return Support(table_z=float(s))
        if isinstance(s, dict):
            return Support(**s)
        raise TypeError("support: None, a table z (mm), a dict or a Support")


def density_for(material) -> Tuple[Optional[float], str]:
    """(kg/m3, source text) for a number or a material name, from lithocam.materials_mechanics density rows (the
    high end over the matching rows: the heavier estimate for a mass limit); (None, reason) when none is sourced."""
    if material is None:
        return None, "no density given"
    if isinstance(material, (int, float)):
        return float(material), "given"
    from . import materials_mechanics as mm
    best, src = None, ""
    for r in mm.lookup(str(material), "density"):
        if r["high"] is None:
            continue
        v = float(r["high"]) * (1000.0 if r["unit"] == "g/cm3" else 1.0)
        if best is None or v > best:
            best, src = v, "{} ({}, {}; {})".format(r["source"], r["material"], r["source_type"], r["read"])
    if best is None:
        return None, "no sourced density for '{}' in lithocam.materials_mechanics".format(material)
    return best, src


def friction_for(material) -> Tuple[Optional[float], str]:
    """(static friction coefficient, source text) for a number or a material name, from lithocam.materials_mechanics
    friction_coefficient rows (the LOW end over the matching rows: a smaller coefficient slides earlier, so the check
    errs on the side of sliding); (None, reason) when none is sourced. 'limestone' matches every calcarenite row,
    dry and saturated; name a row more closely ('saturated') to narrow it."""
    if material is None:
        return None, "no friction coefficient given"
    if isinstance(material, (int, float)):
        return float(material), "given"
    from . import materials_mechanics as mm
    best, src = None, ""
    for r in mm.lookup(str(material), "friction_coefficient"):
        if r["low"] is None:
            continue
        if best is None or float(r["low"]) < best:
            best, src = float(r["low"]), "{} ({}, {}; {})".format(r["source"], r["material"], r["source_type"],
                                                                   r["read"])
    if best is None:
        return None, "no sourced friction coefficient for '{}' in lithocam.materials_mechanics".format(material)
    return best, src


# ---------------------------------------------------------------- geometry helpers

def _hull2(P: np.ndarray) -> np.ndarray:
    """Indices of the convex hull of 2D points, counter-clockwise (monotone chain); collinear points dropped."""
    n = len(P)
    if n < 3:
        return np.arange(n)
    order = np.lexsort((P[:, 1], P[:, 0]))

    def cross(o, a, b):
        return (P[a, 0] - P[o, 0]) * (P[b, 1] - P[o, 1]) - (P[a, 1] - P[o, 1]) * (P[b, 0] - P[o, 0])

    lower: List[int] = []
    for i in order:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], i) <= 1e-12:
            lower.pop()
        lower.append(int(i))
    upper: List[int] = []
    for i in order[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], i) <= 1e-12:
            upper.pop()
        upper.append(int(i))
    return np.array(lower[:-1] + upper[:-1], dtype=np.int64)


def _seg_dist2(c: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    d = b - a
    t = float(np.clip(np.dot(c - a, d) / max(float(np.dot(d, d)), 1e-300), 0.0, 1.0))
    return float(np.linalg.norm(c - (a + t * d)))


def _basis(up: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    a = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(up, a)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(up, e1)


def _rot(axis: np.ndarray, ang: float) -> np.ndarray:
    k = _unit(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)


# ---------------------------------------------------------------- pieces

@dataclass
class Piece:
    """A freed component. Positions in the grid (part) frame, mm, unless the name says world."""
    id: int
    volume_mm3: float
    mass_kg: Optional[float]
    density: Optional[float]                  # kg/m3 used, None = volume only
    density_source: str
    com: np.ndarray
    com_world: np.ndarray
    support: List[str]                         # "table", "anchored", "piece N"
    margin_mm: float                           # signed: > 0 inside the support polygon, < 0 it tips; -inf: falls
    stable: bool                               # margin above one grid cell
    falls: bool                                # nothing below it
    tip_dir: Optional[np.ndarray]              # unit, horizontal (normal to gravity), grid frame
    tip_dir_world: Optional[np.ndarray]
    tip_edge: Optional[Tuple[np.ndarray, np.ndarray]]
    slide: Dict[str, object]                   # checked, slides, slope_deg, friction, reason
    longest_axis: np.ndarray
    length_mm: float                           # extent along the longest axis
    polygon: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)), repr=False)   # hull, (e1, e2) coordinates
    gravity: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -1.0]), repr=False)   # grid frame
    frame: np.ndarray = field(default_factory=lambda: np.eye(4), repr=False)
    cell: float = 0.0
    index: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.int64), repr=False)   # sample indices
    weights: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)
    contacts: Dict[int, np.ndarray] = field(default_factory=dict, repr=False)   # target -> contact points
    label: int = -1
    tip_dir_table_only: Optional[np.ndarray] = field(default=None, repr=False)
    margin_table_only: float = -math.inf

    @property
    def points(self) -> np.ndarray:
        return self._origin + self.index * self.cell

    def state(self) -> str:
        if self.falls:
            return "falls (nothing under it)"
        if self.slide.get("slides"):
            return "slides"
        return "stable" if self.stable else ("tips" if self.margin_mm < 0 else "barely stable")

    def summary(self) -> str:
        m = "{:.1f} kg".format(self.mass_kg) if self.mass_kg is not None else "mass unknown ({})".format(
            self.density_source)
        s = "piece {}: {:.2f} dm3, {}, COM ({:.0f}, {:.0f}, {:.0f}) mm, {}".format(
            self.id, self.volume_mm3 / 1e6, m, *self.com, self.state())
        if not self.falls:
            s += ", margin {:.0f} mm, on {}".format(self.margin_mm, "+".join(self.support))
        if self.tip_dir_world is not None and not self.stable:
            s += ", tips toward ({:+.2f}, {:+.2f}, {:+.2f}) world".format(*self.tip_dir_world)
        if not self.slide.get("checked"):
            s += "; sliding not checked: " + str(self.slide.get("reason"))
        return s


def _stability(pts3: np.ndarray, com: np.ndarray, g: np.ndarray):
    """(margin, tip_dir, tip_edge, hull 2D) of contact points `pts3` under gravity g (grid frame)."""
    up = -g
    e1, e2 = _basis(up)
    P = np.c_[pts3 @ e1, pts3 @ e2]
    c = np.array([com @ e1, com @ e2])
    if len(P) == 0:
        return -math.inf, None, None, P
    # duplicates collapse; keep a map back to 3D
    key, first = np.unique(np.round(P, 6), axis=0, return_index=True)
    P, Q = P[first], pts3[first]
    h = _hull2(P) if len(P) >= 3 else np.arange(len(P))
    H = P[h]
    if len(H) >= 3:
        nrm, d = [], []
        for k in range(len(H)):
            a, b = H[k], H[(k + 1) % len(H)]
            e = b - a
            n = np.array([e[1], -e[0]]) / max(float(np.linalg.norm(e)), 1e-300)   # outward for a CCW hull
            nrm.append(n)
            d.append(float((c - a) @ n))
        d = np.array(d)
        k = int(np.argmax(d))
        if d.max() <= 0:
            margin = -float(d.max())
        else:
            margin = -min(_seg_dist2(c, H[j], H[(j + 1) % len(H)]) for j in range(len(H)))
        n2 = nrm[k]
        edge = (Q[h[k]], Q[h[(k + 1) % len(H)]])
    elif len(H) == 2:                                           # a line support
        a, b = H
        e = (b - a) / max(float(np.linalg.norm(b - a)), 1e-300)
        off = (c - a) - ((c - a) @ e) * e
        margin = -_seg_dist2(c, a, b)
        n2 = off / np.linalg.norm(off) if np.linalg.norm(off) > 1e-9 else np.array([e[1], -e[0]])
        edge = (Q[h[0]], Q[h[1]])
    else:                                                       # a point
        off = c - H[0]
        margin = -float(np.linalg.norm(off))
        n2 = off / np.linalg.norm(off) if np.linalg.norm(off) > 1e-9 else np.array([1.0, 0.0])
        edge = (Q[h[0]], Q[h[0]] + np.cross(up, n2[0] * e1 + n2[1] * e2))
    tip = n2[0] * e1 + n2[1] * e2
    return margin, tip / np.linalg.norm(tip), edge, H


def _contacts(occ: Occupancy, labels: np.ndarray, comp: int, idx: np.ndarray, g: np.ndarray, sup: Support,
              gap: float) -> Dict[int, np.ndarray]:
    """Samples of component `comp` that rest on something within `gap` mm along gravity: target -> points."""
    h = occ.cell
    pts = occ.points(idx)
    shape = np.array(occ.shape)
    pending = np.ones(len(pts), bool)
    target = np.full(len(pts), -99, dtype=np.int64)
    tz = sup.table_z
    for t in np.arange(h, gap + 1e-9, 0.5 * h):
        k = np.nonzero(pending)[0]
        if len(k) == 0:
            break
        q = pts[k] + g * t
        ii = np.round((q - occ.origin) / h).astype(np.int64)
        inb = np.all((ii >= 0) & (ii < shape), axis=1)
        lab = np.full(len(k), -1, dtype=np.int64)
        lab[inb] = labels[ii[inb, 0], ii[inb, 1], ii[inb, 2]]
        own = lab == comp
        other = (lab >= 0) & ~own
        below = q[:, 2] < tz - 0.25 * h
        if sup.table_radius is not None:
            below &= np.hypot(q[:, 0], q[:, 1]) <= sup.table_radius
        pending[k[own]] = False
        hit_o = other & ~own
        target[k[hit_o]] = lab[hit_o]
        pending[k[hit_o]] = False
        hit_t = below & ~own & ~other
        target[k[hit_t]] = TABLE
        pending[k[hit_t]] = False
    out: Dict[int, np.ndarray] = {}
    for tg in np.unique(target[target != -99]):
        out[int(tg)] = pts[target == tg]
    return out


def _slide(contacts: Dict[int, np.ndarray], g: np.ndarray, friction, friction_source: str = "") -> Dict[str, object]:
    pts = np.vstack(list(contacts.values())) if contacts else np.zeros((0, 3))
    out: Dict[str, object] = {"checked": False, "slides": False, "slope_deg": None, "friction": friction,
                              "friction_source": friction_source, "reason": ""}
    if set(contacts) == {TABLE}:
        n = np.array([0.0, 0.0, 1.0])
    elif len(pts) >= 3:
        c = pts - pts.mean(0)
        w, V = np.linalg.eigh(c.T @ c)
        if w[1] < 1e-6 * max(w[2], 1e-12):
            out["reason"] = "the contact samples lie on a line: no contact plane"
            return out
        n = V[:, 0]
    else:
        out["reason"] = "fewer than 3 contact samples"
        return out
    if n @ (-g) < 0:
        n = -n
    slope = math.degrees(math.acos(float(np.clip(n @ (-g), -1.0, 1.0))))
    out["slope_deg"] = slope
    if friction is None:
        out["reason"] = friction_source or "no friction coefficient given"
        return out
    out["checked"] = True
    out["slides"] = bool(math.tan(math.radians(min(slope, 89.999))) > float(friction))
    out["reason"] = "slope {:.1f} deg against atan({:g}) = {:.1f} deg".format(
        slope, float(friction), math.degrees(math.atan(float(friction))))
    return out


def _anchored(occ: Occupancy, labels: np.ndarray, n: int, sup: Support) -> set:
    if n == 0:
        return set()
    solid = labels >= 0
    if sup.clamp is not None:
        lo, hi = (np.asarray(v, dtype=float) for v in sup.clamp)
        i0 = np.maximum(np.floor((lo - occ.origin) / occ.cell).astype(int), 0)
        i1 = np.minimum(np.ceil((hi - occ.origin) / occ.cell).astype(int) + 1, occ.shape)
        sub = labels[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]]
        held = set(int(v) for v in np.unique(sub[sub >= 0]))
        if held:
            return held
    zk = int(round((sup.table_z - occ.origin[2]) / occ.cell))
    band = labels[:, :, max(zk - 1, 0):max(zk + 2, 1)]
    if sup.table_radius is not None:
        xs = occ.origin[0] + occ.cell * np.arange(occ.shape[0])
        ys = occ.origin[1] + occ.cell * np.arange(occ.shape[1])
        inside = np.hypot(xs[:, None], ys[None, :]) <= sup.table_radius
        band = np.where(inside[:, :, None], band, -1)
    cnt = np.bincount(band[band >= 0].ravel(), minlength=n)
    if cnt.max() > 0:
        return {int(np.argmax(cnt))}
    vol = np.bincount(labels[solid].ravel(), minlength=n)
    return {int(np.argmax(vol))}


def _make_piece(pid: int, comp: int, occ: Occupancy, labels: np.ndarray, W: np.ndarray, g: np.ndarray,
                g_world: np.ndarray, sup: Support, dens, dsrc: str, friction, gap: float, anchored: set,
                label_names: Optional[Dict[int, str]] = None) -> Piece:
    idx = np.argwhere(labels == comp)
    w = W[labels == comp]
    pts = occ.points(idx)
    wsum = float(w.sum())
    com = (pts * w[:, None]).sum(0) / max(wsum, 1e-300)
    vol = wsum * occ.cell ** 3
    mass = vol * 1e-9 * dens if dens is not None else None
    cont = _contacts(occ, labels, comp, idx, g, sup, gap)
    names = []
    for tg in sorted(cont):
        names.append("table" if tg == TABLE else ("anchored" if tg in anchored else
                                                  (label_names or {}).get(tg, "fragment")))
    allp = np.vstack(list(cont.values())) if cont else np.zeros((0, 3))
    margin, tip, edge, H = _stability(allp, com, g)
    tab = cont.get(TABLE)
    mt, tipt, _, _ = _stability(tab if tab is not None else np.zeros((0, 3)), com, g)
    c = pts - com
    ev, V = np.linalg.eigh((c * w[:, None]).T @ c)
    ax = V[:, -1]
    proj = c @ ax
    R = occ.frame[:3, :3]
    p = Piece(pid, vol, mass, dens, dsrc, com, _apply(occ.frame, com[None])[0], names, float(margin),
              bool(margin > occ.cell), not cont, tip, (R @ tip) if tip is not None else None, edge,
              _slide(cont, g, *friction_for(friction)), ax, float(proj.max() - proj.min() + occ.cell), H, g, occ.frame.copy(),
              occ.cell, idx, w, cont, comp, tipt, float(mt))
    p._origin = occ.origin.copy()
    return p


def analyse(occupancy_or_stock, support=None, gravity=(0.0, 0.0, -1.0), density=None, friction=None, *,
            frame=None, cell: Optional[float] = None, gap_mm: Optional[float] = None,
            first_id: int = 1, skip: Sequence[int] = ()) -> List[Piece]:
    """Freed pieces of a stock: every component except the anchored body. See the module text. `frame` overrides
    the occupancy's grid-to-world frame; `gap_mm` (default two cells) is how far below a sample the support may lie
    (set it to the kerf width plus a cell after a cut); `skip` lists components not to report."""
    occ = Occupancy.of(occupancy_or_stock, cell, frame)
    sup = Support.of(support)
    labels, n = label(occ.solid)
    if sup.table_z is None:
        zs = np.nonzero(labels.max(axis=(0, 1)) >= 0)[0]
        sup = Support(occ.origin[2] + occ.cell * (zs[0] if len(zs) else 0), sup.table_radius, sup.clamp)
    return _pieces(occ, labels, n, sup, gravity, density, friction, gap_mm, first_id, skip)


def _pieces(occ, labels, n, sup, gravity, density, friction, gap_mm, first_id=1, skip=(), comps=None,
            anchored=None, label_names: Optional[Dict[int, str]] = None):
    g_world = _unit(gravity)
    g = occ.frame[:3, :3].T @ g_world
    g /= np.linalg.norm(g)
    dens, dsrc = density_for(density)
    gap = float(gap_mm) if gap_mm is not None else 2.0 * occ.cell
    if anchored is None:
        anchored = _anchored(occ, labels, n, sup)
    W = occ.weight()
    counts = np.bincount(labels[labels >= 0].ravel(), minlength=n)
    todo = [c for c in (range(n) if comps is None else comps)
            if c not in anchored and c not in skip and counts[c] >= MIN_SAMPLES]   # fewer: slivers where kerfs meet
    names = dict(label_names or {})
    names.update({c: "piece {}".format(first_id + k) for k, c in enumerate(todo)})
    return [_make_piece(first_id + k, c, occ, labels, W, g, g_world, sup, dens, dsrc, friction, gap, anchored, names)
            for k, c in enumerate(todo)]


def as_piece(occupancy_or_stock, density=None, cell: Optional[float] = None) -> Piece:
    """All solid samples of a geometry as one Piece (mass, centre of mass, longest axis), for slicing a waste solid
    that is given on its own (lithocam.wiresim). Its support fields are not meaningful."""
    occ = Occupancy.of(occupancy_or_stock, cell)
    labels = np.where(occ.solid, 0, -1).astype(np.int64)
    dens, dsrc = density_for(density)
    g = np.array([0.0, 0.0, -1.0])
    sup = Support(float(occ.origin[2]))
    return _make_piece(1, 0, occ, labels, occ.weight(), g, g, sup, dens, dsrc, None, 2 * occ.cell, set())


def slices_for_limit(piece: Piece, limit_kg: float, axis=None):
    """(count, planes): the fewest planar slices normal to `axis` (default the piece's longest axis) that leave every
    slice of the piece at or under limit_kg (greedy along the axis, which is optimal in one dimension; the kerf's own
    loss is ignored, so the count is on the safe side). planes: [(point, normal)] in the grid frame. (None, []) when
    the mass is unknown or one grid layer alone weighs more than the limit."""
    if piece.mass_kg is None or limit_kg is None or limit_kg <= 0:
        return None, []
    if piece.mass_kg <= limit_kg:
        return 0, []
    ax = _unit(piece.longest_axis if axis is None else axis)
    pts = piece.points
    s = pts @ ax
    res = 0.5 * piece.cell
    layer = np.round(s / res).astype(np.int64)
    keys, inv = np.unique(layer, return_inverse=True)
    m = np.bincount(inv, weights=piece.weights) * piece.cell ** 3 * 1e-9 * piece.density
    if m.max() > limit_kg:
        return None, []
    cuts, acc = [], 0.0
    for k in range(len(keys)):
        if acc + m[k] > limit_kg:
            cuts.append(0.5 * (keys[k - 1] + keys[k]) * res)
            acc = 0.0
        acc += m[k]
    base = piece.com - (piece.com @ ax) * ax
    return len(cuts), [(base + t * ax, ax.copy()) for t in cuts]


# ---------------------------------------------------------------- robot model (numpy fallback)

def _read_stl(path: str) -> np.ndarray:
    data = Path(path).read_bytes()
    if len(data) >= 84:
        n = int(np.frombuffer(data[80:84], dtype="<u4")[0])
        if 84 + 50 * n == len(data):
            rec = np.frombuffer(data[84:], dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")], count=n)
            return rec["v"].reshape(-1, 3).astype(float)
    txt = data.decode("utf-8", "ignore").split()
    out = [[float(txt[i + 1]), float(txt[i + 2]), float(txt[i + 3])] for i, w in enumerate(txt) if w == "vertex"]
    return np.asarray(out, dtype=float).reshape(-1, 3)


def _capsule_of(P: np.ndarray):
    """Capsule (a, b, r) that contains the points: principal axis, extremes along it, largest radial distance."""
    c = P.mean(0)
    if len(P) < 2:
        return c, c, 0.0
    w, V = np.linalg.eigh((P - c).T @ (P - c))
    u = V[:, -1]
    t = (P - c) @ u
    rad = np.linalg.norm((P - c) - t[:, None] * u, axis=1)
    return c + t.min() * u, c + t.max() * u, float(rad.max())


class RobotModel:
    """Capsules around each link's URDF collision geometry (meshes, boxes, cylinders), moved by the studio's
    forward kinematics; plus the cutting wire as a capsule in the tool0 frame. Lengths in mm in the world (the robot
    base frame); `base` places the robot base in the world (4x4, mm)."""

    def __init__(self, robot, urdf_path, wire=None, base=None):
        self.robot = robot
        self.base = np.eye(4) if base is None else np.asarray(base, dtype=float)
        self.links: Dict[str, List[Tuple[np.ndarray, np.ndarray, float]]] = {}
        from .studio.kinematics import transform
        path = Path(urdf_path)
        root = ET.parse(path).getroot()

        def resolve(fn: str) -> Path:
            if fn.startswith("package://"):
                pkg, _, rest = fn[len("package://"):].partition("/")
                return (path.parent / rest) if (path.parent / rest).exists() else (path.parent.parent / pkg / rest)
            return (path.parent / fn).resolve()

        for link in root.findall("link"):
            caps = []
            for col in link.findall("collision"):
                o = col.find("origin")
                M = transform([float(v) for v in o.get("xyz", "0 0 0").split()],
                              [float(v) for v in o.get("rpy", "0 0 0").split()]) if o is not None else np.eye(4)
                g = col.find("geometry")
                if g is None:
                    continue
                m, b, cy = g.find("mesh"), g.find("box"), g.find("cylinder")
                P = None
                if m is not None and str(m.get("filename", "")).lower().endswith(".stl"):
                    f = resolve(m.get("filename"))
                    if f.exists():
                        sc = np.array([float(s) for s in m.get("scale", "1 1 1").split()])
                        P = _read_stl(str(f)) * sc
                elif b is not None:
                    s = np.array([float(v) for v in b.get("size").split()]) / 2
                    P = np.array([[x, y, z] for x in (-s[0], s[0]) for y in (-s[1], s[1]) for z in (-s[2], s[2])])
                elif cy is not None:
                    r, ln = float(cy.get("radius")), float(cy.get("length"))
                    a = np.linspace(0, 2 * math.pi, 16, endpoint=False)
                    ring = np.c_[r * np.cos(a), r * np.sin(a)]
                    P = np.vstack([np.c_[ring, np.full(16, z)] for z in (-ln / 2, ln / 2)])
                if P is None or len(P) == 0:
                    continue
                P = P @ M[:3, :3].T + M[:3, 3]
                a_, b_, r_ = _capsule_of(P)
                caps.append((a_ * 1000, b_ * 1000, r_ * 1000))
            if caps:
                self.links[link.get("name")] = caps
        self.wire = None
        if wire is not None:                                    # (half, depth, r) or (guide_a, guide_b, r) in mm
            if isinstance(wire[0], (list, tuple, np.ndarray)):
                self.wire = (np.asarray(wire[0], dtype=float), np.asarray(wire[1], dtype=float), float(wire[2]))
            else:
                h, d, r = (float(v) for v in wire)
                self.wire = (np.array([-h, 0.0, d]), np.array([h, 0.0, d]), r)

    def capsules(self, q) -> List[Tuple[str, np.ndarray, np.ndarray, float]]:
        tf = self.robot.link_transforms(q)
        out = []
        for name, caps in self.links.items():
            T = tf.get(name)
            if T is None:
                continue
            T = T.copy()
            T[:3, 3] *= 1000
            T = self.base @ T
            for a, b, r in caps:
                out.append((name, _apply(T, a[None])[0], _apply(T, b[None])[0], r))
        if self.wire is not None and self.robot.tcp_link in tf:
            T = tf[self.robot.tcp_link].copy()
            T[:3, 3] *= 1000
            T = self.base @ T
            a, b, r = self.wire
            out.append(("wire", _apply(T, a[None])[0], _apply(T, b[None])[0], r))
        return out


def _point_capsule(P: np.ndarray, a: np.ndarray, b: np.ndarray, r: float) -> np.ndarray:
    d = b - a
    dd = float(d @ d)
    t = np.clip(((P - a) @ d) / dd, 0.0, 1.0) if dd > 1e-12 else np.zeros(len(P))
    return np.linalg.norm(P - (a + t[:, None] * d), axis=1) - r


def _box_dist(P: np.ndarray, box: dict) -> np.ndarray:
    c = np.asarray(box["center"], dtype=float)
    s = np.asarray(box["size"], dtype=float) / 2
    yaw = float(box.get("yaw", 0.0))
    cs, sn = math.cos(yaw), math.sin(yaw)
    R = np.array([[cs, -sn, 0], [sn, cs, 0], [0, 0, 1.0]])
    q = np.abs((P - c) @ R) - s
    return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)


def clearance(points_grid: np.ndarray, point_r: float, robot: Optional[RobotModel], configs, default_frame,
              obstacles=(), wire_points: Optional[np.ndarray] = None) -> Tuple[float, List[Dict[str, object]]]:
    """(closest clearance mm, contacts) of points (grid frame, each a ball of radius point_r) against the robot at
    each config (q, F) and against obstacle boxes {"name", "center", "size", "yaw"} (world, mm). One contact per
    (body, config) with its clearance <= 0. `wire_points`: the points the wire is checked against (the piece where
    it moved, not where it was cut: the wire sits in that kerf); default all."""
    best = math.inf
    contacts: List[Dict[str, object]] = []
    if len(points_grid) == 0:
        return best, contacts
    frames_done = {}
    for ci, cf in enumerate(configs):
        q, F = (cf if isinstance(cf, (tuple, list)) and len(cf) == 2 else (cf, None))
        F = default_frame if F is None else np.asarray(F, dtype=float)
        key = F.tobytes()
        if key not in frames_done:
            frames_done[key] = (_apply(F, points_grid),
                                None if wire_points is None else _apply(F, np.asarray(wire_points).reshape(-1, 3)))
        P, Pw = frames_done[key]
        if robot is not None:
            for name, a, b, r in robot.capsules(q):
                Q = Pw if (name == "wire" and Pw is not None) else P
                if len(Q) == 0:
                    continue
                d = float(_point_capsule(Q, a, b, r).min()) - point_r
                best = min(best, d)
                if d <= 0:
                    contacts.append({"what": name, "config": ci, "clearance_mm": d})
    if obstacles:
        P = frames_done.get(np.asarray(default_frame, float).tobytes(), (None,))[0]
        if P is None:
            P = _apply(np.asarray(default_frame, float), points_grid)
        for ob in obstacles:
            d = float(_box_dist(P, ob).min()) - point_r
            best = min(best, d)
            if d <= 0:
                contacts.append({"what": str(ob.get("name", "obstacle")), "config": -1, "clearance_mm": d})
    return best, contacts


# ---------------------------------------------------------------- fall zone

@dataclass
class FallZone:
    mode: str                               # stays, tips, slides, falls
    turned_deg: float
    drop_mm: float
    lands_on: str                           # table, anchored, piece, floor, nothing
    swept: np.ndarray = field(repr=False)   # swept sample points, grid frame, mm
    point_r: float = 0.0
    rest: np.ndarray = field(default_factory=lambda: np.eye(4), repr=False)   # rest pose (grid frame)
    rest_points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)), repr=False)
    moved: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)), repr=False)   # swept minus the cut pose
    min_clearance_mm: float = math.inf
    contacts: List[Dict[str, object]] = field(default_factory=list)
    messages: List[str] = field(default_factory=list)

    def summary(self) -> str:
        s = "{}".format(self.mode)
        if self.mode == "tips":
            s += " {:.0f} deg".format(self.turned_deg)
        if self.drop_mm > 0:
            s += ", drops {:.0f} mm".format(self.drop_mm)
        if self.mode != "stays":
            s += ", lands on {}".format(self.lands_on)
        if self.contacts:
            whats = sorted({str(c["what"]) for c in self.contacts})
            s += "; CONTACT with {} (closest {:.0f} mm)".format(", ".join(whats), self.min_clearance_mm)
        elif math.isfinite(self.min_clearance_mm):
            s += "; clearance {:.0f} mm".format(self.min_clearance_mm)
        return s


def _surface(piece: Piece, max_points: int) -> np.ndarray:
    """Surface samples of the piece (a 6-neighbour outside it), at most max_points (a fixed random subset)."""
    idx = piece.index
    if len(idx):
        lo = idx.min(0) - 1
        G = np.zeros(tuple(idx.max(0) - lo + 2), bool)
        k = idx - lo
        G[k[:, 0], k[:, 1], k[:, 2]] = True
        nb = np.zeros(len(idx), bool)
        for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            nb |= ~G[k[:, 0] + d[0], k[:, 1] + d[1], k[:, 2] + d[2]]
        idx = idx[nb]
    P = piece._origin + idx * piece.cell
    if len(P) > max_points:
        P = P[np.random.default_rng(0).choice(len(P), max_points, replace=False)]
    return P


def fall_zone(piece: Piece, robot: Optional[RobotModel] = None, configs=(), table=None, floor_z=None,
              obstacles=(), backend=None, occupancy: Optional[Occupancy] = None, labels=None,
              step_deg: float = 5.0, max_points: int = 6000, names: Optional[Dict[int, str]] = None,
              anchored=()) -> FallZone:
    """Where the piece goes and what it meets. See the module text. `table`: Support (or None: the table under the
    stock, unbounded); `floor_z`: the floor in the world (mm; None = no floor); `occupancy` and `labels` (from the
    analysis) let the sweep stop on other components; `backend`: a studio planner backend with a Tesseract cell
    (.cell), checked as well (contacts without a clearance number)."""
    sup = Support.of(table)
    g = piece.gravity
    h = piece.cell
    P0 = _surface(piece, max_points)
    msgs: List[str] = []
    if sup.table_z is None:
        sup = Support(float(piece.points[:, 2].min()) - h, sup.table_radius, sup.clamp)
    occ_lab = labels
    Fw = piece.frame

    def _landed(what) -> str:
        if what == TABLE:
            return "table"
        if what == FLOOR:
            return "floor"
        return "the anchored part" if what in anchored else (names or {}).get(what, "a fragment")

    def hit(P: np.ndarray, away_from=None):
        """What the points touch: (label or TABLE/FLOOR, any) ignoring points near `away_from` (pivot axis)."""
        mask = np.ones(len(P), bool)
        if away_from is not None:
            A, u = away_from
            r = (P - A) - ((P - A) @ u)[:, None] * u
            mask = np.linalg.norm(r, axis=1) > 1.5 * h
        Q = P[mask]
        if len(Q) == 0:
            return None
        if occupancy is not None and occ_lab is not None:
            ii = np.round((Q - occupancy.origin) / occupancy.cell).astype(np.int64)
            inb = np.all((ii >= 0) & (ii < np.array(occupancy.shape)), axis=1)
            lab = np.full(len(Q), -1, dtype=np.int64)
            lab[inb] = occ_lab[ii[inb, 0], ii[inb, 1], ii[inb, 2]]
            other = (lab >= 0) & (lab != piece.label)
            if other.any():
                return int(np.bincount(lab[other]).argmax())
        on_table = np.ones(len(Q), bool) if sup.table_radius is None else \
            np.hypot(Q[:, 0], Q[:, 1]) <= sup.table_radius
        if np.any((Q[:, 2] < sup.table_z - 0.5 * h) & on_table):
            return TABLE
        if floor_z is not None and np.any(_apply(Fw, Q)[:, 2] < floor_z):
            return FLOOR
        return None

    swept = [P0]
    P = P0
    R_tot, t_tot = np.eye(3), np.zeros(3)
    mode, turned, drop, lands = "stays", 0.0, 0.0, "in place"
    if piece.falls or piece.slide.get("slides") or (not piece.stable and piece.tip_edge is not None):
        lands = "nothing"
    if piece.falls or piece.slide.get("slides"):
        mode = "falls" if piece.falls else "slides"
        P = P0.copy()
        if mode == "slides":                                  # down the slope by the piece length, then drop
            pts = np.vstack(list(piece.contacts.values()))
            c = pts - pts.mean(0)
            n = np.linalg.eigh(c.T @ c)[1][:, 0]
            n = n if n @ (-g) > 0 else -n
            down = g - (g @ n) * n
            if np.linalg.norm(down) > 1e-9:
                down /= np.linalg.norm(down)
                for _ in range(int(math.ceil(piece.length_mm / h))):
                    P = P + down * h
                    t_tot = t_tot + down * h
                    swept.append(P)
        lim = 4 * max(piece.length_mm, 100.0) + (abs(float(Fw[2, 3]) - float(floor_z)) if floor_z is not None else 0)
        while drop < lim:
            Pn = P + g * h
            what = hit(Pn)
            if what is not None:
                lands = _landed(what)
                break
            P = Pn
            drop += h
            t_tot = t_tot + g * h
            swept.append(P)
        if lands == "nothing":
            msgs.append("no table or floor below within {:.0f} mm".format(lim))
    elif not piece.stable and piece.tip_edge is not None:
        mode = "tips"
        A, B = (np.asarray(v, dtype=float) for v in piece.tip_edge)
        u = B - A
        u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-9 else np.cross(-g, piece.tip_dir)
        v = np.cross(u, piece.com - A)
        sgn = 1.0 if v @ g >= 0 else -1.0
        if abs(v @ g) < 1e-9:                                 # COM straight above the edge: tip toward tip_dir
            sgn = 1.0 if v @ piece.tip_dir >= 0 else -1.0
        step = math.radians(step_deg)
        P = P0
        for k in range(1, int(math.ceil(180.0 / step_deg)) + 1):
            Rk = _rot(u, sgn * step * k)
            Pn = (P0 - A) @ Rk.T + A
            what = hit(Pn, (A, u))
            if what is not None:
                lands = _landed(what)
                break
            P = Pn
            turned = step_deg * k
            R_tot = Rk
            swept.append(P)
        t_tot = A - R_tot @ A
        if lands == "nothing":                                # turned over without meeting anything: drop
            lim = 4 * max(piece.length_mm, 100.0)
            while drop < lim:
                Pn = P + g * h
                what = hit(Pn)
                if what is not None:
                    lands = _landed(what)
                    break
                P = Pn
                drop += h
                t_tot = t_tot + g * h
                swept.append(P)
    S = np.vstack(swept)
    vox = h
    keys = np.unique(np.round(S / vox).astype(np.int64), axis=0)
    while len(keys) > 60000:
        vox *= 1.5
        keys = np.unique(np.round(S / vox).astype(np.int64), axis=0)
    k0 = {tuple(v) for v in np.unique(np.round(P0 / vox).astype(np.int64), axis=0).tolist()}
    moved = np.array([v not in k0 for v in map(tuple, keys.tolist())], dtype=bool)
    S = keys * vox
    pr = 0.5 * math.sqrt(3) * max(vox, h)
    rest = np.eye(4)
    rest[:3, :3], rest[:3, 3] = R_tot, t_tot
    z = FallZone(mode, turned, drop, lands, S, pr, rest, P, S[moved], messages=msgs)
    if robot is not None or obstacles:
        z.min_clearance_mm, z.contacts = clearance(S, pr, robot, configs, Fw, obstacles, z.moved)
    if backend is not None and getattr(backend, "cell", None) is not None and configs:
        try:
            z.contacts += _tesseract_contacts(backend, piece, rest, configs)
        except Exception as e:  # noqa: BLE001 - the numpy check stands; say why Tesseract did not run
            z.messages.append("Tesseract fall-zone check not run: {}".format(e))
    return z


def piece_mesh(piece: Piece, T: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Surface mesh (V mm, F) of the piece (surface nets on its samples), moved by T (grid frame 4x4)."""
    lo = piece.index.min(0) - 2
    hi = piece.index.max(0) + 3
    sdf = np.full(tuple(hi - lo), piece.cell, dtype=np.float32)
    k = piece.index - lo
    sdf[k[:, 0], k[:, 1], k[:, 2]] = -0.5 * piece.cell
    V, F = SdfStock(sdf, piece._origin + lo * piece.cell, piece.cell).mesh()
    if T is not None:
        V = _apply(np.asarray(T, float), V)
    return V, F


def _tesseract_contacts(backend, piece: Piece, rest: np.ndarray, configs) -> List[Dict[str, object]]:
    """The piece at rest (and where it was cut) as a temporary mesh obstacle in the backend's Tesseract cell; one
    in_collision per config. Contacts carry no clearance number."""
    import tempfile
    from tesseract_robotics.tesseract_environment import RemoveLinkCommand
    cell = backend.cell
    out = []
    for tag, T in (("cut", np.eye(4)), ("rest", rest)):
        V, F = piece_mesh(piece, T)
        V = _apply(piece.frame, V)
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "piece.stl")
            _write_stl(path, V, F)
            name = "offcut_piece_{}_{}".format(piece.id, tag)
            cell.add_mesh_obstacle(name, path, 1e-3)
            links = {str(x) for x in cell.env.getLinkNames()}
            for other in ("part", "turntable", "turntable_e1_link"):   # it lies on them: only the robot counts
                if other in links:
                    cell.allow_collision(name, other, "freed piece on the stock or table")
            try:
                for ci, cf in enumerate(configs):
                    q = cf[0] if isinstance(cf, (tuple, list)) and len(cf) == 2 else cf
                    if cell.in_collision(q):
                        out.append({"what": "robot (Tesseract, piece {})".format(tag), "config": ci,
                                    "clearance_mm": 0.0})
            finally:
                cell.env.applyCommand(RemoveLinkCommand(name))
                if name in cell.obstacles:
                    cell.obstacles.remove(name)
                cell._mgr = None
    return out


def _write_stl(path: str, V: np.ndarray, F: np.ndarray):
    T = V[F]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(ln > 0, n / np.where(ln > 0, ln, 1), 0)
    rec = np.zeros(len(F), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, T
    with open(path, "wb") as f:
        f.write(b"lithocam offcut".ljust(80, b" "))
        f.write(np.uint32(len(F)).tobytes())
        f.write(rec.tobytes())


# ---------------------------------------------------------------- a sequence of wire cuts

@dataclass
class CutReport:
    pieces: List[Piece]                       # freed by this cut
    zones: Dict[int, FallZone]                # piece id -> fall zone (without robot configs)
    closes_kerf: Dict[int, bool]              # piece id -> its weight closes the kerf (wedges)
    kerf_normal: Dict[int, np.ndarray]        # piece id -> cut normal pointing into the piece (grid frame)
    messages: List[str] = field(default_factory=list)


class CutSequence:
    """Wire cuts applied one by one to a stock. A cut is a ruled face: rulings (p0, p1, normal) in mm in the grid
    frame, the wire centre on p + normal * wire radius. The wire is taken to come from outside the stock along the
    sweep (the first and last rulings are extended outward to the stock bounds) and to run through the whole stock
    along each ruling (a straight wire). After each cut the components are labelled; pieces that were part of the
    anchored body are new. Stable new pieces stay in the stock model; pieces that tip, slide or fall leave it and
    stay in the scene at their rest pose (turning with the table) until `remove`."""

    def __init__(self, stock, support=None, gravity=(0.0, 0.0, -1.0), density=None, friction=None,
                 wire_radius: float = 3.5, cell: Optional[float] = None, frame=None):
        self.occ = Occupancy.of(stock, cell, frame).copy()
        self.sup = Support.of(support)
        if self.sup.table_z is None:
            labels, _ = label(self.occ.solid)
            zs = np.nonzero(labels.max(axis=(0, 1)) >= 0)[0]
            self.sup = Support(self.occ.origin[2] + self.occ.cell * (zs[0] if len(zs) else 0),
                               self.sup.table_radius, self.sup.clamp)
        self.gravity = _unit(gravity)
        self.density = density
        self.density_value, self.density_source = density_for(density)
        self.friction = friction
        self.wire_r = float(wire_radius)
        self.kerf_r = max(self.wire_r, 0.6 * self.occ.cell)
        self.gap = 2 * self.kerf_r + 2.5 * self.occ.cell     # across the kerf to the first solid sample beyond it
        self.next_id = 1
        self.present: Dict[int, Tuple[Piece, FallZone]] = {}   # id -> (piece, zone): in the scene
        self.owner = np.where(self.occ.solid, 0, -1).astype(np.int64)   # 0 = anchored body, k = piece k

    def set_frame(self, F: np.ndarray):
        self.occ.frame = np.asarray(F, dtype=float)

    def kerf(self, rulings, ordered: bool = False):
        """Cut the kerf of one ruled face into the stock model. Returns the removed volume (mm3)."""
        L = [(np.asarray(a, float) + np.asarray(n, float) * self.wire_r,
              np.asarray(b, float) + np.asarray(n, float) * self.wire_r) for a, b, n in rulings]
        if len(L) < 1:
            return 0.0
        if not ordered and len(L) > 2:
            mids = np.array([(a + b) / 2 for a, b in L])
            c = mids - mids.mean(0)
            sweep = np.linalg.svd(c, full_matrices=False)[2][0]
            L = [L[i] for i in np.argsort(c @ sweep)]
        lo, hi = self.occ.origin, self.occ.origin + self.occ.cell * (np.array(self.occ.shape) - 1)
        D = float(np.linalg.norm(hi - lo)) + 4 * self.occ.cell
        lines = []
        for a, b in L:
            u = _unit(b - a)
            m = (a + b) / 2
            lines.append((m - u * D, m + u * D, m, u))
        if len(lines) >= 2:                                   # the wire comes from and leaves to outside the stock
            ends = []
            for first, second in ((lines[0], lines[1]), (lines[-1], lines[-2])):
                t = first[2] - second[2]
                if np.linalg.norm(t) > 1e-9:
                    m = first[2] + _unit(t) * D
                    ends.append([(m - first[3] * D, m + first[3] * D, m, first[3])])
                else:
                    ends.append([])
            lines = ends[0] + lines + ends[1]
        removed = 0.0
        st = self.occ.stock
        if len(lines) == 1:
            a, b, _, _ = lines[0]
            return st.cut_wire(a, b, a, b, self.kerf_r)
        for (a0, b0, _, _), (a1, b1, _, _) in zip(lines, lines[1:]):
            removed += st.cut_wire(a0, b0, a1, b1, self.kerf_r)
        return removed

    def cut(self, rulings, ordered: bool = False, analyse_fall: bool = True) -> CutReport:
        """One wire cut: the kerf, then the pieces it frees with their stability and fall zone (no robot)."""
        self.kerf(rulings, ordered)
        solid = self.occ.solid
        self.owner[~solid] = -1
        labels, n = label(solid)
        own = self.owner
        new_comps, keep = [], {}
        body_comps = []
        for comp in range(n):
            o = own[labels == comp]
            vals, cnt = np.unique(o[o >= 0], return_counts=True)
            major = int(vals[np.argmax(cnt)]) if len(vals) else 0
            if major == 0:
                body_comps.append(comp)
            else:
                keep.setdefault(major, []).append(comp)
        held = _anchored(self.occ, np.where(np.isin(labels, body_comps), labels, -1), n, self.sup)
        new_comps = [c for c in body_comps if c not in held]
        for pid, comps in keep.items():                      # a present piece cut in two: report the parts
            if len(comps) > 1:
                new_comps += comps[1:]
        names = {comps[0]: "piece {}".format(pid) for pid, comps in keep.items()}
        pieces = _pieces(self.occ, labels, n, self.sup, self.gravity, self.density, self.friction, self.gap,
                         self.next_id, comps=new_comps, anchored=held, label_names=names)
        names.update({p.label: "piece {}".format(p.id) for p in pieces})
        rep = CutReport(pieces, {}, {}, {})
        mids = [(np.asarray(a, float) + np.asarray(b, float)) / 2 + np.asarray(nn, float) * self.wire_r
                for a, b, nn in rulings]
        norms = [_unit(nn) for _, _, nn in rulings]
        for p in pieces:
            k = int(np.argmin([np.linalg.norm(p.com - m) for m in mids])) if mids else 0
            nrm = norms[k] if norms else np.array([0.0, 0.0, 1.0])
            if (p.com - mids[k]) @ nrm < 0:
                nrm = -nrm
            rep.kerf_normal[p.id] = nrm
            # the kerf closes when the piece's weight bears on the body across it: it rests on the anchored body
            # (found across the kerf gap along gravity), or it would tip toward the cut without that support
            rests_on_body = bool(set(p.contacts) & set(held))
            leans = p.margin_table_only < self.occ.cell and p.tip_dir_table_only is not None and \
                float(p.tip_dir_table_only @ nrm) < -0.3
            rep.closes_kerf[p.id] = bool(rests_on_body or leans)
            if analyse_fall:
                rep.zones[p.id] = fall_zone(p, table=self.sup, occupancy=self.occ, labels=labels, names=names,
                                            anchored=held)
            self.owner[labels == p.label] = p.id
            self.next_id = max(self.next_id, p.id + 1)
        for p in pieces:
            z = rep.zones.get(p.id)
            self.present[p.id] = (p, z)
            if z is not None and z.mode != "stays":           # it has left its place in the stock
                self._clear(p.id)
        return rep

    def _clear(self, pid: int):
        m = self.owner == pid
        self.occ.stock.sdf[m] = self.occ.cell * self.occ.stock.band
        self.owner[m] = -1

    def remove(self, ids=None):
        """The operator removes these pieces (default: all present)."""
        for pid in list(self.present if ids is None else ids):
            self._clear(pid)
            self.present.pop(pid, None)

    def copy(self) -> "CutSequence":
        """An independent copy (a dry run of a cut)."""
        import copy as _copy
        c = _copy.copy(self)
        c.occ = self.occ.copy()
        c.owner = self.owner.copy()
        c.present = dict(self.present)
        return c

    def rest_points(self) -> List[Tuple[int, np.ndarray, float]]:
        """(piece id, rest points grid frame, point radius) of every piece in the scene."""
        out = []
        for pid, (p, z) in self.present.items():
            if z is None:
                out.append((pid, _surface(p, 4000), 0.5 * math.sqrt(3) * p.cell))
            else:
                out.append((pid, z.rest_points, z.point_r))
        return out


def frame_mm(work_m: np.ndarray, yaw: float = 0.0) -> np.ndarray:
    """Grid (part, mm) to world (mm) frame of a part on a turntable at `yaw` (rad) in a work frame given in metres."""
    W = np.asarray(work_m, dtype=float).copy()
    W[:3, 3] *= 1000.0
    c, s = math.cos(yaw), math.sin(yaw)
    Rz = np.eye(4)
    Rz[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return W @ Rz


# ---------------------------------------------------------------- slicing a heavy piece before it frees

def slice_faces(seq: CutSequence, rulings, ordered: bool, limit_kg: float, first_index: int = 1000,
                spacing: Optional[float] = None, overhang: float = 15.0):
    """Plunge cuts that slice every piece the cut `rulings` would free into parts of at most limit_kg, made BEFORE
    that cut (a dry run on a copy of `seq` finds the pieces). Each slice is a plane that contains the wire direction
    of the separating cut (the only planes a bow wire reaches from the same side without crossing the part) and is
    normal to the piece's longest axis within those planes. The wire comes in from the far side of the piece,
    stops when it reaches the separating kerf and backs out along its own kerf (one ordered face: down, then up).

    The slicing direction is chosen by dry runs: the piece's longest axis within the planes the wire can reach, the
    direction normal to it, and the two diagonals; the first that leaves every part under the limit with the fewest
    slices wins (an arch over the part is sliced across, not along its legs).

    Returns (faces, report): faces as ruled-face dicts {"index", "label": "wire", "ordered": True, "rulings"} in
    the grid frame (mm), to cut before the separating face; report lines. Pieces of unknown mass are not sliced."""
    dry = seq.copy()
    rep = dry.cut(rulings, ordered, analyse_fall=False)
    lines = []
    faces = []
    h = seq.occ.cell
    spacing = float(spacing or 2 * h)
    R = [(np.asarray(a, float), np.asarray(b, float), _unit(n)) for a, b, n in rulings]
    w = _unit(np.mean([_unit(b - a) * (1 if (b - a) @ (R[0][1] - R[0][0]) >= 0 else -1) for a, b, _ in R], axis=0))
    centres = [(a + b) / 2 + n * seq.wire_r for a, b, n in R]
    sep_lines = _dense_lines(R, centres, ordered, 0.5 * h)

    def plan(p, ax):
        n_sl, planes = slices_for_limit(p, limit_kg, ax)
        if not n_sl:
            return None
        k = int(np.argmin([np.linalg.norm(p.com - c) for c in centres]))
        n_sep = R[k][2] if (p.com - centres[k]) @ R[k][2] >= 0 else -R[k][2]
        d0 = np.cross(w, ax)
        d0 = _unit(d0) if d0 @ n_sep < 0 else -_unit(d0)             # plunge toward the separating kerf
        pts = p.points
        reach = float(np.max(np.abs((pts - p.com) @ w))) + overhang
        LC, LU = sep_lines
        out = []
        for pt, _ in planes:
            for d in (d0, -d0):                                      # the far side first, else the other side
                c = pt - ((pt - p.com) @ d) * d
                s0 = -float(np.max((pts - c) @ (-d))) - overhang     # outside the piece
                s_end = None
                for s in np.arange(s0, s0 + 4 * p.length_mm + 4 * overhang, 0.5 * h):
                    v = c + s * d - LC
                    dist = float(np.min(np.linalg.norm(v - (v * LU).sum(1)[:, None] * LU, axis=1)))
                    if dist <= 0.5 * max(seq.kerf_r, 0.5 * h):      # on the line the separating wire will sweep
                        s_end = s
                        break
                if s_end is not None:
                    break
            if s_end is None:
                return None
            ss = list(np.arange(s0, s_end, spacing)) + [s_end]
            rs = []
            for s in ss + ss[::-1][1:]:                              # in, then back out along the same kerf
                x = c + s * d - ax * seq.wire_r                      # the wire centre sits on the slice plane
                rs.append({"p0": (x - w * reach).tolist(), "p1": (x + w * reach).tolist(), "normal": ax.tolist()})
            out.append({"index": 0, "label": "wire", "ordered": True, "rulings": rs})
        return out

    def trial(p, fs):
        """Heaviest part of piece p after these slices and the separating cut (a dry run)."""
        t = seq.copy()
        for f in fs:
            t.kerf(rulings_of(f), True)
        mask = np.zeros(seq.occ.shape, bool)
        mask[p.index[:, 0], p.index[:, 1], p.index[:, 2]] = True
        parts = t.cut(rulings, ordered, analyse_fall=False).pieces
        ms = [q.mass_kg for q in parts if mask[q.index[:, 0], q.index[:, 1], q.index[:, 2]].any()]
        return max(ms) if ms else 0.0

    for p in rep.pieces:
        if p.mass_kg is None or p.mass_kg <= limit_kg:
            continue
        a1 = p.longest_axis - (p.longest_axis @ w) * w
        if np.linalg.norm(a1) < 1e-6:
            a1 = np.cross(w, [1.0, 0.0, 0.0]) if abs(w[0]) < 0.9 else np.cross(w, [0.0, 1.0, 0.0])
        a1 = _unit(a1)
        a2 = _unit(np.cross(w, a1))
        best = None
        for ax in (a1, a2, _unit(a1 + a2), _unit(a1 - a2)):
            fs = plan(p, ax)
            if not fs:
                continue
            heavy = trial(p, fs)
            score = (heavy > limit_kg + 1e-9, len(fs), heavy)
            if best is None or score < best[0]:
                best = (score, fs, ax, heavy)
            if not score[0] and ax is a1:
                break
        if best is None:
            lines.append("the {:.1f} kg piece at ({:.0f}, {:.0f}, {:.0f}) mm: no planar slicing the wire can reach "
                         "brings it under {:g} kg".format(p.mass_kg, *p.com, limit_kg))
            continue
        (over, n_sl, heavy), fs, ax, _ = best
        for f in fs:
            f["index"] = first_index + len(faces)
            faces.append(f)
        lines.append("the {:.1f} kg piece at ({:.0f}, {:.0f}, {:.0f}) mm (limit {:g} kg): {} slice{} normal to {} "
                     "before the separating cut; heaviest part {:.1f} kg{}".format(
                         p.mass_kg, *p.com, limit_kg, n_sl, "" if n_sl == 1 else "s", _fmt_dir(ax), heavy,
                         " (STILL OVER)" if over else ""))
    return faces, lines


def _dense_lines(R, centres, ordered: bool, step: float):
    """(points, unit directions) of wire lines interpolated between consecutive rulings every `step` mm: the swept
    wire surface of one cut, for distance queries."""
    C = np.asarray(centres, dtype=float)
    U = np.array([_unit(b - a) for a, b, _ in R])
    U = U * np.where((U @ U[0]) < 0, -1.0, 1.0)[:, None]
    if not ordered and len(C) > 2:
        cc = C - C.mean(0)
        o = np.argsort(cc @ np.linalg.svd(cc, full_matrices=False)[2][0])
        C, U = C[o], U[o]
    pts, dirs = [C[:1]], [U[:1]]
    for k in range(1, len(C)):
        n = max(int(math.ceil(float(np.linalg.norm(C[k] - C[k - 1])) / step)), 1)
        t = (np.arange(1, n + 1) / n)[:, None]
        pts.append(C[k - 1] + t * (C[k] - C[k - 1]))
        u = U[k - 1] + t * (U[k] - U[k - 1])
        dirs.append(u / np.linalg.norm(u, axis=1, keepdims=True))
    return np.vstack(pts), np.vstack(dirs)


def rulings_of(face) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """[(p0, p1, normal)] of a ruled face given as a dict or as an object with .rulings (lithocam.wirepath)."""
    rs = face["rulings"] if isinstance(face, dict) else face.rulings
    out = []
    for r in rs:
        g = (lambda k: r[k]) if isinstance(r, dict) else (lambda k: getattr(r, k))
        out.append((np.asarray(g("p0"), float), np.asarray(g("p1"), float), np.asarray(g("normal"), float)))
    return out


# ---------------------------------------------------------------- operator stops of a wire program step

SECURE_MODES = ("auto", "always", "never")
SECURE_AT = 0.9            # the securing stop comes before the last 10% of the cut that frees the piece


@dataclass
class FacePlan:
    """Stops and findings for one wire face: `stops` maps a sample index k of the face to operator messages posted
    before the move to sample k; `after` are posted after the face; `errors` refuse posting."""
    stops: Dict[int, List[str]] = field(default_factory=dict)
    after: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    messages: List[str] = field(default_factory=list)
    pieces: List[Dict[str, object]] = field(default_factory=list)
    remove: List[int] = field(default_factory=list)


def _fmt_dir(v) -> str:
    v = np.asarray(v, dtype=float)
    names = [("+x", "-x"), ("+y", "-y"), ("+z", "-z")]
    k = int(np.argmax(np.abs(v)))
    return "{} ({:+.2f}, {:+.2f}, {:+.2f})".format(names[k][0 if v[k] >= 0 else 1], *v)


class WireGuard:
    """Freed-piece checks and operator stops for the wire faces of a program (lithocam.studio.program uses it).

    params: secure_pieces (auto | always | never), wedge_at (% of the cut length, 0 = off), piece_mass_limit_kg
    (0 or None = no limit; lithocam has no sourced default), remove_pieces (a stop after the cut). In auto mode a
    face that frees a piece gets: at wedge_at a stop to insert wedges when the piece's weight closes the kerf; before
    the last 10% a stop to secure the piece when it tips, slides, falls, or its fall zone meets the robot, the wire,
    an obstacle or leaves the table; after the cut a stop to remove it. `frame_of(yaw)` gives the grid-to-world frame
    (mm) at a table angle (radians)."""

    def __init__(self, seq: CutSequence, frame_of, robot: Optional[RobotModel] = None, params=None, backend=None,
                 obstacles=(), floor_z=None):
        p = dict(params or {})
        self.seq = seq
        self.frame_of = frame_of
        self.robot = robot
        self.backend = backend
        self.obstacles = list(obstacles)
        self.floor_z = floor_z
        self.secure = str(p.get("secure_pieces", "auto") or "auto")
        if self.secure not in SECURE_MODES:
            raise ValueError("secure_pieces must be one of {} (got {!r})".format(", ".join(SECURE_MODES), self.secure))
        self.wedge_at = float(p.get("wedge_at", 70.0) if p.get("wedge_at") is not None else 70.0)
        self.limit = float(p.get("piece_mass_limit_kg") or 0.0) or None
        self.remove = bool(p.get("remove_pieces", True))

    @staticmethod
    def _at(cum: np.ndarray, frac: float) -> Optional[int]:
        total = float(cum[-1]) if len(cum) else 0.0
        if total <= 0:
            return None
        k = int(np.searchsorted(cum, frac * total, side="left"))
        return min(max(k, 1), len(cum) - 1)

    def face(self, step_no: int, face_index: int, rulings, ordered: bool, wire_mid_part: np.ndarray, cut_flags,
             configs) -> FacePlan:
        """step_no: 1-based program step; rulings [(p0, p1, normal)] mm in the part frame; wire_mid_part (n, 3): the
        wire centre at each face sample in the part frame (NaN where unknown); cut_flags (n,): the move into sample k
        cuts; configs [(q, yaw)] per sample."""
        plan = FacePlan()
        tag = "step {}: wire face {}".format(step_no, face_index)
        M = np.asarray(wire_mid_part, dtype=float)
        seg = np.zeros(len(M))
        if len(M) > 1:
            d = np.linalg.norm(np.diff(M, axis=0), axis=1)
            d = np.where(np.isfinite(d) & np.asarray(cut_flags, bool)[1:], d, 0.0)
            seg[1:] = d
        cum = np.cumsum(seg)
        frames = [(q, self.frame_of(y)) for q, y in configs]
        # pieces already in the scene: check this face's motion against them (they turn with the table)
        for pid, P, pr in self.seq.rest_points():
            best, hits = clearance(P, pr, self.robot, frames, self.seq.occ.frame, self.obstacles)
            if hits:
                plan.messages.append("WARNING: {}: the robot or the wire meets piece {} left in the scene ({}); "
                                     "remove it first (remove_pieces)".format(tag, pid, ", ".join(
                                         sorted({str(h["what"]) for h in hits}))))
        y0 = configs[-1][1] if configs else 0.0
        self.seq.set_frame(self.frame_of(y0))
        rep = self.seq.cut(rulings, ordered)
        if not rep.pieces:
            return plan
        k_sec, k_wedge = self._at(cum, SECURE_AT), self._at(cum, self.wedge_at / 100.0) if self.wedge_at > 0 else None
        tail = [f for f, k in zip(frames, range(len(frames))) if k_sec is None or k >= k_sec - 1]
        if len(tail) > 24:
            tail = [tail[int(round(t))] for t in np.linspace(0, len(tail) - 1, 24)]
        for p in rep.pieces:
            z = rep.zones[p.id]
            if self.robot is not None or self.obstacles:
                z.min_clearance_mm, z.contacts = clearance(z.swept, z.point_r, self.robot, tail, p.frame,
                                                           self.obstacles, z.moved)
            if self.backend is not None and getattr(self.backend, "cell", None) is not None and tail:
                try:
                    z.contacts += _tesseract_contacts(self.backend, p, z.rest, tail)
                except Exception as e:  # noqa: BLE001
                    plan.messages.append("{}: Tesseract fall-zone check not run: {}".format(tag, e))
            closes = rep.closes_kerf.get(p.id, False)
            off_table = z.lands_on in ("nothing", "floor")
            unsafe = p.falls or not p.stable or bool(p.slide.get("slides")) or bool(z.contacts) or off_table
            mass = "{:.1f} kg".format(p.mass_kg) if p.mass_kg is not None else "mass unknown"
            plan.messages.append("{} frees {}; {}".format(tag, p.summary(), z.summary()))
            if p.mass_kg is None:
                plan.messages.append("{}: piece {}: {}".format(tag, p.id, p.density_source))
            for c in z.contacts:
                plan.messages.append("WARNING: {}: piece {} fall zone meets {} at sample {} of the cut end (clearance "
                                     "{:.0f} mm)".format(tag, p.id, c["what"], c["config"], c["clearance_mm"]))
            if off_table:
                plan.messages.append("WARNING: {}: piece {} leaves the table ({}); the floor is not in the cell model"
                                     .format(tag, p.id, z.lands_on))
            if self.limit is not None:
                if p.mass_kg is None:
                    plan.errors.append("{} frees piece {} of unknown mass ({}); piece_mass_limit_kg {:g} cannot be "
                                       "checked".format(tag, p.id, p.density_source, self.limit))
                elif p.mass_kg > self.limit:
                    n, _ = slices_for_limit(p, self.limit)
                    hint = ("{} extra planar slice{} across its longest axis ({:.0f} mm along {}) bring each slice "
                            "under {:g} kg".format(n, "" if n == 1 else "s", p.length_mm,
                                                   _fmt_dir(p.longest_axis), self.limit) if n is not None else
                            "one grid layer alone is heavier than the limit: no planar slicing at this grid helps")
                    plan.errors.append("{} frees piece {} of {:.1f} kg, above piece_mass_limit_kg {:g}: {}".format(
                        tag, p.id, p.mass_kg, self.limit, hint))
            where = "COM ({:.0f}, {:.0f}, {:.0f}) mm".format(*p.com)
            how = ("falls (nothing under it)" if p.falls else "slides" if p.slide.get("slides") else
                   "tips toward {}".format(_fmt_dir(p.tip_dir_world)) if not p.stable and p.tip_dir_world is not None
                   else "stands, margin {:.0f} mm".format(p.margin_mm))
            wedge = k_wedge is not None and self.secure != "never" and (self.secure == "always" or closes)
            secure = k_sec is not None and self.secure != "never" and (self.secure == "always" or unsafe)
            if wedge:
                plan.stops.setdefault(k_wedge, []).append(
                    "insert wedges in the kerf of cut {} (wire face {}): piece {} ({}) {}".format(
                        face_index, face_index, p.id, mass,
                        "bears on the kerf" if closes else "secured by the program setting"))
            if secure:
                plan.stops.setdefault(k_sec, []).append(
                    "secure piece {}: {}, {}, {} (strap or support it)".format(p.id, mass, where, how))
            plan.pieces.append({
                "step": step_no, "face": face_index, "id": p.id, "volume_mm3": p.volume_mm3, "mass_kg": p.mass_kg,
                "density": p.density, "density_source": p.density_source, "com_mm": p.com.tolist(),
                "com_world_mm": p.com_world.tolist(), "support": list(p.support), "margin_mm": p.margin_mm,
                "stable": p.stable, "falls": p.falls, "state": p.state(),
                "tip_dir": None if p.tip_dir is None else p.tip_dir.tolist(),
                "tip_dir_world": None if p.tip_dir_world is None else p.tip_dir_world.tolist(),
                "tip_edge_mm": None if p.tip_edge is None else [np.asarray(v).tolist() for v in p.tip_edge],
                "slide": dict(p.slide), "closes_kerf": closes, "fall": z.summary(), "fall_mode": z.mode,
                "lands_on": z.lands_on, "min_clearance_mm": z.min_clearance_mm, "contacts": list(z.contacts),
                "secure_stop": bool(secure), "wedge_stop": bool(wedge), "removed": False,
                "mesh": piece_mesh(p)})
        if self.remove:
            ids = [p.id for p in rep.pieces]
            plan.after.append("remove piece{} {} (cut {}): {}".format(
                "s" if len(ids) > 1 else "", ", ".join(str(v) for v in ids), face_index, "; ".join(
                    "{} {}".format(p.id, "{:.1f} kg".format(p.mass_kg) if p.mass_kg is not None else "mass unknown")
                    for p in rep.pieces)))
            plan.remove = ids
            for d in plan.pieces:
                d["removed"] = True
        return plan

    def done(self, plan: FacePlan):
        """After the face's records: the removal stop takes the pieces out of the scene."""
        if plan.remove:
            self.seq.remove(plan.remove)
