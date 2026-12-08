# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Slab workflow of the 5-axis bridge saw: parts laid on a slab, the saw cuts that free them, their order, the
pieces each cut frees, the posted program and its two read-backs (docs/SLAB_WORKFLOW.md). Simulation only: no
program from this module ran on a control or a machine, and nothing here claims to match a real machine or the
practice of a shop.

Frames and units. Lengths are mm, angles degrees. The slab and the placed parts are 2D outlines in the work frame of
the machine chain (lithocam.machine): the slab plane is xy, z is up, the slab top is at z = `Slab.top_z`. Outlines
are counter-clockwise and simple. A part is drawn in its own frame and placed by `Placement`: R(rot_deg) p + (x, y).

No value has a default. `Slab`, `PartSpec`, `Cutout` and `Placement` take every field from the caller. A field that
is missing or None is refused (`value_unset`), one that is NaN, infinite, a bool or a text is refused
(`value_not_finite`), a finite value outside its range is refused (`value_out_of_range`, the code of
lithocam.bridgesaw). The code holds no physical number of a machine, a blade or a stone.

Named heuristics. The reading of 2026-11-28 found no public rule for the order of the cuts on a slab, for the
plunge or for the overcut (READING A5). The rules below are the project's own, each with a name, not trade practice.
A fabricator's review is pending:
  - "shared kerf": two facing vertical edges exactly one kerf apart get one cut on the middle line.
  - "slab edge is a part edge": a vertical part edge that lies on the slab outline gets no cut (a warning says so).
  - order policy `guillotine_first`: the cuts that run from slab edge to slab edge first, longest first; then part
    by part (the nearest part next: least travel, then least head turn), the cutouts of a part before its outline.
  - order policy `given`: the caller's order (`plan(..., given_order=)`), or without one the order of the cut list
    as built: part by part in the order of the placements, the cutouts of a part first.
  - "freed piece": after each cut the slab less the through-cut kerf strips is split into pieces. Once the slab is
    in two or more pieces, a piece that holds parts whose outline cuts are all made is a freed part, a piece that
    holds no part is freed waste. A later cut through a freed part is refused (`loose_piece_cut`); a later cut
    through freed waste is a warning, with an optional operator stop in the program.

Optional packages, imported on demand, never installed by this module: manifold3d (the 2D booleans of the freed
pieces; without it a plan is refused with `freed_not_checked`), pyclipper (nesting through lithocam.stoneplan.nest;
without it `layout(nest=True)` is refused with `nest_not_available`), PySide6 (`picture`).
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import bridgesaw as bs
from . import discsaw as ds
from . import post
from .bridgesaw import Blade, CutRules, Remainder
from .machine.chain import Chain
from .machine.refusal import MachineError, MachineRefused, Refusal, refuse
from .wireplan._common import jsonable

SCHEMA = "lithocam.slabplan/1"
JOB_SCHEMA = "lithocam.slab_job/1"
POLICIES = ("guillotine_first", "given")
CUTOUT_KINDS = ("sink",)
OWN_CODES = ("nest_not_available",)   # refusal codes of this module that lithocam.machine.refusal.CODES lacks
LEN_TOL = 1e-6        # mm: two lengths closer than this are equal (a gap equal to the kerf, a point on a line)
AREA_TOL = 1e-3       # mm2: a boolean area below this is none (a 1 mm long sliver 1 micron wide)
ARC_STEP_DEG = 7.5    # the largest turn of one chord of a rounded cutout corner (geometry resolution, not a rule)
_SIN_TOL = 1e-9       # sine below which two directions are parallel


# ---------------------------------------------------------------- values
def _refused(code: str, reason: str, **detail) -> MachineRefused:
    return MachineRefused(refuse(code, reason, **detail))


def _bad(what: str, rule: str, **detail) -> MachineRefused:
    """`value_out_of_range` (the code of lithocam.bridgesaw.OWN_CODES): a value that is finite but not allowed."""
    return MachineRefused(Refusal("value_out_of_range", "{} must {}".format(what, rule),
                                  jsonable(dict(detail, where=what, rule=rule))))


def _unset(what: str) -> MachineRefused:
    return _refused("value_unset", "{} is not set. No value is assumed".format(what), where=what, value=what)


def _text(v, what: str) -> str:
    if v is None or (isinstance(v, str) and not v.strip()):
        raise _unset(what)
    if not isinstance(v, str):
        raise _bad(what, "be a text", value=repr(v))
    return v


def _ring(v, what: str) -> Tuple[Tuple[float, float], ...]:
    """A simple counter-clockwise outline as a tuple of (x, y). Refusals: `value_unset`, `value_not_finite`, and
    `value_out_of_range` for fewer than three points, a clockwise or empty outline, a zero-length edge, a collinear
    vertex or two edges that cross."""
    if v is None:
        raise _unset(what)
    try:
        rows = [list(r) for r in v]
    except TypeError:
        raise MachineError("{} is a list of [x, y] points".format(what))
    if any(len(r) != 2 for r in rows):
        raise MachineError("{} is a list of [x, y] points".format(what))
    P = np.array([[bs._number(c, what + " coordinate") for c in r] for r in rows], dtype=float).reshape(-1, 2)
    if len(P) < 3:
        raise _bad(what, "have at least 3 points", points=len(P), lo=3)
    try:
        ds._check_outline(P)
    except ValueError as e:
        raise _bad(what, "be a counter-clockwise outline without zero-length edges and collinear vertices ({})"
                   .format(e))
    if _crossings(P, P):
        raise _bad(what, "not cross itself")
    return tuple((float(x), float(y)) for x, y in P)


def _np(ring) -> np.ndarray:
    return np.asarray(ring, dtype=float).reshape(-1, 2)


def _is(v, cls, what: str):
    if v is None:
        raise _unset(what)
    if not isinstance(v, cls):
        raise MachineError("{} must be a {}, not {!r}".format(what, cls.__name__, type(v).__name__))
    return v


def _fields(cls, d, what: str) -> dict:
    """The fields of dataclass `cls` from an object that names every one. A missing field is `value_unset`, an
    unknown one a MachineError."""
    if not isinstance(d, Mapping):
        raise MachineError("{} is read from an object".format(what))
    names = [n for n in cls.__dataclass_fields__]
    bad = sorted(set(d) - set(names))
    if bad:
        raise MachineError("unknown {} field(s): {}".format(what, bad))
    for n in names:
        if n not in d:
            raise _unset("{} {}".format(what, n))
    return {n: d[n] for n in names}


# ---------------------------------------------------------------- 2D geometry (numpy)
def _crossings(P: np.ndarray, Q: np.ndarray) -> bool:
    """True when an edge of P and an edge of Q cross properly (each passes from one side of the other to the other
    side by more than LEN_TOL). Edges that only touch or overlap along a line do not count."""
    A, B = P, np.roll(P, -1, axis=0)
    C, D = Q, np.roll(Q, -1, axis=0)

    def side(p, c, d):
        e = d - c
        ln = np.maximum(np.hypot(e[:, 0], e[:, 1]), 1e-300)
        return ((p[:, None, 0] - c[None, :, 0]) * e[None, :, 1] - (p[:, None, 1] - c[None, :, 1]) * e[None, :, 0]) / ln

    sa, sb = side(A, C, D), side(B, C, D)
    sc, sd = side(C, A, B).T, side(D, A, B).T
    t = LEN_TOL
    return bool(np.any((((sa > t) & (sb < -t)) | ((sa < -t) & (sb > t))) &
                       (((sc > t) & (sd < -t)) | ((sc < -t) & (sd > t)))))


def _sd(P: np.ndarray, pts) -> np.ndarray:
    """Signed distance of points to the outline P (negative inside)."""
    return ds._sd_polygon(P, np.asarray(pts, dtype=float).reshape(-1, 2))


def _interior_point(P: np.ndarray) -> np.ndarray:
    ys = np.unique(np.round(P[:, 1], 9))
    y = 0.5 * (ys[0] + ys[1])
    xs = sorted(a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]) for a, b in zip(P, np.roll(P, -1, axis=0))
                if (a[1] > y) != (b[1] > y))
    return np.array([0.5 * (xs[0] + xs[1]), y])


def _probes(P: np.ndarray) -> np.ndarray:
    return np.vstack([P, 0.5 * (P + np.roll(P, -1, axis=0)), _interior_point(P)[None, :]])


def _engine():
    """manifold3d, or None when it is not installed. Looked up on every call: nothing is cached."""
    try:
        import manifold3d as mf  # noqa: PLC0415
    except ImportError:
        return None
    return mf


def _cs(mf, P):
    return mf.CrossSection([np.asarray(P, dtype=float).reshape(-1, 2)])


def _overlap(P: np.ndarray, Q: np.ndarray) -> Tuple[bool, float, Optional[float]]:
    """(the interiors of P and Q overlap, the depth of the deepest probe of one inside the other in mm, the area of
    the overlap in mm2 or None without manifold3d). numpy test: two edges cross, or a vertex, an edge midpoint or
    an interior point of one lies more than LEN_TOL inside the other. With manifold3d the area of the intersection
    is tested as well."""
    depth = max(float(-_sd(Q, _probes(P)).min()), float(-_sd(P, _probes(Q)).min()))
    hit = depth > LEN_TOL or _crossings(P, Q)
    mf, area = _engine(), None
    if mf is not None:
        area = float((_cs(mf, P) ^ _cs(mf, Q)).area())
        hit = hit or area > AREA_TOL
    return hit, max(depth, 0.0), area


def _distance(P: np.ndarray, Q: np.ndarray) -> float:
    """The least distance between the boundaries of P and Q (0 when they cross)."""
    if _crossings(P, Q):
        return 0.0
    return float(min(np.abs(_sd(Q, P)).min(), np.abs(_sd(P, Q)).min()))


def _outside(P: np.ndarray, S: np.ndarray) -> Tuple[bool, float, Optional[float]]:
    """(P leaves the slab S, how far its farthest probe lies outside in mm, the area outside in mm2 or None)."""
    far = float(_sd(S, _probes(P)).max())
    out = far > LEN_TOL or _crossings(P, S) or float(_sd(P, S).min()) < -LEN_TOL
    mf, area = _engine(), None
    if mf is not None:
        area = float((_cs(mf, P) - _cs(mf, S)).area())
        out = out or area > AREA_TOL
    return out, max(far, 0.0), area


def _facing(PA: np.ndarray, PB: np.ndarray) -> List[Tuple[int, int, float, float, bool]]:
    """The facing edge pairs of two outlines: (edge of A, edge of B, gap, facing length, parallel). Two edges face
    when their outward normals oppose, the edge of B projects onto the edge of A over a positive length and lies in
    front of it there. `gap` is the least distance of that stretch from the line of the edge of A."""
    out = []
    LA, TA, NA = ds._edge_frames(PA)
    _, TB, NB = ds._edge_frames(PB)
    for i in range(len(PA)):
        a, t, n, L = PA[i], TA[i], NA[i], float(LA[i])
        for j in range(len(PB)):
            if float(n @ NB[j]) >= -_SIN_TOL:
                continue
            c, d = PB[j], PB[(j + 1) % len(PB)]
            u0, u1, w0, w1 = float((c - a) @ t), float((d - a) @ t), float((c - a) @ n), float((d - a) @ n)
            if abs(u1 - u0) < 1e-12:
                continue
            s0, s1 = sorted(((0.0 - u0) / (u1 - u0), (L - u0) / (u1 - u0)))
            s0, s1 = max(s0, 0.0), min(s1, 1.0)
            length = (s1 - s0) * abs(u1 - u0)
            if length <= LEN_TOL:
                continue
            g = min(w0 + s0 * (w1 - w0), w0 + s1 * (w1 - w0))
            if g < -LEN_TOL:
                continue
            out.append((i, j, max(g, 0.0), length, abs(float(t[0] * TB[j][1] - t[1] * TB[j][0])) <= _SIN_TOL))
    return out


def _on_boundary(a: np.ndarray, b: np.ndarray, S: np.ndarray) -> bool:
    """True when the segment a-b lies on one edge of the outline S."""
    for c, d in zip(S, np.roll(S, -1, axis=0)):
        e = d - c
        L = float(np.hypot(*e))
        t = e / L
        ok = True
        for p in (a, b):
            u, w = float((p - c) @ t), float((p - c)[0] * t[1] - (p - c)[1] * t[0])
            ok = ok and abs(w) <= LEN_TOL and -LEN_TOL <= u <= L + LEN_TOL
        if ok:
            return True
    return False


def _rot(deg: float) -> Tuple[float, float]:
    """cos and sin of an angle in degrees, exact at the multiples of 90."""
    r = deg % 360.0
    exact = {0.0: (1.0, 0.0), 90.0: (0.0, 1.0), 180.0: (-1.0, 0.0), 270.0: (0.0, -1.0)}
    return exact[r] if r in exact else (math.cos(math.radians(deg)), math.sin(math.radians(deg)))


def _fillet(P: np.ndarray, r: float):
    """Per vertex of a CCW outline: the tangent length of a corner radius r (0 at a reflex vertex) and the turn."""
    L, T, _ = ds._edge_frames(P)
    Tp = np.roll(T, 1, axis=0)
    turn = np.arctan2(Tp[:, 0] * T[:, 1] - Tp[:, 1] * T[:, 0], np.sum(Tp * T, axis=1))
    return np.where(turn > 0.0, r * np.tan(0.5 * np.abs(turn)), 0.0), turn, L, T


# ---------------------------------------------------------------- data model
@dataclass(frozen=True)
class Cutout:
    """A cutout inside a part, in the part's frame. `outline`: counter-clockwise, the corners sharp. `kind`: "sink"
    (a through cutout sawn along its sides). `corner_radius`: the radius of its convex corners, 0 for sharp ones.
    A saw cannot cut a radius: each rounded corner is listed as a remainder for a follow-up tool."""
    outline: Tuple[Tuple[float, float], ...]
    kind: str
    corner_radius: float

    def __post_init__(self):
        object.__setattr__(self, "outline", _ring(self.outline, "cutout outline"))
        if _text(self.kind, "cutout kind") not in CUTOUT_KINDS:
            raise _bad("cutout kind", "be one of {}".format(", ".join(CUTOUT_KINDS)), value=self.kind)
        r = bs._number(self.corner_radius, "cutout corner_radius")
        if r < 0.0:
            raise _bad("cutout corner_radius", "not be negative", value=r, lo=0.0)
        object.__setattr__(self, "corner_radius", r)
        tl, _, L, _ = _fillet(_np(self.outline), r)
        short = [i for i in range(len(L)) if tl[i] + tl[(i + 1) % len(L)] > L[i] - LEN_TOL]
        if r > 0.0 and short:
            raise _bad("cutout corner_radius", "leave a straight stretch on every side", value=r, sides=short)

    def to_dict(self) -> dict:
        return jsonable(asdict(self))

    @staticmethod
    def from_dict(d) -> "Cutout":
        return Cutout(**_fields(Cutout, d, "cutout"))


@dataclass(frozen=True)
class PartSpec:
    """A part to cut from the slab, in its own frame. `outline`: counter-clockwise. `edge_bevels`: one angle per
    edge (edge k runs from vertex k to k + 1), 0 for a vertical edge, else the mitre of lithocam.discsaw (positive:
    the cut face leans to the waste going down; negative: an undercut). `cutouts`: the cutouts, which may be none.
    `quantity`: how many of this part the layout holds."""
    id: str
    outline: Tuple[Tuple[float, float], ...]
    edge_bevels: Tuple[float, ...]
    cutouts: Tuple[Cutout, ...]
    quantity: int

    def __post_init__(self):
        if "#" in _text(self.id, "part id"):
            raise _bad("part id", "not hold a # (it marks the copies of a part)", value=self.id)
        what = "part {}".format(self.id)
        object.__setattr__(self, "outline", _ring(self.outline, what + " outline"))
        P = _np(self.outline)
        if self.edge_bevels is None:
            raise _unset(what + " edge_bevels")
        try:
            bev = tuple(bs._number(v, what + " edge bevel") for v in self.edge_bevels)
        except TypeError:
            raise MachineError("{} edge_bevels is a list with one angle per edge".format(what))
        if len(bev) != len(P):
            raise _bad(what + " edge_bevels", "hold one angle per edge", given=len(bev), edges=len(P))
        for i, b in enumerate(bev):
            if abs(b) > ds.MAX_BEVEL_DEG:
                raise _refused("tilt_limit", "{} edge {}: a bevel of {:g} deg is above the {:g} deg that the saw cuts "
                               "accept (the cap of lithocam.discsaw)".format(what, i, b, ds.MAX_BEVEL_DEG),
                               bevel_deg=b, cap_deg=ds.MAX_BEVEL_DEG, part=self.id, edge=i)
        object.__setattr__(self, "edge_bevels", bev)
        if self.cutouts is None:
            raise _unset(what + " cutouts")
        cut = tuple(Cutout.from_dict(c) if isinstance(c, Mapping) else _is(c, Cutout, what + " cutout")
                    for c in self.cutouts)
        object.__setattr__(self, "cutouts", cut)
        for i, c in enumerate(cut):
            C = _np(c.outline)
            if float(_sd(P, C).max()) > -LEN_TOL or _crossings(C, P):
                raise _bad("{} cutout {}".format(what, i), "lie inside the part outline, clear of its edges")
            for j in range(i):
                if _overlap(C, _np(cut[j].outline))[0] or _distance(C, _np(cut[j].outline)) <= LEN_TOL:
                    raise _bad("{} cutout {}".format(what, i), "not touch cutout {}".format(j))
        q = self.quantity
        if q is None:
            raise _unset(what + " quantity")
        if isinstance(q, bool) or not isinstance(q, (int, np.integer)):
            if isinstance(q, (float, np.floating)) and not math.isfinite(q):
                bs._number(q, what + " quantity")
            raise _bad(what + " quantity", "be a whole number", value=repr(q))
        if q < 1:
            raise _bad(what + " quantity", "be at least 1", value=int(q), lo=1)
        object.__setattr__(self, "quantity", int(q))

    def to_dict(self) -> dict:
        return jsonable(asdict(self))

    @staticmethod
    def from_dict(d) -> "PartSpec":
        return PartSpec(**_fields(PartSpec, d, "part"))


@dataclass(frozen=True)
class Slab:
    """The slab on the bed, in the work frame. `outline`: counter-clockwise. `thickness`. `top_z`: the height of
    its top face. `material`: a name; no rule reads it. `defects`: outlines of the regions no part may lie on or
    touch (may be none). `bed_depth`: how deep the sacrificial bed under the slab may be cut."""
    outline: Tuple[Tuple[float, float], ...]
    thickness: float
    top_z: float
    material: str
    defects: Tuple[Tuple[Tuple[float, float], ...], ...]
    bed_depth: float

    def __post_init__(self):
        object.__setattr__(self, "outline", _ring(self.outline, "slab outline"))
        object.__setattr__(self, "thickness", bs._positive(self.thickness, "slab thickness"))
        object.__setattr__(self, "top_z", bs._number(self.top_z, "slab top_z"))
        _text(self.material, "slab material")
        if self.defects is None:
            raise _unset("slab defects")
        try:
            rings = list(self.defects)
        except TypeError:
            raise MachineError("slab defects is a list of outlines")
        object.__setattr__(self, "defects", tuple(_ring(r, "slab defect {}".format(i)) for i, r in enumerate(rings)))
        object.__setattr__(self, "bed_depth", bs._not_negative(self.bed_depth, "slab bed_depth"))

    def to_dict(self) -> dict:
        return jsonable(asdict(self))

    @staticmethod
    def from_dict(d) -> "Slab":
        return Slab(**_fields(Slab, d, "slab"))


@dataclass(frozen=True)
class Placement:
    """Where one copy of a part lies on the slab: R(rot_deg) p + (x, y) in the work frame."""
    part_id: str
    x: float
    y: float
    rot_deg: float

    def __post_init__(self):
        _text(self.part_id, "placement part_id")
        for n in ("x", "y", "rot_deg"):
            object.__setattr__(self, n, bs._number(getattr(self, n), "placement {} of part {}".format(
                n, self.part_id)))

    def to_dict(self) -> dict:
        return jsonable(asdict(self))

    @staticmethod
    def from_dict(d) -> "Placement":
        return Placement(**_fields(Placement, d, "placement"))


@dataclass
class _Inst:
    """One placed copy of a part, in the work frame."""
    id: str
    part: PartSpec
    P: np.ndarray
    bevels: np.ndarray
    cutouts: List[dict]

    def body(self):
        return {"outline": self.P, "bevels": self.bevels} if np.any(self.bevels != 0.0) else self.P


@dataclass(frozen=True)
class Layout:
    """Parts placed on a slab. `placements` holds one entry per copy: a part with quantity n is named n times.
    `gap`: the spacing the layout was nested with, or None for placements given by the caller."""
    slab: Slab
    parts: Tuple[PartSpec, ...]
    placements: Tuple[Placement, ...]
    gap: Optional[float]

    def __post_init__(self):
        _is(self.slab, Slab, "slab")
        if self.parts is None:
            raise _unset("parts")
        parts = tuple(_is(p, PartSpec, "part") for p in self.parts)
        if not parts:
            raise _unset("parts")
        ids = [p.id for p in parts]
        if len(set(ids)) != len(ids):
            raise _bad("part id", "be used once", ids=sorted(i for i in set(ids) if ids.count(i) > 1))
        if self.placements is None:
            raise _unset("placements")
        pls = tuple(_is(p, Placement, "placement") for p in self.placements)
        for p in pls:
            if p.part_id not in ids:
                raise _bad("placement part_id", "name a part of the layout", value=p.part_id, parts=ids)
        for p in parts:
            n = sum(1 for q in pls if q.part_id == p.id)
            if n != p.quantity:
                raise _bad("the number of placements of part {}".format(p.id), "equal its quantity {}".format(
                    p.quantity), value=n, quantity=p.quantity)
        object.__setattr__(self, "parts", parts)
        object.__setattr__(self, "placements", pls)
        if self.gap is not None:
            object.__setattr__(self, "gap", bs._not_negative(self.gap, "layout gap"))

    def instances(self) -> List[_Inst]:
        """The placed copies in the order of the placements. A copy is named by its part id, or `id#k` (k from 1)
        when the part has a quantity above 1."""
        by = {p.id: p for p in self.parts}
        count: Dict[str, int] = {}
        out = []
        for pl in self.placements:
            p = by[pl.part_id]
            count[p.id] = count.get(p.id, 0) + 1
            c, s = _rot(pl.rot_deg)
            R = np.array([[c, -s], [s, c]])

            def xf(ring, R=R, pl=pl):
                return _np(ring) @ R.T + np.array([pl.x, pl.y])

            cuts = []
            for co in p.cutouts:
                C = xf(co.outline)
                tl, turn, L, T = _fillet(C, co.corner_radius)
                Tp = np.roll(T, 1, axis=0)
                ring, corners = [], []
                for i in range(len(C)):
                    if tl[i] <= 0.0:
                        ring.append(C[i])
                        continue
                    p0 = C[i] - tl[i] * Tp[i]
                    O = p0 + co.corner_radius * np.array([-Tp[i][1], Tp[i][0]])
                    m = max(2, int(math.ceil(math.degrees(turn[i]) / ARC_STEP_DEG - 1e-9)))
                    for k in range(m + 1):
                        a = turn[i] * k / m
                        ca, sa = math.cos(a), math.sin(a)
                        ring.append(O + np.array([[ca, -sa], [sa, ca]]) @ (p0 - O))
                    corners.append({"vertex": C[i], "arc_mm": float(co.corner_radius * turn[i])})
                sides = [(C[i] + tl[i] * T[i], C[(i + 1) % len(C)] - tl[(i + 1) % len(C)] * T[i])
                         for i in range(len(C))]
                cuts.append({"outline": C, "rounded": np.array(ring), "sides": sides, "corners": corners,
                             "kind": co.kind})
            name = p.id if p.quantity == 1 else "{}#{}".format(p.id, count[p.id])
            out.append(_Inst(name, p, xf(p.outline), np.array(p.edge_bevels, dtype=float), cuts))
        return out

    def to_dict(self) -> dict:
        return {"slab": self.slab.to_dict(), "parts": [p.to_dict() for p in self.parts],
                "placements": [p.to_dict() for p in self.placements], "gap": self.gap}

    @staticmethod
    def from_dict(d) -> "Layout":
        f = _fields(Layout, d, "layout")
        return Layout(Slab.from_dict(f["slab"]), tuple(PartSpec.from_dict(p) for p in f["parts"]),
                      tuple(Placement.from_dict(p) for p in f["placements"]), f["gap"])


@dataclass
class SlabCut:
    """One cut line on the slab with its step passes. `kind`: "shared" (one kerf between two facing edges), "edge"
    (a vertical part edge), "mitre" (a bevelled part edge) or "cutout" (a side of a cutout). `a`, `b`: the cut line
    at the slab top (the middle of the kerf for `side` "centre", else the edge of the part). `serves`: the part
    edges the cut makes. `passes`: one discsaw.Cut per pass, their `edge` is this cut's id. `ends`: per end "a" and
    "b" its state ("overcut" or "stop_short") and lengths. `edge_to_edge`: the through cut runs from slab edge to
    slab edge. `footprint`: the kerf strip at the slab top over the length the blade touches the top ("top") and
    over the length that is cut through at the underside ("bottom"). `axis`: the machine values of each pass, filled
    by `plan`."""
    id: int
    kind: str
    a: Tuple[float, float]
    b: Tuple[float, float]
    side: str
    bevel: float
    serves: List[dict]
    passes: List[ds.Cut]
    ends: Dict[str, dict]
    edge_to_edge: bool
    footprint: Dict[str, list]
    axis: List[bs.AxisCut] = field(default_factory=list)

    @property
    def length(self) -> float:
        return float(math.hypot(self.b[0] - self.a[0], self.b[1] - self.a[1]))

    def to_dict(self) -> dict:
        ax = [{"index": a.index, "c_deg": a.c_deg, "a_deg": a.a_deg, "joints": list(a.joints), "lead_in": a.lead_in,
               "start": a.start, "end": a.end, "lead_out": a.lead_out, "approach": [[k, q] for k, q in a.approach],
               "retract": [[k, q] for k, q in a.retract]} for a in self.axis]
        return jsonable({"id": self.id, "kind": self.kind, "a": self.a, "b": self.b, "side": self.side,
                         "bevel": self.bevel, "serves": self.serves, "passes": [asdict(c) for c in self.passes],
                         "ends": self.ends, "edge_to_edge": self.edge_to_edge, "footprint": self.footprint,
                         "axis": ax})

    @staticmethod
    def from_dict(d, rules: Optional[CutRules] = None) -> "SlabCut":
        passes = []
        for r in d["passes"]:
            r = dict(r)
            for k in ("start", "end", "normal", "direction", "lead_in", "lead_out"):
                r[k] = tuple(r[k])
            passes.append(ds.Cut(**r))
        axis = [bs.AxisCut(c, a["c_deg"], a["a_deg"], tuple(a["joints"]), dict(a["lead_in"]), dict(a["start"]),
                           dict(a["end"]), dict(a["lead_out"]), a["index"], [(k, dict(q)) for k, q in a["approach"]],
                           [(k, dict(q)) for k, q in a["retract"]], rules) for c, a in zip(passes, d["axis"])]
        if d["axis"] and len(d["axis"]) != len(passes):
            raise MachineError("cut {}: {} passes and {} axis entries".format(d["id"], len(passes), len(d["axis"])))
        return SlabCut(int(d["id"]), d["kind"], tuple(d["a"]), tuple(d["b"]), d["side"], float(d["bevel"]),
                       [dict(s) for s in d["serves"]], passes, {k: dict(v) for k, v in d["ends"].items()},
                       bool(d["edge_to_edge"]), {k: [list(p) for p in v] for k, v in d["footprint"].items()}, axis)


def _rem_dict(r: Remainder) -> dict:
    return jsonable(asdict(r))


@dataclass
class SlabPlan:
    """A slab plan. `cuts` are in the order they are made. `remainders`: every piece of stone the saw leaves for a
    follow-up tool. `freed`: the pieces the cuts free. `refusals`: why the plan may not be posted (none: it may).
    `warnings`: {"code", "text", ...} notes that do not stop the plan. `blade`, `rules`, `policy` and `machine`
    (the id of the chain) are what it was planned with."""
    layout: Layout
    cuts: List[SlabCut]
    remainders: List[Remainder]
    freed: List[dict]
    refusals: List[Refusal]
    warnings: List[dict]
    blade: Blade
    rules: CutRules
    policy: str
    machine: str

    @property
    def ok(self) -> bool:
        """True when nothing refused the plan and every cut has its machine values."""
        return not self.refusals and bool(self.cuts) and all(c.axis for c in self.cuts)

    def axis_cuts(self) -> List[bs.AxisCut]:
        return [a for c in self.cuts for a in c.axis]

    def to_dict(self) -> dict:
        return {"schema": SCHEMA, "ok": self.ok, "policy": self.policy, "machine": self.machine,
                "layout": self.layout.to_dict(), "blade": jsonable(self.blade.to_dict()),
                "rules": jsonable(self.rules.to_dict()), "cuts": [c.to_dict() for c in self.cuts],
                "remainders": [_rem_dict(r) for r in self.remainders], "freed": jsonable(self.freed),
                "refusals": [r.to_dict() for r in self.refusals], "warnings": jsonable(self.warnings)}

    @staticmethod
    def from_dict(d) -> "SlabPlan":
        if not isinstance(d, Mapping) or d.get("schema") != SCHEMA:
            raise MachineError("a slab plan is an object with the schema {}".format(SCHEMA))
        rules = CutRules.from_dict(d["rules"])
        rem = [Remainder(r["cut_id"], r["part_id"], tuple(r["vertex"]), r["kind"], r["length_mm"], r["depth_mm"],
                         r["end"], r["top_mm"]) for r in d["remainders"]]
        return SlabPlan(Layout.from_dict(d["layout"]), [SlabCut.from_dict(c, rules) for c in d["cuts"]], rem,
                        [dict(f) for f in d["freed"]],
                        [Refusal(r["code"], r["reason"], dict(r["detail"])) for r in d["refusals"]],
                        [dict(w) for w in d["warnings"]], Blade.from_dict(d["blade"]), rules, d["policy"],
                        d["machine"])

    def summary(self) -> str:
        """The plan in words: the verdict, every cut in order, every remainder, every freed piece, every warning
        and every refusal."""
        s = self.layout.slab
        inst = self.layout.instances()
        out = ["slab plan: {} (policy {}, machine {}, blade {})".format(
            "PLANNED" if self.ok else "REFUSED", self.policy, self.machine, self.blade.tool_id),
            "Simulation only. The cut order, the plunge and the overcut are named heuristics; a fabricator's review "
            "is pending.",
            "slab: {} mm thick, top at z {:g}, material {}, {} defect(s); {} part(s): {}".format(
                _g(s.thickness), s.top_z, s.material, len(s.defects), len(inst), ", ".join(i.id for i in inst)),
            "cuts in order: {} ({} passes)".format(len(self.cuts), sum(len(c.passes) for c in self.cuts))]
        for n, c in enumerate(self.cuts):
            who = ", ".join("{}{} edge {}".format(v["part"], " cutout {}".format(v["cutout"]) if "cutout" in v else "",
                                                  v["edge"]) for v in c.serves)
            out.append("  cut {:>2} {}{}: ({}, {}) to ({}, {}), bevel {:g}, {} pass(es), end a {}, end b {}; "
                       "serves {}".format(c.id, c.kind, " edge-to-edge" if c.edge_to_edge else "",
                                          _g(c.a[0]), _g(c.a[1]), _g(c.b[0]), _g(c.b[1]), c.bevel, len(c.passes),
                                          c.ends["a"]["state"], c.ends["b"]["state"], who))
        out.append("remainders for a follow-up tool: {}".format(len(self.remainders)))
        for n, r in enumerate(self.remainders):
            out.append("  R{}: {} at ({}, {}), {} mm at the bottom, {} mm at the top, depth {} mm; {}part {}".format(
                n + 1, r.kind, _g(r.vertex[0]), _g(r.vertex[1]), _g(r.length_mm), _g(r.top_mm), _g(r.depth_mm),
                "" if r.cut_id is None else "cut {} end {}, ".format(r.cut_id, r.end), r.part_id))
        out.append("freed pieces: {}".format(len(self.freed)))
        for f in self.freed:
            out.append("  after cut {}: {} {} ({} mm2)".format(
                f["after_cut"], f["kind"], ", ".join(f["parts"]) if f["parts"] else "piece", _g(f["area_mm2"])))
        out.append("warnings: {}".format(len(self.warnings)))
        out += ["  {}: {}".format(w["code"], w["text"]) for w in self.warnings]
        out.append("refusals: {}".format(len(self.refusals)))
        out += ["  {}: {}".format(r.code, r.reason) for r in self.refusals]
        return "\n".join(out)


def _g(v: float) -> str:
    return "{:.3f}".format(float(v)).rstrip("0").rstrip(".")


# ---------------------------------------------------------------- layout
def layout(slab, parts, placements=None, gap=None, nest=False) -> Layout:
    """A layout from placements the caller gives, or nested by lithocam.stoneplan.nest.pack (`nest=True`).

    `placements`: one `Placement` per copy. `nest=True`: `gap` is the spacing between the parts and to the slab edge
    and the defects, and must be given; the cutouts of a part are not used as nesting room. Without pyclipper the
    nest is refused (`nest_not_available`); nothing falls back to another placement. A part the nest finds no place
    for is `part_outside_slab`. The layout is not checked here: see `validate_layout`."""
    slab = _is(slab, Slab, "slab")
    if parts is None:
        raise _unset("parts")
    parts = tuple(_is(p, PartSpec, "part") for p in parts)
    if not isinstance(nest, bool):
        raise _bad("nest", "be true or false", value=repr(nest))
    if not nest:
        if placements is None:
            raise _unset("placements (or nest=True)")
        return Layout(slab, parts, tuple(placements), gap)
    if placements is not None:
        raise MachineError("give placements or nest=True, not both")
    if gap is None:
        raise _unset("gap (the spacing of the nest)")
    g = bs._not_negative(gap, "gap")
    try:
        from .stoneplan import nest as N  # noqa: PLC0415
        N._pc()
    except ImportError as e:
        raise MachineRefused(Refusal(
            "nest_not_available", "nest=True needs pyclipper, which is not installed ({}). No other placement is "
            "used: give the placements, or install pyclipper".format(e), {"package": "pyclipper"}))
    copies = [p for p in parts for _ in range(p.quantity)]
    res = N.pack([tuple(v) for v in slab.outline], [N.Part([tuple(v) for v in p.outline]) for p in copies],
                 sheet_holes=[[tuple(v) for v in d] for d in slab.defects], spacing=g)
    placed = {pl.part: pl for pl in res.placements}
    missing = [i for i in range(len(copies)) if i not in placed]
    if missing:
        raise _refused("part_outside_slab", "the nest found no place on the slab for {} of {} part(s): {}".format(
            len(missing), len(copies), sorted({copies[i].id for i in missing})), placed=len(placed),
            wanted=len(copies), parts=sorted({copies[i].id for i in missing}), gap=g)
    if not res.valid:
        code = "part_on_defect" if "defect" in res.note else "parts_overlap" if "overlap" in res.note else \
            "part_outside_slab"
        raise _refused(code, "the nest's own check failed: {}".format(res.note), note=res.note, gap=g)
    return Layout(slab, parts, tuple(Placement(copies[i].id, float(placed[i].tx), float(placed[i].ty),
                                               math.degrees(placed[i].angle)) for i in range(len(copies))), g)


def _need(k: float, t: float, ba: float, bb: float) -> float:
    """The least gap between two facing edges with the bevels ba and bb (deg) on a slab t thick: the widest kerf at
    the top, plus what the two bevelled faces take at the underside."""
    ra, rb = math.radians(ba), math.radians(bb)
    return max(k / math.cos(ra), k / math.cos(rb)) + t * max(0.0, math.tan(ra) + math.tan(rb))


def validate_layout(layout, kerf) -> List[Refusal]:
    """The refusals of a layout for a blade of the given kerf (none: the layout holds).

    `part_outside_slab`: a part leaves the slab outline. `parts_overlap`: two parts overlap. `part_on_defect`: a
    part overlaps or touches a defect of the slab. `kerf_wider_than_gap`: two facing edges, or two parts that touch,
    are closer than the kerf needs (the kerf for vertical edges; more for bevelled ones, see `_need`).
    The numpy tests always run; with manifold3d the areas of the 2D booleans are tested as well. Without it a plan
    is refused anyway (`freed_not_checked`)."""
    L = _is(layout, Layout, "layout")
    k = bs._positive(kerf, "kerf")
    inst, S, t = L.instances(), _np(L.slab.outline), L.slab.thickness
    out: List[Refusal] = []
    for I in inst:
        off, far, area = _outside(I.P, S)
        if off:
            out.append(refuse("part_outside_slab", "part {} leaves the slab outline (its farthest point lies {:.6f} "
                              "mm outside)".format(I.id, far), part=I.id, outside_mm=far, outside_mm2=area,
                              limit=LEN_TOL))
        for di, D in enumerate(L.slab.defects):
            D = _np(D)
            hit, depth, area = _overlap(I.P, D)
            dist = 0.0 if hit else _distance(I.P, D)
            if hit or dist <= LEN_TOL:
                out.append(refuse("part_on_defect", "part {} {} defect {} of the slab".format(
                    I.id, "overlaps" if hit else "touches", di), part=I.id, defect=di, touching=not hit,
                    depth_mm=depth, overlap_mm2=area, distance_mm=dist, limit=LEN_TOL))
    for ia, A in enumerate(inst):
        for B in inst[ia + 1:]:
            hit, depth, area = _overlap(A.P, B.P)
            if hit:
                out.append(refuse("parts_overlap", "parts {} and {} overlap ({:.6f} mm deep)".format(
                    A.id, B.id, depth), parts=[A.id, B.id], depth_mm=depth, overlap_mm2=area, limit=LEN_TOL))
                continue
            worst = None
            for i, j, gap, _, _ in _facing(A.P, B.P) + [(i, j, g, n, p) for j, i, g, n, p in _facing(B.P, A.P)]:
                need = _need(k, t, float(A.bevels[i]), float(B.bevels[j]))
                if gap < need - LEN_TOL and (worst is None or gap - need < worst[2] - worst[3]):
                    worst = (i, j, gap, need)
            if worst is None and _distance(A.P, B.P) <= LEN_TOL:
                worst = (None, None, 0.0, k)
            if worst is not None:
                i, j, gap, need = worst
                out.append(refuse(
                    "kerf_wider_than_gap", "parts {} and {} are {:.6f} mm apart{}; the kerf of {:g} mm needs {:.6f} "
                    "mm there".format(A.id, B.id, gap, "" if i is None else " between edge {} and edge {}".format(
                        i, j), k, need), parts=[A.id, B.id], edges=[i, j], gap=gap, kerf=k, needed=need))
    return out


# ---------------------------------------------------------------- cuts
def _strip(a, t, n, u0, u1, w0, w1) -> list:
    """The corners of the strip u0..u1 along t and w0..w1 along n from the point a, counter-clockwise."""
    P = np.array([a + u * t + w * n for u, w in ((u0, w0), (u1, w0), (u1, w1), (u0, w1))])
    if float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])) < 0.0:
        P = P[::-1]
    return P.tolist()


def _span(S: np.ndarray, a, t, n, w0: float, w1: float) -> Optional[Tuple[float, float]]:
    """The extent of the slab outline S inside the strip w0..w1, along t from the point a. None: the strip misses
    the slab."""
    U, W = (S - a) @ t, (S - a) @ n
    us = [float(u) for u, w in zip(U, W) if w0 - LEN_TOL <= w <= w1 + LEN_TOL]
    for i in range(len(S)):
        j = (i + 1) % len(S)
        for w in (w0, w1):
            if (W[i] - w) * (W[j] - w) < 0.0:
                us.append(float(U[i] + (w - W[i]) / (W[j] - W[i]) * (U[j] - U[i])))
    return (min(us), max(us)) if us else None


def _one_cut(cid: int, kind: str, a, b, side: str, bevel: float, serves, keep, slab: Slab, blade: Blade,
             rules: CutRules, part_id: str) -> Tuple[SlabCut, List[Remainder]]:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    kw = dict(slab_top=slab.top_z, thickness=slab.thickness, blade=blade, rules=rules, side=side, keep_out=keep)
    passes, rem = bs.mitre_cut(a, b, bevel_deg=bevel, **kw) if bevel else bs.straight_cut(a, b, **kw)
    passes = [replace(c, edge=cid) for c in passes]
    rem = [replace(r, cut_id=cid, part_id=part_id) for r in rem]
    last = passes[-1]
    L = float(np.hypot(*(b - a)))
    t = (b - a) / L
    n = np.array([t[1], -t[0]]) * (-1.0 if side == "left" else 1.0)
    cb = math.cos(math.radians(bevel))
    w0, w1 = ((-0.5 * blade.kerf, 0.5 * blade.kerf) if side == "centre" else (0.0, blade.kerf))
    w0, w1 = w0 / cb, w1 / cb
    us = sorted(float((np.asarray(p[:2]) - a) @ t) for p in (last.start, last.end))
    d = last.depth
    e0, e_bot = ds.runout(blade.radius, d), ds.runout(blade.radius, d - min(d, slab.thickness / cb))
    back = float(np.asarray(last.direction[:2]) @ t) < 0.0
    over = {"a": last.overcut_end if back else last.overcut_start,
            "b": last.overcut_start if back else last.overcut_end}
    by_end = {r.end: r for r in rem}
    ends = {e: {"state": "stop_short" if e in by_end else "overcut", "overcut_mm": float(over[e]),
                "uncut_bottom_mm": float(by_end[e].length_mm) if e in by_end else 0.0,
                "uncut_top_mm": float(by_end[e].top_mm) if e in by_end else 0.0} for e in ("a", "b")}
    span = _span(_np(slab.outline), a, t, n, w0, w1)
    through = not rem and span is not None and us[0] - e_bot <= span[0] + LEN_TOL and \
        us[1] + e_bot >= span[1] - LEN_TOL
    foot = {"top": _strip(a, t, n, us[0] - e0, us[1] + e0, w0, w1),
            "bottom": _strip(a, t, n, us[0] - e_bot, us[1] + e_bot, w0, w1)}
    return SlabCut(cid, kind, (float(a[0]), float(a[1])), (float(b[0]), float(b[1])), side, float(bevel),
                   list(serves), passes, ends, bool(through), foot), rem


def _plan_cuts(layout: Layout, blade: Blade, rules: CutRules):
    """(cuts, remainders, warnings, refusals) of a layout, part by part in the order of the placements, the cutouts
    of a part before its outline. A cut that the blade cannot make is a refusal with the cut it belongs to."""
    slab, inst, k = layout.slab, layout.instances(), blade.kerf
    S = _np(slab.outline)
    cuts: List[SlabCut] = []
    rems: List[Remainder] = []
    warns: List[dict] = []
    refs: List[Refusal] = []
    if rules.bed_depth > slab.bed_depth + 1e-9:
        refs.append(refuse("bed_too_thin", "the rules let the blade {:g} mm into the bed, the bed under this slab may "
                           "be cut {:g} mm deep".format(rules.bed_depth, slab.bed_depth), bed_depth=slab.bed_depth,
                           rule_bed_depth=rules.bed_depth))
        return cuts, rems, warns, refs
    # shared kerfs: facing vertical edges exactly one kerf apart, joined into groups along one line
    parent: Dict[Tuple[int, int], Tuple[int, int]] = {}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    for ia, A in enumerate(inst):
        for ib in range(ia + 1, len(inst)):
            B = inst[ib]
            for i, j, gap, _, par in _facing(A.P, B.P):
                if par and A.bevels[i] == 0.0 and B.bevels[j] == 0.0 and abs(gap - k) <= LEN_TOL:
                    x, y = (ia, i), (ib, j)
                    parent.setdefault(x, x)
                    parent.setdefault(y, y)
                    rx, ry = find(x), find(y)
                    if rx != ry:
                        parent[max(rx, ry)] = min(rx, ry)
    groups: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for x in sorted(parent):
        groups.setdefault(find(x), []).append(x)
    bodies = [I.body() for I in inst]

    def add(kind, a, b, side, bevel, serves, keep, part_id):
        cid = len(cuts) + len(refs) + 1
        try:
            c, r = _one_cut(cid, kind, a, b, side, bevel, serves, keep, slab, blade, rules, part_id)
        except MachineRefused as e:
            e.refusal.detail.update(jsonable({"cut": cid, "kind": kind, "serves": serves}))
            refs.append(e.refusal)
            return
        cuts.append(c)
        rems.extend(r)

    done = set()
    for ia, I in enumerate(inst):
        for ci, co in enumerate(I.cutouts):
            keep = [{"outline": co["rounded"], "solid": "outside"}]
            for i, (a, b) in enumerate(co["sides"]):
                add("cutout", a, b, "left", 0.0, [{"part": I.id, "cutout": ci, "edge": i}], keep, I.id)
            for c in co["corners"]:
                rems.append(Remainder(None, I.id, (float(c["vertex"][0]), float(c["vertex"][1])), "corner_radius",
                                      c["arc_mm"], float(slab.thickness), "", c["arc_mm"]))
        n = len(I.P)
        _, T, Nn = ds._edge_frames(I.P)
        for i in range(n):
            a, b, bevel = I.P[i], I.P[(i + 1) % n], float(I.bevels[i])
            if (ia, i) in parent:
                root = find((ia, i))
                if root in done:
                    continue
                done.add(root)
                mem = groups[root]
                us = [float((inst[m].P[(e + q) % len(inst[m].P)] - a) @ T[i]) for m, e in mem for q in (0, 1)]
                mid = a + 0.5 * k * Nn[i]
                add("shared", mid + min(us) * T[i], mid + max(us) * T[i], "centre", 0.0,
                    [{"part": inst[m].id, "edge": e} for m, e in mem], bodies, " + ".join(
                        dict.fromkeys(inst[m].id for m, _ in mem)))
            elif bevel == 0.0 and _on_boundary(a, b, S):
                warns.append({"code": "slab_edge_is_part_edge", "part": I.id, "edge": i,
                              "text": "edge {} of part {} lies on the slab outline: no cut is planned there, the "
                                      "slab edge becomes the part edge".format(i, I.id)})
            else:
                add("mitre" if bevel else "edge", a, b, "right", bevel, [{"part": I.id, "edge": i}], bodies, I.id)
    return cuts, rems, warns, refs


def cuts(layout, blade, rules) -> Tuple[List[SlabCut], List[Remainder]]:
    """The saw cuts of a layout and what they leave, part by part in the order of the placements, the cutouts of a
    part before its outline.

    Facing vertical edges exactly one kerf apart share one cut on the middle line ("shared"). Every other edge gets
    its own cut with the kerf on the waste side and every part as a keep-out body; a bevelled edge becomes a mitre
    cut. A vertical edge on the slab outline gets no cut. A sink cutout gets a straight cut on each side with the
    kerf inside; every corner stops short and leaves a remainder at each cut end, and a corner radius is listed as
    a `corner_radius` remainder (a saw cannot cut it). The first cut the blade cannot make is raised as its typed
    refusal (lithocam.bridgesaw: `blade_runout_exceeds_edge`, `blade_depth_limit`, `bed_too_thin`, `tilt_limit`).
    The layout is not validated here: `plan` does that first."""
    c, r, _, refs = _plan_cuts(_is(layout, Layout, "layout"), _is(blade, Blade, "blade"),
                               _is(rules, CutRules, "rules"))
    if refs:
        raise MachineRefused(refs[0])
    return c, r


# ---------------------------------------------------------------- order
def _policy(policy) -> str:
    if policy is None:
        raise _unset("policy")
    if policy not in POLICIES:
        raise _bad("policy", "be one of {}".format(", ".join(POLICIES)), value=repr(policy))
    return policy


def order(cuts, layout, policy) -> List[SlabCut]:
    """The cuts in the order of a named policy. Both are heuristics: the reading found no public rule (READING A5).

    `given`: the order of the list. `guillotine_first`: the cuts that run from slab edge to slab edge first, the
    longest first; then part by part, the cutouts of a part before its outline. The next part is the one with the
    least travel from where the blade stands, then the least head turn, then the order of the placements; the cuts
    inside a part follow the same rule. A shared cut is made with the first of its parts."""
    L = _is(layout, Layout, "layout")
    cuts = [_is(c, SlabCut, "cut") for c in cuts]
    if _policy(policy) == "given":
        return cuts
    out = sorted((c for c in cuts if c.edge_to_edge), key=lambda c: (-round(c.length, 6), c.id))
    rest = [c for c in cuts if not c.edge_to_edge]
    pos = None if not out else np.asarray(out[-1].passes[-1].end[:2])
    ang = None if not out else _dir(out[-1])

    def cost(c):
        travel = 0.0 if pos is None else float(np.hypot(*(np.asarray(c.passes[0].start[:2]) - pos)))
        turn = 0.0 if ang is None else abs((_dir(c) - ang + 90.0) % 180.0 - 90.0)
        return round(travel, 6), round(turn, 6)

    ids = [I.id for I in L.instances()]
    while rest:
        best = min(ids, key=lambda p: min([cost(c) for c in rest if _serves(c, p)], default=(math.inf, 0.0))
                   + (ids.index(p),))
        for cutout in (True, False):
            mine = [c for c in rest if _serves(c, best) and ("cutout" in c.serves[0]) == cutout]
            while mine:
                c = min(mine, key=lambda c: cost(c) + (c.id,))
                mine.remove(c)
                rest.remove(c)
                out.append(c)
                pos, ang = np.asarray(c.passes[-1].end[:2]), _dir(c)
        ids.remove(best)
    return out


def _dir(c: SlabCut) -> float:
    return math.degrees(math.atan2(c.b[1] - c.a[1], c.b[0] - c.a[0]))


def _serves(c: SlabCut, part: str) -> bool:
    return any(v["part"] == part for v in c.serves)


# ---------------------------------------------------------------- freed pieces
def _freed(layout: Layout, ordered: Sequence[SlabCut]):
    """(freed pieces, refusals, warnings). See `freed_pieces`."""
    mf = _engine()
    if mf is None:
        raise _refused("freed_not_checked", "the pieces that the cuts free cannot be checked: manifold3d (the 2D "
                       "boolean engine) is not installed. The plan is refused, not passed", package="manifold3d")
    inst = layout.instances()
    slab = _cs(mf, layout.slab.outline)
    region = [(I.id, _cs(mf, I.P), float(_cs(mf, I.P).area())) for I in inst]
    outline = {I.id: {c.id for c in ordered if "cutout" not in c.serves[0] and _serves(c, I.id)} for I in inst}
    made: set = set()
    removed = None
    pieces: List[dict] = []          # the freed pieces before the cut at hand
    freed: List[dict] = []
    refs: List[Refusal] = []
    warns: List[dict] = []
    for n, c in enumerate(ordered):
        top = _cs(mf, c.footprint["top"])
        for p in pieces:
            area = float((top ^ p["cs"]).area())
            if area <= AREA_TOL:
                continue
            if p["kind"] == "part":
                refs.append(refuse(
                    "loose_piece_cut", "cut {} runs through the piece that holds part {}, which the cuts up to cut {} "
                    "have freed: a loose piece would be sawn".format(c.id, ", ".join(p["parts"]), p["after_cut"]),
                    cut=c.id, order=n, parts=p["parts"],
                    freed_after_cut=p["after_cut"], overlap_mm2=area, limit=AREA_TOL))
            else:
                warns.append({"code": "freed_waste_cut", "cut": c.id, "order": n, "freed_after_cut": p["after_cut"],
                              "overlap_mm2": area,
                              "text": "cut {} runs through waste that cut {} freed; an operator stop before it "
                                      "lets the piece be taken away".format(c.id, p["after_cut"])})
        bottom = _cs(mf, c.footprint["bottom"])
        removed = bottom if removed is None else removed + bottom
        made.add(c.id)
        comps = (slab - removed).decompose()
        now: List[dict] = []
        if len(comps) >= 2:
            for q in comps:
                area = float(q.area())
                if area <= AREA_TOL:
                    continue
                held = [pid for pid, cs, a in region if float((q ^ cs).area()) > 0.5 * a]
                if held and not all(outline[pid] <= made for pid in held):
                    continue                                   # stock: parts in it still wait for outline cuts
                kind = "part" if held else "waste"
                old = next((p for p in pieces if p["kind"] == kind and float((q ^ p["cs"]).area()) > 0.5 * area),
                           None)
                if old is not None:
                    now.append(dict(old, cs=q))
                    continue
                ring = max(q.to_polygons(), key=lambda r: abs(float(np.sum(
                    r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1]))))
                ring = np.round(np.asarray(ring, dtype=float), 6)
                ring = np.roll(ring, -int(np.lexsort((ring[:, 1], ring[:, 0]))[0]), axis=0)
                piece = {"after_cut": c.id, "order": n, "kind": kind, "parts": held, "area_mm2": round(area, 6),
                         "outline": ring.tolist()}
                freed.append(piece)
                now.append(dict(piece, cs=q))
        pieces = now
    return freed, refs, warns


def freed_pieces(layout, ordered) -> List[dict]:
    """The pieces that the cuts free, in the order they come free: {"after_cut", "order", "kind", "parts",
    "area_mm2", "outline"}.

    After each cut the slab less the through-cut kerf strips (`SlabCut.footprint["bottom"]`) is split into pieces
    by 2D booleans (manifold3d CrossSection). Once the slab is in two or more pieces, a piece that holds parts whose
    outline cuts are all made is a freed "part" (it may still hang on a remainder and carry waste), and a piece
    that holds no part is freed "waste". A piece that holds a part with outline cuts still to come is stock and is
    not listed. Without manifold3d this is refused (`freed_not_checked`); it is never skipped."""
    return _freed(_is(layout, Layout, "layout"), [_is(c, SlabCut, "cut") for c in ordered])[0]


# ---------------------------------------------------------------- plan
def plan(layout, blade, rules, chain, policy, given_order=None) -> SlabPlan:
    """The slab plan: the layout is validated, the cuts are built and ordered by `policy`, the freed pieces are
    checked and the cuts are put on the machine (lithocam.bridgesaw.sequence).

    The plan is returned in every case. `SlabPlan.refusals` says why it may not be posted: the refusals of
    `validate_layout`, of the cut primitives, `freed_not_checked` without manifold3d, `loose_piece_cut` for a cut
    through a freed part, and the machine's (`travel_limit`, `c_windup_limit`, `tilt_limit`, `collision`). Every
    remainder is in `SlabPlan.remainders` and in `summary()`. Inputs that cannot be read raise.
    `given_order` (policy `given` only): the caller's order, as the numbers of the cuts that `cuts` returns, each
    once; None keeps the order `cuts` builds. The plan numbers its cuts in the order they are made, from 1."""
    L, blade, rules = _is(layout, Layout, "layout"), _is(blade, Blade, "blade"), _is(rules, CutRules, "rules")
    chain = _is(chain, Chain, "chain")
    out = SlabPlan(L, [], [], [], [], [], blade, rules, _policy(policy), chain.id)
    if given_order is not None and out.policy != "given":
        raise MachineError("given_order belongs to the policy given, not to {}".format(out.policy))
    out.refusals += validate_layout(L, blade.kerf)
    if out.refusals:
        return out
    out.cuts, out.remainders, out.warnings, refs = _plan_cuts(L, blade, rules)
    out.refusals += refs
    if out.refusals:
        return out                                 # the cuts that could be built stay in the plan, as built
    if given_order is not None:
        by = {c.id: c for c in out.cuts}
        want = list(given_order)
        if any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) for i in want) or \
                sorted(want) != sorted(by):
            raise _bad("given_order", "name every cut once (the numbers 1 to {} of the cuts that slabplan.cuts "
                       "returns)".format(len(by)), value=repr(want))
        out.cuts = [by[int(i)] for i in want]
    out.cuts = order(out.cuts, L, out.policy)
    # the cuts are numbered in the order they are made: SlabCut.id is the place in the order, from 1
    new = {c.id: i + 1 for i, c in enumerate(out.cuts)}
    for c in out.cuts:
        c.id = new[c.id]
        c.passes = [replace(p, edge=c.id) for p in c.passes]
    out.remainders = sorted((r if r.cut_id is None else replace(r, cut_id=new[r.cut_id]) for r in out.remainders),
                            key=lambda r: (r.cut_id is None, r.cut_id or 0, r.end))
    for c in out.cuts:
        for di, D in enumerate(L.slab.defects):
            if _overlap(_np(c.footprint["top"]), _np(D))[0]:
                out.warnings.append({"code": "cut_through_defect", "cut": c.id, "defect": di,
                                     "text": "cut {} runs through defect {} of the slab".format(c.id, di)})
    try:
        out.freed, refs, warns = _freed(L, out.cuts)
    except MachineRefused as e:
        out.refusals.append(e.refusal)
        return out
    out.refusals += refs
    out.warnings += warns
    if out.refusals or not out.cuts:
        return out
    try:
        seq = bs.sequence(chain, [p for c in out.cuts for p in c.passes], rules)
    except MachineRefused as e:
        out.refusals.append(e.refusal)
        return out
    i = 0
    for c in out.cuts:
        c.axis = seq[i:i + len(c.passes)]
        i += len(c.passes)
    return out


def to_records(plan, chain, work_frame, operator_stops: bool = False) -> List[post.Rec]:
    """The record stream of a plan for lithocam.post (lithocam.bridgesaw.records). A refused plan is not posted: its
    first refusal is raised. `operator_stops`: True adds a stop before every cut that runs through freed waste
    (the warnings `freed_waste_cut`): after the rise to the safe height the spindle and the water go off, the
    program waits for the operator, and both come on again."""
    P = _is(plan, SlabPlan, "plan")
    chain = _is(chain, Chain, "chain")
    if P.refusals:
        raise MachineRefused(P.refusals[0])
    if not P.ok:
        raise MachineError("the plan holds no cut that was put on a machine: nothing to post")
    if chain.id != P.machine:
        raise MachineError("the plan was made for machine {}, not for {}".format(P.machine, chain.id))
    if not isinstance(operator_stops, bool):
        raise _bad("operator_stops", "be true or false", value=repr(operator_stops))
    recs = bs.records(chain, P.axis_cuts(), P.blade, P.rules, work_frame)
    if not operator_stops:
        return recs
    stops = {}
    for w in P.warnings:
        if w["code"] == "freed_waste_cut":
            c = next(c for c in P.cuts if c.id == w["cut"])
            if c.axis[0].approach and c.axis[0].approach[0][0] == "rise":
                stops.setdefault(c.axis[0].index, w["text"])
    out: List[post.Rec] = []
    wait = None
    for r in recs:
        out.append(r)
        if r.kind == "comment":
            i = next((i for i in stops if str(r.data.get("text", "")).startswith("cut {}:".format(i))), None)
            wait = stops.pop(i) if i is not None else wait
        elif r.kind == "movel" and wait is not None:
            out += [post.Rec("spindle", {"rpm": 0.0, "on": False}), post.Rec("water", {"on": False}),
                    post.Rec("pause", {"seconds": -1, "text": "Operator stop: take the freed waste away. " + wait}),
                    post.Rec("spindle", {"rpm": P.rules.rpm, "on": True}), post.Rec("water", {"on": True})]
            wait = None
    return out


@dataclass
class Posted:
    """A posted plan: the program `texts`, the `records`, read-back 1 (`first`, lithocam.post.compare_gcode) and
    read-back 2 (`second`, lithocam.bridgesaw.readback)."""
    texts: List[str]
    records: List[post.Rec]
    first: object
    second: object

    @property
    def ok(self) -> bool:
        return bool(self.first.ok and self.second.ok)


def post_checked(plan, machine, work_frame=None, operator_stops: bool = False) -> Posted:
    """The plan posted for a machine file (kinematics chain) and read back twice through stage A. `machine`: the
    path of the file, its object or a post.MillMachine. Both verdicts are in the result; nothing is hidden when one
    fails."""
    mc = bs._machine(machine)
    recs = to_records(plan, Chain.from_dict(mc.chain), work_frame, operator_stops)
    texts = post.write_gcode(recs, mc, work_frame=work_frame)
    return Posted(texts, recs, post.compare_gcode(recs, texts, mc, work_frame=work_frame, account=True),
                  bs.readback(texts, mc, plan.axis_cuts(), work_frame))


# ---------------------------------------------------------------- job file
def load_job(path) -> dict:
    """A slab job file (schema lithocam.slab_job/1): {"layout", "blade", "rules", "policy", "machine"}.

    The file holds `slab`, `parts`, `layout` ({"placements"} or {"nest": true, "gap"}), `blade`, `rules`, `policy`
    and `machine` (a path, relative to the file). `slab`, every part, `layout`, `blade` and `rules` carry a
    `source` text that says where their numbers come from; one without it is refused (`value_unset`). Unknown
    fields are refused."""
    path = Path(path)
    d = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(d, Mapping) or d.get("schema") != JOB_SCHEMA:
        raise MachineError("{} is not a slab job (schema {})".format(path, JOB_SCHEMA))
    known = {"schema", "placeholder", "note", "slab", "parts", "layout", "blade", "rules", "policy", "machine"}
    bad = sorted(set(d) - known)
    if bad:
        raise MachineError("unknown slab job field(s): {}".format(bad))

    def sourced(name, obj):
        if not isinstance(obj, Mapping):
            raise _unset("job " + name)
        if not isinstance(obj.get("source"), str) or not obj["source"].strip():
            raise _refused("value_unset", "job {} has no source text: every value of a job says where it comes "
                           "from".format(name), where="job {} source".format(name), value="source")
        return {k: v for k, v in obj.items() if k != "source"}

    for name in ("slab", "parts", "layout", "blade", "rules", "policy", "machine"):
        if d.get(name) is None:
            raise _unset("job " + name)
    lay = sourced("layout", d["layout"])
    bad = sorted(set(lay) - {"placements", "nest", "gap"})
    if bad:
        raise MachineError("unknown slab job layout field(s): {}".format(bad))
    slab = Slab.from_dict(sourced("slab", d["slab"]))
    parts = [PartSpec.from_dict(sourced("part {}".format(i), p)) for i, p in enumerate(d["parts"])]
    pls = None if lay.get("placements") is None else [Placement.from_dict(p) for p in lay["placements"]]
    return {"layout": layout(slab, parts, pls, lay.get("gap"), lay.get("nest", False)),
            "blade": Blade.from_dict(sourced("blade", d["blade"])),
            "rules": CutRules.from_dict(sourced("rules", d["rules"])), "policy": _policy(d["policy"]),
            "machine": (path.parent / _text(d["machine"], "job machine")).resolve()}


# ---------------------------------------------------------------- picture
def picture(plan, path, width: int = 1800) -> Path:
    """The plan as a PNG for a check by eye: the slab, its defects, the parts and cutouts, the kerf strips (pale:
    where the blade touches the slab top; dark: where the cut goes through), the number of each cut in the order,
    every remainder (R1, R2, ... as in `summary`) and the freed pieces. Drawn with PySide6 (QPainter on an image,
    no window), as the other pictures of lithocam. The picture shows the plan; it checks nothing."""
    import os  # noqa: PLC0415
    import sys  # noqa: PLC0415
    P = _is(plan, SlabPlan, "plan")
    if sys.platform == "win32":                    # the offscreen plug-in reads fonts only from here on Windows
        os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from PySide6 import QtCore, QtGui  # noqa: PLC0415
    except ImportError as e:
        raise ImportError("lithocam.slabplan.picture needs PySide6 ({}); the plan and its JSON do not".format(e))
    app = QtGui.QGuiApplication.instance() or QtGui.QGuiApplication(["lithocam-slabplan"])
    Qt, C = QtCore.Qt, QtGui.QColor
    inst = P.layout.instances()
    S = _np(P.layout.slab.outline)
    pts = np.vstack([S] + [np.asarray(c.footprint["top"]) for c in P.cuts])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    panel, m, head = 560, 50, 70
    s = (width - panel - 2 * m) / (hi[0] - lo[0])
    rows = 16 + len(P.remainders) + len(P.freed) + len(P.refusals) + min(len(P.warnings), 12)
    H = int(max((hi[1] - lo[1]) * s + head + 2 * m, 60 + 17 * rows))
    img = QtGui.QImage(width, H, QtGui.QImage.Format_ARGB32)
    img.fill(C(255, 255, 255))
    g = QtGui.QPainter(img)
    g.setRenderHint(QtGui.QPainter.Antialiasing)

    def xy(p):
        return QtCore.QPointF(m + (p[0] - lo[0]) * s, head + m + (hi[1] - p[1]) * s)

    def poly(ring, fill=None, pen=None, width_px=1.0, dash=False, pattern=None):
        q = QtGui.QPen(C(*pen), width_px) if pen else QtGui.QPen(Qt.NoPen)
        if dash:
            q.setStyle(Qt.DashLine)
        g.setPen(q)
        g.setBrush(QtGui.QBrush(C(*fill), pattern or Qt.SolidPattern) if fill else QtGui.QBrush(Qt.NoBrush))
        g.drawPolygon(QtGui.QPolygonF([xy(p) for p in ring]))

    def text(x, y, t, size=9, bold=False, colour=(0, 0, 0)):
        f = QtGui.QFont("Arial", size)
        f.setBold(bold)
        g.setFont(f)
        g.setPen(C(*colour))
        g.drawText(QtCore.QPointF(x, y), t)

    def tag(p, t, colour, back=(255, 255, 255)):
        f = QtGui.QFont("Arial", 8)
        f.setBold(True)
        g.setFont(f)
        w = g.fontMetrics().horizontalAdvance(t) + 6
        r = QtCore.QRectF(p.x() - w / 2, p.y() - 8, w, 16)
        g.setPen(QtGui.QPen(C(*colour), 1.0))
        g.setBrush(C(*back))
        g.drawRoundedRect(r, 4, 4)
        g.drawText(r, Qt.AlignCenter, t)

    poly(S, fill=(236, 231, 220), pen=(60, 60, 60), width_px=1.5)
    for f in P.freed:
        if f["kind"] == "waste":
            poly(f["outline"], fill=(120, 120, 120), pattern=Qt.BDiagPattern)
    for I in inst:
        poly(I.P, fill=(198, 219, 245), pen=(30, 70, 140), width_px=1.2)
        for co in I.cutouts:
            poly(co["rounded"], fill=(255, 255, 255), pen=(30, 70, 140), dash=True)
    for f in P.freed:
        if f["kind"] == "part":
            poly(f["outline"], pen=(0, 140, 60), width_px=2.2, dash=True)
    for D in P.layout.slab.defects:
        poly(D, fill=(200, 30, 30), pen=(200, 30, 30), pattern=Qt.DiagCrossPattern)
    for c in P.cuts:
        poly(c.footprint["top"], fill=(255, 150, 0, 110))
    for c in P.cuts:
        poly(c.footprint["bottom"], fill=(190, 40, 0), pen=(190, 40, 0), width_px=0.6)
    for n, r in enumerate(P.remainders):
        v = xy(r.vertex)
        c = next((c for c in P.cuts if c.id == r.cut_id), None)
        if c is not None:
            t = (np.asarray(c.b) - np.asarray(c.a)) / c.length * (1.0 if r.end == "a" else -1.0)
            g.setPen(QtGui.QPen(C(210, 0, 160), 4.0))
            g.drawLine(v, xy(np.asarray(r.vertex) + r.length_mm * t))
        g.setPen(QtGui.QPen(C(210, 0, 160), 1.5))
        g.setBrush(C(255, 255, 255))
        g.drawEllipse(v, 4.5, 4.5)
    for I in inst:                                 # a mitred edge: a purple line just inside the part
        _, _, Nn = ds._edge_frames(I.P)
        for i in np.nonzero(I.bevels)[0]:
            g.setPen(QtGui.QPen(C(120, 40, 160), 3.0))
            g.drawLine(xy(I.P[i] - 4.0 / s * Nn[i]), xy(I.P[(i + 1) % len(I.P)] - 4.0 / s * Nn[i]))
    for c in P.cuts:
        a, b = np.asarray(c.a), np.asarray(c.b)
        t = (b - a) / c.length
        nrm = np.array([t[1], -t[0]]) * (-1.0 if c.side == "left" else 1.0)
        p = xy(a + 0.42 * (b - a))
        tag(QtCore.QPointF(p.x() + 13 * nrm[0], p.y() - 13 * nrm[1]), str(c.id), (150, 30, 0))
    holes = [co["outline"] for I in inst for co in I.cutouts]
    for n, r in enumerate(P.remainders):
        v = xy(r.vertex)
        c = next((c for c in P.cuts if c.id == r.cut_id), None)
        if c is not None:                          # a cut end: the label stands beyond the end of the cut
            off = (np.asarray(c.a) - np.asarray(c.b)) / c.length * (1.0 if r.end == "a" else -1.0)
        else:                                      # a corner radius: the label stands inside the cutout
            H0 = min(holes, key=lambda h: float(np.abs(_sd(h, [r.vertex])[0])))
            off = H0.mean(axis=0) - np.asarray(r.vertex)
            off = 1.6 * off / max(float(np.hypot(*off)), 1e-9)
        tag(QtCore.QPointF(v.x() + 20 * off[0], v.y() - 16 * off[1]), "R{}".format(n + 1), (210, 0, 160),
            (255, 240, 250))
    marks = np.array([r.vertex for r in P.remainders] or [[math.inf, math.inf]])
    for I in inst:                                 # the part name: inside the part, clear of cutouts and remainders
        px, py = I.P[:, 0], I.P[:, 1]
        cr = px * np.roll(py, -1) - np.roll(px, -1) * py
        ip = _interior_point(I.P)
        cand = [np.array([float(np.sum((px + np.roll(px, -1)) * cr) / (3.0 * cr.sum())),
                          float(np.sum((py + np.roll(py, -1)) * cr) / (3.0 * cr.sum()))]), ip,
                np.array([I.P[:, 0].min() + 0.1 * (ip[0] - I.P[:, 0].min()) * 2.0, ip[1]])]
        cand = [q for q in cand if _sd(I.P, [q])[0] < 0.0 and all(_sd(co["outline"], [q])[0] > 0.0
                                                                  for co in I.cutouts)] or [ip]
        ctr = xy(max(cand, key=lambda q: float(np.hypot(*(marks - q).T).min())))
        text(ctr.x() - 4.5 * len(I.id), ctr.y() + 5, I.id, 11, True, (20, 50, 110))
    # the frame, the scale and the title
    bar = 10.0 ** math.floor(math.log10(0.25 * (hi[0] - lo[0])))
    bar = next(bar * f for f in (5, 2, 1) if bar * f <= 0.25 * (hi[0] - lo[0]))
    y0 = H - 18
    g.setPen(QtGui.QPen(C(0, 0, 0), 2.0))
    g.drawLine(QtCore.QPointF(m, y0), QtCore.QPointF(m + bar * s, y0))
    text(m + bar * s + 8, y0 + 4, "{:g} mm (work frame: x to the right, y up)".format(bar))
    text(m, 26, "Slab plan: {}, policy {}, machine {}, blade {}".format(
        "PLANNED" if P.ok else "REFUSED", P.policy, P.machine, P.blade.tool_id), 13, True,
        (0, 110, 50) if P.ok else (200, 0, 0))
    text(m, 46, "Simulation only. EXAMPLE values unless the job says otherwise. The cut order, plunge and overcut are "
                "named heuristics; a fabricator's review is pending.", 9)
    text(m, 62, "{} cuts, {} passes, {} remainders, {} freed pieces, {} warnings, {} refusals".format(
        len(P.cuts), sum(len(c.passes) for c in P.cuts), len(P.remainders), len(P.freed), len(P.warnings),
        len(P.refusals)), 9)
    x, y = width - panel + 10, head
    for colour, label in (((198, 219, 245), "part (purple edge: a mitre; dashed inside: a cutout)"),
                          ((255, 200, 120), "kerf where the blade touches the slab top"),
                          ((190, 40, 0), "kerf cut through at the underside; boxed number: place in the cut order"),
                          ((210, 0, 160), "remainder: stone left for a follow-up tool (length at the underside)"),
                          ((0, 140, 60), "freed part (dashed outline)"), ((150, 150, 150), "freed waste (hatched)"),
                          ((200, 30, 30), "slab defect")):
        g.setPen(Qt.NoPen)
        g.setBrush(C(*colour))
        g.drawRect(QtCore.QRectF(x, y - 9, 14, 10))
        text(x + 20, y, label, 8)
        y += 15
    y += 8
    text(x, y, "Remainders ({}): every one is listed".format(len(P.remainders)), 9, True)
    for n, r in enumerate(P.remainders):
        y += 15
        text(x, y, "R{} {} ({}, {}): {} mm bottom, {} mm top{}".format(
            n + 1, r.kind, _g(round(r.vertex[0], 1)), _g(round(r.vertex[1], 1)), _g(round(r.length_mm, 2)),
            _g(round(r.top_mm, 2)), "" if r.cut_id is None else ", cut {} end {}".format(
                r.cut_id, r.end)), 8)
    y += 22
    text(x, y, "Freed pieces ({})".format(len(P.freed)), 9, True)
    for f in P.freed:
        y += 15
        text(x, y, "after cut {}: {} {} ({} mm2)".format(f["after_cut"], f["kind"], ", ".join(f["parts"]),
                                                         _g(round(f["area_mm2"], 0))), 8)
    y += 22
    text(x, y, "Warnings ({}) and refusals ({})".format(len(P.warnings), len(P.refusals)), 9, True)
    for r in P.refusals:
        y += 15
        text(x, y, "{}: {}".format(r.code, r.reason)[:92], 8, False, (200, 0, 0))
    for w in P.warnings[:12]:
        y += 15
        text(x, y, "{}: {}".format(w["code"], w["text"])[:92], 8)
    g.end()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not img.save(str(path), "PNG"):
        raise OSError("the picture could not be written to {}".format(path))
    picture._app = app                             # one application per process: it is kept alive
    return path
