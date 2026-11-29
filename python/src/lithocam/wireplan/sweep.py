# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Swept volume of the bow frame along a whole wire cut, its test against the stone, the table and the pedestal, and
the rough-cut-needed test.

    bodies = bodies_from_parts(wire_tool_parts(...), scale, pulley_segments)   # {name: points in the tool0 frame}
    sw = sample_sweep(poses, bodies, max_step)              # poses: tool0 in the part frame (model units), per ruling
    vol = rotational_volume(stock_points, axis_point, axis_dir, base_height)
    v = sweep_check(sw, vol, stone_sdf, fixture_sdf, rules)  # per body: (a) rotational volume, (b) hulls
    rc = rough_cut_needed(sw, stone_sdf, part_sdf, rules)

Two forms (the safety volume of a piece in the method source, docs/WIRE_PIPELINE.md, used for the bow frame):
  (a) rotational volume: a cylinder about the table axis from the table top to the top of the stock, with a half dome
      of the same radius on top; it contains the stock (radius = the largest distance of a stock point from the
      axis). Its signed distance is exact. A frame body whose swept hull is clear of it cannot touch the stock: the
      fast first test.
  (b) convex hulls of each frame body sampled along the cut: one hull per body over the whole cut (conservative; for
      long, nearly straight cuts), and one hull per body per pair of neighbouring samples (their union follows a
      turning cut). Each hull is tested against the stone present, the table and the pedestal as signed distance
      functions (lithocam.wireplan.hull.hull_vs_sdf proof rule).

Sampling rule (stated and tested): between two neighbouring poses the frame moves as the robot's linear move, the
position linearly and the orientation by the shortest rotation at a constant rate. The step is split into m parts so
that no body point moves more than `max_step` in one part (m = ceil((|dc| + theta rho) / max_step), rho the largest
distance of a body point from the tool0 origin). A body point then stays within delta = rho (1 - cos(theta / 2m)) of
the chord between its two sample positions, so the body swept between two samples lies inside the hull of the body at
both samples grown by delta (a body is the convex hull of its points). Every hull test adds delta to the clearance.
The test `test_wireplan_sweep` checks that each hull contains every sampled frame point.

Bodies are convex point sets in the tool0 frame (boxes by their corners; pulleys by rim points, which the caller
samples: a pulley polygon of k sides lies inside its circle, by at most r (1 - cos(pi / k))). What it is not: a test
of the wire itself (the wire is in the cut by design), of the robot arm (the cell's collision check), or of motion
between cuts.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._common import apply, unit, union_sdf
from .hull import Hull, SdfVerdict, convex_hull, hull_vs_sdf


@dataclass
class SweepRules:
    """max_step: largest move of a body point between samples; clearance: required gap between frame and stone,
    table or pedestal; grid_step, min_grid_step: hull test grid (lithocam.wireplan.hull). Model units; all set by
    the caller."""
    max_step: float
    clearance: float
    grid_step: float
    min_grid_step: float

    def __post_init__(self):
        if not self.max_step > 0 or self.clearance < 0 or not self.grid_step > 0 or not self.min_grid_step > 0:
            raise ValueError("SweepRules: max_step > 0, clearance >= 0, grid_step > 0, min_grid_step > 0")


def bodies_from_parts(parts, scale: float, pulley_segments: int, skip: Sequence[str] = ()) -> Dict[str, np.ndarray]:
    """Point sets of the frame bodies from [(name, kind, size, xyz, rpy)] (cells/make_cells.py wire_tool_parts:
    kind box with size (x, y, z) or cylinder with (radius, length); rpy in radians, applied as roll, pitch, yaw about
    fixed x, y, z), scaled by `scale` (metres to model units). A cylinder becomes two rim polygons of
    `pulley_segments` sides; its true rim bulges past them by r (1 - cos(pi / pulley_segments))."""
    out = {}
    for name, kind, size, xyz, rpy in parts:
        if name in skip:
            continue
        r, p, y = rpy
        Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
        Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
        Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
        R = Rz @ Ry @ Rx
        if kind == "box":
            sx, sy, sz = size
            P = np.array([[a * sx / 2, b * sy / 2, c * sz / 2] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])
        else:
            rad, ln = size
            th = 2 * math.pi * np.arange(pulley_segments) / pulley_segments
            ring = np.c_[rad * np.cos(th), rad * np.sin(th), np.zeros(pulley_segments)]
            P = np.vstack([ring + [0, 0, -ln / 2], ring + [0, 0, ln / 2]])
        out[name] = (P @ R.T + np.asarray(xyz, float)) * scale
    return out


def surface_points(P, step: float) -> np.ndarray:
    """Points on the hull surface of a convex body given by points P, at most `step` apart along each triangle's
    edges (a sampling for quick tests; the hull tests are the proof)."""
    h = convex_hull(np.asarray(P, float))
    out = [h.points[h.vertices]]
    for tri in h.points[h.triangles]:
        # from the corner opposite the longest edge, each of its two edges at most `step` per division
        e = [np.linalg.norm(tri[(k + 1) % 3] - tri[(k + 2) % 3]) for k in range(3)]
        k = int(np.argmax(e))
        a, b, c = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]
        n1 = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        n2 = max(1, int(math.ceil(np.linalg.norm(c - a) / step)))
        i, j = np.meshgrid(np.arange(n1 + 1), np.arange(n2 + 1), indexing="ij")
        keep = (i / n1 + j / n2) <= 1 + 1e-12
        s, t = (i[keep] / n1)[:, None], (j[keep] / n2)[:, None]
        out.append(a + s * (b - a) + t * (c - a))
    return np.unique(np.round(np.vstack(out), 9), axis=0)


def _slerp_steps(R0, R1):
    """(axis, angle) of R1 R0^T."""
    M = R1 @ R0.T
    c = (np.trace(M) - 1) / 2
    ang = math.acos(min(1.0, max(-1.0, c)))
    if ang < 1e-12:
        return np.array([0.0, 0.0, 1.0]), 0.0
    if math.pi - ang < 1e-6:
        w, V = np.linalg.eigh((M + M.T) / 2)
        return V[:, np.argmax(w)], ang
    ax = np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]]) / (2 * math.sin(ang))
    return ax, ang


@dataclass
class Sweep:
    poses: List[np.ndarray]                     # sampled tool0 poses (part frame, model units)
    owner: List[int]                            # per sample: the step (between two given poses) it ends, -1 a start
    bodies: Dict[str, np.ndarray]               # tool0 frame points
    points: Dict[str, np.ndarray]               # name -> (n_samples, k, 3) sampled body points (part frame)
    delta: float                                # chord deviation bound between samples
    rho: float
    param: List[float] = field(default_factory=list)    # per sample: index along the given poses (fractional)
    missing: int = 0                            # given poses that are None (no reach): never bridged
    segments: List[Tuple[int, int]] = field(default_factory=list)      # (first, last) given pose index per run
    steps: List[Tuple[int, int]] = field(default_factory=list)         # (first, last) sample index per step


def sample_sweep(poses: Sequence[Optional[np.ndarray]], bodies: Dict[str, np.ndarray], max_step: float,
                 breaks: Sequence[int] = ()) -> Sweep:
    """Samples of the frame along the cut (see the sampling rule in the module text). The given poses are split into
    runs at a None (a ruling with no reach) and before each index in `breaks` (where the choice of roll and slide
    breaks): no motion is assumed between two runs (the wire is withdrawn there, or the cut is refused), so nothing
    between them is swept. A run of one pose is one sample."""
    if not max_step > 0:
        raise ValueError("state max_step > 0")
    if not any(p is not None for p in poses):
        raise ValueError("no pose to sweep")
    allp = np.vstack(list(bodies.values()))
    rho = float(np.max(np.linalg.norm(allp, axis=1)))
    brk = set(int(b) for b in breaks)
    runs, cur = [], []
    for i, p in enumerate(poses):
        if p is None or (i in brk and cur):
            if cur:
                runs.append(cur)
            cur = []
        if p is not None:
            cur.append(i)
    if cur:
        runs.append(cur)
    out, owner, param, steps = [], [], [], []
    delta = 0.0
    for run in runs:
        T0 = np.asarray(poses[run[0]], float)
        out.append(T0)
        owner.append(-1)
        param.append(float(run[0]))
        for i0, i1 in zip(run, run[1:]):
            A, B = np.asarray(poses[i0], float), np.asarray(poses[i1], float)
            ax, ang = _slerp_steps(A[:3, :3], B[:3, :3])
            dc = float(np.linalg.norm(B[:3, 3] - A[:3, 3]))
            m = max(1, int(math.ceil((dc + ang * rho) / max_step)))
            delta = max(delta, rho * (1 - math.cos(ang / (2 * m))))
            first = len(out) - 1
            K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            for j in range(1, m + 1):
                t = j / m
                S = np.eye(4)
                c, sn = math.cos(ang * t), math.sin(ang * t)
                S[:3, :3] = (np.eye(3) + sn * K + (1 - c) * (K @ K)) @ A[:3, :3]
                S[:3, 3] = A[:3, 3] + t * (B[:3, 3] - A[:3, 3])
                out.append(S)
                owner.append(len(steps))
                param.append(i0 + t * (i1 - i0))
            steps.append((first, len(out) - 1))
    pts = {n: np.stack([apply(S, P) for S in out]) for n, P in bodies.items()}
    return Sweep(out, owner, bodies, pts, delta, rho, param, sum(p is None for p in poses),
                 [(r[0], r[-1]) for r in runs], steps)


@dataclass
class RotVolume:
    """Cylinder about the table axis with a half dome of the same radius on top (part frame, model units)."""
    point: np.ndarray            # on the axis, at the base height
    axis: np.ndarray             # unit, up
    radius: float
    height: float                # cylinder height above `point`; the dome sits on top

    def sdf(self, P) -> np.ndarray:
        P = np.atleast_2d(np.asarray(P, float))
        w = P - self.point
        z = w @ self.axis
        r = np.linalg.norm(w - z[:, None] * self.axis, axis=1)
        dr, dz = r - self.radius, -z
        # at or below the cylinder top the nearest boundary is the side wall or the bottom (the dome's equator is the
        # top of the side wall); above it, the dome's sphere
        cyl = np.minimum(np.maximum(dr, dz), 0.0) + np.hypot(np.maximum(dr, 0.0), np.maximum(dz, 0.0))
        dome = np.hypot(r, z - self.height) - self.radius
        return np.where(z > self.height, dome, cyl)


def rotational_volume(stock_points, axis_point, axis_dir, base_height: float) -> RotVolume:
    """The rotational volume of a stock given by points (a box by its corners, a mesh by its vertices) about the
    table axis, from base_height (along the axis, through axis_point) to the top of the stock, plus the dome."""
    P = np.asarray(stock_points, float).reshape(-1, 3)
    a = unit(axis_dir)
    p0 = np.asarray(axis_point, float)
    z = (P - p0) @ a
    r = np.linalg.norm((P - p0) - z[:, None] * a, axis=1)
    base = p0 + a * base_height
    return RotVolume(base, a, float(r.max()), float(max(z.max() - base_height, 0.0)))


@dataclass
class BodyVerdict:
    body: str
    rot_volume: str                  # clear | not clear (of the rotational volume, whole-cut hull)
    whole_cut: str                   # clear | contact | uncertain | skipped (whole-cut hull against the SDF)
    segments_hit: List[int] = field(default_factory=list)    # ruling segments whose hull is not clear
    min_sdf: float = math.inf
    contact_points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)), repr=False)


@dataclass
class SweepVerdict:
    clear: bool
    delta: float
    samples: int
    bodies: List[BodyVerdict]
    hulls: Dict[str, Hull] = field(default_factory=dict, repr=False)      # whole-cut hull per body
    missing: int = 0

    def to_dict(self) -> Dict[str, object]:
        from ._common import jsonable
        return jsonable({"clear": self.clear, "delta": self.delta, "samples": self.samples, "missing": self.missing,
                         "bodies": [{"body": b.body, "rot_volume": b.rot_volume, "whole_cut": b.whole_cut,
                                     "segments_hit": b.segments_hit, "min_sdf": b.min_sdf,
                                     "contacts": int(len(b.contact_points))} for b in self.bodies]})


def _pieces(sw: Sweep):
    """Sample index sets whose hull covers the frame's motion: each step (its start sample and its samples), and
    each run of a single pose (that sample alone)."""
    out = [list(range(a, b + 1)) for a, b in sw.steps]
    covered = {i for a, b in sw.steps for i in range(a, b + 1)}
    out += [[i] for i in range(len(sw.poses)) if i not in covered]
    return out


def sweep_check(sw: Sweep, vol: Optional[RotVolume], stone_sdf: Optional[Callable], fixture_sdf: Optional[Callable],
                rules: SweepRules) -> SweepVerdict:
    """Per frame body: its whole-cut hull against the rotational volume (a); when not clear, the whole-cut hull and
    then each step's hull (one sample alone for a run of one pose) against the stone, table and pedestal (b).
    fixture_sdf: the table and pedestal (union). Clear only when every piece is clear and no pose is missing."""
    sdf = union_sdf(stone_sdf, fixture_sdf)
    cl = rules.clearance + sw.delta
    out, hulls = [], {}
    pieces = _pieces(sw)
    for name, P in sw.points.items():
        h = convex_hull(P.reshape(-1, 3))
        hulls[name] = h
        bv = BodyVerdict(name, "skipped", "skipped")
        if vol is not None:
            v = hull_vs_sdf(h, vol.sdf, cl, rules.grid_step, rules.min_grid_step)
            bv.rot_volume = "clear" if v.verdict == "clear" else "not clear"
            if v.verdict == "clear" and fixture_sdf is None:
                out.append(bv)
                continue
        if stone_sdf is None and fixture_sdf is None:
            out.append(bv)
            continue
        test = sdf if (vol is None or bv.rot_volume != "clear") else fixture_sdf
        v = hull_vs_sdf(h, test, cl, rules.grid_step, rules.min_grid_step)
        bv.whole_cut, bv.min_sdf = v.verdict, v.min_sdf
        if v.verdict != "clear":
            pts = []
            for k, idx in enumerate(pieces):
                seg = convex_hull(P[idx].reshape(-1, 3))
                sv = hull_vs_sdf(seg, test, cl, rules.grid_step, rules.min_grid_step)
                if sv.verdict != "clear":
                    bv.segments_hit.append(k)
                    bv.min_sdf = min(bv.min_sdf, sv.min_sdf)
                    pts.append(sv.contact_points)
            bv.contact_points = np.vstack(pts) if pts else np.zeros((0, 3))
        out.append(bv)
    clear = all(not b.segments_hit for b in out) and sw.missing == 0
    return SweepVerdict(clear, sw.delta, len(sw.poses), out, hulls, sw.missing)


def chord_sag(poses: Sequence[Optional[np.ndarray]], bow_mm, part_sdf: Callable, wire_radius: float,
              sag_tol: float, step: float, breaks: Sequence[int] = ()) -> Dict[str, object]:
    """The wire between ruling samples. Rulings are samples of the face; between two of them the robot's linear move
    carries the wire on a chord that can sag into a convex face. Rule: the wire line is sampled along the motion so
    that its ends move at most `step` between samples (lithocam.wireplan.sweep.sample_sweep), and along its usable
    span every `step`; a point of the swept band lies within step sqrt(2) / 2 of a sample, so the wire keeps at least
    wire_radius - sag_tol from the part when every sample keeps wire_radius - sag_tol + step sqrt(2) / 2. The caller's
    step must leave that margin below sag_tol. bow_mm: (x_a, x_b, depth) of the usable wire in tool0, model units.
    part_sdf: a signed distance; with .capped_signed (lithocam.wireplan._common.mesh_sdf) the sign is taken
    only where the unsigned distance is small (the wire enters the part only by passing near its surface, and the
    samples are closer than that). Returns ok, the deepest shortfall (depth) and where (as a given pose index)."""
    margin = step * math.sqrt(2) / 2
    if not 0 <= sag_tol < wire_radius or not margin < sag_tol:
        raise ValueError("chord_sag: need 0 <= sag_tol < wire radius and step sqrt(2)/2 < sag_tol")
    return wire_band(poses, bow_mm, part_sdf, wire_radius - sag_tol + margin, step, breaks)


def wire_band(poses: Sequence[Optional[np.ndarray]], bow_mm, sdf: Callable, need: float, step: float,
              breaks: Sequence[int] = ()) -> Dict[str, object]:
    """The band the usable wire sweeps over the given poses (lead-in to lead-out), sampled as in chord_sag (ends
    moving at most `step`, every `step` along the wire), against a signed distance: ok when every sample keeps at
    least `need` (the caller adds its margin). Used for the part (chord_sag) and for the table and pedestal (the wire
    itself must not touch them: need = wire radius + step sqrt(2) / 2)."""
    xa, xb, dep = (float(v) for v in bow_mm)
    wire = {"wire": np.array([[xa, 0.0, dep], [xb, 0.0, dep], [xa, 1e-6, dep], [xb, 0.0, dep + 1e-6]])}
    sw = sample_sweep(poses, wire, step, breaks)
    n = max(2, int(math.ceil((xb - xa) / step)) + 1)
    u = np.linspace(0.0, 1.0, n)[None, :, None]
    W = sw.points["wire"]
    a, b = W[:, 0, :], W[:, 1, :]
    P = (a[:, None, :] + u * (b - a)[:, None, :]).reshape(-1, 3)
    owner = np.repeat(np.arange(len(W)), n)
    d = np.full(len(P), np.inf)
    box = getattr(sdf, "box", None)          # (lo, hi) of the body: a point farther than need from it passes
    near = np.ones(len(P), bool) if box is None else \
        np.all((P >= np.asarray(box[0]) - need - step) & (P <= np.asarray(box[1]) + need + step), axis=1)
    capped = getattr(sdf, "capped_signed", None)
    if near.any():
        d[near] = np.asarray(sdf(P[near]) if capped is None else capped(P[near], need + step), float)
    k = int(np.argmin(d))
    worst = float(d[k]) if np.isfinite(d[k]) else float("inf")
    return {"ok": bool(worst >= need), "depth": float(max(0.0, need - worst)), "least_distance": worst,
            "at_pose": float(sw.param[owner[k]]), "needed": need, "samples": len(sw.poses)}


@dataclass
class RoughCut:
    needed: bool
    hits_part: bool
    region_lo: Optional[List[float]]
    region_hi: Optional[List[float]]
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)), repr=False)
    reason: str = ""

    def to_dict(self) -> Dict[str, object]:
        return {"needed": self.needed, "hits_part": self.hits_part, "region_lo": self.region_lo,
                "region_hi": self.region_hi, "points": int(len(self.points)), "reason": self.reason}


def rough_cut_needed(sw: Sweep, stone_sdf: Callable, part_sdf: Optional[Callable], rules: SweepRules) -> RoughCut:
    """True, with the offending region, when a frame body's swept hulls (per segment) enter the stone present
    (within the clearance) only where the stone is waste: a rough cut made before could remove it. When a contact
    point lies within the clearance of the part, no rough cut helps (hits_part). part_sdf None: every contact counts
    as waste and the reason says the part was not given."""
    v = sweep_check(sw, None, stone_sdf, None, rules)
    pts = [b.contact_points for b in v.bodies if len(b.contact_points)]
    if not pts:
        return RoughCut(False, False, None, None, reason="the frame stays clear of the stone present")
    P = np.vstack(pts)
    P = P[np.asarray(stone_sdf(P)) <= rules.clearance + sw.delta]
    if not len(P):
        return RoughCut(False, False, None, None, reason="the frame stays clear of the stone present")
    hits = False
    note = ""
    if part_sdf is not None:
        hits = bool(np.any(np.asarray(part_sdf(P)) <= rules.clearance + sw.delta))
    else:
        note = "; the part was not given: every contact is taken as waste"
    lo, hi = P.min(axis=0).tolist(), P.max(axis=0).tolist()
    if hits:
        return RoughCut(False, True, lo, hi, P, "the frame would reach into the part: no rough cut helps; the cut "
                                                 "needs another table angle, roll or slide" + note)
    return RoughCut(True, False, lo, hi, P, "the frame enters waste stone between ({:.0f}, {:.0f}, {:.0f}) and "
                                           "({:.0f}, {:.0f}, {:.0f}): a rough cut before this one removes it".format(
                                               *lo, *hi) + note)
