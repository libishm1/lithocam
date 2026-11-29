# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported from Digital_pointing_machine (same author), relicensed under Apache-2.0 by the author.
"""Pointing and plunge roughing: the classical pointing-machine method as a toolpath.

A sculptor's pointing machine transfers points of a model into a block: at each point a needle is pushed in along a
fixed direction until it meets the model surface, and the block is drilled to that depth. The carver then removes the
stone between the drilled points down to the hole bottoms. The Digital Pointing Machine (src/App.tsx,
updateSnapping) does the same with a ray: from a point, along the carving direction, to the first hit; the distance
is the drill depth shown to the carver.

Here the carving direction is the setup's tool axis (+z of the setup frame, the tool comes down). For every grid point
(x, y) the target is the height the tool may reach without cutting the part: `zfun(x, y)`, the part's drop-cutter
height for the tool (or the part's height under the point when the tool has no cutter model), plus the stock to leave.
The drill depth is measured from the stock top, as the pointing machine reads it.

Two modes:
  points   depth gauges only: one hole per grid point to the target (the classical pointing holes, at a wide pitch);
  plunge   plunge roughing: a dense grid of plunges, in stages of at most `stepdown` below the stock top, so the stone
           between the holes comes out stage by stage. With a square pitch p and tool radius R, a pillar stays
           between four holes when p > R * sqrt(2); the report says when pillars stay.

Where the part is absent under a point (zfun = -inf) the target is the floor: the part's lowest point plus the stock to
leave, never below the stock bottom. No feed, peck, dwell or spindle value is built in.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Sequence

import numpy as np

MODES = ("points", "plunge")


def grid(rect: Sequence[float], pitch: float, stagger: bool = False) -> np.ndarray:
    """(n, 2) points on a square grid of `pitch` mm over rect = (xmin, xmax, ymin, ymax), centred in the rectangle so
    the margins are equal; `stagger` shifts every second row by half a pitch (a triangular pattern). Rows run along x
    and alternate direction (serpentine order)."""
    x0, x1, y0, y1 = (float(v) for v in rect)
    p = float(pitch)
    if not p > 0:
        raise ValueError("pitch must be > 0 mm (got {:g})".format(p))
    if x1 < x0 or y1 < y0:
        raise ValueError("rectangle needs min <= max")
    nx = int(math.floor((x1 - x0) / p + 1e-9)) + 1
    ny = int(math.floor((y1 - y0) / p + 1e-9)) + 1
    xs = x0 + (x1 - x0 - (nx - 1) * p) / 2 + p * np.arange(nx)
    ys = y0 + (y1 - y0 - (ny - 1) * p) / 2 + p * np.arange(ny)
    out = []
    for j, y in enumerate(ys):
        row = xs + (p / 2 if stagger and j % 2 else 0.0)
        row = row[row <= x1 + 1e-9]
        out += [(x, y) for x in (row if j % 2 == 0 else row[::-1])]
    return np.array(out, float).reshape(-1, 2)


def pillars_left(pitch: float, radius: float) -> bool:
    """True when plunges of a tool of `radius` on a square `pitch` leave a pillar of full height at the centre of
    every four holes (the centre lies outside all four holes: pitch > radius * sqrt(2))."""
    return float(pitch) * math.sqrt(2) / 2 > float(radius) + 1e-12


@dataclass
class PointingPlan:
    mode: str
    xy: np.ndarray                     # (n, 2) hole centres, mm
    top: float                         # stock top, mm
    target: np.ndarray                 # (n,) lowest tip height per hole, mm
    levels: List[float]                # stage bottoms, highest first (plunge mode); [] in points mode
    skipped: int = 0                   # grid points with nothing to remove (target at or above the top)
    floor: float = -math.inf
    pitch: float = 0.0
    radius: float = 0.0
    allowance: float = 0.0
    on_part: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))   # the part is under the point

    @property
    def depth(self) -> np.ndarray:
        """Drill depth from the stock top per hole (what the pointing machine reads), mm."""
        return self.top - self.target

    def stage_depths(self) -> List[np.ndarray]:
        """Tip height per hole for each stage (points mode: one stage to the target)."""
        if self.mode == "points" or not self.levels:
            return [self.target.copy()]
        return [np.maximum(lv, self.target) for lv in self.levels]

    def report(self) -> Dict[str, object]:
        d = self.depth
        r = {"mode": self.mode, "holes": int(len(self.xy)), "skipped": int(self.skipped),
             "stages": len(self.stage_depths()), "pitch_mm": self.pitch, "allowance_mm": self.allowance,
             "depth_min_mm": round(float(d.min()), 3) if len(d) else 0.0,
             "depth_max_mm": round(float(d.max()), 3) if len(d) else 0.0,
             "depth_mean_mm": round(float(d.mean()), 3) if len(d) else 0.0,
             "over_part": int(self.on_part.sum()) if len(self.on_part) else 0,
             "table": [(round(float(x), 3), round(float(y), 3), round(float(z), 3))
                       for (x, y), z in zip(self.xy, d)]}
        if self.mode == "plunge" and self.radius > 0:
            c = pillars_left(self.pitch, self.radius)
            r["pillars_between_holes"] = c
            r["note"] = ("pitch {:g} mm > tool diameter / sqrt(2) = {:.3g} mm: pillars stay between the holes".format(
                self.pitch, 2 * self.radius / math.sqrt(2)) if c else
                "pitch {:g} mm <= tool diameter / sqrt(2): the holes overlap at the square centres".format(self.pitch))
        return r


def plan(xy: np.ndarray, zfun: Callable[[float, float], float], top: float, floor: float, allowance: float = 0.0,
         mode: str = "points", stepdown: float = 0.0, pitch: float = 0.0, radius: float = 0.0) -> PointingPlan:
    """Targets and stages for the grid points `xy` (mm). zfun(x, y): the lowest tip height that does not cut the part
    (drop-cutter height), -inf where the part is not under the point. top: stock top; floor: the lowest tip height
    allowed anywhere (the part bottom, not below the stock bottom). allowance: stock to leave above the part.
    mode "plunge" needs stepdown > 0: stage bottoms at top - k * stepdown down to the deepest target."""
    if mode not in MODES:
        raise ValueError("mode must be one of {} (got '{}')".format(", ".join(MODES), mode))
    xy = np.asarray(xy, float).reshape(-1, 2)
    z = np.array([float(zfun(float(x), float(y))) for x, y in xy]) if len(xy) else np.zeros(0)
    on = np.isfinite(z)
    tgt = np.where(on, z + float(allowance), float(floor) + float(allowance))
    tgt = np.maximum(tgt, float(floor))
    keep = tgt < float(top) - 1e-9
    levels: List[float] = []
    if mode == "plunge":
        if not float(stepdown) > 0:
            raise ValueError("plunge roughing needs a stepdown > 0 mm per stage")
        if keep.any():
            deepest = float(tgt[keep].min())
            lv = float(top) - float(stepdown)
            while lv > deepest + 1e-9:
                levels.append(lv)
                lv -= float(stepdown)
            levels.append(deepest)
    return PointingPlan(mode, xy[keep], float(top), tgt[keep], levels, int((~keep).sum()), float(floor),
                        float(pitch), float(radius), float(allowance), on[keep])


def moves(p: PointingPlan, clear_z: float, retract_height: float = 2.0, peck: float = 0.0, dwell: float = 0.0
          ) -> List[tuple]:
    """Moves (kind, point mm, axis) of the plan: per stage, every hole in serpentine order; a rapid to the clearance
    plane over the first hole, then for each hole a rapid at the R plane (the stock top + retract_height) over it, a
    plunge to the stage bottom (in pecks of at most `peck` mm with a full retract to the R plane between them when
    peck > 0), an optional dwell, and a rapid back to the R plane. A stage hole whose bottom does not go below the
    previous stage's bottom is skipped. The program ends at the clearance plane."""
    ax = np.array([0.0, 0.0, 1.0])
    r_z = p.top + float(retract_height)
    out: List[tuple] = []
    prev = np.full(len(p.xy), p.top)
    for k, zs in enumerate(p.stage_depths()):
        first = True
        for i, ((x, y), zb) in enumerate(zip(p.xy, zs)):
            if zb >= prev[i] - 1e-9:
                continue
            if first:
                out.append(("rapid", np.array([x, y, clear_z]), ax))
                first = False
            out.append(("rapid", np.array([x, y, r_z]), ax))
            start = prev[i]
            if peck > 0:
                cur = start
                while cur > zb + 1e-9:
                    nxt = max(cur - float(peck), zb)
                    if cur < start - 1e-9:      # re-enter just above the previous peck's bottom
                        out.append(("rapid", np.array([x, y, cur + 1.0]), ax))
                    out.append(("plunge", np.array([x, y, nxt]), ax))
                    if nxt > zb + 1e-9:
                        out.append(("rapid", np.array([x, y, r_z]), ax))
                    cur = nxt
            else:
                out.append(("plunge", np.array([x, y, zb]), ax))
            if dwell > 0:
                out.append(("dwell", np.array([x, y, zb]), ax, float(dwell)))
            out.append(("rapid", np.array([x, y, r_z]), ax))
            prev[i] = zb
        if not first:
            last = out[-1][1]
            out.append(("rapid", np.array([last[0], last[1], clear_z]), ax))
    return out


def ray_depths(V: np.ndarray, F: np.ndarray, origins: np.ndarray, direction: Sequence[float]) -> np.ndarray:
    """Distance from each origin along `direction` to the first triangle hit (inf when missed): the needle of the
    pointing machine (Moller-Trumbore ray-triangle test, vectorised over triangles). For a few query points; the
    studio step uses the drop-cutter instead, which also accounts for the tool radius."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1, e2 = B - A, C - A
    pv = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, pv)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    out = np.full(len(origins), np.inf)
    for k, o in enumerate(np.asarray(origins, float).reshape(-1, 3)):
        tv = o - A
        u = np.einsum("ij,ij->i", tv, pv) * inv
        qv = np.cross(tv, e1)
        v = (qv @ d) * inv
        t = np.einsum("ij,ij->i", e2, qv) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0)
        if hit.any():
            out[k] = float(t[hit].min())
    return out
