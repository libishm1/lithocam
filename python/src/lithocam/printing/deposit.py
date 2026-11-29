# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Deposition simulation: the beads as a voxel "print stock", layer times, overhangs, and the nozzle and the arm
against the part printed so far.

Bead model: the bead section of lithocam.printing.extrusion (stadium or rectangle, w x h) centred h/2 under the
nozzle tip, swept along each segment with round ends. Each voxel keeps the time it was first filled, so a check at
time t sees exactly the part printed before t.

Checks
  volume        deposited voxel volume against the bead volume sum(A L) (a check of the sweep and the cell size)
  layer time    per layer, from the robot's timing; below `min_layer_time_s` (a user limit) is flagged
  overhang      per print point, the horizontal distance d to the nearest bead centre of the layer below; the
                overhang angle is atan(max(d - w/2, 0) / h). Flagged above `max_overhang_deg` (a user limit)
  nozzle        the extruder body (cylinders of the end-effector preset, minus the last `free_mm` above the tip,
                where the bead is laid) against voxels printed before the sample time
  arm           capsules around the robot links (lithocam.offcut.RobotModel, URDF collision geometry; the wire saw
                links of the stone cells are left out) against the same voxels
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class PrintStock:
    origin: np.ndarray            # mm, the corner of voxel (0, 0, 0)
    cell: float                   # mm
    shape: Tuple[int, int, int]
    t: np.ndarray = None          # (nx, ny, nz) deposit time, inf = empty

    def __post_init__(self):
        if self.t is None:
            self.t = np.full(self.shape, np.inf, dtype=np.float32)

    @staticmethod
    def around(points: np.ndarray, cell: float, pad: float) -> "PrintStock":
        lo = points.min(0) - pad
        hi = points.max(0) + pad
        lo[2] = min(lo[2], 0.0)
        shape = tuple(int(v) for v in np.ceil((hi - lo) / cell) + 1)
        return PrintStock(lo, float(cell), shape)

    def centres(self, idx: np.ndarray) -> np.ndarray:
        return self.origin + (np.asarray(idx) + 0.5) * self.cell

    def filled(self, before: float = np.inf) -> np.ndarray:
        return np.argwhere(self.t < before)

    def volume_mm3(self) -> float:
        return float(np.isfinite(self.t).sum()) * self.cell ** 3

    def deposit_segment(self, a: np.ndarray, b: np.ndarray, w: float, h: float, ta: float, tb: float,
                        shape: str = "stadium") -> None:
        """Sweep one bead segment from tip a to tip b (mm), deposited from time ta to tb. `shape`: the bead section
        (lithocam.printing.extrusion.SHAPES)."""
        ca, cb = a - np.array([0, 0, h / 2]), b - np.array([0, 0, h / 2])
        r = max(w, h) / 2
        lo = np.floor((np.minimum(ca, cb) - r - self.origin) / self.cell).astype(int)
        hi = np.ceil((np.maximum(ca, cb) + r - self.origin) / self.cell).astype(int)
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, np.array(self.shape) - 1)
        if np.any(hi < lo):
            return
        ii = np.arange(lo[0], hi[0] + 1)
        jj = np.arange(lo[1], hi[1] + 1)
        kk = np.arange(lo[2], hi[2] + 1)
        I, J, K = np.meshgrid(ii, jj, kk, indexing="ij")
        X = self.origin + (np.stack([I, J, K], -1) + 0.5) * self.cell
        d = cb - ca
        dd = float(d @ d)
        s = np.clip(((X - ca) @ d) / dd, 0.0, 1.0) if dd > 1e-12 else np.zeros(I.shape)
        C = ca + s[..., None] * d
        D = X - C
        dh = np.sqrt(D[..., 0] ** 2 + D[..., 1] ** 2)          # horizontal distance from the bead axis
        if shape == "rectangle":
            inside = (dh <= w / 2) & (np.abs(D[..., 2]) <= h / 2)
        elif w >= h:                                          # stadium: flat sides with round ends of radius h/2
            inside = np.maximum(dh - (w - h) / 2, 0.0) ** 2 + D[..., 2] ** 2 <= (h / 2) ** 2
        else:                                                 # narrower than tall: an ellipse
            inside = dh ** 2 / (w / 2) ** 2 + D[..., 2] ** 2 / (h / 2) ** 2 <= 1.0
        if not inside.any():
            return
        tt = (ta + (tb - ta) * s).astype(np.float32)
        sub = self.t[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1]
        np.minimum(sub, np.where(inside, tt, np.inf).astype(np.float32), out=sub)


@dataclass
class DepositReport:
    voxels: int
    volume_mm3: float
    bead_volume_mm3: float
    layer_times_s: List[float]
    short_layers: List[int]
    overhang_max_deg: float
    overhang_points: int
    nozzle_hits: int
    arm_hits: int
    checked_samples: int
    notes: List[str] = field(default_factory=list)

    def summary(self) -> str:
        lt = np.asarray(self.layer_times_s) if self.layer_times_s else np.zeros(1)
        return ("deposition: {} voxels, {:.4g} cm3 deposited vs {:.4g} cm3 of beads ({:+.1f} %); layer time "
                "{:.1f}-{:.1f} s (median {:.1f}){}; overhang max {:.1f} deg{}; nozzle contacts {}, arm contacts {} "
                "at {} checked samples".format(
                    self.voxels, self.volume_mm3 / 1000, self.bead_volume_mm3 / 1000,
                    100 * (self.volume_mm3 / max(self.bead_volume_mm3, 1e-9) - 1), lt.min(), lt.max(),
                    float(np.median(lt)), ", {} below the minimum".format(len(self.short_layers))
                    if self.short_layers else "", self.overhang_max_deg,
                    " ({} points above the limit)".format(self.overhang_points) if self.overhang_points else "",
                    self.nozzle_hits, self.arm_hits, self.checked_samples))


def _nearest(a: np.ndarray, b: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """Distance from each point of a (m, 2) to the nearest point of b (n, 2)."""
    if len(b) == 0:
        return np.full(len(a), np.inf)
    try:
        from scipy.spatial import cKDTree
        return cKDTree(b).query(a)[0]
    except ImportError:
        out = np.empty(len(a))
        for s in range(0, len(a), chunk):
            d = np.linalg.norm(a[s:s + chunk, None, :] - b[None, :, :], axis=2)
            out[s:s + chunk] = d.min(1)
        return out


def overhangs(layers_pts: Sequence[np.ndarray], width: float, heights: Sequence[float]) -> List[np.ndarray]:
    """Overhang angle (deg) per point of each layer against the layer below (layer 0: 0)."""
    out = [np.zeros(len(layers_pts[0]))] if layers_pts else []
    for k in range(1, len(layers_pts)):
        d = _nearest(layers_pts[k][:, :2], layers_pts[k - 1][:, :2])
        h = max(float(heights[k]), 1e-9)
        out.append(np.degrees(np.arctan2(np.maximum(d - width / 2, 0.0), h)))
    return out


def body_points(solids, n_axial: int = 6, n_ring: int = 10, free_mm: float = 0.0, tcp_mm: Optional[np.ndarray] = None):
    """Surface sample points (flange frame, mm) of the end-effector cylinders (spindles.Spindle.solids), leaving out
    those within free_mm of the TCP (the nozzle end that lays the bead)."""
    pts = []
    for name, d, ln, F in solids:
        z = np.linspace(0, ln, n_axial)
        a = np.linspace(0, 2 * math.pi, n_ring, endpoint=False)
        ring = np.c_[np.cos(a), np.sin(a)] * d / 2
        P = np.array([[x, y, zz] for zz in z for x, y in ring])
        pts.append(P @ F[:3, :3].T + F[:3, 3])
    P = np.vstack(pts) if pts else np.zeros((0, 3))
    if tcp_mm is not None and free_mm > 0 and len(P):
        P = P[np.linalg.norm(P - tcp_mm, axis=1) > free_mm]
    return P


def run(stock: PrintStock, segments, layer_pts, heights, width: float, bead_volume: float,
        layer_times: Sequence[float], min_layer_time_s: float = 0.0, max_overhang_deg: float = 0.0,
        samples=(), robot_model=None, body_pts=None, world_from_work=None, max_points: int = 6000,
        notes=None, shape: str = "stadium") -> DepositReport:
    """Fill the stock from `segments` [(a, b, w, h, ta, tb)] and run the checks. `samples`: [(time, q, T_tcp_world
    4x4 m, flange 4x4 m)] robot samples to check; `world_from_work`: 4x4 (m) of the work frame."""
    for a, b, w, h, ta, tb in segments:
        stock.deposit_segment(np.asarray(a, float), np.asarray(b, float), w, h, ta, tb, shape)
    notes = list(notes or [])
    short = [k for k, t in enumerate(layer_times) if min_layer_time_s > 0 and t < min_layer_time_s]
    if min_layer_time_s <= 0:
        notes.append("minimum layer time: no limit given (a material and cooling/curing value; none is built in)")
    oh = overhangs(layer_pts, width, heights) if layer_pts else []
    ohmax = float(max((o.max() for o in oh if len(o)), default=0.0))
    n_oh = int(sum(int((o > max_overhang_deg).sum()) for o in oh)) if max_overhang_deg > 0 else 0
    if max_overhang_deg <= 0:
        notes.append("overhang: reported only (no limit given)")
    nh = ah = 0
    nchk = 0
    if samples:
        W = np.asarray(world_from_work, float).copy()
        W[:3, 3] *= 1000.0
        Wi = np.linalg.inv(W)
        filled = stock.filled()
        cen_all = stock.centres(filled)
        tdep = stock.t[tuple(filled.T)]
        for (t, q, Ttcp, Tfl) in samples:
            sel = tdep < t - 1e-6
            if not sel.any():
                continue
            nchk += 1
            P = cen_all[sel]
            if len(P) > max_points:
                P = P[np.random.default_rng(0).choice(len(P), max_points, replace=False)]
            if body_pts is not None and len(body_pts):
                Fm = np.asarray(Tfl, float).copy()
                Fm[:3, 3] *= 1000.0
                B = (Wi @ Fm @ np.c_[body_pts, np.ones(len(body_pts))].T).T[:, :3]
                lo, hi = B.min(0) - stock.cell, B.max(0) + stock.cell
                near = P[np.all((P >= lo) & (P <= hi), axis=1)]
                if len(near):
                    d = _nearest(B, near)
                    if np.any(d < stock.cell * 0.75):
                        nh += 1
            if robot_model is not None:
                Pw = (W @ np.c_[P, np.ones(len(P))].T).T[:, :3]
                from ..offcut import _point_capsule
                for name, a, b, r in robot_model.capsules(q):
                    if name.startswith("wiresaw") or name == "wire":
                        continue
                    lo = np.minimum(a, b) - r
                    hi = np.maximum(a, b) + r
                    cand = Pw[np.all((Pw >= lo) & (Pw <= hi), axis=1)]
                    if len(cand) and np.any(_point_capsule(cand, a, b, r) < 0):
                        ah += 1
                        break
    return DepositReport(int(np.isfinite(stock.t).sum()), stock.volume_mm3(), float(bead_volume),
                         [float(v) for v in layer_times], short, ohmax, n_oh, nh, ah, nchk, notes)
