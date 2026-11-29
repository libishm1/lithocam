# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Candidate wire views a cell can reach, the stone stock, and the greedy choice of the next view (numpy only).

    views, dropped = candidate_views(turntable_axis, zero_direction, table_angles_deg, tilts_deg)
    stock = WireStock(lo, hi, cell)
    removed = stock.removal(cut_field)          # volume a cut would remove from the stock left (mm3)
    stock.apply(cut_field)

Views. A turntable turns the part about its axis; the wire stays fixed in the cell. With the table at angle theta
the wire direction in the PART frame is the caller's zero direction (the wire direction at table angle 0, made
perpendicular to the axis) turned by -theta about the axis. An optional tilt t (caller data) leans the wire towards
the axis: d = cos t * h + sin t * axis. A direction and its opposite give the same cut; the second is dropped and
reported. Only the caller's angles and tilts are used.

Stock. The stone is a signed distance grid (lithocam.sdfstock.SdfStock built from the stock box with an unclamped
band). A wire cut keeps the stone inside the prism of the cut's kept region along the view direction; in the grid
that is sdf = max(sdf, f(project(x))) with f the signed distance of the kept region in the view plane (negative
inside), interpolated bilinearly from the view raster. The intersection of distance fields is exact for points
inside (the distance to a union of complements is the least distance). The volume is the sdfstock smoothed
occupancy, clamp(0.5 - sdf / cell, 0, 1) per node times cell^3.

Cell size and its effect: planar faces are exact; a curved cut surface carries the error of the view raster's field
(at most half a pixel on each side, zero on average) plus the occupancy estimate's sub-cell error. The bound used in
the tests is |error| <= (lateral area of the cut surfaces inside the stock) * (resolution / 2 + cell / 8). Memory is
nx * ny * nz * 4 bytes; time per scored view is proportional to the nodes within one cell of the stone.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from ..sdfstock import SdfStock
from .contour import ViewFrame, view_frame, _unit
from . import _grid as G


@dataclass
class View:
    index: int
    table_angle_deg: float
    tilt_deg: float
    direction: np.ndarray
    frame: ViewFrame

    def as_dict(self) -> dict:
        return {"index": self.index, "table_angle_deg": self.table_angle_deg, "tilt_deg": self.tilt_deg,
                "direction": [round(float(x), 9) for x in self.direction], "frame": self.frame.as_dict()}


def _rot(v, axis, deg):
    a = math.radians(deg)
    k = axis
    return v * math.cos(a) + np.cross(k, v) * math.sin(a) + k * float(k @ v) * (1 - math.cos(a))


def candidate_views(turntable_axis, zero_direction, table_angles_deg: Sequence[float],
                    tilts_deg: Sequence[float]) -> Tuple[List[View], List[dict]]:
    """Views from the caller's table angles and tilts (degrees); (views, dropped duplicates)."""
    ax = _unit(turntable_axis)
    z0 = np.asarray(zero_direction, float).reshape(3)
    z0 = z0 - float(z0 @ ax) * ax
    if np.linalg.norm(z0) < 1e-9:
        raise ValueError("the zero direction is along the turntable axis")
    z0 = z0 / np.linalg.norm(z0)
    views: List[View] = []
    dropped = []
    for t in tilts_deg:
        for th in table_angles_deg:
            hdir = _rot(z0, ax, -float(th))
            d = math.cos(math.radians(t)) * hdir + math.sin(math.radians(t)) * ax
            d = d / np.linalg.norm(d)
            dup = next((v for v in views if abs(float(v.direction @ d)) > 1.0 - 1e-9), None)
            if dup is not None:
                dropped.append({"table_angle_deg": float(th), "tilt_deg": float(t),
                                "reason": "same wire line as view {} (table {:g} deg, tilt {:g} deg)".format(
                                    dup.index, dup.table_angle_deg, dup.tilt_deg)})
                continue
            views.append(View(len(views), float(th), float(t), d, view_frame(d, ax)))
    return views, dropped


class WireStock:
    """Stone stock on a signed distance grid; see the module text."""

    def __init__(self, lo, hi, cell: float):
        self.lo = np.asarray(lo, float).reshape(3)
        self.hi = np.asarray(hi, float).reshape(3)
        self.cell = float(cell)
        self.s = SdfStock.from_box(self.lo, self.hi, self.cell, pad=2, band=1e12)
        sh = self.s.shape
        self.axes = [self.s.origin[k] + self.cell * np.arange(sh[k]) for k in range(3)]
        self._refresh_active()

    def _refresh_active(self):
        self.active = np.nonzero(self.s.sdf.ravel() < self.cell)[0]
        sh = self.s.shape
        i, r = np.divmod(self.active, sh[1] * sh[2])
        j, k = np.divmod(r, sh[2])
        self._xyz = np.stack([self.axes[0][i], self.axes[1][j], self.axes[2][k]], axis=1)

    def volume(self) -> float:
        return self.s.volume()

    def _f(self, frame: ViewFrame, grid: G.Grid2, field: np.ndarray, outside: float) -> np.ndarray:
        Q = frame.to_plane(self._xyz)
        return grid.bilinear(field, Q, outside)

    def removal(self, frame: ViewFrame, grid: G.Grid2, field: np.ndarray) -> float:
        """Volume (mm3) the cut with kept-region field `field` (negative inside, on `grid` in the view plane of
        `frame`) would remove from the stock left."""
        f = self._f(frame, grid, field, 1e12)
        cur = self.s.sdf.ravel()[self.active].astype(np.float64)
        new = np.maximum(cur, f)
        c = self.cell
        occ = lambda a: np.clip(0.5 - a / c, 0.0, 1.0)
        return float(occ(cur).sum() - occ(new).sum()) * c ** 3

    def apply(self, frame: ViewFrame, grid: G.Grid2, field: np.ndarray) -> float:
        f = self._f(frame, grid, field, 1e12)
        flat = self.s.sdf.reshape(-1)
        cur = flat[self.active].astype(np.float64)
        new = np.maximum(cur, f)
        c = self.cell
        occ = lambda a: np.clip(0.5 - a / c, 0.0, 1.0)
        removed = float(occ(cur).sum() - occ(new).sum()) * c ** 3
        flat[self.active] = new.astype(np.float32)
        self._refresh_active()
        return removed

    def box_depth(self, P) -> np.ndarray:
        """Distance of points inside the stock box to the box faces (negative outside)."""
        P = np.asarray(P, float).reshape(-1, 3)
        return np.minimum((P - self.lo).min(axis=1), (self.hi - P).min(axis=1))

    def projection_mask(self, frame: ViewFrame, grid: G.Grid2) -> np.ndarray:
        """Pixels of the view raster covered by the stock left (nodes with sdf < 0 splatted as squares of one cell)."""
        flat = self.s.sdf.ravel()
        idx = self.active[flat[self.active] < 0]
        sh = self.s.shape
        i, r = np.divmod(idx, sh[1] * sh[2])
        j, k = np.divmod(r, sh[2])
        X = np.stack([self.axes[0][i], self.axes[1][j], self.axes[2][k]], axis=1)
        Q = frame.to_plane(X)
        img = np.zeros(grid.shape, dtype=bool)
        rpx = max(int(math.ceil(0.5 * self.cell / grid.h)), 0)
        ii, jj, ok = grid.index_of(Q)
        ii, jj = ii[ok], jj[ok]
        for di in range(-rpx, rpx + 1):
            for dj in range(-rpx, rpx + 1):
                a = np.clip(ii + di, 0, grid.shape[0] - 1)
                b = np.clip(jj + dj, 0, grid.shape[1] - 1)
                img[a, b] = True
        return img
