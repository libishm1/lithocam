# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""A scanned stone as stock: the repaired scan in the cell frame, its registration record, the user's scan
uncertainty, the region the scanner did not see, and two derived solids on a signed distance grid.

    stock = ScannedStock.from_repair(repair_result, reg, uncertainty_mm=2.0, cell_mm=4.0)
    stock.sd_outer(P)      the repaired solid grown by u: stone MAY be here (collision); never reads empty where the
                           repaired solid grown by u has stone
    stock.sd_inner(P)      the SEEN solid shrunk by u: stone is CERTAINLY here (fit, cutting); never reads stone where
                           the seen solid shrunk by u has none
    stock.exact_sd(P), stock.exact_sd_certain(P)      exact, no grid
    stock.to_sdfstock("inner" | "outer")              lithocam.sdfstock.SdfStock on the same grid, same safe sides

Uncertainty u: the user's number, in mm, for how far the real rock surface may lie from the scan surface. It has no
default: when it is not given it is 0 and the stock carries the flag UNCERTAINTY_NOT_GIVEN, which every fit result
repeats.

Unseen region. Repair adds stone the scanner did not see: the walls and cap of a closed underside, flat hole fills,
and the outward part of smoothing. None of it is certain stone. The CERTAIN solid is:
- the scan faces at their positions BEFORE smoothing, each opening closed by a fan to its loop centroid (so the
  volume between the open loop and the table plane, and any outward smoothing, are excluded);
- minus every point within `recess_mm` of any of those closures (the main opening and the holes alike): the rock
  behind an opening may recede, and `recess_mm` is the CALLER's limit of that recess (no default; 0 is a statement
  that the rock is solid right behind every opening, and every result then carries ASSUMED_SOLID_BEHIND_OPENING).
The unseen region is the repaired solid minus the certain solid. OUTER includes it (stone may be there); INNER
excludes it (it may be empty). Without a repair record (a closed scan), the certain solid is the scan.

Grid. The grid is the one `SdfStock.from_mesh` lays out for the scan, padded by u + 3 cells. Inside or outside at each
node comes from the tri-dexel ray parity of lithocam.sdfstock (two votes of three). Every node within u + 3 cells
of a surface gets its EXACT distance (point-triangle); farther nodes get the distance to a surface point propagated
by jump flooding, never below the true distance. Between nodes the value is trilinear. The distance is 1-Lipschitz
and the trilinear weights have a variance of at most cell^2 / 4 per axis, so where all 8 corners are exact the
interpolated value is within E = cell * sqrt(3) / 2 of the truth. Readings are moved by E to the safe side:
OUTER = grid - u - E, INNER = grid_certain + u + E. Where a corner is not exact the point lies more than u + cell
from the surface, where neither reading can change sign wrongly. E is a proven bound; the error measured on a seeded
node sample is reported as a sample, not as a bound.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from . import _geom as G
from .register import Registration


class StockRefused(ValueError):
    """Codes: BAD_ARGUMENT, NEGATIVE, NON_FINITE, EMPTY, NOT_CLOSED, INSIDE_OUT."""

    def __init__(self, code: str, message: str):
        super().__init__("{}: {}".format(code, message))
        self.code = code
        self.message = message


def _closed(F) -> bool:
    et = G.edge_table(F)
    return bool(len(F) and np.all(et.count == 2) and np.all(et.forward == 1))


def exact_band(V, F, origin, cell, shape, reach: float, chunk_pairs: int = 3_000_000):
    """Exact distance and closest point for every node within `reach` of the surface (others: inf)."""
    nx, ny, nz = shape
    best = np.full(nx * ny * nz, np.inf)
    cp = np.zeros((nx * ny * nz, 3))
    T = V[F]
    lo, hi = T.min(1) - reach, T.max(1) + reach
    i0 = np.clip(np.ceil((lo - origin) / cell - 1e-9).astype(np.int64), 0, np.array(shape) - 1)
    i1 = np.clip(np.floor((hi - origin) / cell + 1e-9).astype(np.int64), 0, np.array(shape) - 1)
    span = np.maximum(i1 - i0 + 1, 0)
    cnt = span.prod(1)
    starts = np.concatenate([[0], np.cumsum(cnt)])
    t0 = 0
    nF = len(F)
    while t0 < nF:
        t1 = int(np.searchsorted(starts, starts[t0] + chunk_pairs, side="right")) - 1
        t1 = min(max(t1, t0 + 1), nF)
        c = cnt[t0:t1]
        rep = np.repeat(np.arange(t0, t1), c)
        off = np.arange(int(c.sum())) - np.repeat(np.cumsum(c) - c, c)
        sy, sz = span[rep, 1], span[rep, 2]
        ix = i0[rep, 0] + off // (sy * sz)
        iy = i0[rep, 1] + (off // sz) % sy
        iz = i0[rep, 2] + off % sz
        node = (ix * ny + iy) * nz + iz
        X = origin + cell * np.stack([ix, iy, iz], axis=1)
        q, _ = G.closest_on_triangles(X, T[rep, 0], T[rep, 1], T[rep, 2])
        d2 = ((X - q) ** 2).sum(1)
        o = np.lexsort((d2, node))
        node, d2, q = node[o], d2[o], q[o]
        first = np.concatenate([[0], np.nonzero(np.diff(node))[0] + 1])
        u, du, qu = node[first], np.sqrt(d2[first]), q[first]
        m = du < best[u]
        best[u[m]] = du[m]
        cp[u[m]] = qu[m]
        t0 = t1
    keep = best <= reach
    best[~keep] = np.inf
    return best.reshape(shape), cp.reshape(shape + (3,)), keep.reshape(shape)


def jump_flood(cp: np.ndarray, have: np.ndarray, origin, cell) -> np.ndarray:
    """Propagate closest surface points over the grid; returns the distance to the propagated point per node."""
    shape = have.shape
    xs = [origin[k] + cell * np.arange(shape[k]) for k in range(3)]
    X = (xs[0][:, None, None], xs[1][None, :, None], xs[2][None, None, :])
    cp = cp.copy()
    d = np.where(have, np.sqrt(sum((X[k] - cp[..., k]) ** 2 for k in range(3))), np.inf)
    n = max(shape)
    steps = []
    k = 1 << int(math.floor(math.log2(max(n - 1, 1))))
    while k >= 1:
        steps.append(k)
        k //= 2
    steps.append(1)
    offs = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)]
    for s in steps:
        for (a, b, c) in offs:
            dst, src = [], []
            ok = True
            for ax, o in enumerate((a * s, b * s, c * s)):
                L = shape[ax]
                if abs(o) >= L:
                    ok = False
                    break
                if o > 0:
                    dst.append(slice(0, L - o))
                    src.append(slice(o, L))
                elif o < 0:
                    dst.append(slice(-o, L))
                    src.append(slice(0, L + o))
                else:
                    dst.append(slice(None))
                    src.append(slice(None))
            if not ok:
                continue
            dst, src = tuple(dst), tuple(src)
            ccp = cp[src]
            Xd = tuple(np.broadcast_to(X[k], shape)[dst] for k in range(3))
            nd = np.sqrt((Xd[0] - ccp[..., 0]) ** 2 + (Xd[1] - ccp[..., 1]) ** 2 + (Xd[2] - ccp[..., 2]) ** 2)
            nd = np.where(np.isfinite(d[src]), nd, np.inf)
            better = nd < d[dst]
            if better.any():
                dd = d[dst]
                dd[better] = nd[better]
                d[dst] = dd
                cc = cp[dst]
                cc[better] = ccp[better]
                cp[dst] = cc
    return d


def trilinear(grid: np.ndarray, origin, cell: float, P) -> np.ndarray:
    """Trilinear value at points; outside the grid: the value at the nearest grid point plus the distance to it."""
    P = np.asarray(P, float).reshape(-1, 3)
    shape = np.array(grid.shape)
    f = (P - origin) / cell
    fc = np.clip(f, 0, shape - 1)
    extra = np.linalg.norm((f - fc) * cell, axis=1)
    i0 = np.minimum(np.floor(fc).astype(np.int64), shape - 2)
    w = fc - i0
    out = np.zeros(len(P))
    for dx in (0, 1):
        wx = w[:, 0] if dx else 1 - w[:, 0]
        for dy in (0, 1):
            wy = w[:, 1] if dy else 1 - w[:, 1]
            for dz in (0, 1):
                wz = w[:, 2] if dz else 1 - w[:, 2]
                out += wx * wy * wz * grid[i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz]
    return out + extra


def _signed_grid(V, F, origin, cell, shape, reach):
    """Signed distance on the grid: sign by tri-dexel ray parity (lithocam.sdfstock), exact distance within `reach`
    of the surface, jump flooding beyond."""
    from ..sdfstock import _axis_scan
    votes = np.zeros(shape, dtype=np.int8)
    for axis in range(3):
        _, ins = _axis_scan(V, F, origin, cell, shape, axis)
        votes += ins.astype(np.int8)
    _, cp, have = exact_band(V, F, origin, cell, shape, reach=reach)
    d = jump_flood(cp, have, origin, cell)
    return np.where(votes >= 2, -d, d)


def _check_mesh(V, F, err):
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F)
    if V.size == 0 or F.size == 0:
        raise err("EMPTY", "the mesh has no vertices or no faces")
    if not np.all(np.isfinite(V)):
        raise err("NON_FINITE", "the mesh has non-finite coordinates")
    return G.as_mesh(V, F)


def _check_value(name, x, err, allow_none=False):
    if x is None:
        if allow_none:
            return None
        raise err("BAD_ARGUMENT", "state {}".format(name))
    try:
        x = float(x)
    except (TypeError, ValueError):
        raise err("BAD_ARGUMENT", "{} must be a number".format(name))
    if not math.isfinite(x):
        raise err("NON_FINITE", "{} is not finite".format(name))
    if x < 0:
        raise err("NEGATIVE", "{} must be >= 0 (got {})".format(name, x))
    return x


ALL_SEEN = "all seen"      # the caller's statement that the stock mesh is a closed scan with nothing added by repair


class ScannedStock:
    def __init__(self, V, F, registration: Registration, uncertainty_mm: Optional[float], cell_mm: float,
                 label: str = "", seed: int = 0, error_samples: int = 2000, *, unseen=None,
                 recess_mm: Optional[float] = None):
        """V, F: the repaired closed scan (scan frame, mm). unseen (required): RepairResult.unseen(), or ALL_SEEN
        when the mesh is a closed scan that repair did not add to. ScannedStock.from_repair passes it."""
        if unseen is None:
            raise StockRefused("BAD_ARGUMENT", "state the unseen region: RepairResult.unseen() (or use "
                                               "ScannedStock.from_repair), or stock.ALL_SEEN for a closed scan with "
                                               "nothing added by repair")
        if isinstance(unseen, str):
            if unseen != ALL_SEEN:
                raise StockRefused("BAD_ARGUMENT", "unseen must be RepairResult.unseen() or ALL_SEEN")
            unseen = None
        cell = _check_value("the grid cell (mm)", cell_mm, StockRefused)
        if cell == 0:
            raise StockRefused("BAD_ARGUMENT", "the grid cell must be > 0 mm")
        V, F = _check_mesh(V, F, StockRefused)
        if not _closed(F):
            raise StockRefused("NOT_CLOSED", "the stock mesh must be closed and consistently oriented: run "
                                             "stockscan.repair first")
        self.flags = []
        u = _check_value("the uncertainty (mm)", uncertainty_mm, StockRefused, allow_none=True)
        if u is None:
            self.flags.append("UNCERTAINTY_NOT_GIVEN")
            u = 0.0
        self.label = label
        self.registration = registration
        self.warnings = (["UNCERTAINTY_NOT_GIVEN: the scan uncertainty was not stated; 0 mm used"] if self.flags
                         else []) + ["registration: " + w for w in getattr(registration, "warnings", [])]
        self.registration_check = {}
        if getattr(registration, "method", "") == "point_pairs":
            # spread and predicted error against THIS rock, every time (may refuse); the registration is not changed
            self.registration_check, w = registration.assess(V)
            self.warnings += ["registration on this stock: " + x for x in w]
        self.u = u
        self.V = registration.apply(V)
        self.F = F
        self.cell = cell
        self.volume_scan_mm3 = G.signed_volume(self.V, self.F)
        if self.volume_scan_mm3 <= 0:
            raise StockRefused("INSIDE_OUT", "the stock mesh has negative volume: orient it outward (repair)")
        self._md = None
        self._md_seen = None
        from ..sdfstock import SdfStock
        self.pad = int(math.ceil(self.u / self.cell)) + 4
        sign_stock = SdfStock.from_mesh(self.V, self.F, self.cell, pad=self.pad, band=3.0)
        self.origin = sign_stock.origin.copy()
        shape = sign_stock.shape
        self.reach = self.u + 3.0 * self.cell
        self.grid = _signed_grid(self.V, self.F, self.origin, self.cell, shape, self.reach)
        # the certain (seen) solid
        self.holes = []
        self.seen = None
        self.recess = None
        if unseen is not None and unseen.get("closures"):
            if recess_mm is None:
                raise StockRefused("BAD_ARGUMENT", "the scan has {} openings closed by repair: state recess_mm, how "
                                   "far the unseen rock behind an opening may recede (0 = solid right behind it, "
                                   "flagged)".format(len(unseen["closures"])))
            self.recess = _check_value("recess_mm", recess_mm, StockRefused)
            if self.recess == 0:
                self.flags.append("ASSUMED_SOLID_BEHIND_OPENING")
                self.warnings.append("ASSUMED_SOLID_BEHIND_OPENING: recess_mm = 0, the rock is taken as solid right "
                                     "behind every opening the scanner did not see")
        if unseen is not None:
            Vs = registration.apply(unseen["seen_V"])
            Fs = np.asarray(unseen["seen_F"], np.int64)
            self.seen = (Vs, Fs)
            gc = _signed_grid(Vs, Fs, self.origin, self.cell, shape, self.reach)
            for Vh, Fh in unseen.get("closures", []):
                r = self.recess
                Vh = registration.apply(Vh)
                self.holes.append((Vh, np.asarray(Fh, np.int64), float(r), G.MeshDistance(Vh, Fh)))
                lo = np.maximum(np.floor((Vh.min(0) - r - self.reach - self.origin) / self.cell).astype(int), 0)
                hi = np.minimum(np.ceil((Vh.max(0) + r + self.reach - self.origin) / self.cell).astype(int) + 1,
                                np.array(shape))
                ii = np.stack(np.meshgrid(*[np.arange(lo[k], hi[k]) for k in range(3)], indexing="ij"), -1)
                ii = ii.reshape(-1, 3)
                X = self.origin + self.cell * ii
                d = self.holes[-1][3].query(X)[0]
                sl = (ii[:, 0], ii[:, 1], ii[:, 2])
                gc[sl] = np.maximum(gc[sl], r - d)
            self.grid_certain = gc
        else:
            self.grid_certain = self.grid
        self.E = self.cell * math.sqrt(3.0) / 2.0
        # sampled node error (a sample, not a bound)
        rng = np.random.default_rng(seed)
        n = int(np.prod(shape))
        pick = rng.choice(n, size=min(error_samples, n), replace=False)
        ii = np.stack(np.unravel_index(pick, shape), axis=1)
        X = self.origin + self.cell * ii
        ex = self.exact_sd(X)
        err = np.abs(self.grid.reshape(-1)[pick] - ex)
        near = np.abs(ex) <= self.reach
        self.node_error_sample = {"samples": int(len(pick)), "seed": seed, "max_mm": float(err.max()),
                                  "max_within_reach_mm": float(err[near].max()) if near.any() else 0.0,
                                  "sign_disagreements": int((np.sign(ex) != np.sign(
                                      self.grid.reshape(-1)[pick])).sum())}

    @classmethod
    def from_repair(cls, repair_result, registration: Registration, uncertainty_mm: Optional[float],
                    cell_mm: float, **kw) -> "ScannedStock":
        return cls(repair_result.V, repair_result.F, registration, uncertainty_mm, cell_mm,
                   unseen=repair_result.unseen(), **kw)

    # ------------------------------------------------------------ queries
    @property
    def md(self) -> G.MeshDistance:
        if self._md is None:
            self._md = G.MeshDistance(self.V, self.F)
        return self._md

    def sd_scan(self, P) -> np.ndarray:
        """Grid reading of the signed distance to the repaired scan (no safety offset)."""
        return trilinear(self.grid, self.origin, self.cell, P)

    def sd_certain_grid(self, P) -> np.ndarray:
        """Grid reading of the signed distance to the certain (seen) solid (no safety offset; for searches)."""
        return trilinear(self.grid_certain, self.origin, self.cell, P)

    def sd_inner(self, P) -> np.ndarray:
        """Certain solid shrunk by u, read on the safe side: < 0 only where that solid certainly is."""
        return self.sd_certain_grid(P) + self.u + self.E

    def sd_outer(self, P) -> np.ndarray:
        """Repaired solid grown by u, read on the safe side: > 0 only where that solid certainly is not."""
        return self.sd_scan(P) - self.u - self.E

    def exact_sd(self, P) -> np.ndarray:
        """Exact signed distance to the repaired scan surface (+ outside), no grid."""
        return self.md.query(P, signed=True)[0]

    def exact_sd_certain(self, P) -> np.ndarray:
        """Exact signed distance-like value of the certain solid: max(seen solid, recess - distance to a closure). It is
        the exact distance where the seen surface is nearest, and a lower bound of the depth elsewhere."""
        if self.seen is None:
            return self.exact_sd(P)
        if self._md_seen is None:
            self._md_seen = G.MeshDistance(*self.seen)
        out = self._md_seen.query(P, signed=True)[0]
        for _, _, r, md in self.holes:
            out = np.maximum(out, r - md.query(P)[0])
        return out

    def grid_error_bound_mm(self) -> float:
        """Proven bound E on |reading - exact| where the reading can change sign (see the module text)."""
        return self.E

    # ------------------------------------------------------------ solids
    def _offset_grid(self, which: str) -> np.ndarray:
        if which == "inner":
            return self.grid_certain + self.u + self.E
        if which == "outer":
            return self.grid - self.u - self.E
        if which == "scan":
            return self.grid
        if which == "certain":
            return self.grid_certain
        raise ValueError("which: inner, outer, scan or certain")

    def to_sdfstock(self, which: str = "inner", band: float = 3.0):
        """The chosen solid as a narrow-band SdfStock on this grid (values clamped to +- band cells, as SdfStock
        keeps them); inner and outer carry the safe-side offset E."""
        from ..sdfstock import SdfStock
        g = np.clip(self._offset_grid(which), -band * self.cell, band * self.cell)
        return SdfStock(g.astype(np.float32), self.origin, self.cell, band)

    def as_blank(self, which: str = "inner"):
        """The chosen solid as a lithocam.scanblank.Blank (its SdfStock on this grid, its surface-nets vertices as
        the surface samples), so scanblank.fit and the studio Blank code can take it. Note: scanblank measures
        clearance to the nearest surface sample, not to the surface."""
        from ..scanblank import Blank
        V, _ = self.mesh(which)
        return Blank(self.to_sdfstock(which), V, {"source": "stockscan.ScannedStock", "which": which,
                                                  "uncertainty_mm": self.u, "cell_mm": self.cell,
                                                  "volume_mm3": self.volume(which), "label": self.label})

    def mesh(self, which: str = "inner"):
        """Surface-nets mesh of the solid for display (lithocam.sdfstock)."""
        return self.to_sdfstock(which).mesh()

    def volume(self, which: str = "inner") -> float:
        return self.to_sdfstock(which).volume()

    def as_dict(self) -> dict:
        vs = self.volume("scan")
        vc = self.volume("certain")
        return {"label": self.label, "uncertainty_mm": self.u, "flags": list(self.flags),
                "warnings": list(self.warnings),
                "registration": self.registration.as_dict(), "registration_check": self.registration_check,
                "faces": int(len(self.F)),
                "vertices": int(len(self.V)), "volume_scan_mm3": self.volume_scan_mm3,
                "volume_inner_mm3": self.volume("inner"), "volume_outer_mm3": self.volume("outer"),
                "volume_scan_grid_mm3": vs, "volume_unseen_grid_mm3": vs - vc, "holes": len(self.holes),
                "grid": {"cell_mm": self.cell, "origin_mm": self.origin.tolist(), "shape": list(self.grid.shape),
                         "pad_cells": self.pad, "exact_reach_mm": self.reach,
                         "error_bound_mm": self.E, "node_error_sample": self.node_error_sample,
                         "statement": "readings are moved by E = cell*sqrt(3)/2 to the safe side: OUTER never "
                                      "reads empty inside the repaired solid grown by u, INNER never reads stone "
                                      "outside the certain solid shrunk by u"},
                "box_min_mm": self.V.min(0).tolist(), "box_max_mm": self.V.max(0).tolist()}
