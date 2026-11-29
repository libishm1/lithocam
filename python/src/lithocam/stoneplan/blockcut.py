# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
# Sources: Frahan.StonePack.Core/Masonry/Quarry/BlockCutOpt/{CuttingGrid,ObbTriangleIntersection,BlockCutOptSolver,
# BlockCutOptResult,RecoveryCascade,ScaleSpec,CascadeResult,BlockValueModel}.cs and the author's numpy twins
# pyfrahan/pack.py and pyfrahan/pack_evolved.py.
"""BlockCutOpt: fracture-avoiding block cutting pattern, with the multi-scale RecoveryCascade.

Block cutting (Elkarmoty et al. 2020, doi:10.1016/j.resourpol.2020.101761): a regular grid of blocks (size + kerf
pitch) is laid over the tested region at a yaw psi (optionally tilts theta, phi) and a plan offset (dx, dy); a block
is intact when no fracture triangle meets it (13-axis separating-axis test, touching counts as a hit). The pose with
the most intact blocks wins (strict >, so the first pose in sweep order wins ties). Recovery follows Elkarmoty Eq. 7-1:
intact x block volume / (tested volume - footprint x kerf / 2).

RecoveryCascade (Frahan Eq. 12): at each scale coarse to fine, the intact blocks are recovered; every cracked block is
fed to the same solver at the next finer scale over its own axis-aligned box, when that box holds at least the finer
scale's minimum marketable volume (usable-leftover rule, Cherri et al. 2009, doi:10.1016/j.ejor.2008.04.039);
otherwise it is residual waste. With one scale it reduces exactly to the base solver. The finer tiers recurse per
cracked block independently, so neighbouring child boxes can overlap in the kerf gaps: the finer tiers are an upper
estimate of the recoverable remnant, not a strict non-overlapping packing (documented in Frahan as D-EVO-1).

Fractures are triangles (T x 3 x 3), or an object with .vertices (V x 3) and .triangles (T x 3). Units: any length
unit consistent with the block sizes (mm in lithocam).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

_EPS = 1e-12


@dataclass
class BlockCutOptions:
    block_size_x: float
    block_size_y: float
    block_size_z: float
    kerf: float
    psi_start_rad: float
    psi_stop_rad: float
    psi_step_rad: float
    dx_max: float
    dx_step: float
    dy_max: float
    dy_step: float
    theta_max_rad: float = 0.0
    theta_step_rad: float = 0.0
    phi_max_rad: float = 0.0
    phi_step_rad: float = 0.0

    def __post_init__(self):
        if min(self.block_size_x, self.block_size_y, self.block_size_z) <= 0:
            raise ValueError("block sizes must be > 0")
        if self.kerf < 0:
            raise ValueError("kerf must be >= 0")
        if self.psi_step_rad <= 0 or self.dx_step <= 0 or self.dy_step <= 0:
            raise ValueError("psi, dx and dy steps must be > 0")

    @property
    def block_volume(self) -> float:
        return self.block_size_x * self.block_size_y * self.block_size_z


@dataclass
class BlockCutResult:
    intact: int
    recovery_percent: float
    psi_rad: float
    theta_rad: float
    phi_rad: float
    dx: float
    dy: float
    evaluations: int

    @property
    def psi_deg(self) -> float:
        return math.degrees(self.psi_rad)


def tri_verts_of(fractures) -> np.ndarray:
    if hasattr(fractures, "vertices") and hasattr(fractures, "triangles"):
        return np.asarray(fractures.vertices, dtype=float)[np.asarray(fractures.triangles)]
    T = np.asarray(fractures, dtype=float)
    return T.reshape(-1, 3, 3) if T.size else np.zeros((0, 3, 3))


def generate_grid(bbox, bx, by, bz, kerf, psi, theta, phi, dx, dy):
    """Block centres whose 4 plan corners lie in the region box, the grid axes and half sizes (CuttingGrid)."""
    minx, miny, minz, maxx, maxy, maxz = bbox
    cx, cy, cz = 0.5 * (minx + maxx), 0.5 * (miny + maxy), 0.5 * (minz + maxz)
    px, py = bx + kerf, by + kerf
    hx, hy, hz = 0.5 * bx, 0.5 * by, 0.5 * bz
    cp, sp, ct, st, cf, sf = math.cos(psi), math.sin(psi), math.cos(theta), math.sin(theta), math.cos(phi), math.sin(phi)
    u = np.array([cp * cf - sp * sf * st, sp * cf + cp * sf * st, -sf * ct])
    v = np.array([-sp * ct, cp * ct, st])
    w = np.array([cp * sf + sp * cf * st, sp * sf - cp * cf * st, cf * ct])
    bound = 0.5 * math.hypot(maxx - minx, maxy - miny) + max(px, py)
    rx, ry = int(math.ceil(bound / px)) + 1, int(math.ceil(bound / py)) + 1
    I, J = np.meshgrid(np.arange(-rx, rx + 1), np.arange(-ry, ry + 1), indexing="ij")
    lx, ly = (I * px).ravel(), (J * py).ravel()
    C = np.c_[cx + lx * u[0] + ly * v[0] + dx, cy + lx * u[1] + ly * v[1] + dy, cz + lx * u[2] + ly * v[2]]
    ok = np.ones(len(C), dtype=bool)
    for sx in (-hx, hx):
        for sy in (-hy, hy):
            wx = C[:, 0] + sx * u[0] + sy * v[0]
            wy = C[:, 1] + sx * u[1] + sy * v[1]
            ok &= (wx >= minx) & (wx <= maxx) & (wy >= miny) & (wy <= maxy)
    return C[ok].reshape(-1, 3), u, v, w, (hx, hy, hz)


def _sat_pairs(centers, u, v, w, hs, tri):
    """13-axis separating-axis test for (box, triangle) pairs; True = they meet (touching counts)."""
    hU, hV, hW = hs
    q0, q1, q2 = tri[:, 0] - centers, tri[:, 1] - centers, tri[:, 2] - centers

    def sep(d0, d1, d2, r):
        return (np.minimum(np.minimum(d0, d1), d2) > r) | (np.maximum(np.maximum(d0, d1), d2) < -r)

    s = np.zeros(len(centers), dtype=bool)
    for a, r in ((u, hU), (v, hV), (w, hW)):
        s |= sep(q0 @ a, q1 @ a, q2 @ a, r)
    e0, e1, e2 = q1 - q0, q2 - q1, q0 - q2
    n = np.cross(e0, -e2)
    rn = np.abs(n @ u) * hU + np.abs(n @ v) * hV + np.abs(n @ w) * hW
    d = np.einsum("ij,ij->i", q0, n)
    s |= (np.einsum("ij,ij->i", n, n) > _EPS) & ((d > rn) | (d < -rn))
    for a in (u, v, w):
        for e in (e0, e1, e2):
            c = np.cross(a, e)
            rc = np.abs(c @ u) * hU + np.abs(c @ v) * hV + np.abs(c @ w) * hW
            s |= (np.einsum("ij,ij->i", c, c) >= _EPS) & sep(np.einsum("ij,ij->i", q0, c),
                                                            np.einsum("ij,ij->i", q1, c),
                                                            np.einsum("ij,ij->i", q2, c), rc)
    return ~s


def grid_hits(bbox, tri, tmin, tmax, o: BlockCutOptions, psi, theta, phi, dx, dy):
    """(centres, u, v, w, half sizes, hit mask) of one pose: AABB broadphase, then the exact SAT."""
    C, u, v, w, hs = generate_grid(bbox, o.block_size_x, o.block_size_y, o.block_size_z, o.kerf,
                                   psi, theta, phi, dx, dy)
    M = len(C)
    hit = np.zeros(M, dtype=bool)
    if M == 0 or len(tri) == 0:
        return C, u, v, w, hs, hit
    e = np.abs(np.c_[u, v, w]) @ np.asarray(hs)
    bmin, bmax = C - e, C + e
    ov = np.ones((M, len(tri)), dtype=bool)
    for ax in range(3):
        ov &= (bmin[:, ax][:, None] <= tmax[None, :, ax]) & (bmax[:, ax][:, None] >= tmin[None, :, ax])
    bi, ti = np.nonzero(ov)
    if bi.size:
        anyp = np.zeros(bi.size, dtype=bool)
        for s in range(0, bi.size, 200000):
            t = min(s + 200000, bi.size)
            anyp[s:t] = _sat_pairs(C[bi[s:t]], u, v, w, hs, tri[ti[s:t]])
        np.logical_or.at(hit, bi, anyp)
    return C, u, v, w, hs, hit


def _frange(a, b, step):
    out, x = [], a
    while x <= b + 1e-9:
        out.append(x)
        x += step
    return out


def solve(bbox, fractures, o: BlockCutOptions, progress: Optional[Callable[[int, int], None]] = None
          ) -> BlockCutResult:
    """Sweep psi x theta x phi x dx x dy (C# float accumulation with the +1e-9 guard) and keep the first pose with
    the most intact blocks."""
    tri = tri_verts_of(fractures)
    tmin, tmax = (tri.min(1), tri.max(1)) if len(tri) else (np.zeros((0, 3)), np.zeros((0, 3)))
    th = o.theta_max_rad if o.theta_max_rad > 0 else 0.0
    ph = o.phi_max_rad if o.phi_max_rad > 0 else 0.0
    psis = _frange(o.psi_start_rad, o.psi_stop_rad, o.psi_step_rad)
    thetas = _frange(-th, th, o.theta_step_rad if o.theta_step_rad > 0 else 1.0)
    phis = _frange(-ph, ph, o.phi_step_rad if o.phi_step_rad > 0 else 1.0)
    dxs = _frange(-o.dx_max, o.dx_max, o.dx_step)
    dys = _frange(-o.dy_max, o.dy_max, o.dy_step)
    total = len(psis) * len(thetas) * len(phis) * len(dxs) * len(dys)
    best, pose, n = -1, (o.psi_start_rad, 0.0, 0.0, 0.0, 0.0), 0
    for psi in psis:
        for theta in thetas:
            for phi in phis:
                for dx in dxs:
                    for dy in dys:
                        n += 1
                        C, *_, hit = grid_hits(bbox, tri, tmin, tmax, o, psi, theta, phi, dx, dy)
                        cnt = int(len(C) - hit.sum())
                        if cnt > best:
                            best, pose = cnt, (psi, theta, phi, dx, dy)
                        if progress is not None and n % 200 == 0:
                            progress(n, total)
    sx, sy, sz = bbox[3] - bbox[0], bbox[4] - bbox[1], bbox[5] - bbox[2]
    den = max(sx * sy * sz - (sx * sy * o.kerf * 0.5 if o.kerf > 0 else 0.0), 1e-12)
    return BlockCutResult(best, best * o.block_volume / den * 100.0, *pose, n)


def count_intact(bbox, fractures, o: BlockCutOptions, psi, theta=0.0, phi=0.0, dx=0.0, dy=0.0) -> int:
    tri = tri_verts_of(fractures)
    tmin, tmax = (tri.min(1), tri.max(1)) if len(tri) else (np.zeros((0, 3)), np.zeros((0, 3)))
    C, *_, hit = grid_hits(bbox, tri, tmin, tmax, o, psi, theta, phi, dx, dy)
    return int(len(C) - hit.sum())


# ------------------------------------------------------------------ RecoveryCascade (Eq. 12)
@dataclass
class ScaleSpec:
    """One scale: the solver options and the minimum marketable volume a cracked remnant needs to be routed here."""
    options: BlockCutOptions
    min_marketable_volume: float
    value_per_block: float = 1.0
    label: str = "scale"

    def __post_init__(self):
        if not self.min_marketable_volume >= 0:
            raise ValueError("min_marketable_volume must be >= 0")

    @property
    def block_volume(self) -> float:
        return self.options.block_volume

    @property
    def inflated_volume(self) -> float:
        o, k = self.options, self.options.kerf
        return (o.block_size_x + k) * (o.block_size_y + k) * (o.block_size_z + k)


@dataclass
class CascadeTier:
    scale: int
    label: str
    count: int = 0
    volume: float = 0.0
    value: float = 0.0
    cut_surface_area: float = 0.0
    kerf_volume: float = 0.0
    blocks: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[float, float, float]]] = field(
        default_factory=list)                              # (centre, u, v, w, half sizes) of each recovered block


@dataclass
class CascadeResult:
    tiers: List[CascadeTier]
    cracked_routed: int
    residual_count: int
    residual_volume: float
    tested_volume: float

    @property
    def total_count(self) -> int:
        return sum(t.count for t in self.tiers)

    @property
    def total_volume(self) -> float:
        return sum(t.volume for t in self.tiers)

    @property
    def total_value(self) -> float:
        return sum(t.value for t in self.tiers)

    @property
    def recovery_fraction(self) -> float:
        """Recovered volume / FULL tested volume (no kerf term, unlike recovery_percent)."""
        return self.total_volume / self.tested_volume if self.tested_volume > 1e-12 else 0.0

    @property
    def bcsdbbv(self) -> float:
        """Cutting-surface area per unit recovered value (Jalalian et al. 2023, I11)."""
        a = sum(t.cut_surface_area for t in self.tiers)
        return a / self.total_value if self.total_value > 1e-12 else 0.0


def _aabb_of_obb(c, u, v, w, hs):
    P = np.asarray([c + sx * hs[0] * u + sy * hs[1] * v + sz * hs[2] * w
                    for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    mn, mx = P.min(0), P.max(0)
    mx = np.where(mx - mn < 1e-6, mn + 1e-6, mx)
    return (float(mn[0]), float(mn[1]), float(mn[2]), float(mx[0]), float(mx[1]), float(mx[2]))


def run_cascade(bbox, fractures, scales: Sequence[ScaleSpec], keep_blocks: bool = True) -> CascadeResult:
    """RecoveryCascade.Run over the tested region (coarse to fine scales)."""
    if bbox is None:
        raise ValueError("bbox is required")
    if not scales:
        raise ValueError("scales must be non-empty")
    tri = tri_verts_of(fractures)
    tmin, tmax = (tri.min(1), tri.max(1)) if len(tri) else (np.zeros((0, 3)), np.zeros((0, 3)))
    tiers = [CascadeTier(i, s.label) for i, s in enumerate(scales)]
    acc = {"routed": 0, "res_n": 0, "res_v": 0.0}

    def rec(region, s):
        if s >= len(scales):
            return
        spec = scales[s]
        r = solve(region, tri, spec.options)
        C, u, v, w, hs, hit = grid_hits(region, tri, tmin, tmax, spec.options, r.psi_rad, r.theta_rad, r.phi_rad,
                                        r.dx, r.dy)
        vol, kerf_v = spec.block_volume, max(0.0, spec.inflated_volume - spec.block_volume)
        sa = 2.0 * (4 * hs[0] * hs[1] + 4 * hs[1] * hs[2] + 4 * hs[0] * hs[2])
        finer = s + 1 < len(scales)
        vmin = scales[s + 1].min_marketable_volume if finer else 0.0
        t = tiers[s]
        for i in range(len(C)):
            if not hit[i]:
                t.count += 1
                t.volume += vol
                t.value += spec.value_per_block
                t.cut_surface_area += sa
                t.kerf_volume += kerf_v
                if keep_blocks:
                    t.blocks.append((C[i].copy(), u, v, w, hs))
            else:
                child = _aabb_of_obb(C[i], u, v, w, hs)
                cv = (child[3] - child[0]) * (child[4] - child[1]) * (child[5] - child[2])
                if finer and cv >= vmin:
                    acc["routed"] += 1
                    rec(child, s + 1)
                else:
                    acc["res_n"] += 1
                    acc["res_v"] += vol

    rec(tuple(float(x) for x in bbox), 0)
    tested = (bbox[3] - bbox[0]) * (bbox[4] - bbox[1]) * (bbox[5] - bbox[2])
    return CascadeResult(tiers, acc["routed"], acc["res_n"], acc["res_v"], tested)


def cascade_scales(dims: Sequence[Tuple[float, float, float]], kerf: float, psi_stop_rad: float,
                   psi_step_rad: float, dx_max: float, dx_step: float, dy_max: float, dy_step: float,
                   finer_psi_step_rad: float = math.radians(9.0)) -> List[ScaleSpec]:
    """Coarse to fine scales; finer scales use a coarser psi step (wall-clock bound, a modelling choice) and a minimum
    marketable volume equal to their own block volume."""
    out = []
    for i, (bx, by, bz) in enumerate(dims):
        o = BlockCutOptions(bx, by, bz, kerf, 0.0, psi_stop_rad, psi_step_rad if i == 0 else finer_psi_step_rad,
                            dx_max, dx_step, dy_max, dy_step)
        out.append(ScaleSpec(o, bx * by * bz, label="scale%d_%gx%gx%g" % (i, bx, by, bz)))
    return out


def plane_fracture(bbox, point, normal, extend: float = 0.05) -> np.ndarray:
    """A planar fracture through `point` with `normal` as two triangles of a square that covers the region box (half
    side = the box diagonal x (1 + extend)). For synthetic tests and examples."""
    n = np.asarray(normal, dtype=float)
    n /= np.linalg.norm(n)
    a = np.cross(n, [0, 0, 1.0]) if abs(n[2]) < 0.9 else np.cross(n, [1.0, 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    lo, hi = np.asarray(bbox[:3], dtype=float), np.asarray(bbox[3:], dtype=float)
    r = float(np.linalg.norm(hi - lo)) * (1.0 + extend)
    p = np.asarray(point, dtype=float)
    Q = [p - r * a - r * b, p + r * a - r * b, p + r * a + r * b, p - r * a + r * b]
    return np.asarray([[Q[0], Q[1], Q[2]], [Q[0], Q[2], Q[3]]])
