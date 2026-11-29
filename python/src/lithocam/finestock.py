# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""A finer stock on grids cropped to the regions being cut (opt-in; off by default).

The statue example's stock step (examples/statue_turntable.py, stock_stages) cuts one dense SDF stock over the whole
stock box at the example's sim_cell (5 mm on the IRB 6700). Its leftover thicknesses come from a voxel distance
transform (about +-0.6 cell, +-3 mm at 5 mm) and its stone and gouge volumes from whole voxels. Robot-milled stone
reaches about 0.3 to 0.7 mm RMS after finishing, and the example's leftover rule is 1 mm. This module cuts the same
moves, in the same order, into one more stock per region at a finer cell, on a grid that covers only the region's
faces plus a margin, and reads the leftover at the faces from the stored distance instead of from voxel counts.

Switch:
  LITHOCAM_FINE_STOCK              unset, empty, 0, off, no, false: off (the default; nothing here runs). A number:
                                   the cell in mm (1 for 1 mm cells; 0.5 is accepted). on, yes, true: 1 mm.
  LITHOCAM_FINE_STOCK_MAX_VOXELS   largest crop, voxels (default MAX_VOXELS = 300 million = 1.2 GB of float32). A
                                   larger crop is refused with the reason in the result; nothing is cut for it.

Device: the GPU path of lithocam.gpu.stock (StockCutter on the device) when gpu.stock.choose allows it, else the CPU
(StockCutter(gpu=False), which is studio.process.cut_step move by move, the reference). GPU minus CPU per voxel lies
within gpu.stock.OVER_MM (over-removal) and UNDER_MM (under-removal), 1e-4 mm (tests/test_gpu_finestock.py); the
area figures of a GPU stock count a face against its threshold widened by these bounds, so they never read better
than the CPU stock could.

Only moves whose swept tool can reach the crop are cut into it (`moves_near`: the tool's reach around both tips,
grown by the band; a move outside changes no voxel of the crop on either device, so the filter changes no value).

Figures per stage and crop (`surface`): the signed leftover s = -sdf at the centroid of every face of the region
(trilinear between voxel centres), area weighted: s > 0 stone left on the face, s < 0 the tool went past it. The
stored distance is clamped to +-band cells (3 mm at 1 mm cells), so s is clamped there too; the area fractions at
0.3, 0.7 and 1 mm are below the clamp from cell 0.34 mm up. Error sources of s (measured in the 2026-11-21 report):
trilinear interpolation of the stored distance near curved cut faces and cusps between passes (shrinks with the cell),
the pose sampling of sampled tools at <= cell/2 (scallop below cell/8), float32 (1e-4 mm), and the start stock (a
planned rough stock at its own cell, resampled), which holds where no tool reached.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .sdfstock import SdfStock

ENV_FINE_STOCK = "LITHOCAM_FINE_STOCK"
ENV_MAX_VOXELS = "LITHOCAM_FINE_STOCK_MAX_VOXELS"
MAX_VOXELS = 300_000_000
MARGIN_MM = 10.0             # crop margin around the region's faces
BAND = 3.0                   # narrow band, cells (as process.stock_box)
THRESHOLDS_MM = (0.3, 0.7, 1.0)


def requested() -> float:
    """The cell (mm) asked by LITHOCAM_FINE_STOCK, 0.0 when off (the default)."""
    v = os.environ.get(ENV_FINE_STOCK, "").strip().lower()
    if v in ("", "0", "off", "no", "false"):
        return 0.0
    if v in ("on", "yes", "true"):
        return 1.0
    try:
        c = float(v)
    except ValueError:
        raise ValueError("{} is a cell in mm (e.g. 1) or 0 / off, not '{}'".format(ENV_FINE_STOCK, v))
    if not (c > 0.0 and math.isfinite(c)):
        raise ValueError("{} must be a positive cell in mm, not '{}'".format(ENV_FINE_STOCK, v))
    return c


def max_voxels() -> int:
    v = os.environ.get(ENV_MAX_VOXELS, "").strip()
    return int(float(v)) if v else MAX_VOXELS


# ---------------------------------------------------------------- crops
@dataclass
class Crop:
    """A region's crop: the box [lo, hi] (mm, part frame) the grid covers, the faces whose leftover it reports."""
    name: str
    lo: np.ndarray
    hi: np.ndarray
    surfaces: Dict[str, Tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)   # label: (centroids, areas)


def face_points(V, F, mask=None) -> Tuple[np.ndarray, np.ndarray]:
    """Centroids (n, 3) and areas (n,) of the faces of (V, F) in mask (all when None)."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    if mask is not None:
        F = F[np.asarray(mask, bool)]
    T = V[F]
    return T.mean(1), 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)


def margin_for(cell: float, band: float = BAND) -> float:
    """Crop margin (mm): MARGIN_MM, at least band + 2 cells, so the faces lie deeper in the grid than the band a cut
    updates (a capsule clipped at the grid's edge then changes no value the faces read)."""
    return max(MARGIN_MM, (band + 2.0) * cell)


def crop_of(name: str, V, F, mask, cell: float = 1.0, margin: Optional[float] = None,
            extra: Optional[Dict] = None) -> Crop:
    """The crop around the faces of (V, F) in mask (all when None), grown by margin mm (margin_for(cell) when None).
    extra: more surfaces {label: (V, F, mask)} whose faces inside the faces' box are also reported."""
    margin = margin_for(cell) if margin is None else float(margin)
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    sel = F if mask is None else F[np.asarray(mask, bool)]
    if not len(sel):
        raise ValueError("crop '{}': no faces".format(name))
    pts = V[sel.ravel()]
    lo, hi = pts.min(0) - margin, pts.max(0) + margin
    c = Crop(name, lo, hi)
    c.surfaces["part"] = face_points(V, F, mask)
    for lab, (Ve, Fe, me) in (extra or {}).items():
        P, A = face_points(Ve, Fe, me)
        inb = np.all((P >= lo + margin) & (P <= hi - margin), axis=1)
        c.surfaces[lab] = (P[inb], A[inb])
    return c


def grid_shape(lo, hi, cell: float, pad: int = 2) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """Origin and shape of the grid SdfStock builds over [lo, hi] (SdfStock._grid_for)."""
    return SdfStock._grid_for(lo, hi, cell, pad)


def estimate(lo, hi, cell: float) -> Dict[str, object]:
    """Voxels and float32 bytes of the grid over [lo, hi] at cell (one field; the host also keeps a copy and masks)."""
    _, shape = grid_shape(lo, hi, cell)
    n = int(np.prod(shape))
    return {"shape": [int(x) for x in shape], "voxels": n, "field_mb": round(n * 4 / 2 ** 20, 1)}


def box_field(stock: SdfStock, blo, bhi) -> SdfStock:
    """Fill stock.sdf with the box [blo, bhi] as SdfStock.from_box computes it (clamped to the band), on the stock's
    own grid."""
    blo, bhi = np.asarray(blo, float), np.asarray(bhi, float)
    xs = [stock.origin[k] + stock.cell * np.arange(stock.shape[k]) for k in range(3)]
    c, h = (blo + bhi) / 2, (bhi - blo) / 2
    qx = np.abs(xs[0] - c[0])[:, None, None] - h[0]
    qy = np.abs(xs[1] - c[1])[None, :, None] - h[1]
    qz = np.abs(xs[2] - c[2])[None, None, :] - h[2]
    outside = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2 + np.maximum(qz, 0) ** 2)
    inside = np.minimum(np.maximum(qx, np.maximum(qy, qz)), 0.0)
    lim = stock.band * stock.cell
    stock.sdf[...] = np.clip(outside + inside, -lim, lim).astype(np.float32)
    return stock


RESAMPLE_BLOCK = 1_000_000   # voxels per block of x slices in resample (about 40 MB of float64 temporaries each)


def resample(src: SdfStock, dst: SdfStock) -> SdfStock:
    """Trilinear resample of src onto dst's grid (in place; outside src's grid is air), clamped to dst's band: the
    rule of the statue example's resample_stock. Both grids are axis aligned, so the eight corner indices and the
    three weight factors of a voxel are separable per axis: they are computed once per axis and gathered with
    np.ix_ over blocks of x slices (on LITHOCAM_THREADS threads, each block written alone). Every value is the same
    float64 arithmetic in the same order as the per-slice reference `_resample_slices` ((wx * wy) * wz times the
    corner, the corners summed in the same order), so the field is bit for bit the reference's
    (tests/test_speed4_host.py)."""
    lim = dst.band * dst.cell
    S_ = src.sdf
    n = np.array(S_.shape)
    nx, ny, nz = dst.shape
    ix = (dst.origin[0] + dst.cell * np.arange(nx) - src.origin[0]) / src.cell
    iy = (dst.origin[1] + dst.cell * np.arange(ny) - src.origin[1]) / src.cell
    iz = (dst.origin[2] + dst.cell * np.arange(nz) - src.origin[2]) / src.cell
    axes = []
    for k, f in enumerate((ix, iy, iz)):
        i0 = np.floor(f).astype(np.int64)
        t = f - i0
        ok = (i0 >= 0) & (i0 + 1 < n[k])
        lo = np.where(ok, i0, 0)                 # any valid index where not ok: the value is replaced by lim
        axes.append((t, ok, lo, np.where(ok, i0 + 1, 0)))
    (tx, okx, x0, x1), (ty, oky, y0, y1), (tz, okz, z0, z1) = axes
    wy = (1 - ty[:, None], ty[:, None])
    wz = (1 - tz[None, :], tz[None, :])
    jy, jz = (y0, y1), (z0, z1)
    okyz = oky[:, None] & okz[None, :]

    def block(a, b):
        wx = (1 - tx[a:b, None, None], tx[a:b, None, None])
        jx = (x0[a:b], x1[a:b])
        val = np.zeros((b - a, ny, nz))
        for dx in (0, 1):
            for dy in (0, 1):
                wxy = wx[dx] * wy[dy][None]
                for dz in (0, 1):
                    val += (wxy * wz[dz][None]) * S_[np.ix_(jx[dx], jy[dy], jz[dz])]
        ok = okx[a:b, None, None] & okyz[None]
        dst.sdf[a:b] = np.clip(np.where(ok, val, lim), -lim, lim).astype(np.float32)

    step = max(1, int(RESAMPLE_BLOCK // max(ny * nz, 1)))
    blocks = [(a, min(nx, a + step)) for a in range(0, nx, step)]
    nt = min(_threads(), len(blocks))
    if nt <= 1:
        for a, b in blocks:
            block(a, b)
    else:                                       # disjoint x blocks: the values do not depend on the thread count
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(nt) as ex:
            list(ex.map(lambda ab: block(*ab), blocks))
    return dst


def _threads() -> int:
    """LITHOCAM_THREADS (0 or unset: one per logical CPU), as studio.core.threads."""
    try:
        n = int(os.environ.get("LITHOCAM_THREADS", "0"))
    except ValueError:
        n = 0
    return n if n > 0 else (os.cpu_count() or 1)


def _resample_slices(src: SdfStock, dst: SdfStock) -> SdfStock:
    """The per-slice reference of `resample` (the code before 2026-11-21 speed4), kept for the equality test."""
    lim = dst.band * dst.cell
    S_ = src.sdf
    n = np.array(S_.shape)
    iy = (dst.origin[1] + dst.cell * np.arange(dst.shape[1]) - src.origin[1]) / src.cell
    iz = (dst.origin[2] + dst.cell * np.arange(dst.shape[2]) - src.origin[2]) / src.cell
    Y, Z = np.meshgrid(iy, iz, indexing="ij")
    for i in range(dst.shape[0]):
        x = (dst.origin[0] + dst.cell * i - src.origin[0]) / src.cell
        P = np.stack([np.full(Y.shape, x), Y, Z], -1)
        i0 = np.floor(P).astype(np.int64)
        t = P - i0
        ok = np.all((i0 >= 0) & (i0 + 1 < n), axis=-1)
        val = np.zeros(Y.shape)
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = (t[..., 0] if dx else 1 - t[..., 0]) * (t[..., 1] if dy else 1 - t[..., 1]) * \
                        (t[..., 2] if dz else 1 - t[..., 2])
                    j = np.where(ok[..., None], i0 + [dx, dy, dz], 0)
                    val += w * S_[j[..., 0], j[..., 1], j[..., 2]]
        dst.sdf[i] = np.clip(np.where(ok, val, lim), -lim, lim).astype(np.float32)
    return dst


def snapped(crop: Crop, cell: float, base) -> Tuple[np.ndarray, np.ndarray]:
    """The crop's box [lo, hi] moved out to the lattice of the stock box grid at cell (base = the stock box's low
    corner): the crop grid is then a sub-grid of process.stock_box(station, cell), voxel for voxel."""
    base = np.asarray(base, float)
    lo = base + np.floor((np.asarray(crop.lo, float) - base) / cell + 1e-9) * cell
    hi = base + np.ceil((np.asarray(crop.hi, float) - base) / cell - 1e-9) * cell
    return lo, hi


def crop_stock(crop: Crop, cell: float, stock_box: Optional[Tuple] = None, initial: Optional[SdfStock] = None,
               band: float = BAND) -> SdfStock:
    """The crop's grid at cell (on the stock box's lattice when stock_box is given): the initial stock resampled
    onto it, else the station's stock box (lo, hi)."""
    lo, hi = (crop.lo, crop.hi) if stock_box is None else snapped(crop, cell, stock_box[0])
    origin, shape = grid_shape(lo, hi, cell)
    st = SdfStock(np.zeros(shape, np.float32), origin, cell, band)
    if initial is not None:
        return resample(initial, st)
    if stock_box is None:
        raise ValueError("a crop needs the initial stock or the stock box")
    return box_field(st, stock_box[0], stock_box[1])


def sample(stock: SdfStock, P) -> np.ndarray:
    """Trilinear value of stock.sdf at points P (n, 3); NaN outside the grid."""
    P = np.asarray(P, float).reshape(-1, 3)
    f = (P - stock.origin) / stock.cell
    i0 = np.floor(f).astype(np.int64)
    t = f - i0
    ok = np.all((i0 >= 0) & (i0 + 1 < np.array(stock.shape)), axis=1)
    i0 = np.where(ok[:, None], i0, 0)
    out = np.zeros(len(P))
    s = stock.sdf
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1]) * \
                    (t[:, 2] if dz else 1 - t[:, 2])
                out += w * s[i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz]
    return np.where(ok, out, np.nan)


# ---------------------------------------------------------------- which moves reach a crop
def tool_reach(model: Dict[str, object]) -> float:
    """An upper bound (mm) of the distance from the tool pose's origin (the tip; the wire's tool0) to any point of the
    tool model as studio.process.cut_step cuts it; inf for a model this does not know."""
    k = model.get("kind")
    if k == "ball":
        return 2 * float(model["r"]) + float(model.get("flute", 0.0))
    if k == "cylinder":
        return float(model["length"]) + float(model["r"])
    if k == "disc":
        return float(model["R"]) + float(model["kerf"])
    if k == "cone":
        return float(model["r1"]) + float(model["ab"]) + float(model["r2"])
    if k == "wire":
        return math.hypot(float(model["half"]), float(model["depth"])) + float(model["r"])
    if k == "chisel":
        L = float(model["length"])
        return L + float(model["width"]) + L * math.tan(math.radians(float(model["half_angle_deg"])))
    return math.inf


def moves_near(stock: SdfStock, model: Dict[str, object], P0: np.ndarray, P1: np.ndarray) -> np.ndarray:
    """Mask of the moves P0[i] -> P1[i] (M, 4, 4) whose swept tool can change a voxel of stock: the box of both tips
    grown by the tool's reach and by the band the cut updates ((band + 1) cells, SdfStock._cut) meets the grid box."""
    R = tool_reach(model)
    if not math.isfinite(R):
        return np.ones(len(P0), bool)
    t0, t1 = np.asarray(P0)[:, :3, 3], np.asarray(P1)[:, :3, 3]
    m = R + (stock.band + 1.0) * stock.cell + stock.cell
    glo, ghi = stock._grid_box()
    lo, hi = np.minimum(t0, t1) - m, np.maximum(t0, t1) + m
    return np.all((hi >= glo) & (lo <= ghi), axis=1)


# ---------------------------------------------------------------- figures
def surface(stock: SdfStock, P: np.ndarray, A: np.ndarray, widen_over: float = 0.0,
            widen_under: float = 0.0) -> Dict[str, object]:
    """Signed leftover s = -sdf at the face centroids P with areas A (mm2), area weighted. widen_over / widen_under:
    the GPU bounds (a leftover counts above a threshold when s + widen_over exceeds it; a gouge when s - widen_under
    is below -threshold)."""
    s = -sample(stock, P)
    ok = np.isfinite(s)
    s, A = s[ok], np.asarray(A, float)[ok]
    tot = float(A.sum())
    lim = stock.band * stock.cell
    if not len(s) or tot <= 0:
        return {"faces": 0}
    o = np.argsort(s)
    cw = np.cumsum(A[o]) / tot

    def pct(q):
        return round(float(s[o][min(int(np.searchsorted(cw, q)), len(s) - 1)]), 3)
    fin = s + widen_over <= 1.0
    af = float(A[fin].sum())
    out = {"faces": int(len(s)), "faces_outside_grid": int((~ok).sum()), "area_cm2": round(tot / 100, 1),
           "clamp_mm": round(lim, 3),
           "leftover_mean_clamped_mm": round(float((s * A).sum() / tot), 3),
           "leftover_rms_clamped_mm": round(float(math.sqrt((s * s * A).sum() / tot)), 3),
           # the faces within the 1 mm rule: the mean and RMS of s there do not depend on the clamp
           "finished_mean_mm": round(float((s[fin] * A[fin]).sum() / af), 3) if af > 0 else None,
           "finished_rms_mm": round(float(math.sqrt((s[fin] ** 2 * A[fin]).sum() / af)), 3) if af > 0 else None,
           "leftover_p05_mm": pct(0.05), "leftover_p50_mm": pct(0.5), "leftover_p95_mm": pct(0.95),
           "leftover_max_mm": round(float(s.max()), 3), "leftover_min_mm": round(float(s.min()), 3)}
    for th in THRESHOLDS_MM:
        out["area_over_{:g}mm_cm2".format(th)] = round(float(A[s + widen_over > th].sum()) / 100, 1)
    out["area_within_1mm_fraction"] = round(af / tot, 4)
    for th in (0.05, 0.3):
        out["area_gouge_over_{:g}mm_cm2".format(th)] = round(float(A[s - widen_under < -th].sum()) / 100, 1)
    return out


# ---------------------------------------------------------------- the run
def _segments_poses(station, robot, ex, tools, models):
    """[(model, P (n, 4, 4), feed move indices k (P[k-1] -> P[k]))] of the expansion's cutting segments, in order."""
    from .studio import process
    out = []
    for seg in ex.segments:
        if not len(seg.q) or not seg.feed.any():
            continue
        if seg.tool not in models:
            try:
                models[seg.tool] = process.tool_model(tools[seg.tool], station.robot, robot)
            except (KeyError, ValueError):
                models[seg.tool] = None
        m = models[seg.tool]
        if m is None:
            continue
        ks = np.nonzero(np.asarray(seg.feed[1:], bool))[0] + 1
        if len(ks):
            out.append((m, process.tool_poses_mm(station, robot, seg), ks))
    return out


def cut_moves(st: SdfStock, segs, gpu: Optional[bool] = None):
    """Cut the moves of segs [(model, P (n, 4, 4), ks)] (P[k-1] -> P[k] for k in ks, in order) that can reach st.
    gpu: None lets gpu.stock.choose decide on the count of GPU moves, False forces the CPU, True asks the GPU at any
    size where one is available. Wires and chisels are cut on the host in program order between the GPU batches.
    Returns (removed mm3, cuts, used the GPU, why, device info, the field before the cuts when the GPU cut, else
    None)."""
    from .gpu import stock as gstock
    from .studio import process
    near = [moves_near(st, m, P[ks - 1], P[ks]) for m, P, ks in segs]
    n_gpu = sum(int(nr.sum()) for (m, _, _), nr in zip(segs, near) if m["kind"] in gstock.GPU_KINDS)
    if gpu is False:
        use_gpu, why = False, "the CPU asked"
    elif gpu is True:
        from . import gpu as G
        use_gpu, why = (True, "GPU asked") if G.available() else (False, G.why_not())
    else:
        use_gpu, why = gstock.choose(n_gpu)
    cutter = gstock.StockCutter(st, gpu=use_gpu)
    before = st.sdf.copy() if use_gpu else None
    removed, cuts = 0.0, 0
    for (m, P, ks), nr in zip(segs, near):
        k = ks[nr]
        if not len(k):
            continue
        if m["kind"] in gstock.GPU_KINDS:
            cutter.add(m, P[k - 1], P[k])
        else:                                       # wire, chisel: on the host, in order
            removed += float(cutter.flush().sum())
            hs = cutter.host()
            removed += sum(process.cut_step(hs, m, P[j - 1], P[j]) for j in k)
            cutter.changed()
        cuts += len(k)
    removed += float(cutter.flush().sum())
    cutter.host()
    return removed, cuts, use_gpu, why, cutter.info, before


def run(station, robot, expansions: Sequence[Tuple[str, object]], tools, part: Tuple, crops: Sequence[Crop],
        cell: float, initial: Optional[SdfStock] = None, blank: Optional[Tuple] = None, gpu: Optional[bool] = None,
        log: Optional[Callable[[str], None]] = print, keep: bool = False):
    """Cut the expansions (in order) into one stock per crop at `cell` and report per stage and crop: cuts in the
    crop, removed volume, stone left outside the part and part cut away (voxels of the crop), and the signed leftover
    at the crop's faces (`surface`). part: (V, F) closed, the leftover is measured against it. initial: the start
    stock (resampled), else the station's stock box. blank: (V, F) of the wire blank (the waste outside it leaves
    after the WireBlank stage, as stock_stages). gpu: None lets gpu.stock.choose decide, False forces the CPU.
    Returns (result dict, {crop name: SdfStock} when keep, else {})."""
    from . import statue as S
    from .gpu import stock as gstock
    t_all = time.perf_counter()
    s = station.stock
    box = ([s["xmin"], s["ymin"], s["zmin"]], [s["xmax"], s["ymax"], s["zmax"]])
    lim = max_voxels()
    res = {"cell_mm": float(cell), "switch": "{}={}".format(ENV_FINE_STOCK, os.environ.get(ENV_FINE_STOCK, "")),
           "max_voxels": lim, "crops": []}
    stocks, live = {}, []
    for c in crops:
        lo, hi = snapped(c, cell, box[0])
        e = estimate(lo, hi, cell)
        rec = {"name": c.name, "lo": [round(float(x), 3) for x in lo], "hi": [round(float(x), 3) for x in hi],
               **e, "faces": {k: int(len(v[0])) for k, v in c.surfaces.items()}, "stages": []}
        res["crops"].append(rec)
        if e["voxels"] > lim:
            rec["refused"] = "{} voxels over the limit of {} ({})".format(e["voxels"], lim, ENV_MAX_VOXELS)
            if log:
                log("    fine stock {}: refused, {}".format(c.name, rec["refused"]))
            continue
        t0 = time.perf_counter()
        st = crop_stock(c, cell, box, initial)
        rec["start_s"] = round(time.perf_counter() - t0, 2)
        t0 = time.perf_counter()
        occ_part = S.occupancy(part[0], part[1], st.origin, st.cell, st.shape)
        rec["part_occupancy_s"] = round(time.perf_counter() - t0, 2)
        live.append((c, rec, st, occ_part))
    models: Dict[str, Optional[dict]] = {}
    for name, ex in expansions:
        t_fk = time.perf_counter()
        segs = _segments_poses(station, robot, ex, tools, models)
        fk_s = time.perf_counter() - t_fk
        for c, rec, st, occ_part in live:
            t0 = time.perf_counter()
            removed, cuts, use_gpu, why, info, before = cut_moves(st, segs, gpu)
            cut_s = time.perf_counter() - t0
            if name == "WireBlank" and blank is not None:
                inside = S.occupancy(blank[0], blank[1], st.origin, st.cell, st.shape)
                st.sdf[~inside] = np.maximum(st.sdf[~inside], np.float32(0.5 * st.cell))
            if use_gpu:
                occ, gone_w = gstock.material_widened(st.sdf, before)
                gone = occ_part & gone_w
                wo, wu = gstock.OVER_MM, gstock.UNDER_MM
            else:
                occ = st.sdf < 0
                gone = occ_part & ~occ
                wo = wu = 0.0
            row = {"program": name, "cuts": cuts, "removed_dm3": round(removed / 1e6, 4),
                   "leftover_dm3": round(float((occ & ~occ_part).sum()) * cell ** 3 / 1e6, 4),
                   "gouge_dm3": round(float(gone.sum()) * cell ** 3 / 1e6, 5),
                   "surface": {lab: surface(st, P_, A_, wo, wu) for lab, (P_, A_) in c.surfaces.items()},
                   "device": info if use_gpu else {"device": "cpu", "why": why},
                   "cut_s": round(cut_s, 2), "fk_s": round(fk_s, 2)}
            rec["stages"].append(row)
            if log:
                sf = row["surface"].get("part", {})
                log("    fine stock {} ({:g} mm) after {}: {} cuts, {:.1f} s on {}; at the faces: over 1 mm {} "
                    "of {} cm2, within 1 mm mean {} mm, RMS {} mm".format(
                        c.name, cell, name, cuts, cut_s, "the GPU" if use_gpu else "the CPU",
                        sf.get("area_over_1mm_cm2"), sf.get("area_cm2"), sf.get("finished_mean_mm"),
                        sf.get("finished_rms_mm")))
    if keep:
        stocks = {c.name: st for c, _, st, _ in live}
    res["bounds"] = {"over_mm": gstock.OVER_MM, "under_mm": gstock.UNDER_MM}
    res["seconds"] = round(time.perf_counter() - t_all, 1)
    return res, stocks
