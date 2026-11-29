# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Stock simulation on the GPU: the switch, the dispatch per cutter type, and the stated bounds.

The studio's stock simulations (studio.process.simulate_stock, the replay of a posted program, the rest step's
leftover stock in studio.livestock) and the statue example's stock step cut a dense SDF stock (lithocam.sdfstock)
move by move. Where a GPU is present, the moves of the tool models the GPU kernel has (ball end mills with their
flutes, flat and bull-nose end mills, disc saws, tapered ball and V tools as round cones) are cut on the GPU in
batches by lithocam.gpu.sdf (float32); wires and chisels stay on the CPU, in program order between the batches.

Switch (default on where available, owner decision 2026-11-17):
  LITHOCAM_GPU_STOCK   unset or 1: the GPU for runs of at least MIN_MOVES cutting moves (the measured break-even)
                       when warp-lang and a CUDA device are present, else the CPU; "always": the GPU at any size;
                       0 (or off, no, false): the CPU.
  LITHOCAM_FORCE_CPU=1 forces the CPU (lithocam.gpu.available), as does a missing warp-lang or CUDA device.
Every run states the path that produced it (the stock run's messages and its `device`).

Bounds (GPU minus CPU stock, measured by tests/test_gpu_stock.py and the 2026-11-17 runs, docs/GPU.md): the field
differs by float32 roundoff of the tool distance. OVER_MM bounds over-removal (the GPU field above the CPU one: more
stone removed; it could hide a gouge or report stone as removed that is not), UNDER_MM under-removal. A figure read
from a GPU stock near a threshold is widened by these (see `widen`), or recomputed on the CPU.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import available, why_not

ENV_GPU_STOCK = "LITHOCAM_GPU_STOCK"
MIN_MOVES = 1250             # 6.4x at 1,257 moves on the relief (2026-11-17, 30 W; smaller runs not measured)
GPU_KINDS = ("ball", "cylinder", "disc", "cone")
OVER_MM = 1e-4               # stated bound of over-removal, mm (measured maxima are below it, docs/GPU.md)
UNDER_MM = 1e-4              # stated bound of under-removal, mm


def requested() -> str:
    """From LITHOCAM_GPU_STOCK: '' (0, off, no, false: the CPU), 'always' (the GPU at any size) or '1' (unset, 1 or
    anything else: the GPU above the break-even where one is available)."""
    v = os.environ.get(ENV_GPU_STOCK, "").strip().lower()
    if v in ("always", "force"):
        return "always"
    return "" if v in ("0", "off", "no", "false") else "1"


def choose(n_moves: int) -> Tuple[bool, str]:
    """(use the GPU, why) for a run of n_moves cutting moves the GPU kernel can take."""
    r = requested()
    if not r:
        return False, ENV_GPU_STOCK + "=0"
    if not available():
        return False, why_not()
    if r != "always" and n_moves < MIN_MOVES:
        return False, "{} moves, below the break-even of {} ({}=always overrides)".format(n_moves, MIN_MOVES,
                                                                                         ENV_GPU_STOCK)
    return True, "GPU ({} moves)".format(n_moves)


def widen(value_mm: float, kind: str) -> float:
    """A thickness read from a GPU stock, widened so it is never reported better than the CPU stock could be.
    'leftover' (stone left over the part; over-removal would shrink it): + OVER_MM. 'gouge' (depth cut into the
    part; under-removal would shrink it): + UNDER_MM."""
    if kind == "leftover":
        return float(value_mm) + OVER_MM
    if kind == "gouge":
        return float(value_mm) + UNDER_MM
    raise ValueError("kind is 'leftover' or 'gouge'")


def material_widened(sdf: np.ndarray, before: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(stone, gone) voxel masks of a GPU field, widened: stone where the CPU field could still be stone (sdf below
    OVER_MM), gone where the CPU field could already be air (sdf at or above -UNDER_MM). Counting leftover with
    `stone` and gouge with `gone` never reports either better than the CPU stock would. With `before` (the field
    before the GPU cuts) only the voxels the GPU changed are widened; the others hold the CPU's own values (a voxel
    of the start stock at exactly 0 is not stone on either device)."""
    s = np.asarray(sdf)
    w = np.ones(s.shape, bool) if before is None else (s != np.asarray(before))
    return (s < 0) | (w & (s < np.float32(OVER_MM))), (s >= 0) | (w & (s >= np.float32(-UNDER_MM)))


ZMAP_GPU_KINDS = ("Bull",)    # the ship table (docs/GPU.md): Z-map ball and flat stay on the threaded C++ kernel
ZMAP_MIN_MOVES = 15_000       # bull nose: 3.0x at 13,134 moves, 6.1x at 119 k, 6.4x at 478 k (30 W, 4 threads)


def zmap_cut(zm, cutter, passes) -> bool:
    """studio.core.cut_passes_arrays on the GPU (lithocam.gpu.zmap.stamp) when the switch is on, the cutter kind is
    in ZMAP_GPU_KINDS and the run has at least ZMAP_MIN_MOVES moves ("always": any size). passes: (n, 3) or (n, 4)
    arrays as cut_passes_arrays takes them. Returns False (nothing cut) when the CPU must cut."""
    r = requested()
    if not r or str(cutter.kind).split(".")[-1] not in ZMAP_GPU_KINDS:
        return False
    if r != "always" and sum(max(len(a) - 1, 0) for a in passes) < ZMAP_MIN_MOVES:   # an upper bound of the moves
        return False
    if not available():
        return False
    from . import zmap as Z
    P = [np.c_[a, np.ones(len(a))] if a.shape[1] == 3 else a for a in passes if len(a)]
    moves = Z.moves_from_passes(P)
    if r != "always" and len(moves) < ZMAP_MIN_MOVES:
        return False
    H = np.asarray(zm.z, dtype=float).reshape(int(zm.ny), int(zm.nx))
    zm.z = Z.stamp(H, zm.x0, zm.y0, zm.cell, cutter, moves).ravel().tolist()
    return True


def move_prims(stock, model: Dict[str, object], P0: np.ndarray, P1: np.ndarray, step, prims=None):
    """GPU primitives of moves between tool poses P0[i] -> P1[i] (M, 4, 4), work frame, mm, for a studio.process tool
    model, with the same geometry as studio.process.cut_step. Raises ValueError for a model the kernel has not."""
    from . import sdf as G
    prims = G.Prims() if prims is None else prims
    P0, P1 = np.asarray(P0, float).reshape(-1, 4, 4), np.asarray(P1, float).reshape(-1, 4, 4)
    step = np.asarray(step, np.int64).reshape(-1)
    if not len(P0):
        return prims
    k = model["kind"]
    a0, a1 = -P0[:, :3, 2], -P1[:, :3, 2]                      # tool axis, tip to holder
    t0, t1 = P0[:, :3, 3], P1[:, :3, 3]
    cell = stock.cell
    if k == "ball":
        r = float(model["r"])
        c0, c1 = t0 + r * a0, t1 + r * a1
        G.capsule_prims(stock, c0, c1, r, step, 12.0, prims)
        fl = float(model.get("flute", 0.0))
        if fl > 0:
            rep, tips, axes, _ = G.sweep_samples(cell, c0, c1, a0, a1)
            G.roundcyl_prims(stock, tips, axes, fl / 2, fl / 2, r, 0.0, step[rep], prims)
        return prims
    if k == "cylinder":
        r, L = float(model["r"]), float(model["length"])
        c = min(max(float(model["corner_r"]), 0.0), r, L / 2)
        rep, tips, axes, _ = G.sweep_samples(cell, t0, t1, a0, a1)
        G.roundcyl_prims(stock, tips, axes, L / 2, L / 2, r, c, step[rep], prims)
        return prims
    if k == "disc":
        rep, tips, axes, _ = G.sweep_samples(cell, t0, t1, P0[:, :3, 2], P1[:, :3, 2])
        G.roundcyl_prims(stock, tips, axes, 0.0, float(model["kerf"]) / 2, float(model["R"]), 0.0, step[rep], prims)
        return prims
    if k == "cone":
        r1, r2, ab = float(model["r1"]), float(model["r2"]), float(model["ab"])
        rep, tips, _, s = G.sweep_samples(cell, t0, t1, a0)
        ax = a0[rep] * (1 - s)[:, None] + a1[rep] * s[:, None]
        ax = ax / np.linalg.norm(ax, axis=1, keepdims=True)
        A = tips + ax * r1
        G.cone_prims(stock, A, A + ax * ab, r1, r2, step[rep], prims)
        return prims
    raise ValueError("no GPU stock model for a '{}' tool".format(k))


class StockCutter:
    """Cuts moves into an SdfStock in program order. Moves of GPU_KINDS are queued (`add`) and cut on the device in
    batches (`flush`, which returns the removed volume per queued move); `host()` flushes and returns the stock with
    its field on the host (for a CPU cut, a mesh or a volume); after changing stock.sdf on the host call `changed()`.
    With gpu=False every queued move is cut by studio.process.cut_step on the host (the reference)."""

    def __init__(self, stock, gpu: bool, batch_moves: int = 50_000):
        self.stock = stock
        self.gpu = bool(gpu)
        self.batch = int(batch_moves)
        self.queue: List[Tuple[dict, np.ndarray, np.ndarray]] = []
        self.n = 0
        self.grid = None
        if self.gpu:
            from .sdf import DeviceGrid
            self.grid = DeviceGrid(stock)

    @property
    def info(self) -> Dict[str, object]:
        return dict(self.grid.info) if self.grid is not None else {"device": "cpu"}

    def add(self, model: dict, P0: np.ndarray, P1: np.ndarray) -> None:
        P0, P1 = np.asarray(P0, float).reshape(-1, 4, 4), np.asarray(P1, float).reshape(-1, 4, 4)
        self.queue.append((model, P0, P1))
        self.n += len(P0)

    def flush(self) -> np.ndarray:
        """Cut the queued moves; their removed volumes (mm3) in queue order."""
        q, self.queue, n = self.queue, [], self.n
        self.n = 0
        if not q:
            return np.zeros(0)
        if not self.gpu:
            from ..studio.process import cut_step
            return np.array([cut_step(self.stock, m, P0[i], P1[i]) for m, P0, P1 in q for i in range(len(P0))])
        from .sdf import Prims
        out = np.zeros(n)
        base = 0
        start = 0
        prims, cnt = Prims(), 0
        for m, P0, P1 in q:
            move_prims(self.stock, m, P0, P1, np.arange(base, base + len(P0)) - start, prims)
            base += len(P0)
            cnt += len(P0)
            if cnt >= self.batch:
                out[start:base] = self.grid.cut(_by_step(prims), base - start)
                prims, cnt, start = Prims(), 0, base
        if base > start:
            out[start:base] = self.grid.cut(_by_step(prims), base - start)
        return out

    def host(self):
        if self.queue:
            raise RuntimeError("flush the queued moves first")
        if self.grid is not None:
            self.grid.sync()
        return self.stock

    def changed(self) -> None:
        if self.grid is not None:
            self.grid.upload()


def _by_step(prims):
    """The primitives sorted by step (stable): a tile then applies them in move order."""
    from .sdf import Prims
    arr = prims.arrays()
    if arr is None:
        return prims
    o = np.argsort(arr[-1], kind="stable")
    out = Prims()
    kind, pa, pb, par, lo, hi, step = (a[o] for a in arr)
    out.kind, out.pa, out.pb, out.par, out.lo, out.hi, out.step = [kind], [pa], [pb], [par], [lo], [hi], [step]
    return out
