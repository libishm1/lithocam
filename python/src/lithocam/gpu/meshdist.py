# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Point-to-mesh distance on the GPU, float32: statue.MeshQuery.closest's distance (the nearest triangle found in
the hash cells within ceil(rmax / h) cells of each point; inf where those cells hold no triangle).

The cell layout, the searched cells and so the candidate triangles are MeshQuery's own (its sorted cell keys,
ranges and triangle lists are uploaded once per query object). Only the distance is computed on the GPU, in float32
with every point and triangle anchored at an integer cell (see _meshdist_kernels). The closest point, face and
barycentric weights stay on the CPU (MeshQuery.closest).

Error: |GPU - CPU| distance, measured in tests/test_gpu_stock.py and on the statue's posted programs (docs/GPU.md);
EPS_MM is the stated bound. A caller that compares a distance with a threshold recomputes on the CPU the points
within EPS_MM of it (statue.coverage_from_program does), so its counts are the CPU's.
"""
from __future__ import annotations

import math
import time
from typing import Dict, Optional

import numpy as np

from . import available, device, warp

EPS_MM = 1e-3          # stated bound of |GPU - CPU| distance, mm (measured maxima are far below it, docs/GPU.md)


def _device_mesh(query):
    """MeshQuery's cell structure and anchored triangles on the device (kept on the query object)."""
    g = getattr(query, "_gpu_mesh", None)
    if g is not None:
        return g
    wp = warp()
    d = device()
    h = query.h
    A = query.V[query.F]                                   # (nf, 3, 3)
    tcell = np.floor(A[:, 0] / h).astype(np.int64)
    ref = tcell * h
    g = {"keys": wp.array(np.asarray(query.keys, np.int64), dtype=wp.int64, device=d),
         "nkeys": int(len(query.keys)),
         "start": wp.array(np.asarray(query.start, np.int32), dtype=wp.int32, device=d),
         "end": wp.array(np.asarray(query.end, np.int32), dtype=wp.int32, device=d),
         "tris": wp.array(np.asarray(query.tris, np.int32), dtype=wp.int32, device=d),
         "tcell": wp.array(tcell.astype(np.int32), dtype=wp.vec3i, device=d),
         "ta": wp.array((A[:, 0] - ref).astype(np.float32), dtype=wp.vec3, device=d),
         "tb": wp.array((A[:, 1] - ref).astype(np.float32), dtype=wp.vec3, device=d),
         "tc": wp.array((A[:, 2] - ref).astype(np.float32), dtype=wp.vec3, device=d),
         "base": wp.vec3i(*[int(v) for v in query.base]), "dims": wp.vec3i(*[int(v) for v in query.dims])}
    try:
        query._gpu_mesh = g
    except AttributeError:
        pass
    return g


def closest_distance(query, P, rmax: float, force_cpu: bool = False, info: Optional[Dict] = None,
                     chunk: int = 200_000) -> np.ndarray:
    """Distance (n,) from points P (n, 3) to the mesh of `query` (statue.MeshQuery) as query.closest(P, rmax)[0]:
    inf where no triangle lies in the searched cells. GPU when available, else the CPU itself."""
    P = np.atleast_2d(np.asarray(P, float))
    info = {} if info is None else info
    if not available(force_cpu):
        info["device"] = "cpu"
        return query.closest(P, rmax)[0]
    wp = warp()
    from . import _meshdist_kernels as K
    t0 = time.perf_counter()
    g = _device_mesh(query)
    h = float(query.h)
    m = max(int(math.ceil(rmax / h)), 1)
    out = np.empty(len(P))
    for s in range(0, len(P), chunk):
        Pc = P[s:s + chunk]
        pc = np.floor(Pc / h).astype(np.int64)
        pr = (Pc - pc * h).astype(np.float32)
        o = wp.empty(len(Pc), dtype=float, device=device())
        wp.launch(K.closest_kernel, dim=len(Pc),
                  inputs=[wp.array(pc.astype(np.int32), dtype=wp.vec3i, device=device()),
                          wp.array(pr, dtype=wp.vec3, device=device()), m, h, g["base"], g["dims"], g["keys"],
                          g["nkeys"], g["start"], g["end"], g["tris"], g["tcell"], g["ta"], g["tb"], g["tc"], o],
                  device=device())
        out[s:s + len(Pc)] = o.numpy()
    out[out >= 1e29] = np.inf
    info.update(device=device(), points=int(len(P)), cells_per_point=(2 * m + 1) ** 3,
                seconds=time.perf_counter() - t0)
    return out
