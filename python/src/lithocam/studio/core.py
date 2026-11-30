# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Locate the compiled C++ core (_lithocam). Order: the LITHOCAM_CORE directory (an override), the module a wheel bundles in the
lithocam package, an installed top-level module, then the repo's build_py/Release and build_py."""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path


def _load():
    pkg = Path(__file__).resolve().parents[1]      # the lithocam package folder (a wheel bundles the module there)
    repo = Path(__file__).resolve().parents[4]
    env = os.environ.get("LITHOCAM_CORE", "")
    if env and Path(env).is_file():          # LITHOCAM_CORE may name the module file itself
        env = str(Path(env).parent)
    if env and Path(env).resolve() == pkg:   # a worker passes the bundled folder on: that is no override
        env = ""
    if env and Path(env).is_dir() and env not in sys.path:     # an explicit LITHOCAM_CORE wins over the bundled module
        sys.path.insert(0, env)
        try:
            import _lithocam
            return _lithocam
        except ImportError:
            sys.path.remove(env)
    try:
        from lithocam import _lithocam           # the module a wheel bundles
        return _lithocam
    except ImportError:
        pass
    try:
        import _lithocam
        return _lithocam
    except ImportError:
        pass
    for d in [repo / "build_py" / "Release", repo / "build_py"]:
        if Path(d).is_dir() and str(d) not in sys.path:
            sys.path.insert(0, str(d))
            try:
                import _lithocam
                return _lithocam
            except ImportError:
                sys.path.remove(str(d))
    import importlib.machinery
    raise ImportError("_lithocam not found: build bindings/ (see bindings/README.md) or set LITHOCAM_CORE to the "
                      "folder that holds _lithocam{} (this Python; `python -m lithocam.launcher --check` explains "
                      "what is missing)".format(importlib.machinery.EXTENSION_SUFFIXES[0]))


lc = _load()


PARALLEL_MIN = 2048     # batch calls with fewer points run serially (starting threads costs more than they save)


def threads(n: int = PARALLEL_MIN) -> int:
    """Worker threads for a batch of n items: LITHOCAM_THREADS when set (1 = serial), else 0 (one per logical CPU);
    1 below PARALLEL_MIN items. The results do not depend on it (each point or row band is computed alone and the
    blocks are fixed)."""
    if n < PARALLEL_MIN:
        return 1
    try:
        return int(os.environ.get("LITHOCAM_THREADS", "0"))
    except ValueError:
        return 0


def drop_grid(cutter, mesh, xs, ys):
    """drop_cutter over the grid xs x ys as a (len(ys), len(xs)) float array ([j, i] at (xs[i], ys[j]); -inf where
    nothing is under the cutter). One native call when the core has drop_cutter_grid, else the scalar loop (an
    older build); the values are the same bit for bit."""
    import numpy as np
    xs = np.ascontiguousarray(xs, dtype=float).reshape(-1)
    ys = np.ascontiguousarray(ys, dtype=float).reshape(-1)
    if hasattr(lc, "drop_cutter_grid"):
        return np.asarray(lc.drop_cutter_grid(cutter, mesh, xs, ys, threads(len(xs) * len(ys))))
    return np.array([[lc.drop_cutter(cutter, mesh, float(x), float(y)) for x in xs] for y in ys],
                    dtype=float).reshape(len(ys), len(xs))


def drop_points(cutter, mesh, xs, ys):
    """drop_cutter at every (xs[k], ys[k]) as a float array; one native call when the core has drop_cutter_batch."""
    import numpy as np
    xs = np.ascontiguousarray(xs, dtype=float).reshape(-1)
    ys = np.ascontiguousarray(ys, dtype=float).reshape(-1)
    if hasattr(lc, "drop_cutter_batch"):
        return np.asarray(lc.drop_cutter_batch(cutter, mesh, xs, ys, threads(len(xs))))
    return np.array([lc.drop_cutter(cutter, mesh, float(x), float(y)) for x, y in zip(xs, ys)], dtype=float)


def cut_passes(zm, cutter, passes) -> None:
    """lc.cut_passes on row bands in parallel when the core has cut_passes_threaded (the stock comes out bit for bit
    the same as the serial call), else the serial call. A disc cutter goes to the serial call (it raises there)."""
    if hasattr(lc, "cut_passes_threaded") and cutter.kind != lc.CutterKind.Disc:
        lc.cut_passes_threaded(zm, cutter, passes, threads(zm.nx * zm.ny))
    else:
        lc.cut_passes(zm, cutter, passes)


def _flag(name: str) -> bool:
    """An SP2 fast path is on unless its environment switch is 0, off or no (the old path is kept behind it)."""
    return os.environ.get(name, "1").strip().lower() not in ("0", "off", "no", "false")


def cut_passes_arrays(zm, cutter, passes) -> None:
    """cut_passes with every pass an (n, 3) float array (x, y, z; contact true) or (n, 4) (x, y, z, contact != 0):
    one native call that builds no CLPoint objects when the core has cut_passes_arrays and LITHOCAM_CUT_ARRAYS is
    not 0; else the CL points are built here and cut_passes runs (the old path). The stock is the same bit for bit:
    the same doubles reach the same kernel (row bands as cut_passes, serial for a disc cutter)."""
    import numpy as np
    arrs = []
    for p in passes:
        a = np.asarray(p, dtype=float)
        arrs.append(np.ascontiguousarray(a.reshape(len(a), -1)) if len(a) else np.zeros((0, 3)))
    from ..gpu import stock as gstock            # the switch (LITHOCAM_GPU_STOCK), read on every call
    if gstock.zmap_cut(zm, cutter, arrs):        # a bull nose above the break-even on a GPU; else False at once
        return
    if hasattr(lc, "cut_passes_arrays") and _flag("LITHOCAM_CUT_ARRAYS"):
        t = threads(zm.nx * zm.ny) if cutter.kind != lc.CutterKind.Disc else 1
        lc.cut_passes_arrays(zm, cutter, arrs, t)
        return
    cl = []
    for a in arrs:
        row = []
        for r in a:
            c = lc.CLPoint()
            c.x, c.y, c.z = float(r[0]), float(r[1]), float(r[2])
            c.contact = True if a.shape[1] == 3 else bool(r[3] != 0.0)
            row.append(c)
        cl.append(row)
    cut_passes(zm, cutter, cl)


def zigzag_arrays(cutter, mesh, xmin, xmax, ymin, ymax, stepover, params):
    """lc.zigzag as one (n, 4) float array per pass (x, y, z, contact as 1.0 / 0.0), computed and converted in the
    core when it has zigzag_arrays (the passes in parallel); else converted here from the CL points. The values are
    the same bit for bit."""
    import numpy as np
    if hasattr(lc, "zigzag_arrays"):
        n = int(math.ceil((ymax - ymin) / stepover)) + 1 if stepover > 0 else 1
        return [np.asarray(a) for a in lc.zigzag_arrays(cutter, mesh, float(xmin), float(xmax), float(ymin),
                                                        float(ymax), float(stepover), params, threads(64 * n))]
    passes = lc.zigzag(cutter, mesh, xmin, xmax, ymin, ymax, stepover, params)
    return [np.array([[c.x, c.y, c.z, 1.0 if c.contact else 0.0] for c in ps], dtype=float).reshape(-1, 4)
            for ps in passes]
