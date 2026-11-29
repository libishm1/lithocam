# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The cropped fine stock (lithocam.finestock) on the GPU against the CPU reference, at 1 mm and 0.5 mm, mixed tool
models in program order, on a crop near the origin and one 1.5 m from it. Bounds (docs/GPU.md): every voxel within
gpu.stock.OVER_MM above and UNDER_MM below the CPU field, no firm sign change, the removed volume per crop to float32
roundoff, and the face figures equal within the bounds. Needs warp-lang and a CUDA device; run under
tools/gpu_guard.py."""
import math

import pytest

np = pytest.importorskip("numpy")

from lithocam import finestock as FS  # noqa: E402
from lithocam import gpu  # noqa: E402
from lithocam.gpu import stock as gstock  # noqa: E402

from test_finestock import BALL, BULL, CONE, FLAT, _segs  # noqa: E402

needs_gpu = pytest.mark.skipif(not gpu.available(), reason="GPU path off: " + (gpu.why_not() or ""))


@needs_gpu
@pytest.mark.parametrize("cell,offset", [(1.0, (0.0, 0.0, 0.0)), (0.5, (1500.0, -900.0, 400.0))])
def test_gpu_crop_matches_the_cpu_crop(cell, offset):
    off = np.asarray(offset, float)
    box = (off + [0.0, 0.0, 0.0], off + [90.0, 60.0, 30.0])
    c = FS.Crop("c", off + [15.0, 10.0, 4.0], off + [60.0, 50.0, 30.0])
    segs = _segs([BALL, FLAT, CONE, BULL, BALL], [21, 22, 23, 24, 25],
                 [off + p for p in ([30, 30, 28], [40, 25, 27], [45, 35, 28], [25, 40, 27], [80, 30, 28])], n=60)
    a, b = FS.crop_stock(c, cell, box), FS.crop_stock(c, cell, box)
    va, na, ga, *_ = FS.cut_moves(a, segs, gpu=False)
    vb, nb, gb, why, info, before = FS.cut_moves(b, segs, gpu=True)
    assert not ga and gb and na == nb and 0 < na < sum(len(ks) for _, _, ks in segs)
    from lithocam.gpu import sdf as G
    o = G.compare(b.sdf, a.sdf, cell)
    print(cell, offset, o, va, vb, info)
    assert va > 100.0
    assert o["max_over_removal"] <= gstock.OVER_MM and o["max_under_removal"] <= gstock.UNDER_MM
    assert o["sign_flips_firm"] == 0
    assert abs(vb - va) <= 1e-6 * va
    rng = np.random.default_rng(2)
    P = rng.uniform(c.lo + 6.0, c.hi - 6.0, (2000, 3))
    A = np.full(len(P), 1.0)
    fa = FS.surface(a, P, A)
    fb = FS.surface(b, P, A, gstock.OVER_MM, gstock.UNDER_MM)
    assert np.nanmax(np.abs(FS.sample(a, P) - FS.sample(b, P))) <= max(gstock.OVER_MM, gstock.UNDER_MM)
    # widened: the GPU never reads less leftover above a threshold, or less gouge, than the CPU
    for k in ("area_over_0.3mm_cm2", "area_over_0.7mm_cm2", "area_over_1mm_cm2", "area_gouge_over_0.05mm_cm2",
              "area_gouge_over_0.3mm_cm2"):
        assert fb[k] >= fa[k]
    assert fb["leftover_p50_mm"] == pytest.approx(fa["leftover_p50_mm"], abs=1e-3)
    occ, gone = gstock.material_widened(b.sdf, before)
    assert np.all(occ >= (a.sdf < 0)) and np.all(gone >= (a.sdf >= 0))
    assert math.isfinite(fb["leftover_max_mm"])
