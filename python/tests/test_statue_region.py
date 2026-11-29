# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The sub-region mode of examples/statue_turntable.py: one finishing-type step per region (the step parameter
`region`), the region faces, and the planned rough stock resampled onto the simulation grid."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from lithocam.sdfstock import SdfStock
from needs_core import needs_core  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def _example():
    spec = importlib.util.spec_from_file_location("statue_turntable_example", ROOT / "examples" / "statue_turntable.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_region_steps_replace_the_bands():
    ex = _example()
    cell = dict(ex.CELLS["irb6700"])
    regions = [("z>=740", "740.000,100000.000"), ("box", "75,-300,400,235,-60,540")]
    params = {"tool": "B16", "stepover": 12.0, "bands": [(0.0, 500.0), (500.0, 1001.0)], "regions": list(regions)}
    steps = ex._steps_finishing("statue_finish5", "Finish B16", cell, params, None, None, None)
    kinds = [s["kind"] for s in steps]
    assert kinds == ["setup", "statue_finish5", "movej", "statue_finish5", "movej"]
    got = [s["params"]["region"] for s in steps if s["kind"] == "statue_finish5"]
    assert got == [r for _, r in regions]
    assert all("bands" not in s["params"] and "regions" not in s["params"] for s in steps)
    assert all(s["params"]["table"] == "e1" for s in steps if s["kind"] == "statue_finish5")
    # the indexed table (UR10e) is not supported in this mode: said, not silently ignored
    with pytest.raises(ValueError):
        ex._steps_finishing("statue_finish5", "Finish", dict(ex.CELLS["ur10e"]), {"regions": list(regions)}, None,
                            None, None)
    # the ladder has one COARSE entry per rung (zip would drop a rung)
    assert len(ex.COARSE["irb6700"]["ladder"]) == len(ex.CELLS["irb6700"]["ladder"])
    assert [r["tool"] for r in ex.CELLS["irb6700"]["ladder"]] == ["B12", "B6W", "TB2L"]


@needs_core
def test_region_faces_and_rough_stock_resample():
    ex = _example()
    # a box part 0..100 in x, y, z as two triangles per side
    V = np.array([[x, y, z] for x in (0, 100) for y in (0, 100) for z in (0, 100)], float)
    F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    m = ex.region_faces(V, F, [("top", "99,200")])
    C = V[F].mean(1)
    assert m.sum() >= 2 and np.all(V[F][m].max(1)[:, 2] >= 99)          # faces reaching above z 99
    assert not ex.region_faces(V, F, [("far", "500,600,500,700,700,700")]).any()
    # resampling: a box stock onto a finer, offset grid keeps the volume and the surface
    src = SdfStock.from_box([0, 0, 0], [60, 40, 30], 3.0)
    dst = SdfStock.from_box([-20, -20, -20], [90, 70, 60], 2.0)
    dst.sdf[:] = 99.0
    ex.resample_stock(src, dst)
    assert dst.volume() == pytest.approx(60 * 40 * 30, rel=0.04)
    occ = dst.occupancy()
    pt = lambda p: tuple(np.round((np.asarray(p, float) - dst.origin) / dst.cell).astype(int))
    assert occ[pt([30, 20, 15])] and not occ[pt([80, 20, 15])] and not occ[pt([30, 20, 50])]
    assert np.abs(dst.sdf).max() <= dst.band * dst.cell + 1e-6
