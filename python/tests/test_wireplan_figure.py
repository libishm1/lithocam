# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The per-cut swept-frame figure (lithocam.wireplan.figure) runs headless on a small case, writes a PNG, and reports
the worst contact it draws: a block frame body passing a box part at a known gap."""
import os

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from lithocam.sdfstock import SdfStock  # noqa: E402
from lithocam.wireplan.figure import SweepFigureData, sweep_figure  # noqa: E402


def _box(lo, hi):
    V = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return V, F


def test_sweep_figure_writes_a_png_and_measures_the_gap(tmp_path):
    part = _box([0, 0, 0], [100, 100, 100])
    stock = SdfStock.from_box([-20, -20, -20], [120, 120, 120], 5.0)
    body = _box([-10, -10, -10], [10, 10, 10])[0]                 # a 20 mm cube on tool0
    poses = []
    for y in np.linspace(-50, 150, 5):                            # passes beside the stock, 30 mm from the part
        T = np.eye(4)
        T[:3, 3] = [140.0, y, 50.0]
        poses.append(T)
    R = np.array([[[100.0, y, 0.0], [100.0, y, 100.0]] for y in np.linspace(-50, 150, 5)])
    N = np.tile([1.0, 0, 0], (5, 1))
    d = SweepFigureData("box", 0, "profile", 0.0, poses, R, N, 3.5, {"block": body}, stock, part,
                        fixtures=[{"name": "table", "base": [50, 50, -60], "axis": [0, 0, 1], "radius": 120,
                                   "height": 40}],
                        clearance=5.0, max_step=10.0, point_step=5.0, kerf_excess=0.0)
    out = tmp_path / "box_sweep_G0.png"
    info = sweep_figure(out, d)
    assert out.exists() and out.stat().st_size > 10000
    assert info["what"] == "stock" and info["body"] == "block"
    assert info["least_gap_part_mm"] == pytest.approx(30.0, abs=0.5)        # x 130 against the part at x 100
    # against the stock at x 120: the stone distance is a lower bound (lithocam.wireplan._common.grid_sdf), at most
    # one cell diagonal below the 10 mm
    assert 10.0 - 5.0 * 3 ** 0.5 - 1e-9 <= info["gap_mm"] <= 10.0 + 1e-9
    assert info["sampled"].startswith("frame clear")
