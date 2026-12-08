# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""O91 (degenerate round cone), O92 (opposite end axes in a sweep), O93 (Z-map float64 write-back)."""
import numpy as np
import pytest

from lithocam import statue as S
from lithocam.gpu import sdf as G


def test_round_cone_with_coincident_spheres_is_the_larger_sphere_not_nan():
    a = np.array([0.0, 0.0, 0.0])
    q = np.array([[3.0, 0.0, 0.0], [0.0, 0.0, 0.5]])
    d = S._round_cone(q[:, 0], q[:, 1], q[:, 2], a, a.copy(), 2.0, 1.0)
    assert np.all(np.isfinite(d))
    assert np.allclose(d, np.linalg.norm(q, axis=1) - 2.0)


def test_round_cone_with_one_sphere_holding_the_other_is_the_larger_sphere():
    a, b = np.array([0.0, 0.0, 0.0]), np.array([0.5, 0.0, 0.0])
    q = np.array([[4.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
    d = S._round_cone(q[:, 0], q[:, 1], q[:, 2], a, b, 2.0, 0.5)
    assert np.all(np.isfinite(d))
    assert np.allclose(d, np.linalg.norm(q - a, axis=1) - 2.0)


def test_sweep_samples_with_opposite_end_axes_has_no_nan_axis():
    rep, tips, axes, s = G.sweep_samples(1.0, [[0.0, 0.0, 0.0]], [[2.0, 0.0, 0.0]],
                                         [[0.0, 0.0, 1.0]], [[0.0, 0.0, -1.0]])
    assert np.all(np.isfinite(axes))
    assert np.allclose(np.linalg.norm(axes, axis=1), 1.0)


def _ball(R):
    from lithocam.studio.core import lc
    c = lc.Cutter()
    c.kind = lc.CutterKind.Ball
    c.radius, c.corner, c.half_angle = R, 0.0, 0.0
    return c


def _zmap_or_skip():
    from lithocam import gpu
    if not gpu.available():
        pytest.skip("no CUDA device or warp")
    from lithocam.gpu import zmap
    return zmap


def test_gpu_zmap_with_no_live_move_returns_the_float64_heights_unchanged():
    zmap = _zmap_or_skip()
    H = np.full((40, 40), 10.0) + np.arange(1600).reshape(40, 40) * 1e-7
    far = np.array([[[1e4, 1e4, 0.0], [1e4 + 1, 1e4, 0.0]]])   # outside the grid
    cutter = _ball(3.0)
    out = zmap.stamp(H, 0.0, 0.0, 1.0, cutter, far)
    assert np.array_equal(out, H)


def test_gpu_zmap_keeps_untouched_cells_bit_identical():
    zmap = _zmap_or_skip()
    H = np.full((60, 60), 10.0) + np.arange(3600).reshape(60, 60) * 1e-7
    mv = np.array([[[5.0, 5.0, 8.0], [8.0, 5.0, 8.0]]])
    cutter = _ball(2.0)
    out = zmap.stamp(H, 0.0, 0.0, 1.0, cutter, mv)
    far = np.zeros_like(H, bool)
    far[30:, 30:] = True                                        # well away from the move
    assert np.array_equal(out[far], H[far])
    assert (out <= H + 1e-9).all()
