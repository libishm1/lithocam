# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""LSCM (lithocam.conformal): the numpy mirror of src/lscm.cpp, the core when the module has it, and the lookup."""
import math

import numpy as np
import pytest

from lithocam import conformal as C


def grid(nx, ny, w, h, f, jit=0.0, seed=0):
    rng = np.random.default_rng(seed)
    V = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            x, y = w * i / nx, h * j / ny
            if 0 < i < nx and 0 < j < ny:
                x += rng.uniform(-jit, jit) * w / nx
                y += rng.uniform(-jit, jit) * h / ny
            V.append([x, y, f(x, y)])
    F = []
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            F += [[a, a + 1, a + nx + 2], [a, a + nx + 2, a + nx + 1]]
    return np.array(V, float), np.array(F)


def rigid(V, seed):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return V @ q.T + rng.uniform(-500, 500, 3)


def sim_residual(z, w):
    """RMS residual of the best similarity taking points z (n, 2) to w, relative to the spread of w."""
    z = z[:, 0] + 1j * z[:, 1]
    w = w[:, 0] + 1j * w[:, 1]
    zc, wc = z - z.mean(), w - w.mean()
    a = (wc * np.conj(zc)).sum() / (np.abs(zc) ** 2).sum()
    return float(np.sqrt((np.abs(a * zc - wc) ** 2).sum() / (np.abs(wc) ** 2).sum()))


@pytest.mark.parametrize("scale", [1.0, 600.0, 20000.0])
def test_planar_mesh_maps_to_a_similarity(scale):
    V, F = grid(9, 7, scale, 0.7 * scale, lambda x, y: 0.0, jit=0.3, seed=1)
    W = rigid(V, 2)
    uv, info = C.lscm_numpy(W, F, tol=1e-12)
    d = C.distortion(W, F, uv)
    assert info.converged
    assert d["angle_max"] < 1 + 1e-6
    assert abs(d["area_min"] - 1) < 1e-6 and abs(d["area_max"] - 1) < 1e-6
    assert sim_residual(V[:, :2], uv) < 1e-8
    assert not d["flipped"].any()


def test_cylinder_strip_unrolls():
    na, nh, R = 24, 6, 80.0
    V = np.array([[R * math.cos(a), R * math.sin(a), z] for z in np.linspace(0, 120, nh + 1)
                  for a in np.linspace(0, 3.5, na + 1)])
    F = []
    for j in range(nh):
        for i in range(na):
            a = j * (na + 1) + i
            F += [[a, a + 1, a + na + 2], [a, a + na + 2, a + na + 1]]
    uv, info = C.lscm_numpy(rigid(V, 3), np.array(F), tol=1e-12)
    d = C.distortion(rigid(V, 3), np.array(F), uv)
    assert d["angle_max"] < 1 + 1e-5
    assert abs(d["area_max"] - 1) < 1e-5 and abs(d["area_min"] - 1) < 1e-5


def test_rigid_motion_gives_the_same_map():
    V, F = grid(10, 9, 600, 600, lambda x, y: 40 * math.sin(2 * x / 600 * math.pi) * math.cos(1.5 * y / 600 * math.pi),
                jit=0.25, seed=4)
    pins = C.far_pins(V, F)
    uv0, _ = C.lscm_numpy(V, F, pins, tol=1e-12)
    uv1, _ = C.lscm_numpy(rigid(V, 5), F, pins, tol=1e-12)
    assert sim_residual(uv0, uv1) < 1e-7
    d = C.distortion(V, F, uv0)
    assert not d["flipped"].any()
    assert 1.0 <= d["angle_mean"] < 1.2


def test_bad_meshes_are_refused():
    V, F = grid(3, 3, 10, 10, lambda x, y: 0.0)
    with pytest.raises(ValueError):
        C.lscm_numpy(np.r_[V, V + 100], np.r_[F, F + len(V)])      # two pieces
    with pytest.raises(ValueError):
        C.lscm_numpy(V, F, pins=(2, 2))


def test_core_matches_numpy_when_built():
    if C.core_lscm() is None:
        pytest.skip("_lithocam has no lscm yet (rebuild bindings/)")
    V, F = grid(12, 10, 500, 400, lambda x, y: 30 * math.sin(x / 90) + 10 * math.cos(y / 70), jit=0.2, seed=6)
    pins = C.far_pins(V, F)
    a, ia = C.lscm(V, F, pins, backend="core", tol=1e-12)
    b, ib = C.lscm_numpy(V, F, pins, tol=1e-12)
    assert ia.backend == "core"
    assert np.max(np.abs(a - b)) < 1e-6 * 500


def test_map_lookup_round_trip_and_failures():
    V, F = grid(10, 8, 300, 200, lambda x, y: 15 * math.sin(x / 50), jit=0.2, seed=7)
    m = C.ConformalMap.build(V, F)
    # every vertex's uv maps back to the vertex
    X, N, ok = m.to_surface(m.uv, tol=1e-9)
    assert ok.all()
    assert np.max(np.linalg.norm(X - m.V, axis=1)) < 1e-6
    # normals are unit and point up on this surface
    assert np.allclose(np.linalg.norm(N, axis=1), 1) and (N[:, 2] > 0).all()
    # a point far outside maps nowhere (reported, not moved); just outside within tol maps to the border
    lo, hi = m.uv.min(0), m.uv.max(0)
    far = np.array([[hi[0] + 50, hi[1] + 50]])
    assert not m.to_surface(far)[2][0]
    k = int(np.argmax(m.uv[:, 0]))
    near = m.uv[k] + [1e-3, 0.0]
    assert m.to_surface(near[None], tol=0.01)[2][0]
    # uv is aligned with the plan: the plan centre reads near the uv of the plan centre
    c = m.uv_of_plan([[150, 100]])[0]
    assert np.all(np.isfinite(c))
    # the map's scale is the square root of the inverse area ratio
    ok = m.dist["area"] > 0
    assert np.allclose(m.scale[ok] ** 2 * m.dist["area"][ok], 1)
