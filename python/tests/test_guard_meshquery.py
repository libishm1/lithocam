# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The cutter guard's compiled mesh query (2026-11-21, planner4 item 2; bindings/meshquery_nanobind.cpp, optional):
the same answers as statue.MeshQuery.closest (finite pattern, distance to round-off, the face unless two faces tie),
the same guard verdicts, the result independent of the thread count, and the numpy path when the module is absent
or switched off. The module tests are skipped where it is not built."""
import math

import numpy as np
import pytest

from lithocam import statue as S
from lithocam.studio import statue_ops as O

ROUND_OFF = 1e-9          # mm; measured on this build: bitwise equal (the bound here allows another summation order)


def _bumpy(n=40, seed=3):
    """A closed bumpy box: a height field top over a flat bottom (about 2 * n * n triangles on top)."""
    rng = np.random.default_rng(seed)
    xs = np.linspace(-20, 20, n)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    Z = 3.0 * np.sin(X / 5.0) * np.cos(Y / 7.0) + rng.normal(0, 0.15, X.shape) + 10.0
    top = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    bot = np.c_[X.ravel(), Y.ravel(), np.full(X.size, -5.0)]
    V = np.vstack([top, bot])
    idx = np.arange(n * n).reshape(n, n)
    F = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
            F += [[a, b, c], [a, c, d], [a + n * n, c + n * n, b + n * n], [a + n * n, d + n * n, c + n * n]]
    def wall(row):
        for k in range(len(row) - 1):
            a, b = row[k], row[k + 1]
            F.extend([[a, a + n * n, b + n * n], [a, b + n * n, b]])
    wall(idx[0, :][::-1])
    wall(idx[-1, :])
    wall(idx[:, 0])
    wall(idx[:, -1][::-1])
    F = np.array(F)
    T = V[F]
    if np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])).sum() < 0:
        F = F[:, ::-1]
    return V, F


@pytest.fixture(scope="module")
def model():
    V, F = _bumpy()
    return S.make_model(V, F, table_radius=0.0, field_cell=1.0, field_max=20.0)


@pytest.fixture()
def native():
    mod = O.meshquery_module()
    if mod is None:
        pytest.skip("_lithocam_meshquery is not built (bindings: -DLITHOCAM_MESHQUERY=ON)")
    return mod


def _points(model, n=6000, seed=1):
    rng = np.random.default_rng(seed)
    f = rng.integers(0, len(model.F), n)
    w = rng.dirichlet([1, 1, 1], n)
    P = np.einsum("ij,ijk->ik", w, model.V[model.F[f]]) + model.FN[f] * rng.uniform(-4, 9, n)[:, None]
    P[:200] = model.V[rng.integers(0, len(model.V), 200)]            # on vertices: several faces at one distance
    P[200:260] = rng.uniform(-200, 200, (60, 3))                      # far outside the grid
    return np.ascontiguousarray(P)


@pytest.mark.parametrize("rmax", [0.5, 2.0, 5.0, 11.0])
def test_closest_equals_numpy(model, native, rmax):
    q = model.query
    P = _points(model)
    d0, Q0, f0, W0 = q.closest(P, rmax)
    d1, Q1, f1, W1 = O.guard_closest(q, P, rmax)
    assert O._native_query(q) is not None
    fin = np.isfinite(d0)
    assert np.array_equal(fin, np.isfinite(d1))                       # inf exactly where numpy answers inf
    assert fin.any() and (~fin).any()
    assert np.max(np.abs(d0[fin] - d1[fin])) <= ROUND_OFF
    assert np.all(f1[~fin] == -1) and np.all(Q1[~fin] == 0) and np.all(W1[~fin] == 0)
    assert np.max(np.abs(Q0[fin] - Q1[fin])) <= 1e-6
    same = fin & (f0 == f1)
    assert same.sum() >= 0.95 * fin.sum()                             # another face only where two tie to round-off
    assert np.max(np.abs(W0[same] - W1[same])) <= 1e-6
    A = model.V[model.F[f1[fin]]]
    assert np.allclose(np.einsum("ij,ijk->ik", W1[fin], A), Q1[fin], atol=1e-9)   # the point is on its face


def test_result_does_not_depend_on_threads(model, native):
    q = model.query
    nq = O._native_query(q)
    P = _points(model, 9000, seed=4)
    a = nq.closest(P, 3, 1)
    for th in (2, 3, 8):
        b = nq.closest(P, 3, th)
        assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_signed_equals_numpy(model, native):
    q = model.query
    P = _points(model, 3000, seed=6)
    s0, _ = q.signed(P, 4.0)
    s1, _ = O.guard_signed(q, P, 4.0)
    fin = np.isfinite(s0)
    assert np.array_equal(fin, np.isfinite(s1))
    near_zero = np.abs(s0) < 1e-9
    assert np.array_equal(np.sign(s0[fin & ~near_zero]), np.sign(s1[fin & ~near_zero]))
    assert np.max(np.abs(np.abs(s0[fin]) - np.abs(s1[fin]))) <= ROUND_OFF


@pytest.mark.parametrize("cutter", [
    S.Cutter("ball", 3.0, 3.0, 15.0, 3.0, 42.0),
    S.Cutter("taper", 1.0, 3.0, 50.0, 3.0, 90.0, half_angle=math.radians(5.0)),
    S.Cutter("cone", 0.1, 3.0, 12.0, 3.0, 40.0, half_angle=math.radians(15.0)),
], ids=["ball", "taper", "cone"])
def test_guard_verdicts_equal_numpy(model, native, cutter, monkeypatch):
    """Every guard verdict and the bound with the compiled query equal the numpy path's on poses around the
    surface (the contract of the module: equal verdicts; here the bound is compared to round-off too)."""
    rng = np.random.default_rng(9)
    n = 1500
    f = rng.integers(0, len(model.F), n)
    w = rng.dirichlet([1, 1, 1], n)
    base = np.einsum("ij,ijk->ik", w, model.V[model.F[f]])
    A = model.FN[f] + rng.normal(0, 0.25, (n, 3))
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    T = base + model.FN[f] * rng.uniform(-0.6, 1.5, n)[:, None]
    g = O.CutterGuard(None, None, np.eye(4), np.eye(4), 0.0, model, cutter, ball_tol=0.3, body=False)
    monkeypatch.setattr(O, "GUARD_NATIVE", False)
    r0, b0 = g.cutting_refused(T, A), g.pen_bound(T, A)
    monkeypatch.setattr(O, "GUARD_NATIVE", True)
    c0 = O.GUARD_QUERY_COUNTS["native_calls"]
    r1, b1 = g.cutting_refused(T, A), g.pen_bound(T, A)
    assert O.GUARD_QUERY_COUNTS["native_calls"] > c0                  # the compiled query ran
    assert r0.any() and (~r0).any()
    assert np.array_equal(r0, r1)
    assert np.array_equal(np.isfinite(b0), np.isfinite(b1))
    fin = np.isfinite(b0)
    assert np.max(np.abs(b0[fin] - b1[fin])) <= 1e-7


def test_numpy_path_when_the_module_is_absent(model, monkeypatch):
    """Without the module (or LITHOCAM_GUARD_NATIVE=0) the guard asks statue.MeshQuery itself."""
    monkeypatch.setattr(O, "meshquery_module", lambda: None)
    q = model.query
    assert O._native_query(q) is None
    P = _points(model, 500)
    c0 = O.GUARD_QUERY_COUNTS["numpy_calls"]
    out = O.guard_closest(q, P, 2.0)
    ref = q.closest(P, 2.0)
    assert O.GUARD_QUERY_COUNTS["numpy_calls"] == c0 + 1
    assert all(np.array_equal(x, y) for x, y in zip(out, ref))
    s0, _ = O.guard_signed(q, P, 2.0)
    s1, _ = q.signed(P, 2.0)
    assert np.array_equal(s0, s1)
    g = O.CutterGuard(None, None, np.eye(4), np.eye(4), 0.0, model, S.Cutter("ball", 3.0, 3.0, 15.0, 3.0, 42.0),
                      ball_tol=0.3, body=False)
    T = P[:50] + np.array([0.0, 0.0, 3.2])
    assert g.cutting_refused(T, np.repeat(np.array([[0.0, 0.0, 1.0]]), 50, 0)).shape == (50,)


def test_environment_switch_turns_the_module_off(monkeypatch):
    monkeypatch.setenv("LITHOCAM_GUARD_NATIVE", "0")
    assert O.meshquery_module() is None
