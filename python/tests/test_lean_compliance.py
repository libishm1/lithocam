# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Executable mirrors of lean/Lithocam/Compliance.lean against lithocam.interaction (C = J K^-1 J^T)."""
import pytest

np = pytest.importorskip("numpy")

from lithocam import interaction as ia  # noqa: E402

RNG = np.random.default_rng(7)


def _arm(n=6):
    axes = RNG.normal(size=(n, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    J = ia.geometric_jacobian_revolute(axes, RNG.uniform(-1, 1, (n, 3)), np.array([1.2, 0.3, 0.8]))
    k = RNG.uniform(1e5, 3e6, n)                       # Nm/rad, the range of the sourced proxy rows
    return J, k


def test_compliance_symmetric():
    for _ in range(50):
        J, k = _arm()
        C = ia.cartesian_compliance(J, k)
        assert np.allclose(C, C.T, rtol=0, atol=1e-15 * np.abs(C).max())


def test_deflection_is_compliance_times_wrench():
    """tcp_deflection(J, k, F) equals J dq with K dq = J^T F (rectangular 6 x n and 3 x n Jacobians)."""
    for n in (6, 7):
        for _ in range(30):
            J, k = _arm(n)
            F = RNG.normal(size=6) * np.r_[1e3, 1e3, 1e3, 1e2, 1e2, 1e2]
            dq = np.linalg.solve(np.diag(k), J.T @ F)
            assert np.allclose(ia.tcp_deflection(J, k, F), J @ dq, rtol=1e-10, atol=1e-18)
            Jl = J[:3]
            assert np.allclose(ia.robot_linear_compliance(Jl, k) @ F[:3], Jl @ np.linalg.solve(np.diag(k), Jl.T @ F[:3]),
                               rtol=1e-10, atol=1e-18)


def test_compliance_inverse_of_stiffness():
    """For a square, invertible J: C (J^-T K J^-1) = I."""
    for _ in range(30):
        J, k = _arm(6)
        c = np.linalg.cond(J)
        if c > 1e4:
            continue
        Ji = np.linalg.inv(J)
        P = ia.cartesian_compliance(J, k) @ (Ji.T @ np.diag(k) @ Ji)
        assert np.abs(P - np.eye(6)).max() < 1e-12 * c ** 2 * (k.max() / k.min())
