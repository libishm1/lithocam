# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Registration tests ported from RG6-URCAP-GH CalibrationTests (same author), relicensed under Apache-2.0 by the
# author.
"""Cell calibration maths: rigid, similarity and ICP registration, TCP from pivot poses, frames from probed points."""
import math

import numpy as np
import pytest

from lithocam import calib


def rot(z=0.0, y=0.0, x=0.0):
    """Rz Ry Rx, degrees (as the C# ComposeRotation)."""
    Rz = np.array([[math.cos(math.radians(z)), -math.sin(math.radians(z)), 0],
                   [math.sin(math.radians(z)), math.cos(math.radians(z)), 0], [0, 0, 1]])
    Ry = np.array([[math.cos(math.radians(y)), 0, math.sin(math.radians(y))], [0, 1, 0],
                   [-math.sin(math.radians(y)), 0, math.cos(math.radians(y))]])
    Rx = np.array([[1, 0, 0], [0, math.cos(math.radians(x)), -math.sin(math.radians(x))],
                   [0, math.sin(math.radians(x)), math.cos(math.radians(x))]])
    return Rz @ Ry @ Rx


def grid3x3(s):
    return np.array([[i * s, j * s, 0.0] for i in range(3) for j in range(3)])


def asymmetric(s):
    return np.array([[0, 0, 0], [s, 0, 0], [2.3 * s, 0, 0], [0, s, 0], [0.7 * s, s, 0], [0, 2.1 * s, 0],
                     [1.5 * s, 1.8 * s, 0], [0.4 * s, 0.4 * s, 0.6 * s], [1.9 * s, 0.9 * s, 0.3 * s]])


def move(R, t, P, scale=1.0):
    return scale * P @ R.T + np.asarray(t, float)


def noise(rng, n, half=0.15):
    return (rng.random((n, 3)) - 0.5) * 2 * half


# ---------------------------------------------------------------- ported CalibrationTests
def test_rigid_recovers_a_known_transform_noiseless():
    src = grid3x3(250.0)
    R, t = rot(30, 10, 0), [500.0, -200.0, 50.0]
    f = calib.fit_rigid(src, move(R, t, src))
    assert f.rmse < 1e-6 and f.max_error < 1e-5
    assert np.allclose(f.R, R, atol=1e-12) and np.allclose(f.t, t, atol=1e-9)
    assert np.linalg.norm(f.apply(src.mean(axis=0)) - move(R, t, src).mean(axis=0)) < 1e-6


def test_rigid_rmse_tracks_probe_noise():
    rng = np.random.default_rng(42)
    src = grid3x3(300.0)
    noisy = move(rot(15, -5, 2), [120, 80, 395], src) + noise(rng, 9)
    f = calib.fit_rigid(src, noisy)
    assert f.rmse < 0.5 and f.max_error < 1.0


def test_rigid_returns_a_proper_rotation_near_pi():
    src = grid3x3(100.0)
    f = calib.fit_rigid(src, move(rot(175), [0, 0, 0], src))
    assert abs(np.linalg.det(f.R) - 1.0) < 1e-9


def test_rigid_agrees_with_the_svd_kabsch_of_scanreg():
    from lithocam import scanreg
    rng = np.random.default_rng(3)
    src = rng.random((20, 3)) * 500
    dst = move(rot(-40, 20, 70), [10, 20, 30], src) + noise(rng, 20, 0.5)
    K = scanreg.kabsch(src, dst)
    f = calib.fit_rigid(src, dst)
    assert np.allclose(K, f.T, atol=1e-9)


def test_rigid_rejects_bad_input():
    a = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    with pytest.raises(ValueError, match="same length"):
        calib.fit_rigid(a, a[:2])
    with pytest.raises(ValueError, match="at least 3"):
        calib.fit_rigid(a[:2], a[:2])
    with pytest.raises(ValueError, match="collinear"):
        calib.fit_rigid([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 0, 0], [1, 0, 0], [2, 0, 0]])


def test_icp_recovers_transform_and_correspondences_with_shuffled_targets():
    src = asymmetric(250.0)
    clean = move(rot(25, 8, -3), [400, -150, 60], src)
    perm = [4, 7, 0, 8, 2, 5, 1, 3, 6]
    f = calib.fit_icp(src, clean[perm])
    assert f.rmse < 1e-3
    assert [int(c) for c in f.correspondences] == [perm.index(i) for i in range(9)]


def test_icp_multistart_recovers_180_degrees():
    src = asymmetric(200.0)
    f = calib.fit_icp(src, move(rot(180), [100, 50, 0], src))
    assert f.rmse < 1e-3 and f.trials == 24


def test_icp_rmse_tracks_noise_under_shuffle():
    rng = np.random.default_rng(99)
    src = grid3x3(300.0)
    clean = move(rot(10, -4, 1), [200, -80, 395], src)
    perm = [8, 1, 4, 7, 0, 3, 6, 2, 5]
    f = calib.fit_icp(src, clean[perm] + noise(rng, 9))
    assert f.rmse < 0.5


def test_similarity_recovers_a_known_scale():
    src = asymmetric(250.0)
    f = calib.fit_similarity(src, move(rot(12, -3, 4), [300, 200, 100], src, 1.0025))
    assert abs(f.scale - 1.0025) < 1e-6 and f.rmse < 1e-6


def test_similarity_scale_is_one_on_rigid_data():
    src = grid3x3(300.0)
    f = calib.fit_similarity(src, move(rot(20, 5, -8), [150, -75, 400], src))
    assert abs(f.scale - 1.0) < 1e-9


def test_similarity_icp_recovers_scale_and_correspondences():
    src = asymmetric(220.0)
    clean = move(rot(-18, 6, 2), [450, -100, 250], src, 1.0030)
    perm = [5, 0, 7, 2, 8, 3, 1, 6, 4]
    f = calib.fit_icp(src, clean[perm], similarity=True)
    assert abs(f.scale - 1.0030) < 1e-5 and f.rmse < 1e-3
    assert [int(c) for c in f.correspondences] == [perm.index(i) for i in range(9)]


def test_cube_rotations_are_24_distinct_proper_rotations():
    Rs = calib.cube_rotations()
    assert len(Rs) == 24
    assert all(abs(np.linalg.det(R) - 1) < 1e-12 and np.allclose(R @ R.T, np.eye(3)) for R in Rs)
    assert len({tuple(R.round().astype(int).ravel()) for R in Rs}) == 24


# ---------------------------------------------------------------- TCP
def pivot_poses(tip, pin, tilts, rng=None, noise_mm=0.0):
    """Flange poses (mm) whose tool tip `tip` (flange frame) sits on `pin` (base frame)."""
    out = []
    for z, y, x in tilts:
        R = rot(z, y, x) @ np.diag([1.0, -1.0, -1.0])          # tool pointing down, then tilted
        p = np.asarray(pin, float) - R @ np.asarray(tip, float)
        if rng is not None:
            p = p + noise(rng, 1, noise_mm)[0]
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, p
        out.append(T)
    return out


TILTS = [(0, 0, 0), (0, 25, 0), (90, 20, 10), (200, -15, 25), (300, 10, -30), (45, -30, 0)]


@pytest.mark.parametrize("method", [calib.tcp_pivot, calib.tcp_sphere])
def test_tcp_recovered_exactly_from_noiseless_pivot_poses(method):
    tip, pin = [12.0, -4.0, 236.5], [650.0, 120.0, 80.0]
    f = method(pivot_poses(tip, pin, TILTS))
    assert np.allclose(f.tcp, tip, atol=1e-6) and np.allclose(f.pivot, pin, atol=1e-6)
    assert f.rmse < 1e-6


@pytest.mark.parametrize("method", [calib.tcp_pivot, calib.tcp_sphere])
def test_tcp_error_stays_near_the_probe_noise(method):
    rng = np.random.default_rng(7)
    tip, pin = [0.0, 0.0, 250.0], [700.0, -50.0, 30.0]
    tilts = [(a, b, c) for a in (0, 120, 240) for b, c in ((20, 0), (-25, 15), (10, -30))]
    f = method(pivot_poses(tip, pin, tilts, rng, 0.05))
    assert np.linalg.norm(f.tcp - tip) < 0.5
    assert f.rmse < 0.2


def test_tcp_four_point_minimum_and_degenerate_poses_rejected():
    tip, pin = [0.0, 0.0, 200.0], [500.0, 0.0, 0.0]
    four = pivot_poses(tip, pin, TILTS[:4])
    assert np.allclose(calib.tcp_pivot(four).tcp, tip, atol=1e-6)
    with pytest.raises(ValueError, match="tilt"):
        calib.tcp_pivot(pivot_poses(tip, pin, [(0, 0, 0)] * 4))
    with pytest.raises(ValueError, match="coplanar"):         # same tilt, different direction: a circle
        calib.tcp_sphere(pivot_poses(tip, pin, [(a, 20, 0) for a in (0, 90, 180, 270)]))


# ---------------------------------------------------------------- frames
def test_three_point_frame():
    o = np.array([700.0, 100.0, 20.0])
    R = rot(30, 0, 0)
    T = calib.frame_3point(o, o + R[:, 0] * 300, o + R[:, 0] * 50 + R[:, 1] * 200)
    assert np.allclose(T[:3, :3], R, atol=1e-12) and np.allclose(T[:3, 3], o)
    with pytest.raises(ValueError):
        calib.frame_3point(o, o + R[:, 0], o + 2 * R[:, 0])


def test_work_frame_from_probed_stock_corners_pairs_icp_and_three():
    rng = np.random.default_rng(11)
    corners = np.array([[x, y, z] for x in (0, 400) for y in (0, 250) for z in (0, 120)], float)
    W = np.eye(4)
    W[:3, :3], W[:3, 3] = rot(-12, 1, -0.5), [720.0, -60.0, 15.0]
    probed = corners @ W[:3, :3].T + W[:3, 3] + noise(rng, 8, 0.05)

    def _angle_deg(R1, R2):
        return float(np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1.0, 1.0))))

    # known correspondences ("pairs"): uniquely recovers W
    fp = calib.work_frame_from_points(corners, probed, "pairs")
    assert np.allclose(fp.T[:3, 3], W[:3, 3], atol=0.2)
    assert _angle_deg(fp.T[:3, :3], W[:3, :3]) < 0.05
    assert fp.rigid.rmse < 0.1 and abs(fp.scale - 1) < 1e-3

    # unlabelled 8-corner cuboid ("icp"): invariant under the 4 proper 180-deg box symmetries (V4) about its center,
    # so ICP recovers one of those 4 exact box frames depending on floating-point tie-breaking
    c = corners.mean(axis=0)
    syms = []
    for diag in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
        S = np.eye(4)
        S[:3, :3] = np.diag(diag)
        S[:3, 3] = c - S[:3, :3] @ c
        syms.append(W @ S)
    fi = calib.work_frame_from_points(corners, probed[::-1], "icp")
    best = min(syms, key=lambda M: np.linalg.norm(fi.T[:3, 3] - M[:3, 3]))
    assert np.allclose(fi.T[:3, 3], best[:3, 3], atol=0.2)
    assert _angle_deg(fi.T[:3, :3], best[:3, :3]) < 0.05
    assert fi.rigid.rmse < 0.1 and abs(fi.scale - 1) < 1e-3

    # with an asymmetric 9th fiducial point breaking the box symmetries, unlabelled ICP uniquely recovers W itself
    asym = np.vstack([corners, [[100.0, 0.0, 0.0]]])
    probed_asym = np.vstack([probed, asym[-1:] @ W[:3, :3].T + W[:3, 3] + noise(rng, 1, 0.05)])
    fa = calib.work_frame_from_points(asym, probed_asym[::-1], "icp")
    assert np.allclose(fa.T[:3, 3], W[:3, 3], atol=0.2)
    assert _angle_deg(fa.T[:3, :3], W[:3, :3]) < 0.05
    assert fa.rigid.rmse < 0.1 and abs(fa.scale - 1) < 1e-3

    three = probed[[0, 4, 2]]                   # origin corner, a +x corner, a +y corner (all on z = 0)
    f3 = calib.work_frame_from_points(None, three, "three")
    assert np.allclose(f3.T[:3, 3], three[0])


def test_probe_tip_bias_shows_as_similarity_scale():
    """Probing a box from outside with an uncompensated 3 mm tip radius: points sit 3 mm out along the corner
    diagonals, the rigid fit leaves mm residuals and the similarity scale rises above 1."""
    corners = np.array([[x, y, z] for x in (0, 400) for y in (0, 250) for z in (0, 120)], float)
    c = corners.mean(axis=0)
    out = corners + 3.0 * (corners - c) / np.linalg.norm(corners - c, axis=1, keepdims=True)
    f = calib.work_frame_from_points(corners, out)
    assert f.scale > 1.005 and f.rigid.rmse > 2.5


def test_base_from_points():
    rng = np.random.default_rng(5)
    P = rng.random((6, 3)) * 1.2
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rot(90, 0, 0), [2.0, 1.0, 0.5]
    f = calib.base_from_points(P, P @ T[:3, :3].T + T[:3, 3])
    assert np.allclose(f.T, T, atol=1e-9)
