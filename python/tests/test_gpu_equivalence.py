# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The optional GPU kernels (lithocam.gpu, Warp, float32) against their CPU references.

Skipped without warp-lang or without a CUDA device. The bounds are float32 bounds (docs/GPU.md); each test states
the sign that matters: over-removal (the GPU cuts deeper than the reference) would hide a gouge, so its bound is the
tight one. The force-CPU switch (LITHOCAM_FORCE_CPU and force_cpu=True) is tested to return the reference itself."""
import math

import pytest

np = pytest.importorskip("numpy")

from lithocam import gpu  # noqa: E402

pytestmark = pytest.mark.skipif(not gpu.available(), reason="GPU path off: " + (gpu.why_not() or ""))


# ---------------------------------------------------------------- switch
def test_force_cpu_switch(monkeypatch):
    monkeypatch.setenv("LITHOCAM_FORCE_CPU", "1")
    assert not gpu.available()
    assert gpu.why_not() == "LITHOCAM_FORCE_CPU is set"
    monkeypatch.delenv("LITHOCAM_FORCE_CPU")
    assert gpu.available() and not gpu.available(force_cpu=True)


# ---------------------------------------------------------------- kinematics
def _robot(name):
    from lithocam.studio import analytic_ik, program
    r = program.load_robot(name)
    return r, analytic_ik.AnalyticIK(r)


def _random_q(robot, n, seed):
    rng = np.random.default_rng(seed)
    lo, hi = np.maximum(robot.lower, -math.pi), np.minimum(robot.upper, math.pi)
    return rng.uniform(lo, hi, (n, 6))


@pytest.mark.parametrize("name", ["ur10e", "kr120"])
def test_fk_ik_against_analytic_ik_1e5(name):
    """10^5 random joint vectors per class (UR, OPW): float32 FK within 1e-5 m and 1e-5 (rotation, Frobenius) of the
    float64 FK; every CPU branch also returned by the GPU except a few near a wrist or elbow singularity (at most
    1e-4 of the branches); joints within 1e-2 rad of the CPU branch away from singularities; every GPU branch closes
    within the float32 tolerance; the source joints are among the branches for 99.9 % of the poses."""
    from lithocam.gpu import kinematics as G
    r, ik = _robot(name)
    o = G.compare(ik, _random_q(r, 100_000, 11))
    print(name, o)
    assert o["fk_pos_max_m"] < 1e-5 and o["fk_rot_max"] < 1e-5
    assert o["missed"] == o["missed_near_singular"]
    assert o["missed"] <= 1e-4 * o["cpu_valid"] and o["extra"] <= 1e-4 * o["cpu_valid"]
    assert o["dq_max_rad_away_from_singular"] < 1e-2
    assert o["gpu_closure_pos_max_m"] < G.VERIFY_M32 and o["gpu_closure_rot_max"] < G.VERIFY_RAD32
    assert o["source_found"] > 0.999


def test_ik_force_cpu_is_the_reference(monkeypatch):
    from lithocam.gpu import kinematics as G
    r, ik = _robot("kr120")
    T = ik.fk(_random_q(r, 200, 3))
    g = G.GpuIK(ik)
    Qr, Vr = ik.solve(T)
    Q1, V1 = g.solve(T, force_cpu=True)
    monkeypatch.setenv("LITHOCAM_FORCE_CPU", "1")
    Q2, V2 = g.solve(T)
    for Q, V in [(Q1, V1), (Q2, V2)]:
        assert np.array_equal(V, Vr) and np.array_equal(np.nan_to_num(Q), np.nan_to_num(Qr))


# ---------------------------------------------------------------- Z-map
def _cutter(kind, R=3.0, corner=0.0, half=0.0):
    from lithocam.studio.core import lc
    if kind == "tapered":
        return lc.tapered_cutter(R, 0.0, 1.0, 0.2)
    c = lc.Cutter()
    c.kind = getattr(lc.CutterKind, kind)
    c.radius, c.corner, c.half_angle = R, corner, half
    return c


def _raster(x0, half, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for k, y in enumerate(np.arange(-half, half + 1e-9, 1.5)):
        xs = np.arange(-half, half + 1e-9, 0.5)
        xs = xs if k % 2 == 0 else xs[::-1]
        z = 2.0 * np.sin(xs / 7.0) * np.cos(y / 9.0) - 3.0 + rng.uniform(-0.05, 0.05, len(xs))
        P = np.c_[xs + x0, np.full_like(xs, y) + x0 + rng.uniform(-0.01, 0.01, len(xs)), z]
        out.append(np.stack([P[:-1], P[1:]], 1))
    return np.concatenate(out)


@pytest.mark.parametrize("x0", [0.0, 1234.5])
@pytest.mark.parametrize("kind", ["Ball", "Flat", "Bull", "Cone", "tapered"])
def test_zmap_stamp_against_cpp_cut_move(kind, x0):
    """A raster over a 60 mm square at 0.5 mm (also far from the origin): no cell is cut more than 1e-4 mm deeper
    than by C++ cut_move (over-removal); rotational profiles agree within 1e-4 mm everywhere. A flat or bull end has
    a vertical wall at the disc edge: a cell centre within the float32 roundoff of that edge is left uncut by the
    GPU (the cut boundary is drawn in by 1e-6 R), so only under-removal is allowed there, on at most 3 cells."""
    from lithocam.gpu import zmap as Z
    c = _cutter(kind, corner=1.0 if kind == "Bull" else 0.0, half=0.5 if kind == "Cone" else 0.0)
    moves = _raster(x0, 27.0)
    H0 = np.zeros((121, 121))
    lo = x0 - 30.0
    Hg = Z.stamp(H0, lo, lo, 0.5, c, moves)
    Hc = Z.stamp(H0, lo, lo, 0.5, c, moves, force_cpu=True)
    o = Z.compare(Hg, Hc)
    print(kind, x0, o)
    assert o["changed_cells"] > 10000
    assert o["min_diff"] > -1e-4
    if kind in ("Flat", "Bull"):
        assert o["under_removal_cells_1e-4"] <= 3
    else:
        assert o["max_abs"] < 1e-4


def test_zmap_cut_passes_drop_in_and_disc_rejected():
    from lithocam.gpu import zmap as Z
    from lithocam.studio.core import lc
    c = _cutter("Ball")
    moves = _raster(0.0, 10.0)
    passes = [np.c_[np.r_[m[:1, 0], m[:, 1]], np.ones(len(m) + 1)] for m in np.split(moves, 14)]
    za = lc.make_stock(-12, 12, -12, 12, 0.5, 0.0)
    zb = lc.make_stock(-12, 12, -12, 12, 0.5, 0.0)
    info = {}
    Z.cut_passes(za, c, passes, info=info)
    assert info["device"].startswith("cuda")
    Z.cut_passes(zb, c, [[_cl(lc, p) for p in P] for P in passes], force_cpu=True)
    assert np.max(np.abs(np.asarray(za.z) - np.asarray(zb.z))) < 1e-4
    d = lc.Cutter()
    d.kind = lc.CutterKind.Disc
    d.radius = 50.0
    with pytest.raises(ValueError):
        Z.stamp(np.zeros((5, 5)), 0, 0, 1, d, moves[:2])


def _cl(lc, p):
    c = lc.CLPoint()
    c.x, c.y, c.z, c.contact = float(p[0]), float(p[1]), float(p[2]), bool(p[3])
    return c


# ---------------------------------------------------------------- SDF stock
def _walk(n, L, seed=3):
    rng = np.random.default_rng(seed)
    P = np.cumsum(rng.normal(0, 1.5, (n + 1, 3)), 0) + L / 2 + np.array([0, 0, L[2] / 4])
    P = np.clip(P, [-5, -5, L[2] / 4], L + 5)
    return np.stack([P[:-1], P[1:]], 1)


@pytest.mark.parametrize("tool", ["ball", "flat", "bull"])
def test_sdf_cuts_against_sdfstock(tool):
    """Ball sweeps (capsules) and flat / bull end-mill poses on a 1 mm block: every voxel within 1e-4 cell of the
    numpy stock, no inside/outside change where |sdf| > 1e-4 cell, removed volume within 1e-6 relative."""
    from lithocam.gpu import sdf as G
    from lithocam.sdfstock import SdfStock
    L = np.array([40.0, 40.0, 30.0])
    moves = _walk(150, L)
    a, b = SdfStock.from_box([0, 0, 0], L, 1.0), SdfStock.from_box([0, 0, 0], L, 1.0)
    if tool == "ball":
        vc = G.cut_balls(a, moves, 3.0, force_cpu=True)
        vg = G.cut_balls(b, moves, 3.0)
    else:
        cr = 1.0 if tool == "bull" else 0.0
        vc = G.cut_cylinders(a, moves[:60], [0.2, 0.0, 1.0], 4.0, 25.0, cr, force_cpu=True)
        vg = G.cut_cylinders(b, moves[:60], [0.2, 0.0, 1.0], 4.0, 25.0, cr)
    o = G.compare(b.sdf, a.sdf, a.cell)
    print(tool, o, vc, vg)
    assert vc > 100
    assert o["max_abs_over_cell"] < 1e-4 and o["sign_flips_firm"] == 0
    assert abs(vg - vc) <= 1e-6 * vc


# ---------------------------------------------------------------- LSCM
def test_lscm_float32_cg():
    """Float32 CG on a 40 x 40 relief sheet: the true (float64) normal-equation residual reaches the float32
    tolerance, and the map stays within 1 % of the uv extent of the float64 solution at 1e-10. (Float32 cannot
    reach the CPU's 1e-10; docs/GPU.md reports the numbers.)"""
    from lithocam import conformal
    from lithocam.gpu import lscm as G
    n = 40
    u = np.linspace(0, 200, n)
    X, Y = np.meshgrid(u, u)
    V = np.c_[X.ravel(), Y.ravel(), (20 * np.exp(-((X - 100) ** 2 + (Y - 100) ** 2) / 3000.0)).ravel()]
    idx = np.arange(n * n).reshape(n, n)
    q = [idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()]
    F = np.r_[np.c_[q[0], q[1], q[3]], np.c_[q[0], q[3], q[2]]]
    uvc, ic = conformal.lscm_numpy(V, F)
    st = {}
    uvg, ig = G.lscm(V, F, stats=st)
    o = G.compare(uvg, uvc)
    print(st, o)
    assert ig.backend == "warp-float32"
    assert st["residual64"] < 2 * G.TOL32 and ig.converged
    assert o["max_rel_extent"] < 1e-2
    uvf, _ = G.lscm(V, F, force_cpu=True)
    assert np.array_equal(uvf, uvc)
