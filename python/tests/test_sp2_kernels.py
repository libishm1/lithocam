# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Speed programme item SP2 (no Python in per-sample loops): every new path against the old path it replaces, which
stays behind a switch. Bit for bit where the arithmetic is the same; a stated tolerance where it is not (closed-form
IK and FK, whose C++ products and sums run in another order than numpy's)."""
import math

import numpy as np
import pytest

from lithocam.studio import core
from lithocam.studio.core import lc


def _needs(name):
    return pytest.mark.skipif(not hasattr(lc, name), reason="core without " + name)


# ------------------------------------------------------------------ cut_passes_arrays (Z-map from arrays)
def _mesh():
    from lithocam.studio import cam
    n = 41
    x = np.linspace(0, 40, n)
    X, Y = np.meshgrid(x, x)
    Z = 5 + 3 * np.sin(X / 6) * np.cos(Y / 7)
    tris = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = [X[j, i], Y[j, i], Z[j, i]]
            b = [X[j, i + 1], Y[j, i + 1], Z[j, i + 1]]
            c = [X[j + 1, i + 1], Y[j + 1, i + 1], Z[j + 1, i + 1]]
            d = [X[j + 1, i], Y[j + 1, i], Z[j + 1, i]]
            tris += [[a, b, c], [a, c, d]]
    tris = np.asarray(tris, float)
    return tris, cam.trimesh(tris)


def _cutter(kind, R, r=0.0):
    c = lc.Cutter()
    c.kind, c.radius = kind, R
    if kind == lc.CutterKind.Bull:
        c.corner = r
    return c


def _clpoints(A):
    out = []
    for P in A:
        row = []
        for x, y, z, k in P:
            p = lc.CLPoint()
            p.x, p.y, p.z, p.contact = float(x), float(y), float(z), bool(k)
            row.append(p)
        out.append(row)
    return out


@_needs("cut_passes_arrays")
@pytest.mark.parametrize("kind", ["ball", "bull", "flat"])
def test_cut_passes_arrays_bitwise(kind, monkeypatch):
    from lithocam.studio import cam
    tris, mesh = _mesh()
    c = {"ball": _cutter(lc.CutterKind.Ball, 3.0), "bull": _cutter(lc.CutterKind.Bull, 4.0, 1.0),
         "flat": _cutter(lc.CutterKind.Flat, 3.0)}[kind]
    A = core.zigzag_arrays(c, mesh, -2.0, 42.0, -2.0, 42.0, 1.3, cam._params(0.01, 0.0, c.radius))
    A[1][::3, 3] = 0.0                                   # some points without contact
    ref = lc.make_stock(-2, 42, -2, 42, 0.3, 12.0)
    lc.cut_passes(ref, c, _clpoints(A))
    zr = np.asarray(ref.z).copy()
    for th in (1, 3, 0):
        zm = lc.make_stock(-2, 42, -2, 42, 0.3, 12.0)
        lc.cut_passes_arrays(zm, c, [np.ascontiguousarray(a) for a in A], th)
        assert np.array_equal(np.asarray(zm.z), zr), th
    # (n, 3) form: contact taken as true
    A3 = [np.ascontiguousarray(a[:, :3]) for a in A]
    A1 = [np.c_[a[:, :3], np.ones(len(a))] for a in A]
    z3 = lc.make_stock(-2, 42, -2, 42, 0.3, 12.0)
    core.cut_passes_arrays(z3, c, A3)
    z1 = lc.make_stock(-2, 42, -2, 42, 0.3, 12.0)
    lc.cut_passes(z1, c, _clpoints(A1))
    assert np.array_equal(np.asarray(z3.z), np.asarray(z1.z))
    # the switch restores the CL point path, same stock
    monkeypatch.setenv("LITHOCAM_CUT_ARRAYS", "0")
    z0 = lc.make_stock(-2, 42, -2, 42, 0.3, 12.0)
    core.cut_passes_arrays(z0, c, A)
    assert np.array_equal(np.asarray(z0.z), zr)


@_needs("cut_passes_arrays")
def test_zmap_check_and_leftover_unchanged(monkeypatch):
    from lithocam.studio import cam, ops
    tris, mesh = _mesh()
    ball = _cutter(lc.CutterKind.Ball, 2.0)
    A = core.zigzag_arrays(ball, mesh, 0.0, 40.0, 0.0, 40.0, 2.0, cam._params(0.01, 0.0, 2.0))
    moves = []
    for P in A:
        moves.append(("rapid", np.array([P[0, 0], P[0, 1], 20.0])))
        moves.append(("plunge", P[0, :3].copy()))
        moves += [("feed", p[:3].copy()) for p in P[1:]]
    stock = {"xmin": -3, "xmax": 43, "ymin": -3, "ymax": 43, "zmin": 0, "zmax": 12}
    tool = [t for t in lc.wood_tool_library().tools if t.kind == lc.ToolKind.BallEndMill][0]
    res = []
    for flag in ("1", "0"):
        monkeypatch.setenv("LITHOCAM_CUT_ARRAYS", flag)
        st, zm = cam.zmap_check(tris, mesh, tool, moves, stock, cell=0.5)
        xs, ys, Z = ops.zmap_leftover([(tool, moves)], stock, 0.5)
        res.append((np.asarray(zm.z).copy(), Z.copy(), st.max_dev))
    assert np.array_equal(res[0][0], res[1][0]) and np.array_equal(res[0][1], res[1][1])
    assert res[0][2] == res[1][2]


# ------------------------------------------------------------------ closed-form IK and FK in C++
ROBOTS = ["ur10e", "kr120", "irb6700", "kr480_r3330_mt", "kr500_r2830_mt"]


def _robot(name):
    from lithocam.studio import analytic_ik, program
    if name not in program.ROBOTS:
        pytest.skip("no robot " + name)
    robot = program.load_robot(name)
    ik = analytic_ik.for_robot(robot)
    if ik is None:
        pytest.skip(name + " has no closed form")
    return robot, ik


@_needs("poe_ik")
@pytest.mark.parametrize("name", ROBOTS)
def test_ik_cxx_matches_numpy(name):
    """Valid masks equal; joints within 1e-9 rad on branches valid in both (measured: at most 1.4e-10 rad on 1e5
    poses, p99 4e-15; outputs/2026-11-16/speed2/REPORT.txt); FK within 1e-12 m."""
    robot, ik = _robot(name)
    rng = np.random.default_rng(21)
    lo, hi = np.maximum(ik.lower, -math.pi), np.minimum(ik.upper, math.pi)
    Q0 = lo + rng.random((5000, 6)) * (hi - lo)
    T = ik._fk_numpy(Q0)
    Tc = ik.fk(Q0)
    assert np.max(np.abs(Tc - T)) <= 1e-12
    Qn, Vn = ik._solve_numpy(T)
    Qc, Vc = ik.solve(T)
    assert np.array_equal(Vn, Vc)
    d = (Qc - Qn + math.pi) % (2 * math.pi) - math.pi
    assert np.abs(d[Vn]).max() <= 1e-9
    H = Q0 + rng.normal(0, 0.01, Q0.shape)              # the singular-hint path
    Qnh, Vnh = ik._solve_numpy(T, H)
    Qch, Vch = ik.solve(T, H)
    assert np.array_equal(Vnh, Vch)
    dh = (Qch - Qnh + math.pi) % (2 * math.pi) - math.pi
    assert np.abs(dh[Vnh]).max() <= 1e-9
    # every pose's source joints are among the C++ branches
    hit = np.any(Vc & (np.abs((Qc - Q0[:, None, :] + math.pi) % (2 * math.pi) - math.pi).max(axis=2) < 1e-6), axis=1)
    assert hit.all()


@_needs("poe_ik")
@pytest.mark.parametrize("name", ["ur10e", "kr120"])
def test_ik_cxx_wrist_singularity_uses_the_hint(name):
    robot, ik = _robot(name)
    rng = np.random.default_rng(5)
    Q0 = rng.uniform(-1, 1, (200, 6))
    Q0[:, 4] = 0.0                                       # wrist (UR: axes 4, 6 / KR: axes 4, 6) lined up
    T = ik._fk_numpy(Q0)
    Qn, Vn = ik._solve_numpy(T, Q0)
    Qc, Vc = ik.solve(T, Q0)
    assert np.array_equal(Vn, Vc)
    d = (Qc - Qn + math.pi) % (2 * math.pi) - math.pi
    assert np.abs(d[Vn]).max() <= 1e-9


@_needs("poe_ik")
def test_ik_switch_keeps_numpy(monkeypatch):
    robot, ik = _robot("ur10e")
    T = ik._fk_numpy(np.zeros((3, 6)) + 0.3)
    monkeypatch.setenv("LITHOCAM_IK_CXX", "0")
    Q0, V0 = ik.solve(T)
    Qn, Vn = ik._solve_numpy(T)
    assert np.array_equal(Q0, Qn) and np.array_equal(V0, Vn)


# ------------------------------------------------------------------ rate check sweeps in C++
@_needs("rate_sweeps")
def test_rate_sweeps_bitwise(monkeypatch):
    from lithocam import ratecheck
    rng = np.random.default_rng(9)
    for trial in range(30):
        n = int(rng.integers(3, 400))
        Q = np.cumsum(rng.normal(0, 0.02 * (1 + trial % 5), (n, 6)), axis=0)
        if trial % 4 == 0:
            Q[n // 2:] += rng.normal(0, 0.3, 6)          # a jump
        t = np.r_[0.0, np.cumsum(rng.uniform(0.002, 0.05, n - 1))]
        if trial % 7 == 0:
            Q[5] = Q[4]
            t[5] = t[4]                                  # a repeated sample
        vmax = rng.uniform(0.5, 3.0, 6)
        amax = rng.uniform(1.0, 20.0, 6)
        monkeypatch.setenv("LITHOCAM_RATE_CXX", "0")
        a = ratecheck.slow_down(Q, t, vmax, amax, max_sweeps=500 if trial % 3 else 3)
        monkeypatch.setenv("LITHOCAM_RATE_CXX", "1")
        b = ratecheck.slow_down(Q, t, vmax, amax, max_sweeps=500 if trial % 3 else 3)
        assert np.array_equal(a.t, b.t), trial
        assert (a.sweeps, a.converged) == (b.sweeps, b.converged), trial
        assert a.peak_after == b.peak_after and len(a.spans) == len(b.spans)


# ------------------------------------------------------------------ ladder edge weights
@_needs("ladder_edge_weights")
def test_edge_weights_bitwise(monkeypatch):
    from lithocam.studio import planner
    rng = np.random.default_rng(12)
    for trial in range(40):
        na, nb = int(rng.integers(1, 300)), int(rng.integers(1, 300))
        Qa = rng.normal(0, 1.5, (na, 6))
        Qb = Qa[rng.integers(0, na, nb)] + rng.normal(0, 0.3, (nb, 6))
        Qa_view = np.vstack([Qa, Qa])[::2]                 # a strided input, as the ladder's alive slices
        ext = trial % 2 == 0
        Ea = rng.normal(0, 1, na) if ext else None
        Eb = rng.normal(0, 1, nb) if ext else None
        args = (math.radians(25), 0.8 if ext else math.inf, 0.7)
        monkeypatch.setenv("LITHOCAM_SP2_VECTOR", "0")
        ref = planner._edge_w(Qa_view, Qb, Ea, Eb, *args)
        monkeypatch.setenv("LITHOCAM_SP2_VECTOR", "1")
        got = planner._edge_w(Qa_view, Qb, Ea, Eb, *args)
        assert np.array_equal(got, ref), trial


# ------------------------------------------------------------------ separable max filter
@pytest.mark.parametrize("r", [1, 2, 5, 9])
def test_max_filter_separable_bitwise(r, monkeypatch):
    from lithocam.studio import ops
    rng = np.random.default_rng(r)
    A = rng.normal(0, 10, (37, 53))
    A[rng.random(A.shape) < 0.3] = -math.inf
    A[:, :4] = -math.inf
    monkeypatch.setenv("LITHOCAM_SP2_VECTOR", "0")
    ref = ops._max_filter(A, r)
    monkeypatch.setenv("LITHOCAM_SP2_VECTOR", "1")
    assert np.array_equal(ops._max_filter(A, r), ref)
    # an array smaller than the window: the old loop raises there (slice ends go negative); the separable form
    # gives the brute-force window max
    small = A[:3, 4:6]
    brute = np.array([[small[max(0, j - r):j + r + 1, max(0, i - r):i + r + 1].max() for i in range(2)]
                      for j in range(3)])
    assert np.array_equal(ops._max_filter(small, r), brute)


# ------------------------------------------------------------------ wrap variants and the nearest free variant
def test_wrap_variants_array_equals_list():
    pytest.importorskip("tesseract_robotics")
    from lithocam import robot
    cell = robot.Cell("ur10e")
    rng = np.random.default_rng(2)
    sols = [rng.uniform(-3, 3, 6) for _ in range(6)]
    ref = [w for q in sols for w in cell.wrap_variants(q)]
    A = cell.wrap_variants_array(sols)
    assert A.shape == (len(ref), 6) and np.array_equal(A, np.asarray(ref))


# ------------------------------------------------------------------ batched link frames (tree_fk)
@_needs("tree_fk")
def test_tree_fk_equals_tesseract_states(tmp_path, monkeypatch):
    from test_collfield import _relief_backend
    be, work, sp, program = _relief_backend(tmp_path)
    cell = be.cell
    be.in_collision(np.zeros(6))                       # builds the managers and the prefilter
    pf = cell.part_field
    assert pf.tree is not None
    rng = np.random.default_rng(8)
    Q = cell.limits[:, 0] + rng.random((200, 6)) * (cell.limits[:, 1] - cell.limits[:, 0])
    X = pf.transforms_q(Q)
    err = 0.0
    for i in range(len(Q)):
        cell._solver.setState(cell.joint_names, Q[i])
        err = max(err, float(np.max(np.abs(X[i] - pf._transforms(cell._solver.getState())[0]))))
    assert err <= 1e-9                                  # mm
    # the answers with and without the tree are the same
    monkeypatch.setenv("LITHOCAM_TREE_FK", "0")
    cell._mgr = None
    ref = np.array([be.in_collision(q) for q in Q])
    assert cell.part_field.tree is None
    monkeypatch.setenv("LITHOCAM_TREE_FK", "1")
    cell._mgr = None
    assert np.array_equal(np.array([be.in_collision(q) for q in Q]), ref)
    assert cell.part_field.tree is not None
    cell.part_field.cache.clear()
    assert np.array_equal(be.in_collision_many(Q, certify=False), ref)
