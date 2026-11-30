# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""python/tools/stone_check.py, the independent stone check: its geometry against brute force, and small cases on a
box blank. Two roughing rows cut a channel (flat cutter r 5, rows 8 mm apart, so they overlap by 2 mm); a holder
sits in the channel 3 mm from its wall: a clearance 1 mm over the gap flags it, 1 mm under passes; a cut in unroughed
stone flags the engagement, a cut in the allowance layer does not; a dropped roughing move leaves its stone."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"


@pytest.fixture(scope="module")
def sc():
    spec = importlib.util.spec_from_file_location("stone_check", str(TOOLS / "stone_check.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def box_tris(lo, hi):
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], float)
    f = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7),
         (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    return v[np.array(f)]


BLANK = box_tris((0, 0, 0), (100, 80, 60))
PART = box_tris((10, 5, 0), (90, 75, 47))          # allowance 3: the roughing floor at z 50
TOOLS_ROWS = {"F10": {"id": "F10", "kind": "flat_end_mill", "diameter": "10", "flute_length": "20",
                      "shank_diameter": "10", "stickout": "40"}}
ROWS = [[-10, 20, 50, 110, 20, 50], [110, 20, 50, 110, 28, 50], [110, 28, 50, -10, 28, 50]]


def record(rows, drop=()):
    return {"chain": {"tool": "F10"}, "cuts": {"0": {"posted": rows, "left": [], "drop": list(drop)}}}


def stone_points(sc, solids, P, tau=0.0):
    """Brute force: inside the blank (analytic box) and outside every solid (golden section on every pair)."""
    inb = np.all((P > 0) & (P < [100, 80, 60]), 1)
    free = np.zeros(len(P), bool)
    for j in range(len(solids)):
        hi, lo = solids.g(P, np.full(len(P), j))
        free |= lo < -tau
    return inb & ~free


def samples(tips, axes, stack, cutter, cut):
    n = len(tips)
    return {"idx": np.arange(n), "tip": np.asarray(tips, float), "axis": np.asarray(axes, float),
            "group": np.zeros(n, int), "groups": [{"stack": stack, "cutter": cutter}], "cut": np.asarray(cut, bool),
            "links": {}}


# holder r 6 from t 8 (59 when the tip is at 51), shank r 3; ball cutter r 2, cutting length 4
STACK = [("shank", "shank", 3.0, 4.0, 8.0), ("holder", "holder", 6.0, 8.0, 30.0)]
CUTTER = (True, 2.0, 4.0)


# ---------------------------------------------------------------- geometry against brute force
def test_cylinder_and_sweep_distance_brute_force(sc):
    rng = np.random.default_rng(3)
    u = np.array([0.3, -0.2, 0.93])
    u /= np.linalg.norm(u)
    P = rng.uniform(-30, 30, (400, 3))
    d = sc.sd_cyl(P, u, 5.0, 2.0, 20.0)
    # brute force: dense points of the solid cylinder
    e1 = np.cross(u, [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    t, a, rr = np.meshgrid(np.linspace(2, 20, 73), np.linspace(0, 2 * math.pi, 181)[:-1], np.linspace(0, 5, 21),
                           indexing="ij")
    Q = (t.ravel()[:, None] * u + (rr * np.cos(a)).ravel()[:, None] * e1 + (rr * np.sin(a)).ravel()[:, None] * e2)
    out = d > 0
    bf = np.array([np.sqrt(((Q - p) ** 2).sum(1)).min() for p in P[out]])
    assert np.all(d[out] <= bf + 1e-9) and np.all(bf - d[out] < 0.3)
    # a planar sweep (closed form) equals the golden section on the same move tilted by 1e-7
    n = 300
    a0 = rng.uniform(-5, 5, (n, 3))
    w = np.cross(u, rng.normal(size=(n, 3)))
    b0 = a0 + 20 * w / np.linalg.norm(w, axis=1)[:, None]
    U = np.repeat(u[None], n, 0)
    R, L = np.full(n, 4.0), np.full(n, 15.0)
    X = rng.uniform(-25, 25, (n, 3))
    h1, l1 = sc.sweep_g(X, a0, b0, U, R, L, False)
    h2, l2 = sc.sweep_g(X, a0, b0 + 1e-7 * U, U, R, L, False)
    assert np.allclose(h1, h2, atol=1e-5) and np.all(l1 <= h1) and np.all(l2 <= h2)
    # a ramp (not planar) and a ball cutter: golden section against 4001 positions along the move
    b1 = a0 + 10 * U + 15 * w / np.linalg.norm(w, axis=1)[:, None]
    for ball in (False, True):
        h, lo = sc.sweep_g(X, a0, b1, U, R, L, ball)
        s = np.linspace(0, 1, 4001)
        bf = np.min([sc.sd_cutter(X - a0 - si * (b1 - a0), U, R, L, ball) for si in s], axis=0)
        # the grid misses a sharp minimum by up to |move| / 4000 (0.005 mm): the golden section finds it
        assert np.all(lo <= h) and np.all(h <= bf + 1e-9) and np.all(bf - h < 0.01)


def test_mesh_sign_and_distance(sc):
    rng = np.random.default_rng(5)
    m = sc.Mesh(BLANK)
    P = rng.uniform(-20, 120, (5000, 3))
    inside = np.all((P > 0) & (P < [100, 80, 60]), 1)
    s = m.sign(P)
    assert np.all(s[inside] == -1) and np.all(s[~inside] == 1)
    dout = np.linalg.norm(np.maximum(np.maximum(0 - P, P - [100, 80, 60]), 0), axis=1)
    din = np.min(np.c_[P, [100, 80, 60] - P], axis=1)
    exact = np.where(inside, din, dout)
    near = m.near(P, 7.0)
    ok = exact < 7.0
    assert np.allclose(near[ok], exact[ok], atol=1e-9) and np.all(np.isinf(near[~ok]) | (near[~ok] <= 7.0))


def test_record_axis_from_the_pieces(sc):
    sol, st = sc.rough_from_record(record(ROWS), TOOLS_ROWS, np.array([50.0, 40, 30]))
    assert len(sol) == 3 and np.allclose(sol.u, [0, 0, 1]) and st["setups"]["0"]["axial_step_max_mm"] < 1e-9
    # one direction only: no plane, no credit
    sol, st = sc.rough_from_record(record([ROWS[0], ROWS[0]]), TOOLS_ROWS, np.array([50.0, 40, 30]))
    assert len(sol) == 0 and "refused" in st["setups"]["0"]
    # a dropped run: the whole setup is not credited
    sol, st = sc.rough_from_record(record(ROWS, drop=[[1, 2]]), TOOLS_ROWS, np.array([50.0, 40, 30]))
    assert len(sol) == 0


def test_cell_signs_match_ray_parity(sc):
    # a turned box blank with large faces (each spans many bins): every STONE cell, and every MAYBE centre called
    # stone, must lie inside the blank by ray parity; every FREE-by-air cell is gone. Fails when a triangle crossed by
    # a parent-to-child segment is counted once per bin it spans.
    a = 0.4
    R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]]) @ \
        np.array([[1, 0, 0], [0, math.cos(0.3), -math.sin(0.3)], [0, math.sin(0.3), math.cos(0.3)]])
    T = box_tris((0, 0, 0), (100, 80, 60)) @ R.T
    m = sc.Mesh(T)
    sol = sc.Solids(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)), 1.0, 1.0, False)
    lo, hi = m.lo - 16, m.hi + 16
    g = np.stack(np.meshgrid(*[np.arange(lo[i] + 8, hi[i], 16) for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
    cells, _ = sc.classify(m, sol, g, 0.05, root=16.0, leaf=2.0)
    s = m.sign(cells.c)
    assert np.all(s[cells.stone] == -1) and np.all(s[cells.certain] == -1)
    assert np.all(cells.sign[s != 0] == s[s != 0])
    # the cells hold the box: the volume of the STONE cells and of the MAYBE cells brackets 100 x 80 x 60
    vol = ((2 * cells.h / math.sqrt(3)) ** 3)
    assert vol[cells.stone].sum() <= 480000 <= vol.sum()


# ---------------------------------------------------------------- the box cases
@pytest.fixture(scope="module")
def channel(sc):
    sol, _ = sc.rough_from_record(record(ROWS), TOOLS_ROWS, np.array([50.0, 40, 30]))
    return sol


def holder_case(sc, solids, clearance):
    # tip at (50, 24, 51): the holder (r 6, z 59 to 81) spans y 18 to 30; the channel walls at y 15 and 33 (3 mm)
    S = samples([[50, 24, 51]], [[0, 0, 1]], STACK, CUTTER, [False])
    rep, A, cells = sc.run_check(BLANK, PART, solids, S, clearance, 3.0, 1.0, 0.1, log=lambda s: None)
    return rep, A, cells


def test_holder_one_mm_too_close_flags(sc, channel):
    rep, A, _ = holder_case(sc, channel, 4.0)
    assert rep["body_flagged"] == 1 and rep["body_flagged_confirmed"] == 1
    assert A["body_class"][0] == "holder"
    lower, upper = A["body_lower"][0], A["body_upper"][0]
    # brute force: stone points (0.1 mm lattice) near the holder's side
    g = np.stack(np.meshgrid(np.arange(10, 16, 0.1) + 0.05, np.arange(40, 60, 0.5), np.arange(55, 60, 0.1) + 0.05,
                             indexing="ij"), -1).reshape(-1, 3)[:, [1, 0, 2]]
    st = stone_points(sc, channel, g, 0.1)
    d = sc.sd_cyl(g[st] - [50, 24, 51], np.array([0, 0, 1.0]), 6.0, 8.0, 30.0).min()
    assert d == pytest.approx(3.0, abs=0.06)
    assert lower <= d + 1e-9 <= upper + 0.11 and d - lower <= 2 * 0.433 + 1e-6


def test_holder_one_mm_clear_passes(sc, channel):
    rep, A, _ = holder_case(sc, channel, 2.0)
    assert rep["body_flagged"] == 0 and A["body_lower"][0] >= 2.0


def test_engagement_deep_flags_allowance_layer_passes(sc, channel):
    # 1: in unroughed stone (y 50): the cutter takes stone up to 11 mm above the part; 2: in the channel, tip in the
    # allowance layer (z 48.5): only allowance stone in the cutter
    S = samples([[50, 50, 48], [50, 24, 48.5]], [[0, 0, 1], [0, 0, 1]], [("shank", "shank", 3.0, 4.0, 8.0)],
                CUTTER, [True, True])
    rep, A, _ = sc.run_check(BLANK, PART, channel, S, 0.5, 3.0, 1.0, 0.1, log=lambda s: None)
    assert A["eng_flag"].tolist() == [True, False] and A["eng_confirmed"][0]
    assert A["eng_depth"][0] > 4.0
    assert rep["engagement_flagged"] == 1


def test_dropped_rough_move_leaves_its_stone(sc):
    # the second row only in "left": its stone (y 25 to 33) stays; the holder at y 24 then sits in stone
    sol, _ = sc.rough_from_record(record(ROWS[:2]), TOOLS_ROWS, np.array([50.0, 40, 30]))
    rep, A, cells = holder_case(sc, sol, 2.0)
    assert rep["body_flagged"] == 1 and A["body_lower"][0] <= 0.0 + 1e-9
    # the posted-moves path: a sample that is not ok drops both moves it ends
    class Stub:
        def __init__(self, ok):
            self.segs = [(0, 3, {"tool": "F10", "link": False}, np.eye(4))]
            self.feed = np.array([True, True, True])
            self.ok = np.array(ok)

        def poses(self, idx):
            tips = np.array([[-10, 24, 50.0], [50, 24, 50], [110, 24, 50]])[idx]
            return tips, np.repeat([[0, 0, 1.0]], len(idx), 0), {}, 0.0
    full, st = sc.rough_from_result(Stub([True, True, True]), TOOLS_ROWS)
    assert st["credited"] == 2 and len(full) == 2
    cut, st = sc.rough_from_result(Stub([True, False, True]), TOOLS_ROWS)
    assert st["credited"] == 0 and len(cut) == 0
    P = np.array([[30.0, 24, 55], [80, 22, 52]])
    assert stone_points(sc, cut, P).all() and not stone_points(sc, full, P).any()


def test_turned_axis_shrinks_the_credit(sc):
    class Stub:
        segs = [(0, 2, {"tool": "F10", "link": False}, np.eye(4))]
        feed = np.array([True, True])
        ok = np.array([True, True])

        def poses(self, idx):
            ax = np.array([[0, 0, 1.0], [0, math.sin(0.01), math.cos(0.01)]])[idx]
            return np.array([[0, 0, 50.0], [40, 0, 50]])[idx], ax, {}, 0.0
    sol, st = sc.rough_from_result(Stub(), TOOLS_ROWS)
    d = st["axis_delta_max"]
    assert sol.r[0] == pytest.approx(5.0 - 20.0 * d) and sol.L[0] == pytest.approx(20.0 - 2 * 5.0 * d)
    # every credited point lies in the true cutter at both end poses' axes, anywhere between them
    rng = np.random.default_rng(2)
    X = rng.uniform([-5, -6, 45], [45, 6, 75], (20000, 3))
    hi, lo = sol.g(X, np.zeros(len(X), int))
    inn = X[hi < 0]
    for k in np.linspace(0, 1, 11):
        a = 0.01 * k
        u = np.array([0, math.sin(a), math.cos(a)])
        s = np.clip((inn[:, 0]) / 40.0, 0, 1)
        tip = np.c_[40 * s, np.zeros(len(s)), np.full(len(s), 50.0)]
        # the point at the same chord parameter: inside the cutter turned by any angle between the two
        assert np.all(sc.sd_cyl(inn - tip, u, 5.0, 0.0, 20.0) <= 1e-6)


def test_independent_of_lithocam(sc):
    src = (TOOLS / "stone_check.py").read_text(encoding="utf-8")
    import re
    assert not re.search(r"^\s*(import|from)\s+lithocam", src, re.M)
