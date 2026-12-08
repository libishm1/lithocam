# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The GPU clear pre-filter (lithocam.gpu.convexdist, lithocam.gpu.clear, robot.Cell.in_collision_many).

Bullet decides every contact; the GPU only clears. The tests state that: float32 lower bounds never above the float64
distance (beyond the rounding bound), the same verdicts as Bullet alone on small stations (hull part, E1 table,
allowed pairs, body clearances, a mounted cutter), a corrupted kernel caught by the spot check, a scene the mirror
cannot reproduce refused. Tests named test_gpu_* need a CUDA device and Warp and skip without them; the CPU twin and
switch tests run anywhere."""
import importlib.util
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from needs_core import needs_core  # noqa: E402

from lithocam.gpu import available, convexdist as CD  # noqa: E402
from lithocam.gpu import clear as GC  # noqa: E402

TOOLS = Path(__file__).resolve().parents[1] / "tools"
rng0 = np.random.default_rng(20261203)


def _need_gpu():
    if not available():
        pytest.skip("no Warp / CUDA device (or LITHOCAM_FORCE_CPU)")


def _rot(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _shape(rng, scale=0.1):
    k = rng.integers(0, 3)
    if k == 2:
        return CD.cylinder_shape(rng.uniform(0.01, 0.1), rng.uniform(0.02, 0.3))
    return CD.mesh_shape(rng.normal(size=(rng.integers(4, 40), 3)) * scale)[0]


@pytest.fixture(autouse=True)
def _slot():
    yield
    GC.release_slot()


# ------------------------------------------------------------------------------------------- CPU twin and switch
def _cube(h):
    return CD.mesh_shape(np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)], float))[0]


def test_cpu_twin_is_exact_on_aligned_boxes_and_a_cylinder():
    A, B = _cube(0.05), _cube(0.05)
    I = np.eye(3)
    for gap in (0.0123, 0.2, 1e-4):
        lb, ub, _ = CD.gjk_cpu(A, I, np.zeros(3), B, I, np.array([0.1 + gap, 0.0, 0.0]))
        assert lb <= gap + 1e-12 and ub >= gap - 1e-12 and ub - lb <= 2e-6 and abs(ub - gap) < 1e-6
    lb, ub, _ = CD.gjk_cpu(A, I, np.zeros(3), B, I, np.array([0.05, 0.0, 0.0]))         # overlapping
    assert lb == 0.0 and ub == 0.0
    cyl = CD.cylinder_shape(0.02, 0.1)                       # axis z, top face at z = 0.05
    lb, ub, _ = CD.gjk_cpu(cyl, I, np.zeros(3), A, I, np.array([0.0, 0.0, 0.05 + 0.05 + 0.03]))
    assert abs(ub - 0.03) < 1e-6 and lb <= 0.03 + 1e-12
    lb, ub, _ = CD.gjk_cpu(cyl, I, np.zeros(3), A, I, np.array([0.02 + 0.05 + 0.007, 0.0, 0.0]))
    assert abs(ub - 0.007) < 1e-6                           # side of the cylinder to a box face


def test_cpu_twin_bracket_holds_on_random_pairs():
    rng = np.random.default_rng(1)
    n_apart = 0
    for _ in range(60):
        A, B = _shape(rng), _shape(rng)
        RA, RB, tA, tB = _rot(rng), _rot(rng), rng.normal(size=3) * 0.15, rng.normal(size=3) * 0.15
        lb, ub, _ = CD.gjk_cpu(A, RA, tA, B, RB, tB)
        assert 0.0 <= lb <= ub + 1e-12 and ub - lb <= 2.1e-6 + 1e-9
        # an independent upper bound: the nearest pair of vertices (cylinders sampled on their rims)
        def pts(S, R, t):
            if S.kind == CD.KIND_MESH:
                return S.verts @ R.T + t
            a = np.linspace(0, 2 * math.pi, 64, endpoint=False)
            P = np.array([[S.radius * math.cos(x), S.radius * math.sin(x), z] for x in a for z in (-S.half_length, S.half_length)])
            return P @ R.T + t
        d = np.min(np.linalg.norm(pts(A, RA, tA)[:, None] - pts(B, RB, tB)[None], axis=2))
        assert lb <= d + 1e-9
        n_apart += ub > 0
    assert n_apart > 10


def test_switch_is_off_by_default_and_force_cpu_wins(monkeypatch):
    monkeypatch.delenv(GC.ENV_SWITCH, raising=False)
    monkeypatch.delenv("LITHOCAM_FORCE_CPU", raising=False)
    assert not GC.enabled()
    monkeypatch.setenv(GC.ENV_SWITCH, "1")
    assert GC.enabled()
    monkeypatch.setenv("LITHOCAM_FORCE_CPU", "1")
    assert not GC.enabled()


def test_the_margin_is_labelled_as_a_numerical_safety_margin():
    assert CD.PREFILTER_MARGIN_MM == 1.0
    assert CD.ROUNDING_M < 0.01e-3 * 100            # far under the margin, which covers Bullet's 0.26 mm and rounding
    assert "numerical safety margin" in (CD.__doc__ + open(CD.__file__, encoding="utf-8").read())


def test_spot_share_is_deterministic_and_about_the_stated_share(monkeypatch):
    gc = GC.GpuClear(SimpleNamespace())
    gc.spot_share = 0.01
    keys = [rng0.bytes(16) for _ in range(20000)]
    a = [gc.spot(k) for k in keys]
    assert a == [gc.spot(k) for k in keys]
    assert 100 < sum(a) < 300
    gc.spot_share = 0.0
    assert not any(gc.spot(k) for k in keys[:100])
    gc.spot_share = 1.0
    assert all(gc.spot(k) for k in keys[:100])


def test_only_a_few_processes_get_a_gpu_slot_and_the_rest_run_bullet(tmp_path):
    """LITHOCAM_WORKERS > 1: six processes ask for a slot, LITHOCAM_GPU_CLEAR_PROCS = 2 get one; none crashes. The
    slot is a locked file, so it is free again when its process ends."""
    import subprocess
    code = ("import time\nfrom lithocam.gpu import clear\nok, why = clear.claim_slot()\n"
            "print('SLOT', int(ok), why)\ntime.sleep(4)\n")
    src = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ, TEMP=str(tmp_path), TMP=str(tmp_path), PYTHONPATH=src, LITHOCAM_GPU_CLEAR_PROCS="2")
    ps = [subprocess.Popen([sys.executable, "-c", code], env=env, stdout=subprocess.PIPE, text=True)
          for _ in range(6)]
    outs = [p.communicate(timeout=120)[0] for p in ps]
    got = [int(o.split("SLOT")[1].split()[0]) for o in outs]
    assert all(p.returncode == 0 for p in ps)
    assert sum(got) == 2 and "slots are held by other processes" in "".join(outs)
    p = subprocess.run([sys.executable, "-c", code.replace("time.sleep(4)", "")], env=env, capture_output=True,
                       text=True, timeout=120)
    assert "SLOT 1" in p.stdout                              # the slots were released when the six ended


# --------------------------------------------------------------------------------------------- kernel vs twin
def test_gpu_float32_lower_bound_never_above_the_float64_distance():
    _need_gpu()
    rng = np.random.default_rng(2)
    N = 300
    A = [_shape(rng) for _ in range(N)]
    B = [_shape(rng) for _ in range(N)]
    RA = np.array([_rot(rng) for _ in range(N)])
    RB = np.array([_rot(rng) for _ in range(N)])
    tA, tB = rng.normal(size=(N, 3)) * 0.15, rng.normal(size=(N, 3)) * 0.15
    g = CD.pair_bounds_gpu(A, RA, tA, B, RB, tB)
    c = np.array([CD.gjk_cpu(A[i], RA[i], tA[i], B[i], RB[i], tB[i]) for i in range(N)])
    assert np.isfinite(g).all()
    assert (g[:, 0] - c[:, 1]).max() <= CD.ROUNDING_M                      # LB32 <= UB64 + rounding bound
    assert np.abs(g[:, 1] - c[:, 1]).max() <= 6e-6                         # UB32 within 6 um of float64
    assert np.count_nonzero(c[:, 1] > 0.01) > 50


def _random_problem(rng, nw=2, nb=4, pieces=5):
    bodies = [_shape(rng, 0.05) for _ in range(nb)]
    world = []
    for _ in range(nw):
        ps = []
        for _ in range(pieces):
            V = rng.normal(size=(rng.integers(4, 12), 3)) * 0.03 + rng.uniform(-0.3, 0.3, 3)
            ps.append(CD.vertex_piece(V))
        world.append(ps)
    thr = rng.uniform(0.0, 0.03, (nw, nb))
    thr[0, 0] = -1.0                                         # one pair not checked
    return CD.ClearProblem(bodies, world, thr)


def test_gpu_clear_problem_never_clears_what_the_float64_twin_cannot():
    _need_gpu()
    rng = np.random.default_rng(3)
    P = _random_problem(rng)
    n = 120
    R = np.array([[[_rot(rng) for _ in range(P.nb)] for _ in range(P.nw)] for _ in range(n)])
    t = rng.uniform(-0.5, 0.5, (n, P.nw, P.nb, 3))
    gpu = P.notclear(R, t)
    P2 = CD.ClearProblem(P.bodies, P.world, np.where(P.thr >= 0, P.thr + 5e-6, P.thr))
    cpu = P2.notclear_cpu(R, t)                              # a hair stricter: rounding cannot flip it
    assert not np.any(~gpu & cpu)                            # cleared by the GPU, not clear on the twin: none
    assert 0.2 < np.mean(~gpu) < 0.95                         # both outcomes occur
    assert np.mean(gpu == cpu) > 0.95
    assert P.stats["candidates"] > 0


def test_gpu_non_finite_and_full_buffers_are_never_cleared(monkeypatch):
    _need_gpu()
    rng = np.random.default_rng(4)
    P = _random_problem(rng)
    n = 16
    R = np.array([[[_rot(rng) for _ in range(P.nb)] for _ in range(P.nw)] for _ in range(n)])
    t = rng.uniform(1.5, 2.0, (n, P.nw, P.nb, 3))             # far from every piece: all clear
    assert not P.notclear(R, t).any()
    t2, R2 = t.copy(), R.copy()
    t2[3, 1, 2, 0] = np.nan
    R2[5, 0, 1, 0, 0] = np.inf
    bad = P.notclear(R2, t2)
    assert bad[3] and bad[5] and bad.sum() == 2
    t3 = rng.uniform(-0.3, 0.3, (n, P.nw, P.nb, 3))
    normal = P.notclear(R, t3)
    assert (~normal).any()                                    # some are clear with room to test them
    monkeypatch.setattr(CD, "MAX_CANDIDATES", 1)              # no room for the candidate pairs
    P._dev = None
    full = P.notclear(R, t3)
    assert full.all() or (full | ~normal).all()               # no sample is cleared that had candidates to test
    assert full.sum() >= normal.sum()


# -------------------------------------------------------------------------------------------- station fixtures
def _bs():
    spec = importlib.util.spec_from_file_location("bench_stages", str(TOOLS / "bench_stages.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules["bench_stages"] = m
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def bs():
    return _bs()


def _env_on(monkeypatch, spot=0.05):
    monkeypatch.setenv(GC.ENV_SWITCH, "1")
    monkeypatch.delenv("LITHOCAM_FORCE_CPU", raising=False)
    monkeypatch.setenv("LITHOCAM_GPU_CLEAR_MIN_BATCH", "1")
    monkeypatch.setenv("LITHOCAM_GPU_CLEAR_SPOT", str(spot))
    monkeypatch.setenv("LITHOCAM_GPU_CLEAR_RESERVE_MB", "0")


def _poses(be, work, sp, inv, P, bs, n=150, sigmas=(0.0, 0.05, 0.2, 0.5), seed=3):
    from lithocam.studio import program
    rng = np.random.default_rng(seed)
    qs = []
    while len(qs) < n:
        T = program.down_pose(work, P + rng.normal(0, 40, 3)) @ bs._rz(rng.uniform(0, 6.28)) @ inv
        qs += [np.asarray(q, float) for q in be.cell.ik(T)[:1]]
    Q0 = np.array(qs)
    return np.vstack([Q0 + rng.normal(0, s, Q0.shape) for s in sigmas])


def _bullet_only(cell, Q, E=None, margin=0.0):
    pf = cell.part_field
    if pf is not None:
        pf.cache.clear()
    old = os.environ.get(GC.ENV_SWITCH)
    os.environ[GC.ENV_SWITCH] = "0"
    try:
        return cell.in_collision_many(Q, margin, E, certify=False)
    finally:
        if old is None:
            os.environ.pop(GC.ENV_SWITCH, None)
        else:
            os.environ[GC.ENV_SWITCH] = old


def _with_gpu(cell, Q, E=None, margin=0.0):
    if cell.part_field is not None:
        cell.part_field.cache.clear()
    return cell.in_collision_many(Q, margin, E, certify=False)


@pytest.fixture(scope="module")
def fx(bs, tmp_path_factory):
    pytest.importorskip("tesseract_robotics")
    return bs.build_fixture(tmp_path_factory.mktemp("gpuclear_fx"))


@needs_core
def test_gpu_verdicts_equal_bullet_on_the_hull_part_fixture(bs, fx, monkeypatch):
    _need_gpu()
    be, work, sp, inv, P = fx
    Q = _poses(be, work, sp, inv, P, bs)
    ref = _bullet_only(be.cell, Q)
    assert 0.05 < ref.mean() < 0.6                            # both verdicts occur
    _env_on(monkeypatch)
    GC.COUNTS.clear()
    be.cell.gpu_clear = None
    got = _with_gpu(be.cell, Q)
    assert np.array_equal(got, ref)
    c = GC.COUNTS
    assert c["gpu_rows"] == len(Q) and c["cleared"] > 0.5 * (~ref).sum()
    assert c["cleared"] + c["to_bullet"] == len(Q) and c["spot_checked"] > 0 and not c["disagree"]
    assert got[ref].all()                                     # every Bullet contact stays a contact
    assert not be.cell.gpu_clear.off
    # every contact on a world pair went to Bullet; a cleared sample that is a contact is a self pair (Bullet's)
    assert c["to_bullet"] + c["self_checks"] >= ref.sum()


@needs_core
def test_gpu_clear_is_off_without_the_switch_and_under_force_cpu(bs, fx, monkeypatch):
    be, work, sp, inv, P = fx
    Q = _poses(be, work, sp, inv, P, bs, n=40)
    ref = _bullet_only(be.cell, Q)
    monkeypatch.delenv(GC.ENV_SWITCH, raising=False)
    GC.COUNTS.clear()
    assert np.array_equal(_with_gpu(be.cell, Q), ref) and not GC.COUNTS
    monkeypatch.setenv(GC.ENV_SWITCH, "1")
    monkeypatch.setenv("LITHOCAM_FORCE_CPU", "1")
    assert np.array_equal(_with_gpu(be.cell, Q), ref) and not GC.COUNTS


@needs_core
def test_gpu_ladder_gives_the_same_verdicts_and_a_valid_plan(bs, fx, monkeypatch):
    _need_gpu()
    from lithocam.studio import planner
    be, work, sp, inv, P = fx
    rungs = bs.fixture_rungs(work, inv, P)
    be.cell.part_field.cache.clear()
    monkeypatch.setenv(GC.ENV_SWITCH, "0")
    a = planner.ladder(rungs, be, seed=np.zeros(6))
    _env_on(monkeypatch)
    be.cell.gpu_clear = None
    be.cell.part_field.cache.clear()
    GC.COUNTS.clear()
    b = planner.ladder(rungs, be, seed=np.zeros(6))
    assert GC.COUNTS["gpu_rows"] > 0 and GC.COUNTS["cleared"] > 0
    assert a.collisions_rejected == b.collisions_rejected      # the same nodes were rejected: the same verdicts
    assert a.rungs == b.rungs and a.choice == b.choice
    monkeypatch.setenv(GC.ENV_SWITCH, "0")
    be.cell.part_field.cache.clear()
    assert not any(be.cell.in_collision(q) for q in b.joints)  # the plan is valid for Bullet alone


@needs_core
def test_gpu_allowed_pairs_are_respected(bs, fx, monkeypatch):
    _need_gpu()
    be, work, sp, inv, P = fx
    cell = be.cell
    Q = _poses(be, work, sp, inv, P, bs, n=120, sigmas=(0.0, 0.1, 0.3))
    _env_on(monkeypatch)
    cell.gpu_clear = None
    before_bullet = _bullet_only(cell, Q)
    assert np.array_equal(_with_gpu(cell, Q), before_bullet)
    m = cell.gpu_clear.mirror
    j = m.world_links.index("part")
    ri = m.robot_links.index("spindle")
    assert (m.problem.thr[j, [i for i, l in enumerate(m.body_link) if l == "spindle"]] > 0).all()
    cell.allow_collision("spindle", "part", "test")           # the scene changes: the mirror must follow
    after_bullet = _bullet_only(cell, Q)
    assert after_bullet.sum() < before_bullet.sum()           # some contacts were the spindle's
    builds = GC.COUNTS["mirror_builds"]
    after_gpu = _with_gpu(cell, Q)
    assert GC.COUNTS["mirror_builds"] == builds + 1
    m2 = cell.gpu_clear.mirror
    assert "spindle" not in m2.robot_links or (m2.problem.thr[:, [i for i, l in enumerate(m2.body_link) if l == "spindle"]] < 0).all()
    assert np.array_equal(after_gpu, after_bullet)
    assert not cell.gpu_clear.off


@needs_core
def test_gpu_body_clearances_are_the_pair_margins_of_bullet(bs, fx, monkeypatch):
    _need_gpu()
    be, work, sp, inv, P = fx
    cell = be.cell
    Q = _poses(be, work, sp, inv, P, bs, n=120, sigmas=(0.0, 0.1, 0.3))
    _env_on(monkeypatch)
    cell.gpu_clear = None
    try:
        cell.set_body_clearance({("spindle", "stock"): 25.0, ("arm", "stock"): 12.0})
        ref = _bullet_only(cell, Q)
        got = _with_gpu(cell, Q)
        assert np.array_equal(got, ref)
        m = cell.gpu_clear.mirror
        # every Bullet pair margin carries the touch tolerance (robot.margin_data, dev/touch-is-hit 2026-12-07)
        from lithocam.robot import TOUCH_TOL_M
        col = [i for i, l in enumerate(m.body_link) if l == "spindle"]
        assert np.allclose(m.problem.thr[m.world_links.index("part"), col],
                           0.025 + TOUCH_TOL_M + CD.PREFILTER_MARGIN_MM / 1000.0)
        col = [i for i, l in enumerate(m.body_link) if l == "wrist_1_link"]
        assert np.allclose(m.problem.thr[m.world_links.index("part"), col],
                           0.012 + TOUCH_TOL_M + CD.PREFILTER_MARGIN_MM / 1000.0)
        # a different clearance, a different mirror
        cell.set_body_clearance({("spindle", "stock"): 5.0})
        assert np.array_equal(_with_gpu(cell, Q), _bullet_only(cell, Q))
    finally:
        cell.set_body_clearance({})


@needs_core
def test_gpu_mirror_follows_set_cutter(bs, fx, monkeypatch):
    _need_gpu()
    be, work, sp, inv, P = fx
    cell = be.cell
    tool = SimpleNamespace(id="T", kind="BallEndMill", diameter=12.0, flute_length=30.0, shank_diameter=12.0,
                           stickout=45.0, holder_diameter=30.0, holder_length=25.0)
    Q = _poses(be, work, sp, inv, P, bs, n=120, sigmas=(0.0, 0.1, 0.3))
    _env_on(monkeypatch)
    cell.gpu_clear = None
    be.set_cutter(None)
    ref0 = _bullet_only(cell, Q)
    assert np.array_equal(_with_gpu(cell, Q), ref0)
    n0 = cell.gpu_clear.mirror.nb
    builds = GC.COUNTS["mirror_builds"]
    try:
        be.set_cutter(tool)
        ref1 = _bullet_only(cell, Q)
        got1 = _with_gpu(cell, Q)
        assert GC.COUNTS["mirror_builds"] == builds + 1       # the new cutter bodies: a new mirror
        assert cell.gpu_clear.mirror.nb > n0
        links = set(cell.gpu_clear.mirror.robot_links)
        assert "cutter_body" in links and "cutter_tip" not in links      # the tip is allowed against the part
        assert np.array_equal(got1, ref1)
        assert ref1.sum() >= ref0.sum()
        be.set_cutter(None)
        assert np.array_equal(_with_gpu(cell, Q), _bullet_only(cell, Q))
        assert cell.gpu_clear.mirror.nb == n0
    finally:
        be.set_cutter(None)


@needs_core
def test_gpu_corrupted_kernel_is_caught_by_the_spot_check_and_switches_the_filter_off(bs, fx, monkeypatch):
    _need_gpu()
    be, work, sp, inv, P = fx
    cell = be.cell
    # The check needs Bullet contacts: the corrupted kernel "clears" them and the spot check must see the false clear
    # (one is enough; the asserts below need the first). The module fixture is shared and
    # test_gpu_allowed_pairs_are_respected allows spindle-part contacts before this test, so only ~4 % of the rows
    # are contacts here: measured 10..28 of 400 rows (n=100) and 34..58 of 1000 rows (n=250) over 22 seeds, and the
    # old floor of 20 on 400 rows failed on seed 3 + 10007 (15). With 1000 rows (250 poses x 4 noise levels) a floor
    # of 5 sits far below every measured count, so it holds for any seed; it is not a pinned lucky seed.
    Q = _poses(be, work, sp, inv, P, bs, n=250)
    ref = _bullet_only(cell, Q)
    assert ref.sum() >= 5
    _env_on(monkeypatch, spot=1.0)
    cell.gpu_clear = None
    GC.COUNTS.clear()
    GC.ISSUES.clear()
    cell.part_field.cache.clear()
    gc = cell._gpu_clear()
    gc.spot_corrupt = lambda cleared: np.ones_like(cleared)   # the kernel "clears" every sample: false clears
    got = cell.in_collision_many(Q, certify=False)
    assert np.array_equal(got, ref)                           # Bullet decided every contact in the end
    assert gc.off and GC.COUNTS["disagree"] == 1
    rec = GC.ISSUES[0]
    assert rec["code"] == "GPU_CLEAR_DISAGREE" and rec["severity"] == "error" and rec["pair"]
    assert "off for the rest of this run" in rec["message"]
    # for the rest of the run every sample goes to Bullet: no more clears
    cleared = GC.COUNTS["cleared"]
    assert np.array_equal(_with_gpu(cell, Q), ref)
    assert GC.COUNTS["cleared"] == cleared and cell._gpu_clear() is None


@needs_core
def test_gpu_unmirrorable_scene_is_refused_and_bullet_keeps_everything(bs, tmp_path, monkeypatch):
    _need_gpu()
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import planner, program, spindles
    be, work, sp, inv, P = bs.build_fixture(tmp_path / "f")
    cell = be.cell
    Q = _poses(be, work, sp, inv, P, bs, n=60)
    ref = _bullet_only(cell, Q)
    _env_on(monkeypatch)
    cell.gpu_clear = None
    # a sphere obstacle: a geometry the mirror does not have
    from tesseract_robotics.tesseract_geometry import Sphere
    cell._add_static("ball", [Sphere(0.05)], (0.4, 0.2, 0.3))
    ref2 = _bullet_only(cell, Q)
    GC.COUNTS.clear()
    got = _with_gpu(cell, Q)
    assert np.array_equal(got, ref2)
    assert cell.gpu_clear.mirror is None and "not a convex hull" in cell.gpu_clear.info["refused"]
    assert GC.COUNTS["cleared"] == 0 and GC.COUNTS["mirror_refused"] == 1 and GC.COUNTS["refused"] >= 1
    _ = ref


@needs_core
def test_gpu_harness_function_fills_the_gpu_column_and_the_gate_catches_a_false_clear(bs, tmp_path, monkeypatch):
    """tools/bench_stages.py GPU_FUNCS["contact"]: replay fills the GPU column (2x2 table, effective speed-up) from
    the real filter; a corrupted kernel that clears everything fails the false-clear gate."""
    _need_gpu()
    pytest.importorskip("tesseract_robotics")
    assert bs.GPU_FUNCS["contact"] is bs.gpu_clear_contact
    d = tmp_path / "cap"
    bs.run_fixture(d, n_ladders=2, n_contact=150, n_swept=8, tmp=tmp_path / "files")
    monkeypatch.setenv("LITHOCAM_GPU_CLEAR_RESERVE_MB", "0")
    rows = bs.replay(d, repeat=1)
    r = [x for x in rows if x["case"] == "contact"][0]
    assert r["valid"] and r["gpu_s"] is not None and r["gpu_s"] > 0
    assert r["false_clears"] == 0 and r["true_clears"] > 0 and r["true_clears"] + r["true_flags"] + r["false_flags"] == r["sampled"]
    assert r["borderline"] == r["true_flags"] + r["false_flags"]       # every sample not cleared goes to Bullet
    assert r["effective_speedup"] is not None and bs.gate(rows)["ok"]
    sw = [x for x in rows if x["case"] == "swept"][0]
    # the swept case has its own GPU function since 1e1dd19 (gpu_clear_swept): it runs and clears nothing Bullet's
    # cast finds in contact
    assert bs.GPU_FUNCS["swept"] is bs.gpu_clear_swept
    assert sw["valid"] and sw["gpu_s"] is not None and sw["gpu_s"] > 0 and sw["false_clears"] == 0
    # a kernel that clears every sample: the gate fails
    real = CD.ClearProblem.verdicts
    monkeypatch.setattr(CD.ClearProblem, "verdicts", lambda self, R, t, chunk=CD.CHUNK, contact=True: (
        np.zeros(len(R), bool), np.zeros(len(R), bool)))
    bad = bs.replay(d, repeat=1)
    b = [x for x in bad if x["case"] == "contact"][0]
    assert b["false_clears"] > 0 and not bs.gate(bad)["ok"] and "**FAIL**" in bs.stages_md(bad)
    monkeypatch.setattr(CD.ClearProblem, "verdicts", real)


@needs_core
def test_gpu_harness_swept_function_clears_on_an_e1_capture_and_the_gate_catches_a_false_clear(bs, tmp_path,
                                                                                               monkeypatch):
    """tools/bench_stages.py GPU_FUNCS["swept"] on a capture where the GPU does clear segments (the block fixture's
    swept calls above sit at the stone and certify none, so a function that never clears would pass there): a ur10e
    with the E1 table, segments as in test_gpu_swept. The function clears some segments, none that Bullet's cast finds
    in contact; a swept filter that certifies every segment makes false clears and fails the gate."""
    _need_gpu()
    pytest.importorskip("tesseract_robotics")
    from lithocam.gpu import swept as SW
    from lithocam.studio import planner, program
    from test_gpu_swept import _segments
    d = tmp_path / "cap_e1"
    monkeypatch.setenv("LITHOCAM_GPU_CLEAR_RESERVE_MB", "0")
    monkeypatch.delenv("LITHOCAM_FORCE_CPU", raising=False)
    cap = bs.install_capture(d, cap_max=100, study=False)
    try:
        be0, work, sp, inv, P = bs.build_fixture(tmp_path / "files")
        be = planner.CellBackend("ur10e", program.CELLS, sp, str(tmp_path / "files" / "block.obj"), work,
                                 {"diameter": 0.5, "height": 0.04, "driven": "e1"}, part_convex=True)
        be.set_tool_mode("spindle")
        assert be.table_axis
        QA, QB, EA, EB = _segments(bs, (be, be0, work, sp, inv, P), n=40, seed=4)
        for i in range(len(QA)):
            be.cell.in_collision_swept(QA[i], QB[i], 0.0, EA[i], EB[i])
    finally:
        cap.flush()
        bs.uninstall_capture()
    rows = bs.replay(d, repeat=1)
    sw = [x for x in rows if x["case"] == "swept" and x.get("n")]
    assert len(sw) == 1 and sw[0]["valid"] and sw[0]["gpu_s"] is not None
    sw = sw[0]
    assert 0 < sw["contact_share"] < 1                                  # both outcomes in the capture
    assert sw["false_clears"] == 0 and sw["true_clears"] > 0             # the GPU column does clear segments
    assert sw["true_clears"] + sw["true_flags"] + sw["false_flags"] == sw["sampled"] and bs.gate(rows)["ok"]
    # a swept filter that certifies every segment: the world contacts become false clears and the gate fails
    monkeypatch.setattr(SW.GpuSwept, "certify_many",
                        lambda self, QA, QB, margin, EA=None, EB=None, force=False: np.ones(len(QA), bool))
    bad = bs.replay(d, repeat=1)
    b = [x for x in bad if x["case"] == "swept" and x.get("n")][0]
    assert b["false_clears"] > 0 and not bs.gate(bad)["ok"]


@needs_core
def test_gpu_table_angle_e1_follows_the_joint(bs, tmp_path, monkeypatch):
    _need_gpu()
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import planner, program, spindles
    be0, work, sp, inv, P = bs.build_fixture(tmp_path / "f")
    obj = tmp_path / "f" / "block.obj"
    be = planner.CellBackend("ur10e", program.CELLS, sp, str(obj), work,
                             {"diameter": 0.5, "height": 0.04, "driven": "e1"}, part_convex=True)
    be.set_tool_mode("spindle")
    assert be.table_axis
    cell = be.cell
    rng = np.random.default_rng(8)
    Q = _poses(be0, work, sp, inv, P, bs, n=100, sigmas=(0.0, 0.1, 0.3))
    E = rng.uniform(-math.pi, math.pi, (len(Q), 1))
    ref = _bullet_only(cell, Q, E)
    assert 0.02 < ref.mean() < 0.9
    _env_on(monkeypatch)
    cell.gpu_clear = None
    GC.COUNTS.clear()
    got = _with_gpu(cell, Q, E)
    assert np.array_equal(got, ref)
    assert GC.COUNTS["cleared"] > 0 and cell.gpu_clear.mirror is not None
    assert set(cell.gpu_clear.mirror.world_links) <= {"part", "turntable_e1_link"}
