# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The stock simulations wired to the GPU (lithocam.gpu.stock, LITHOCAM_GPU_STOCK) against the CPU reference.

The switch tests run everywhere. The equivalence tests need warp-lang and a CUDA device and are skipped without
them. Bounds (docs/GPU.md, "Stock simulation"): every voxel of a GPU stock lies within OVER_MM above (over-removal,
the tight bound: more stone removed than the CPU) and UNDER_MM below (under-removal) the CPU stock, no voxel changes
its inside/outside sign where |sdf| > 1e-4 cell, and the removed volume per move agrees to float32 roundoff. The
posted coverage on the GPU gives the CPU's figures (the points near a threshold are recomputed on the CPU)."""
import math

import pytest

np = pytest.importorskip("numpy")

from lithocam import gpu  # noqa: E402
from lithocam.gpu import stock as gstock  # noqa: E402

needs_gpu = pytest.mark.skipif(not gpu.available(), reason="GPU path off: " + (gpu.why_not() or ""))


# ---------------------------------------------------------------- the switch (no GPU needed)
def test_switch_default_on_where_available_and_the_cpu_switches(monkeypatch):
    """Unset: the GPU above the break-even where one is present (owner decision 2026-11-17); 0 and
    LITHOCAM_FORCE_CPU=1 force the CPU; without a GPU the CPU, with the reason."""
    monkeypatch.delenv(gstock.ENV_GPU_STOCK, raising=False)
    assert gstock.requested() == "1"
    assert gstock.choose(10 ** 7)[0] == gpu.available()
    for off in ("0", "off", "no", "false"):
        monkeypatch.setenv(gstock.ENV_GPU_STOCK, off)
        use, why = gstock.choose(10 ** 7)
        assert not use and gstock.ENV_GPU_STOCK in why
    monkeypatch.delenv(gstock.ENV_GPU_STOCK)
    monkeypatch.setenv("LITHOCAM_FORCE_CPU", "1")
    use, why = gstock.choose(10 ** 7)
    assert not use and "LITHOCAM_FORCE_CPU" in why
    monkeypatch.delenv("LITHOCAM_FORCE_CPU")
    if gpu.available():
        assert gstock.choose(gstock.MIN_MOVES)[0]
        use, why = gstock.choose(gstock.MIN_MOVES - 1)
        assert not use and "break-even" in why
        monkeypatch.setenv(gstock.ENV_GPU_STOCK, "always")
        assert gstock.choose(1)[0]


def test_widen_never_reports_better():
    assert gstock.widen(0.5, "leftover") > 0.5 and gstock.widen(0.5, "gouge") > 0.5
    s = np.array([-1.0, -gstock.UNDER_MM / 2, 0.0, gstock.OVER_MM / 2, 1.0], np.float32)
    stone, gone = gstock.material_widened(s)
    assert stone.tolist() == [True, True, True, True, False]       # 0 and +OVER/2 may still be stone on the CPU
    assert gone.tolist() == [False, True, True, True, True]        # -UNDER/2 may already be air on the CPU
    # voxels the GPU did not change hold the CPU's own values: not widened
    before = s.copy()
    before[3] = 2.0
    stone, gone = gstock.material_widened(s, before)
    assert stone.tolist() == [True, True, False, True, False]
    assert gone.tolist() == [False, False, True, True, True]
    with pytest.raises(ValueError):
        gstock.widen(1.0, "volume")


def test_cpu_cutter_is_cut_step():
    """StockCutter(gpu=False) is process.cut_step move by move (the reference path)."""
    from lithocam.sdfstock import SdfStock
    from lithocam.studio import process
    P0, P1 = _moves(40, seed=1)
    m = {"kind": "ball", "r": 3.0, "D": 6.0, "flute": 8.0}
    a, b = SdfStock.from_box([0, 0, 0], [40, 40, 30], 1.0), SdfStock.from_box([0, 0, 0], [40, 40, 30], 1.0)
    c = gstock.StockCutter(a, gpu=False)
    c.add(m, P0, P1)
    va = c.flush()
    vb = np.array([process.cut_step(b, m, P0[i], P1[i]) for i in range(len(P0))])
    assert np.array_equal(va, vb) and np.array_equal(a.sdf, b.sdf)


def test_sampled_sweep_is_stable_under_roundoff():
    """SdfStock samples a flat end mill's move at <= cell/2; a move a whole number of half cells long must not get
    one pose more from a 1e-13 mm roundoff (it moved the stock by 0.49 mm on the relief before the 1e-9 slack)."""
    from lithocam.sdfstock import SdfStock
    a, b = SdfStock.from_box([0, 0, 0], [80, 40, 30], 2.0), SdfStock.from_box([0, 0, 0], [80, 40, 30], 2.0)
    assert a._n_samples(37.0) == a._n_samples(37.0 + 1e-13) == 38
    a.cut_cylinder([60.0, 20.0, 27.0], [23.0, 20.0, 27.0], [0, 0, 1.0], 6.0, 30.0)
    b.cut_cylinder([60.0, 20.0, 27.0], [23.0 - 1e-13, 20.0, 27.0], [1e-16, 0, 1.0], 6.0, 30.0)
    assert np.abs(a.sdf.astype(float) - b.sdf).max() < 1e-9


# ---------------------------------------------------------------- moves of every GPU tool model
def _frame(z, p):
    z = np.asarray(z, float) / np.linalg.norm(z)
    a = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(a, z)
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(z, x), z, p
    return T


def _moves(n, seed=3, L=(40.0, 40.0, 30.0), offset=(0.0, 0.0, 0.0)):
    """n 5-axis moves (pose pairs) of a random walk over a block: the tool z tilted up to 40 deg from straight down."""
    rng = np.random.default_rng(seed)
    L = np.asarray(L)
    P = np.cumsum(rng.normal(0, 1.5, (n + 1, 3)), 0) + L / 2 + np.array([0, 0, L[2] / 4])
    P = np.clip(P, [-5, -5, L[2] / 4], L + 5) + np.asarray(offset)
    tilt = np.radians(rng.uniform(0, 40, n + 1))
    az = rng.uniform(0, 2 * math.pi, n + 1)
    z = np.c_[np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), -np.cos(tilt)]
    T = np.array([_frame(z[i], P[i]) for i in range(n + 1)])
    return T[:-1], T[1:]


MODELS = {
    "ball": {"kind": "ball", "r": 3.0, "D": 6.0, "flute": 9.0},
    "flat": {"kind": "cylinder", "r": 4.0, "length": 20.0, "corner_r": 0.0, "D": 8.0},
    "bull": {"kind": "cylinder", "r": 4.0, "length": 20.0, "corner_r": 1.0, "D": 8.0},
    "disc": {"kind": "disc", "R": 12.0, "kerf": 2.0, "D": 24.0},
    "cone": None,          # built from a tapered ball in the test (statue.cone_model)
}


def _cone_model():
    from lithocam.statue import cone_model
    from types import SimpleNamespace
    from lithocam.studio.core import lc
    t = SimpleNamespace(kind=lc.ToolKind.TaperedBallMill, diameter=6.0, corner_radius=0.5, taper_angle=5.0,
                        id="T")
    try:
        return cone_model(t, 25.0)
    except Exception as e:  # noqa: BLE001
        pytest.skip("no cone model: {}".format(e))


@needs_gpu
@pytest.mark.parametrize("tool", ["ball", "flat", "bull", "disc", "cone"])
@pytest.mark.parametrize("cell,offset", [(1.0, (0.0, 0.0, 0.0)), (0.5, (1234.5, -800.0, 300.0))])
def test_gpu_cutter_matches_cut_step(tool, cell, offset):
    """Every GPU tool model against process.cut_step on the same 5-axis moves, on a block at the origin and on one
    far from it (the anchored float32 coordinates): field bounds, no sign change, per-move removed volume."""
    from lithocam.sdfstock import SdfStock
    m = _cone_model() if tool == "cone" else MODELS[tool]
    off = np.asarray(offset)
    P0, P1 = _moves(120 if tool != "disc" else 40, seed=5, offset=off)
    lo, hi = off, off + np.array([40.0, 40.0, 30.0])
    a, b = SdfStock.from_box(lo, hi, cell), SdfStock.from_box(lo, hi, cell)
    ca = gstock.StockCutter(a, gpu=False)
    ca.add(m, P0, P1)
    va = ca.flush()
    cb = gstock.StockCutter(b, gpu=True)
    cb.add(m, P0, P1)
    vb = cb.flush()
    cb.host()
    from lithocam.gpu import sdf as G
    o = G.compare(b.sdf, a.sdf, cell)
    print(tool, cell, offset, o, va.sum(), vb.sum())
    assert va.sum() > 50.0
    assert o["max_over_removal"] <= gstock.OVER_MM and o["max_under_removal"] <= gstock.UNDER_MM
    assert o["sign_flips_firm"] == 0
    assert np.all(np.abs(vb - va) <= 1e-5 * va.sum() + 1e-6 * cell ** 3 * 1e3)
    assert abs(vb.sum() - va.sum()) <= 1e-6 * va.sum()


# ---------------------------------------------------------------- studio workflows
@pytest.fixture(scope="module")
def dome_run():
    try:
        from lithocam.studio.core import lc
    except ImportError:
        pytest.skip("_lithocam not built")
    from lithocam.studio import cam, program
    from test_studio_program import dome
    tris = dome()
    part = (tris, cam.trimesh(tris))
    lib = {t.id: t for t in list(lc.stone_tool_library().tools) + list(lc.wood_tool_library().tools)}
    st = program.Station(robot="ur10e", work_xyz=[0.55, 0.15, 0.05], stock=cam.stock_box(tris, 3.0))
    prog = program.Program("Dome", [
        program.Step("set_tool", {"tool": "W7"}),
        program.Step("movej", {"joints": None}),
        program.Step("raster", {"tool": "W7", "stepover": 6.0, "tolerance": 0.05, "feed": 600.0}),
    ])
    robot = program.load_robot("ur10e")
    ex = program.expand(st, robot, prog, lib, part)
    assert not ex.errors
    return st, robot, prog, ex, lib


def test_simulate_stock_says_its_path_and_the_cpu_fk_switch(dome_run, monkeypatch):
    """LITHOCAM_GPU_STOCK=0: the CPU path, which the run states (messages, device, saved in a result). Batch
    forward kinematics (the default) against the per-sample path (LITHOCAM_STOCK_FK=sample): every cut pose within
    1e-9 mm and the stock within 1e-6 mm."""
    from lithocam.studio import process, result
    monkeypatch.setenv(gstock.ENV_GPU_STOCK, "0")
    st, robot, prog, ex, lib = dome_run
    run = process.simulate_stock(st, robot, ex, lib, cell_mm=2.0, snapshots=3)
    assert run.device == "cpu" and any(m.startswith("stock: CPU, float64") and "batch" in m for m in run.messages)
    monkeypatch.setenv(process.ENV_STOCK_FK, "sample")
    old = process.simulate_stock(st, robot, ex, lib, cell_mm=2.0, snapshots=3)
    assert any("per sample" in m for m in old.messages)
    for a, b in zip(run.steps, old.steps):
        assert np.abs(a.p0 - b.p0).max() < 1e-9 and np.abs(a.p1 - b.p1).max() < 1e-9
    assert np.abs(run.stock.sdf.astype(float) - old.stock.sdf).max() < 1e-6
    for seg in ex.segments:              # the poses themselves, every sample
        if len(seg.q):
            Wi = np.linalg.inv(process._turned_work(st, float(seg.yaw)))
            A = np.array([process.tool_pose_mm(robot, seg, q, Wi) for q in seg.q])
            assert np.abs(process.tool_poses_mm(st, robot, seg) - A).max() < 1e-9


def test_result_keeps_the_stock_device(dome_run, monkeypatch, tmp_path):
    from lithocam.studio import process, result
    monkeypatch.setenv(gstock.ENV_GPU_STOCK, "0")
    st, robot, prog, ex, lib = dome_run
    run = process.simulate_stock(st, robot, ex, lib, cell_mm=4.0, snapshots=2)
    run.device = "cuda:0"                # what a GPU run records; the file must carry it back
    p = result.save(tmp_path / "r.lcr.npz", st, prog, ex, run)
    assert result.load(p).stock_run.device == "cuda:0"


@needs_gpu
def test_simulate_stock_gpu_matches_cpu(dome_run, monkeypatch):
    """The studio stock simulation (and so save_result, setup sheets, the replay's stock check and the rest step's
    LiveStock, which read it) on the GPU against the CPU: same frames and steps, field and per-step bounds."""
    from lithocam.studio import livestock, process
    st, robot, prog, ex, lib = dome_run
    monkeypatch.setenv(gstock.ENV_GPU_STOCK, "0")
    cpu = process.simulate_stock(st, robot, ex, lib, cell_mm=1.0, snapshots=5)
    monkeypatch.setenv(gstock.ENV_GPU_STOCK, "always")
    gpu_ = process.simulate_stock(st, robot, ex, lib, cell_mm=1.0, snapshots=5)
    assert any("GPU float32" in m for m in gpu_.messages) and gpu_.device.startswith("cuda") and cpu.device == "cpu"
    from lithocam.gpu import sdf as G
    o = G.compare(gpu_.stock.sdf, cpu.stock.sdf, 1.0)
    print(o, cpu.total_removed, gpu_.total_removed)
    assert o["max_over_removal"] <= gstock.OVER_MM and o["max_under_removal"] <= gstock.UNDER_MM
    assert o["sign_flips_firm"] == 0
    assert len(gpu_.steps) == len(cpu.steps) and [f[0] for f in gpu_.frames] == [f[0] for f in cpu.frames]
    rc, rg = np.array([s.removed for s in cpu.steps]), np.array([s.removed for s in gpu_.steps])
    assert np.all(np.abs(rg - rc) <= 1e-5 * rc.sum())
    assert abs(gpu_.total_removed - cpu.total_removed) <= 1e-6 * cpu.total_removed
    for a, b in zip(cpu.steps, gpu_.steps):     # the poses come from the batch FK: within 1e-6 mm
        assert a.index == b.index and np.allclose(a.p1, b.p1, atol=1e-6) and np.allclose(a.axis, b.axis, atol=1e-9)
    assert np.allclose(gpu_.frame_volumes, cpu.frame_volumes, rtol=1e-6)
    # the rest step's leftover stock (what LiveStock serves) from the run, after every step, GPU against CPU
    monkeypatch.setenv(gstock.ENV_GPU_STOCK, "0")
    sc = livestock.stock_before_step(cpu, ex, lib, st, robot, len(prog.steps))
    monkeypatch.setenv(gstock.ENV_GPU_STOCK, "always")
    sg = livestock.stock_before_step(cpu, ex, lib, st, robot, len(prog.steps))
    assert sc.volume() < 0.99 * cpu.initial_volume
    o2 = G.compare(sg.sdf, sc.sdf, 1.0)
    assert o2["max_over_removal"] <= gstock.OVER_MM and o2["max_under_removal"] <= gstock.UNDER_MM
    assert o2["sign_flips_firm"] == 0


# ---------------------------------------------------------------- Z-map (studio.core.cut_passes_arrays)
@needs_gpu
@pytest.mark.parametrize("kind", ["Bull", "Ball", "Flat"])
def test_zmap_dispatch_follows_the_ship_table(kind, monkeypatch):
    """With the switch on, a bull-nose Z-map cut goes to the GPU (bounds of docs/GPU.md: over-removal 1e-4 mm);
    ball and flat stay on the threaded C++ kernel, bit for bit."""
    try:
        from lithocam.studio import core
        from lithocam.studio.core import lc
    except ImportError:
        pytest.skip("_lithocam not built")
    # passes off the cell rows: a cell centre exactly at the cutter edge (a pass a whole number of cells and R away)
    # is left uncut by the GPU by design (docs/GPU.md, Z-map under-removal at the cutter edge)
    rng = np.random.default_rng(9)
    passes = []
    for y in np.arange(2.0, 98.0, 1.5) + 0.137:
        xs = np.linspace(0, 100, 120)
        passes.append(np.c_[xs, np.full_like(xs, y), -2.0 + 2.0 * np.sin(xs / 7.0) + rng.normal(0, 0.05, len(xs))])
    c = lc.Cutter()
    c.kind = getattr(lc.CutterKind, kind)
    c.radius = 3.0
    if kind == "Bull":
        c.corner = 1.0

    def run(env):
        zm = lc.make_stock(0.0, 100.0, 0.0, 100.0, 0.5, 0.0)
        if env:
            monkeypatch.setenv(gstock.ENV_GPU_STOCK, env)
        else:
            monkeypatch.setenv(gstock.ENV_GPU_STOCK, "0")
        core.cut_passes_arrays(zm, c, passes)
        return np.asarray(zm.z, float)
    ref, on = run(""), run("always")
    d = on - ref
    if kind == "Bull":
        # over-removal within the bound everywhere; under-removal beyond it only on the few cells whose centre lies
        # within float32 roundoff of the cutter's side wall (docs/GPU.md, Z-map)
        assert (d != 0).any() and d.min() >= -gstock.OVER_MM and int((d > gstock.UNDER_MM).sum()) <= 3
    else:
        assert np.array_equal(on, ref)
    monkeypatch.setenv(gstock.ENV_GPU_STOCK, "1")           # below the break-even: the CPU, bit for bit
    zm = lc.make_stock(0.0, 100.0, 0.0, 100.0, 0.5, 0.0)
    core.cut_passes_arrays(zm, c, passes)
    assert np.array_equal(np.asarray(zm.z, float), ref)


# ---------------------------------------------------------------- posted coverage
@needs_gpu
def test_mesh_distance_matches_meshquery():
    """GPU point-to-mesh distance against MeshQuery.closest on a bumpy block 1.5 m from the origin: within EPS_MM,
    the same points without a triangle in reach (inf)."""
    from lithocam import statue as S
    from lithocam.gpu import meshdist
    from test_statue_tooling_coverage import grid_block
    V, F = grid_block(81, 81, (80.0, 80.0), 10.0, lambda X, Y: 3.0 * np.sin(X / 7.0) * np.cos(Y / 9.0))
    V = V + np.array([1500.0, -700.0, 400.0])
    Q = S.MeshQuery(V, F)
    rng = np.random.default_rng(4)
    P = V.min(0) - 5 + rng.uniform(0, 1, (60000, 3)) * (V.max(0) - V.min(0) + 10)
    for rmax in (2.0, 7.0):
        dc = Q.closest(P, rmax)[0]
        dg = meshdist.closest_distance(Q, P, rmax)
        f = np.isfinite(dc)
        assert np.array_equal(f, np.isfinite(dg))
        err = np.abs(dg[f] - dc[f]).max()
        print(rmax, err, f.mean())
        assert err <= meshdist.EPS_MM


@needs_gpu
@pytest.mark.parametrize("ridge", [False, True])
def test_posted_coverage_gpu_gives_the_cpu_figures(monkeypatch, ridge):
    from lithocam import statue as S
    from test_statue_tooling_coverage import _rapid, grid_block
    shape = (lambda X, Y: 5.0 - np.abs(X - 30.0) / 3.0) if ridge else (lambda X, Y: 2.0 * np.sin(X / 6.0))
    V, F = grid_block(61, 61, (60.0, 60.0), 10.0, shape)
    W = np.eye(4)
    W[:3, 3] = [2000.0, 0.0, 300.0]
    rng = np.random.default_rng(7)
    tips, axes, es = [], [], []
    for y in np.arange(3.0, 58.0, 5.0):
        e = float(rng.uniform(-180, 180))
        xs = np.linspace(2, 58, 40)
        z = 10.0 + (5.0 - np.abs(xs - 30.0) / 3.0 if ridge else 2.0 * np.sin(xs / 6.0)) + rng.normal(0, 0.3, len(xs))
        tips += [np.array([x, y, zz]) for x, zz in zip(xs, z)]
        axes += [np.array([0, 0, 1.0])] * len(xs)
        es += [e] * len(xs)
    text = _rapid(tips, axes, es, W)
    monkeypatch.setenv(gstock.ENV_GPU_STOCK, "0")
    cpu = S.coverage_from_program([("Finish", text)], V, F, W, {"B8": 4.0})
    monkeypatch.setenv(gstock.ENV_GPU_STOCK, "always")
    g = S.coverage_from_program([("Finish", text)], V, F, W, {"B8": 4.0})
    assert "gpu" in g and "gpu" not in cpu
    gg, gc = g.pop("gap_mm"), cpu.pop("gap_mm")
    assert np.array_equal(gg, gc)
    g.pop("gpu")
    assert g == cpu
