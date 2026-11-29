# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The cropped fine stock (lithocam.finestock, LITHOCAM_FINE_STOCK, off by default) on the CPU: the switch, the crop
grid on the stock box's lattice, the move filter (it changes no voxel), a crop equal to the whole grid inside it, the
start stock (box and resample), and the face figures. The GPU against the CPU: tests/test_gpu_finestock.py."""
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from lithocam import finestock as FS
from lithocam.sdfstock import SdfStock

ROOT = Path(__file__).resolve().parents[2]


def _frame(z, p):
    z = np.asarray(z, float) / np.linalg.norm(z)
    a = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(a, z)
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(z, x), z, p
    return T


def _walk(n, seed, centre, spread=1.5):
    """n 5-axis moves of a random walk around centre (tool z up to 40 deg from straight down)."""
    rng = np.random.default_rng(seed)
    P = np.cumsum(rng.normal(0, spread, (n + 1, 3)), 0) + np.asarray(centre, float)
    tilt = np.radians(rng.uniform(0, 40, n + 1))
    az = rng.uniform(0, 2 * math.pi, n + 1)
    z = np.c_[np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), -np.cos(tilt)]
    T = np.array([_frame(z[i], P[i]) for i in range(n + 1)])
    return T


BALL = {"kind": "ball", "r": 3.0, "D": 6.0, "flute": 6.0}
FLAT = {"kind": "cylinder", "r": 3.0, "length": 12.0, "corner_r": 0.0, "D": 6.0}
BULL = {"kind": "cylinder", "r": 3.0, "length": 12.0, "corner_r": 1.0, "D": 6.0}
CONE = {"kind": "cone", "r1": 0.5, "r2": 3.0, "ab": 2.5 / math.sin(math.radians(5.0)), "h": 25.0, "D": 6.0,
        "r": 0.5, "ball": True}


def _segs(models, seeds, centres, n=25):
    """[(model, P, ks)] segments of random walks, every move a feed move."""
    out = []
    for m, sd, c in zip(models, seeds, centres):
        P = _walk(n, sd, c)
        out.append((m, P, np.arange(1, len(P))))
    return out


def test_switch_off_by_default(monkeypatch):
    monkeypatch.delenv(FS.ENV_FINE_STOCK, raising=False)
    assert FS.requested() == 0.0
    for off in ("", "0", "off", "no", "false"):
        monkeypatch.setenv(FS.ENV_FINE_STOCK, off)
        assert FS.requested() == 0.0
    monkeypatch.setenv(FS.ENV_FINE_STOCK, "1")
    assert FS.requested() == 1.0
    monkeypatch.setenv(FS.ENV_FINE_STOCK, "0.5")
    assert FS.requested() == 0.5
    monkeypatch.setenv(FS.ENV_FINE_STOCK, "on")
    assert FS.requested() == 1.0
    for bad in ("fine", "-1", "nan"):
        monkeypatch.setenv(FS.ENV_FINE_STOCK, bad)
        with pytest.raises(ValueError):
            FS.requested()


def test_example_stock_step_calls_the_fine_stock_only_when_asked():
    """examples/statue_turntable.py: the fine stock is behind finestock.requested() (default: nothing new runs)."""
    src = (ROOT / "examples" / "statue_turntable.py").read_text(encoding="utf-8")
    i = src.index("def stock_stages(")
    body = src[i:src.index("\ndef ", i + 10)]
    assert "finestock.requested()" in body
    k = body.index("finestock.requested()")
    assert body[:k].count("finestock.run(") == 0 and body.count("finestock.run(") == 1


def test_crop_grid_lies_on_the_stock_box_lattice_and_the_box_field():
    box = ([0.3, -1.7, 2.0], [80.3, 38.3, 32.0])
    whole = SdfStock.from_box(box[0], box[1], 1.0)
    c = FS.Crop("c", np.array([20.4, 5.1, 3.3]), np.array([60.2, 30.9, 33.5]))
    st = FS.crop_stock(c, 1.0, box)
    k = np.rint((st.origin - whole.origin) / whole.cell).astype(int)
    assert np.allclose(st.origin, whole.origin + k * whole.cell, atol=1e-9)
    sub = whole.sdf[k[0]:k[0] + st.shape[0], k[1]:k[1] + st.shape[1], k[2]:k[2] + st.shape[2]]
    n = [min(st.shape[a], sub.shape[a]) for a in range(3)]
    assert np.abs(st.sdf[:n[0], :n[1], :n[2]].astype(float) - sub[:n[0], :n[1], :n[2]]).max() < 1e-5
    lo, hi = FS.snapped(c, 1.0, box[0])
    assert np.all(lo <= c.lo + 1e-9) and np.all(hi >= c.hi - 1e-9)
    e = FS.estimate(lo, hi, 1.0)
    assert e["shape"] == list(st.shape) and e["voxels"] == int(np.prod(st.shape))


def test_resample_is_the_example_resample():
    spec = importlib.util.spec_from_file_location("statue_turntable_example", ROOT / "examples" / "statue_turntable.py")
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    src = SdfStock.from_box([0, 0, 0], [60, 40, 30], 3.0)
    src.cut_ball([30, 20, 35], [10, 25, 22], 6.0)
    a = SdfStock(np.full((40, 30, 25), 9.0, np.float32), [-7.3, -4.1, -3.9], 1.7)
    b = SdfStock(np.full((40, 30, 25), 9.0, np.float32), [-7.3, -4.1, -3.9], 1.7)
    ex.resample_stock(src, a)
    FS.resample(src, b)
    assert np.array_equal(a.sdf, b.sdf)


@pytest.mark.parametrize("model", [BALL, FLAT, BULL, CONE], ids=["ball", "flat", "bull", "cone"])
def test_tool_reach_bounds_the_cut(model):
    """Every voxel one move changes lies in the box of its tips grown by the tool's reach and the band."""
    from lithocam.studio import process
    st = SdfStock.from_box([-40, -40, -40], [40, 40, 40], 1.0)
    st.sdf[...] = -st.band * st.cell                         # all stone: every voxel a tool reaches changes
    before = st.sdf.copy()
    P = _walk(1, 7, [0, 0, 0])
    process.cut_step(st, model, P[0], P[1])
    idx = np.argwhere(st.sdf != before)
    assert len(idx)
    X = st.origin + idx * st.cell
    R = FS.tool_reach(model) + (st.band + 1.0) * st.cell
    lo, hi = np.minimum(P[0, :3, 3], P[1, :3, 3]) - R, np.maximum(P[0, :3, 3], P[1, :3, 3]) + R
    assert np.all((X >= lo - 1e-9) & (X <= hi + 1e-9))


def test_move_filter_changes_no_voxel():
    """Cutting only the moves `moves_near` keeps gives the field of cutting every move (CPU)."""
    box = ([0.0, 0.0, 0.0], [120.0, 50.0, 30.0])
    c = FS.Crop("c", np.array([10.0, 10.0, 5.0]), np.array([40.0, 40.0, 30.0]))
    segs = _segs([BALL, FLAT, CONE, BALL], [1, 2, 3, 4], [[25, 25, 28], [26, 24, 27], [95, 25, 28], [60, 25, 28]])
    a, b = FS.crop_stock(c, 1.0, box), FS.crop_stock(c, 1.0, box)
    near = [FS.moves_near(a, m, P[ks - 1], P[ks]) for m, P, ks in segs]
    assert 0 < sum(int(x.sum()) for x in near) < sum(len(ks) for _, _, ks in segs)       # some moves dropped
    FS.cut_moves(a, segs, gpu=False)
    from lithocam.studio import process
    for m, P, ks in segs:                                   # every move, no filter
        for k in ks:
            process.cut_step(b, m, P[k - 1], P[k])
    assert np.array_equal(a.sdf, b.sdf)


def test_crop_equals_the_whole_grid_inside():
    """A crop at the stock box's cell and lattice holds the whole grid's values (CPU) away from its edge, so the face
    figures read the same."""
    box = ([0.0, 0.0, 0.0], [90.0, 50.0, 30.0])
    whole = SdfStock.from_box(box[0], box[1], 1.0)
    c = FS.Crop("c", np.array([15.0, 8.0, 4.0]), np.array([55.0, 42.0, 30.0]))
    st = FS.crop_stock(c, 1.0, box)
    segs = _segs([BALL, BULL, CONE], [11, 12, 13], [[30, 25, 28], [38, 22, 27], [50, 30, 28]], n=30)
    FS.cut_moves(st, segs, gpu=False)
    FS.cut_moves(whole, segs, gpu=False)
    k = np.rint((st.origin - whole.origin) / whole.cell).astype(int)
    m = int(st.band) + 2
    a = st.sdf[m:-m, m:-m, m:-m].astype(float)
    w = whole.sdf[k[0] + m:k[0] + st.shape[0] - m, k[1] + m:k[1] + st.shape[1] - m,
                  k[2] + m:k[2] + st.shape[2] - m]
    assert a.shape == w.shape and np.abs(a - w).max() < 1e-5
    rng = np.random.default_rng(0)
    P = rng.uniform(c.lo + FS.margin_for(1.0) / 2, c.hi - FS.margin_for(1.0) / 2, (500, 3))
    assert np.abs(FS.sample(st, P) - FS.sample(whole, P)).max() < 1e-5


def test_surface_figures_on_a_box():
    """A box stock, faces on planes inside it: s is the depth below the top face, exact for a plane (trilinear),
    clamped at the band; the area thresholds and the finished RMS follow."""
    st = SdfStock.from_box([0, 0, 0], [40, 40, 40], 1.0)
    rng = np.random.default_rng(1)
    depths = np.r_[np.full(50, 0.2), np.full(30, 0.5), np.full(20, 2.0), np.full(10, 8.0)]
    P = np.c_[rng.uniform(10, 30, (len(depths), 2)), 40.0 - depths]
    A = np.full(len(depths), 100.0)                        # 1 cm2 each
    f = FS.surface(st, P, A)
    assert f["faces"] == 110 and f["area_cm2"] == 110.0
    assert f["area_over_0.3mm_cm2"] == 60.0 and f["area_over_0.7mm_cm2"] == 30.0 and f["area_over_1mm_cm2"] == 30.0
    assert f["leftover_max_mm"] == pytest.approx(3.0, abs=1e-6)          # clamped at 3 cells
    assert f["finished_rms_mm"] == pytest.approx(math.sqrt((50 * 0.04 + 30 * 0.25) / 80), abs=6e-4)    # 3 decimals
    assert f["area_gouge_over_0.05mm_cm2"] == 0.0
    out = FS.surface(st, np.r_[P, [[20.0, 20.0, 40.6]]], np.r_[A, 100.0])   # 0.6 mm above the top: a gouge
    assert out["area_gouge_over_0.3mm_cm2"] == 1.0
    assert FS.sample(st, [[500.0, 0, 0]])[0] != FS.sample(st, [[500.0, 0, 0]])[0]          # NaN outside


def test_run_refuses_a_crop_over_the_limit(monkeypatch):
    monkeypatch.setenv(FS.ENV_MAX_VOXELS, "1000")
    V = np.array([[x, y, z] for x in (0, 100) for y in (0, 100) for z in (0, 100)], float)
    F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    station = SimpleNamespace(stock={"xmin": -10, "ymin": -10, "zmin": -10, "xmax": 110, "ymax": 110, "zmax": 110})
    res, stocks = FS.run(station, None, [], {}, (V, F), [FS.crop_of("all", V, F, None, 1.0)], 1.0, log=None,
                         keep=True)
    assert "refused" in res["crops"][0] and stocks == {}


def test_run_matches_the_studio_stock_inside_the_crop(monkeypatch):
    """finestock.run on a real expansion (UR10e dome raster, CPU) holds the studio stock's values (process.
    simulate_stock at the same cell) inside the crop: the same poses, order and cuts."""
    try:
        from lithocam.studio.core import lc
    except ImportError:
        pytest.skip("_lithocam not built")
    from lithocam.studio import cam, process, program
    from test_studio_program import dome
    monkeypatch.setenv("LITHOCAM_GPU_STOCK", "0")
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
    Vt = np.asarray(tris, float).reshape(-1, 3)
    Ft = np.arange(len(Vt)).reshape(-1, 3)
    c = Vt.mean(0)
    mask = np.linalg.norm(Vt[Ft].mean(1)[:, :2] - c[:2], axis=1) < 25.0          # the faces near the dome's middle
    crop = FS.crop_of("mid", Vt, Ft, mask, 2.0)
    res, stocks = FS.run(st, robot, [("Dome", ex)], lib, (Vt, Ft), [crop], 2.0, gpu=False, log=None, keep=True)
    row = res["crops"][0]["stages"][0]
    assert row["cuts"] > 0 and row["device"]["device"] == "cpu"
    whole = process.simulate_stock(st, robot, ex, lib, cell_mm=2.0, snapshots=2).stock
    s = stocks["mid"]
    k = np.rint((s.origin - whole.origin) / whole.cell).astype(int)
    assert np.allclose(s.origin, whole.origin + k * whole.cell, atol=1e-9)
    m = int(s.band) + 2
    a = s.sdf[m:-m, m:-m, m:-m].astype(float)
    w = whole.sdf[k[0] + m:k[0] + s.shape[0] - m, k[1] + m:k[1] + s.shape[1] - m, k[2] + m:k[2] + s.shape[2] - m]
    n = [min(a.shape[i], w.shape[i]) for i in range(3)]
    assert min(n) > 0 and np.abs(a[:n[0], :n[1], :n[2]] - w[:n[0], :n[1], :n[2]]).max() < 1e-5
    P, A = crop.surfaces["part"]
    assert np.nanmax(np.abs(FS.sample(s, P) - FS.sample(whole, P))) < 1e-5
