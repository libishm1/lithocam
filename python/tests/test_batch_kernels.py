# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Equivalence of the batch entry points (studio.core: drop_grid, drop_points, zigzag_arrays, cut_passes) with the
per-sample Python loops they replace: the arrays must be equal bit for bit (np.array_equal, -inf included), for a
ball, a bull and a flat cutter and for 1 and several threads."""
import math

import pytest

np = pytest.importorskip("numpy")
core = pytest.importorskip("lithocam.studio.core", exc_type=ImportError)
lc = core.lc
cam = pytest.importorskip("lithocam.studio.cam", exc_type=ImportError)

need = pytest.mark.skipif(not hasattr(lc, "drop_cutter_grid"), reason="core built before the batch entry points")


def _terrain(n=24, s=1.5):
    i, j = np.mgrid[0:n + 1, 0:n + 1]
    Z = 2 * np.sin(0.3 * i) * np.cos(0.2 * j) + 0.05 * i
    V = np.stack([i * s, j * s, Z], axis=-1)
    tris = []
    for a in range(n):
        for b in range(n):
            tris.append([V[a, b], V[a + 1, b], V[a + 1, b + 1]])
            tris.append([V[a, b], V[a + 1, b + 1], V[a, b + 1]])
    return np.asarray(tris, dtype=float)


def _cutters():
    out = []
    for kind, r, corner in ((lc.CutterKind.Ball, 2.0, 0.0), (lc.CutterKind.Bull, 3.0, 1.0), (lc.CutterKind.Flat, 1.5, 0.0)):
        c = lc.Cutter()
        c.kind, c.radius, c.corner = kind, r, corner
        out.append(c)
    return out


@pytest.fixture(scope="module")
def part():
    tris = _terrain()
    return tris, cam.trimesh(tris)


@need
@pytest.mark.parametrize("threads", ["1", "3"])
def test_drop_grid_and_points_equal_the_scalar_loop(part, monkeypatch, threads):
    monkeypatch.setenv("LITHOCAM_THREADS", threads)
    monkeypatch.setattr(core, "PARALLEL_MIN", 1)
    _, mesh = part
    xs, ys = np.linspace(-4, 40, 61), np.linspace(-3, 39, 47)
    for c in _cutters():
        ref = np.array([[lc.drop_cutter(c, mesh, float(x), float(y)) for x in xs] for y in ys])
        assert np.array_equal(core.drop_grid(c, mesh, xs, ys), ref)
        px, py = xs[:40], ys[7] + 0.37 * np.arange(40)
        assert np.array_equal(core.drop_points(c, mesh, px, py),
                              np.array([lc.drop_cutter(c, mesh, float(x), float(y)) for x, y in zip(px, py)]))


@need
@pytest.mark.parametrize("threads", ["1", "4"])
def test_zigzag_arrays_equal_the_cl_points(part, monkeypatch, threads):
    monkeypatch.setenv("LITHOCAM_THREADS", threads)
    _, mesh = part
    for c in _cutters():
        prm = cam._params(0.01, -1.0, c.radius)
        ref = lc.zigzag(c, mesh, -2.0, 38.0, -2.0, 38.0, 0.7, prm)
        got = core.zigzag_arrays(c, mesh, -2.0, 38.0, -2.0, 38.0, 0.7, prm)
        assert len(got) == len(ref)
        for A, ps in zip(got, ref):
            B = np.array([[p.x, p.y, p.z, 1.0 if p.contact else 0.0] for p in ps], dtype=float).reshape(-1, 4)
            assert np.array_equal(A, B)


@need
def test_field_grid_equals_the_per_sample_loop(part, monkeypatch):
    """cam._Field.H (now one drop_grid call) against the per-sample calls it replaced (allowance 0.3 mm)."""
    monkeypatch.setenv("LITHOCAM_THREADS", "2")
    tris, mesh = part
    tool = lc.find_tool(lc.stone_tool_library(), "S1") if hasattr(lc, "find_tool") else None
    if tool is None or not lc.has_cutter(tool):
        pytest.skip("no stone tool S1 with a drop-cutter model")
    fld = cam._Field(tris, mesh, tool, allowance=0.3, cell=0.5)
    old = np.array([[fld(x, y) for x in fld.xs] for y in fld.ys])
    assert np.array_equal(fld.H, old)


@need
def test_threaded_zmap_equals_serial(part, monkeypatch):
    monkeypatch.setenv("LITHOCAM_THREADS", "3")
    monkeypatch.setattr(core, "PARALLEL_MIN", 1)
    _, mesh = part
    for c in _cutters():
        passes = lc.zigzag(c, mesh, 0.0, 36.0, 0.0, 36.0, 2.0, cam._params(0.01, -1.0, c.radius))
        a = lc.make_stock(-2, 38, -2, 38, 0.25, 5.0)
        b = lc.make_stock(-2, 38, -2, 38, 0.25, 5.0)
        lc.cut_passes(a, c, passes)
        core.cut_passes(b, c, passes)
        assert np.array_equal(np.asarray(a.z), np.asarray(b.z))
    assert math.isclose(lc.zmap_tolerance(a), 0.25e-6)
