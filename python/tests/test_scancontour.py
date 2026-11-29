# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Scan contours (lithocam.scancontour): sections of a point cloud's signed distance (lithocam.pointsdf) and of a
mesh on a plane and on a family of planes, as edgedetect chains. Synthetic shapes only; for each the distance of
the contour from the exact curve is measured: sphere, cylinder, box with noise, an open half shell, a shell with a
hole. Open scans give open contours that end where the data ends."""
import json
import math

import numpy as np
import pytest

from lithocam import edgedetect as ED
from lithocam import edgeselect as SEL
from lithocam import pointsdf
from lithocam import scancontour as SC

R = 50.0


def fib(n):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z * z)
    t = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([r * np.cos(t), r * np.sin(t), z], 1)


@pytest.fixture(scope="module")
def sphere():
    N = fib(6000)
    return pointsdf.PointSdf(R * N, N)


@pytest.fixture(scope="module")
def half_shell():
    N = fib(6000)
    N = N[N[:, 2] >= 0]
    return pointsdf.PointSdf(R * N, N)


def box_cloud(size, h, noise, seed=0):
    rng = np.random.default_rng(seed)
    P, N = [], []
    for ax in range(3):
        o = [k for k in range(3) if k != ax]
        A, B = np.meshgrid(np.arange(h / 2, size[o[0]], h), np.arange(h / 2, size[o[1]], h), indexing="ij")
        for side in (0, 1):
            Q = np.zeros((A.size, 3))
            Q[:, o[0]], Q[:, o[1]], Q[:, ax] = A.ravel(), B.ravel(), side * size[ax]
            n = np.zeros(3)
            n[ax] = 1 if side else -1
            P.append(Q)
            N.append(np.tile(n, (len(Q), 1)))
    P, N = np.vstack(P), np.vstack(N)
    return P + rng.normal(0, noise, P.shape), N


def rect_dist(p, sx, sy):
    """Distance of xy points from the border of the rectangle [0, sx] x [0, sy]."""
    x, y = p[:, 0], p[:, 1]
    dx = np.maximum(np.maximum(-x, x - sx), 0)
    dy = np.maximum(np.maximum(-y, y - sy), 0)
    inside = np.minimum(np.minimum(x, sx - x), np.minimum(y, sy - y))
    return np.where((dx == 0) & (dy == 0), inside, np.hypot(dx, dy))


def box_mesh(sx, sy, sz, top=True):
    V = np.array([[x, y, z] for z in (0, sz) for y in (0, sy) for x in (0, sx)], float)
    Q = [(0, 2, 3, 1), (0, 1, 5, 4), (1, 3, 7, 5), (3, 2, 6, 7), (2, 0, 4, 6)] + ([(4, 5, 7, 6)] if top else [])
    F = np.array([t for a, b, c, d in Q for t in ((a, b, c), (a, c, d))], np.int64)
    return V, F


# ---------------------------------------------------------------- the grid tracer
def test_marching_squares_traces_a_circle_and_stops_at_masked_nodes():
    x = np.arange(-10, 11, 1.0)
    X, Y = np.meshgrid(x, x, indexing="ij")
    S = np.hypot(X, Y) - 6.3
    ij, keys, polys = SC.marching_squares(S, np.ones_like(S, bool))
    assert len(polys) == 1 and polys[0][1] and len(np.unique(keys)) == len(keys)
    P = ij[polys[0][0]] - 10.0
    assert np.abs(np.hypot(P[:, 0], P[:, 1]) - 6.3).max() < 0.05          # linear interpolation on a 1.0 grid
    valid = X < 2.5                                                       # the right part was never evaluated
    ij, _, polys = SC.marching_squares(S, valid)
    assert len(polys) == 1 and not polys[0][1]                            # open: it ends at the mask, no closing
    assert (ij[polys[0][0]][:, 0] - 10.0).max() <= 2.0
    # a saddle cell: the mean of its nodes decides which corners join
    sad = np.array([[1.0, -1.0], [-1.0, 1.0]])
    assert len(SC.marching_squares(sad + 0.2, np.ones((2, 2), bool))[2]) == 2
    assert SC.marching_squares(sad, np.zeros((2, 2), bool))[2] == []


# ---------------------------------------------------------------- point clouds
def test_sphere_cloud_family_gives_closed_circles_on_the_zero_set(sphere):
    es = SC.contours_cloud(sphere, (0, 0, 1), (0, 0, 0), cell=2.0, coverage="support", spacing=20.0)
    assert [c.extra["offset_mm"] for c in es.chains] == [-40.0, -20.0, 0.0, 20.0, 40.0]
    assert es.stats["units"] == "mm" and es.stats["cell_mm"] == 2.0 and es.stats["planes"] == 5
    assert es.stats["coverage_from"].startswith("measured") and es.stats["coverage_mm"] > 0
    assert es.stats["masked_length_mm"] == 0.0 and es.stats["closed"] == 5 and es.stats["open"] == 0
    for c in es.chains:
        z = c.extra["offset_mm"]
        r = math.sqrt(R * R - z * z)
        assert c.kind == "section" and c.closed and c.id.startswith("SE-")
        assert c.extra["zero_dev_max_mm"] < 1e-9                         # on the field's zero set after projection
        exact = np.abs(np.hypot(c.points[:, 0], c.points[:, 1]) - r).max()
        assert exact < 0.01, exact                                       # measured: 0.0009 mm at 6000 samples
        assert abs(c.length - 2 * math.pi * r) < 0.002 * 2 * math.pi * r  # an inscribed polygon at a 2 mm cell
        assert np.allclose(c.points[:, 2], z) and np.allclose(c.normal_left, (0, 0, 1))
        assert np.allclose(np.linalg.norm(c.tangents, axis=1), 1.0) and np.abs(c.tangents[:, 2]).max() < 1e-12
        radial = c.points / np.linalg.norm(c.points, axis=1, keepdims=True)
        assert np.sum(c.normal_right * radial, 1).min() > 0.999          # the surface normal, outward
        P = c.points
        assert np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]) > 0   # counter-clockwise
        assert c.op == "disc_cut" and c.extra["plan_section"] and c.extra["open_ends"] == 0
    rep = SC.report(es)
    assert len(rep["contours"]) == 5 and rep["contours"][0]["zero_dev_max_mm"] < 1e-9
    json.dumps(rep)
    # the same request gives the same ids (they are geometric)
    es2 = SC.contours_cloud(sphere, (0, 0, 1), (0, 0, 0), cell=2.0, coverage="support", spacing=20.0)
    assert [c.id for c in es2.chains] == [c.id for c in es.chains]
    # a single plane, a tilted one: a great circle
    one = SC.contours_cloud(sphere, (1, 1, 0), (0, 0, 0), cell=2.0, coverage=6.0)
    assert len(one.chains) == 1 and one.chains[0].closed and not one.chains[0].extra["plan_section"]
    assert np.abs(np.linalg.norm(one.chains[0].points, axis=1) - R).max() < 0.01
    assert one.chains[0].op == "none" and one.stats["coverage_from"] == "given by the caller"


def test_cylinder_cloud_circle_and_open_lines():
    th = np.arange(0, 2 * np.pi, 2.0 / 30)
    T, Z = np.meshgrid(th, np.arange(1, 80, 2.0), indexing="ij")
    N = np.stack([np.cos(T).ravel(), np.sin(T).ravel(), 0 * Z.ravel()], 1)
    P = 30 * N + np.stack([0 * Z.ravel(), 0 * Z.ravel(), Z.ravel()], 1)       # the side only: open at both ends
    f = pointsdf.PointSdf(P, N)
    es = SC.contours_cloud(f, (0, 0, 1), (0, 0, 40), cell=1.0, coverage=4.0)
    (c,) = es.chains
    assert c.closed and np.abs(np.hypot(c.points[:, 0], c.points[:, 1]) - 30).max() < 0.01
    es = SC.contours_cloud(f, (0, 1, 0), (0, 0, 0), cell=1.0, coverage=4.0)
    assert len(es.chains) == 2 and all(not c.closed for c in es.chains)
    for c in es.chains:
        assert np.abs(np.abs(c.points[:, 0]) - 30).max() < 0.01              # the two generator lines
        assert c.extra["open_ends"] == 2 and c.extra["end_gap_mm"][0] == pytest.approx(60.0, abs=0.01)
        z = c.points[:, 2]
        assert z.min() >= 1 - 4.0 - 1e-6 and z.max() <= 79 + 4.0 + 1e-6      # at most `coverage` past the last sample
        assert z.min() < 1.0 and z.max() > 79.0
    assert es.stats["open"] == 2 and es.stats["closed"] == 0


def test_noisy_box_cloud_gives_a_rectangle_with_rounded_corners():
    P, N = box_cloud((100, 60, 40), 2.0, 0.05)
    f = pointsdf.PointSdf(P, N)
    es = SC.contours_cloud(f, (0, 0, 1), (0, 0, 20), cell=1.0, coverage="support")
    (c,) = es.chains
    assert c.closed and c.extra["zero_dev_max_mm"] < 1e-6
    d = rect_dist(c.points, 100, 60)
    corner = np.min(np.stack([np.hypot(c.points[:, 0] - x, c.points[:, 1] - y) for x in (0, 100) for y in (0, 60)]), 0)
    assert d[corner > 10].max() < 0.1          # straight sides: within the 0.05 mm noise (measured 0.021 mm)
    assert 0.2 < d.max() < es.stats["coverage_mm"]   # corners are rounded over the fit neighbourhood (measured 0.94)
    assert abs(c.length - 320.0) < 8.0


def test_open_half_shell_gives_open_contours_that_end_where_the_data_ends(half_shell):
    f = half_shell
    es = SC.contours_cloud(f, (0, 1, 0), (0, 0, 0), cell=2.0, coverage="support")
    cov = es.stats["coverage_mm"]
    (c,) = es.chains
    assert not c.closed and c.extra["open_ends"] == 2
    assert np.abs(np.hypot(c.points[:, 0], c.points[:, 2]) - R).max() < 0.02      # on the half circle (0.007)
    assert c.points[:, 2].min() >= -cov - 1e-6                    # at most `coverage` past the rim, never around
    assert c.length < math.pi * R + 2 * cov + 1.0
    assert es.stats["masked_length_mm"] > 0 and c.extra["masked_length_mm"] == es.stats["masked_length_mm"]
    assert es.stats["traced_length_mm"] == pytest.approx(c.length + es.stats["masked_length_mm"], abs=1e-3)
    assert c.extra["end_gap_mm"][0] == pytest.approx(2 * R, abs=1.0)              # the chord between its two ends
    with pytest.raises(ValueError, match="no closed loop"):
        SEL.grow_loop(es, c.id)                                                  # the gap is never closed by a guess
    # a tighter coverage ends the contour nearer the rim
    tight = SC.contours_cloud(f, (0, 1, 0), (0, 0, 0), cell=2.0, coverage=3.0)
    assert tight.chains[0].points[:, 2].min() >= -3.0 - 1e-6 and tight.chains[0].length < c.length
    # a plane that meets the shell in a full circle is closed
    top = SC.contours_cloud(f, (0, 0, 1), (0, 0, 10), cell=2.0, coverage="support")
    assert len(top.chains) == 1 and top.chains[0].closed and top.stats["masked_length_mm"] == 0.0


def test_a_hole_in_the_scan_opens_the_contour_there():
    N = fib(6000)
    hole = np.arccos(np.clip(N @ np.array([1.0, 0, 0]), -1, 1)) < math.radians(25)    # a cap around +x is missing
    f = pointsdf.PointSdf(R * N[~hole], N[~hole])
    es = SC.contours_cloud(f, (0, 0, 1), (0, 0, 0), cell=2.0, coverage=4.0)
    (c,) = es.chains
    assert not c.closed
    ang = np.degrees(np.arctan2(c.points[:, 1], c.points[:, 0]))
    assert np.abs(ang).min() > 25 - np.degrees(4.0 / R) - 1.0            # no vertex inside the hole beyond coverage
    chord = 2 * R * math.sin(math.radians(25))
    assert chord - 2 * 4.0 - 1.0 < c.extra["end_gap_mm"][0] <= chord + 2.0
    assert np.abs(np.linalg.norm(c.points, axis=1) - R).max() < 0.05
    assert es.stats["masked_length_mm"] > 0                               # the bridge over the rim was traced, dropped


def test_cell_and_coverage_have_no_default(sphere):
    with pytest.raises(SC.ContourError, match="give cell"):
        SC.contours_cloud(sphere, (0, 0, 1), coverage=5.0)
    with pytest.raises(SC.ContourError, match="give coverage"):
        SC.contours_cloud(sphere, (0, 0, 1), cell=2.0)
    with pytest.raises(SC.ContourError, match="no plane of spacing"):
        SC.contours_cloud(sphere, (0, 0, 1), (0, 0, 200), cell=2.0, coverage=5.0, spacing=500.0)
    with pytest.raises(SC.ContourError, match="normal must not be zero"):
        SC.contours_cloud(sphere, (0, 0, 0), cell=2.0, coverage=5.0)
    with pytest.raises(SC.ContourError, match="above the cap"):
        SC.contours_cloud(sphere, (0, 0, 1), cell=2.0, coverage=5.0, max_nodes=100)
    far = SC.contours_cloud(sphere, (0, 0, 1), (0, 0, 200), cell=2.0, coverage=5.0)   # a plane that misses the scan
    assert far.chains == [] and far.stats["zero_dev_max_mm"] is None


# ---------------------------------------------------------------- meshes
def test_mesh_sections_are_exact_and_an_open_mesh_gives_open_contours():
    V, F = box_mesh(100, 60, 40)
    es = SC.contours_mesh(V, F, (0, 0, 1), (0, 0, 0), spacing=10.0)
    assert [c.extra["offset_mm"] for c in es.chains] == [10.0, 20.0, 30.0] and es.source == "scan mesh"
    for c in es.chains:
        assert c.closed and rect_dist(c.points, 100, 60).max() < 1e-12 and c.length == pytest.approx(320.0)
        assert c.extra["zero_dev_max_mm"] == 0.0 and c.extra["plane_dev_max_mm"] < 1e-12
        assert c.extra["masked_length_mm"] == 0.0 and c.op == "disc_cut"
    assert es.stats["cell_mm"] is None and es.V is not None
    Vo, Fo = box_mesh(100, 60, 40, top=False)
    es = SC.contours_mesh(Vo, Fo, (0, 1, 0), (0, 30, 0))
    (c,) = es.chains
    assert not c.closed and c.length == pytest.approx(40 + 100 + 40)       # a U: it ends on the open border
    assert sorted(round(float(p[2]), 9) for p in (c.points[0], c.points[-1])) == [40.0, 40.0]
    with pytest.raises(SC.ContourError, match="no triangles"):
        SC.contours_mesh(np.zeros((0, 3)), np.zeros((0, 3), int), (0, 0, 1))


# ---------------------------------------------------------------- selection on contours
def test_sections_work_with_picking_growth_selections_and_operations(sphere):
    kw = dict(cell=2.0, coverage="support", spacing=20.0)
    es = SC.contours_cloud(sphere, (0, 0, 1), (0, 0, 0), **kw)
    eq = next(c for c in es.chains if c.extra["offset_mm"] == 0.0)
    hit = SEL.pick_chain(es, (200.0, 0.0, 0.0), (-1.0, 0.0, 0.0), tol=0.005)
    assert hit is not None and hit.id == eq.id and hit.kind == "edge_chain"
    assert SEL.grow_tangent(es, eq.id) == [eq.id] and SEL.grow_loop(es, eq.id) == [eq.id]
    assert eq.id in SEL.pickable("disc_cut", es)["closed_loop"]
    assert SEL.pickable("chamfer", es)["edge_chain"] == []                # not a crease: chamfer does not take it
    sel = SEL.make_selection(es, [eq.id], kind="closed_loop", op="disc_cut")
    assert sel.params["contour"]["cell"] == 2.0 and sel.items[0]["kind"] == "section"
    again = SC.contours_cloud(sphere, (0, 0, 1), (0, 0, 0), **kw)
    res = SEL.resolve(SEL.Selection.from_json(sel.to_json()), again)
    assert res.ok and not res.params_changed and not res.part_changed
    out = SEL.fill("disc_cut", sel, again)
    pts = np.array([[float(t) for t in p.split(",")] for p in out["params"]["outline"].split(";")])
    assert np.abs(np.hypot(pts[:, 0], pts[:, 1]) - R).max() < 0.01
    assert ED.to_operation(eq, "engrave")["params"]["paths"].count(";") >= len(eq.points) - 1
    assert ED.to_operation([eq], "disc_cut")["params"]["outline"]
    # another spacing moves the planes: the equator still resolves, a lost level names its nearest candidates
    lo = next(c for c in es.chains if c.extra["offset_mm"] == 20.0)
    es25 = SC.contours_cloud(sphere, (0, 0, 1), (0, 0, 0), cell=2.0, coverage="support", spacing=25.0)
    res = SEL.resolve(SEL.make_selection(es, [lo.id]), es25)
    assert not res.ok and res.missing == [lo.id] and res.params_changed and len(res.nearest[lo.id]) >= 2
    assert es25.get(res.nearest[lo.id][0][0]).extra["offset_mm"] == 25.0
    # a section on a vertical plane has no outline in plan: plan operations refuse it
    vert = SC.contours_cloud(sphere, (0, 1, 0), (0, 0, 0), cell=2.0, coverage="support")
    v = vert.chains[0]
    ok, why = SEL.accepts("disc_cut", "closed_loop", v)
    assert not ok and "normal to z" in why
    assert not SEL.accepts("engrave", "edge_chain", v)[0] and SEL.accepts("engrave", "edge_chain", eq)[0]
    with pytest.raises(ValueError, match="normal to z"):
        SEL.make_selection(vert, [v.id], kind="closed_loop", op="disc_cut")


def test_mesh_section_selection_resolves_on_the_part_again():
    V, F = box_mesh(100, 60, 40)
    es = SC.contours_mesh(V, F, (0, 0, 1), (0, 0, 0), spacing=10.0)
    sel = SEL.make_selection(es, [es.chains[1].id], kind="closed_loop", op="disc_cut")
    res, es2 = SEL.resolve_part(SEL.Selection.from_json(sel.to_json()), V, F)
    assert res.ok and not res.part_changed and not res.params_changed
    res, _ = SEL.resolve_part(sel, V * [1.0, 1.2, 1.0], F)               # the part grew in y: the outline moved
    assert not res.ok and res.part_changed and res.nearest[sel.ids[0]][0][2] > 0
