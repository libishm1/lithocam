# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Wire roughing (lithocam.wirerough, stage W2a): known answers on a sphere, a rotated box, an L-shaped prism and a
torus; refusal of a cut that crosses the allowance; determinism."""
import json
import math

import numpy as np
import pytest

from lithocam.wirerough import _grid as G
from lithocam.wirerough import contour as C
from lithocam.wirerough import curve as CV
from lithocam.wirerough import plan as P


# ---------------------------------------------------------------- test shapes
def uv_sphere(r, n=64, c=(0.0, 0.0, 0.0)):
    th = np.linspace(0, np.pi, n + 1)[1:-1]
    ph = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
    m = len(ph)
    V = [[0, 0, r]] + [[r * np.sin(t) * np.cos(p), r * np.sin(t) * np.sin(p), r * np.cos(t)] for t in th for p in ph]
    V.append([0, 0, -r])
    V = np.array(V) + np.asarray(c, float)
    F = [[0, 1 + k, 1 + (k + 1) % m] for k in range(m)]
    for i in range(len(th) - 1):
        for k in range(m):
            a, b = 1 + i * m + k, 1 + i * m + (k + 1) % m
            F += [[a, a + m, b + m], [a, b + m, b]]
    last, base = len(V) - 1, 1 + (len(th) - 1) * m
    F += [[last, base + (k + 1) % m, base + k] for k in range(m)]
    return V, np.array(F)


def prism(poly, z0, z1):
    """Closed prism over a simple counter-clockwise polygon (ear clipping)."""
    poly = [tuple(p) for p in poly]
    n = len(poly)
    idx = list(range(n))
    tris = []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    while len(idx) > 3:
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = poly[i0], poly[i1], poly[i2]
            if cross(a, b, c) <= 0:
                continue
            if any(cross(a, b, poly[j]) >= 0 and cross(b, c, poly[j]) >= 0 and cross(c, a, poly[j]) >= 0
                   for j in idx if j not in (i0, i1, i2)):
                continue
            tris.append((i0, i1, i2))
            idx.pop(k)
            break
    tris.append(tuple(idx))
    V = np.array([[x, y, z0] for x, y in poly] + [[x, y, z1] for x, y in poly], float)
    F = [[c, b, a] for a, b, c in tris] + [[a + n, b + n, c + n] for a, b, c in tris]
    for i in range(n):
        j = (i + 1) % n
        F += [[i, j, j + n], [i, j + n, i + n]]
    return V, np.array(F)


def box(lo, hi):
    return prism([(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])], lo[2], hi[2])


def torus_y(R, r, centre, n=72, m=36):
    """Torus about an axis parallel to y."""
    V = []
    for i in range(n):
        u = 2 * np.pi * i / n
        for j in range(m):
            v = 2 * np.pi * j / m
            x = (R + r * np.cos(v)) * np.cos(u)
            z = (R + r * np.cos(v)) * np.sin(u)
            y = r * np.sin(v)
            V.append([x, y, z])
    V = np.array(V) + np.asarray(centre, float)
    F = []
    for i in range(n):
        for j in range(m):
            a = i * m + j
            b = ((i + 1) % n) * m + j
            c = ((i + 1) % n) * m + (j + 1) % m
            d = i * m + (j + 1) % m
            F += [[a, b, c], [a, c, d]]
    return V, np.array(F)


def rotz(V, deg):
    a = math.radians(deg)
    R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    return np.asarray(V, float) @ R.T


TABLE = box((-400.0, -400.0, -20.0), (400.0, 400.0, 0.0))


def tri_dist_2d(Q, T):
    """Brute force distance from points to the union of 2D triangles (0 inside)."""
    out = np.full(len(Q), np.inf)
    for t in T:
        S = np.stack([t[[0, 1]], t[[1, 2]], t[[2, 0]]])
        d = G.seg_dist(Q, S).min(axis=1)
        a2 = (t[1, 0] - t[0, 0]) * (t[2, 1] - t[0, 1]) - (t[1, 1] - t[0, 1]) * (t[2, 0] - t[0, 0])
        if abs(a2) > 0:
            s = []
            for k in range(3):
                p, q = t[k], t[(k + 1) % 3]
                s.append(((q[0] - p[0]) * (Q[:, 1] - p[1]) - (q[1] - p[1]) * (Q[:, 0] - p[0])) * np.sign(a2))
            inside = (s[0] >= 0) & (s[1] >= 0) & (s[2] >= 0)
            d = np.where(inside, 0.0, d)
        out = np.minimum(out, d)
    return out


# ---------------------------------------------------------------- contour
def test_contour_contains_every_vertex_on_a_messy_mesh():
    """Scanned-like mesh: jittered vertices, a duplicated and flipped copy of some triangles, an open hole; the
    outer polygon contains every projected vertex and the exact distance matches a brute force."""
    rng = np.random.default_rng(7)
    V, F = uv_sphere(30.0, n=24)
    V = V + rng.normal(0, 0.6, V.shape)
    F = np.vstack([F[10:], F[:200][:, ::-1]])                   # open (first 10 removed) and overlapping copies
    for d in ([1, 0.3, 0.2], [0.2, -1, 0.5], [0, 0, 1]):
        fr = C.view_frame(d, [0, 0, 1])
        con = C.outer_contour(V, F, fr, 0.5, 10.0)
        Q = fr.to_plane(V)[np.unique(F)]
        assert len(con.outer) == 1
        assert G.points_in_polygons(Q, con.outer).all()
        # exact distance from points outside the filled outline against a brute force over all triangles
        P2 = rng.uniform(-45, 45, (300, 2))
        d_ex = con.distance(P2)
        out = ~con.grid.lookup(con.filled, P2, False)
        bf = tri_dist_2d(P2[out], fr.to_plane(V)[F])
        assert np.allclose(d_ex[out], bf, atol=1e-9)


def test_contour_hole_of_a_torus():
    V, F = torus_y(40.0, 12.0, (0, 0, 52.0))
    fr = C.view_frame([0, 1, 0], [0, 0, 1])
    con = C.outer_contour(V, F, fr, 0.5, 10.0)
    assert len(con.holes) == 1
    inner = 28.0 * math.cos(math.pi / 72)                       # the polygon's inner radius at mid-edge
    assert abs(con.hole_areas[0] - math.pi * inner ** 2) / (math.pi * inner ** 2) < 0.03


# ---------------------------------------------------------------- curve
def test_sphere_every_view_gives_a_circle():
    V, F = uv_sphere(40.0, n=96)
    for th in (0.0, 45.0, 90.0, 135.0):
        d = [math.cos(math.radians(th)), math.sin(math.radians(th)), 0.0]
        con = C.outer_contour(V, F, C.view_frame(d, [0, 0, 1]), 0.5, CV.raster_pad(4.0, 10.0, 0.5))
        wc = CV.fit_wire_curve(con, allowance=3.0, kerf=2.0, min_radius=10.0)
        assert wc.ok, wc.reasons
        assert len(wc.pieces) == 1 and wc.pieces[0].closed
        r = np.linalg.norm(wc.pieces[0].polyline, axis=1)
        # wire axis on the circle of radius 40 + 3 + 1: the outline polygon is within 0.02 mm of radius 40
        assert abs(r.min() - 44.0) < 0.1 and abs(r.max() - 44.0) < 0.1
        assert wc.least_distance >= 3.0
        assert wc.min_radius >= 10.0
        assert not wc.bridged


def test_bridged_pocket_of_an_l_corner():
    """Seen along its axis, an L's inner corner is a sharp concave corner of the grown outline; the target region
    closes it with the radius Rt = TARGET_MARGIN x min_radius, which bridges an area Rt^2 (1 - pi/4). The arms are
    wider than 2 Rt, so the convex corners only round off."""
    L = [(0, 0), (150, 0), (150, 60), (60, 60), (60, 150), (0, 150)]
    V, F = prism(L, 0.0, 50.0)
    R = 16.0
    con = C.outer_contour(V, F, C.view_frame([0, 0, 1], [0, 1, 0]), 0.25, CV.raster_pad(3.0, R, 0.25))
    wc = CV.fit_wire_curve(con, allowance=3.0, kerf=0.0, min_radius=R)
    assert wc.ok, wc.reasons
    assert len(wc.bridged) == 1
    Rt = CV.TARGET_MARGIN * R
    exact = Rt * Rt * (1 - math.pi / 4)
    assert abs(wc.bridged[0]["area_mm2"] - exact) / exact < 0.15
    assert wc.bridged[0]["kind"] == "pocket narrower than the minimum radius"
    assert wc.min_radius >= R
    assert wc.least_distance >= 3.0


def test_raster_too_small_is_refused():
    V, F = uv_sphere(40.0, n=32)
    con = C.outer_contour(V, F, C.view_frame([1, 0, 0], [0, 0, 1]), 0.5, 5.0)
    with pytest.raises(ValueError):
        CV.fit_wire_curve(con, allowance=3.0, kerf=0.0, min_radius=10.0)


# ---------------------------------------------------------------- plan
def sphere_plan(**kw):
    V, F = uv_sphere(40.0, n=96)
    args = dict(allowance=3.0, kerf=2.0, min_radius=10.0, resolution=0.5, cell=2.0, turntable_axis=(0, 0, 1),
                zero_direction=(1, 0, 0), table_angles_deg=[0, 45, 90, 135], tilts_deg=[0.0], max_cuts=1,
                min_gain_mm3=0.0, patch_threshold_mm=20.0)
    args.update(kw)
    return P.plan(V, F, ([-70, -70, -70], [70, 70, 70]), **args)


def test_sphere_removed_volume_closed_form():
    rep = sphere_plan()
    c = rep["cuts"][0]
    L = 140.0
    rho = 40.0 + 3.0                               # kerf edge radius
    exact = L ** 3 - math.pi * rho ** 2 * L
    bound = 2 * math.pi * rho * L * (0.5 / 2 + 2.0 / 8)   # lateral area x (resolution / 2 + cell / 8)
    assert abs(c["removed_mm3"] - exact) <= bound
    assert abs(c["removed_mm3"] - exact) / exact < 0.005
    assert c["least_distance_mm"] >= 3.0
    assert c["thickness_after"]["min_mm"] >= 3.0 - 0.25
    json.dumps(P.strip_private(rep))


def box_case(angles, max_cuts, **kw):
    V, F = box((-40.0, -25.0, 0.0), (40.0, 25.0, 60.0))
    V = rotz(V, 30.0)
    args = dict(allowance=3.0, kerf=2.0, min_radius=1.0, resolution=0.5, cell=2.0, turntable_axis=(0, 0, 1),
                zero_direction=(1, 0, 0), table_angles_deg=angles, tilts_deg=[0.0], max_cuts=max_cuts,
                min_gain_mm3=0.0, patch_threshold_mm=10.0)
    args.update(kw)
    return P.plan(V, F, ([-80, -80, 0], [80, 80, 100]), **args)


def test_box_rotated_two_face_views_closed_form():
    """A box 80 x 50 x 60 turned 30 deg on the table; the wire views along its two face normals (table 30 and 120
    deg with the zero direction along +x, the views are along -30 and -120 deg, the same lines). No fixture: the
    closed curves pass under the box, outside the stock. Stone left after both: the intersection of two prisms whose
    kerf edges are the faces offset by the allowance, rounded over the top (radius = allowance)."""
    rep = box_case([-30.0, -120.0], 2)
    assert len(rep["cuts"]) == 2
    a, b, h, c = 80.0, 50.0, 60.0, 3.0
    z = np.linspace(0.0, h + c, 200001)

    def half(w):
        out = np.full(z.shape, w / 2 + c)
        top = z > h
        out[top] = w / 2 + np.sqrt(np.maximum(c * c - (z[top] - h) ** 2, 0))
        return out
    integrand = 4 * half(a) * half(b)
    exact = float(np.sum((integrand[1:] + integrand[:-1]) / 2 * np.diff(z))) - a * b * h
    got = rep["cuts"][1]["stone_left_mm3"]
    # error: the curve's kerf edge sits within 0.1 resolution of the allowance on the faces (fit tolerance), plus the
    # occupancy estimate; bound = surface of the stone left x (0.1 resolution + cell / 8)
    surf = 2 * (a + 2 * c + b + 2 * c) * (h + c) + (a + 2 * c) * (b + 2 * c)
    assert abs(got - exact) <= surf * (0.05 + 2.0 / 8), (got, exact)
    t = rep["cuts"][1]["thickness_after"]
    assert abs(t["p50_mm"] - 3.0) <= 0.25
    assert t["min_mm"] == 0.0                          # the base triangles lie on the stock bottom
    assert all(c["least_distance_mm"] >= 3.0 for c in rep["cuts"])


def test_box_first_pick_is_the_narrowest_view():
    rep = box_case([0.0, 30.0, 60.0, 90.0, 120.0, 150.0], 1)
    # the box's long side points at +30 deg; table 150 deg turns the wire onto that line (direction -150 deg), the
    # view that keeps the narrowest slab
    assert rep["cuts"][0]["table_angle_deg"] == 150.0


def test_l_prism_notch_is_reported():
    """An L-shaped prism standing on the table: no side view (perpendicular to the table axis) sees the notch, so
    the wire leaves it full; the notch faces come back as a concave patch."""
    L = [(0, 0), (60, 0), (60, 20), (20, 20), (20, 60), (0, 60)]
    V, F = prism([(x - 30.0, y - 30.0) for x, y in L], 0.0, 50.0)
    rep = P.plan(V, F, ([-50, -50, 0], [50, 50, 70]), allowance=3.0, kerf=2.0, min_radius=2.0, resolution=0.5,
                 cell=2.0, turntable_axis=(0, 0, 1), zero_direction=(1, 0, 0),
                 table_angles_deg=list(range(0, 180, 15)), tilts_deg=[0.0], max_cuts=12, min_gain_mm3=0.0,
                 patch_threshold_mm=8.0, fixtures=[TABLE], fixture_clearance=1.0)
    pats = rep["wire_cannot_help"]["patches"]
    assert pats and pats[0]["kind"] == "concave or unreachable"
    cx, cy, cz = pats[0]["centroid_mm"]
    assert cx > -10 + 1e-9 and cy > -10 + 1e-9            # on the notch side (inner faces at x = -10, y = -10)
    assert pats[0]["area_mm2"] > 1000.0
    # the inner corner keeps 40 / sqrt 2 + allowance = 31.3 mm to the hull cut; the coarse prism's notch triangles
    # have centroids at z = 16.7 and 33.3, where the stock bottom and the top cut (z = 53) are nearer
    assert pats[0]["thickness_max_mm"] > 15.0
    assert rep["thickness_final"]["p50_mm"] < 8.0


def test_torus_through_hole_is_reported():
    V, F = torus_y(40.0, 12.0, (0.0, 0.0, 52.0))
    rep = P.plan(V, F, ([-60, -20, 0], [60, 20, 110]), allowance=3.0, kerf=2.0, min_radius=4.0, resolution=0.5,
                 cell=2.0, turntable_axis=(0, 0, 1), zero_direction=(1, 0, 0),
                 table_angles_deg=[0.0, 30.0, 60.0, 90.0, 120.0, 150.0], tilts_deg=[0.0], max_cuts=4,
                 min_gain_mm3=0.0, patch_threshold_mm=8.0, fixtures=[TABLE], fixture_clearance=1.0)
    holes = rep["wire_cannot_help"]["holes_in_candidate_views"]
    assert any(abs(hh["table_angle_deg"] - 90.0) < 1e-9 for hh in holes)
    inner = 28.0 * math.cos(math.pi / 72)
    assert any(abs(hh["area_mm2"] - math.pi * inner ** 2) / (math.pi * inner ** 2) < 0.03 for hh in holes)
    kinds = [p["kind"] for p in rep["wire_cannot_help"]["patches"]]
    assert "through hole" in kinds
    assert rep["wire_cannot_help"]["through_hole_area_mm2"] > 1000.0


def test_cut_crossing_the_allowance_is_refused():
    circle = lambda r: [[0.0, r * math.cos(t), r * math.sin(t)] for t in np.linspace(0, 2 * np.pi, 720,
                                                                                         endpoint=False)]
    # seed loops are wire axes like view curves: axis at 42 mm keeps the kerf edge 1 mm from the sphere (refused);
    # at 44.5 mm it keeps 3.5 mm (accepted)
    seeds = [{"direction": [1, 0, 0], "loops_xyz": [circle(42.0)], "label": "too close"},
             {"direction": [1, 0, 0], "loops_xyz": [circle(44.5)], "label": "clear"}]
    rep = sphere_plan(seed_cuts=seeds, max_cuts=0)
    ref = [r for r in rep["refused"] if r["source"] == "seed"]
    assert len(ref) == 1 and ref[0]["label"] == "too close"
    assert "allowance" in ref[0]["reasons"][0] and ref[0]["least_distance_mm"] < 3.0
    assert [c["label"] for c in rep["cuts"]] == ["clear"]
    assert all(c["least_distance_mm"] >= 3.0 for c in rep["cuts"])


def test_curve_too_close_is_refused():
    """fit_wire_curve refuses when the caller's resolution cannot hold the clearance."""
    V, F = uv_sphere(40.0, n=32)
    con = C.outer_contour(V, F, C.view_frame([1, 0, 0], [0, 0, 1]), 2.0, 20.0)
    with pytest.raises(ValueError):
        CV.fit_wire_curve(con, allowance=1.0, kerf=0.0, min_radius=5.0)


def test_plan_is_deterministic():
    a = box_case([0.0, 45.0, 90.0], 2)
    b = box_case([0.0, 45.0, 90.0], 2)
    for r in (a, b):
        r.pop("timings")
    assert json.dumps(P.strip_private(a), sort_keys=True) == json.dumps(P.strip_private(b), sort_keys=True)


# ---------------------------------------------------------------- review fixes (2026-11-25)
def test_seed_far_loop_is_refused_by_every_check():
    """Reviewer's case: a loop of radius 8 mm placed 7 mm from a sphere. It encloses nothing, bends tighter than the
    minimum radius, and would cut the part: refused, and nothing enters the cuts."""
    V, F = uv_sphere(40.0, n=48)
    circ = [[0.0, 55.0 + 8 * math.cos(t), 8 * math.sin(t)] for t in np.linspace(0, 2 * np.pi, 360, endpoint=False)]
    rep = P.plan(V, F, ([-70, -70, -70], [70, 70, 70]), allowance=3.0, kerf=2.0, min_radius=10.0, resolution=0.5,
                 cell=2.0, turntable_axis=(0, 0, 1), zero_direction=(1, 0, 0), table_angles_deg=[0], tilts_deg=[0.0],
                 max_cuts=0, min_gain_mm3=0.0, patch_threshold_mm=20.0,
                 seed_cuts=[{"direction": [1, 0, 0], "loops_xyz": [circ], "label": "far loop"}])
    assert rep["cuts"] == []
    ref = [r for r in rep["refused"] if r.get("label") == "far loop"]
    assert len(ref) == 1
    text = " ".join(ref[0]["reasons"])
    assert "enclosure" in text and "curvature" in text
    assert rep["stone_left_mm3"] > 0


def test_seed_evaluate_only_flag_is_gone():
    V, F = uv_sphere(40.0, n=32)
    circ = [[0.0, 44.5 * math.cos(t), 44.5 * math.sin(t)] for t in np.linspace(0, 2 * np.pi, 360, endpoint=False)]
    with pytest.raises(ValueError):
        P.plan(V, F, ([-70, -70, -70], [70, 70, 70]), allowance=3.0, kerf=2.0, min_radius=10.0, resolution=0.5,
               cell=2.0, turntable_axis=(0, 0, 1), zero_direction=(1, 0, 0), table_angles_deg=[0], tilts_deg=[0.0],
               max_cuts=0, min_gain_mm3=0.0, patch_threshold_mm=20.0,
               seed_cuts=[{"direction": [1, 0, 0], "loops_xyz": [circ], "evaluate_only": True}])
    ev = P.evaluate_outlines(V, F, ([-70, -70, -70], [70, 70, 70]), [{"direction": [1, 0, 0], "loops_xyz": [circ]}],
                             cell=2.0, resolution=0.5)
    assert ev["evaluation_only"] and "cuts" not in ev


def test_curve_keeps_the_fixture_clearance():
    """Reviewer's case: a box on the table. The open curve ends before the table: every point of the wire axis stays
    at least fixture_clearance + kerf / 2 above the table top, by the exact distance and by its height."""
    V, F = box((-40.0, -25.0, 0.0), (40.0, 25.0, 60.0))
    fc, kerf = 2.0, 2.0
    con = C.outer_contour(V, F, C.view_frame([0, 1, 0], [0, 0, 1]), 0.5, CV.raster_pad(4.0, 1.0, 0.5),
                          fixtures=[TABLE], extent_points=np.array([[-80, -80, 0], [80, 80, 100]]))
    wc = CV.fit_wire_curve(con, allowance=3.0, kerf=kerf, min_radius=1.0, fixture_clearance=fc)
    assert wc.ok, wc.reasons
    assert wc.least_fixture_distance >= fc
    for pc in wc.pieces:
        assert not pc.closed
        assert pc.polyline[:, 1].min() >= fc + 0.5 * kerf - 1e-6
        assert (con.fixture_distance(pc.polyline) - 0.5 * kerf).min() >= fc
    with pytest.raises(ValueError):
        CV.fit_wire_curve(con, allowance=3.0, kerf=kerf, min_radius=1.0)       # fixture clearance is caller data


def test_fixture_raster_is_conservative():
    """A fixture thinner than a pixel still marks the pixels it touches."""
    V, F = uv_sphere(20.0, n=24)
    sheet = box((-50.0, -50.0, -30.1), (50.0, 50.0, -30.0))
    con = C.outer_contour(V, F, C.view_frame([0, 1, 0], [0, 0, 1]), 1.0, 20.0, fixtures=[sheet])
    rows = np.nonzero(con.fixture.any(axis=0))[0]
    assert len(rows) >= 1


def test_non_finite_input_is_refused():
    V, F = uv_sphere(40.0, n=32)
    V = V.copy()
    V[0] = [np.nan, np.nan, np.nan]
    with pytest.raises(P.WireRoughInputError):
        P.plan(V, F, ([-70, -70, -70], [70, 70, 70]), allowance=3.0, kerf=2.0, min_radius=10.0, resolution=0.5,
               cell=2.0, turntable_axis=(0, 0, 1), zero_direction=(1, 0, 0), table_angles_deg=[0], tilts_deg=[0.0],
               max_cuts=1, min_gain_mm3=0.0, patch_threshold_mm=20.0)
    V2, F2 = uv_sphere(40.0, n=32)
    with pytest.raises(P.WireRoughInputError):
        P.plan(V2, F2, ([-70, -70, -70], [70, 70, 70]), allowance=float("inf"), kerf=2.0, min_radius=10.0,
               resolution=0.5, cell=2.0, turntable_axis=(0, 0, 1), zero_direction=(1, 0, 0), table_angles_deg=[0],
               tilts_deg=[0.0], max_cuts=1, min_gain_mm3=0.0, patch_threshold_mm=20.0)


def test_view_curve_refused_by_the_certificate(monkeypatch):
    """The fit keeps a slack beyond the clearance that pays for the certificate's chord and sag terms. Without it
    (injected) and with a 6 mm check step, the curve sits on the clearance at its samples but the certified bound
    between them falls below the allowance: refused, in the curve module and in the plan."""
    monkeypatch.setattr(CV, "_slack", lambda h, step, clear, R: 0.0)
    V, F = uv_sphere(40.0, n=64)
    con = C.outer_contour(V, F, C.view_frame([1, 0, 0], [0, 0, 1]), 0.5, CV.raster_pad(4.0, 10.0, 0.5))
    wc = CV.fit_wire_curve(con, allowance=3.0, kerf=2.0, min_radius=10.0, check_step=6.0)
    assert wc.least_distance_sampled >= 3.0 - 1e-3
    assert not wc.ok and any(r.startswith("clearance") for r in wc.reasons)
    rep = sphere_plan(check_step=6.0)
    assert rep["cuts"] == [] and len(rep["refused"]) == 4
    assert all(any(r.startswith("clearance") for r in x["reasons"]) for x in rep["refused"])


def test_view_curve_refused_by_the_after_cut_check(monkeypatch):
    """The 3D stone check runs on the kept field independently of the 2D certificate: a field that loses 5 mm of
    stone (injected) makes every cut fail it, and no cut enters the plan."""
    orig = P._field_from_kept

    def thinner(con, kept, segs, dmax, shift, band=0.0):
        f = orig(con, kept, segs, dmax, shift, band=band)
        return f + 5.0 if band > 0 else f                  # only the full field used by the stone check
    monkeypatch.setattr(P, "_field_from_kept", thinner)
    rep = sphere_plan()
    assert rep["cuts"] == []
    assert any(any("stone check" in r for r in x["reasons"]) for x in rep["refused"])


def test_one_shared_2d_hull():
    from lithocam.wirerough import _grid as GG
    H = GG.hull2d(np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]], float))
    assert len(H) == 4 and G.polygon_area(H) == pytest.approx(1.0)
    import lithocam.wirerough.plan as PP
    assert not hasattr(PP, "_hull2")


# ---------------------------------------------------------------- second review (2026-11-25)
def _seed_plan(seeds, V=None, F=None, **kw):
    if V is None:
        V, F = uv_sphere(40.0, n=24)
    a = dict(allowance=3.0, kerf=2.0, min_radius=10.0, resolution=1.0, cell=4.0, turntable_axis=(0, 0, 1),
             zero_direction=(1, 0, 0), table_angles_deg=[0], tilts_deg=[0.0], max_cuts=0, min_gain_mm3=0.0,
             patch_threshold_mm=20.0)
    a.update(kw)
    return P.plan(V, F, ([-70, -70, -70], [70, 70, 70]), seed_cuts=seeds, **a)


def test_seed_through_a_fixture_outside_the_raster_is_refused():
    """N1: a fixture beyond the view raster is measured against its geometry, not read as infinitely far."""
    circ = [[0.0, 150 + 200 * math.cos(t), 200 * math.sin(t)] for t in np.linspace(0, 2 * np.pi, 4000, endpoint=False)]
    fix = box((-10.0, 345.0, -5.0), (10.0, 355.0, 5.0))
    rep = _seed_plan([{"direction": [1, 0, 0], "loops_xyz": [circ], "label": "through far fixture"}],
                     fixtures=[fix], fixture_clearance=5.0)
    assert rep["cuts"] == []
    assert any(r.startswith("fixture") for r in rep["refused"][0]["reasons"])
    con = C.outer_contour(*uv_sphere(40.0, n=24), C.view_frame([1, 0, 0], [0, 0, 1]), 1.0, 10.0, fixtures=[fix])
    assert not con.fixture.any() and con.has_fixtures
    assert con.fixture_distance(np.array([[350.0, 0.0], [370.0, 0.0]])) == pytest.approx([0.0, 15.0])


def test_seed_square_corners_do_not_depend_on_sampling():
    """N2: the seed is the closed cubic B-spline of its control points; whatever the sampling of a square (1, 2 or
    100 points per side), an accepted seed bends no tighter than min_radius on a dense independent sample, and the
    100-point square (sharp corners) is refused for its curvature."""
    def square(hw, per_side):
        C4 = [(-hw, -hw), (hw, -hw), (hw, hw), (-hw, hw)]
        pts = []
        for k in range(4):
            (y0, z0), (y1, z1) = C4[k], C4[(k + 1) % 4]
            for tt in np.linspace(0, 1, per_side, endpoint=False):
                pts.append([0.0, y0 + tt * (y1 - y0), z0 + tt * (z1 - z0)])
        return pts
    from lithocam.wirerough.bspline import BSpline2, closed_knots
    for n in (1, 2, 100):
        rep = _seed_plan([{"direction": [1, 0, 0], "loops_xyz": [square(60.0, n)], "label": str(n)}])
        if rep["cuts"]:
            assert rep["cuts"][0]["seed_bsplines"]            # what is cut is the spline, reported as such
            Pc = np.array(square(60.0, n))[:, 1:]
            sp = BSpline2(3, closed_knots(len(Pc)), np.vstack([Pc, Pc[:3]]), True)
            k = sp.curvature(np.linspace(*sp.domain, 200001))
            assert 1.0 / np.abs(k).max() >= 10.0
        else:
            assert rep["refused"]
        if n == 100:
            assert rep["cuts"] == [] and any(r.startswith("curvature") for r in rep["refused"][0]["reasons"])


def test_every_listed_input_error_is_typed():
    """N3: each of these raises WireRoughInputError, never an untyped error."""
    circ = [[0.0, 44.5 * math.cos(t), 44.5 * math.sin(t)] for t in np.linspace(0, 2 * np.pi, 720, endpoint=False)]
    cases = [dict(check_step=0.0, max_cuts=1), dict(check_step=float("nan"), max_cuts=1),
             dict(seeds=[{"direction": [1, 0, 0], "loops_xyz": [circ], "up": [np.nan, 0, 1]}]),
             dict(fixtures=[(TABLE[0], TABLE[1] + 1000)], fixture_clearance=5.0, max_cuts=1),
             dict(max_cuts=float("inf")), dict(seeds=[{"direction": [1, 0, 0]}]),
             dict(seeds=[{"direction": [1, 0, 0], "loops_xyz": [circ[:2]]}])]
    for kw in cases:
        seeds = kw.pop("seeds", [])
        with pytest.raises(P.WireRoughInputError):
            _seed_plan(seeds, **kw)


def test_radius_check_matches_the_fit_loop():
    """N5: the loop and the final check use the same radius samples (radius_params), and the loop accepts only at
    1.01 x min_radius there; so a curve the loop accepted is never refused for its radius. On a plain box at
    min_radius 5 every view either converges and passes, or is refused with the loop's own non-convergence reason
    (sub-pixel convex rounding at resolution 1), never for its radius alone."""
    V, F = box((-40.0, -25.0, 0.0), (40.0, 25.0, 60.0))
    V = rotz(V, 30.0)
    from lithocam.wirerough import views as VW
    cor = np.array([[x, y, z] for x in (-80, 80) for y in (-80, 80) for z in (0, 100)])
    views, _ = VW.candidate_views((0, 0, 1), (1, 0, 0), [0, 30, 60, 90, 120, 150], [0.0])
    for v in views:
        con = C.outer_contour(V, F, v.frame, 1.0, CV.raster_pad(4.0, 5.0, 1.0), extent_points=cor, fixtures=[TABLE])
        wc = CV.fit_wire_curve(con, 3.0, 2.0, 5.0, fixture_clearance=5.0)
        if any(r.startswith("curvature") for r in wc.reasons):
            assert any(r.startswith("fit did not converge") for r in wc.reasons), wc.reasons
        else:
            for pc in wc.pieces:
                k = pc.spline.curvature(CV.radius_params(pc.spline, len(pc.polyline)))
                assert 1.0 / np.abs(k).max() >= 5.0


def test_candidate_views_has_no_tilt_default():
    import inspect
    from lithocam.wirerough import views as VW
    assert inspect.signature(VW.candidate_views).parameters["tilts_deg"].default is inspect.Parameter.empty


def test_seed_with_a_cusp_is_refused():
    """R-A: control point P[k+2] = P[k] puts a cusp in the seed spline (speed 0, radius 0). A sampled curvature
    that reads 0 at zero speed missed it; the speed check on the derivative control points refuses it whatever the
    sampling, and curvature() reads infinite there."""
    circ = [[0.0, 44.5 * math.cos(t), 44.5 * math.sin(t)] for t in np.linspace(0, 2 * np.pi, 720, endpoint=False)]
    circ[12] = list(circ[10])
    rep = _seed_plan([{"direction": [1, 0, 0], "loops_xyz": [circ], "label": "cusp"}], min_radius=3.0)
    assert rep["cuts"] == []
    assert any(r.startswith("cusp") for r in rep["refused"][0]["reasons"])
    from lithocam.wirerough.bspline import BSpline2, closed_knots
    Pc = np.array(circ)[:, 1:]
    sp = BSpline2(3, closed_knots(len(Pc)), np.vstack([Pc, Pc[:3]]), True)
    assert sp.speed_may_vanish()
    ok = [[0.0, 44.5 * math.cos(t), 44.5 * math.sin(t)] for t in np.linspace(0, 2 * np.pi, 720, endpoint=False)]
    Po = np.array(ok)[:, 1:]
    assert not BSpline2(3, closed_knots(len(Po)), np.vstack([Po, Po[:3]]), True).speed_may_vanish()
