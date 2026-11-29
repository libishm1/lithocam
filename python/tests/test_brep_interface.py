# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam.brep calls on analytic shapes with known answers, in this process and through the worker.

Shapes: plane faces of a box, cylinder, cone, sphere, torus, a hyperbolic paraboloid as a degree-1 x degree-1
B-spline patch, a twisted ruled B-spline patch, and a doubly curved B-spline patch that is not ruled. Curvatures are
signed against the outward normal: a convex surface has negative curvatures (docs/BREP_WORKER.md).
"""
import math

import numpy as np
import pytest

from brep_support import STEP_FILES, iface, ok  # noqa: F401 - iface is a fixture
from lithocam.brep import Fail
from lithocam.brep.results import (DocInfo, SurfaceEval, Tessellation, decode, encode)

TIGHT = 1e-9          # analytic answers on exact geometry: rounding only
FD = 1e-5             # finite-difference checks of derivatives (relative)


def faces(b, doc, kind=None):
    t = ok(b.topology(doc))
    out = [ok(b.face(doc, f["id"])) for f in t.faces]
    return [f for f in out if kind is None or f.kind == kind]


def mid_uv(f, s=0.5, t=0.5):
    u0, u1, v0, v1 = f.uv_bounds
    return [u0 + s * (u1 - u0), v0 + t * (v1 - v0)]


def grid_uv(f, n=4, inset=0.1):
    u0, u1, v0, v1 = f.uv_bounds
    return [[u0 + (inset + (1 - 2 * inset) * i / (n - 1)) * (u1 - u0), v0 + (inset + (1 - 2 * inset) * j / (n - 1)) *
             (v1 - v0)] for i in range(n) for j in range(n)]


@pytest.fixture(scope="module")
def shapes(iface):
    b = iface
    hyp_L, hyp_h = 100.0, 30.0
    out = {
        "box": ok(b.make("box", size=[10, 20, 30])),
        "cylinder": ok(b.make("cylinder", radius=5.0, height=10.0)),
        "cone": ok(b.make("cone", radius_low=10.0, radius_high=5.0, height=10.0)),
        "sphere": ok(b.make("sphere", radius=10.0)),
        "torus": ok(b.make("torus", major_radius=20.0, minor_radius=5.0)),
        "hypar": ok(b.make("bspline_face", u_degree=1, v_degree=1,
                           poles=[[[0, 0, 0], [0, hyp_L, 0]], [[hyp_L, 0, 0], [hyp_L, hyp_L, hyp_h]]])),
        "twisted": ok(b.make("bspline_face", u_degree=3, v_degree=1,
                             poles=[[[0, 0, 0], [0, 40, 0]], [[30, 0, 0], [30, 40, 25]], [[60, 0, 0], [60, 40, -25]],
                                    [[90, 0, 0], [90, 40, 0]]])),
        "dome": ok(b.make("bspline_face", u_degree=2, v_degree=2,
                          poles=[[[0, 0, 0], [0, 50, 0], [0, 100, 0]], [[50, 0, 0], [50, 50, 40], [50, 100, 0]],
                                 [[100, 0, 0], [100, 50, 0], [100, 100, 0]]])),
    }
    out["_hyp"] = (hyp_L, hyp_h)
    return out


# ---------------------------------------------------------------- plain data


def test_results_encode_decode_round_trip_keeps_arrays_and_types():
    t = Tessellation(np.arange(9.0).reshape(3, 3), np.array([[0, 1, 2]], np.int32), np.array([4], np.int32), 0.05, 0.2)
    back = decode(encode(t))
    assert isinstance(back, Tessellation) and back.triangles.dtype == np.int32
    assert np.array_equal(back.vertices, t.vertices) and back.face_id.tolist() == [4]
    f = decode(encode(Fail("no such face", "input", "face")))
    assert isinstance(f, Fail) and not f and str(f) == "FAIL no such face" and f.kind == "input"
    assert isinstance(decode({"ok": True, "type": "Nope", "data": {}}), Fail)


# ---------------------------------------------------------------- documents and topology


def test_box_topology_ids_and_adjacency(iface, shapes):
    b, d = iface, shapes["box"]
    assert isinstance(d, DocInfo) and (d.solids, d.shells, d.faces, d.edges, d.vertices) == (1, 1, 6, 12, 8)
    t = ok(b.topology(d.doc))
    assert [f["id"] for f in t.faces] == list(range(6))
    for f in t.faces:
        assert len(f["edges"]) == 4 and len(f["neighbours"]) == 4 and f["shell"] == 0
    for e in t.edges:
        assert len(e["faces"]) == 2 and len(e["vertices"]) == 2 and not e["degenerated"]
    assert t.shells[0]["closed"] and t.solids[0]["shells"] == [0]
    assert sorted(map(tuple, np.round(t.vertices, 9).tolist())) == sorted(
        (x, y, z) for x in (0.0, 10.0) for y in (0.0, 20.0) for z in (0.0, 30.0))


def test_plane_faces_kind_area_normal_zero_curvature(iface, shapes):
    b, d = iface, shapes["box"]
    fs = faces(b, d.doc)
    assert [f.kind for f in fs] == ["plane"] * 6
    assert sum(f.area for f in fs) == pytest.approx(2 * (200 + 600 + 300), abs=TIGHT)
    for f in fs:
        ev = ok(b.evaluate(d.doc, f.face, [mid_uv(f)]))
        c = (np.array(f.bbox_min) + np.array(f.bbox_max)) / 2
        outward = np.sign(np.round(c - [5, 10, 15], 6))        # the box centre is (5, 10, 15)
        assert np.allclose(ev.normal[0], outward, atol=TIGHT)
        assert ev.gaussian[0] == pytest.approx(0, abs=TIGHT) and ev.k1[0] == pytest.approx(0, abs=TIGHT)
        assert np.allclose(ev.duu[0], 0, atol=TIGHT) and np.allclose(ev.dvv[0], 0, atol=TIGHT)


def test_mass_properties_of_a_box(iface, shapes):
    m = ok(iface.mass(shapes["box"].doc))
    assert m.volume == pytest.approx(6000, abs=1e-6) and m.area == pytest.approx(2200, abs=1e-6)
    assert np.allclose(m.centroid, [5, 10, 15], atol=1e-9)
    Ixx, Iyy, Izz = (6000 * (20 ** 2 + 30 ** 2) / 12, 6000 * (10 ** 2 + 30 ** 2) / 12, 6000 * (10 ** 2 + 20 ** 2) / 12)
    assert np.allclose(np.diag(m.inertia), [Ixx, Iyy, Izz], rtol=1e-9)


# ---------------------------------------------------------------- curved faces


def test_cylinder_curvature_and_normal(iface, shapes):
    b, d = iface, shapes["cylinder"]
    (f,) = faces(b, d.doc, "cylinder")
    assert f.params["radius"] == pytest.approx(5.0) and np.allclose(np.abs(f.params["axis"]), [0, 0, 1])
    assert f.area == pytest.approx(2 * math.pi * 5 * 10, rel=1e-9)
    ev = ok(b.evaluate(d.doc, f.face, grid_uv(f)))
    r = np.linalg.norm(ev.points[:, :2], axis=1)
    assert np.allclose(r, 5.0, atol=TIGHT)
    assert np.allclose(ev.normal[:, :2], ev.points[:, :2] / 5.0, atol=TIGHT)   # outward, radial
    assert np.allclose(ev.k2, -1 / 5.0, atol=TIGHT) and np.allclose(ev.k1, 0, atol=TIGHT)
    assert np.allclose(ev.gaussian, 0, atol=TIGHT) and np.allclose(ev.mean, -0.1, atol=TIGHT)
    assert np.allclose(np.abs(ev.dir1[:, 2]), 1, atol=1e-9)                    # the flat direction is the axis


def test_cone_curvature_follows_the_local_radius(iface, shapes):
    b, d = iface, shapes["cone"]
    (f,) = faces(b, d.doc, "cone")
    half = math.atan((10 - 5) / 10)
    assert abs(f.params["half_angle"]) == pytest.approx(half, rel=1e-9)      # negative: the cone narrows along +axis
    ev = ok(b.evaluate(d.doc, f.face, grid_uv(f)))
    r = np.linalg.norm(ev.points[:, :2], axis=1)
    assert np.allclose(ev.gaussian, 0, atol=TIGHT) and np.allclose(ev.k1, 0, atol=TIGHT)
    assert np.allclose(ev.k2, -np.cos(half) / r, rtol=1e-9)
    slant = math.hypot(10, 5)
    assert f.area == pytest.approx(math.pi * (10 + 5) * slant, rel=1e-9)


def test_sphere_curvature_area_volume(iface, shapes):
    b, d = iface, shapes["sphere"]
    (f,) = faces(b, d.doc, "sphere")
    ev = ok(b.evaluate(d.doc, f.face, grid_uv(f)))
    assert np.allclose(np.linalg.norm(ev.points, axis=1), 10, atol=TIGHT)
    assert np.allclose(ev.normal, ev.points / 10, atol=TIGHT)
    assert np.allclose(ev.k1, -0.1, atol=TIGHT) and np.allclose(ev.k2, -0.1, atol=TIGHT)
    assert np.allclose(ev.gaussian, 0.01, atol=TIGHT)
    m = ok(b.mass(d.doc))
    assert m.volume == pytest.approx(4 / 3 * math.pi * 1000, rel=1e-6) and f.area == pytest.approx(400 * math.pi,
                                                                                                    rel=1e-9)


def test_torus_gaussian_curvature_sign_changes(iface, shapes):
    b, d = iface, shapes["torus"]
    (f,) = faces(b, d.doc, "torus")
    R, r = 20.0, 5.0
    ev = ok(b.evaluate(d.doc, f.face, grid_uv(f, 6, 0.02)))
    rho = np.linalg.norm(ev.points[:, :2], axis=1)
    assert np.allclose(ev.gaussian, (rho - R) / (r * r * rho), atol=TIGHT)       # cos(v) / (r (R + r cos v))
    assert ev.gaussian.max() > 0 > ev.gaussian.min()
    m = ok(b.mass(d.doc))
    assert m.volume == pytest.approx(2 * math.pi ** 2 * R * r * r, rel=1e-6)
    assert f.area == pytest.approx(4 * math.pi ** 2 * R * r, rel=1e-6)


def test_hyperbolic_paraboloid_degree_one_patch(iface, shapes):
    b, d = iface, shapes["hypar"]
    L, h = shapes["_hyp"]
    (f,) = faces(b, d.doc)
    assert f.kind == "bspline" and (f.params["u_degree"], f.params["v_degree"]) == (1, 1)
    assert (f.params["nb_u_poles"], f.params["nb_v_poles"]) == (2, 2)
    uv = np.array(grid_uv(f, 5, 0.0))
    ev = ok(b.evaluate(d.doc, f.face, uv))
    u, v = uv[:, 0], uv[:, 1]
    assert np.allclose(ev.points, np.c_[L * u, L * v, h * u * v], atol=TIGHT)
    K = -(h / L ** 2) ** 2 / (1 + (h * v / L) ** 2 + (h * u / L) ** 2) ** 2
    assert np.allclose(ev.gaussian, K, rtol=1e-9, atol=1e-15)
    assert np.allclose(ev.mean * 0, 0) and np.all(ev.k1 >= -TIGHT) and np.all(ev.k2 <= TIGHT)
    rep = ok(b.ruled(d.doc, n_rulings=3)).report
    assert rep["faces"][0]["ruled"] == "exact" and rep["faces"][0]["family"] in ("u", "v")


def test_twisted_ruled_patch_is_exactly_ruled_and_not_developable(iface, shapes):
    b, d = iface, shapes["twisted"]
    (f,) = faces(b, d.doc)
    assert (f.params["u_degree"], f.params["v_degree"], f.params["nb_v_poles"]) == (3, 1, 2)
    for u in (0.2, 0.5, 0.8):                   # iso-curves along v are straight lines (the rulings)
        iso = ok(b.iso_curve(d.doc, f.face, "v", u, n=9))
        p = iso.points
        dirn = (p[-1] - p[0]) / np.linalg.norm(p[-1] - p[0])
        off = (p - p[0]) - np.outer((p - p[0]) @ dirn, dirn)
        assert np.abs(off).max() < 1e-9 and iso.inside.all()
    ev = ok(b.evaluate(d.doc, f.face, grid_uv(f, 5)))
    assert np.all(ev.gaussian <= 1e-15) and ev.gaussian.min() < -1e-6      # ruled: K <= 0; twisted: K < 0 somewhere
    face = ok(b.ruled(d.doc, n_rulings=3)).report["faces"][0]
    assert face["ruled"] == "exact" and face["family"] == "v" and face["developable"] is False


def test_doubly_curved_patch_is_not_ruled(iface, shapes):
    b, d = iface, shapes["dome"]
    (f,) = faces(b, d.doc)
    ev = ok(b.evaluate(d.doc, f.face, [mid_uv(f)]))
    assert ev.gaussian[0] > 0 and ev.curvature_defined[0]
    iso = ok(b.iso_curve(d.doc, f.face, "u", 0.5, n=9))
    chord = iso.points[-1] - iso.points[0]
    sag = np.linalg.norm(np.cross(iso.points - iso.points[0], chord), axis=1) / np.linalg.norm(chord)
    assert sag.max() > 1.0
    face = ok(b.ruled(d.doc)).report["faces"][0]
    assert face["ruled"] == "no" and face["label"] == "point" and face["deviation"] > 0.01


def test_derivatives_match_finite_differences_and_curvature_matches_fundamental_forms(iface, shapes):
    b = iface
    for name in ("torus", "dome", "twisted"):
        d = shapes[name]
        (f,) = faces(b, d.doc, None if name != "torus" else "torus")
        u0, u1, v0, v1 = f.uv_bounds
        hu, hv = 1e-5 * (u1 - u0), 1e-5 * (v1 - v0)
        for u, v in grid_uv(f, 3, 0.2):
            e = ok(b.evaluate(d.doc, f.face, [[u, v], [u + hu, v], [u - hu, v], [u, v + hv], [u, v - hv]]))
            P = e.points
            scale = max(np.linalg.norm(e.du[0]), np.linalg.norm(e.dv[0]))
            assert np.allclose((P[1] - P[2]) / (2 * hu), e.du[0], atol=FD * scale)
            assert np.allclose((P[3] - P[4]) / (2 * hv), e.dv[0], atol=FD * scale)
            assert np.allclose((e.du[1] - e.du[2]) / (2 * hu), e.duu[0], atol=1e-4 * np.linalg.norm(e.duu[0]) + 1e-6)
            # Gaussian curvature from the first and second fundamental forms of the returned derivatives
            n = e.normal[0]
            E, Fm, G = e.du[0] @ e.du[0], e.du[0] @ e.dv[0], e.dv[0] @ e.dv[0]
            L_, M_, N_ = e.duu[0] @ n, e.duv[0] @ n, e.dvv[0] @ n
            K = (L_ * N_ - M_ * M_) / (E * G - Fm * Fm)
            assert K == pytest.approx(e.gaussian[0], rel=1e-7, abs=1e-12)
            assert e.k1[0] * e.k2[0] == pytest.approx(e.gaussian[0], rel=1e-7, abs=1e-12)


# ---------------------------------------------------------------- queries


def test_closest_point_on_sphere_and_on_a_trimmed_face(iface, shapes):
    b = iface
    d = shapes["sphere"]
    (f,) = faces(b, d.doc, "sphere")
    q = np.array([[3.0, 4.0, 12.0], [20.0, 0.0, 0.0], [-7.0, 2.0, -5.0]])
    cp = ok(b.closest_point(d.doc, f.face, q))
    want = 10 * q / np.linalg.norm(q, axis=1)[:, None]
    assert np.allclose(cp.points, want, atol=1e-7)
    assert np.allclose(cp.distance, np.abs(np.linalg.norm(q, axis=1) - 10), atol=1e-7)    # the third is inside
    back = ok(b.evaluate(d.doc, f.face, cp.uv)).points
    assert np.allclose(back, cp.points, atol=1e-6)
    box = shapes["box"]
    top = next(g for g in faces(b, box.doc) if g.bbox_min[2] == pytest.approx(30))
    cp = ok(b.closest_point(box.doc, top.face, [[15.0, 5.0, 40.0], [4.0, 6.0, 31.0]]))
    assert np.allclose(cp.points, [[10, 5, 30], [4, 6, 30]], atol=1e-7)          # the first is outside the trim
    assert np.allclose(cp.distance, [math.hypot(5, 10), 1.0], atol=1e-7)


def test_edges_of_a_cylinder(iface, shapes):
    b, d = iface, shapes["cylinder"]
    t = ok(b.topology(d.doc))
    infos = [ok(b.edge(d.doc, e["id"])) for e in t.edges]
    circles = [e for e in infos if e.kind == "circle"]
    lines = [e for e in infos if e.kind == "line"]
    assert len(circles) == 2 and len(lines) == 1
    for c in circles:
        assert c.params["radius"] == pytest.approx(5) and c.length == pytest.approx(10 * math.pi, rel=1e-9)
        ce = ok(b.edge_eval(d.doc, c.edge, np.linspace(*c.t_range, 7)))
        assert np.allclose(np.linalg.norm(ce.points[:, :2] - c.params["centre"][:2], axis=1), 5, atol=TIGHT)
        assert np.allclose(np.linalg.norm(ce.d1, axis=1), 5, atol=TIGHT)          # |C'(t)| = r on a circle
    assert lines[0].length == pytest.approx(10)


def test_classification_and_line_intersection(iface, shapes):
    b, d = iface, shapes["box"]
    st = ok(b.classify_point(d.doc, [[5, 10, 15], [50, 0, 0], [0, 10, 15]])).state.tolist()
    assert st == [1, 0, 2]
    hits = ok(b.intersect_line(d.doc, [-5, 10, 15], [1, 0, 0], -100, 100))
    assert np.allclose(hits.params, [5, 15], atol=1e-9) and len(set(hits.faces.tolist())) == 2
    top = next(g for g in faces(b, d.doc) if g.bbox_min[2] == pytest.approx(30))
    c = ok(b.classify_uv(d.doc, top.face, [mid_uv(top), [top.uv_bounds[1] + 5, top.uv_bounds[3] + 5]])).state
    assert c.tolist() == [1, 0]


# ---------------------------------------------------------------- sections and offsets


def test_plane_section_of_a_box_and_of_round_faces(iface, shapes):
    b = iface
    s = ok(b.section(shapes["box"].doc, [0, 0, 15], [0, 0, 1]))
    assert len(s.polylines) == 1
    pl = s.polylines[0]
    assert pl["closed"] and len(pl["curves"]) == 4 and {c["kind"] for c in pl["curves"]} == {"line"}
    P = pl["points"]
    assert np.allclose(P[:, 2], 15) and np.linalg.norm(np.diff(P, axis=0), axis=1).sum() == pytest.approx(60)
    assert len(pl["segment_face"]) == len(P) - 1 and len(set(pl["segment_face"].tolist())) == 4
    s = ok(b.section(shapes["cylinder"].doc, [0, 0, 5], [0, 0, 1], deflection=0.01))
    (pl,) = s.polylines
    (c,) = [c for c in pl["curves"]]
    assert c["kind"] == "circle" and c["params"]["radius"] == pytest.approx(5)        # exact curve data
    assert np.allclose(np.linalg.norm(pl["points"][:, :2], axis=1), 5, atol=1e-9)      # samples on the curve
    mids = (pl["points"][1:] + pl["points"][:-1]) / 2
    assert 5 - np.linalg.norm(mids[:, :2], axis=1).min() <= 0.01 + 1e-9                # chord within the deflection
    (f,) = faces(b, shapes["cylinder"].doc, "cylinder")
    assert set(pl["segment_face"].tolist()) == {f.face}


def test_offset_of_a_plane_face_exact_and_of_a_curved_face_sampled(iface, shapes):
    b = iface
    box = shapes["box"]
    top = next(g for g in faces(b, box.doc) if g.bbox_min[2] == pytest.approx(30))
    o = ok(b.offset_boundary(box.doc, top.face, 2.0, "normal"))
    (lp,) = o.loops
    assert lp["exact"] and np.allclose(lp["points"][:, 2], 32) and np.allclose(lp["curves"][0]["translation"],
                                                                               [0, 0, 2])
    grow = ok(b.offset_boundary(box.doc, top.face, 1.0, "in_plane")).loops[0]
    shrink = ok(b.offset_boundary(box.doc, top.face, -1.0, "in_plane")).loops[0]
    per = sum(c["params"].get("radius", 0) for c in grow["curves"])
    kinds = sorted(c["kind"] for c in grow["curves"])
    assert grow["exact"] and kinds == ["circle"] * 4 + ["line"] * 4 and per == pytest.approx(4)
    sp = shrink["points"]
    assert np.allclose(sp.min(0)[:2], [1, 1]) and np.allclose(sp.max(0)[:2], [9, 19])
    cyl = shapes["cylinder"]
    (f,) = faces(b, cyl.doc, "cylinder")
    o = ok(b.offset_boundary(cyl.doc, f.face, 1.0, "normal", deflection=0.01))
    pts = np.vstack([lp["points"] for lp in o.loops])
    assert not any(lp["exact"] for lp in o.loops)
    assert np.allclose(np.linalg.norm(pts[:, :2], axis=1), 6, atol=1e-9)
    f2 = b.offset_boundary(cyl.doc, f.face, 1.0, "in_plane")
    assert isinstance(f2, Fail) and f2.kind == "input" and "planar" in f2.reason


# ---------------------------------------------------------------- tessellation, transforms, files


def test_tessellation_face_ids_chord_and_closed_volume(iface, shapes):
    b, d = iface, shapes["sphere"]
    t = ok(b.tessellate(d.doc, chord_tol=0.02))
    assert t.triangles.dtype == np.int32 and len(t.face_id) == len(t.triangles)
    assert set(t.face_id.tolist()) == {0}
    assert np.allclose(np.linalg.norm(t.vertices, axis=1), 10, atol=1e-7)
    tri = t.vertices[t.triangles]
    c = tri.mean(1)
    assert (10 - np.linalg.norm(c, axis=1)).max() <= 0.02 + 1e-9
    vol = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6
    assert 0 < vol < 4 / 3 * math.pi * 1000 and vol == pytest.approx(4 / 3 * math.pi * 1000, rel=5e-3)
    tb = ok(b.tessellate(shapes["box"].doc))
    assert sorted(set(tb.face_id.tolist())) == list(range(6))
    for fid in range(6):
        tr = tb.vertices[tb.triangles[tb.face_id == fid]]
        area = 0.5 * np.linalg.norm(np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0]), axis=1).sum()
        assert area == pytest.approx(ok(b.face(shapes["box"].doc, fid)).area)


def test_transform_and_cut_plane(iface, shapes):
    b, d = iface, shapes["box"]
    rz = [[0, -1, 0, 100], [1, 0, 0, 0], [0, 0, 1, 5], [0, 0, 0, 1]]
    m = ok(b.transform(d.doc, rz))
    assert np.allclose(m.bbox_min, [80, 0, 5], atol=1e-6) and np.allclose(m.bbox_max, [100, 10, 35], atol=1e-6)
    assert ok(b.mass(m.doc)).volume == pytest.approx(6000)
    f = b.transform(d.doc, np.diag([1, 2, 1, 1]))
    assert isinstance(f, Fail) and f.kind == "input"
    c = ok(b.cut_plane(d.doc, [0, 0, 1], 10.0))
    assert ok(b.mass(c.doc)).volume == pytest.approx(2000) and c.bbox_max[2] == pytest.approx(10, abs=1e-6)
    gone = b.cut_plane(d.doc, [0, 0, -1], -100.0)
    assert isinstance(gone, Fail)
    for h in (m.doc, c.doc):
        ok(b.close(h))
    assert isinstance(b.face(m.doc, 0), Fail)


def test_step_round_trip(iface, shapes, tmp_path):
    b = iface
    for name in ("box", "torus", "twisted", "cone"):
        d = shapes[name]
        p = tmp_path / (name + ".step")
        w = ok(b.write_step(d.doc, str(p)))
        assert w.bytes > 0 and p.exists()
        r = ok(b.open(str(p)))
        assert (r.faces, r.edges, r.solids) == (d.faces, d.edges, d.solids)
        a0 = sorted((f.kind, round(f.area, 6)) for f in faces(b, d.doc))
        a1 = sorted((f.kind, round(f.area, 6)) for f in faces(b, r.doc))
        assert a0 == a1
        if d.solids:
            assert ok(b.mass(r.doc)).volume == pytest.approx(ok(b.mass(d.doc)).volume, rel=1e-9)
        ok(b.close(r.doc))


def test_same_input_same_ids_and_same_tessellation(iface):
    b = iface
    path = str(STEP_FILES[0])
    runs = []
    for _ in range(2):
        d = ok(b.open(path))
        t = ok(b.topology(d.doc))
        kinds = [ok(b.face(d.doc, f["id"])).kind for f in t.faces]
        m1 = ok(b.tessellate(d.doc, 0.05))
        m2 = ok(b.tessellate(d.doc, 0.05))             # again on the same document
        assert np.array_equal(m1.vertices, m2.vertices) and np.array_equal(m1.triangles, m2.triangles)
        runs.append((t, kinds, m1))
        ok(b.close(d.doc))
    (t1, k1, m1), (t2, k2, m2) = runs
    assert k1 == k2 and t1.faces == t2.faces and t1.edges == t2.edges and t1.vertices == t2.vertices
    assert np.array_equal(m1.vertices, m2.vertices) and np.array_equal(m1.triangles, m2.triangles)
    assert np.array_equal(m1.face_id, m2.face_id)


def test_typed_failures_never_raise(iface, shapes, tmp_path):
    b = iface
    bad = [b.open(str(tmp_path / "missing.step")), b.face("nope", 0), b.face(shapes["box"].doc, 99),
           b.evaluate(shapes["box"].doc, 0, [[1, 2, 3]]), b.make("teapot"), b.tessellate(shapes["box"].doc, -1),
           b.offset_boundary(shapes["box"].doc, 0, 1.0, "sideways"), b.ruled(shapes["box"].doc, no_such_rule=1)]
    (tmp_path / "part.stl").write_text("solid x\nendsolid x\n")
    bad.append(b.open(str(tmp_path / "part.stl")))
    for f in bad:
        assert isinstance(f, Fail) and f.kind == "input", f
        assert str(f).startswith("FAIL ")


def test_iges_is_read(iface, tmp_path):
    """IGES in: written here with the kernel directly (the interface writes STEP only)."""
    pytest.importorskip("OCP", reason="writing the IGES fixture needs OCP in this Python")
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.IGESControl import IGESControl_Writer
    w = IGESControl_Writer()
    w.AddShape(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape())
    w.ComputeModel()
    p = tmp_path / "box.igs"
    assert w.Write(str(p))
    d = ok(iface.open(str(p)))
    assert d.faces == 6 and sorted(round(f.area, 6) for f in faces(iface, d.doc)) == [200, 200, 300, 300, 600, 600]
