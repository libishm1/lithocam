# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Automatic edge detection (lithocam.edgedetect) on shapes with known edges: a box (12 arrises), a cylinder (2
circles), a chamfered block (20), U and V grooves (concave valleys), a noisy scanned-style box, a smooth valley,
silhouettes and open borders; determinism and scale invariance; the repo's twisted column and STEP parts; and the
detected chains driving the existing chamfer, disc saw and V-tool trace code paths."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from lithocam import edgedetect as ED

mf = pytest.importorskip("manifold3d")

DATA = Path(__file__).parent / "data"


# ---------------------------------------------------------------- shapes
def mesh(m):
    t = m.to_mesh()
    return np.asarray(t.vert_properties)[:, :3].astype(float), np.asarray(t.tri_verts).astype(np.int64)


def box(x=100.0, y=60.0, z=40.0):
    return mesh(mf.Manifold.cube([x, y, z]))


def chamfered(L=100.0, W=60.0, H=40.0, c=5.0):
    """A block with a 45 degree chamfer c on its four top edges, mitred at the corners (a convex hull)."""
    pts = [(x, y, 0) for x in (0, L) for y in (0, W)] + [(x, y, H - c) for x in (0, L) for y in (0, W)] + \
          [(x, y, H) for x in (c, L - c) for y in (c, W - c)]
    return mesh(mf.Manifold.hull_points(np.array(pts, float)))


def u_groove():
    """100 x 60 x 40 block with a 10 wide, 8 deep groove along y at x 45..55."""
    return mesh(mf.Manifold.cube([100, 60, 40]) - mf.Manifold.cube([10, 80, 10]).translate([45, -10, 32]))


def v_groove(depth=8.0):
    """100 x 60 x 40 block with a 90 degree V groove along y, its bottom at x = 50, z = 40 - depth."""
    cut = mf.Manifold.cube([20, 80, 20], center=True).rotate([0, 45, 0]).translate(
        [50, 30, 40 - depth + 10 * math.sqrt(2)])
    return mesh(mf.Manifold.cube([100, 60, 40]) - cut)


def grid_mesh(Z, w, h):
    """Open height-field mesh of Z (ny, nx) over [0, w] x [0, h]."""
    ny, nx = Z.shape
    X, Y = np.meshgrid(np.linspace(0, w, nx), np.linspace(0, h, ny))
    V = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    i = (np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None, :]).ravel()
    return V, np.r_[np.c_[i, i + 1, i + nx + 1], np.c_[i, i + nx + 1, i + nx]]


def lengths(es, kind):
    return sorted(round(c.length, 3) for c in es.chains if c.kind == kind)


# ---------------------------------------------------------------- analytic shapes
def test_box_has_twelve_arrises_and_the_four_top_ones_go_to_the_chamfer():
    es = ED.detect(*box())
    assert es.counts() == {"convex": 12}
    assert lengths(es, "convex") == [40.0] * 4 + [60.0] * 4 + [100.0] * 4
    assert all(abs(c.angle_deg - 90.0) < 1e-9 for c in es.chains)
    top = es.select(op="chamfer")
    assert len(top) == 4 and all(np.allclose(c.points[:, 2], 40.0) for c in top)
    for c in top:
        assert np.allclose(c.normal_right, [0, 0, 1])                 # the top face is on the right
        assert np.allclose(c.normal_left[:, 2], 0.0)                  # the wall on the left
        # climb: the material lies on the right of the travel seen from +z
        inward = np.array([50.0, 30.0]) - c.points[0, :2]
        right = np.array([c.tangents[0, 1], -c.tangents[0, 0]])
        assert float(inward @ right) > 0
    assert all(c.op == "edge_profile" for c in es.chains if c not in top)


def test_cylinder_has_two_closed_circles():
    V, F = mesh(mf.Manifold.cylinder(50, 20, 20, 96))
    es = ED.detect(V, F)
    assert es.counts() == {"convex": 2}
    poly = 96 * 2 * 20 * math.sin(math.pi / 96)
    for c in es.chains:
        assert c.closed and abs(c.length - poly) < 1e-6
        assert np.allclose(np.hypot(c.points[:, 0], c.points[:, 1]), 20.0)
    assert [c.op for c in es.chains] == ["edge_profile", "chamfer"]  # bottom rim, top rim
    assert es.chains[1].extra["planar_normal_to_axis"] and "disc_cut" in es.chains[1].alternatives


def test_chamfered_block_has_twenty_edges_with_the_chamfer_angles():
    es = ED.detect(*chamfered())
    assert es.counts() == {"convex": 20}
    angles = sorted(round(c.angle_deg, 6) for c in es.chains)
    assert angles == [45.0] * 8 + [60.0] * 4 + [90.0] * 8            # chamfer rims, mitres, box edges
    top = es.select(op="chamfer")
    assert len(top) == 4 and all(np.allclose(c.points[:, 2], 40.0) for c in top)


def test_u_groove_bottom_edges_are_concave_valleys():
    es = ED.detect(*u_groove())
    assert es.counts() == {"convex": 22, "concave": 2}
    val = es.select(kind="concave")
    for c in val:
        assert abs(c.angle_deg - 90.0) < 1e-9 and c.op == "statue_trace"
        assert np.allclose(c.points[:, 2], 32.0) and np.ptp(c.points[:, 0]) == 0.0
        assert c.extra["opening_deg"] == 90.0
    assert sorted(round(float(c.points[0, 0])) for c in val) == [45, 55]


def test_v_groove_drives_the_v_tool_trace():
    from lithocam import statue as S
    V, F = v_groove(8.0)
    es = ED.detect(V, F)
    assert es.counts() == {"convex": 20, "concave": 1}
    val = es.select(kind="concave")[0]
    assert np.allclose(val.points[:, [0, 2]], [50.0, 32.0])
    inp = ED.to_operation(val, "statue_trace")
    assert inp["step"] == "statue_trace" and inp["lines"][0].kind == "valley"
    assert np.allclose(inp["lines"][0].normals, [0, 0, 1], atol=1e-9)   # the bisector of a symmetric V
    m = S.make_model(V, F, field_cell=1.0, field_max=20.0)
    cone = S.Cutter("cone", 0.02, 4.0, 15.0, 3.0, 30.0, half_angle=math.radians(30.0))
    res = S.trace_passes(m, cone, inp["lines"], step=1.0)
    assert res.passes and res.lines == 1
    tips = np.vstack([p.tips for p in res.passes])
    assert np.all(np.abs(tips[:, 0] - 50.0) < 0.2)
    assert abs(float(np.median(tips[:, 2])) - 32.0) < 0.35             # a 60 deg cone reaches a 90 deg V bottom
    assert abs(res.opening_median_deg - 90.0) < 6.0


# ---------------------------------------------------------------- scanned, organic, open meshes
def noisy_box(sigma=0.06, seed=0):
    V, F = mesh(mf.Manifold.cube([100, 60, 40]).refine_to_length(2.0))
    from lithocam.statue import vertex_normals
    rng = np.random.default_rng(seed)
    return V + vertex_normals(V, F) * rng.normal(0.0, sigma, len(V))[:, None], F


def test_noisy_scanned_box_needs_the_normal_filter_and_then_finds_twelve_edges():
    V, F = noisy_box()
    raw = ED.detect(V, F)
    assert raw.counts()["convex"] > 12                                  # noise splits and adds chains
    es = ED.detect(V, F, denoise=5)
    assert es.counts() == {"convex": 12}
    L = np.array(lengths(es, "convex"))
    assert np.all(np.abs(L - np.repeat([40.0, 60.0, 100.0], 4)) < 0.03 * np.repeat([40.0, 60.0, 100.0], 4))


def test_smooth_valley_is_a_valley_line_and_its_shoulders_are_not_ridges():
    """z = -D exp(-(x - 20)^2 / (2 s^2)): the bottom radius is s^2 / D = 2.25 mm, the shoulders bend no tighter than
    s^2 / (0.446 D) = 5.0 mm. radius_max_mm 3.5 keeps the valley and no ridge."""
    D, s = 4.0, 3.0
    xs = np.linspace(0, 40, 161)
    Z = np.repeat((-D * np.exp(-(xs - 20.0) ** 2 / (2 * s * s)))[None, :], 41, axis=0)
    V, F = grid_mesh(Z, 40.0, 20.0)
    es = ED.detect(V, F, radius_max_mm=3.5)
    val = es.select(kind="valley")
    assert len(val) == 1 and not es.select(kind="ridge")
    assert np.all(np.abs(val[0].points[:, 0] - 20.0) < 0.3) and val[0].length > 15.0
    assert 2.0 < val[0].extra["radius_min"] < 2.6
    assert len(es.select(kind="boundary")) == 4                         # the open border: four sides


def test_silhouette_of_a_sphere_seen_from_above_is_its_equator():
    V, F = mesh(mf.Manifold.sphere(30.0, 64))
    es = ED.detect(V, F, silhouette=True, smooth_lines=False)
    sil = es.select(kind="silhouette")
    assert len(sil) == 1 and sil[0].closed and sil[0].op == "disc_cut"
    assert np.ptp(sil[0].points[:, 2]) < 1e-9 and np.allclose(np.hypot(*sil[0].points[:, :2].T), 30.0, atol=0.5)
    assert not es.select(kind="convex")                                 # a sphere has no crease


# ---------------------------------------------------------------- determinism and scale
def test_output_is_deterministic_and_independent_of_vertex_and_face_order():
    V, F = chamfered()
    a, b = ED.detect(V, F), ED.detect(V, F)
    chains = lambda es: json.dumps([c.to_dict(12) for c in es.chains])   # noqa: E731  (stats carry timings)
    assert chains(a) == chains(b)
    rng = np.random.default_rng(1)
    perm = rng.permutation(len(V))
    V2, F2 = V[perm], np.argsort(perm)[F][rng.permutation(len(F))]
    c = ED.detect(V2, np.roll(F2, 1, axis=1))
    assert [x.id for x in a.chains] == [x.id for x in c.chains]
    assert all(np.allclose(x.points, y.points) and np.allclose(x.normal_left, y.normal_left)
               for x, y in zip(a.chains, c.chains))


@pytest.mark.parametrize("s", [0.1, 10.0])
def test_scaled_part_gives_the_same_chains_and_ids(s):
    for V, F in (u_groove(), noisy_box()):
        a = ED.detect(V, F, denoise=5)
        b = ED.detect(V * s, F, denoise=5)
        assert [x.id for x in a.chains] == [x.id for x in b.chains]
        assert all(np.allclose(x.points * s, y.points, rtol=1e-9, atol=1e-9 * s) for x, y in zip(a.chains, b.chains))
        # a machining length scales with the part too
        c = ED.detect(V * s, F, denoise=5, tool_radius=3.0 * s)
        d = ED.detect(V, F, denoise=5, tool_radius=3.0)
        assert [x.id for x in c.chains] == [x.id for x in d.chains]


def test_json_round_trip_and_parameter_checks():
    es = ED.detect(*box())
    d = json.loads(es.to_json())
    assert len(d["chains"]) == 12 and d["params"]["angle_hi"] == 30.0
    with pytest.raises(ValueError, match="angle_lo"):
        ED.detect(*box(), angle_lo=40.0)
    with pytest.raises(TypeError, match="unknown parameter"):
        ED.detect(*box(), angle=10.0)


# ---------------------------------------------------------------- repo parts
def test_repo_twisted_column_has_twelve_arrises():
    es = ED.detect(str(DATA / "stl" / "twisted_column.stl"))
    assert es.stats["closed"] and es.counts() == {"convex": 12}
    L = np.array(lengths(es, "convex"))
    assert np.allclose(L[:8], 300.0, atol=1e-3)                         # top and bottom squares
    assert np.allclose(L[8:], L[8], atol=1e-3)                          # the four twisted arrises


@pytest.mark.parametrize("name", ["window_sill", "cladding_panel", "stair_tread", "worktop", "baluster"])
def test_step_brep_and_its_tessellation_agree(name):
    pytest.importorskip("OCP", reason="OCP (OpenCascade) not installed")
    from lithocam.mesh import triangles_from_step
    path = DATA / "step" / (name + ".step")
    b = ED.detect(str(path))
    m = ED.detect(np.array(triangles_from_step(str(path), deflection=0.01, angular=0.05)), smooth_lines=False)
    assert b.counts() == m.counts()
    straight = [c for c in b.chains if c.extra["brep"]["curves"] == ["line"]]
    assert {c.id for c in straight} <= {c.id for c in m.chains}         # equal geometry gives equal ids
    for c in b.chains:
        twin = min((x for x in m.chains if x.kind == c.kind and x.closed == c.closed),
                   key=lambda x: abs(x.length - c.length) + float(np.linalg.norm(x.points[0] - c.points[0])))
        assert abs(twin.length - c.length) < 0.01 * c.length


def test_step_window_sill_finds_the_drip_groove_rebate_and_chamfer():
    pytest.importorskip("OCP", reason="OCP (OpenCascade) not installed")
    es = ED.detect(str(DATA / "step" / "window_sill.step"))
    assert es.counts() == {"convex": 22, "concave": 3}
    conc = es.select(kind="concave")
    assert all(c.length == pytest.approx(1200.0) and c.op == "statue_trace" for c in conc)
    assert sorted(round(float(c.points[0, 2])) for c in conc) == [10, 10, 35]     # drip groove bottom, rebate
    sl = [c for c in es.select(kind="convex") if abs(c.angle_deg - 45.0) < 1e-6]
    assert len(sl) == 2 and all(c.length == pytest.approx(1200.0) for c in sl)  # the chamfer's two rims
    assert all(c.extra["brep"]["surfaces"] == ["plane"] for c in es.chains)


# ---------------------------------------------------------------- detected chains drive existing operations
def test_top_edges_join_into_a_ccw_outline_the_disc_saw_accepts():
    from lithocam import discsaw
    V, F = mesh(mf.Manifold.cube([100, 60, 40]).refine_to_length(10.0))
    es = ED.detect(V, F)
    top = es.select(op="chamfer")
    inp = ED.to_operation(top, "disc_cut", depth=0.0)
    P = np.array([[float(v) for v in s.split(",")] for s in inp["params"]["outline"].split(";")])
    assert len(P) == 4                                                  # collinear vertices dropped
    cuts = discsaw.profile_cuts(P, top=40.0, thickness=40.0, blade_diameter=400.0, kerf=4.0, flange_diameter=100.0,
                                stepdown=20.0)
    assert sorted({c.edge for c in cuts}) == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="one closed outline"):
        ED.to_operation(top[:2], "disc_cut")


def test_chamfer_refuses_edges_that_are_not_top_edges():
    es = ED.detect(*box())
    with pytest.raises(ValueError, match="top edges"):
        ED.to_operation(es.chains, "chamfer", width=1.0)
    inp = ED.to_operation(es.select(op="chamfer"), "chamfer", width=1.0)
    assert inp["params"]["width"] == 1.0 and inp["params"]["paths"].count("|") == 0   # one closed loop


def test_detected_top_edges_drive_the_studio_chamfer_like_its_own_outline():
    try:
        from lithocam.studio.core import lc  # noqa: F401
    except ImportError:
        pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE")
    from lithocam.studio import cam, ops
    m = mf.Manifold.cube([40, 30, 10])
    t = m.to_mesh()
    tris = np.asarray(t.vert_properties)[:, :3][np.asarray(t.tri_verts)].astype(float)
    mesh_q, stock = cam.trimesh(tris), cam.stock_box(tris, 3.0)
    tool = {x.id: x for x in list(lc.stone_tool_library().tools) + list(lc.wood_tool_library().tools)}["S12"]
    es = ED.detect(tris)
    inp = ED.to_operation(es.select(op="chamfer"), "chamfer", width=1.0)
    mv = ops.chamfer(tris, mesh_q, tool, stock, **inp["params"])
    ref = ops.chamfer(tris, mesh_q, tool, stock, width=1.0)
    cut = [m_[1] for m_ in mv if m_[0] in ("feed", "plunge")]
    cut_ref = [m_[1] for m_ in ref if m_[0] in ("feed", "plunge")]
    assert all(p[2] == pytest.approx(9.0) for p in cut)                 # tip width / tan(45) below the top
    on_edge = [min(abs(p[0]), abs(p[0] - 40), abs(p[1]), abs(p[1] - 30)) < 1e-6 for p in cut]
    assert all(on_edge)
    xy = lambda P: {(round(float(p[0]), 3), round(float(p[1]), 3)) for p in P}   # noqa: E731
    assert xy(cut) == xy(cut_ref)                                      # the same edge points as the top outline
