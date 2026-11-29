# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Mesh segmentation (lithocam.meshsegment) on analytic shapes with known answers, plus determinism, scale invariance,
a noisy scan-like block and the edgeselect adapter."""
import json
import math

import numpy as np
import pytest

import port2_shapes as S
from lithocam import edgeselect as SEL
from lithocam import meshsegment as MS


def prim(g, key):
    return g.primitive[key] if g.primitive else None


# ---------------------------------------------------------------- A4 primitive labels on crease groups

def test_box_six_planes():
    V, F = S.box()
    seg = MS.segment(V, F)
    assert seg.kinds() == {"plane": 6}
    normals = sorted(tuple(np.round(g.normal).astype(int)) for g in seg.groups)
    assert normals == sorted([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)])
    for g in seg.groups:
        assert g.planar and g.primitive["rms_mm"] < 1e-9


def test_cylinder_one_cylinder_two_planes():
    V, F = S.cylinder(r=30.0, h=80.0)
    seg = MS.segment(V, F)
    assert seg.kinds() == {"cylinder": 1, "plane": 2}
    c = next(g for g in seg.groups if g.kind == "cylinder")
    assert abs(prim(c, "radius") - 30.0) < 0.3
    assert abs(abs(prim(c, "axis")[2]) - 1.0) < 1e-6
    assert abs(prim(c, "length") - 80.0) < 0.8


def test_cone_one_cone_one_plane():
    V, F = S.cone(r=40.0, h=60.0)
    seg = MS.segment(V, F)
    assert seg.kinds() == {"cone": 1, "plane": 1}
    c = next(g for g in seg.groups if g.kind == "cone")
    assert abs(prim(c, "half_angle_deg") - math.degrees(math.atan(40 / 60))) < 0.5
    assert np.allclose(prim(c, "apex"), [0, 0, 60], atol=0.6)


def test_sphere_one_sphere():
    V, F = S.icosphere(50.0, 3)
    seg = MS.segment(V, F)
    assert seg.kinds() == {"sphere": 1}
    assert abs(prim(seg.groups[0], "radius") - 50.0) < 0.5


# ---------------------------------------------------------------- A1 variational shape approximation

def test_vsa_box_six_planar_proxies():
    V, F = S.box()
    seg = MS.segment(V, F, method="vsa")
    assert seg.kinds() == {"plane": 6}
    for g in seg.groups:
        assert g.residual["plane_dist_rel"] < 1e-9 and g.residual["l21_per_area"] < 1e-12


def test_vsa_residual_drops_with_k_on_a_sphere():
    V, F = S.icosphere(50.0, 3)
    errs = []
    for k in (4, 8, 16):
        seg = MS.segment(V, F, method="vsa", k=k)
        assert len(seg.groups) == k
        errs.append(sum(g.residual["l21"] for g in seg.groups))
    assert errs[0] > errs[1] > errs[2]


def test_vsa_tolerance_mode_meets_tolerance():
    V, F = S.cylinder(r=30.0, h=80.0, nseg=32)
    seg = MS.segment(V, F, method="vsa", tol=0.01)
    assert max(g.residual["plane_dist_rel"] for g in seg.groups) <= 0.01 + 1e-12


# ---------------------------------------------------------------- A2 roughness (scan-like block)

def _iou(seg, truth, area):
    r = np.zeros(len(truth), bool)
    for g in seg.groups:
        if g.kind == "rough":
            r[g.faces] = True
    return area[r & truth].sum() / area[r | truth].sum()


def test_roughness_tensor_finds_the_split_face_of_a_sawn_block():
    V, F, top = S.noisy_box(rough_sigma=1.5)
    truth = top[F].all(1)
    area = MS.prepare(V, F).FA
    seg = MS.segment(V, F, method="roughness", measure="tensor", min_rough_frac=0.01, min_area_frac=0.005)
    assert seg.kinds() == {"plane": 5, "rough": 1}
    assert _iou(seg, truth, area) > 0.75


def test_roughness_port_measure_ranks_arrises_above_a_split_face():
    """Documents the measured limit of Frahan's dispersion measure on a sawn block: the arris bands score higher
    than the split face, so the rough class is not the split face."""
    V, F, top = S.noisy_box(rough_sigma=1.5)
    truth = top[F].all(1)
    area = MS.prepare(V, F).FA
    seg = MS.segment(V, F, method="roughness", measure="dispersion")
    assert _iou(seg, truth, area) < 0.3
    r, _, _ = MS.roughness_scores(*S.box(100, 80, 60, 24), measure="dispersion")
    assert r.max() > 0.35                                       # 1 - cos 45 deg at a right-angle arris, smoothed


def test_otsu_two_modes():
    x = np.r_[np.full(100, 0.1), np.full(50, 0.8)]
    t = MS.otsu(x, np.ones_like(x))
    assert 0.1 < t < 0.8


# ---------------------------------------------------------------- A3 shape diameter

def test_sdf_dumbbell_thick_and_thin_parts():
    pytest.importorskip("manifold3d")
    V, F = S.dumbbell(r=30.0, bar_r=8.0)
    seg = MS.segment(V, F, method="sdf")
    assert len(seg.groups) == 3
    balls = [g for g in seg.groups if g.kind == "sphere"]
    bar = [g for g in seg.groups if g.kind != "sphere"]
    assert len(balls) == 2 and len(bar) == 1
    assert bar[0].score < 0.7 * min(b.score for b in balls)
    for b in balls:
        assert abs(prim(b, "radius") - 30.0) < 0.6


def test_sdf_sphere_near_its_diameter():
    pytest.importorskip("manifold3d")
    V, F = S.icosphere(50.0, 3)
    sdf, _ = MS.shape_diameter(V, F)
    # a 120 degree cone averages chords 2 R cos(theta): between 2R cos(60 deg) and 2R
    assert 50.0 < float(np.median(sdf)) < 100.0
    assert float(np.ptp(sdf)) < 0.05 * 100.0


# ---------------------------------------------------------------- A5 outer loop and holes

def test_plate_outer_and_hole_areas():
    k, r = 64, 20.0
    V, F = S.plate_with_hole(100.0, r, k)
    seg = MS.segment(V, F)
    assert seg.kinds() == {"plane": 1}
    P = MS.group_polygons(seg, seg.groups[0].id)
    assert not P.warnings
    assert abs(MS._area2(P.outer) - 100.0 * 100.0) < 1e-6
    assert len(P.holes) == 1
    assert abs(MS._area2(P.holes[0]) + 0.5 * k * r * r * math.sin(2 * math.pi / k)) < 1e-6


def test_open_chain_is_a_warning():
    V = np.array([[0, 0, 0], [10, 0, 0], [5, 8, 0], [5, -8, 0.0]])
    F = np.array([[0, 1, 2], [0, 1, 3]])                   # the shared edge runs the same way in both faces
    P = MS.group_polygons(V, [0, 1], F=F)
    assert sum("open boundary chain" in w for w in P.warnings) == 2


# ---------------------------------------------------------------- A6 block frame

def test_block_frame_of_a_rotated_box():
    R0 = S.rotation()
    V, F = S.box(100, 60, 40, 4, R=R0)
    fit = MS.block_frame(MS.segment(V, F))
    assert fit.mode == "cuboid"
    err = max(min(MS.axial_angle_deg(fit.R[:, j], R0[:, i]) for i in range(3)) for j in range(3))
    assert err < 0.1
    assert abs(np.linalg.det(fit.R) - 1.0) < 1e-9


def test_block_frame_falls_back_on_an_oblique_wedge():
    V, F = S.wedge(100, 60, 40, 10)
    fit = MS.block_frame(MS.segment(V, F))
    assert fit.mode == "fallback" and fit.R is None and fit.max_misfit_deg > 15.0


def test_cuboid_frame_needs_three_families():
    assert MS.cuboid_frame([[0, 0, 1], [1, 0, 0]]).mode == "unconstrained"


# ---------------------------------------------------------------- A7 resting faces

def test_box_rests_on_all_six_faces():
    V, F = S.box(100, 60, 40, 3)
    ra = MS.rest_faces(V, F)
    assert len(ra.faces) == 6 and all(f.stable for f in ra.faces)
    assert ra.best().area == pytest.approx(6000.0)
    assert ra.best().margin_mm == pytest.approx(30.0)


def test_skew_prism_short_face_is_unstable():
    V, F = S.prism([(0, 0), (20, 0), (100, 60)])
    ra = MS.rest_faces(V, F)
    short = next(f for f in ra.faces if f.normal[2] < -0.99)
    assert not short.stable and short.margin_mm < 0
    assert ra.best().stable


# ---------------------------------------------------------------- determinism and scale

def _sig(seg):
    return sorted((g.id, g.kind, len(g.faces)) for g in seg.groups)


@pytest.mark.parametrize("method,kw", [("crease", {}), ("vsa", {}), ("roughness", {"measure": "tensor"})])
def test_deterministic_and_scale_invariant(method, kw):
    V, F = S.cylinder(r=30.0, h=80.0, nseg=32)
    base = _sig(MS.segment(V, F, method=method, **kw))
    assert _sig(MS.segment(V, F, method=method, **kw)) == base
    for s in (0.1, 10.0):
        assert _sig(MS.segment(V * s, F, method=method, **kw)) == base


def test_sdf_scale_invariant():
    pytest.importorskip("manifold3d")
    V, F = S.dumbbell(r=30.0, bar_r=8.0, seg=32)
    base = _sig(MS.segment(V, F, method="sdf"))
    for s in (0.1, 10.0):
        assert _sig(MS.segment(V * s, F, method="sdf")) == base


def test_face_order_does_not_change_ids():
    V, F = S.box()
    perm = np.random.default_rng(3).permutation(len(F))
    a = sorted((g.id, g.kind) for g in MS.segment(V, F).groups)
    b = sorted((g.id, g.kind) for g in MS.segment(V, F[perm]).groups)
    assert a == b


# ---------------------------------------------------------------- edgeselect adapter

def test_adapter_pick_select_fill_resolve():
    V, F = S.box()
    seg = MS.segment(V, F, method="vsa")
    top = max(seg.groups, key=lambda g: g.normal[2])
    hit = SEL.pick_group(seg.es, [0, 0, 100], [0, 0, -1])
    assert hit.id == top.id
    sel = SEL.make_selection(seg.es, [hit.id], op="disc_cut")
    out = SEL.fill("disc_cut", sel, seg.es)
    assert out["params"]["outline"] == "-50.0,-30.0; 50.0,-30.0; 50.0,30.0; -50.0,30.0"
    loop = SEL.grow_loop(seg.es, top.chains[0], group=top.id)
    assert len(loop) == 4
    res, seg2 = MS.resolve_part(SEL.Selection.from_json(sel.to_json()), V, F)
    assert res.ok and not res.params_changed and not res.part_changed
    assert json.loads(seg.to_json())["groups"][0]["method"] == "vsa"


def test_adapter_operation_rules_apply():
    V, F = S.cylinder()
    seg = MS.segment(V, F)
    cyl = next(g for g in seg.groups if g.kind == "cylinder")
    assert not SEL.accepts("disc_cut", "face_group", cyl)[0]
    assert set(SEL.pickable("disc_cut", seg.es)["face_group"]) == {g.id for g in seg.groups if g.kind == "plane"}
    for c in seg.es.chains:
        assert len(c.extra["groups"]) == 2 and c.kind == "convex" and c.closed
