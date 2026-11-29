# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Ruled and developable patches on meshes (lithocam.ruledmesh): analytic shapes with known answers, scale, noise,
the Frahan wire metrics, and the hand-off to the `wire_ruled` step JSON."""
import json
import math

import numpy as np
import pytest

import port2_shapes as S
from lithocam import meshsegment as MS
from lithocam import ruledmesh as RM
from lithocam.wirepath import load_ruled_json

BOUND = 0.2       # mm, on parts about 100 mm across; above the hypar mesh's own sag (h^2 / 4c = 0.087 mm)


@pytest.fixture(scope="module")
def hypar():
    V, F = S.hypar(a=50.0, c=50.0, n=24)
    return V, F, RM.ruled_patch(V, F, bound_mm=BOUND, wire_diameter_mm=7.0)


def _xy_angle(d):
    return math.degrees(math.atan2(d[1], d[0])) % 180.0


def test_hypar_ruled_in_two_directions(hypar):
    V, F, rp = hypar
    assert rp.ruled and rp.coverage == 1.0
    assert rp.max_deviation_mm <= BOUND
    fams = [f for f in rp.families if f["rulings"]]
    assert len(fams) == 2 and min(f["coverage"] for f in fams) > 0.95
    angles = sorted(_xy_angle(f["direction"]) for f in fams)
    assert min(abs(angles[0] - 0), abs(angles[0] - 180)) < 2 or abs(angles[0] - 90) < 2
    assert abs(abs(angles[1] - angles[0]) - 90) < 2               # the x and the y lines


def test_hypar_not_developable(hypar):
    rp = hypar[2]
    assert not rp.developable and rp.gaussian_scaled > 1.0
    assert rp.normal_turn_deg > 30.0                         # the tangent plane turns along a hypar ruling


def test_cylinder_patch_ruled_once_and_developable():
    V, F = S.cylinder_patch(r=40.0, length=100.0)
    rp = RM.ruled_patch(V, F, bound_mm=BOUND)
    assert rp.ruled and rp.developable and rp.gaussian_scaled < 1e-9
    assert RM.axial_deg(rp.families[rp.family]["direction"], [0, 1, 0]) < 1.0
    assert rp.twist_deg < 5.0           # floor: lines within one facet strip (3.5 mm over 100 mm) all fit
    assert np.median([r.length for r in rp.rulings]) == pytest.approx(100.0, abs=1.0)


def test_cone_group_ruled_and_developable():
    V, F = S.cone(r=40.0, h=60.0)
    seg = MS.segment(V, F)
    g = next(g for g in seg.groups if g.kind == "cone")
    rp = RM.ruled_patch(seg.V, seg.F, g.faces, bound_mm=BOUND)
    assert rp.ruled and rp.developable
    assert np.median([r.length for r in rp.rulings]) == pytest.approx(math.hypot(40, 60), abs=2.0)  # generators


def test_sphere_patch_not_ruled():
    V, F = S.sphere_patch(r=50.0, half_deg=40.0)
    rp = RM.ruled_patch(V, F, bound_mm=BOUND)
    assert not rp.ruled and rp.coverage < 0.1 and not rp.developable
    assert "no ruling" in rp.reason or "faces have no ruling" in rp.reason


def test_plane_ruled_and_developable():
    V, F = S.plate_with_hole()
    rp = RM.ruled_patch(V, F, bound_mm=BOUND)
    assert rp.ruled and rp.developable and rp.max_deviation_mm < 1e-9


@pytest.mark.parametrize("s", [0.1, 10.0])
def test_scale_invariance(hypar, s):
    V, F, rp = hypar
    r2 = RM.ruled_patch(V * s, F, bound_mm=BOUND * s)
    assert r2.ruled == rp.ruled and r2.coverage == pytest.approx(rp.coverage)
    assert sorted(round(f["coverage"], 6) for f in r2.families) == sorted(round(f["coverage"], 6) for f in rp.families)
    assert r2.max_deviation_mm == pytest.approx(rp.max_deviation_mm * s, rel=1e-6)


def test_deterministic(hypar):
    V, F, rp = hypar
    r2 = RM.ruled_patch(V, F, bound_mm=BOUND, wire_diameter_mm=7.0)
    assert len(r2.rulings) == len(rp.rulings)
    assert np.allclose([r.p0 for r in r2.rulings], [r.p0 for r in rp.rulings])


def test_noisy_hypar_within_bound():
    V, F = S.hypar()
    V = V.copy()
    V[:, 2] += np.random.default_rng(1).normal(0.0, 0.02, len(V))     # scan-like noise, sigma 0.02 mm
    rp = RM.ruled_patch(V, F, bound_mm=BOUND)
    assert rp.ruled and rp.max_deviation_mm <= BOUND


def test_bound_against_kerf(hypar):
    assert hypar[2].kerf_offset_mm == pytest.approx(3.5)
    assert not hypar[2].notes or "seeding stopped" in hypar[2].notes[0]
    V, F = S.hypar()
    rp = RM.ruled_patch(V, F, bound_mm=5.0, wire_diameter_mm=7.0, deviation_mm=1.0)
    assert rp.kerf_offset_mm == pytest.approx(4.0)
    assert any("exceeds the kerf offset" in n for n in rp.notes)


def test_bound_is_required():
    V, F = S.hypar()
    with pytest.raises(ValueError):
        RM.ruled_patch(V, F)


# ---------------------------------------------------------------- Frahan wire metrics (port)

def test_frahan_metrics():
    assert RM.kerf_offset(7.0, 1.0) == pytest.approx(4.0)
    assert RM.kerf_offset(7.0) == pytest.approx(3.5)
    assert RM.max_twist_deg([[1, 0, 0], [1, 1, 0], [0, 1, 0]]) == pytest.approx(45.0)
    assert RM.max_twist_deg([[1, 0, 0], [-1, 0, 0]]) == pytest.approx(0.0)     # axial: a reversed line is the same
    assert RM.developable_flag(0.0, 100.0) == (0.0, True)
    s, ok = RM.developable_flag(1.0 / 50 ** 2, 100.0)
    assert s == pytest.approx(4.0) and not ok


def test_closest_on_triangles_regions():
    A, B, C = np.array([[0.0, 0, 0]]), np.array([[1.0, 0, 0]]), np.array([[0.0, 1, 0]])
    for p, reg, q in (([0.2, 0.2, 1.0], 0, [0.2, 0.2, 0]), ([-1, -1, 0.0], 1, [0, 0, 0]), ([2, -1, 0.0], 2, [1, 0, 0]),
                      ([0.5, -1, 0.0], 4, [0.5, 0, 0]), ([1, 1, 0.0], 5, [0.5, 0.5, 0]), ([-1, 0.5, 0.0], 6, [0, 0.5, 0])):
        Q, r = RM.closest_on_triangles(np.array([p], float), A, B, C)
        assert int(r[0]) == reg and np.allclose(Q[0], q)


# ---------------------------------------------------------------- hand-off to wire_ruled (B3)

def test_wire_json_box_top_is_wire(tmp_path):
    V, F = S.box()
    seg = MS.segment(V, F)
    top = max(seg.groups, key=lambda g: g.normal[2])
    rp = RM.ruled_patch(seg.V, seg.F, top.faces, bound_mm=0.1, wire_diameter_mm=7.0)
    path = tmp_path / "ruled.json"
    doc = RM.wire_ruled_json(seg.V, seg.F, [rp], path=str(path))
    f = doc["faces"][0]
    assert f["label"] == "wire" and f["coverage"] == 1.0 and not f["uncovered_faces"] and len(f["rulings"]) == 9
    rep = load_ruled_json(str(path))
    assert rep.faces[0].label == "wire" and len(rep.faces[0].rulings) == 9
    r = rep.faces[0].rulings[0]
    assert abs(r.p0[2] - 20.0) < 1e-6 and r.normal[2] > 0.99 and all(r.wire_free) and all(r.wire_room)


def test_wire_json_refuses_uncovered_faces(tmp_path):
    V, F = S.icosphere(50.0, 3)
    seg = MS.segment(V, F)
    rp = RM.ruled_patch(seg.V, seg.F, seg.groups[0].faces, bound_mm=0.1)
    doc = RM.wire_ruled_json(seg.V, seg.F, [rp])
    f = doc["faces"][0]
    assert f["label"] == "point" and f["coverage"] < 1.0 and len(f["uncovered_faces"]) > 0
    assert f["reason"].startswith("not ruled")
    json.dumps(doc)


def test_wire_json_open_mesh_says_so():
    V, F = S.hypar()
    rp = RM.ruled_patch(V, F, bound_mm=BOUND)
    doc = RM.wire_ruled_json(V, F, [rp])
    assert "mesh not closed" in doc["faces"][0]["reason"]
