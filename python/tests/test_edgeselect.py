# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Selection backend (lithocam.edgeselect) for detected edges and face groups: stable face-group ids, ray picking
with part-relative and angular tolerances, growing a selection (tangent run, loop, group borders), selection records
that survive a reload and say when the part changed, and the per-operation selection table."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from lithocam import edgedetect as ED
from lithocam import edgeselect as SEL

mf = pytest.importorskip("manifold3d")

DATA = Path(__file__).parent / "data"


def mesh(m):
    t = m.to_mesh()
    return np.asarray(t.vert_properties)[:, :3].astype(float), np.asarray(t.tri_verts).astype(np.int64)


def box():
    return mesh(mf.Manifold.cube([100, 60, 40]))


def top_group(es):
    return max(es.groups, key=lambda g: g.normal[2])


def front_top(es):
    return [c for c in es.select(op="chamfer") if np.allclose(c.points[:, 1], 0.0)][0]


# ---------------------------------------------------------------- face groups and stable ids
def test_box_has_six_planar_groups_linked_to_their_four_edges():
    es = ED.detect(*box())
    assert len(es.groups) == 6 and all(g.planar and g.kind == "planar" for g in es.groups)
    assert sorted(round(g.area) for g in es.groups) == [2400, 2400, 4000, 4000, 6000, 6000]
    assert all(len(g.chains) == 4 for g in es.groups)
    assert all(len(c.extra["groups"]) == 2 for c in es.chains)
    assert len(es.face_group) == len(es.F) and es.face_group.max() == 5


def test_groups_split_at_creases_only():
    V, F = mesh(mf.Manifold.cube([100, 60, 40]) - mf.Manifold.cube([10, 80, 10]).translate([45, -10, 32]))
    es = ED.detect(V, F)
    assert sorted(round(g.area) for g in es.groups) == [480, 480, 600, 2400, 2400, 2700, 2700, 3920, 3920, 6000]


def test_group_and_chain_ids_survive_redetection_reordering_and_scaling():
    V, F = mesh(mf.Manifold.cube([100, 60, 40]).refine_to_length(10.0))
    a = ED.detect(V, F)
    b = ED.detect(V, F)
    assert [g.id for g in a.groups] == [g.id for g in b.groups]
    rng = np.random.default_rng(3)
    perm = rng.permutation(len(V))
    c = ED.detect(V[perm], np.argsort(perm)[F][rng.permutation(len(F))])
    d = ED.detect(V * 10.0, F)
    for e in (c, d):
        assert [g.id for g in a.groups] == [g.id for g in e.groups]
        assert [x.id for x in a.chains] == [x.id for x in e.chains]
        assert [x.extra["groups"] for x in a.chains] == [x.extra["groups"] for x in e.chains]


def test_step_groups_are_the_brep_faces():
    pytest.importorskip("OCP", reason="OCP (OpenCascade) not installed")
    es = ED.detect(str(DATA / "step" / "window_sill.step"))
    assert len(es.groups) == es.stats["faces"] and all(g.id.startswith("FB-") for g in es.groups)
    assert sorted(g.brep_face for g in es.groups) == list(range(es.stats["faces"]))
    for c in es.chains:
        assert sorted(es.group(g).brep_face for g in c.extra["groups"]) == c.extra["brep"]["faces"]
    again = ED.detect(str(DATA / "step" / "window_sill.step"))
    assert [g.id for g in es.groups] == [g.id for g in again.groups]
    hit = SEL.pick_group(es, (600.0, 100.0, 500.0), (0, 0, -1))
    g = es.group(hit.id)
    assert g.kind == "plane" and g.normal[2] > 0.999 and hit.point[2] == pytest.approx(50.0)


# ---------------------------------------------------------------- picking
def test_pick_chain_uses_part_relative_and_angular_tolerances():
    es = ED.detect(*box())
    ray = ((50.0, 1.0, 200.0), (0.0, 0.0, -1.0))          # 1 mm beside the front top edge, hits the top face
    assert SEL.pick_chain(es, *ray, tol=0.005) is None                    # 0.62 mm tube
    p = SEL.pick_chain(es, *ray, tol=0.005, tol_deg=0.3)                  # + 160 mm x tan(0.3 deg) = 1.46 mm
    assert p is not None and p.id == front_top(es).id
    assert p.distance == pytest.approx(1.0) and p.t == pytest.approx(160.0)
    assert SEL.pick_chain(es, *ray, tol=0.01).id == front_top(es).id      # 1.23 mm tube


def test_hidden_edges_are_not_picked_unless_asked():
    es = ED.detect(*box())
    bottom = [c.id for c in es.chains if np.allclose(c.points[:, 2], 0.0)]
    ray = ((50.0, 30.0, 200.0), (0.0, 0.0, -1.0))
    assert SEL.pick_chain(es, *ray, tol=0.3, ids=bottom) is None
    p = SEL.pick_chain(es, *ray, tol=0.3, ids=bottom, visible_only=False)
    assert p is not None and p.id in bottom


def test_pick_group_returns_the_first_face_hit():
    es = ED.detect(*box())
    p = SEL.pick_group(es, (50.0, 30.0, 200.0), (0.0, 0.0, -1.0))
    assert p.id == top_group(es).id and p.t == pytest.approx(160.0)
    side = SEL.pick_group(es, (-50.0, 30.0, 20.0), (1.0, 0.0, 0.0))
    assert es.group(side.id).normal[0] == pytest.approx(-1.0)
    assert SEL.pick_group(es, (500.0, 30.0, 20.0), (1.0, 0.0, 0.0)) is None


# ---------------------------------------------------------------- growing
def test_grow_loop_and_group_borders():
    es = ED.detect(*box())
    seed = front_top(es)
    loop = SEL.grow_loop(es, seed.id)
    assert loop[0] == seed.id and sorted(loop) == sorted(c.id for c in es.select(op="chamfer"))
    wall = [g for g in SEL.chain_groups(es, seed.id) if g != top_group(es).id][0]
    wloop = SEL.grow_loop(es, seed.id, group=wall)
    assert sorted(wloop) == sorted(SEL.group_edges(es, wall)) and len(wloop) == 4
    assert sorted(SEL.group_edges(es, top_group(es).id)) == sorted(loop)
    assert top_group(es).id in SEL.chain_groups(es, seed.id)


def test_grow_tangent_crosses_a_junction_straight_on():
    """The front half of the right side is cut back by a plane hinged on the top front edge: the top front edge
    stays straight but splits into two chains at x = 50, where a vertical arris also ends."""
    s = math.tan(math.radians(40.0))
    pts = [(x, y, z) for x in (50.0, 110.0) for y, z in ((-10.0, 45.0), (-5.0 * s, 45.0), (41.0 * s, -1.0),
                                                          (-10.0, -1.0))]
    V, F = mesh(mf.Manifold.cube([100, 60, 40]) - mf.Manifold.hull_points(np.array(pts)))
    es = ED.detect(V, F)
    top_front = [c for c in es.chains if c.kind == "convex" and np.allclose(c.points[:, 1], 0.0)
                 and np.allclose(c.points[:, 2], 40.0)]
    assert len(top_front) == 2
    left = min(top_front, key=lambda c: c.points[:, 0].min())
    run = SEL.grow_tangent(es, left.id)
    assert sorted(run) == sorted(c.id for c in top_front)
    assert SEL.grow_tangent(es, left.id, max_turn_deg=15.0, same_kind=True) == run
    assert len(SEL.grow_tangent(es, es.select(kind="convex")[0].id, max_turn_deg=0.01)) >= 1


# ---------------------------------------------------------------- selection records
def test_selection_round_trip_resolves_on_the_reloaded_part():
    V, F = box()
    es = ED.detect(V, F)
    sel = SEL.make_selection(es, SEL.grow_loop(es, front_top(es).id), kind="closed_loop", op="chamfer")
    text = sel.to_json()
    back = SEL.Selection.from_json(text)
    assert back == sel and json.loads(text)["kind"] == "closed_loop"
    res, es2 = SEL.resolve_part(back, V, F)
    assert res.ok and not res.part_changed and not res.params_changed and res.ids == sel.ids
    assert "all 4" in res.message
    step = SEL.fill("chamfer", back, es2, width=2.0)
    assert step["params"]["paths"] == ED.to_operation(es2.select(op="chamfer"), "chamfer")["params"]["paths"]


def test_selection_reports_a_changed_part_and_the_ids_it_lost():
    V, F = box()
    es = ED.detect(V, F)
    sel = SEL.make_selection(es, [c.id for c in es.select(op="chamfer")], op="chamfer")
    # a notch in the middle of the front top edge
    V2, F2 = mesh(mf.Manifold.cube([100, 60, 40]) - mf.Manifold.cube([10, 10, 10]).translate([45, -5, 35]))
    res, _ = SEL.resolve_part(sel, V2, F2)
    assert not res.ok and res.part_changed and res.missing == [front_top(es).id]
    assert len(res.ids) == 3 and "no longer resolve" in res.message and "part changed" in res.message
    assert front_top(es).id in res.candidates                          # a nearest candidate, not applied
    # same part, other detection parameters
    res2 = SEL.resolve(sel, ED.detect(V, F, angle_hi=40.0))
    assert res2.ok and res2.params_changed and "parameters differ" in res2.message
    with pytest.raises(ValueError, match="no longer resolve"):
        SEL.fill("chamfer", sel, ED.detect(V2, F2), width=1.0)


def test_face_group_selection_survives_a_rescale_but_says_the_part_changed():
    V, F = box()
    es = ED.detect(V, F)
    sel = SEL.make_selection(es, [top_group(es).id])
    assert sel.kind == "face_group"
    res, _ = SEL.resolve_part(SEL.Selection.from_json(sel.to_json()), V * 2.0, F)
    assert res.ok and res.part_changed


def test_make_selection_checks_the_operation_and_the_loop():
    es = ED.detect(*box())
    bottom = [c.id for c in es.chains if np.allclose(c.points[:, 2], 0.0)]
    with pytest.raises(ValueError, match="top edges"):
        SEL.make_selection(es, bottom, op="chamfer")
    with pytest.raises(ValueError, match="closed loops"):
        SEL.make_selection(es, bottom[:2], kind="closed_loop")


# ---------------------------------------------------------------- the operation table and filling parameters
def test_selection_table_is_plain_data_and_names_existing_steps():
    t = SEL.selection_table()
    json.dumps(t)
    assert t["chamfer"]["accepts"]["edge_chain"] == {"param": "paths", "format": "paths"}
    assert t["raster"]["accepts"]["face_group"]["param"] == "boundary"
    assert t["drill"]["accepts"] == {"closed_loop": {"param": "points", "format": "points"}}
    assert t["flat_land"]["accepts"] == {}
    try:
        from lithocam.studio import catalog
    except Exception:                                                       # noqa: BLE001  (needs the Qt-free core)
        pytest.skip("studio catalog not importable")
    ids = {s.id for s in catalog.STEPS}
    assert set(t) <= ids, set(t) - ids


def test_pickable_filters_by_operation():
    V, F = mesh(mf.Manifold.cube([100, 60, 40]) - mf.Manifold.cube([10, 80, 10]).translate([45, -10, 32]))
    es = ED.detect(V, F)
    pk = SEL.pickable("chamfer", es)
    assert set(pk) == {"edge_chain", "closed_loop"}
    assert all(es.get(i).kind == "convex" and es.get(i).extra["top_edge"] for i in pk["edge_chain"])
    tr = SEL.pickable("statue_trace", es)
    assert sorted(es.get(i).kind for i in tr["edge_chain"]) == ["concave", "concave"]
    assert len(tr["face_group"]) == len(es.groups)
    assert SEL.pickable("flat_land", es) == {}


def test_fill_boundary_region_and_hole_points():
    V, F = mesh(mf.Manifold.cube([100, 60, 40]) - mf.Manifold.cylinder(60, 5.0, 5.0, 48).translate([30, 30, -10]))
    es = ED.detect(V, F)
    top = top_group(es)
    r = SEL.fill("raster", [top.id], es)
    P = np.array([[float(v) for v in s.split(",")] for s in r["params"]["boundary"].split(";")])
    assert len(P) == 4 and np.allclose(sorted(map(tuple, P)), [(0, 0), (0, 60), (100, 0), (100, 60)])
    b = SEL.fill("statue_finish5", [top.id], es)
    assert b["params"]["region"] == "0,0,40,100,60,40"
    rim = [c for c in es.chains if c.closed and np.allclose(c.points[:, 2], 40.0)]
    assert len(rim) == 1
    d = SEL.fill("drill", rim[0].id, es, kind="closed_loop")
    x, y, z = (float(v) for v in d["params"]["points"].split(","))
    assert (x, y, z) == pytest.approx((30.0, 30.0, 40.0), abs=1e-6)
    with pytest.raises(ValueError, match="drill takes closed_loop"):
        SEL.fill("drill", [top.id], es)
    with pytest.raises(ValueError, match="no area in plan"):
        SEL.fill("raster", [max(es.groups, key=lambda g: -g.normal[1]).id], es)


def test_fill_statue_trace_lines_from_a_picked_valley():
    V, F = mesh(mf.Manifold.cube([100, 60, 40]) - mf.Manifold.cube([10, 80, 10]).translate([45, -10, 32]))
    es = ED.detect(V, F)
    hit = SEL.pick_chain(es, (46.0, 30.0, 200.0), (0, 0, -1), tol=0.01,
                         ids=SEL.pickable("statue_trace", es)["edge_chain"])
    assert hit is not None and es.get(hit.id).kind == "concave"
    out = SEL.fill("statue_trace", [hit.id], es, kind="edge_chain")
    assert out["lines"][0].kind == "valley" and np.allclose(out["lines"][0].points[:, 2], 32.0)
