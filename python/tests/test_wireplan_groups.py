# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Face grouping for the wire (lithocam.wireplan.groups) on analytic parts with known answers: a prism whose four
sides make one closed sweep, a cylinder split in strips, a hyperbolic paraboloid, a pair whose rulings cross, the
reasons kept for faces that stay alone, and the B-rep adjacency (OCP, skipped without it)."""
import json
import math
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from lithocam.wireplan._common import seg_seg  # noqa: E402
from lithocam.wireplan.groups import (Adjacency, GroupRules, adjacency_from_json, adjacency_from_mesh,  # noqa: E402
                                      group_faces)
from wireplan_shapes import crossing_pair, cylinder_strips, hypar_face, prism  # noqa: E402

RULES = GroupRules(angle_tol_deg=1.0, dist_tol=0.05, extend=0.0)
DATA = Path(__file__).resolve().parent / "data"


def _no_crossing(g, tol):
    R = g.R
    for a in range(len(R)):
        for b in range(a + 1, len(R)):
            da, db = R[a, 1] - R[a, 0], R[b, 1] - R[b, 0]
            c = abs(da @ db) / (np.linalg.norm(da) * np.linalg.norm(db))
            if c > math.cos(math.radians(RULES.angle_tol_deg)):
                continue
            d, s, t = seg_seg(R[a, 0], R[a, 1], R[b, 0], R[b, 1])
            assert not (d < tol and 0.01 < s < 0.99 and 0.01 < t < 0.99), (a, b)


def test_prism_four_planar_sides_one_closed_sweep():
    rep, adj = prism(4, radius=100.0, height=400.0)
    res = group_faces(rep, adjacency_from_json(adj), RULES)
    sides = [g for g in res.groups if len(g.faces) > 1]
    assert len(sides) == 1
    g = sides[0]
    assert sorted(g.faces) == [0, 1, 2, 3] and g.closed
    assert res.sweeps() == 3                                   # the loop, the top, the bottom
    # every ruling of the loop is vertical (re-derived between the vertical joint edges), on its face's plane
    d = g.R[:, 1] - g.R[:, 0]
    assert np.allclose(np.abs(d[:, 2]) / np.linalg.norm(d, axis=1), 1.0)
    # the kerf side: the outward normals point away from the prism axis
    mids = g.R.mean(axis=1)
    assert np.all(np.einsum("ij,ij->i", g.N[:, :2], mids[:, :2]) > 0)
    # the loop closes: the first and last rulings are the same line (the joint it started from)
    assert np.allclose(g.R[0], g.R[-1])
    _no_crossing(g, RULES.dist_tol)
    # the top and the bottom stay alone, each with a reason
    assert set(res.alone) == {4, 5}
    assert all("already joins two faces" in res.alone[k] for k in (4, 5))


def test_hexagonal_prism_and_side_family_does_not_matter():
    for fam in ("horizontal", "vertical"):
        rep, adj = prism(6, radius=100.0, height=400.0, side_family=fam)
        res = group_faces(rep, adjacency_from_json(adj), RULES)
        loop = max(res.groups, key=lambda g: len(g.faces))
        assert sorted(loop.faces) == list(range(6)) and loop.closed


def test_cylinder_in_strips_from_mesh_adjacency():
    rep, V, F, tris = cylinder_strips(radius=100.0, height=300.0, n_theta=24, per_strip=3, n_z=4)
    adj = adjacency_from_mesh(V, F, tris)
    assert adj.source == "mesh" and len(adj.edges) == 8
    assert all(len(e.points) == 5 for e in adj.edges)        # one vertical polyline of n_z + 1 points per joint
    res = group_faces(rep, adj, RULES)
    assert len(res.groups) == 1
    g = res.groups[0]
    assert sorted(g.faces) == list(range(8)) and g.closed
    d = g.R[:, 1] - g.R[:, 0]
    assert np.allclose(d[:, :2], 0.0)                          # every ruling vertical
    _no_crossing(g, RULES.dist_tol)


def test_hyperbolic_paraboloid_one_sweep_in_order():
    rep = {"faces": [hypar_face()], "rules": {}}
    adj = Adjacency("given")                                   # a lone face: adjacency given, no edges
    res = group_faces(rep, adj, RULES)
    assert len(res.groups) == 1 and res.groups[0].faces == [0]
    g = res.groups[0]
    x = g.R.mean(axis=1)[:, 0]
    assert np.all(np.diff(x) > 0) or np.all(np.diff(x) < 0)    # sorted along the sweep
    d = g.R[:, 1] - g.R[:, 0]
    assert np.all(d @ d[0] > 0)                                # p0 -> p1 aligned
    twist = math.degrees(math.acos(abs(d[0] @ d[-1]) / np.linalg.norm(d[0]) / np.linalg.norm(d[-1])))
    assert twist > 5.0                                         # it is twisted (not developable) ...
    _no_crossing(g, RULES.dist_tol)                            # ... and its rulings do not cross
    assert res.alone[0] == "no shared edge with another wire face"


def test_hypar_joins_a_side_plane_at_its_end_ruling():
    L, W = 400.0, 300.0
    hyp = hypar_face(index=0, L=L, W=W, n=9)
    # the side x = 0: a vertical quadrilateral under the hypar's edge x = 0 (heights 150 and 250)
    quad = np.array([[0, 0, 0], [0, W, 0], [0, W, 250.0], [0, 0, 150.0]])
    side = {"index": 1, "surface": "plane", "label": "wire", "reason": "", "rulings": [
        {"p0": [0, 0, z], "p1": [0, W, z], "normal": [-1, 0, 0]} for z in (40.0, 80.0, 120.0)]}
    rep = {"faces": [hyp, side]}
    adj = {"edges": [{"faces": [0, 1], "points": [[0, 0, 150.0], [0, W / 2, 200.0], [0, W, 250.0]]}],
           "boundaries": {"1": [quad.tolist()]}}
    res = group_faces(rep, adjacency_from_json(adj), RULES)
    g = max(res.groups, key=lambda x: len(x.faces))
    assert sorted(g.faces) == [0, 1] and not g.closed
    # a joint edge at x = 0 that is not straight is refused
    adj["edges"][0]["points"][1] = [0, W / 2, 210.0]
    res = group_faces(rep, adjacency_from_json(adj), RULES)
    assert len(res.groups) == 2 and "not straight" in res.alone[0]


def test_rulings_that_cross_do_not_chain():
    rep, adj = crossing_pair()
    rules = GroupRules(angle_tol_deg=2.0, dist_tol=0.05, extend=0.0)
    res = group_faces(rep, adjacency_from_json(adj), rules)
    assert len(res.groups) == 2
    for k in (0, 1):
        assert "crosses" in res.alone[k]
    # the same pair with face 1 as a plane through the edge (no crossing): they chain
    rep2 = json.loads(json.dumps(rep))
    rep2["faces"][1]["rulings"] = [{"p0": [s * 100, s * 100, 0], "p1": [s * 100, s * 100, 100], "normal": [1, -1, 0]}
                                   for s in (0.25, 0.5, 0.75)]
    rep2["faces"][1]["surface"] = "bspline"
    res2 = group_faces(rep2, adjacency_from_json(adj), rules)
    assert any(sorted(g.faces) == [0, 1] for g in res2.groups)


def test_without_adjacency_every_face_alone_and_said_so():
    rep, _ = prism(4)
    res = group_faces(rep, None, RULES)
    assert len(res.groups) == 6
    assert res.adjacency_source == "none"
    assert all("cannot be derived" in v for v in res.alone.values())


def test_faces_not_labelled_wire_are_not_grouped():
    rep, adj = prism(4)
    rep["faces"][2]["label"] = "point"
    rep["faces"][2]["reason"] = "9 of 9 rulings blocked on both sides"
    res = group_faces(rep, adjacency_from_json(adj), RULES)
    assert 2 in res.not_wire and "blocked" in res.not_wire[2]
    assert all(2 not in g.faces for g in res.groups)
    chain = max(res.groups, key=lambda g: len(g.faces))
    assert sorted(chain.faces) == [0, 1, 3] and not chain.closed


def test_json_round_trip_of_the_result():
    rep, adj = prism(4)
    res = group_faces(rep, adjacency_from_json(adj), RULES)
    doc = json.loads(json.dumps(res.to_dict()))
    assert len(doc["groups"]) == 3 and doc["adjacency_source"] == "given"


def test_twisted_column_from_step_adjacency():
    pytest.importorskip("OCP")
    from lithocam.wireplan.groups import adjacency_from_step
    adj = adjacency_from_step(DATA / "step_ruled" / "twisted_column.step")
    assert adj.source == "step" and len(adj.edges) == 12 and len(adj.boundaries) == 6
    res = group_faces(DATA / "ruled_json" / "twisted_column.json", adj, RULES)
    # every face is a wire face; the warped sides join the end planes across their straight end rulings
    assert sum(len(g.faces) for g in res.groups) == 6
    assert len(res.groups) < 6
