# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Fixes from the verification review of lithocam.wireplan (2026-11-25): the stone bound against the real stone when
the freed-piece model cuts a wider kerf than the wire (W-A), no clamp value assumed for a stock (W-A), a cell
without frame bodies is refused (W-B), the mesh distance sign at ties and on shared edges (W-C), and the leads
checked against the fixture in the pipeline."""
import math

import pytest

np = pytest.importorskip("numpy")

from lithocam import offcut  # noqa: E402
from lithocam.wireplan._common import grid_sdf, mesh_sdf  # noqa: E402


def test_stone_bound_counts_the_wider_model_kerf():
    """Wire 3.5 mm, cell 15: offcut cuts with 0.6 cell = 9 mm, so the model's stone stops 5.5 mm short of the real
    part face. A point 2 mm inside the real stone read +3.5 mm; with the excess subtracted it reads at most -2."""
    seq = offcut.CutSequence({"xmin": 0, "xmax": 300, "ymin": 0, "ymax": 300, "zmin": 0, "zmax": 300},
                             offcut.Support(table_z=0.0), wire_radius=3.5, cell=15.0)
    n = np.array([0, 0, 1.0])
    rul = [(np.array([x, -50.0, 152.0]), np.array([x, 350.0, 152.0]), n) for x in (-50.0, 150.0, 350.0)]
    rep = seq.cut(rul, ordered=True, analyse_fall=False)
    seq.remove([p.id for p in rep.pieces])
    g = grid_sdf(seq.occ.stock, kerf_excess=seq.kerf_r - seq.wire_r)
    z = np.arange(140.0, 160.0, 1.0)
    for x in (60.0, 150.0, 210.0):
        Q = np.c_[np.full(len(z), x), np.full(len(z), x), z]
        assert np.all(g(Q) <= (z - 152.0) + 1e-6)          # the real stone: everything below the part face z = 152


def test_no_clamp_value_is_assumed_for_a_stock():
    class Bare:                                          # a grid without the SdfStock clamp attribute
        sdf = np.zeros((3, 3, 3))
        origin = np.zeros(3)
        cell = 1.0
    with pytest.raises(AttributeError):
        grid_sdf(Bare(), kerf_excess=0.0)


def test_a_cell_without_frame_bodies_is_refused():
    from lithocam.wireplan.groups import adjacency_from_json
    from lithocam.wireplan.pipeline import run
    from test_wireplan_pipeline import PARAMS, STOCK, SUPPORT, _toy_cell
    from wireplan_shapes import prism
    cell = _toy_cell(1.3)
    cell.bodies = {}
    rep, adj = prism(4, radius=70.0, height=200.0, z0=50.0)
    plan = run(rep, adjacency_from_json(adj), STOCK, SUPPORT, cell, PARAMS)
    assert plan.flags["frame_not_checked"]
    assert "frame_not_checked" in [r.code for r in plan.refusals]
    for p in plan.plans.values():
        assert not p.verdict().startswith("frame clear")


def test_leads_are_checked_against_the_fixture_in_the_pipeline():
    from lithocam.wireplan.groups import adjacency_from_json
    from lithocam.wireplan.pipeline import run
    from test_wireplan_pipeline import PARAMS, STOCK, SUPPORT, _toy_cell
    from wireplan_shapes import prism
    rep, adj = prism(4, radius=70.0, height=200.0, z0=50.0)
    plan = run(rep, adjacency_from_json(adj), STOCK, SUPPORT, _toy_cell(1.3), PARAMS)
    for p in plan.plans.values():
        assert "fixture not checked along the leads" not in p.leads.get("notes", [])


def _prism_L():
    P2 = np.array([[0, 0], [60, 0], [60, 20], [20, 20], [20, 60], [0, 60]], float)
    n = len(P2)
    V = np.vstack([np.c_[P2, np.zeros(n)], np.c_[P2, np.full(n, 40.0)]])
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [[i, j, n + j], [i, n + j, n + i]]
    caps = [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]]
    F += [[c, b, a] for a, b, c in caps] + [[n + a, n + b, n + c] for a, b, c in caps]
    return V, np.array(F)


def _plate():
    V = np.array([[x, y, z] for x in (0, 1.0) for y in (0, 50.0) for z in (0, 50.0)])
    F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                  [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return V, F


def test_mesh_distance_sign_at_ties_and_shared_edges():
    """A point half way through a 1 mm plate on the diagonal of its faces (the face normals cancel), and points around
    an L-prism, against analytic signed distances."""
    plate = mesh_sdf(*_plate())
    assert plate(np.array([[0.5, 25.0, 25.0]]))[0] == pytest.approx(-0.5)
    L = mesh_sdf(*_prism_L())

    def exact(P):                                          # the L as the union of two boxes
        def box(lo, hi):
            c, h = (np.array(lo) + hi) / 2, (np.array(hi) - lo) / 2
            q = np.abs(P - c) - h
            return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0)
        a, b = box([0, 0, 0], [60, 20, 40]), box([0, 0, 0], [20, 60, 40])
        return np.minimum(a, b)                            # exact outside; inside the sign is what is tested
    rng = np.random.default_rng(1)
    P = np.vstack([rng.uniform([-5, -5, -5], [65, 65, 45], size=(3000, 3)),
                   [[x, y, z] for x in np.linspace(-5, 65, 9) for y in np.linspace(-5, 65, 9)
                    for z in np.linspace(-5, 45, 9)]])
    got, ref = L(P), exact(P)
    assert np.all(np.sign(np.round(got, 9)) == np.sign(np.round(ref, 9)))
    out = ref > 0
    assert np.allclose(got[out], ref[out], atol=1e-6)
