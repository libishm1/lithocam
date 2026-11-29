# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Convex voxel-cell pieces of a closed mesh part (planner.mesh_collision_pieces): the clipped triangles partition
each triangle, every vertex lies in a piece, the budget grows the cell, and (with tesseract-robotics) no
configuration or motion the triangle mesh finds in contact is free on the pieces."""
import sys
from pathlib import Path

import numpy as np
import pytest

from lithocam.studio import planner

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bench_statue_pieces as B  # noqa: E402
from needs_core import needs_core  # noqa: E402


def _poly_area(P, n):
    a = np.zeros(3)
    for k in range(1, n - 1):
        a += np.cross(P[k] - P[0], P[k + 1] - P[0])
    return 0.5 * float(np.linalg.norm(a))


def test_clipped_triangles_partition_each_triangle():
    rng = np.random.default_rng(4)
    cell = 7.0
    for _ in range(40):
        T = rng.uniform(-10, 25, size=(3, 3))
        area = 0.5 * float(np.linalg.norm(np.cross(T[1] - T[0], T[2] - T[0])))
        lo = np.floor(T.min(0) / cell).astype(int)
        hi = np.floor(T.max(0) / cell).astype(int)
        cells = np.array([(i, j, k) for i in range(lo[0], hi[0] + 1) for j in range(lo[1], hi[1] + 1)
                          for k in range(lo[2], hi[2] + 1)])
        P = np.repeat(T[None], len(cells), 0)
        n = np.full(len(cells), 3)
        c0 = cells * cell
        for ax in range(3):
            P, n = planner._clip_polys(P, n, ax, c0[:, ax].astype(float), False)
            P, n = planner._clip_polys(P, n, ax, c0[:, ax] + cell, True)
        got = sum(_poly_area(P[i], n[i]) for i in range(len(cells)) if n[i] >= 3)
        assert got == pytest.approx(area, rel=1e-9, abs=1e-9)
        for i in range(len(cells)):                       # every clipped point lies in its cell
            Q = P[i, :n[i]]
            assert np.all(Q >= c0[i] - 1e-9) and np.all(Q <= c0[i] + cell + 1e-9)


def test_pieces_hold_every_vertex_and_respect_the_budget():
    V, F = B.bumpy_part(3, radius=120.0, height=250.0)
    pieces, info = planner.mesh_collision_pieces(V, F, 20.0)
    allp = {tuple(p) for p in np.round(np.vstack(pieces), 4)}
    assert all(tuple(v) in allp for v in np.round(V, 4))
    assert info["interior_boxes"] > 0 and info["surface_pieces"] > 0
    assert info["max_bulge_mm"] == pytest.approx(np.sqrt(3) * 20.0, abs=0.01)
    few, info2 = planner.mesh_collision_pieces(V, F, 20.0, max_pieces=info["pieces"] // 3)
    assert info2["cell_mm"] > 20.0 and len(few) <= info["pieces"] // 3
    assert len(info2["tried"]) >= 2
    with pytest.raises(ValueError):
        planner.mesh_collision_pieces(V, F, 20.0, max_pieces=1, tries=2)


@needs_core
def test_pieces_never_free_a_contact_the_mesh_finds():
    pytest.importorskip("tesseract_robotics")
    res = B.run(level=4, cell=25.0, samples=80, verbose=False)
    assert res["configurations"] >= 60
    assert res["discrete_contacts_mesh"] > 5 and res["swept_contacts_mesh"] > 5     # the sample touches the part
    assert res["discrete_freed_by_pieces"] == 0
    assert res["swept_freed_by_pieces"] == 0
