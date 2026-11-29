# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Form to blocks (lithocam.stoneplan.formblocks): running-bond cells (port of Frahan StaggeredBlockLayout),
interior-skip decomposition with manifold3d, volume conservation."""
import numpy as np
import pytest

import port2_shapes as S
from lithocam.stoneplan import formblocks as FB


def test_staggered_cells_port():
    cells = FB.staggered_cells([0, 0, 0], [100, 40, 30], course_height=10, block_length=30)
    courses = sorted({c.course for c in cells})
    assert courses == [0, 1, 2]
    c0 = [c for c in cells if c.course == 0]
    c1 = [c for c in cells if c.course == 1]
    assert [c.lo[0] for c in c0] == [0, 30, 60, 90]              # bond axis x (the larger of x and y)
    assert [c.lo[0] for c in c1] == [0, 15, 45, 75]              # odd course shifted by half a block
    assert all(c.lo[1] == 0 and c.hi[1] == 40 for c in cells)    # one wythe through the depth
    joints0 = {c.hi[0] for c in c0} - {100}
    joints1 = {c.hi[0] for c in c1} - {100}
    assert not joints0 & joints1                                 # joints break between courses
    assert sum(np.prod(c.size) for c in cells) == pytest.approx(100 * 40 * 30)


def test_grid_cells_cover_the_box():
    cells = FB.grid_cells([0, 0, 0], [50, 30, 20], (20, 20, 20))
    assert len(cells) == 3 * 2 * 1
    assert sum(np.prod(c.size) for c in cells) == pytest.approx(50 * 30 * 20)


@pytest.mark.parametrize("kw", [dict(layout="grid", size=(20, 20, 20)), dict(layout="grid", size=(17, 23, 13)),
                                dict(layout="running_bond", course_height=20, block_length=40),
                                dict(layout="running_bond", course_height=20, block_length=40, depth_length=30)])
def test_block_volumes_sum_to_the_form(kw):
    pytest.importorskip("manifold3d")
    V, F = S.icosphere(50.0, 4)
    lay = FB.form_to_blocks(V, F, **kw)
    assert lay.relative_error < 1e-9
    assert lay.counts["boundary"] <= lay.booleans <= lay.cells - lay.counts["interior"]
    for b in lay.blocks:
        assert b.volume <= np.prod(b.cell.size) * (1 + 1e-9)
        if b.kind == "interior":
            assert b.volume == pytest.approx(float(np.prod(b.cell.size)))


def test_interior_cells_skip_the_boolean():
    pytest.importorskip("manifold3d")
    V, F = S.icosphere(50.0, 4)
    lay = FB.form_to_blocks(V, F, layout="grid", size=(10, 10, 10))
    assert lay.counts["interior"] > 0
    assert lay.booleans + lay.counts["interior"] <= lay.cells        # no boolean for an interior cell
    for b in lay.blocks:                                   # interior blocks lie inside the sphere entirely
        if b.kind == "interior":
            corners = np.array([[x, y, z] for x in (b.cell.lo[0], b.cell.hi[0]) for y in (b.cell.lo[1], b.cell.hi[1])
                                for z in (b.cell.lo[2], b.cell.hi[2])])
            assert np.linalg.norm(corners, axis=1).max() <= 50.0 + 1e-9


def test_non_convex_form_and_scale():
    pytest.importorskip("manifold3d")
    V, F = S.dumbbell(seg=32)
    base = FB.form_to_blocks(V, F, layout="grid", size=(15, 15, 15))
    assert base.relative_error < 1e-6
    for s in (0.1, 10.0):
        lay = FB.form_to_blocks(V * s, F, layout="grid", size=(15 * s, 15 * s, 15 * s))
        assert lay.counts == base.counts
        assert lay.blocks_volume == pytest.approx(base.blocks_volume * s ** 3, rel=1e-5)


def test_open_mesh_refused():
    pytest.importorskip("manifold3d")
    V, F = S.hypar()
    with pytest.raises(ValueError):
        FB.form_to_blocks(V, F, layout="grid", size=(10, 10, 10))
