# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The one-sided planning mesh (2026-11-22): a planning mesh that is the scan itself, with the machinable closing
and without the loose fill pieces, is nowhere inside the scan (meshsimplify.measure, both directions), where a
decimated one is; statue.main_body keeps the largest body of a mesh of several bodies and reports the rest."""
import numpy as np
import pytest

mf = pytest.importorskip("manifold3d")

from lithocam import meshsimplify as MS  # noqa: E402
from lithocam import statue as S  # noqa: E402

from test_statue_reference import CENTRE, sphere  # noqa: E402


def _arrays(m):
    mesh = m.to_mesh()
    return np.asarray(mesh.vert_properties, float)[:, :3], np.asarray(mesh.tri_verts, np.int64)


def _box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return mf.Manifold.cube(tuple(hi - lo)).translate(tuple(lo))


def _slotted_block():
    """A block 40 x 40 x 30 mm with a slot 2 mm wide and 12 mm deep across its top, refined so the closing has
    triangles to keep."""
    block = _box([0, 0, 0], [40, 40, 30]) - _box([19, -1, 18], [21, 41, 31])
    return _arrays(block.refine(4))


def test_main_body_keeps_the_part_and_reports_the_loose_pieces():
    part = mf.Manifold.sphere(20.0, 48).translate((0, 0, 30))
    a = _box([30, 0, 30], [31, 1, 31])                    # loose pieces, clear of the part
    b = _box([0, 28, 30], [0.5, 28.5, 30.5])
    V, F = _arrays(mf.Manifold.compose([part, a, b]))
    V1, F1, rep = S.main_body(V, F)
    assert rep["bodies"] == 3 and rep["other_bodies"] == 2
    assert rep["other_bodies_volume_mm3"] == pytest.approx(1.0 + 0.125, rel=1e-4)
    assert rep["other_body_largest_mm3"] == pytest.approx(1.0, rel=1e-4)
    assert rep["other_bodies_triangles"] == 24
    assert rep["triangles"] == len(F1) == part.num_tri()
    assert MS.closed_oriented(F1)
    assert np.linalg.norm(V1 - np.array([0, 0, 30.0]), axis=1).max() == pytest.approx(20.0, abs=1e-3)
    # one body: itself
    V2, F2, rep2 = S.main_body(V1, F1)
    assert rep2["bodies"] == 1 and rep2["other_bodies"] == 0 and len(F2) == len(F1)


def test_main_body_refuses_an_open_mesh():
    V, F = _arrays(mf.Manifold.sphere(10.0, 16))
    with pytest.raises(ValueError, match="closed manifold"):
        S.main_body(V, F[:-1])


def test_the_scan_with_the_closing_is_nowhere_inside_the_scan():
    """The closing (statue.machinable) fills the slot and keeps the block elsewhere: nothing of the result lies
    inside the block. A decimated copy of the same block with its vertices moved inward does."""
    V, F = _slotted_block()
    Vm, Fm, rep = S.machinable(V, F, 3.0, 1.0)
    assert rep["added_dm3"] > 0
    Vb, Fb, body = S.main_body(Vm, Fm)
    d = MS.measure(V, F, Vb, Fb, spacing=0.5)
    assert d.signed_input and d.signed_output
    assert d.inside_mm <= 1e-3                                        # float32 of the union, no more
    assert d.outside_mm > 1.0                                         # the slot is filled: stock left on
    # for comparison: a planning mesh 0.4 mm inside the block reads as inside by that much
    c = V.mean(0)
    Vin = c + (V - c) * (1.0 - 0.4 / np.linalg.norm(V - c, axis=1).max())
    assert MS.measure(V, F, Vin, F, spacing=0.5).inside_mm > 0.2


def test_a_coarser_copy_of_a_convex_scan_is_inside_it_and_the_scan_itself_is_not():
    """What decimation does on a convex part, in the plainest case: the coarse mesh's facets cut under the fine
    surface; planning on the fine mesh itself has no inside."""
    Vs, Fs = sphere(30.0, 64)
    Vc, Fc = sphere(30.0, 20)
    assert MS.measure(Vs, Fs, Vc, Fc, spacing=0.5).inside_mm > 0.1
    same = MS.measure(Vs, Fs, Vs, Fs, spacing=0.5)
    assert same.inside_mm <= 1e-9 and same.outside_mm <= 1e-9
    assert np.allclose(CENTRE, Vs.mean(0), atol=1e-6)
