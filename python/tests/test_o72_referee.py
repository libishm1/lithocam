# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""python/tools/o72_referee.py on synthetic cases with known answers: the octree of a voxel grid is exact, a cylinder
above a voxel slab reads its gap through the Tesseract contact manager, a cylinder sunk into the slab reads the
penetration, and the height-map column rule reads the same gap along the axis."""
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def _ref():
    spec = importlib.util.spec_from_file_location("o72_referee", TOOLS / "o72_referee.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["o72_referee"] = m
    spec.loader.exec_module(m)
    return m


def test_octree_is_exact():
    R = _ref()
    rng = np.random.default_rng(3)
    mask = rng.random((7, 5, 9)) < 0.4
    mask[:4, :4, :4] = True                         # a full block: merged into fewer leaves
    boxes = R.octree_boxes(mask, [10.0, -5.0, 2.0], 2.0)
    vol = sum(s ** 3 for _, s in boxes)
    assert vol == pytest.approx(mask.sum() * 8.0)
    assert len(boxes) < mask.sum()
    # every leaf lies on True nodes only
    back = np.zeros_like(mask)
    for c, s in boxes:
        n = int(round(s / 2.0))
        i0 = np.round((np.asarray(c) - [10.0, -5.0, 2.0]) / 2.0 - (n - 1) / 2.0).astype(int)
        assert mask[i0[0]:i0[0] + n, i0[1]:i0[1] + n, i0[2]:i0[2] + n].all()
        back[i0[0]:i0[0] + n, i0[1]:i0[1] + n, i0[2]:i0[2] + n] = True
    assert (back == mask).all()


@pytest.mark.parametrize("lift, want", [(30.0, 30.0), (-12.0, -12.0)])
def test_cylinder_over_slab(lift, want):
    """Slab of nodes z = 0..40 mm (cell 4: cubes reach z = 42), a vertical cylinder r 20 whose bottom face is at
    42 + lift: the distance is `lift` (gap above, or penetration depth when sunk; the slab is far wider than the
    cylinder, so the shortest way out is up)."""
    pytest.importorskip("tesseract_robotics")
    R = _ref()
    c = 4.0
    mask = np.ones((60, 60, 11), bool)               # x, y 0..236, z 0..40
    org = np.array([0.0, 0.0, 0.0])
    boxes = R.octree_boxes(mask, org, c)
    tip = np.array([118.0, 118.0, 42.0 + lift - 10.0])
    stack = [("spindle", "spindle", 20.0, 10.0, 110.0)]      # bottom face 10 mm above the tip
    bodies = R.stack_cylinders(stack, tip, [0, 0, 1.0])
    mgr, _env = R.empty_manager()
    d = R.min_distance(mgr, bodies, boxes, np.eye(4))
    assert d["0:spindle"] == pytest.approx(want, abs=0.5)
    pts = org + np.argwhere(mask) * c
    col = R.column_rule(pts, tip, [0, 0, 1.0], stack, c)
    # the rule reads node centres (z = 40): the gap to the node, the cube top is half a cell higher
    assert col["0:spindle"] == pytest.approx(lift + 0.5 * c, abs=1e-9)


def test_far_body_reads_inf():
    pytest.importorskip("tesseract_robotics")
    R = _ref()
    boxes = R.octree_boxes(np.ones((2, 2, 2), bool), [0, 0, 0], 4.0)
    bodies = R.stack_cylinders([("holder", "holder", 10.0, 0.0, 50.0)], [0, 0, 1000.0], [0, 0, 1.0])
    mgr, _env = R.empty_manager()
    d = R.min_distance(mgr, bodies, boxes, np.eye(4), band_mm=100.0)
    assert math.isinf(d["0:holder"])
