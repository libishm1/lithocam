# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Wire metrics on B-rep faces (lithocam.ruled, port of Frahan WireSawFeasibility): twist, developable flag, kerf
offset with the vibration allowance, coverage. Needs OCP (pip install cadquery-ocp)."""
from pathlib import Path

import pytest

ruled = pytest.importorskip("lithocam.ruled", reason="OCP (OpenCascade) not installed", exc_type=ImportError)

DATA = Path(__file__).resolve().parent / "data"


@pytest.fixture(scope="module")
def reps():
    return {n: ruled.analyse_step(str(DATA / "step_ruled" / (n + ".step")))
            for n in ("twisted_column", "cone_frustum", "freeform_loft")}


def test_twisted_ruled_faces_are_not_developable(reps):
    sides = [f for f in reps["twisted_column"].faces if f.surface == "bspline"]
    assert sides and all(f.ruled == "exact" and f.label == "wire" for f in sides)
    assert all(f.developable is False and f.gaussian_scaled > 1e-2 for f in sides)
    assert all(f.twist_deg > 0.5 for f in sides)


def test_cone_and_planes_are_developable(reps):
    for f in reps["cone_frustum"].faces:
        assert f.developable and f.gaussian_scaled < 1e-9 and f.coverage == 1.0
    cone = next(f for f in reps["cone_frustum"].faces if f.surface == "cone")
    assert cone.twist_deg > 0.0                    # generators of a cone fan out
    for f in reps["twisted_column"].faces:
        if f.surface == "plane":
            assert f.twist_deg < 1e-4 and f.coverage == 1.0


def test_freeform_not_ruled_not_developable(reps):
    free = [f for f in reps["freeform_loft"].faces if f.surface == "bspline"]
    assert free and all(f.label == "point" and f.coverage == 0.0 and f.developable is False for f in free)


def test_kerf_offset_takes_the_vibration_allowance():
    rep = ruled.analyse_step(str(DATA / "step_ruled" / "cone_frustum.step"), ruled.Rules(wire_diameter=7.0,
                                                                                          vibration=1.0))
    assert all(abs(f.kerf_offset - 4.0) < 1e-12 for f in rep.faces)
    assert all(abs(f.kerf_offset - 3.5) < 1e-12 for f in ruled.analyse_step(
        str(DATA / "step_ruled" / "cone_frustum.step")).faces)


def test_json_carries_the_metrics(reps):
    import json
    d = json.loads(reps["cone_frustum"].to_json())
    assert {"twist_deg", "developable", "gaussian_scaled", "kerf_offset", "coverage"} <= set(d["faces"][0])
    assert "line" not in d["faces"][0]["rulings"][0]
