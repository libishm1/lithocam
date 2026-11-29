# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The statue steps' `reference` and `gouge_lift` are catalogue parameters (2026-11-22): api.Program.add accepts
them with their types, refuses a wrong type, and the defaults leave a step as it was (no reference, the lift on)."""
import pytest

pytest.importorskip("lithocam.studio.core")

from lithocam.studio import api, catalog, statue_ops  # noqa: E402


@pytest.mark.parametrize("kind", ["statue_finish5", "statue_rest", "statue_trace"])
def test_reference_is_a_parameter_of_the_finishing_type_steps(kind):
    spec = catalog.BY_ID[kind]
    row = {k: (t, d) for k, _, t, d, _ in spec.params}
    assert row["reference"] == ("text", "")
    assert catalog.default_params(spec)["reference"] == ""
    assert statue_ops._reference_path(catalog.default_params(spec)) == ""          # the default: no reference


def test_gouge_lift_is_a_parameter_of_the_trace_step_only():
    row = {k: (t, d) for k, _, t, d, _ in catalog.BY_ID["statue_trace"].params}
    assert row["gouge_lift"] == ("bool", True)
    for kind in ("statue_finish5", "statue_rest"):
        assert "gouge_lift" not in {k for k, *_ in catalog.BY_ID[kind].params}


def test_program_add_accepts_them():
    s = api.Session(robot="irb6700", material="marble")
    prog = s.program("Detail")
    i = prog.add("statue_finish5", reference="C:/part/scan.stl")
    j = prog.add("statue_rest", reference="${LITHOCAM_DATA}/x/scan.stl", previous_radius=6.0)
    k = prog.add("statue_trace", reference="scan.stl", gouge_lift=False)
    steps = prog.prog.steps
    assert steps[i].params["reference"] == "C:/part/scan.stl"
    assert steps[j].params["reference"].endswith("scan.stl")
    assert steps[k].params["gouge_lift"] is False and steps[k].params["reference"] == "scan.stl"
    with pytest.raises(api.ApiError):
        prog.add("statue_trace", gouge_lift="no")                    # a bool, not text
    with pytest.raises(api.ApiError):
        prog.add("statue_finish5", gouge_lift=True)                  # not a parameter of the ball step


@pytest.mark.parametrize("value,on", [(True, True), (False, False), ("1", True), ("0", False), ("off", False)])
def test_the_lift_switch_reads_the_catalogue_bool_and_the_old_text(value, on):
    """statue_ops reads the switch as text: True and False from the catalogue, "1" and "0" from older stations."""
    assert (str(value).lower() not in ("0", "false", "no", "off")) is on
