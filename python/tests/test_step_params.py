# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Step parameters at the API boundary (studio.api.STEP_PARAMS): finite and over 0, refused with the field named.
The verify campaign of 2026-12-06 found irb6700, relief, surfacing5 at stepover 0 never returning (600 s)."""
import math

import pytest

from lithocam.studio import api


@pytest.fixture
def prog():
    return api.Session("ur10e", material="granite").program("Main")


@pytest.mark.parametrize("kind,field", [("surfacing5", "stepover"), ("raster", "stepover"), ("face", "stepdown"),
                                        ("chamfer", "step"), ("disc_comb", "pitch")])
@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_zero_negative_or_not_finite_step_is_refused(prog, kind, field, bad):
    with pytest.raises(api.ApiError) as e:
        prog.add(kind, **{field: bad})
    assert field in str(e.value)


def test_refused_on_edit_too(prog):
    """A step edited later (partial update) goes through the same check."""
    i = prog.add("surfacing5", stepover=2.0)
    with pytest.raises(api.ApiError, match="stepover"):
        prog.set(i, stepover=0.0)
    assert math.isclose(prog.prog.steps[i].params["stepover"], 2.0)


def test_positive_and_stated_zero_pass(prog):
    """A positive step passes; 0 passes where it is the parameter's automatic value (flat_land stepover "0 = 0.7 x
    the tool diameter", slice_passes step "0 = a quarter of the stepover")."""
    prog.add("surfacing5", stepover=2.0)
    prog.add("flat_land", stepover=0.0)
    prog.add("slice_passes", step=0.0)
    prog.add("adaptive_raster", min_stepover=0.0)          # "0 = the tool radius / 20"
    with pytest.raises(api.ApiError, match="stepover"):
        prog.add("flat_land", stepover=-0.5)


@pytest.mark.parametrize("kind,field", [("tap", "pitch"), ("statue_rest_rough", "rest_stepdown")])
def test_zero_is_refused_where_the_text_does_not_state_it(prog, kind, field):
    """Touch-is-hit audit (S3): a default of 0 let tap pitch ("required") and rest_stepdown ("0 = not set: refused")
    take 0. Zero passes only where the parameter's text states what 0 means."""
    with pytest.raises(api.ApiError, match=field):
        prog.add(kind, **{field: 0.0})


def test_every_step_parameter_of_the_catalog_refuses_minus_one():
    """Every STEP_PARAMS field of every step spec refuses -1, NaN and a non-number, names the step and the field,
    and takes 0 only where its text states it."""
    from lithocam.studio import catalog
    n = 0
    for spec in catalog.STEPS:
        for k, _, kind, _, unit in spec.params:
            if k not in catalog.STEP_PARAMS or kind not in ("float", "int"):
                continue
            n += 1
            for bad in (-1, float("nan"), True, "2"):
                err = catalog.step_param_error(spec, k, bad)
                assert spec.id in err and k in err, (spec.id, k, bad)
            assert catalog.step_param_error(spec, k, 1) == ""
            zero = "0 =" in unit and "refused" not in unit
            assert (catalog.step_param_error(spec, k, 0) == "") is zero, (spec.id, k)
    assert n > 20


def _station_file(tmp_path, kind, params):
    from lithocam.studio import program
    st = program.Station(robot="ur10e", programs=[program.Program("Main", [program.Step(kind, dict(params))])])
    p = tmp_path / "st.json"
    p.write_text(st.to_json(), encoding="utf-8")
    return p


@pytest.mark.parametrize("kind,field", [("surfacing5", "stepover"), ("rough_plane", "stepdown"),
                                        ("rough_plane", "stepover")])
def test_a_station_file_with_a_step_of_zero_is_refused_at_open(tmp_path, kind, field):
    """Touch-is-hit audit (S2): Session.open and Station.load took stepover 0 and stepdown 0 from a file (then the
    generator never returned). Both refuse it now, naming the step and the field."""
    from lithocam.studio import program
    p = _station_file(tmp_path, kind, {field: 0.0})
    with pytest.raises(program.StepParamError, match="step 1: step '{}': {}".format(kind, field)):
        program.Station.load(p)
    with pytest.raises(api.ApiError, match=field):
        api.Session.open(p)
    p = _station_file(tmp_path, kind, {field: 2.0})
    assert api.Session.open(p).station.programs[0].steps[0].params[field] == 2.0


def test_expand_refuses_a_step_of_zero_before_any_work():
    """A program built in code (no API, no file) is checked by program.expand before it starts."""
    from lithocam.studio import program
    st = program.Station(robot="ur10e")
    pr = program.Program("Main", [program.Step("rough_plane", {"stepdown": 0.0})])
    with pytest.raises(program.StepParamError, match="stepdown"):
        program.expand(st, None, pr, {})


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan")])
def test_the_generators_refuse_a_step_of_zero(bad):
    """cam._levels(10, 0, 0) never returned (audit live probe); the generators now refuse such a step at once."""
    from lithocam.studio import cam
    with pytest.raises(ValueError, match="stepdown"):
        cam._levels(10.0, 0.0, bad)
    with pytest.raises(ValueError, match="stepdown"):
        cam.rough_plane(None, None, None, None, stepdown=bad)
    with pytest.raises(ValueError, match="stepover"):
        cam.rough_plane(None, None, None, None, stepdown=5.0, stepover=bad)
    with pytest.raises(ValueError, match="stepdown"):
        cam.waterline(None, None, None, None, stepdown=bad)
    with pytest.raises(ValueError, match="stepover"):
        cam.steep_shallow_paths(None, None, None, None, stepover=bad)
    with pytest.raises(ValueError, match="stepover"):
        cam._zigzag(None, None, (0, 1, 0, 1), bad, 0.01, 0.0)
    assert cam._levels(10.0, 0.0, 4.0) == [6.0, 2.0, 0.0]
