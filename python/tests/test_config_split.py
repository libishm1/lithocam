# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Home in the work configuration and split at configuration change (owner 2026-12-06,
lithocam_office/handoffs/tool_upright_fix5.md): a program runs in one arm configuration; a job whose cuts need two
is refused with the suggestion to split, or, with the explicit option, planned as one program per configuration,
each from and to a home in its own configuration, with the operator transfer stated. Each test fails with its
fault planted back."""
import math

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam.studio import cam, config_split as CS, link_limits as LL, post_validator as PV, program, sheet  # noqa: E402
from lithocam.studio.posture import classify_code  # noqa: E402
from test_link_limits import FIELDS, tools  # noqa: E402,F401

CODES = (0, 7)


def _dome_tris():
    n, size, h = 12, 120.0, 25.0
    xs = np.linspace(-size / 2, size / 2, n + 1)
    Z = lambda x, y: h * max(0.0, 1 - (x * x + y * y) / (size / 2) ** 2) + 5.0   # noqa: E731
    tris = []
    for i in range(n):
        for j in range(n):
            a, b = (xs[i], xs[j], Z(xs[i], xs[j])), (xs[i + 1], xs[j], Z(xs[i + 1], xs[j]))
            c, d = (xs[i + 1], xs[j + 1], Z(xs[i + 1], xs[j + 1])), (xs[i], xs[j + 1], Z(xs[i], xs[j + 1]))
            tris += [(a, b, c), (a, c, d)]
    return np.array(tris)


def _job(homes=CODES, split=False):
    """The dome rastered twice by W7: once pinned to configuration 0, once to 7 (the user's choice per step)."""
    tris = _dome_tris()
    part = (tris, cam.trimesh(tris))
    st = program.Station(robot="ur10e", **FIELDS)
    # EXAMPLE cable data (not a measurement): configuration 7 cuts the dome with |axis 4 + axis 6| near 220 deg
    st.cable_allowance = {"wrist": {"measured_deg": 720.0, "date": "EXAMPLE, not a measurement"},
                          "table": {"no_cable": True, "turned_by": "operator"}}
    st.stock = cam.stock_box(tris, 5.0)
    st.stock["zmin"] = 0.0
    robot = program.load_robot("ur10e")
    for c in homes:
        assert LL.set_example_home(st, robot, c, per_config=True) is not None
    pg = program.Program("Dome", [program.Step("set_tool", {"tool": "W7"}),
                                  program.Step("raster", {"tool": "W7", "stepover": 20.0, "feed": 600.0,
                                                          "program_configuration": CODES[0]}),
                                  program.Step("raster", {"tool": "W7", "stepover": 20.0, "feed": 600.0,
                                                          "program_configuration": CODES[1]})],
                         split_at_config_change=split)
    return st, robot, pg, part


def test_a_station_home_is_job_data_and_a_tool_change_to_home_names_it():
    """No default home: a tool change to "home" without Station.home is refused with the field named; entered, the
    change runs there."""
    import test_tool_change as TCt
    st = TCt._station()
    st.home = None
    assert st.home_joints() is None
    ex, _ = TCt._expand(st, TCt._program("ur10e"))
    assert any("Station.home" in e for e in ex.errors), ex.errors
    st.home = {"joints_deg": np.degrees(program.HOME["ur10e"]).tolist(), "note": "EXAMPLE"}
    ex, _ = TCt._expand(st, TCt._program("ur10e"))
    assert not any("Station.home" in e for e in ex.errors), ex.errors


def test_the_cuts_of_one_job_in_two_configurations_are_refused_without_the_option(tools):  # noqa: F811
    st, robot, pg, part = _job()
    ex = program.expand(st, robot, pg, tools, part, q0=st.home_for(robot, CODES[0]))
    cc = [i for i in ex.typed_issues if i.code == "CONFIG_CHANGE_REFUSED"]
    assert cc and cc[0].severity == "error" and "split the job into two programs" in cc[0].message, \
        [i.code for i in ex.typed_issues]
    assert PV.transit_config_changes(st, ex.records, robot, tools)
    assert PV.validate(st, ex.records, robot, tools=tools, require_swept=False) is not None
    with pytest.raises(CS.SplitRefused, match="split_at_config_change"):
        CS.split(st, robot, pg, tools, part)              # never a silent split


def test_with_the_option_the_job_posts_as_two_programs_one_per_configuration(tools):  # noqa: F811
    st, robot, pg, part = _job(split=True)
    out = CS.split(st, robot, pg, tools, part)
    assert out["codes"] == list(CODES) and [p.name for p in out["programs"]] == ["Dome_1", "Dome_2"]
    for g, (p, ex) in enumerate(zip(out["programs"], out["expansions"])):
        assert not ex.errors, ex.errors[:3]
        mv = [r for r in ex.records if r.kind in ("movej", "movel")]
        assert set(classify_code(robot, np.array([r.data["q"] for r in mv])).tolist()) == {CODES[g]}
        assert np.allclose(mv[0].data["q"], out["homes"][g]) and np.allclose(mv[-1].data["q"], out["homes"][g])
        assert PV.validate(st, ex.records, robot, tools=tools, require_swept=False) is None
        # prog: the split program the plan is of (dev/paged-posts: the gate checks the plan key against it)
        recs = program.gate_records(st, ex, allow_no_collisions=True, tools=tools, simulation_only=False,
                                    cable_sim_only=True, prog=p)
        texts = [r.data.get("text", "") for r in recs if r.kind == "comment"]
        assert any(t.startswith("TRANSFER: program {}".format(p.name)) for t in texts), texts[:12]
        nxt = "starts Dome_2" if g == 0 else "the job ends here"
        assert any(t.startswith("TRANSFER: end of") and nxt in t and "spindle stopped" in (t if g == 0 else
                                                                                        "spindle stopped") for t in texts)
        sh = sheet.setup_sheet(st, ex, p, tools)
        assert "Operator transfer between programs" in sh and "home of" in sh


def test_an_unwind_pose_in_another_configuration_is_refused(tools):  # noqa: F811
    """No arm move at the unwind pose any more: a start and goal both in configuration 0 whose unwind pose (HOME,
    configuration 7) lies in another configuration is refused, never reached by a configuration change."""
    from lithocam.studio import upright
    st = program.Station(robot="ur10e", **FIELDS)
    robot = program.load_robot("ur10e")
    robot.tcp_offset = st.tool_tcp(tools["W7"])
    qa = np.radians([-170.0, -94.0, -124.0, -52.0, 90.0, -50.0])
    assert int(classify_code(robot, qa[None])[0]) == 0
    assert int(classify_code(robot, np.radians(st.unwind["pose_deg"])[None])[0]) == 7
    qb = qa + np.radians([0, 0, 0, 0, 0, 200.0])
    plan, why = LL.plan_unwind(robot, qa, qb, st.work_frame(), upright.fields(st), LL.unwind_settings(st),
                               LL.limits(st), 100.0, "ur10e")
    assert plan is None and "reaches the unwind pose in another arm configuration" in why, why


def test_a_missing_home_for_the_second_configuration_refuses_with_the_field(tools):  # noqa: F811
    st, robot, pg, part = _job(homes=CODES[:1], split=True)
    with pytest.raises(CS.SplitRefused, match=r'Station\.homes\["7"\]'):
        CS.split(st, robot, pg, tools, part)


def _spindle_at(records, k):
    """(running, seconds waited since the stop) just before record k, as the post validator reads the records."""
    on, waited = False, float("inf")
    for r in records[:k]:
        if r.kind == "spindle":
            now = PV.spindle_on(r.data)
            if on and not now:
                waited = 0.0
            on = now
        elif r.kind == "dwell":
            waited += float(r.data.get("seconds", 0.0))
    return on, waited


def test_each_split_program_stops_the_spindle_before_its_home_and_transfer(tools):  # noqa: F811
    """Round 6: the split programs moved to their home and printed "TRANSFER ... spindle stopped" with the spindle on
    (the stop came after the comment, with no run-down)."""
    st, robot, pg, part = _job(split=True)
    out = CS.split(st, robot, pg, tools, part)
    for ex in out["expansions"]:
        recs = ex.records
        k_home = max(k for k, r in enumerate(recs) if r.kind in ("movej", "movel"))
        k_tr = max(k for k, r in enumerate(recs) if r.kind == "comment" and
                   str(r.data.get("text", "")).startswith("TRANSFER: end of"))
        for k in (k_home, k_tr):
            on, waited = _spindle_at(recs, k)
            assert not on and waited >= FIELDS["unwind"]["spindle_rundown_s"], (k, on, waited)


def test_one_cut_configuration_with_a_move_into_another_is_refused(tools):  # noqa: F811
    """Round 6: cuts in configuration 0 and a joint move to the home of configuration 7: returned as one plan."""
    st, robot, pg, part = _job()
    h7 = np.degrees(st.home_for(robot, CODES[1])).tolist()
    pg = program.Program("One", [pg.steps[0], pg.steps[1], program.Step("movej", {"joints": h7})])
    with pytest.raises(CS.SplitRefused, match="changes its arm configuration in a transit"):
        CS.split(st, robot, pg, tools, part)


def test_context_steps_keep_their_order_when_a_step_repeats(tools):  # noqa: F811
    """Round 6: program.steps.index(s) found the first equal step, so a repeated set_tool sorted before the setup."""
    st, robot, pg, part = _job(split=True)
    s = pg.steps
    pg = program.Program("Dome", [s[0], program.Step("setup", {"yaw": 0.0}), program.Step("set_tool", {"tool": "W7"}),
                                  s[1], s[2]], split_at_config_change=True)
    out = CS.split(st, robot, pg, tools, part, plan=False)
    kinds = [x.kind for x in out["programs"][1].steps]
    assert kinds[1:3] == ["setup", "set_tool"], kinds


def test_M19_a_step_cut_in_two_configurations_is_refused(tools, monkeypatch):  # noqa: F811
    st, robot, pg, part = _job(split=True)
    real = CS.step_codes
    monkeypatch.setattr(CS, "step_codes", lambda r, p, e: {i: (sorted(set(c) | {CODES[1]}) if i == 1 else c)
                                                           for i, c in real(r, p, e).items()})
    with pytest.raises(CS.SplitRefused, match="never cut apart"):
        CS.split(st, robot, pg, tools, part, plan=False)


def test_M18_a_split_program_that_still_changes_its_configuration_is_refused(tools, monkeypatch):  # noqa: F811
    """The job's own move to the home of configuration 7 inside the configuration-0 program (the filter that drops it
    fooled): the check after planning refuses the program."""
    st, robot, pg, part = _job(split=True)
    h7 = np.degrees(st.home_for(robot, CODES[1])).tolist()
    s = pg.steps
    pg = program.Program("Dome", [s[0], program.Step("movej", {"joints": h7}), s[1], s[2]], split_at_config_change=True)
    monkeypatch.setattr(CS, "_joints_code", lambda r, deg: CODES[0])
    with pytest.raises(CS.SplitRefused, match="still changes its arm configuration"):
        CS.split(st, robot, pg, tools, part)
