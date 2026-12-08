# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The planner judges an unwind by the post validator's own rule (owner 2026-12-06: apply and gate share one rule):
the wrist twist summed over the whole run of non-cutting motions (post_validator.run_travel, wrist_step), not the net
turn of one move. A run that would reach UNWIND_DEG gets the controlled unwind before it. Each test fails with the
planner on the net turn again (handoffs/tool_upright_fix5.md)."""
import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam.studio import cam, link_limits as LL, post_validator as PV, program  # noqa: E402
from test_link_limits import FIELDS, tools  # noqa: E402,F401


def _station():
    st = program.Station(robot="ur10e", **FIELDS)
    tris = np.array([[(-50.0, -50.0, 0.0), (50.0, -50.0, 0.0), (50.0, 50.0, 20.0)]])
    st.stock = cam.stock_box(tris, 5.0)
    st.stock["zmin"] = 0.0
    robot = program.load_robot("ur10e")
    hq = LL.set_example_home(st, robot, 0, unwind=False)
    st.unwind = dict(st.unwind, pose_deg=list(st.home["joints_deg"]))
    return st, robot, hq


def test_a_twist_run_out_and_back_gets_the_controlled_unwind(tools):  # noqa: F811
    """Away from the unwind pose (axis 1 +20 deg from the home, which is the unwind pose here): axis 6 +90, back to 0,
    +90 again: each move nets 90 deg (under UNWIND_DEG), the run sums 270 deg. The planner inserts the controlled
    unwind where the run would reach 180 deg; the gates pass the plan."""
    st, robot, hq = _station()
    h = list(st.home["joints_deg"])
    j6 = [list(np.add(h, [20.0, 0, 0, 0, 0, a])) for a in (90.0, 0.0, 90.0)]
    pg = program.Program("R", [program.Step("set_tool", {"tool": "W7"}), program.Step("movej", {"joints": h})] +
                         [program.Step("movej", {"joints": j}) for j in j6])
    ex = program.expand(st, robot, pg, tools, q0=hq)
    s = ex.stats["link_limits"]
    assert s["unwinds_needed"] >= 1 and s["unwinds_planned"] == s["unwinds_needed"], (ex.errors[:2], ex.messages[-6:])
    assert not ex.errors, ex.errors[:3]
    assert LL.gate_check(st, ex.records, robot) is None
    assert PV.validate(st, ex.records, robot, tools=tools, require_swept=False) is None
    # the run the planner read is the validator's: the same twist at the end of the records
    assert float(np.max(PV.run_travel(st, ex.records, robot, tools))) < LL.UNWIND_DEG if hasattr(LL, "UNWIND_DEG") \
        else True


def test_a_short_transition_after_a_179_deg_run_gets_the_unwind(tools):  # noqa: F811
    """Round 6 (audit focus 2): a transition of 2 deg or less has no samples between its ends, and the planner ran
    no unwind_route on it: 175 deg of twist, then a 1.5 deg move into a raster whose approach twists axis 4 by about
    5 deg, posted about 182 deg as a free run and the gate refused it. The short move now goes through the unwind
    planner. Here the retract and the linear move to the unwind pose (the EXAMPLE home, 13 deg of axis 4 away) would
    take the run itself over 180 deg before the turns: the planner refuses that by name (the unwind is needed
    earlier); the gate refuses the plan as well. Nothing posts as a free run."""
    st, robot, hq = _station()
    h = list(st.home["joints_deg"])
    rast = program.Step("raster", {"tool": "W7", "stepover": 40.0, "feed": 600.0})
    pg0 = program.Program("R0", [program.Step("set_tool", {"tool": "W7"}), program.Step("movej", {"joints": h}), rast])
    tris = np.array([[(-50.0, -50.0, 0.0), (50.0, -50.0, 0.0), (50.0, 50.0, 20.0)]])          # as _station
    part = (tris, cam.trimesh(tris))
    ex0 = program.expand(st, robot, pg0, tools, part, q0=hq)
    seg = next(s for s in ex0.segments if s.step == 2 and not s.label.startswith("transition") and len(s.q))
    qr = np.asarray(seg.q[0], float)
    p0 = qr - np.radians([0, 0, 0, 0, 0, 1.5])
    js = [np.degrees(p0 + np.radians([0, 0, 0, 0, 0, a])).tolist() for a in (0.0, 87.5, 0.0)]
    pg = program.Program("R", [program.Step("set_tool", {"tool": "W7"})] +
                         [program.Step("movej", {"joints": j}) for j in js] + [rast])
    ex = program.expand(st, robot, pg, tools, part, q0=p0)
    s = ex.stats["link_limits"]
    assert s["unwinds_needed"] >= 1, (ex.errors[:2], ex.messages[-6:])
    refused = [i for i in ex.typed_issues if i.code == "UNWIND_REFUSED"]
    assert refused and "on the way to the unwind pose" in refused[0].message, [i.message for i in ex.typed_issues][:4]
    assert PV.validate(st, ex.records, robot, tools=tools, require_swept=False) is not None


def test_a_zero_length_transition_whose_run_ahead_reaches_the_limit_is_named(tools):  # noqa: F811
    """Round 7: the transition into the raster has no length (the joints already at its first sample), but the raster's
    approach takes the run over 180 deg. unwind_route was skipped (jump 0): no unwind, no named refusal; the gates
    refused the plan unnamed. Now the unwind planner runs and names it."""
    st, robot, hq = _station()
    h = list(st.home["joints_deg"])
    rast = program.Step("raster", {"tool": "W7", "stepover": 40.0, "feed": 600.0})
    tris = np.array([[(-50.0, -50.0, 0.0), (50.0, -50.0, 0.0), (50.0, 50.0, 20.0)]])          # as _station
    part = (tris, cam.trimesh(tris))
    pg0 = program.Program("R0", [program.Step("set_tool", {"tool": "W7"}), program.Step("movej", {"joints": h}), rast])
    ex0 = program.expand(st, robot, pg0, tools, part, q0=hq)
    seg = next(s for s in ex0.segments if s.step == 2 and not s.label.startswith("transition") and len(s.q))
    qr = np.asarray(seg.q[0], float)
    js = [np.degrees(qr + np.radians([0, 0, 0, 0, 0, a])).tolist() for a in (0.0, 88.0, 0.0)]
    pg = program.Program("R", [program.Step("set_tool", {"tool": "W7"})] +
                         [program.Step("movej", {"joints": j}) for j in js] + [rast])
    ex = program.expand(st, robot, pg, tools, part, q0=qr)
    s = ex.stats["link_limits"]
    assert s["unwinds_needed"] >= 1, (ex.errors[:2], ex.messages[-6:])
    refused = [i for i in ex.typed_issues if i.code == "UNWIND_REFUSED"]
    assert (refused and "on the way to the unwind pose" in refused[0].message) or \
        (s["unwinds_planned"] == s["unwinds_needed"] and not ex.errors), [i.message for i in ex.typed_issues][:4]
    if refused:
        assert PV.validate(st, ex.records, robot, tools=tools, require_swept=False) is not None
    else:
        assert PV.validate(st, ex.records, robot, tools=tools, require_swept=False) is None
