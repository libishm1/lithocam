"""Positioner fix 8 (audit handoffs/positioner_fix7_audit.md, items 2, 4, 5): coordinated_path and solve_target check their
angles and poses with positioner.real_check (never float()), cable_settings reports an energy_supply that is not true or
false (P7_13), gate_records names positioner.energy_supply or positioner.pose for those fields, and pose_matrix refuses
every falsy value that is not None or {} (P7_07)."""
import copy

import numpy as np
import pytest

pytest.importorskip("tesseract_robotics")

from lithocam import positioner as pz  # noqa: E402
from lithocam.studio import positioner_plan as pp, program  # noqa: E402
from test_positioner_plan import CABLE, _backend, _gate_ex, _keyed, _one_axis_style_records, _station, _tool_pose  # noqa: E402

CELL_CABLE = {"axis46_sum": {"measured_deg": 220.0, "date": "2026-11-30"}}     # EXAMPLE cell cable entry (as test_positioner_plan)


def test_coordinated_path_refuses_angles_that_are_not_real_numbers():
    st, be = _station("DKP750-2 HW"), _backend()
    tg = [_tool_pose(0.0, 0.0, 0.75), _tool_pose(0.05, 0.0, 0.75)]
    assert pp.coordinated_path(be, st, tg, [0.0, 1.0], [0.0, 30.0])["ok"]                       # real values: planned
    for e1, e2, k in (([True, 1.0], [0.0, 30.0], 0), ([0.0, 1.0], [0.0, "30.0"], 1), ([0.0, np.bool_(True)], [0.0, 3.0], 1),
                      ([0.0, float("nan")], [0.0, 3.0], 1), ([0.0, None], [0.0, 3.0], 1), ([[0.0], 1.0], [0.0, 3.0], 0)):
        r = pp.coordinated_path(be, st, tg, e1, e2)
        assert r["ok"] is False and r["index"] == k and "sample {}".format(k) in r["reason"], (e1, e2, r)
        assert len(r["recs"]) == k
    r = pp.coordinated_path(be, st, tg, [0.0], [0.0, 3.0])                                        # one pair per sample
    assert r["ok"] is False and "one pair per sample" in r["reason"] and r["recs"] == []


def test_solve_target_and_rot_axis_refuse_values_that_are_not_real_numbers():
    st, be = _station("DKP750-2 HW"), _backend()
    T = _tool_pose()
    assert pp.solve_target(be, st, T, 0.0, 0.0)["ok"]
    for bad in (T.astype(bool), np.array(T, dtype=str), T[:3], T.tolist()[:3], [[True] * 4] * 4, None):
        r = pp.solve_target(be, st, bad, 0.0, 0.0)
        assert r["ok"] is False and r["q"] is None and "T_part" in r["reason"], r["reason"]
    assert np.allclose(pz.rot_axis([0, 0, 1], 90)[:3, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12)
    for deg in (True, "90", None, float("nan"), [90.0]):
        with pytest.raises(pz.PositionerRangeError, match="rotation angle"):
            pz.rot_axis([0, 0, 1], deg)
    for axis in ([0, 0, True], ["0", "0", "1"], [0, 1]):
        with pytest.raises(pz.PositionerRangeError, match="rotation axis"):
            pz.rot_axis(axis, 10.0)


def test_cable_settings_reports_an_energy_supply_that_is_not_true_or_false():
    """P7_13: cable_settings swallowed the PositionerRangeError of energy_supply(pos) and checked no window. A window outside
    the KP2's A1 range 0..120 deg with energy_supply 0 returned errors == []."""
    out_of_spec = {"tilt": {"measured_deg": 10.0, "neutral_deg": 200.0, "date": "2026-12-06"}, "turn": copy.deepcopy(CABLE["turn"])}
    for v in (0, 1, 0.0, "false", None, np.bool_(False)):
        cab = pp.cable_settings({"model": "KP2-HV2600 HW", "energy_supply": v, "cable": copy.deepcopy(out_of_spec)})
        assert any("energy_supply" in e for e in cab["errors"]), (v, cab["errors"])
        cab = pp.cable_settings({"model": "KP2-HV2600 HW", "energy_supply": v, "cable": copy.deepcopy(CABLE)})
        assert any("energy_supply" in e for e in cab["errors"]), (v, cab["errors"])
    for v in (True, False):                                  # a real flag: the window is cut by that range
        cab = pp.cable_settings({"model": "KP2-HV2600 HW", "energy_supply": v, "cable": copy.deepcopy(out_of_spec)})
        assert any("outside the spec range" in e for e in cab["errors"]) and not any("energy_supply" in e for e in cab["errors"])
    assert pp.cable_settings({"model": "KP2-HV2600 HW", "cable": copy.deepcopy(CABLE)})["errors"] == []


def test_gate_records_names_the_energy_supply_and_the_pose_fields():
    for extra, field in (({"energy_supply": 0}, "positioner.energy_supply"), ({"energy_supply": "false"}, "positioner.energy_supply"),
                         ({"pose": False}, "positioner.pose"), ({"pose": {"xyz_mm": [1500.0, 0.0, True]}}, "positioner.pose"),
                         ({"tilt_deg": 95.0}, "positioner.tilt_deg"), ({"tilt_deg": True}, "positioner.tilt_deg")):
        st = _station("DKP750-2 HW", **extra)
        st.cable_allowance = copy.deepcopy(CELL_CABLE)
        with pytest.raises(program.PostRefused) as ei:
            program.gate_records(st, _keyed(st, _one_axis_style_records()), allow_no_collisions=True)
        assert ei.value.place == ("station", {"name": field}), (extra, ei.value.place, str(ei.value))
    st = _station("DKP750-2 HW")                              # control: posted
    st.cable_allowance = copy.deepcopy(CELL_CABLE)
    assert program.gate_records(st, _keyed(st, _one_axis_style_records()), allow_no_collisions=True)


def test_pose_matrix_refuses_falsy_values_that_are_not_a_pose():
    """P7_07: `pose or EXAMPLE_POSE` would read False, 0, "" or [] as the EXAMPLE pose; only None and {} mean "not set"."""
    ex = pz.pose_matrix(None)
    assert np.allclose(pz.pose_matrix({}), ex) and np.allclose(ex[:3, 3], pz.EXAMPLE_POSE["xyz_mm"])
    for pose in (False, 0, 0.0, "", [], (), np.bool_(False), b""):
        with pytest.raises(pz.PositionerRangeError, match="not a mapping"):
            pz.pose_matrix(pose)
