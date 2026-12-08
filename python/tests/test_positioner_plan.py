"""Positioner steps 0a, 0b, 4, 5, 6: spec tilt/turn limits in the cell, DKP round-hull sweep, planning with tilted setups and
coordinated E1 + E2, the cable allowance per axis, and the KRL / RAPID post with read-back and the range gate."""
import copy
import math

import pytest
np = pytest.importorskip("numpy")
from lithocam import positioner as pz, post  # noqa: E402
from lithocam.studio import load_check, positioner_plan as pp, program  # noqa: E402

MODELS = {"DKP750-2 HW": ("dkp750_2_hw", (-90.0, 90.0), (-210.0, 210.0)),
          "KP2-HV2600 HW": ("kp2_hv2600_hw", (0.0, 120.0), (-185.0, 185.0))}
CABLE = {"tilt": {"no_cable": True, "turned_by": "operator"}, "turn": {"no_cable": True, "turned_by": "operator"}}


def _station(model="DKP750-2 HW", **pos):
    p = {"model": model, "driven": "e1e2", "cable": copy.deepcopy(CABLE)}
    p.update(pos)
    return program.Station(robot="kr120", positioner=p)


# ---------------------------------------------------------------- 0a: limits to the specification
@pytest.mark.parametrize("model", list(MODELS))
def test_spec_ranges_are_the_json_ranges(model):
    mid, a1, a2 = MODELS[model]
    d = pz.load(mid)
    assert pz.ranges_deg(d) == {"a1": a1, "a2": a2}                              # default = with the energy supply system
    assert pz.ranges_deg(d, True) == pz.ranges_deg(d)
    no = pz.ranges_deg(d, False)
    assert no["a1"] == a1
    assert no["a2"] == ((-1800.0, 1800.0) if mid.startswith("kp2") else (-pz.CONTINUOUS_DEG, pz.CONTINUOUS_DEG))
    assert d["ranges_deg"]["source"] and d["ranges_deg_no_energy"]["source"]


def test_energy_supply_switches_a2_and_defaults_to_the_narrow_range():
    st = _station("KP2-HV2600 HW")
    assert pp.settings(st)["energy_supply"] is True
    with pytest.raises(pz.PositionerRangeError):
        pp.setup_world_frame(st, 10.0, 300.0)
    wide = _station("KP2-HV2600 HW", energy_supply=False)
    assert pp.setup_world_frame(wide, 10.0, 300.0).shape == (4, 4)
    with pytest.raises(pz.PositionerRangeError):
        pp.setup_world_frame(wide, 10.0, 1801.0)
    e, w = load_check.positioner_problems(_station("DKP750-2 HW", energy_supply="yes"))
    assert any("energy_supply" in x for x in e)


def test_energy_supply_is_true_or_false_only_and_never_picks_a_range_from_a_truth_value():
    """Positioner fix 6 audit, top 5 item 5: bool(...) read 0 as False, the wider range without the energy supply system,
    and "false" as True. Fix 7: True or False only; anything else is refused with the reason (settings, ranges_deg, the
    collision backend, the post gate)."""
    d = pz.load("kp2_hv2600_hw")
    for v in (0, 1, 0.0, "false", "true", None, np.bool_(False), np.bool_(True), [False]):
        st = _station("KP2-HV2600 HW", energy_supply=v)
        with pytest.raises(pz.PositionerRangeError, match="energy_supply"):
            pp.settings(st)
        with pytest.raises(pz.PositionerRangeError, match="energy_supply"):
            pz.ranges_deg(d, v)
        with pytest.raises(pz.PositionerRangeError, match="energy_supply"):
            pp.setup_world_frame(st, 10.0, 300.0)
        with pytest.raises(program.PostRefused, match="energy_supply") as ei:
            pp.gate(st, _recs([(10.0, 0.0)]))
        assert ei.value.place == ("station", {"name": "positioner.energy_supply"}), v
    for v in (0, np.bool_(False)):                                                  # the collision backend's joint limits
        with pytest.raises(pz.PositionerRangeError, match="energy_supply"):
            planner.CellBackend("kr120", program.CELLS, None, "", np.eye(4), None,
                                positioner={"model": "KP2-HV2600 HW", "driven": "e1e2", "energy_supply": v})
    assert pp.settings(_station("KP2-HV2600 HW", energy_supply=False))["energy_supply"] is False
    assert pp.settings(_station("KP2-HV2600 HW"))["energy_supply"] is True


def test_angles_and_poses_that_are_not_real_numbers_are_refused_never_cast():
    """Positioner fix 6 audit, item 4 gap: check_range, range_problems, tilt_problems, setup_world_frame, pose_matrix and
    records_for_post cast bools and strings with float() ((True, "30.0") -> [], E1 = 1.0). Fix 7: positioner.real_check
    refuses them with the reason."""
    d = pz.load("dkp750_2_hw")
    st = _station("DKP750-2 HW")
    assert pz.check_range(d, 10, 20.0) == [] and pp.range_problems(st, np.float32(10.0), np.int64(20)) == []
    for bad in (True, False, np.bool_(True), "30.0", b"30", None, float("nan"), float("inf"), [10.0], np.array(["1"])):
        for a1, a2 in ((bad, 0.0), (0.0, bad)):
            why = pz.check_range(d, a1, a2)
            assert len(why) == 1 and ("not a real number" in why[0] or "not finite" in why[0] or "shape" in why[0]), (a1, a2)
            assert pp.range_problems(st, a1, a2) == why
            with pytest.raises(pz.PositionerRangeError):
                pp.setup_world_frame(st, a1, a2)
            with pytest.raises(pz.PositionerRangeError):
                pz.setup_frame(d, None, a1, a2)
        assert pp.tilt_problems(st, bad) and "E1 tilt" in pp.tilt_problems(st, bad)[0]
    for pose in ({"xyz_mm": [1500.0, "0", 0.0]}, {"xyz_mm": [1500.0, 0.0, True]}, {"xyz_mm": [1500.0, 0.0]},
                 {"xyz_mm": None}, {"xyz_mm": [0.0, 0.0, 0.0], "yaw_deg": True}, {"xyz_mm": [0.0, 0.0, 0.0], "yaw_deg": "90"},
                 {"xyz_mm": [0.0, 0.0, float("nan")]}, "pose", [1500.0, 0.0, 0.0]):
        with pytest.raises(pz.PositionerRangeError):
            pz.pose_matrix(pose)
    assert np.allclose(pz.pose_matrix({"xyz_mm": [1500, 0, 0], "yaw_deg": 180})[:3, 3], [1500.0, 0.0, 0.0])
    for tilt in (True, np.bool_(False), "30", b"30", float("nan"), [30.0]):
        with pytest.raises(pz.PositionerRangeError, match="fixed_tilt_deg"):
            pp.records_for_post(_station("DKP750-2 HW", fixed_tilt_deg=tilt), [post.Rec("movej", {"q": [0.0] * 6, "e1": 5.0})])
    out = pp.records_for_post(_station("DKP750-2 HW", fixed_tilt_deg=30), [post.Rec("movej", {"q": [0.0] * 6, "e1": 5.0})])
    assert out[0].data["e1"] == 30.0 and out[0].data["e2"] == 5.0
    st = _station("DKP750-2 HW", fixed_tilt_deg=True)                              # the post gate: refused with its place
    st.cable_allowance = {"axis46_sum": {"measured_deg": 220.0, "date": "2026-11-30"}}
    with pytest.raises(program.PostRefused, match="fixed_tilt_deg") as ei:
        program.gate_records(st, _keyed(st, _recs([(10.0, 20.0)])), allow_no_collisions=True)
    assert ei.value.place == ("station", {"name": "positioner.fixed_tilt_deg"})


tess = pytest.importorskip("tesseract_robotics")
from lithocam.robot import Cell  # noqa: E402
from lithocam.studio import planner  # noqa: E402


@pytest.mark.parametrize("model", list(MODELS))
@pytest.mark.parametrize("energy", [True, False])
def test_cell_joint_limits_equal_the_spec_ranges_exactly(model, energy):
    mid, _, _ = MODELS[model]
    d = pz.load(mid)
    c = Cell("kr120")
    c.add_positioner(d, None, energy_supply=energy)
    g = c.env.getSceneGraph()
    rg = pz.ranges_deg(d, energy)
    for name, key in (("positioner_e1", "a1"), ("positioner_e2", "a2")):
        j = g.getJoint(name)
        assert j.limits.lower == math.radians(rg[key][0]) and j.limits.upper == math.radians(rg[key][1])
    be = planner.CellBackend("kr120", program.CELLS, None, "", np.eye(4), None,
                             positioner={"model": model, "driven": "e1e2", "energy_supply": energy})
    j = be.cell.env.getSceneGraph().getJoint("positioner_e2")
    assert j.limits.upper == math.radians(rg["a2"][1])


# ---------------------------------------------------------------- 0b: DKP round hub and arm hull
def test_dkp_tilt_body_is_measured_hulls_and_never_touches_the_base_from_minus_90_to_90():
    d = pz.load("dkp750_2_hw")
    assert pz.tilt_axis_index(d) == 0
    tilt = [b for b in d["bodies"] if b["link"] == "tilt"]
    assert {b["name"] for b in tilt} == {"tilt_hub", "tilt_arm"} and all(b["shape"] == "prism" for b in tilt)
    arm = max(math.hypot(*p) for p in [b for b in tilt if b["name"] == "tilt_arm"][0]["polygon"])
    assert arm == pytest.approx(306.2, abs=1.0)                              # lowest sweep radius of the arm (STEP)
    for a1 in range(-90, 91):
        assert pz.self_collisions(d, float(a1), 0.0) == [], a1
    bad = copy.deepcopy(d)                                                   # negative control: base block raised into the arm
    for b in bad["bodies"]:
        if b["name"] == "base_block":
            b["center"][2] += 120.0
    assert any(pz.self_collisions(bad, float(a1), 0.0) for a1 in range(-90, 91, 5))


# ---------------------------------------------------------------- 4: planning with tilted setups, coordinated E1 + E2
def _backend(model="DKP750-2 HW", **pos):
    return planner.CellBackend("kr120", program.CELLS, None, "", np.eye(4), None,
                               positioner=dict({"model": model, "driven": "e1e2"}, **pos))


def _tool_pose(x=0.0, y=0.0, z=0.75):
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])                                    # tool z down onto the plate
    T[:3, 3] = [x, y, z]
    return T


@pytest.mark.parametrize("a1,a2", [(0.0, 0.0), (30.0, 40.0), (-45.0, 170.0)])
def test_tilted_setup_solves_to_the_setup_frame(a1, a2):
    st, be = _station("DKP750-2 HW"), _backend()
    r = pp.solve_target(be, st, _tool_pose(), a1, a2)
    assert r["ok"], r["reason"]
    W = pp.setup_world_frame(st, a1, a2) @ _tool_pose()
    assert np.linalg.norm(be.cell.fk(r["q"]) - W) < 1e-5
    assert (r["e1"], r["e2"]) == (a1, a2) and not be.in_collision(r["q"], (math.radians(a1), math.radians(a2)))


def test_targets_beyond_the_ranges_are_refused_with_the_reason_never_clamped():
    st, be = _station("DKP750-2 HW"), _backend()
    for a1, a2, word in ((95.0, 0.0, "E1 tilt"), (0.0, 215.0, "E2 turn"), (-91.0, 0.0, "E1 tilt")):
        r = pp.solve_target(be, st, _tool_pose(), a1, a2)
        assert not r["ok"] and r["q"] is None and word in r["reason"] and "outside its range" in r["reason"]
        assert (r["e1"], r["e2"]) == (a1, a2)                                 # reported as asked, not clamped
    # without the energy supply system A2 is not limited to 210
    wide = _station("DKP750-2 HW", energy_supply=False)
    assert pp.solve_target(_backend(energy_supply=False), wide, _tool_pose(), 0.0, 300.0)["ok"]
    # KP2: E1 below 0 is refused
    assert not pp.solve_target(_backend("KP2-HV2600 HW"), _station("KP2-HV2600 HW"), _tool_pose(z=0.9), -1.0, 0.0)["ok"]
    # an unreachable pose is refused for the arm, with the reason
    far = pp.solve_target(be, st, _tool_pose(z=3.5), 0.0, 0.0)
    assert not far["ok"] and "no arm solution" in far["reason"]


def test_ik_never_returns_an_axis_value_outside_the_range():
    st, be = _station("KP2-HV2600 HW"), _backend("KP2-HV2600 HW")
    rng = np.random.default_rng(3)
    ok = 0
    for _ in range(40):
        a1, a2 = rng.uniform(-30, 150), rng.uniform(-220, 220)
        r = pp.solve_target(be, st, _tool_pose(z=0.9), a1, a2)
        if r["ok"]:
            ok += 1
            assert 0.0 <= r["e1"] <= 120.0 and -185.0 <= r["e2"] <= 185.0
        else:
            assert r["q"] is None
    assert ok >= 1


def test_coordinated_path_moves_both_axes_and_stops_at_the_first_refusal():
    st, be = _station("DKP750-2 HW"), _backend()
    n = 6
    tg = [_tool_pose(0.05 * k, 0.0, 0.75) for k in range(n)]
    res = pp.coordinated_path(be, st, tg, np.linspace(0, 20, n), np.linspace(0, 100, n))
    assert res["ok"], res["reason"]
    assert [r.data["e1"] for r in res["recs"]] == pytest.approx(list(np.linspace(0, 20, n)))
    assert [r.data["e2"] for r in res["recs"]] == pytest.approx(list(np.linspace(0, 100, n)))
    assert pp.record_problems(st, res["recs"]) == []
    bad = pp.coordinated_path(be, st, tg, np.linspace(0, 20, n), np.linspace(0, 260, n))     # E2 reaches 260 at sample 5
    assert not bad["ok"] and "sample 5" in bad["reason"] and len(bad["recs"]) == 5 and "E2 turn" in bad["reason"]


# ---------------------------------------------------------------- 5: cable allowance per axis
def test_cable_allowance_per_axis_red_gate_and_window():
    st = program.Station(robot="kr120", positioner={"model": "DKP750-2 HW", "driven": "e1e2"})
    cab = pp.cable_settings(st.positioner)
    assert cab["missing"] == ["tilt", "turn"]
    e, w = load_check.positioner_problems(st)
    assert any("cable allowance is not filled for tilt, turn" in x for x in w)
    st = _station("DKP750-2 HW", cable={"tilt": {"measured_deg": 40.0, "date": "2026-12-05"}, "turn": {"no_cable": True,
                                                                                                    "turned_by": "operator"}})
    assert pp.effective_ranges(st) == {"a1": (-40.0, 40.0), "a2": (-210.0, 210.0)}
    assert any("cable allowance window" in x for x in pp.range_problems(st, 45.0, 0.0))
    assert pp.range_problems(st, 39.0, 200.0) == []
    half = _station("DKP750-2 HW", cable={"tilt": {"no_cable": True, "turned_by": "operator"}})
    assert pp.cable_settings(half.positioner)["missing"] == ["turn"]
    with pytest.raises(program.PostRefused) as ei:
        pp.gate(half, [])
    assert "turn" in str(ei.value) and ei.value.place == ("station", {"name": "positioner.cable"})
    assert pp.gate(half, [], simulation_ok=True)                              # simulation only: allowed, noted


# ---------------------------------------------------------------- 6: post KRL E1/E2, RAPID eax_a/eax_b, read-back, range gate
def _recs(e12):
    q = [0.1, -1.2, 1.3, 0.2, 0.5, -0.3]
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])     # the tool axis down (tool-upright rule, now read on these records)
    T[:3, 3] = [1.2, -0.3, 0.6]
    out = [post.Rec("start", {"name": "pos2axis", "axes": {"e1": "positioner_tilt", "e2": "positioner_turn"}})]
    for k, (e1, e2) in enumerate(e12):
        kind = "movej" if k % 2 == 0 else "movel"
        d = {"q": [v + 0.01 * k for v in q], "e1": e1, "e2": e2}
        if kind == "movel":
            d.update({"pose": T.tolist(), "cut": True, "v": 5.0})
        out.append(post.Rec(kind, d))
    return out + [post.Rec("end")]


@pytest.mark.parametrize("dialect", ["krl", "rapid", "cl"])
def test_e1_e2_post_and_read_back(dialect):
    e12 = [(0.0, 0.0), (30.5, -100.25), (-45.0, 209.5), (89.9, 12.0)]
    text = post.write(_recs(e12), dialect)
    assert post.external_axes(text, dialect, "E1") == pytest.approx([a for a, _ in e12], abs=1e-3)
    assert post.external_axes(text, dialect, "E2") == pytest.approx([b for _, b in e12], abs=1e-3)
    if dialect == "krl":
        assert "E1 30.5000, E2 -100.2500" in text
    if dialect == "rapid":
        assert "[30.5000, -100.2500, 9E9, 9E9, 9E9, 9E9]" in text


def test_posted_values_are_inside_the_ranges_and_the_gate_refuses_others():
    st = _station("KP2-HV2600 HW")
    good = _recs([(0.0, -185.0), (120.0, 185.0), (60.0, 0.0)])
    head = pp.gate(st, good)
    assert any("PLACEHOLDER" in h and "ActUnit" in h for h in head) and any("EXAMPLE pose" in h for h in head)
    for e12, word in (([(0.0, 0.0), (121.0, 0.0)], "E1 tilt"), ([(-0.5, 0.0)], "E1 tilt"), ([(10.0, 186.0)], "E2 turn")):
        with pytest.raises(program.PostRefused) as ei:
            pp.gate(st, _recs(e12))
        assert word in str(ei.value) and "spec range" in str(ei.value)
    cab = _station("KP2-HV2600 HW", cable={"tilt": {"measured_deg": 90.0, "date": "d"}, "turn": CABLE["turn"]})
    with pytest.raises(program.PostRefused) as ei:
        pp.gate(cab, _recs([(100.0, 0.0)]))
    assert "cable window" in str(ei.value)
    # without the energy supply system a wider E2 is posted
    assert pp.gate(_station("KP2-HV2600 HW", energy_supply=False), _recs([(10.0, 1500.0)]))


def test_gate_records_runs_the_positioner_gate_and_writes_its_header():
    import types
    st = _station("DKP750-2 HW", cable=copy.deepcopy(CABLE))
    st.cable_allowance = {"axis46_sum": {"measured_deg": 220.0, "date": "2026-11-30"}}      # the arm: a measured limit
    def ex(recs):
        return _keyed(st, recs)
    out = program.gate_records(st, ex(_recs([(10.0, 20.0)])), allow_no_collisions=True)
    text = " ".join(str(r.data.get("text", "")) for r in out if r.kind == "comment")
    assert "PLACEHOLDER" in text and "eax_b = E2" in text
    with pytest.raises(program.PostRefused) as ei:
        program.gate_records(st, ex(_recs([(95.0, 20.0)])), allow_no_collisions=True)
    assert "E1 tilt" in str(ei.value) or "cable" in str(ei.value)


# ---------------------------------------------------------------- the 0.6 m case: a true near-contact, deterministic
def _nearest_mm(be, q, ext):
    """Signed distances (mm) of the closest link pairs at (q, ext), from the discrete manager with a 0.2 m margin."""
    from tesseract_robotics.tesseract_collision import (ContactRequest, ContactResultMap, ContactResultVector,
                                                        ContactTestType_ALL)
    c = be.cell
    be.in_collision(q, ext)                                  # builds the manager and the state solver
    m = c._mgr
    m.setCollisionMarginData(c.margin_data(0.2))
    s = c._solver.getState(c.joint_names + c.ext_joints, np.concatenate([q, ext]))
    m.setCollisionObjectsTransform(s.link_transforms)
    res, vec = ContactResultMap(), ContactResultVector()
    m.contactTest(res, ContactRequest(ContactTestType_ALL))
    res.flattenMoveResults(vec)
    m.setCollisionMarginData(c.margin_data(0.0))             # leave the manager as it was
    return {tuple(sorted(r.link_names)): float(r.distance) * 1000.0 for r in vec}


def test_tool_0p6_m_over_the_dkp_plate_is_a_deterministic_true_near_contact():
    """Evidence 2026-12-05: the wire of the cell's saw tool is 0.05 mm above the turn plate at this pose. The discrete check is
    clear (gap +0.05 mm) every time; the swept check says contact for any motion that lowers the wire or tilts the plate
    (it moves into the plate), and clear when only E2 turns (the plate surface does not move). No verdict ever differs
    for the same input. Touch is a hit since dev/touch-is-hit (robot.TOUCH_TOL_MM 0.26 mm): the 0.05 mm pose is now a
    contact, every time; the same evidence holds 0.3 mm higher (gap 0.35 mm)."""
    st, be = _station("DKP750-2 HW"), _backend()
    assert pp.solve_target(be, st, _tool_pose(0.0, 0.0, 0.6), 0.0, 0.0)["ok"] is False      # gap 0.05 mm <= 0.26 mm
    r = pp.solve_target(be, st, _tool_pose(0.0, 0.0, 0.6003), 0.0, 0.0)
    assert r["ok"]
    q, R = r["q"], math.radians
    gap = _nearest_mm(be, q, np.zeros(2))[("positioner_turn_link", "wiresaw_wire")]
    from lithocam.robot import TOUCH_TOL_MM
    assert TOUCH_TOL_MM < gap < 1.0, gap                                     # measured 0.35 mm: clear, nearly touching
    for _ in range(25):                                                      # same input, same verdicts (0.6003 m)
        assert be.in_collision(q, (0.0, 0.0)) is False
        assert pp.solve_target(be, st, _tool_pose(0.0, 0.0, 0.6), 0.0, 0.0)["ok"] is False      # 0.05 mm: a touch
        assert be.in_collision_swept(q, q + 0.002, (0.0, 0.0), (0.0, 0.0)) is True
        assert be.in_collision_swept(q, q, (0.0, 0.0), (R(2), R(10))) is True       # tilting the plate into the wire
        assert be.in_collision_swept(q, q, (0.0, 0.0), (0.0, R(10))) is False       # turning it about its normal
        assert be.in_collision_swept(q, q, (0.0, 0.0), (0.0, 0.0)) is False
    # the contact is real: the discrete check at the end of the arm step is in contact too
    assert be.in_collision(q + 0.002, (0.0, 0.0)) is True
    # 0.75 m over the plate: the wire is clear by far more than that
    q2 = pp.solve_target(be, st, _tool_pose(0.0, 0.0, 0.75), 0.0, 0.0)["q"]
    assert _nearest_mm(be, q2, np.zeros(2))[("positioner_turn_link", "wiresaw_wire")] > 100.0


# ---------------------------------------------------------------- audit wave 2, B1: every post path writes E1 = tilt, E2 = turn
def _gate_ex(recs):
    import types
    # no collision check claimed (the tests post with allow_no_collisions): a plan that claims one must carry the swept
    # result of every non-cutting motion (dev/enclosure-cone post_validator, fail closed), which these records have not
    return types.SimpleNamespace(mode="prove", simulated_only="", key="k" * 16, has_errors=False, errors=[], typed_issues=[],
                                 unreachable=0, collisions=False, records=recs, cable=None, cell_warnings=[])


Q_IN = [0.1, -1.2, 1.3, 0.2, 0.5, -0.3]     # joints inside the kr120 limits (dev/paged-posts checks every posted joint)


def _keyed(st, recs):
    """_gate_ex for the station `st` as it is now: its EXAMPLE cell data (tests/cable_example.py; the post gate needs the
    cell's cable, clearances, link limits, unwind and enclosure statement, owner 2026-12-06), then the plan's station key
    (dev/paged-posts: a plan of another station or program is refused)."""
    from cable_example import example_cable
    example_cable(st)
    # a joint move that states no speed carries the EXAMPLE link speed (vj 0.25: the 25 % of EXAMPLE_LINK_LIMITS)
    recs = [post.Rec(r.kind, dict(r.data, vj=0.25)) if r.kind == "movej" and r.data.get("vj") is None else r
            for r in recs]
    recs = _tooled(recs, st.robot)
    ex = _gate_ex(recs)
    ex.key = program.station_key(st, st.programs[0], bool(ex.collisions))
    return ex


def _tool_rec(robot_name, q):
    """A 200 mm tool whose axis points straight down at the joints q (the tool-upright rule holds on these synthetic
    joints), with its TEST mass and centre of gravity."""
    r = program.load_robot(robot_name)
    R = np.asarray(r.tcp(np.asarray(q, float)), float)[:3, :3]          # the flange (no TCP set on the model)
    Rt = R.T @ np.diag([1.0, -1.0, -1.0])                              # tool frame in the flange frame: z down
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rt, Rt[:, 2] * 0.2
    return post.Rec("tool", {"id": "T1", "tcp": T.tolist(), "mass": 2.5, "cog": [0.0, 0.0, 50.0]})


def _tooled(recs, robot_name="kr120"):
    """The records with the tool in force before the first motion, as a plan writes it (tool-upright round 9: the gate
    refuses a motion with no tool record with a TCP before it, fail closed). Records that hold a tool record already,
    or no motion, are kept as they are. The tool record follows the first start record, so motion records move one
    place on."""
    recs = list(recs)
    q = next((r.data.get("q") for r in recs if r.kind in ("movej", "movel", "movec") and r.data.get("q") is not None),
             None)
    if q is None or any(r.kind == "tool" for r in recs):
        return recs
    k = 1 if recs and recs[0].kind == "start" else 0          # a stream not opened by its start record: first
    return recs[:k] + [_tool_rec(robot_name, q)] + recs[k:]


def _one_axis_style_records(tables=(0.0, 85.0, -30.0)):
    """What the one-axis machinery writes for a derived station: the table angle in "e1" and nothing in "e2", on joint
    moves and on linear (cutting) moves alike."""
    q = [0.1, -1.2, 1.3, 0.2, 0.5, -0.3]
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])     # the tool axis down (tool-upright rule, now read on these records)
    T[:3, 3] = [1.2, -0.3, 0.6]
    out = [post.Rec("start", {"name": "fx"})]
    for k, a in enumerate(tables):
        d = {"q": [v + 0.01 * k for v in q], "e1": a}
        if k % 2:
            d.update({"pose": T.tolist(), "cut": True, "v": 5.0})
        out.append(post.Rec("movel" if k % 2 else "movej", d))
    return out + [post.Rec("end")]


def _motions(recs):
    return [r for r in recs if r.kind in ("movej", "movel")]


def test_gate_records_with_the_real_station_writes_e1_tilt_and_e2_turn():
    st = _station("DKP750-2 HW", tilt_deg=20.0)                 # the station as the Session holds it: no fixed_tilt_deg key
    assert "fixed_tilt_deg" not in st.positioner
    st.cable_allowance = {"axis46_sum": {"measured_deg": 220.0, "date": "2026-11-30"}}
    out = program.gate_records(st, _keyed(st, _one_axis_style_records()), allow_no_collisions=True)
    mv = _motions(out)
    assert [r.kind for r in mv] == ["movej", "movel", "movej"]
    assert all(r.data.get("e1") is not None and r.data.get("e2") is not None for r in mv)   # every motion carries both axes
    assert [r.data["e1"] for r in mv] == [20.0] * 3 and [r.data["e2"] for r in mv] == [0.0, 85.0, -30.0]
    for dialect in ("krl", "rapid"):
        text = post.write(out, dialect, max_lines=0)
        assert post.external_axes(text, dialect, "E1") == pytest.approx([20.0] * 3, abs=1e-3)
        assert post.external_axes(text, dialect, "E2") == pytest.approx([0.0, 85.0, -30.0], abs=1e-3)


def test_gate_records_default_tilt_and_per_setup_programs_and_a_tilt_outside_the_range():
    st0 = _station("DKP750-2 HW")                                # no tilt_deg: E1 = 0 on every motion
    st0.cable_allowance = {"axis46_sum": {"measured_deg": 220.0, "date": "2026-11-30"}}
    out = program.gate_records(st0, _keyed(st0, _one_axis_style_records((40.0, 50.0))), allow_no_collisions=True)
    assert [(r.kind, r.data["e1"], r.data["e2"]) for r in _motions(out)] == [("movej", 0.0, 40.0), ("movel", 0.0, 50.0)]
    # a per-setup program arrives with E1 and E2 already written by expand_per_setup: left as they are
    recs = [post.Rec("start", {"name": "ps"}), post.Rec("movej", {"q": [0.1, -1.2, 1.3, 0.2, 0.5, -0.3], "e1": 30.0, "e2": 12.0, "vj": 0.25}),
            post.Rec("end")]                                   # joints inside the kr120 limits (paged C2 check)
    stp = _station("DKP750-2 HW", setup_tilts=[0.0, 30.0])
    stp.cable_allowance = st0.cable_allowance
    out = program.gate_records(stp, _keyed(stp, recs), allow_no_collisions=True)
    assert [(r.data["e1"], r.data["e2"]) for r in out if r.kind == "movej"] == [(30.0, 12.0)]
    bad = _station("DKP750-2 HW", tilt_deg=95.0)
    bad.cable_allowance = st0.cable_allowance
    with pytest.raises(program.PostRefused) as ei:
        program.gate_records(bad, _keyed(bad, _one_axis_style_records()), allow_no_collisions=True)
    assert "E1 tilt" in str(ei.value) and "outside its range" in str(ei.value)


# ---------------------------------------------------------------- audit wave 2, sections 3: coordinated paths, solve_setup, cable inputs
def test_coordinated_path_refuses_a_swept_contact_between_two_free_samples():
    """The wire is 0.35 mm over the DKP plate at 0.6003 m (0.05 mm at 0.6 m was the evidence before touch-is-hit made it
    a contact): both samples are clear alone, the 2 deg tilt between them is not."""
    st, be = _station("DKP750-2 HW"), _backend()
    tg = [_tool_pose(0.0, 0.0, 0.6003)] * 2
    assert pp.solve_target(be, st, tg[1], 2.0, 0.0)["ok"]                      # sample 1 alone is clear
    res = pp.coordinated_path(be, st, tg, [0.0, 2.0], [0.0, 0.0])
    assert not res["ok"] and "sample 1" in res["reason"] and "collides (swept" in res["reason"] and len(res["recs"]) == 1
    assert pp.coordinated_path(be, st, tg, [0.0, 0.0], [0.0, 5.0])["ok"]       # turning about the plate normal is free


def test_solve_setup_keeps_branch_continuity_and_reports_each_target():
    st, be = _station("DKP750-2 HW"), _backend()
    tg = [_tool_pose(0.0, 0.0, 0.75), _tool_pose(0.03, 0.0, 0.75), _tool_pose(0.0, 0.0, 3.5), _tool_pose(0.06, 0.0, 0.75)]
    res = pp.solve_setup(be, st, tg, 0.0, 0.0)
    assert [r["ok"] for r in res] == [True, True, False, True] and "no arm solution" in res[2]["reason"]
    assert np.linalg.norm(res[1]["q"] - res[0]["q"]) < 0.2 and np.linalg.norm(res[3]["q"] - res[1]["q"]) < 0.2   # same branch
    for r, T in zip(res, tg):
        if r["ok"]:
            assert np.linalg.norm(be.cell.fk(r["q"]) - pp.setup_world_frame(st, 0.0, 0.0) @ T) < 1e-5


def test_cable_inputs_bool_inf_nan_and_neutral_deg():
    for bad in (True, float("inf"), float("nan"), -5.0, 0.0, "40"):
        cab = pp.cable_settings({"cable": {"tilt": {"measured_deg": bad, "date": "d"}, "turn": CABLE["turn"]}})
        assert cab["missing"] == ["tilt"] and cab["errors"], bad
    for bad_n in (float("nan"), float("inf"), True, "3"):
        for key in ("tilt", "turn"):
            other = "turn" if key == "tilt" else "tilt"
            cab = pp.cable_settings({"cable": {key: {"measured_deg": 30.0, "date": "d", "neutral_deg": bad_n}, other: CABLE[other]}})
            assert cab["missing"] == [key] and any("positioner cable " + key in e for e in cab["errors"]), (key, bad_n)
    ok = pp.cable_settings({"cable": {"tilt": {"measured_deg": 30.0, "date": "d", "neutral_deg": 25.0}, "turn": CABLE["turn"]}})
    assert ok["axes"]["tilt"] == (-5.0, 55.0) and not ok["missing"] and "from 25" in ok["text"]
    st = _station("DKP750-2 HW", cable={"tilt": {"measured_deg": 30.0, "date": "d", "neutral_deg": 25.0}, "turn": CABLE["turn"]})
    assert pp.effective_ranges(st)["a1"] == (-5.0, 55.0)                        # a window about the neutral, cut by the spec range
    assert pp.range_problems(st, 54.0, 0.0) == [] and pp.range_problems(st, 56.0, 0.0) and pp.range_problems(st, -6.0, 0.0)


def test_a_record_with_one_axis_missing_is_a_problem():
    st = _station("DKP750-2 HW")
    q = list(Q_IN)
    for d in ({"q": q, "e1": 10.0}, {"q": q, "e2": 10.0}):
        probs = pp.record_problems(st, [post.Rec("movej", d)])
        assert probs and "missing" in probs[0], d
    # no external axis at all (fix 4, orchestrator ruling; a tightening): refused, unless the step declares axes hold
    probs = pp.record_problems(st, [post.Rec("movej", {"q": q})])
    assert probs == ["record 0: movej with no E1 / E2: a motion on a positioner station carries both planned values, or "
                     "its step declares axes hold"]
    assert pp.record_problems(st, [post.Rec("movej", {"q": q, "e1": 10.0, "e2": 10.0})]) == []


# ---------------------------------------------------------------- re-audit (fix 3): B1 half axis, real windows, cable turn
ARM = {"axis46_sum": {"measured_deg": 220.0, "date": "2026-11-30"}}       # EXAMPLE measured arm limit


def test_gate_records_refuses_a_half_axis_record_on_a_setup_tilts_station():
    """The per-setup program carries E1 and E2 on every motion. A record with one of them is refused, never rewritten
    into E1 = default tilt, E2 = the written value."""
    stp = _station("DKP750-2 HW", setup_tilts=[0.0, 30.0])
    stp.cable_allowance = dict(ARM)
    q = list(Q_IN)
    for kind, d in (("movej", {"q": q, "e1": 50.0}), ("movel", {"q": q, "e1": 50.0}), ("movej", {"q": q, "e2": 50.0})):
        recs = [post.Rec("start", {"name": "ps"}), post.Rec("movej", {"q": q, "e1": 30.0, "e2": 12.0}), post.Rec(kind, d),
                post.Rec("end")]
        with pytest.raises(program.PostRefused) as ei:
            program.gate_records(stp, _keyed(stp, recs), allow_no_collisions=True)
        # record 3: the tool record (_tooled) is record 1, so the half-axis motion is record 3; a motion without E1 is
        # refused by the post validator first (the records are tooled), in its words
        msg = str(ei.value)
        assert "record 3" in msg and ("missing" in msg or "E1 given on some motions and not on others" in msg), \
            (kind, d, msg)


def test_cable_windows_are_checked_at_the_real_tilt_and_turn():
    # setup tilts 30 and 45 inside a tilt window [20, 60] (neutral 40): posted; the default tilt 0 is never commanded
    cab = {"tilt": {"measured_deg": 20.0, "date": "2026-12-05", "neutral_deg": 40.0}, "turn": CABLE["turn"]}
    stp = _station("DKP750-2 HW", setup_tilts=[30.0, 45.0], cable=cab)
    stp.cable_allowance = dict(ARM)
    q = list(Q_IN)
    recs = [post.Rec("start", {"name": "ps"}), post.Rec("movej", {"q": q, "e1": 30.0, "e2": 0.0}),
            post.Rec("movel", {"q": q, "e1": 45.0, "e2": 10.0}), post.Rec("end")]
    out = program.gate_records(stp, _keyed(stp, recs), allow_no_collisions=True)
    assert [(r.data["e1"], r.data["e2"]) for r in _motions(out)] == [(30.0, 0.0), (45.0, 10.0)]
    recs[2] = post.Rec("movel", {"q": q, "e1": 15.0, "e2": 10.0})
    with pytest.raises(program.PostRefused) as ei:
        program.gate_records(stp, _keyed(stp, recs), allow_no_collisions=True)
    assert "E1 tilt = 15.00" in str(ei.value) and "cable window [20, 60]" in str(ei.value)
    # a fixed tilt of 20 with a turn window [60, 120] (neutral 90): table angles 70 and 100 are posted, 50 is refused
    cab = {"tilt": CABLE["tilt"], "turn": {"measured_deg": 30.0, "date": "2026-12-05", "neutral_deg": 90.0}}
    st = _station("DKP750-2 HW", tilt_deg=20.0, cable=cab)
    st.cable_allowance = dict(ARM)
    out = program.gate_records(st, _keyed(st, _one_axis_style_records((70.0, 100.0))), allow_no_collisions=True)
    assert [(r.data["e1"], r.data["e2"]) for r in _motions(out)] == [(20.0, 70.0), (20.0, 100.0)]
    with pytest.raises(program.PostRefused) as ei:
        program.gate_records(st, _keyed(st, _one_axis_style_records((50.0,))), allow_no_collisions=True)
    # the post validator reads the records on the derived station first (a turntable whose E1 is the table angle,
    # limited to the turn cable window [60, 120]; it runs before the positioner gate since the records are tooled)
    assert "record 2 (movej): E1 at 50.0 deg, outside its limits" in str(ei.value), str(ei.value)


def test_cable_turn_neutral_maps_to_the_table_and_bad_entries_are_refused():
    from lithocam.studio import cell_limits
    turn = {"measured_deg": 30.0, "date": "2026-12-05", "neutral_deg": 90.0}
    st = _station("DKP750-2 HW", cable={"tilt": CABLE["tilt"], "turn": turn})
    assert pp.effective_ranges(st)["a2"] == (60.0, 120.0)
    eff = pp.effective_station(st)
    assert eff.cable_allowance["table"] == {"measured_deg": 30.0, "date": "2026-12-05"}
    assert eff.cable_allowance["table_neutral_deg"] == 90.0 and eff.turntable["e1_limits_deg"] == [60.0, 120.0]
    tab = cell_limits.cable_settings(eff.cable_allowance)                        # crashed before: unknown key neutral_deg
    assert cell_limits.table_window_deg(tab) == (60.0, 120.0)
    # a station table_neutral_deg that differs: no table entry (the gate refuses), never a silent pick of one neutral
    st2 = _station("DKP750-2 HW", cable={"tilt": CABLE["tilt"], "turn": turn})
    st2.cable_allowance = {"table_neutral_deg": 10.0}
    assert "table" not in pp.effective_station(st2).cable_allowance
    # blank or non-string date, non-dict entries: not filled with an error, never a crash
    for bad in ({"measured_deg": 30.0, "date": "   "}, {"measured_deg": 30.0, "date": True}, {"measured_deg": 30.0, "date": 20261205},
                {"measured_deg": 30.0}, "30", 30.0, ["no_cable"]):
        cab = pp.cable_settings({"cable": {"tilt": bad, "turn": CABLE["turn"]}})
        assert cab["missing"] == ["tilt"] and any("positioner cable tilt" in e for e in cab["errors"]), bad
    assert pp.cable_settings({"cable": "none"})["errors"] and pp.cable_settings({"cable": "none"})["missing"] == ["tilt", "turn"]
    bad_turn = _station("DKP750-2 HW", cable={"tilt": CABLE["tilt"], "turn": "30"})
    assert "table" not in (pp.effective_station(bad_turn).cable_allowance or {})       # not mapped: the gate refuses it
    # a neutral far outside the spec range: refused with the reason, no inverted window, the chooser has candidates
    far = _station("DKP750-2 HW", cable={"tilt": {"measured_deg": 30.0, "date": "2026-12-05", "neutral_deg": 500.0},
                                         "turn": CABLE["turn"]})
    cab = pp.cable_settings(far.positioner)
    assert cab["missing"] == ["tilt"] and any("[470, 530]" in e and "outside the spec range [-90, 90]" in e for e in cab["errors"])
    lo, hi = pp.effective_ranges(far)["a1"]
    assert lo <= hi and pp.tilt_candidates(far)
    with pytest.raises(program.PostRefused):
        pp.gate(far, [])


# ---------------------------------------------------------------- fix 4: no-cable neutral, movec, tilt inputs
def test_a_no_cable_turn_with_a_bad_neutral_is_refused_not_a_crash():
    """Audit fix 3, item 7: effective_station did float(neutral_deg) of a no_cable turn entry: None and "bad" raised
    TypeError / ValueError, True became table_neutral_deg 1.0. A given neutral_deg must be a number, also with no cable."""
    for bad in (None, "bad", True, float("nan")):
        turn = {"no_cable": True, "turned_by": "operator", "neutral_deg": bad}
        st = _station("DKP750-2 HW", cable={"tilt": CABLE["tilt"], "turn": turn})
        cab = pp.cable_settings(st.positioner)
        assert cab["missing"] == ["turn"] and any("positioner cable turn: neutral_deg" in e for e in cab["errors"]), bad
        eff = pp.effective_station(st)                                   # no crash; not mapped, the gate refuses
        assert "table" not in (eff.cable_allowance or {}) and "table_neutral_deg" not in (eff.cable_allowance or {}), bad
        with pytest.raises(program.PostRefused) as ei:
            pp.gate(st, [])
        assert "turn" in str(ei.value)
    ok = _station("DKP750-2 HW", cable={"tilt": CABLE["tilt"], "turn": {"no_cable": True, "turned_by": "op", "neutral_deg": 0.0}})
    assert not pp.cable_settings(ok.positioner)["errors"] and pp.effective_station(ok).cable_allowance["table"]["no_cable"] is True
    plain = _station("DKP750-2 HW")                                      # no neutral_deg key with no cable: as before
    assert not pp.cable_settings(plain.positioner)["errors"]


def test_movec_records_carry_both_axes_at_the_end_and_via_points():
    """Audit fix 3, item 4: records_for_post and record_problems looked at movej / movel only; a movec with e1 = 45 and no
    e2 was posted with E1 = 45 (the table angle as the tilt) and no problem reported."""
    st = _station("DKP750-2 HW", tilt_deg=20.0)
    eff = pp.effective_station(st)
    q = list(Q_IN)
    rc = post.Rec("movec", {"q": q, "q_via": q, "e1": 45.0, "e1_via": 30.0})
    out = pp.records_for_post(eff, [rc])
    assert out[0].kind == "movec" and (out[0].data["e1"], out[0].data["e2"]) == (20.0, 45.0)
    assert (out[0].data["e1_via"], out[0].data["e2_via"]) == (20.0, 30.0)
    assert pp.record_problems(st, out) == []
    probs = pp.record_problems(st, [post.Rec("movec", {"q": q, "q_via": q, "e1": 45.0})])
    assert probs and "record 0: E2 turn is missing" in probs[0]
    probs = pp.record_problems(st, [post.Rec("movec", {"q": q, "q_via": q, "e1": 10.0, "e2": 0.0, "e1_via": 10.0})])
    assert probs == ["record 0 via point: E2 turn is missing while the other positioner axis is written"]
    probs = pp.record_problems(st, [post.Rec("movec", {"q": q, "q_via": q, "e1": 10.0, "e2": 0.0, "e1_via": 95.0,
                                                       "e2_via": 0.0})])
    assert probs and "record 0 via point: E1 tilt = 95.00 deg is outside the spec range [-90, 90]" in probs[0]
    with pytest.raises(program.PostRefused):
        program.gate_records(_with_arm(st), _keyed(_with_arm(st), [post.Rec("start", {"name": "c"}), post.Rec("movec", {
            "q": q, "q_via": q, "e1": 10.0, "e2": 0.0, "e1_via": 95.0, "e2_via": 0.0}), post.Rec("end")]),
            allow_no_collisions=True)


def _with_arm(st):
    st.cable_allowance = dict(ARM)
    return st


def test_tilt_and_record_values_that_are_not_numbers_are_refused():
    """Audit fix 3, item 4: tilt_deg = True was taken as 1 deg. A tilt, a setup tilt or a record value must be a finite
    number; it is refused with the reason, never cast."""
    q = list(Q_IN)
    for bad in (True, "20", None, float("nan")):
        with pytest.raises(pz.PositionerRangeError) as ei:
            pp.effective_station(_station("DKP750-2 HW", tilt_deg=bad))
        assert "tilt_deg" in str(ei.value), bad
    assert pp.effective_station(_station("DKP750-2 HW", tilt_deg=20)).positioner["fixed_tilt_deg"] == 20.0
    for bad in (True, "30", float("inf")):
        probs = pp.record_problems(_station("DKP750-2 HW"), [post.Rec("movej", {"q": q, "e1": 0.0, "e2": bad})])
        assert probs and "not a finite number" in probs[0], bad
    for spec in ([0.0, True], [0.0, "30"], "some", []):
        st = _station("DKP750-2 HW", setup_tilts=spec)
        with pytest.raises(ValueError) as ei:
            pp.expand_per_setup(st, None, program.Program("P", [program.Step("setup", {"yaw": 0.0})]), {}, None, None)
        assert "setup_tilts" in str(ei.value), spec


def test_a_bare_motion_is_refused_unless_its_step_declares_axes_hold():
    """Orchestrator ruling (fix 4, a tightening of the fix 3 allowance): a motion with no E1 / E2 on a positioner station
    is refused at the gate; a step that declares "axes": "hold" gets the planned E1 / E2 of the motion before it written."""
    stp = _station("DKP750-2 HW", setup_tilts=[0.0, 30.0])
    stp.cable_allowance = dict(ARM)
    q = list(Q_IN)
    head = [post.Rec("start", {"name": "h"}), post.Rec("movej", {"q": q, "e1": 30.0, "e2": 12.0})]
    with pytest.raises(program.PostRefused) as ei:
        program.gate_records(stp, _keyed(stp, head + [post.Rec("movel", {"q": q}), post.Rec("end")]), allow_no_collisions=True)
    # the post validator refuses the bare motion first now the records are tooled (record 3: the tool record is 1)
    assert "record 3 (movel): E1 given on some motions and not on others" in str(ei.value), str(ei.value)
    # the held linear move carries its TCP pose (a movel without one is refused by the writers, merged post gate rule)
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = np.diag([1.0, -1.0, -1.0]), [1.2, -0.3, 0.6]
    out = program.gate_records(stp, _keyed(stp, head + [post.Rec("movel", {"q": q, "axes": "hold",
                                                                           "pose": pose.tolist()}), post.Rec("end")]),
                               allow_no_collisions=True)
    assert [(r.data["e1"], r.data["e2"]) for r in _motions(out)] == [(30.0, 12.0), (30.0, 12.0)]
    for dialect in ("krl", "rapid"):
        assert post.external_axes(post.write(out, dialect, max_lines=0), dialect, "E2") == pytest.approx([12.0, 12.0])
    with pytest.raises(program.PostRefused) as ei:                         # nothing planned before it to hold
        program.gate_records(stp, _keyed(stp, [post.Rec("start", {"name": "h"}), post.Rec("movej", {"q": q, "axes": "hold"}),
                                            post.Rec("end")]), allow_no_collisions=True)
    assert "record 2: axes hold, but no motion before it" in str(ei.value)    # record 1: the tool (_tooled)
    # a movec carries both axes at its via point too
    probs = pp.record_problems(stp, [post.Rec("movec", {"q": q, "q_via": q, "e1": 30.0, "e2": 12.0})])
    assert probs == ["record 0 via point: E1 tilt is missing", "record 0 via point: E2 turn is missing"]
    held = pp.hold_axes(head + [post.Rec("movec", {"q": q, "q_via": q, "axes": "hold"})])
    assert {k: held[-1].data[k] for k in ("e1", "e2", "e1_via", "e2_via")} == {"e1": 30.0, "e2": 12.0, "e1_via": 30.0,
                                                                               "e2_via": 12.0}
    # the step declares it: a movej / movel step with "axes": "hold" writes it on its record
    ex = program.expand(program.Station(robot="kr120"), program.load_robot("kr120"), program.Program("h", [
        program.Step("movej", {"joints": [0, -90, 90, 0, 30, 0], "axes": "hold"}),
        program.Step("movej", {"joints": [5, -90, 90, 0, 30, 0]})]), {}, None)
    assert [r.data.get("axes") for r in ex.records if r.kind == "movej"] == ["hold", None]


def test_a_movel_step_declaring_axes_hold_writes_it_on_its_record():
    """Audit fix 4, item 3 survivor (program.py: _axes_hold dropped from movel): the movel step writes "axes": "hold" on
    its record as the movej step does, so the gate fills the planned E1 / E2 held."""
    robot = program.load_robot("kr120")
    pose = np.asarray(robot.tcp(np.radians([5.0, -90.0, 90.0, 0.0, 30.0, 0.0]))).tolist()
    ex = program.expand(program.Station(robot="kr120"), robot, program.Program("h", [
        program.Step("movej", {"joints": [0, -90, 90, 0, 30, 0]}),
        program.Step("movel", {"pose": pose, "axes": "hold"}),
        program.Step("movel", {"pose": pose})]), {}, None)
    assert [r.data.get("axes") for r in ex.records if r.kind == "movel"] == ["hold", None]


# ---------------------------------------------------------------- fix 5 ruling: the role of each external axis is declared
POS_ROLES = {"e1": "positioner_tilt", "e2": "positioner_turn"}


def test_the_station_declares_the_role_of_each_external_axis():
    """Orchestrator ruling (fix 5): E2's meaning is declared, never inferred from whether E1 is present. A positioner model
    declares tilt and turn, a turntable driven e1 declares E1, Station.axes states the rest; a conflict or an unknown role
    is an error naming the field."""
    assert program.station_axes(_station("DKP750-2 HW")) == POS_ROLES
    assert program.station_axes(_station("KP2-HV2600 HW")) == POS_ROLES
    tt = program.Station(robot="kr120", turntable={"diameter": 0.8, "height": 0.04, "driven": "e1"})
    assert program.station_axes(tt) == {"e1": "turntable"}
    assert program.station_axes(program.Station(robot="kr120", turntable={"diameter": 0.8, "height": 0.04})) == {}
    assert program.station_axes(program.Station(robot="kr120")) == {}
    tt.axes = {"e2": "extruder"}
    assert program.station_axes(tt) == {"e1": "turntable", "e2": "extruder"}
    st = _station("DKP750-2 HW")
    st.axes = {"e2": "extruder"}
    with pytest.raises(ValueError, match=r"Station\.axes\.e2 = 'extruder', but the station's positioner model makes E2 "
                                         r"the 'positioner_turn' axis"):
        program.station_axes(st)
    for bad, msg in (({"e2": "screw"}, r"Station\.axes\.e2 = 'screw'"), ({"e3": "extruder"}, r"Station\.axes\.e3"),
                     ("extruder", "must be a mapping")):
        with pytest.raises(ValueError, match=msg):
            program.station_axes(program.Station(robot="kr120", axes=bad))
    # the expansion writes the declaration on its start record; a bad one is an error of the plan
    robot = program.load_robot("kr120")
    prog = program.Program("d", [program.Step("movej", {"joints": [0, -90, 90, 0, 30, 0]})])
    ex = program.expand(program.Station(robot="kr120", axes={"e2": "extruder"}), robot, prog, {}, None)
    assert ex.records[0].kind == "start" and ex.records[0].data["axes"] == {"e2": "extruder"}
    assert "axes" not in program.expand(program.Station(robot="kr120"), robot, prog, {}, None).records[0].data
    ex = program.expand(program.Station(robot="kr120", axes={"e2": "screw"}), robot, prog, {}, None)
    assert any("station axes: Station.axes.e2 = 'screw'" in e for e in ex.errors), ex.errors


def test_the_gate_reads_the_declared_roles_and_refuses_an_undeclared_axis():
    """The gate takes the roles from the station: records that carry none get them on their start record, records that
    declare other roles are refused, and an axis the records write with no declared role is refused naming Station.axes."""
    q = list(Q_IN)
    stp = _with_arm(_station("DKP750-2 HW", setup_tilts=[0.0, 30.0]))
    body = [post.Rec("movej", {"q": q, "e1": 30.0, "e2": 12.0}), post.Rec("end")]
    out = program.gate_records(stp, _keyed(stp, [post.Rec("start", {"name": "g"})] + body), allow_no_collisions=True)
    assert out[0].kind == "start" and out[0].data["axes"] == POS_ROLES
    with pytest.raises(program.PostRefused) as ei:
        program.gate_records(stp, _keyed(stp, [post.Rec("start", {"name": "g", "axes": {"e1": "turntable"}})] + body),
                             allow_no_collisions=True)
    assert "declares the external axes {'e1': 'turntable'} and the station" in str(ei.value)
    assert ei.value.place == ("station", {"name": "axes"})
    plain = program.Station(robot="kr120", cable_allowance=dict(ARM))       # no positioner, no turntable, nothing stated
    e2rec = [post.Rec("start", {"name": "g"}), post.Rec("movej", {"q": q, "e2": 25.0}), post.Rec("end")]
    with pytest.raises(program.PostRefused) as ei:
        program.gate_records(plain, _keyed(plain, e2rec), allow_no_collisions=True)
    assert "no role is declared for E2: set Station.axes.e2" in str(ei.value) and ei.value.place == ("station",
                                                                                                    {"name": "axes"})
    plain.axes = {"e2": "extruder"}
    out = program.gate_records(plain, _keyed(plain, e2rec), allow_no_collisions=True)
    assert out[0].data["axes"] == {"e2": "extruder"}
    assert post.external_axes(post.write(out, "krl"), "krl", "E2") == [25.0]
    plain.axes = {"e2": "screw"}
    with pytest.raises(program.PostRefused, match=r"Station\.axes\.e2 = 'screw'"):
        program.gate_records(plain, _keyed(plain, e2rec), allow_no_collisions=True)


def test_the_gate_refuses_a_start_record_axes_that_is_no_mapping_and_a_second_start_record():
    """Positioner fix 5 audit, item 1: _gate_axes took dict() of the start record's axes, so "extruder" raised a raw
    ValueError (no reason, no place); and it read the first start record only, so a second one with other roles passed
    the gate. Both are refused by the gate with the reason."""
    q = list(Q_IN)
    plain = program.Station(robot="kr120", cable_allowance=dict(ARM), axes={"e2": "extruder"})
    body = [post.Rec("movej", {"q": q, "e2": 25.0}), post.Rec("end")]
    for bad, msg in (("extruder", "the start record's axes must be a mapping"),
                     (["e2", "extruder"], "the start record's axes must be a mapping"),
                     ({"e2": "screw"}, r"the start record's axes\.e2 = 'screw'")):
        with pytest.raises(program.PostRefused, match=msg) as ei:
            program.gate_records(plain, _keyed(plain, [post.Rec("start", {"name": "g", "axes": bad})] + body),
                                 allow_no_collisions=True)
        assert type(ei.value) is program.PostRefused and ei.value.place == ("station", {"name": "axes"}), bad
    two = [post.Rec("start", {"name": "g"}), body[0], post.Rec("start", {"name": "h", "axes": {"e1": "turntable"}}),
           post.Rec("movej", {"q": q, "e2": 30.0}), post.Rec("end")]   # no E1 without a table (paged C2 refuses it first)
    # records 0 and 3: the tool record (_tooled) follows the first start record
    with pytest.raises(program.PostRefused, match=r"the program has 2 start records \(records 0, 3\)"):
        program.gate_records(plain, _keyed(plain, two), allow_no_collisions=True)
    # a start record not first (fix 7: the message reports what the records hold, one start record at record 1, not the
    # two that counting after the gate's own start record gave)
    # (the tool record of _tooled opens a stream that does not start with its start record)
    with pytest.raises(program.PostRefused, match=r"the program's one start record is record 2, not the first "
                                                  r"\(record 0 is a tool\)"):
        program.gate_records(plain, _keyed(plain, body[:1] + [post.Rec("start", {"name": "h"})] + body[1:]),
                             allow_no_collisions=True)
    with pytest.raises(program.PostRefused, match=r"the program has 2 start records \(records 2, 3\)"):
        program.gate_records(plain, _keyed(plain, body[:1] + [post.Rec("start", {"name": "h"})] * 2 + body[1:]),
                             allow_no_collisions=True)
    out = program.gate_records(plain, _keyed(plain, [post.Rec("start", {"name": "g", "axes": {"e2": "extruder"}})] + body),
                               allow_no_collisions=True)
    assert [r.kind for r in out].count("start") == 1 and out[0].data["axes"] == {"e2": "extruder"}


# ---------------------------------------------------------------- fix 6: the extruder's E2 values
def test_extruder_e2_values_that_are_not_finite_numbers_are_refused():
    """Positioner fix 5 audit, item 1 (survivor post.py: the value check of an axis with an unplanned role dropped): the
    extruder's E2 is not a planned role, so its values are checked by the second term of the loop. A bool, a NaN, an inf
    or a string is refused, by external_axis_problems and by the KRL and RAPID posts."""
    q = list(Q_IN)
    ax = {"e2": "extruder"}
    ok = [post.Rec("movej", {"q": q, "e2": 10.0}), post.Rec("movel", {"q": q, "e2": 25.0})]
    assert post.external_axis_problems(ok, ax) == []
    for bad in (True, np.bool_(True), float("nan"), float("inf"), "25.0"):
        for kind in ("movej", "movel"):
            recs = [ok[0], post.Rec(kind, {"q": q, "e2": bad})]
            probs = post.external_axis_problems(recs, ax)
            assert probs == ["record 1 ({}): E2 = {!r} is not a finite number of degrees".format(kind, bad)], (bad, kind)
        recs = [post.Rec("start", {"name": "x", "axes": ax}), ok[0], post.Rec("movel", {"q": q, "e2": bad}), post.Rec("end")]
        for dialect in ("krl", "rapid"):
            with pytest.raises(ValueError, match="is not a finite number of degrees"):
                post.write(recs, dialect, max_lines=0)
