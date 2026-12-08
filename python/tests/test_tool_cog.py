# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Centre of gravity and inertia of the tool in KRL $LOAD and RAPID tooldata (H2, 2026-11-16)."""
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import post  # noqa: E402
from lithocam.studio import api, cog, program, spindles  # noqa: E402

TOOL = SimpleNamespace(id="T", diameter=10.0, flute_length=20.0, shank_diameter=10.0, stickout=30.0, kind="ball_end_mill")


def _frame(z):
    F = np.eye(4)
    F[2, 3] = z
    return F


def _two(masses=(8.0, 2.0)):
    """A: d 100, 200 long from z 0; B: d 40, 100 long from z 200 (mm)."""
    return [("A", 100.0, 200.0, _frame(0.0), masses[0]), ("B", 40.0, 100.0, _frame(200.0), masses[1])]


def _sp(**kw):
    base = dict(id="two", name="two cylinders", plate_thickness=0.0, plate_diameter=0.0, body_diameter=100.0,
                body_length=200.0, nose_diameter=40.0, nose_length=100.0)
    base.update(kw)
    return spindles.Spindle(**base)


# ---------------------------------------------------------------- the hand-checked two-cylinder case
def test_two_cylinders_hand_checked_centre_of_gravity_and_inertia():
    M, c, J = cog.combine(_two())
    assert M == 10.0
    # (8 * 100 + 2 * 250) / 10 = 130 mm along z
    assert c == pytest.approx([0.0, 0.0, 130.0], abs=1e-9)
    # axial: 8 * 0.05^2 / 2 + 2 * 0.02^2 / 2 = 0.0104 kg m2
    assert J[2, 2] == pytest.approx(0.0104, rel=1e-9)
    # transverse: A 8 (3 * 0.05^2 + 0.2^2) / 12 + 8 * 0.03^2  +  B 2 (3 * 0.02^2 + 0.1^2) / 12 + 2 * 0.12^2
    hand = 8 * (3 * 0.05 ** 2 + 0.2 ** 2) / 12 + 8 * 0.03 ** 2 + 2 * (3 * 0.02 ** 2 + 0.1 ** 2) / 12 + 2 * 0.12 ** 2
    assert hand == pytest.approx(0.069533, abs=1e-6)
    assert J[0, 0] == pytest.approx(hand, rel=1e-9) and J[1, 1] == pytest.approx(hand, rel=1e-9)
    assert np.max(np.abs(J - np.diag(np.diag(J)))) < 1e-12


def test_per_body_masses_give_the_computed_case_and_the_inertia():
    sp = _sp(body_masses_kg={"body": 8.0, "nose": 2.0})
    pl = cog.tool_payload(sp, TOOL, 30.0)
    assert pl["cog_case"] == "per-body masses" and pl["mass"] == pytest.approx(10.0)
    assert pl["cog"] == pytest.approx([0.0, 0.0, 130.0], abs=1e-9)
    assert pl["inertia"][2] == pytest.approx(0.0104, rel=1e-9) and pl["inertia"][0] == pytest.approx(0.069533, abs=1e-6)
    assert "computed from per-body masses" in pl["cog_text"] and "cutter not in the load" in pl["cog_text"]
    assert "cylinder estimate" in pl["inertia_text"]


def test_a_total_only_is_shared_by_volume_and_says_so():
    sp = _sp(mass_kg=10.0)
    pl = cog.tool_payload(sp, TOOL, 30.0)
    v1, v2 = 100.0 ** 2 * 200.0, 40.0 ** 2 * 100.0
    want = (100.0 * v1 + 250.0 * v2) / (v1 + v2)                    # 111.111 mm
    assert pl["cog_case"] == "volume share" and pl["mass"] == pytest.approx(10.0)
    assert pl["cog"][2] == pytest.approx(want, rel=1e-9) and want == pytest.approx(111.111, abs=1e-3)
    assert "volume" in pl["cog_text"] and "uniform density" in pl["cog_text"]
    assert pl["inertia"] is None and pl["inertia_text"] == ""        # inertia stays the controller-neutral default


def test_mixed_data_uses_given_masses_and_shares_the_rest_by_volume():
    sp = _sp(mass_kg=10.0, body_masses_kg={"nose": 2.0})             # the body gets the remaining 8 kg
    pl = cog.tool_payload(sp, TOOL, 30.0)
    assert pl["cog_case"] == "volume share" and pl["cog"][2] == pytest.approx(130.0, abs=1e-9)


def test_cutter_and_holder_with_their_own_masses_move_the_centre():
    sp = _sp(body_masses_kg={"body": 8.0, "nose": 2.0})
    base = cog.tool_payload(sp, TOOL, 30.0)
    pl = cog.tool_payload(sp, TOOL, 30.0, ext_mm=50.0, cutter_mass=0.5, holder_mass=1.0)
    assert pl["mass"] == pytest.approx(base["mass"] + 1.5)
    assert pl["cog"][2] > base["cog"][2]
    assert "holder" in pl["cog_text"]


def test_a_stated_spindle_cog_is_used():
    sp = _sp(mass_kg=10.0, cog_mm=(1.0, 2.0, 150.0))
    pl = cog.tool_payload(sp, TOOL, 30.0)
    assert pl["cog_case"] == "stated" and pl["cog"] == pytest.approx([1.0, 2.0, 150.0])


def test_nothing_is_invented_when_no_mass_is_known():
    assert cog.tool_payload(_sp(), TOOL, 30.0) == {"mass": None}
    assert cog.tool_payload(_sp(body_masses_kg={"body": 8.0}), TOOL, 30.0) == {"mass": None}   # nose has none, no total
    assert spindles.Spindle("x", "x").cog_mm is None and spindles.Spindle("x", "x").body_masses_kg is None
    assert all(p.cog_mm is None and p.body_masses_kg is None for p in spindles.PRESETS.values())


def test_a_bad_stated_tool_load_datum_makes_the_payload_not_known():
    """Wiresaw fixes 8, finding 2 (audit of round 7): tool_payload took mass_kg True as 1 kg and inf as a mass, a
    cog_mm (0, 0, NaN) or (True, False, 100) as stated, and raised a raw OverflowError on 10**400. It now uses realnum:
    a stated datum that is present but not a value makes the payload not known ({"mass": None} with the reason), never
    a fall back to another case; the post then refuses (ruling D10). None and 0 stay "not entered"."""
    nan, inf, big = float("nan"), float("inf"), 10 ** 400
    ok = cog.tool_payload(_sp(mass_kg=10.0, cog_mm=(0.0, 0.0, 150.0)), TOOL, 30.0)              # controls
    assert ok["mass"] == 10.0 and ok["cog_case"] == "stated"
    for m in (np.int64(10), np.float32(10.0)):
        assert cog.tool_payload(_sp(mass_kg=m, cog_mm=(0.0, 0.0, 150.0)), TOOL, 30.0)["mass"] == 10.0, m
    assert cog.tool_payload(_sp(mass_kg=10.0, cog_mm=np.array([0.0, 0.0, 150.0])), TOOL, 30.0)["cog_case"] == "stated"
    assert cog.tool_payload(_sp(mass_kg=0.0, body_masses_kg={"body": 8.0, "nose": 2.0}), TOOL, 30.0)["mass"] == 10.0
    cases = [dict(mass_kg=v, cog_mm=(0.0, 0.0, 150.0)) for v in (True, np.bool_(True), inf, nan, -10.0, big, "10")]
    cases += [dict(mass_kg=10.0, cog_mm=c) for c in ((0, 0, nan), (True, False, 100), (0, 0, big), (0, 0), "abc",
                                                     (0, 0, inf), ("0", 0, 100))]
    cases += [dict(body_masses_kg={"body": v, "nose": 2.0}) for v in (True, inf, nan, -8.0, big, "8")]
    cases += [dict(mass_kg=10.0, body_masses_kg={"nose": inf})]
    for kw in cases:
        pl = cog.tool_payload(_sp(**kw), TOOL, 30.0)                    # never a raw error
        assert pl["mass"] is None and "not used" in pl["mass_text"], (kw, pl)
        assert post.payload(pl)[0] is None, kw
    for kw in (dict(cutter_mass=v) for v in (True, inf, nan, -1.0, big)):
        pl = cog.tool_payload(_sp(body_masses_kg={"body": 8.0, "nose": 2.0}), TOOL, 30.0, **kw)
        assert pl["mass"] is None and "cutter" in pl["mass_text"], (kw, pl)
    pl = cog.tool_payload(_sp(body_masses_kg={"body": 8.0, "nose": 2.0}), TOOL, 30.0, ext_mm=50.0, holder_mass=nan)
    assert pl["mass"] is None and "holder" in pl["mass_text"], pl
    pl = cog.tool_payload(_sp(body_masses_kg={"body": 1e308, "nose": 1e308}), TOOL, 30.0)   # finite, overflows
    assert pl["mass"] is None and "overflows" in pl["mass_text"], pl
    with pytest.raises(ValueError, match="not known.*overflows a float"):   # the KRL post refuses it, with the reason
        _krl(pl)


# ---------------------------------------------------------------- the placeholder path
def test_side_mounted_spindle_without_body_sizes_gets_the_placeholder():
    sp = spindles.Spindle("side", "side mount", mass_kg=12.0, tcp_flange=(100.0, 0.0, 300.0, 0.0, 0.0, 0.0))
    pl = cog.tool_payload(sp, TOOL, 40.0)
    tcp = np.array([100.0, 0.0, 340.0])                              # the TCP in the flange frame, mm
    half = np.linalg.norm(tcp) / 2.0
    assert pl["cog_case"] == "placeholder" and pl["mass"] == pytest.approx(12.0)
    assert pl["cog"] == pytest.approx([100.0, 0.0, 340.0 - half], abs=1e-6)
    assert "estimate on the tool axis at half the stack length from the flange" in pl["cog_text"]
    assert pl["inertia"] is None


def test_a_coaxial_placeholder_is_on_the_flange_axis_at_half_the_stack():
    T = np.eye(4)
    T[2, 3] = 0.4
    assert cog.placeholder_cog(T) == pytest.approx([0.0, 0.0, 200.0])


def test_masses_that_contradict_the_total_are_not_known():
    """Wiresaw fixes 9, finding 5 (audit of round 8; tightened from "fall back to the placeholder"): body masses that
    reach or pass the stated total while a body has none (body 6 or 20 kg, total 5 or 10 kg; body 10 = total 10)
    contradict each other: mass None with the reason, never a placeholder at the stated total. The KRL post refuses it
    with the reason. Control: body 2 kg of a 10 kg total shares the rest by volume."""
    for kw in (dict(mass_kg=5.0, body_masses_kg={"body": 6.0}), dict(mass_kg=10.0, body_masses_kg={"body": 20.0}),
               dict(mass_kg=10.0, body_masses_kg={"body": 10.0})):
        pl = cog.tool_payload(_sp(**kw), TOOL, 30.0)
        assert pl["mass"] is None and "cog_case" not in pl and "contradict" in pl["mass_text"], (kw, pl)
        assert "nose has no mass" in pl["mass_text"] and post.payload(pl)[0] is None
        with pytest.raises(ValueError, match="contradict"):
            _krl(pl)
    assert cog.tool_payload(_sp(mass_kg=10.0, body_masses_kg={"body": 2.0}), TOOL, 30.0)["cog_case"] == "volume share"


def test_a_spindle_cog_that_is_no_sequence_reloads_and_is_refused():
    """Wiresaw fixes 9, finding 4: Station.spindle {"cog_mm": 123} raised a raw TypeError in spindles.from_dict at
    reload. It is kept as written and tool_payload refuses it with the reason (the payload is not known). Control: a
    list reloads as a tuple and is stated."""
    for c in (123, 1.5, True, "abc", {"x": 1}):
        sp = spindles.from_dict(dict(spindles.to_dict(_sp(mass_kg=10.0)), cog_mm=c))       # never a raw error
        pl = cog.tool_payload(sp, TOOL, 30.0)
        assert pl["mass"] is None and "cog_mm" in pl["mass_text"], (c, pl)
    st = program.Station(robot="kr120", spindle=dict(spindles.to_dict(_sp(mass_kg=10.0)), cog_mm=123))
    st2 = program.Station.from_json(st.to_json())
    assert cog.tool_payload(st2.spindle_model(), TOOL, 30.0)["mass"] is None
    sp = spindles.from_dict(dict(spindles.to_dict(_sp(mass_kg=10.0)), cog_mm=[0.0, 0.0, 150.0]))     # control
    assert sp.cog_mm == (0.0, 0.0, 150.0) and cog.tool_payload(sp, TOOL, 30.0)["cog_case"] == "stated"


# ---------------------------------------------------------------- what is posted
def _krl(rec_data, **opt):
    recs = [post.Rec("start", {"name": "p"}), post.Rec("tool", dict({"id": "T1", "tcp": np.eye(4).tolist()}, **rec_data)),
            post.Rec("end")]
    return post.write(recs, "krl", **opt)


def test_krl_posts_computed_cog_inertia_and_the_header_text():
    pl = cog.tool_payload(_sp(body_masses_kg={"body": 8.0, "nose": 2.0}), TOOL, 30.0)
    warn = []
    t = _krl(pl, warnings=warn)
    assert "$LOAD = {M 10.000, CM {X 0.000, Y 0.000, Z 130.000" in t
    assert "J {X 0.0695, Y 0.0695, Z 0.0104}" in t
    assert "; centre of gravity of tool T1: computed from per-body masses" in t and "PLACEHOLDER" not in t
    assert "; inertia of tool T1: cylinder estimate" in t and warn == []


def test_krl_volume_share_posts_the_cog_and_marks_only_the_inertia():
    pl = cog.tool_payload(_sp(mass_kg=10.0), TOOL, 30.0)
    t = _krl(pl)
    assert "CM {X 0.000, Y 0.000, Z 111.111" in t and "centre of gravity of tool T1: computed by volume share" in t
    assert "PLACEHOLDER: centre of gravity" not in t
    assert "PLACEHOLDER: inertia of tool T1 unknown, posted as a point mass (controller-neutral default)" in t


def test_a_placeholder_cog_is_refused_until_acknowledged_and_then_marked():
    pl = cog.tool_payload(spindles.Spindle("side", "s", mass_kg=12.0, tcp_flange=(100.0, 0.0, 300.0, 0, 0, 0)), TOOL, 40.0)
    with pytest.raises(ValueError, match="PLACEHOLDER estimate"):
        _krl(pl)
    warn = []
    t = _krl(pl, allow_placeholder_cog=True, warnings=warn)
    assert "PLACEHOLDER: centre of gravity of tool T1: the spindle's body sizes are not known: estimate on the tool " \
           "axis at half the stack length from the flange" in t
    assert any("PLACEHOLDER: centre of gravity" in w for w in warn)
    recs = [post.Rec("start", {"name": "p"}), post.Rec("tool", dict({"id": "T1", "tcp": np.eye(4).tolist()}, **pl)),
            post.Rec("end")]
    with pytest.raises(ValueError, match="PLACEHOLDER estimate"):
        post.write(recs, "rapid")
    r = post.write(recs, "rapid", allow_placeholder_cog=True)
    assert "! PLACEHOLDER: centre of gravity of tool T1" in r and "PERS tooldata t_T1" in r
    assert program.placeholder_cog_tools(recs) == ["T1"]


def test_rapid_posts_cog_and_inertia_of_the_computed_case():
    pl = cog.tool_payload(_sp(body_masses_kg={"body": 8.0, "nose": 2.0}), TOOL, 30.0)
    recs = [post.Rec("start", {"name": "p"}), post.Rec("tool", dict({"id": "T1", "tcp": np.eye(4).tolist()}, **pl)),
            post.Rec("end")]
    t = post.write(recs, "rapid")
    assert "[10.000, [0.000, 0.000, 130.000], [1, 0, 0, 0], 0.0695, 0.0695, 0.0104]" in t
    assert "PLACEHOLDER" not in t


def test_records_without_a_case_keep_the_old_behaviour():
    t = _krl({"mass": 5.0})
    assert "PLACEHOLDER: centre of gravity of tool T1 unknown: set it on the controller" in t


# ---------------------------------------------------------------- the station posts it
def test_the_expansion_posts_the_computed_cog_of_the_example_spindle(tmp_path):
    from test_post_gate import _dome_session
    s = _dome_session(tmp_path, "kr120")
    r = s.simulate("Main")
    tool = next(x for x in r.expansion.records if x.kind == "tool" and x.data.get("mass"))
    assert tool.data["mass"] == pytest.approx(25.0) and tool.data["cog_case"] == "volume share"
    assert 0.0 < tool.data["cog"][2] < 600.0
    text = s.post("Main", "krl", allow_no_collisions=True, collisions=False)
    assert "centre of gravity of tool W7: computed by volume share" in text and "$LOAD = {M 25.000" in text


def test_the_extension_and_tool_masses_from_the_tool_table(tmp_path):
    csv = tmp_path / "t.csv"
    csv.write_text("id,name,kind,material,diameter,flute_length,shank_diameter,stickout,mass_kg,holder_mass_kg\n"
                   "W7,x,ball_end_mill,carbide,10,20,10,30,0.2,1.5\n", encoding="utf-8")
    assert cog.tool_mass_columns(str(csv)) == {"W7": {"mass_kg": 0.2, "holder_mass_kg": 1.5}}
    assert cog.tool_mass_columns("") == {} and cog.tool_mass_columns(str(tmp_path / "none.csv")) == {}
    # wiresaw fixes 8, finding 2: a bad cell is kept and refused by tool_payload, never dropped as "no mass stated";
    # an empty cell or 0 is not entered
    csv.write_text("id,name,kind,material,diameter,flute_length,shank_diameter,stickout,mass_kg,holder_mass_kg\n"
                   "A,x,ball_end_mill,carbide,10,20,10,30,abc,0\nB,x,ball_end_mill,carbide,10,20,10,30,-0.2,\n"
                   "C,x,ball_end_mill,carbide,10,20,10,30,nan,inf\n", encoding="utf-8")
    cols = cog.tool_mass_columns(str(csv))
    assert cols["A"] == {"mass_kg": "abc"} and cols["B"] == {"mass_kg": -0.2} and set(cols["C"]) == {
        "mass_kg", "holder_mass_kg"}
    sp = _sp(body_masses_kg={"body": 8.0, "nose": 2.0})
    for tid in ("A", "B", "C"):
        pl = cog.tool_payload(sp, TOOL, 30.0, ext_mm=50.0, cutter_mass=cols[tid].get("mass_kg"),
                              holder_mass=cols[tid].get("holder_mass_kg"))
        assert pl["mass"] is None and "not used" in pl["mass_text"], (tid, pl)
    # wiresaw fixes 9, finding 5: "1e-400" reads as 0.0 but is no 0: a bad value, kept and refused; a written zero
    # ("0", "0.0", "-0", "0e5") stays not entered
    csv.write_text("id,name,kind,material,diameter,flute_length,shank_diameter,stickout,mass_kg,holder_mass_kg\n"
                   "D,x,ball_end_mill,carbide,10,20,10,30,1e-400,0e5\nE,x,ball_end_mill,carbide,10,20,10,30,-0,0.0\n",
                   encoding="utf-8")
    cols = cog.tool_mass_columns(str(csv))
    assert cols == {"D": {"mass_kg": "1e-400"}}, cols
    pl = cog.tool_payload(sp, TOOL, 30.0, cutter_mass=cols["D"]["mass_kg"])
    assert pl["mass"] is None and "'1e-400'" in pl["mass_text"], pl
