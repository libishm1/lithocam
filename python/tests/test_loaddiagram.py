"""Load diagrams (lithocam.loaddiagram) and the studio load checks (lithocam.studio.load_check): curve interpolation, the
KR 120 payload diagram with the bow v3 numbers, the 1 m granite block on the DKP750-2 HW (refused) and on the KP2-HV2600
HW (accepted), missing inputs, unknown limits reported as not checked. Densities and fixture values here are EXAMPLE
numbers of the test, not defaults of lithocam."""
import math

import pytest
np = pytest.importorskip("numpy")
from lithocam import loaddiagram as ld  # noqa: E402
from lithocam.studio import load_check, program  # noqa: E402

# bow v3 (end-effector library, not on this branch): mass 98.11 kg, CoG Lz 426.3 mm, Lxy 112.6 mm (flange frame)
BOW = dict(mass=98.11, cog=(112.6, 0.0, 426.3))


def box_mesh(sx, sy, sz, z0=0.0):
    """Closed box, mm, x and y centred on 0, z from z0 to z0 + sz."""
    x, y = sx / 2, sy / 2
    V = np.array([[sx_, sy_, z] for z in (z0, z0 + sz) for sy_ in (-y, y) for sx_ in (-x, x)], float)
    quad = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    F = np.array([t for q in quad for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))])
    return V, F


def _block_station(model, **load):
    L = {"density_kg_m3": 2700.0, "fixture_mass_kg": 50.0, "fixture_thickness_mm": 100.0}   # EXAMPLE values
    L.update(load)
    return program.Station(robot="kr120", positioner={"model": model, "driven": "e1e2", "load": L})


# ---------------------------------------------------------------- curves
def test_curve_interpolation_flat_linear_and_beyond():
    cv = ld.SPECS["kp2_hv2600_hw"].axial
    assert cv.limit(0) == 2600 and cv.limit(350) == 2600           # flat up to the first point
    assert cv.limit(470) == pytest.approx(2000)
    assert cv.limit(535) == pytest.approx(1775)                    # halfway 470 -> 600 (2000 -> 1550)
    assert cv.limit(900) == pytest.approx(1000)
    assert cv.limit(901) is None                                   # beyond the figure
    assert cv.inverse(1775) == pytest.approx(535)
    assert cv.inverse(2700) is None and cv.inverse(900) is None    # outside the mass range of the points


def test_kr120_diagram_points_and_allowed_mass():
    assert ld.allowed_mass("kr120", (113.0, 0.0, 404.0)) == pytest.approx(110.0)
    assert ld.allowed_mass("kr120", (113.0, 0.0, 468.0)) == pytest.approx(100.0)
    assert ld.allowed_mass("kr120", (113.0, 0.0, 436.0)) == pytest.approx(105.0)
    assert ld.allowed_mass("kr120", (113.0, 0.0, 600.0)) is None   # beyond the digitised Lz


# ---------------------------------------------------------------- robot payload
def test_bow_v3_passes_the_kr120_diagram_with_its_margin():
    r = ld.check("KR 120 R2500 pro", BOW["mass"], BOW["cog"])
    assert r.accepted and r.status == "pass, not all checked"
    ax = [i for i in r.items if i.name == "axial curve"][0]
    assert ax.limit == pytest.approx(106.5, abs=0.1)               # between the 110 kg (404 mm) and 100 kg (468 mm) edges
    assert ax.margin == pytest.approx(8.4, abs=0.2)                # about 8.5 kg, thin against the +/-5 % reading
    assert any(i.name == "inertia" and "KUKA Load" in i.text for i in r.not_checked)


def test_kr120_refuses_overweight_and_far_cog_and_does_not_guess_other_lxy():
    assert ld.check("kr120", 121.0, (50.0, 0.0, 100.0)).refused                  # above the rated payload
    assert ld.check("kr120", 98.11, (112.6, 0.0, 500.0)).refused                 # allowed 96.1 kg at 500 mm (100 kg at 468, 90 kg at 550)
    far = ld.check("kr120", 98.11, (300.0, 0.0, 300.0))                          # Lz edge known at Lxy 113 only
    assert any(i.name == "axial curve" and i.state == "not checked" for i in far.items)
    assert far.accepted and far.status == "pass, not all checked"
    beyond = ld.check("kr120", 85.0, (113.0, 0.0, 600.0))
    assert any(i.name == "axial curve" and i.state == "not checked" for i in beyond.items)


def test_missing_inputs_are_not_a_pass():
    r = ld.check("kr120", None, None)
    assert r.status == "not filled" and not r.accepted and "mass" in r.missing
    assert ld.check("kr120", 90.0, None).status == "not filled"


# ---------------------------------------------------------------- mesh mass
def test_mesh_mass_properties_box():
    V, F = box_mesh(500, 500, 1000)
    mp = ld.mesh_mass_properties(V, F, 2700.0)
    assert mp["mass_kg"] == pytest.approx(675.0)
    assert np.allclose(mp["cog_mm"], [0, 0, 500], atol=1e-6)
    Ic = np.array(mp["inertia_cog_kgm2"])
    assert Ic[2, 2] == pytest.approx(675 / 12 * (0.25 + 0.25))
    assert Ic[0, 0] == pytest.approx(675 / 12 * (0.25 + 1.0))
    # inward normals give the same answer
    mp2 = ld.mesh_mass_properties(V, F[:, ::-1], 2700.0)
    assert mp2["mass_kg"] == pytest.approx(675.0)
    # about the faceplate-side tilt axis 150 mm below the faceplate (parallel axis theorem)
    I = ld.inertia_about_axis(Ic, 675.0, (0, 0, 600.0), (1, 0, 0), (0, 0, -150.0))
    assert I == pytest.approx(675 / 12 * (0.25 + 1.0) + 675 * 0.75 ** 2)


# ---------------------------------------------------------------- the 1 m granite block on the positioners
def test_one_metre_granite_block_refused_on_dkp750_and_accepted_on_kp2_hv2600():
    mesh = box_mesh(500, 500, 1000)                   # 0.5 x 0.5 x 1.0 m, 2,700 kg/m3 EXAMPLE, 0.1 m fixture EXAMPLE
    dkp = load_check.positioner_load(_block_station("DKP750-2 HW"), mesh)
    assert dkp.refused and dkp.status == "refuse"
    txt = " ".join(dkp.lines())
    assert "Lx 562 mm" in txt and "nominal" in txt                                # the numbers are in the refusal
    assert [i for i in dkp.items if i.name == "inertia tilt"][0].state == "refuse"   # 567 kgm2 about A1 against 225
    kp2 = load_check.positioner_load(_block_station("KP2-HV2600 HW"), mesh)
    assert kp2.accepted and kp2.refused is False
    assert kp2.mass_kg == pytest.approx(725.0)                                    # 675 stone + 50 fixture
    assert kp2.cog_mm[2] == pytest.approx((675 * 600 + 50 * 50) / 725)            # 100 fixture + 500 half height
    ax = [i for i in kp2.items if i.name == "axial curve"][0]
    assert ax.limit == pytest.approx(2000 - 450 * (562.07 - 470) / 130, abs=0.5)  # a2 = 562.1 mm: 1,681 kg allowed
    assert ax.margin == pytest.approx(ax.limit - 725.0)
    turn = [i for i in kp2.items if i.name == "inertia turn"][0]
    assert turn.state == "pass" and turn.value < 700
    assert any(i.name == "inertia tilt" for i in kp2.not_checked)                 # no A1 inertia limit published: not checked


def test_positioner_not_filled_without_density_fixture_or_mesh():
    mesh = box_mesh(500, 500, 1000)
    r = load_check.positioner_load(_block_station("KP2-HV2600 HW", density_kg_m3=None), mesh)
    assert r.status == "not filled" and any("density" in m for m in r.missing)
    r = load_check.positioner_load(_block_station("KP2-HV2600 HW", fixture_mass_kg=None, fixture_thickness_mm=None), mesh)
    assert r.status == "not filled" and len(r.missing) == 2
    r = load_check.positioner_load(_block_station("KP2-HV2600 HW"), None)         # no part file on the station
    assert r.status == "not filled" and any("mesh" in m for m in r.missing)
    errs, _ = load_check.station_load_checks(_block_station("KP2-HV2600 HW", density_kg_m3=None))
    assert errs and "not filled" in errs[0]


def test_tilt_range_and_dkp_torque():
    mesh = box_mesh(500, 500, 1000)
    assert load_check.positioner_load(_block_station("KP2-HV2600 HW", tilt_deg=-10.0), mesh).refused   # range 0..120
    assert load_check.positioner_load(_block_station("KP2-HV2600 HW", tilt_deg=100.0), mesh).accepted
    # DKP: a light part inside the nominal distances passes; its A2 torque is m g Lyz sin(tilt)
    small = box_mesh(100, 100, 100)                    # 27 kg
    r = load_check.positioner_load(_block_station("DKP750-2 HW", fixture_mass_kg=3.0, fixture_thickness_mm=20.0,
                                                  tilt_deg=90.0), small)
    assert r.accepted, r.lines()
    assert [i for i in r.items if i.name == "turn torque"][0].state == "pass"
    assert any(i.name == "inertia tilt" and i.state == "pass" for i in r.items)    # inertia limits 225 / 100 are checked


def test_one_axis_stations_are_untouched():
    st = program.Station(robot="kr120", turntable={"diameter": 0.8, "height": 0.04, "driven": "e1"})
    assert st.positioner is None
    assert load_check.station_load_checks(st) == ([], [])
    assert load_check.positioner_load(st) is None and load_check.robot_payload(st) is None


def test_positioner_problems():
    st = program.Station(robot="kr120", positioner={"model": "nope"})
    assert load_check.positioner_problems(st)[0]
    st = program.Station(robot="kr120", positioner={"model": "DKP750-2 HW"}, turntable={"diameter": 0.8, "height": 0.04})
    e, w = load_check.positioner_problems(st)
    assert any("both a turntable and a positioner" in x for x in e) and any("EXAMPLE" in x for x in w)


# ---------------------------------------------------------------- audit wave 2, B8
def _shifted_box(dx, sx=500, sy=500, sz=1000):
    V, F = box_mesh(sx, sy, sz)
    V[:, 0] += dx
    return V, F


def test_off_axis_stone_is_refused_on_the_radial_curve():
    """KP2: 675 kg stone 800 mm off the axis + 400 kg fixture on it: the CoG is 502 mm off the turn axis, the a1 curve allows
    about 778 kg there and the load is 1,075 kg."""
    st = _block_station("KP2-HV2600 HW", fixture_mass_kg=400.0)
    r = load_check.positioner_load(st, _shifted_box(800.0))
    radial = [i for i in r.items if i.name == "radial curve"][0]
    a1 = 675.0 * 800.0 / 1075.0
    assert radial.state == "refuse" and radial.limit == pytest.approx(1000 + (600 - 1000) * (a1 - 380) / 220, abs=0.5)
    assert r.refused and r.cog_mm[0] == pytest.approx(a1)
    centred = load_check.positioner_load(st, box_mesh(500, 500, 1000))
    assert [i for i in centred.items if i.name == "radial curve"][0].state == "pass"


def test_dkp_turn_torque_refuses_above_920_nm():
    """DKP tilted 90 deg: 675 kg stone + 10 kg fixture, CoG 148 mm off the turn axis: m g a1 = 994 Nm against 920 Nm."""
    st = _block_station("DKP750-2 HW", fixture_mass_kg=10.0, fixture_thickness_mm=20.0, tilt_deg=90.0)
    r = load_check.positioner_load(st, _shifted_box(150.0))
    tq = [i for i in r.items if i.name == "turn torque"][0]
    a1 = 675.0 * 150.0 / 685.0 / 1000.0
    assert tq.state == "refuse" and tq.value == pytest.approx(685.0 * 9.81 * a1, rel=1e-6) and tq.value > 920.0
    light = _block_station("DKP750-2 HW", fixture_mass_kg=10.0, fixture_thickness_mm=20.0, tilt_deg=90.0, density_kg_m3=1000.0)
    ok = load_check.positioner_load(light, _shifted_box(150.0))
    assert [i for i in ok.items if i.name == "turn torque"][0].state == "pass"
    level = _block_station("DKP750-2 HW", fixture_mass_kg=10.0, fixture_thickness_mm=20.0, tilt_deg=0.0)
    assert [i for i in load_check.positioner_load(level, _shifted_box(150.0)).items if i.name == "turn torque"][0].value == pytest.approx(0.0, abs=1e-9)

def test_fixture_mass_is_in_the_inertia():
    mesh = box_mesh(500, 500, 1000)
    a = load_check.positioner_load(_block_station("DKP750-2 HW", fixture_mass_kg=10.0), mesh)
    b = load_check.positioner_load(_block_station("DKP750-2 HW", fixture_mass_kg=110.0), mesh)
    ta = [i for i in a.items if i.name == "inertia tilt"][0].value
    tb = [i for i in b.items if i.name == "inertia tilt"][0].value
    d = (100.0 / 2 + 258.1) / 1000.0                                   # fixture mid thickness to the tilt axis, m
    assert tb - ta == pytest.approx(100.0 * d * d, rel=1e-6)            # the 100 kg of extra fixture, parallel axis
    turn_a = [i for i in a.items if i.name == "inertia turn"][0].value
    turn_b = [i for i in b.items if i.name == "inertia turn"][0].value
    assert turn_b == pytest.approx(turn_a)                              # on the turn axis it adds nothing


def _ee_json(tmp_path, mass, cog):
    import json
    from pathlib import Path
    import lithocam.endeffector as E
    src = json.loads((Path(E.__file__).parent / "library" / "bow_saw_440.json").read_text())
    src["mass"] = {"total_kg": mass, "cog_mm": cog, "density_kg_m3": None, "source": "test fixture (EXAMPLE)"}
    p = tmp_path / "ee.json"
    p.write_text(json.dumps(src))
    return str(p)


def test_robot_payload_with_an_end_effector(tmp_path):
    ok = program.Station(robot="kr120", end_effector=_ee_json(tmp_path, 98.11, [112.6, 0.0, 426.3]))
    assert load_check.robot_payload(ok).accepted and load_check.station_load_checks(ok) == ([], [])
    heavy = program.Station(robot="kr120", end_effector=_ee_json(tmp_path, 150.0, [100.0, 0.0, 300.0]))
    assert load_check.robot_payload(heavy).refused
    errs, _ = load_check.station_load_checks(heavy)
    assert errs and "robot payload check" in errs[0] and "against the rated 120 kg" in errs[0]
    none = program.Station(robot="kr120", end_effector="")
    assert load_check.robot_payload(none) is None


# ---------------------------------------------------------------- re-audit (fix 3), B8 inputs
def test_robot_payload_uses_the_end_effector_cog_and_refuses_an_unknown_mass(tmp_path):
    """98.11 kg is under the rated 120 kg: only the CoG 500 mm out (Lz) refuses it (allowed about 96 kg there). The library
    bow (bow_saw_440.json, mass not stated) is not filled, never a pass."""
    import lithocam.endeffector as E
    from pathlib import Path
    far = program.Station(robot="kr120", end_effector=_ee_json(tmp_path, 98.11, [112.6, 0.0, 500.0]))
    r = load_check.robot_payload(far)
    assert r.refused and [i for i in r.items if i.name == "rated mass"][0].state == "pass"
    assert [i for i in r.items if i.name == "axial curve"][0].state == "refuse"
    errs, _ = load_check.station_load_checks(far)
    assert errs and "robot payload check" in errs[0]
    bow = program.Station(robot="kr120", end_effector=str(Path(E.__file__).parent / "library" / "bow_saw_440.json"))
    r = load_check.robot_payload(bow)
    assert r.status == "not filled" and not r.accepted and r.missing == ["end effector mass and centre of gravity"]


@pytest.mark.parametrize("key,bad", [("fixture_mass_kg", -100.0), ("fixture_thickness_mm", -50.0), ("density_kg_m3", -2700.0),
                                     ("density_kg_m3", 0.0), ("fixture_mass_kg", float("nan")), ("fixture_thickness_mm", True),
                                     ("fixture_mass_kg", "10"), ("tilt_deg", True), ("tilt_deg", "45"),
                                     ("tilt_deg", float("nan")), ("tilt_deg", float("inf"))])
def test_negative_or_invalid_load_inputs_are_not_filled(key, bad):
    mesh = box_mesh(100, 100, 100)                   # a light part that passes with valid inputs
    assert load_check.positioner_load(_block_station("KP2-HV2600 HW"), mesh).accepted
    assert load_check.positioner_load(_block_station("KP2-HV2600 HW", tilt_deg=45.0), mesh).accepted   # a number: checked
    r = load_check.positioner_load(_block_station("KP2-HV2600 HW", **{key: bad}), mesh)
    assert r.status == "not filled" and not r.accepted and any("is not valid" in m for m in r.missing), r.lines()
    assert load_check.positioner_load(_block_station("KP2-HV2600 HW", fixture_mass_kg=0.0, fixture_thickness_mm=0.0), mesh).accepted
