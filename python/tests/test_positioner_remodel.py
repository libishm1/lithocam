"""Two-axis positioner remodels (lithocam.positioner, cells/positioners/*.json) and their E1 tilt + E2 turn joints in the
Tesseract cell. The descriptors are lithocam's own simplified bodies and frames, measured once from the maker's STEP (not in
the repo) and checked here against the data sheets: loading heights 850 mm (DKP750-2 HW) and 1,145 mm (KP2-HV2600 HW) and the
motion ranges with the energy supply system."""
import math

import pytest
np = pytest.importorskip("numpy")
from lithocam import positioner as pz  # noqa: E402

MODELS = [("dkp750_2_hw", 850.0, (-90.0, 90.0), (-210.0, 210.0)),          # Spez DKP-2 HW, owner 2026-12-05 (energy supply)
          ("kp2_hv2600_hw", 1145.0, (0.0, 120.0), (-185.0, 185.0))]       # Spez KP2-HV HW p23


@pytest.mark.parametrize("mid,height,a1,a2", MODELS)
def test_loading_height_and_ranges_match_the_data_sheet(mid, height, a1, a2):
    d = pz.load(mid)
    assert pz.loading_height_mm(d) == pytest.approx(height, abs=1.0)
    assert d["loading_height_mm"] == height
    assert pz.ranges_deg(d) == {"a1": a1, "a2": a2}
    assert pz.check_range(d, a1[0], a2[1]) == [] and pz.check_range(d, a1[1] + 1, 0.0) and pz.check_range(d, a1[0], a2[0] - 1)
    for b in d["bodies"]:
        assert b.get("source"), "every body states its source"
    assert d["tilt_axis"]["source"] and d["faceplate"]["source"] and d["ranges_deg"]["source"]


@pytest.mark.parametrize("mid", [m[0] for m in MODELS])
def test_aliases_and_unknown(mid):
    assert pz.load(mid)["id"] == mid
    assert pz.load({"dkp750_2_hw": "DKP750-2 HW", "kp2_hv2600_hw": "KP2-HV2600 HW"}[mid])["id"] == mid
    with pytest.raises(KeyError):
        pz.load("nope")


def test_faceplate_frame_tilt_and_turn():
    for mid, height, a1, a2 in MODELS:
        d = pz.load(mid)
        F0 = pz.faceplate_frame(d, 0, 0)
        assert np.allclose(F0[:3, 2], [0, 0, 1]) and F0[2, 3] == pytest.approx(height, abs=1.0)
        # E2 turns about the plate normal: the plate centre does not move, the x axis turns by the angle
        F = pz.faceplate_frame(d, 0, 90)
        assert np.allclose(F[:3, 3], F0[:3, 3]) and np.allclose(F[:3, 0], [0, 1, 0], atol=1e-9)
        # E1 tilts about the tilt axis through the turn axis: the centre moves on a circle of radius = faceplate offset
        ta = pz.load(mid)["tilt_axis"]
        P = np.asarray(ta["point"], float)
        for deg in (30.0, 90.0):
            F = pz.faceplate_frame(d, deg, 0)
            assert np.linalg.norm(F[:3, 3] - P) == pytest.approx(d["faceplate"]["offset_mm"])
            assert np.degrees(math.acos(np.clip(F[:3, 2] @ F0[:3, 2], -1, 1))) == pytest.approx(deg)
            assert (F[:3, 2] @ np.asarray(ta["dir"], float)) == pytest.approx(0.0, abs=1e-9)   # the normal stays off the axis


def test_remodel_stays_inside_the_stated_envelope_of_the_machine():
    """The remodel is simplified bodies about the maker's outline: it never reaches below the floor, and the faceplate disc is
    the plate of the data sheet (STEP: 455 mm DKP, 1,200 mm KP2)."""
    for mid, _, _, _ in MODELS:
        d = pz.load(mid)
        P = pz.body_points(d, 0, 0)
        assert min(p[:, 2].min() for p in P.values()) >= -1e-6
        top = max(p[:, 2].max() for n, p in P.items() if n == "turn_plate")
        assert top == pytest.approx(pz.loading_height_mm(d), abs=1.0)
    assert pz.load("dkp750_2_hw")["faceplate"]["diameter_mm"] == 455.0
    assert pz.load("kp2_hv2600_hw")["faceplate"]["diameter_mm"] == 1200.0


# ---------------------------------------------------------------- KP2-HV2600 HW open U-frame (refinement 2026-12-05)
def _is_convex(poly):
    P = np.asarray(poly, float)
    cr = [pz._cross2(P[(i + 1) % len(P)] - P[i], P[(i + 2) % len(P)] - P[(i + 1) % len(P)]) for i in range(len(P))]
    return all(c >= -1e-9 for c in cr) or all(c <= 1e-9 for c in cr)


def test_kp2_base_is_an_open_u_frame_with_measured_thicknesses():
    d = pz.load("kp2_hv2600_hw")
    B = {b["name"]: b for b in d["bodies"]}
    assert all(_is_convex(b["polygon"]) for b in d["bodies"] if b["shape"] == "prism")
    # side cheeks 306 mm thick (STEP planes y = 509 and 815), back block 265 thick (x = 0 .. 265), floor 25 (z = 0 .. 25)
    assert B["cheek_left"]["y"] == [509.0, 815.0] and B["cheek_right"]["y"] == [-815.0, -509.0]
    assert B["back_block"]["polygon"][0][0] == -1010 and B["back_block"]["polygon"][1][0] == -745
    assert B["floor"]["size"][2] == 25.0
    # the middle is open: no base body inside |y| < 509 between the back block and the pivot above the floor, except the lip
    for n, b in B.items():
        if b["link"] == "base" and n not in ("floor", "back_block", "lip"):
            y0, y1 = pz.prism_ext(b, 1)
            assert y0 >= 509 - 1e-9 or y1 <= -509 + 1e-9, n
    lip = B["lip"]
    assert lip["center"][0] + lip["size"][0] / 2 <= -611 + 1e-9          # behind the cradle's 600 mm sweep circle


def test_kp2_cradle_never_touches_the_base_from_0_to_120_deg():
    d = pz.load("kp2_hv2600_hw")
    for a1 in range(0, 121):                                # 1 deg steps over the whole range
        assert pz.self_collisions(d, float(a1), 0.0) == [], a1
    # the test bites: a lip standing in the swept circle is found
    import copy
    bad = copy.deepcopy(d)
    for b in bad["bodies"]:
        if b["name"] == "lip":
            b["center"][0] += 80.0
    assert any(pz.self_collisions(bad, float(a1), 0.0) for a1 in range(0, 121, 5))


def test_kp2_a1_sign_positive_tilts_the_plate_toward_plus_x():
    """Verified against Fig. 4-5 (+ = clockwise seen from the motor side, the A1 drive is on -y in the STEP): E1 > 0 is a
    right-hand rotation about +y and tips the plate normal toward +x, away from the base back (x = -1010)."""
    d = pz.load("kp2_hv2600_hw")
    n0, n60 = pz.faceplate_frame(d, 0)[:3, 2], pz.faceplate_frame(d, 60)[:3, 2]
    assert np.allclose(n0, [0, 0, 1]) and n60[0] > 0.8 and n60[2] == pytest.approx(0.5) and abs(n60[1]) < 1e-9
    assert d["tilt_axis"]["dir"] == [0.0, 1.0, 0.0]


# ---------------------------------------------------------------- the cell (Tesseract)
tess = pytest.importorskip("tesseract_robotics")
from lithocam.robot import Cell  # noqa: E402


@pytest.mark.parametrize("mid,height,a1,a2", MODELS)
def test_cell_joints_follow_the_descriptor_frames(mid, height, a1, a2):
    d = pz.load(mid)
    pose = {"xyz_mm": [1500.0, 200.0, 0.0], "yaw_deg": 150.0, "example": True}
    c = Cell("kr120")
    info = c.add_positioner(d, pose)
    assert c.ext_joints == ["positioner_e1", "positioner_e2"] and list(c.ext_values) == [0.0, 0.0]
    B = pz.pose_matrix(pose)
    for e1, e2 in ((0.0, 0.0), (0.5 * (a1[0] + a1[1]), 40.0), (a1[1], -100.0)):
        c.in_collision(np.zeros(6), ext=[math.radians(e1), math.radians(e2)])
        st = c._solver.getState(c.joint_names + c.ext_joints, np.concatenate([np.zeros(6), np.radians([e1, e2])]))
        for key, link in (("tilt", info["tilt_link"]), ("turn", info["turn_link"])):
            T = np.array(st.link_transforms[link].matrix())
            want = B @ pz.link_frames(d, e1, e2)[key]
            want[:3, 3] /= 1000.0
            assert np.allclose(T, want, atol=1e-6), (mid, key, e1, e2)
        # the plate centre the part hangs on: turn link * faceplate offset
        Tf = np.array(st.link_transforms[info["turn_link"]].matrix()) @ info["faceplate_m"]
        want = B @ pz.faceplate_frame(d, e1, e2)
        want[:3, 3] /= 1000.0
        assert np.allclose(Tf, want, atol=1e-6)


def test_collision_with_the_positioner_bodies_and_its_joint_limits():
    d = pz.load("kp2_hv2600_hw")
    q_up = np.radians([0, -90, 90, 0, 0, 0])            # the arm folded up over its base
    far = Cell("kr120")
    far.add_positioner(d, {"xyz_mm": [2600.0, 0.0, 0.0], "yaw_deg": 180.0})
    assert not far.in_collision(q_up, ext=[0.0, 0.0])
    near = Cell("kr120")
    near.add_positioner(d, {"xyz_mm": [0.0, 0.0, 0.0], "yaw_deg": 0.0})     # the robot base inside the positioner base
    assert near.in_collision(q_up, ext=[0.0, 0.0])
    # the arm reaching out at zero joints runs into the positioner standing 2.5 m away
    mid = Cell("kr120")
    mid.add_positioner(d, {"xyz_mm": [2900.0, 0.0, 0.0], "yaw_deg": 180.0})
    assert mid.in_collision(np.zeros(6), ext=[0.0, 0.0])
    # E1 swings the tilt body: the same pose is free at tilt 0 and in contact at tilt 120 (EXAMPLE pose)
    ex = Cell("kr120")
    ex.add_positioner(d, None)
    flags = [ex.in_collision(q_up, ext=[math.radians(a), 0.0]) for a in (0.0, 120.0)]
    assert flags[0] is False and flags[1] is True


def test_one_axis_cell_is_unchanged_by_the_positioner_code():
    c = Cell("kr120")
    link = c.add_rotary_table("turntable_e1", (1.4, 0.0, 0.0), disc=(0.8, 0.04))
    assert link == "turntable_e1_link" and c.ext_joints == ["turntable_e1"]


# ---------------------------------------------------------------- audit wave 2, section 2: cylinder branch, base/turn contact, fixed tilt
def _with_bump(d):
    import copy
    bad = copy.deepcopy(d)
    top = pz.loading_height_mm(d)
    bad["bodies"].append({"link": "base", "name": "bump", "shape": "box", "center": [0.0, 0.0, top - 10.0],
                          "size": [300.0, 300.0, 40.0], "source": "test: a base body standing in the turn plate"})
    return bad


@pytest.mark.parametrize("mid,axis_deg", [("kp2_hv2600_hw", 0.0), ("dkp750_2_hw", 0.0)])
def test_a_base_body_in_the_turn_plate_is_found_by_the_cylinder_branch(mid, axis_deg):
    d = pz.load(mid)
    assert not any(n == "turn_plate" for n, _ in pz.self_collisions(d, axis_deg, 0.0))
    assert ("turn_plate", "bump") in pz.self_collisions(_with_bump(d), axis_deg, 0.0)


def test_cell_checks_base_against_turn_and_builds_the_fixed_tilt_cell():
    import math as m
    far = {"xyz_mm": [6000.0, 0.0, 0.0], "yaw_deg": 180.0}
    for mid in ("kp2_hv2600_hw", "dkp750_2_hw"):
        d = pz.load(mid)
        q_up = np.radians([0, -90, 90, 0, 0, 0])
        ok = Cell("kr120")
        ok.add_positioner(d, far)
        assert ok.in_collision(q_up, ext=[0.0, 0.0]) is False
        bad = Cell("kr120")
        bad.add_positioner(_with_bump(d), far)                  # base-to-turn contact is NOT an allowed pair (only base-tilt, tilt-turn)
        assert bad.in_collision(q_up, ext=[0.0, 0.0]) is True
    d = pz.load("kp2_hv2600_hw")
    pose = {"xyz_mm": [1500.0, 200.0, 0.0], "yaw_deg": 150.0}
    c = Cell("kr120")
    info = c.add_positioner(d, pose, fixed_tilt_deg=30.0)
    assert c.ext_joints == ["positioner_e2"] and info["joints"] == ["positioner_e2"]
    c.in_collision(np.zeros(6), ext=[m.radians(25.0)])
    st = c._solver.getState(c.joint_names + c.ext_joints, np.concatenate([np.zeros(6), [m.radians(25.0)]]))
    for key, link in (("tilt", info["tilt_link"]), ("turn", info["turn_link"])):
        want = pz.pose_matrix(pose) @ pz.link_frames(d, 30.0, 25.0)[key]
        want[:3, 3] /= 1000.0
        assert np.allclose(np.array(st.link_transforms[link].matrix()), want, atol=1e-6), key
    with pytest.raises(pz.PositionerRangeError):
        Cell("kr120").add_positioner(d, pose, fixed_tilt_deg=-5.0)       # KP2 A1 is 0..120: refused, not clamped
