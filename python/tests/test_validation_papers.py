# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam's models against numbers measured in open papers (2026-11-14 validation pass).

Every number below names its paper, licence and locator. Papers under CC BY-NC (Oz 2025, Zhang 2024) and papers whose
licence was not confirmed (ICSCM 2015) give numbers only. A test marked xfail(strict=True) records a measured
DISAGREEMENT: the model was not tuned to pass, and the test turns red if the model changes and starts to agree, so the
note can be revisited. Tolerances are stated in each test.
"""
import math
import statistics

import pytest

np = pytest.importorskip("numpy")

from lithocam import interaction as ia  # noqa: E402
from lithocam import materials as mt  # noqa: E402
from lithocam import materials_mechanics as mm  # noqa: E402
from lithocam import offcut  # noqa: E402


def _row(material, quantity):
    rows = [r for r in mm.TABLE if r["material"] == material and r["quantity"] == quantity]
    assert len(rows) == 1, (material, quantity)
    return rows[0]


# ---------------------------------------------------------------- V1 Konstanty 2021 (CC BY; preprint read)
def test_v1_konstanty_friction_force_per_bead_is_power_over_speed():
    """Konstanty 2021 Eq. 6-7 (preprint p.5): FF = sqrt(3) U I cos(phi) / (vs Lbl nL). The Ref [2] case: U 380 V,
    I 3.31 A, vs 28.8 m/s, Lbl nL = 108 beads gives (FF)max = 0.7 N per bead and a tension rise of 75.6 N.
    lithocam.interaction.wire_forces computes Ft = P / v_wire with P = u kerf Lc v_feed; with the u that reproduces
    the measured power at 0.66 m2/h and a 7.4 mm wire it must give the paper's total and per-bead force (1%)."""
    P = math.sqrt(3) * 380.0 * 3.31                           # W, cos(phi) = 1: the paper's maximum
    area_rate = 0.66 / 3600.0                                 # m2/s cut face
    kerf = 7.4e-3                                             # m, bead diameter
    u = P / (kerf * area_rate)                                # J/m3
    Lc = 3.0                                                  # m; any Lc: v_feed = area_rate / Lc
    f = ia.wire_forces(u, kerf, Lc, area_rate / Lc, 28.8, 9.4)
    assert f.power == pytest.approx(P, rel=1e-9)
    assert f.Ft == pytest.approx(75.6, rel=0.01)              # paper: maximum increase in tension 75.6 N
    assert f.Ft / 108 == pytest.approx(0.70, rel=0.01)        # paper: (FF)max = 0.7 N
    row = _row("granite (class 1, multi-wire, derived from Konstanty 2021)", mm.WIRE_NET)
    assert u / 1e9 == pytest.approx(row["low"], rel=0.01)     # the derived row, J/mm3 (net of idle)


def test_v1_konstanty_bead_force_ratio_row_is_page_read():
    fn, ft = _row("granite", "bead_normal_force"), _row("granite", "bead_tangential_force")
    ratio = [r for r in mm.TABLE if r["material"] == "granite" and r["quantity"] == "force_ratio"
             and r["source"] == mm.KON][0]
    assert fn["read"] == ft["read"] == ratio["read"] == "page read"
    assert ratio["low"] == pytest.approx(fn["low"] / ft["low"], rel=0.01)    # 3.28 / 0.35


def test_v1_sourced_granite_wire_energy_predicts_konstanty_bead_force_within_2x():
    """Was an xfail until 2026-11-15: wire forces then took the gross Khoshouei row (19.71 J/mm3, motor power x time /
    volume), 12x Konstanty's net figure. Wire forces now take the NET energy (specific_energy_wire_net, high end 2.8
    J/mm3, Huang 2009). Acceptance unchanged: the predicted bead friction force within 2x of Konstanty's 0.70 N.
    Result: 1.74x."""
    u_row, _ = mt.value("granite", mm.WIRE_NET)                     # conservative (high) end, J/mm3
    f = ia.wire_forces(u_row * 1e9, 7.4e-3, 3.0, (0.66 / 3600.0) / 3.0, 28.8, 9.4)
    assert 0.5 <= (f.Ft / 108) / 0.70 <= 2.0
    assert (f.Ft / 108) / 0.70 == pytest.approx(2.8 / 1.61, rel=0.02)


# ---------------------------------------------------------------- V2 / V10 friction and tipping (offcut)
def _slab(deg, friction=None, cell=4.0):
    """A 60 x 200 x 300 mm block cut horizontally at z = 200 (wire radius 1 mm): the top slab rests on the block
    across the kerf. Gravity tilted by `deg` about y (the table tilted), downhill toward +x."""
    a = math.radians(deg)
    block = {"xmin": 0, "xmax": 60, "ymin": 0, "ymax": 200, "zmin": 0, "zmax": 300}
    cut = [((x, -50.0, 200.0), (x, 250.0, 200.0), (0.0, 0.0, 1.0)) for x in (-20.0, 30.0, 80.0)]
    seq = offcut.CutSequence(block, density=2300.0, wire_radius=1.0, cell=cell,
                             gravity=(math.sin(a), 0.0, -math.cos(a)), friction=friction)
    pieces = seq.cut(cut, analyse_fall=False).pieces
    assert len(pieces) == 1
    return pieces[0]


def test_v2_sourced_sawn_stone_friction_turns_the_sliding_check_on():
    """Rabat et al. 2022 (CC BY), saturated calcarenite S-2 tilt tests: sliding angle 25.0-37.6 deg, Table 3 p.11.
    With a material name the check runs on the sourced low end (mu = tan 25.0 deg = 0.466): the slab holds at 20 deg
    and slides at 26 deg on a level kerf floor, exactly atan(mu) (tolerance 0.5 deg, the contact plane is level)."""
    name = "limestone (calcarenite S-2, saw-cut, water saturated)"
    mu, src = offcut.friction_for(name)
    assert mu == pytest.approx(math.tan(math.radians(25.0)), abs=1e-3) and mm.RABAT in src
    hold, slip = _slab(20.0, name), _slab(26.0, name)
    assert hold.slide["checked"] and not hold.slide["slides"] and mm.RABAT in hold.slide["friction_source"]
    assert slip.slide["checked"] and slip.slide["slides"]
    assert slip.slide["slope_deg"] == pytest.approx(26.0, abs=0.5)
    # 'limestone' takes the lowest of every calcarenite row (S-3 saturated, 21.5 deg): the check errs toward sliding
    assert offcut.friction_for("limestone")[0] == pytest.approx(math.tan(math.radians(21.5)), abs=1e-3)
    # granite: Muhl et al. 2026 (CC BY) saw-cut triaxial, 0.45-0.53, PDF p.6
    assert offcut.friction_for("granite")[0] == pytest.approx(0.45)
    # nothing sourced: the check is skipped and says so
    none = offcut.friction_for("marble")
    assert none[0] is None and "no sourced friction" in none[1]


def test_v10_tipping_margin_matches_the_closed_form():
    """Closed form for a rigid slab of base b and centre-of-mass height H over the contact plane, gravity tilted by
    theta: margin = (b/2) cos(theta) - H sin(theta); it tips at tan(theta) = b / (2H). lithocam's voxel margin must
    agree within one grid cell (4 mm) for theta 0-40 deg, and the tipping angle within 4 deg."""
    for deg in (0.0, 10.0, 20.0, 30.0, 40.0):
        p = _slab(deg)
        a = math.radians(deg)
        zc = p.points[:, 2].min() - 0.5 * p.cell                 # bottom face of the slab
        H = p.com[2] - zc
        cf = 30.0 * math.cos(a) - H * math.sin(a)
        assert p.margin_mm == pytest.approx(cf, abs=p.cell), deg
    H = _slab(0.0).com[2] - (_slab(0.0).points[:, 2].min() - 2.0)
    crit = math.degrees(math.atan(30.0 / H))
    assert _slab(crit - 4.0).margin_mm > 0 and _slab(crit + 4.0).margin_mm < 0


def _pybullet_tips(deg, b=0.060, w=0.200, h=0.098, mu=5.0, secs=2.0):
    """PyBullet (zlib licence) oracle: a b x w x h box released on a plane tilted by deg, high friction so it cannot
    slide; returns its rotation relative to the plane after `secs` s (deg)."""
    p = pytest.importorskip("pybullet")
    cid = p.connect(p.DIRECT)
    try:
        p.setGravity(0, 0, -9.81)
        q = p.getQuaternionFromEuler([0, math.radians(deg), 0])
        plane = p.createMultiBody(0, p.createCollisionShape(p.GEOM_BOX, halfExtents=[1, 1, 0.01]), -1)
        R = p.getMatrixFromQuaternion(q)
        up = [R[2], R[5], R[8]]
        p.resetBasePositionAndOrientation(plane, [-0.01 * u for u in up], q)
        box = p.createMultiBody(2300 * b * w * h, p.createCollisionShape(p.GEOM_BOX, halfExtents=[b / 2, w / 2, h / 2]),
                                -1)
        p.resetBasePositionAndOrientation(box, [u * (h / 2 + 1e-4) for u in up], q)
        for body in (plane, box):
            p.changeDynamics(body, -1, lateralFriction=mu, restitution=0.0)
        p.setTimeStep(1e-3)
        for _ in range(int(secs * 1000)):
            p.stepSimulation()
        _, qb = p.getBasePositionAndOrientation(box)
        rel = p.getDifferenceQuaternion(q, qb)
        return math.degrees(2 * math.acos(min(1.0, abs(rel[3]))))
    finally:
        p.disconnect(cid)


def test_v10_tipping_agrees_with_pybullet():
    """A 60 x 200 x 98 mm block (the slab of _slab) tips at atan(60/98) = 31.5 deg in closed form. PyBullet keeps it
    standing 3 deg below and tips it 3 deg above; lithocam's margin has the same sign at both angles."""
    crit = math.degrees(math.atan(0.060 / 0.098))
    assert _pybullet_tips(crit - 3.0) < 5.0
    assert _pybullet_tips(crit + 3.0) > 45.0
    assert _slab(crit - 3.0).margin_mm > 0 and _slab(crit + 3.0).margin_mm < 0


# ---------------------------------------------------------------- V4 marble milling (Oz 2025 CC BY-NC; Yan 2019 CC BY)
# Oz and Ozkan 2025, Table 5 (journal p.156): (rpm, feed mm/min, marble, mesh, Fz N, SE J/cm3, Fc N). ae 6, ap 1 mm,
# 6 mm tool (Table 3, p.156; p.155).
OZ_TABLE5 = [
    (6000, 1500, "M", "T602", 31.61, 472.24, 4.62), (6000, 1500, "M", "T405", 42.32, 539.98, 3.10),
    (6000, 1500, "M", "T301", 43.38, 744.23, 8.33), (6000, 1500, "B", "T602", 29.96, 368.03, 3.77),
    (6000, 1500, "B", "T405", 46.54, 527.96, 2.97), (6000, 1500, "B", "T301", 44.46, 417.26, 3.20),
    (9000, 2250, "M", "T602", 59.01, 623.70, 2.78), (9000, 2250, "M", "T405", 41.96, 746.09, 3.74),
    (9000, 2250, "M", "T301", 35.87, 521.41, 3.97), (9000, 2250, "B", "T602", 46.84, 548.23, 3.21),
    (9000, 2250, "B", "T405", 46.22, 492.07, 3.22), (9000, 2250, "B", "T301", 30.89, 456.00, 2.66),
    (12000, 3000, "M", "T602", 28.00, 396.57, 2.57), (12000, 3000, "M", "T405", 40.72, 578.41, 4.28),
    (12000, 3000, "M", "T301", 45.12, 506.55, 4.66), (12000, 3000, "B", "T602", 28.98, 224.17, 1.68),
    (12000, 3000, "B", "T405", 34.47, 462.87, 3.20), (12000, 3000, "B", "T301", 43.37, 533.81, 4.02),
]


def _oz_predicted_ft(rpm, feed, se_j_cm3):
    u = se_j_cm3 * 1e-3                                       # J/mm3
    vc = math.pi * 6.0 * rpm / 60000.0                        # m/s
    return ia.tangential_force_per_feed(u, 6.0 * 1.0, vc) * feed


def test_v4_oz_rows_cover_table5():
    m = _row("marble (Mugla white, vacuum-brazed diamond mill)", "specific_energy_milling")
    b = _row("marble (Bursa white, vacuum-brazed diamond mill)", "specific_energy_milling")
    for stone, row in (("M", m), ("B", b)):
        se = [r[5] * 1e-3 for r in OZ_TABLE5 if r[2] == stone]
        assert min(se) == pytest.approx(row["low"], abs=1e-3) and max(se) == pytest.approx(row["high"], abs=1e-3)


@pytest.mark.xfail(strict=True, reason="DISAGREEMENT: with the paper's own specific energy, lithocam's P = u A vf, "
                   "Ft = P / vc gives 19-38 N against the measured Fc of 1.7-8.3 N (5-15x). Either the measured power "
                   "includes non-cutting power or Fc is not the tangential force of P = Fc vc; the paper does not say "
                   "which. Not tuned.")
def test_v4_power_model_reproduces_oz_cutting_force_within_50_percent():
    for rpm, feed, _, _, _, se, fc in OZ_TABLE5:
        assert _oz_predicted_ft(rpm, feed, se) == pytest.approx(fc, rel=0.5)


def test_v4_oz_disagreement_is_bounded():
    """The size of the V4 disagreement, so a change of the model shows up: predicted / measured between 3 and 20 in
    every run."""
    ratios = [_oz_predicted_ft(rpm, feed, se) / fc for rpm, feed, _, _, _, se, fc in OZ_TABLE5]
    assert 3.0 < min(ratios) and max(ratios) < 20.0


def test_v4_feed_limit_power_check_runs_on_the_marble_milling_row():
    """feed_limit with the sourced Oz row given as the specific energy (the row is not picked up by default; see the
    note on the empty 'marble' specific_cutting_energy row): the power limit is exactly vf = 60 P / (u A). With a
    100 W cap at the cutter, the high end (0.746 J/mm3) limits a full 6 x 1 mm slot to 1340 mm/min, below the
    paper's 1500 mm/min run: that run drew 112 W by the paper's own energy."""
    row = _row("marble (Mugla white, vacuum-brazed diamond mill)", "specific_energy_milling")
    tool = type("T", (), {"kind": "flat_end_mill", "diameter": 6.0, "flutes": 2})()
    f = mt.feed_limit(tool, None, (6.0, 1.0), 6000, {"power_w": 100.0, "max_rpm": 24000.0},
                      constants={"specific_energy": row["high"]})
    p = [c for c in f.candidates if c.name == "power"][0]
    assert p.feed == pytest.approx(60 * 100.0 / (row["high"] * 6.0), rel=1e-9)
    assert p.feed == pytest.approx(1340.5, rel=1e-3) and row["high"] * 6.0 * 1500 / 60 == pytest.approx(111.9, rel=1e-3)


def test_v4_yan_rows_and_force_ratio():
    """Yan et al. 2019 (CC BY), p.168: maxima Fc 13.36 / 33.32 N (tangential) and Ft 61.51 / 100.74 N (radial) at
    100 / 400 mm/min; specific energy maxima 3.983 / 2.324 J/mm3. The force_ratio row is the ratio of the maxima."""
    r = _row("marble (white, CVD diamond-coated ball mill, Yan 2019)", "force_ratio")
    assert r["low"] == pytest.approx(100.74 / 33.32, abs=0.01) and r["high"] == pytest.approx(61.51 / 13.36, abs=0.01)
    e = _row("marble (white, CVD diamond-coated ball mill)", "specific_energy_milling")
    assert (e["low"], e["high"]) == (2.324, 3.983)
    # the model's own implication: at 3000 rpm, 6 mm, axial 3 mm, radial 2 mm, 400 mm/min the measured 33.32 N needs
    # u = Fc vc 60 / (A vf) = 0.785 J/mm3, below the reported per-feed maxima (which occur at the thinnest chips)
    vc = math.pi * 6.0 * 3000 / 60000.0
    u = 33.32 / ia.tangential_force_per_feed(1.0, 3.0 * 2.0, vc) / 400.0
    assert u == pytest.approx(0.785, abs=0.002) and u < e["low"]


# ---------------------------------------------------------------- V5 wear (Rajpurohit 2024, CC BY, Europe PMC)
# PMC10897163, Table 2: wear rate WR (um/m2) of Fe-based multilayer segments for granites S1..S9
RAJ_WR = [9.619, 13.462, 11.657, 8.831, 8.192, 5.069, 6.548, 6.630, 12.193]


def test_v5_per_area_wear_reproduces_rajpurohit_table2():
    """lithocam.materials.wear (per-area model, disc saw) on 1 m2 of cut face with each granite's measured WR gives
    exactly that height loss: a check of units (um/m2 against mm/m2, mm2 against m2), not an independent validation,
    since WR is the paper's own wear per area. The sourced granite row is the S2 maximum (conservative)."""
    for wr in RAJ_WR:
        w = mt.wear("disc_saw", None, cut_area_mm2=1e6, constants={"wear_per_area": wr * 1e-3, "usable_height_mm": 5.0})
        assert w.model == "per_area" and w.height_loss_mm == pytest.approx(wr * 1e-3, rel=1e-12)
        assert w.life_fraction == pytest.approx(wr * 1e-3 / 5.0, rel=1e-12)
    w = mt.wear("disc_saw", "granite", cut_area_mm2=1e6)
    assert w.height_loss_mm == pytest.approx(max(RAJ_WR) * 1e-3, rel=1e-9)
    assert min(RAJ_WR) * 1e-3 == pytest.approx(
        [r for r in mm.TABLE if r["quantity"] == "wear_per_area" and "Indian" in r["material"]][0]["low"], rel=1e-9)


# ---------------------------------------------------------------- R01 chiselling (ICSCM 2015, numbers only)
ICSCM_TABLE2 = {  # stone: (UCS MPa, intrinsic energy 25.4 mm chisel, 50.8 mm chisel), J/cm3 = MPa; Table 2 p.70
    "sandstone (Leistaedter)": (49.5, 157.9, 192.2), "quartzite (Steigerwald)": (96.8, 258.1, 375.5),
    "sandstone (Neckartaeler Hartsandstein)": (100.4, 696.4, 722.3),
    "sandstone (Udelfanger Schilfsandstein)": (55.0, 145.0, 199.3),
    "sandstone (Sander Schilfsandstein)": (57.3, 129.6, 170.5),
    "sandstone (Mainsandstein weiss grau)": (78.3, 261.7, 385.1),
}


def test_r01_chisel_energy_rows_and_the_paper_statements():
    """Rows equal Table 2 (J/cm3 to J/mm3). The paper's two statements hold in its numbers: every value exceeds the
    stone's compressive strength, and the large chisel needs more energy than the small one. lithocam has no chisel
    energy model (chisel.py: volume only), so nothing of lithocam is compared yet; with these rows a stroke of removed
    volume V needs about e V of blow energy."""
    for stone, (ucs, small, large) in ICSCM_TABLE2.items():
        r = _row(stone, "specific_energy_chisel")
        assert r["low"] == pytest.approx(small * 1e-3, abs=1e-4) and r["high"] == pytest.approx(large * 1e-3, abs=1e-4)
        assert small > ucs and large > small
    # a 19.46 J hand tooling blow (p.63) removes at most 19.46 / 0.1296 = 150 mm3 of the softest sandstone
    blow = _row("sandstone (Roettbacher), hand tooling", "chisel_blow_energy")["low"]
    assert blow / _row("sandstone (Sander Schilfsandstein)", "specific_energy_chisel")["low"] == pytest.approx(150.2,
                                                                                                             abs=0.1)


# ---------------------------------------------------------------- R05 robot wire saw (Zhang 2024, CC BY-NC numbers)
def test_r05_zhang2024_kerf_offset_is_the_compensation():
    """Zhang et al. 2024 p.82: the largest measured seam is 3.5 mm, so the compensation (wire centre offset) is 1.75 mm.
    lithocam.wiresaw_cnc offsets a profile by the machine's wire radius: with wire_diameter set to the MEASURED kerf
    every path point lies 1.75 mm (0.01 mm) from the part, which is the paper's compensated surface on the cylinder
    of a 2D profile (Lean: k2057_offset, k2057_normal_constant_on_ruling). With the bead diameter (3.0 mm) instead,
    the offset is 0.25 mm short per side of the measured kerf."""
    from lithocam import wiresaw_cnc as wc
    kerf = _row("marble (robot wire saw, brazed diamond wire)", "kerf_width")["low"]
    bead = _row("marble (robot wire saw, brazed diamond wire)", "bead_diameter")["high"]
    sq = wc.Profile.from_points([(0, 0), (100, 0), (100, 60), (0, 60)], closed=True)
    for d, want in ((kerf, 1.75), (bead, 1.5)):
        mc = wc.MachineDef(wire_diameter=d)
        off = wc.offset_profile(sq, mc.wire_radius, -1 if sq.signed_area() > 0 else 1)
        pts = off.flatten(0.001)
        part = sq.flatten(0.001)
        dist = wc._seg_dist(pts, part)
        assert dist.min() == pytest.approx(want, abs=0.01) and dist.max() == pytest.approx(want, abs=0.01)
    assert kerf / 2 - bead / 2 == pytest.approx(0.25)


# ---------------------------------------------------------------- V4 / V1, 2026-11-15 pass (numbers only)
# Xu, Li & Malkin 2001, J Manuf Sci Eng 123:13-22, doi 10.1115/1.1344900 (ASME copyright; numbers and locators only),
# read from the local pipeline Markdown, Eq. 1 checked on its crop. Gray granite, down-cut circular sawing (blade
# 350 mm, segment width b 3.2 mm) and grinding (resin diamond wheel 305 mm, b 12.7 mm), all at vs 28 m/s (p.14).
# Forces Fh, Fv by Kistler table dynamometers; power from the spindle current (sawing) or a Hall-effect transducer
# (grinding); the net spindle power Pm is the total minus the IDLE power (p.14). u = Pm / (Q'w b) (Eq. 1, p.14) and the
# tangential force is Pm / vs (p.16), because the measured horizontal force differs from it at large depths of cut.
XU_U_SAW = 1.4      # J/mm3, sawing, nearly constant at large removal rates (p.15); grinding 2.2 (p.15)
XU_VS = 28.0        # m/s (p.14)
XU_B_SAW = 3.2      # mm, segment width (p.14)


def test_v4_xu2001_tangential_force_from_net_power_is_lithocams_convention():
    """Xu 2001 take the tangential force from the NET spindle power, Ft = Pm / vs (p.16), with u = Pm / (Q'w b) (Eq. 1,
    p.14) and the idle power subtracted (p.14). That is lithocam's P = u A vf, Ft = P / vc, provided u is a net (idle
    subtracted) specific energy. A check of the convention and the units, not an independent validation: at
    Q'w = 1000 mm2/s (inside the sawing range 20-1050 mm2/s, p.14) and u = 1.4 J/mm3, the power per width is 1400 W/mm
    and Ft' = 50 N/mm (exact)."""
    q = 1000.0                                                    # mm2/s, Q'w = ap vw
    ap, vw_mm_min = 1.0, q * 60.0                                 # any ap with ap vw = Q'w
    ft = ia.tangential_force_per_feed(XU_U_SAW, XU_B_SAW * ap, XU_VS) * vw_mm_min
    assert ft / XU_B_SAW == pytest.approx(XU_U_SAW * q / XU_VS, rel=1e-12)
    assert ft / XU_B_SAW == pytest.approx(50.0, rel=1e-12)
    assert ft * XU_VS / XU_B_SAW == pytest.approx(1400.0, rel=1e-12)   # W/mm


@pytest.mark.xfail(strict=True, reason="DISAGREEMENT, the idle-power explanation is REJECTED by Oz's own numbers: with "
                   "the best constant idle power per spindle speed (the median of SE A vf - Fc vc in each speed group: "
                   "67.9, 110.2 and 130.6 W at 6000, 9000 and 12000 rpm), (SE A vf - P_idle) / vc gives Fc of -16.8 to "
                   "23.2 N against the measured 1.7-8.3 N. Fc vc is only 5.6-14.1 % of SE A vf in every run, and the "
                   "remainder varies 48-96 W, 95-157 W and 61-157 W within one speed and feed. Xu 2001 (p.14) subtract "
                   "one idle power per machine state; a constant of that kind cannot close the gap. Not tuned.")
def test_v4_constant_idle_power_per_speed_reproduces_oz_fc_within_50_percent():
    """Hypothesis: Oz's specific energy includes the spindle's idle power, which depends on the speed only (Xu 2001
    p.14 subtract it). Acceptance, stated before the comparison: with one idle power per spindle speed, chosen in the
    hypothesis's favour as the median residual of that speed group, (SE A vf - P_idle) / vc is within 50 % of the
    measured Fc in every run (the V4 tolerance)."""
    for rpm in (6000, 9000, 12000):
        rows = [r for r in OZ_TABLE5 if r[0] == rpm]
        vc = math.pi * 6.0 * rpm / 60000.0
        P = [_oz_predicted_ft(r[0], r[1], r[5]) * vc for r in rows]          # W, lithocam's P = u A vf
        idle = statistics.median(p - r[6] * vc for p, r in zip(P, rows))
        for p, r in zip(P, rows):
            assert (p - idle) / vc == pytest.approx(r[6], rel=0.5), (rpm, r[2], r[3])


@pytest.mark.parametrize("row_material, which", [
    ("granite (class 1, multi-wire, derived from Konstanty 2021)", "low"),
    ("granite", "high"),
])
def test_v1_granite_wire_energy_within_2x_of_xu2001_net_sawing_energy(row_material, which):
    """Acceptance, stated before the comparison: a granite net wire energy row agrees within a factor 2 (the V1
    tolerance) with the NET specific energy of diamond sawing of granite, Xu 2001 p.15 (1.4 J/mm3 at large removal
    rates, idle power subtracted, p.14). Xu cut with a circular blade, not a wire, so agreement supports a row and does
    not prove it; the 'granite' row's high end is the value lithocam uses for wire forces by default (mt.value).
    The 'granite' case was an xfail on the gross 19.71 row (14x) until the 2026-11-15 split; on the net row (2.8) it
    sits exactly at the 2x bound."""
    if which == "high":
        u, _ = mt.value(row_material, mm.WIRE_NET)
    else:
        u = _row(row_material, mm.WIRE_NET)["low"]
    assert 0.5 <= u / XU_U_SAW <= 2.0, u


# ---------------------------------------------------------------- V1 wire, 2026-11-15 round 2 (numbers only)
# Huang, Huang, Guo & Xu 2009, J Mech Eng (China) 45(3):234-239, doi 10.3901/JME.2009.03.234 (in Chinese; numbers and
# locators only; equations 6-8 checked on their crops, Tables 1-3 on the page-3 image). Lab wire saw, granite of 25 %
# quartz, 5 % orthoclase, 60 % plagioclase, Shore 92.5, UCS 185 MPa (Table 2); sintered bead wire, bead 7.3 mm, 37 beads
# per m, 40/45 mesh (Table 1); tension 1.5 kN; tap water. Fh, Fv by a Kistler 9257BA table dynamometer, power by a GX3
# three-phase power meter; every value is the steady mean MINUS the no-load mean (net of idle, p.236, Fig. 2b).
# Aq = vf dw L (Eq. 6, kerf = bead diameter), u = P / Aq (Eq. 8). Orthogonal design L16(4^3): L 200-500 mm, vs 16-28 m/s,
# vf 0.5-2.0 m/h (Table 3). Regressions over that design (figure legends, p.237-238):
#   Fig. 10  P  = 8.01 L^0.805 vs^-0.064 vf^0.973   (W; L mm, vs m/s, vf m/h; the axis tops at 1.9 kW for x = 236)
#   Fig. 6a  Fh = 6.843 L^0.702 vs^-0.886 vf^0.902  (N)
#   Fig. 6b  Fv = 8.06 L^0.623 vs^-0.344 vf^0.641   (N)
HUANG_DW = 7.3                                       # mm, bead diameter (Table 1)
HUANG_DESIGN = [(L, vs, vf) for L in (200.0, 300.0, 400.0, 500.0) for vs in (16.0, 20.0, 24.0, 28.0)
                for vf in (0.5, 1.0, 1.5, 2.0)]      # the levels of Table 3 (every combination, inside the fitted box)
HUANG_U_FIG12 = (1.75, 2.8)                          # J/mm3, Fig. 12 as plotted (figure read); text p.238: below 3


def _huang_p(L, vs, vf):
    return 8.01 * L ** 0.805 * vs ** -0.064 * vf ** 0.973


def _huang_fh(L, vs, vf):
    return 6.843 * L ** 0.702 * vs ** -0.886 * vf ** 0.902


def _huang_fv(L, vs, vf):
    return 8.06 * L ** 0.623 * vs ** -0.344 * vf ** 0.641


def _huang_u_eq8(L, vs, vf):
    """J/mm3 from the paper's own Eq. 6 and 8 applied to its power regression: P / (vf dw L)."""
    aq = vf * 1000.0 / 3600.0 * HUANG_DW * L      # mm3/s
    return _huang_p(L, vs, vf) / aq


def test_v1_huang2009_net_wire_energy_band_is_what_the_paper_prints():
    """The paper's net specific energy, read two ways, which disagree by about 2x inside the paper: its Eq. 6 and 8 on its
    own power regression give 0.93-1.20 J/mm3 over the design; Fig. 12 plots 1.75-2.8 J/mm3, and the text (p.238) says
    below 3. Both are net of idle and far below 19.71. This test fixes the band used below; the 2x internal gap is
    unresolved (the Fig. 12 points may use another removal-rate definition; the paper does not say)."""
    us = [_huang_u_eq8(*c) for c in HUANG_DESIGN]
    assert 0.92 < min(us) < 0.94 and 1.19 < max(us) < 1.21
    assert max(us) < HUANG_U_FIG12[0] and HUANG_U_FIG12[1] < 3.0


@pytest.mark.parametrize("row_material, which", [
    ("granite (class 1, multi-wire, derived from Konstanty 2021)", "low"),
    pytest.param("granite", "high", marks=pytest.mark.xfail(
        strict=True, reason="DISAGREEMENT, inside the source since the 2026-11-15 split: the default net wire energy is "
        "the high end of Huang 2009's own band (2.8 J/mm3, Fig. 12), which is 3.0x the band's low end (0.93, Eq. 6 and 8 "
        "on the Fig. 10 regression). The paper's two readings differ by about 2x and it does not say why, so no single "
        "value is within 2x of the whole band's far end. Before the split this failed on the gross 19.71 row (21x). "
        "Not tuned.")),
])
def test_v1_granite_wire_energy_within_2x_of_huang2009_net_wire_energy(row_material, which):
    """The direct wire test. Acceptance, stated before the comparison: the row is within a factor 2 (the V1 tolerance)
    of every value of Huang's net wire-saw energy band on granite, 0.93-2.8 J/mm3 (both readings, see above): u / 2.8
    >= 0.5 and u / 0.93 <= 2."""
    if which == "high":
        u, _ = mt.value(row_material, mm.WIRE_NET)
    else:
        u = _row(row_material, mm.WIRE_NET)["low"]
    lo = min(_huang_u_eq8(*c) for c in HUANG_DESIGN)
    assert u / HUANG_U_FIG12[1] >= 0.5 and u / lo <= 2.0, u


def test_v1_huang2009_wire_force_from_net_power_matches_measured_horizontal_force():
    """Force and net power measured together on a wire saw. lithocam.interaction.wire_forces gives Ft = P / v_wire. With
    Huang's net power (Fig. 10 regression) it must be within 50 % (the V4 tolerance) of Huang's measured horizontal
    force (Fig. 6a regression) at every level combination of the design. Assumption, stated: in this straight
    horizontal cut the horizontal force on the workpiece lies along the wire, so Fh is the tangential force. Result:
    Ft / Fh = 1.06-1.42, the opposite of Oz's milling case (V4), where the measured force is 5-15x below P / vc."""
    ratios = []
    for L, vs, vf in HUANG_DESIGN:
        P = _huang_p(L, vs, vf)
        kerf, Lc, vfeed = HUANG_DW * 1e-3, L * 1e-3, vf / 3600.0
        f = ia.wire_forces(P / (kerf * Lc * vfeed), kerf, Lc, vfeed, vs, 1.0)
        assert f.power == pytest.approx(P, rel=1e-9)
        ratios.append(f.Ft / _huang_fh(L, vs, vf))
        assert f.Ft == pytest.approx(_huang_fh(L, vs, vf), rel=0.5), (L, vs, vf)
    assert 1.05 < min(ratios) and max(ratios) < 1.43


@pytest.mark.xfail(strict=True, reason="DISAGREEMENT: the sourced wire force ratio (Konstanty 2021, Fn/Ft 9.4, one "
                   "industrial multi-wire machine) is 1.7-3.5x Huang 2009's measured Fv/Fh of 2.7-5.7 over the lab design "
                   "(Fig. 6 regressions). The ratio depends on the machine and the parameters. Not tuned.")
def test_v1_konstanty_force_ratio_within_2x_of_huang2009_fv_over_fh():
    """Acceptance, stated before the comparison: the force_ratio row is within a factor 2 of Huang's Fv / Fh at every
    level combination (Fv vertical = along the feed, Fh along the wire; Fig. 6 regressions)."""
    ratio = [r for r in mm.TABLE if r["material"] == "granite" and r["quantity"] == "force_ratio"
             and r["source"] == mm.KON][0]["low"]
    for c in HUANG_DESIGN:
        assert 0.5 <= ratio / (_huang_fv(*c) / _huang_fh(*c)) <= 2.0, c

