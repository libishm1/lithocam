# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam.printing.buildability against prints that failed in published experiments, with each paper's own inputs
(2026-11-14 validation pass; replaces the model-against-model check as the evidence for the printing indicators).

Acceptance, stated before the comparison: the first failure layer predicted by lithocam (collapse or buckling, the
earlier) is CONSERVATIVE (not above the measured layer) and within 15 % of it, and the first failure mode is the
observed one. A case that misses is an xfail(strict=True) with the numbers in its reason: lithocam was not tuned.

Sources (all CC BY, read from the authors' repository copies):
  Suiker, Wolfs, Lucas & Salet 2020, Cem Concr Res 135:106016, doi 10.1016/j.cemconres.2020.106016
    (pure.tue.nl portal 152398865): Table 2 p.7 (h 55 mm, tl 9.5 mm, rho 2100, vn 6250 mm/min), Eq. 18-19 p.7-8
    (E = 48.564 + 2.609 t kPa, sigma_p = 2.835 + 0.329 t kPa, t in min), nu 0.3 (p.8), Table 4 p.9 (Tl 9.6 / 19.2 s),
    Table 5 p.9 (square walls: 23, 23 collapse; 27, 28 buckling), Table 8 p.12 (free wall 1 m: 21, 21),
    Table 9-11 p.13-14 (free walls 1 / 2.5 / 5 m, Tl 9.6 / 24 / 48 s, calibrated E0 55 kPa, xi_E 7.0e-3 1/s,
    measured 23 / 32 / 46; another day's mix).
  Wolfs & Suiker 2019, Int J Adv Manuf Technol 104:565-584, doi 10.1007/s00170-019-03844-6 (pure.tue.nl portal
    135468178): Table 3 p.580 (h 60 mm, tl 9.5, rho 2100, vn 6250), Tl 9.6 / 48.0 / 99.8 s, Eq. 44 p.580 (E = 39.5 +
    1.705 t kPa, the E(t) of lithocam's default prior), p.581: buckled after 21, 27 and 46 layers; plastic collapse
    judged not critical (p.580).
  Wu et al. 2024 Constr Build Mater, doi 10.1016/j.conbuildmat.2024.139082 (CC BY preprint, Research Square
    rs-3303412 v1, p.11-13): W2 cob, 15 mm layers, 300 x 300 mm hollow column, cracks at 26 layers, obvious
    compression at 28, printing stopped at 30; limit given as 0.375 m (25 layers); tau_y 3891 Pa, rho 1700 kg/m3.
Not used: Khan et al. 2023 (density not reported), Tripathi et al. 2022 (not read in this pass).

2026-11-15 pass, read from the local pipeline Markdown with the equations used checked on their crops. Numbers and
locators only; the licence is as each PDF shows it:
  Kruger, Zeranka & van Zijl 2019, Autom Constr 106:102904, doi 10.1016/j.autcon.2019.102904 (Elsevier, all rights
    reserved): circular hollow column 250 mm, h 10 mm, w 30 mm, path 785 mm, 60 mm/s (Table 2 p.11, p.10: one layer per
    13.08 s); tau_S,i 2995 Pa, tau_D,i 678 Pa, R_thix 6.7 Pa/s, A_thix 1.1 Pa/s, rho 2150 (Table 4 p.12); bilinear
    build-up Eq. 1-3 p.3; sigma_1 = 2 F_AR tau (Eq. 18 p.7), F_AR about 1.7 at h/w 0.33 (Table 2); model 55 layers
    (Table 5), measured plastic collapse after 60 layers, no buckling seen (Table 6 p.12, p.11). No stiffness reported.
  Ivanova et al. 2022, Cem Concr Res 156:106764, doi 10.1016/j.cemconres.2022.106764 (CC BY-NC-ND: numbers only):
    hollow cylinders R 200 mm to the nozzle centre, h0 30 mm, 50 mm/s, actual 0.9 min per layer (p.6, p.10); layer
    width and layers at collapse (Table 3 p.10); density (Table 1 p.5); UUCT and CUCT strength, CUCT E (Table 4 p.11);
    failure mode not separable into material, buckling or defect (p.10); no clear buckling, 40-layer cylinder needs
    E > 0.21-0.23 MPa only (Eq. 19, p.15).
  Roussel 2018, Cem Concr Res, doi 10.1016/j.cemconres.2018.04.005 (Elsevier): self-buckling of a slender wall,
    Hc = (8 E I / rho g A)^(1/3) (Eq. 1 p.6), per metre of a wall of width delta (Eq. 2 p.6); applied to Wolfs 2018 it
    predicts about 20 layers against 29 measured (p.6).
Not used for a test: Jayathilakage, Rajeev & Sanjayan 2020, Constr Build Mater 240:117989 (density not reported).
"""
import math

import pytest

np = pytest.importorskip("numpy")

from lithocam.printing import buildability as bd  # noqa: E402
from lithocam.printing import materials as pm  # noqa: E402

SUIKER_T3 = dict(source="Suiker et al. 2020 CCR 135:106016, Eq. 18-19, Tables 2-3", rho_kg_m3=2100.0,
                 E0_Pa=48564.0, dE_dt_Pa_per_min=2609.0, fc0_Pa=2835.0, dfc_dt_Pa_per_min=329.0, phi_deg=0.0, nu=0.3)
# Table 10: calibrated stiffness of the free-wall day (E0 55 kPa, xi_E = 7.0e-3 1/s -> dE/dt = E0 xi_E 60 per min);
# no strength was given for that day, so Table 3's strength is kept and only buckling is compared
SUIKER_T10 = dict(SUIKER_T3, source="Suiker 2020 Table 10 (stiffness) + Table 3 (strength)", E0_Pa=55000.0,
                  dE_dt_Pa_per_min=55000.0 * 7.0e-3 * 60.0)


@pytest.fixture
def prior(monkeypatch):
    def use(name, p):
        monkeypatch.setitem(pm.PRIORS, name, p)
        monkeypatch.setitem(pm.ACTIVE, name, name)
        return name
    return use


def _square(b, r=50.0, n=200):
    """Centre line of a square of side b (between wall centre lines) with rounded corners (Suiker Fig. 8)."""
    h = b / 2 - r
    pts = []
    for cx, cy, a0 in [(h, h, 0), (-h, h, 90), (-h, -h, 180), (h, -h, 270)]:
        for a in np.linspace(math.radians(a0), math.radians(a0 + 90), n // 4):
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    pts.append(pts[0])
    return np.array(pts)


def _line(b):
    return np.array([[0.0, 0.0], [b, 0.0]])


def _schedule(P, Tl, n, tl=9.5, w=55.0):
    return bd.schedule_from_job_times([[P]] * n, [k * Tl for k in range(n)], [(k + 1) * Tl for k in range(n)],
                                      [tl] * n, w)


def _first(res):
    """(layer, mode) of the first predicted failure."""
    c, b = res.first_collapse, res.first_buckle
    if c is None and b is None:
        return None, "none"
    if b is None or (c is not None and c <= b):
        return c, "collapse"
    return b, "buckling"


def _accept(pred, mode, measured, measured_mode):
    return mode == measured_mode and 0.85 * measured <= pred <= measured


# ---------------------------------------------------------------- Suiker 2020
def test_suiker2020_small_square_plastic_collapse(prior):
    """Measured 23 and 23 layers, plastic collapse. lithocam: collapse at 20 (13 % early), no buckling first."""
    r = bd.check(_schedule(_square(250), 9.6, 40), "concrete", prior("suiker2020", SUIKER_T3))
    n, mode = _first(r)
    assert _accept(n, mode, 23, "collapse"), (n, mode)


@pytest.mark.xfail(strict=True, reason="DISAGREEMENT: measured elastic buckling at 27-28 layers (Suiker 2020 Table 5). "
                   "lithocam predicts plastic collapse first, at layer 32 (+16 %, non-conservative); its buckling "
                   "indicators (whole-section Greenhill, shell of a near-circular wall) see no buckling before layer "
                   "45 because local buckling of one flat wall between the corners is not modelled.")
def test_suiker2020_large_square_elastic_buckling(prior):
    r = bd.check(_schedule(_square(500), 19.2, 60), "concrete", prior("suiker2020", SUIKER_T3))
    n, mode = _first(r)
    assert _accept(n, mode, 27, "buckling"), (n, mode)


def test_suiker2020_free_wall_1m_buckling(prior):
    """Free 1 m wall without imperfection: measured 21 and 21 (Table 8). lithocam: Greenhill buckling at 19
    (10 % early), before its collapse check (20)."""
    r = bd.check(_schedule(_line(1000), 9.6, 40), "concrete", prior("suiker2020", SUIKER_T3))
    n, mode = _first(r)
    assert _accept(n, mode, 21, "buckling"), (n, mode)


@pytest.mark.parametrize("b, Tl, measured", [
    (1000, 9.6, 23),
    (2500, 24.0, 32),
    pytest.param(5000, 48.0, 46, marks=pytest.mark.xfail(
        strict=True, reason="DISAGREEMENT: 5 m free wall buckled at 46 layers (Table 11); lithocam's Greenhill "
        "indicator with the mean modulus predicts 36 (-22 %). Conservative but outside 15 %. The authors suspect "
        "accelerated curing after about 20 min of printing (p.13).")),
])
def test_suiker2020_free_walls_curing_rate_buckling(prior, b, Tl, measured):
    """Free walls of the curing-rate series (Table 10 stiffness, calibrated by the authors on these walls, so not an
    independent input). Buckling layer only. lithocam: 23, 28, 36."""
    r = bd.check(_schedule(_line(b), Tl, 80), "concrete", prior("suiker2020_t10", SUIKER_T10))
    assert r.first_buckle is not None
    assert 0.85 * measured <= r.first_buckle <= measured, r.first_buckle


# ---------------------------------------------------------------- Wolfs & Suiker 2019 (lithocam's default prior)
@pytest.mark.parametrize("b, Tl, measured", [
    (1000, 9.6, 21),
    pytest.param(5000, 48.0, 27, marks=pytest.mark.xfail(
        strict=True, reason="DISAGREEMENT: measured 27, lithocam 20 (-26 %): conservative, outside 15 %.")),
    pytest.param(10400, 99.8, 46, marks=pytest.mark.xfail(
        strict=True, reason="DISAGREEMENT: measured 46, lithocam 22 (-52 %). The mean-modulus Greenhill indicator "
        "barely gains from the longer layer time; the paper's own linear-curing model also falls short here and "
        "needs a quadratic curing term (Eq. 45-47).")),
])
def test_wolfs2019_free_walls_default_prior(b, Tl, measured):
    """lithocam's default concrete prior ('wolfs_mortar') carries this paper's E(t) (Eq. 44). Free walls of 60 mm,
    9.5 mm layers. First failure must be buckling (the authors: plastic collapse not critical)."""
    r = bd.check(_schedule(_line(b), Tl, 80, w=60.0), "concrete", "default")
    n, mode = _first(r)
    assert mode == "buckling"
    assert 0.85 * measured <= n <= measured, n


# ---------------------------------------------------------------- Wu 2024 earth (sourced earth_cob rows)
def test_wu2024_earth_column_collapse_layer_inside_the_observed_band():
    """lithocam's earth path (rho g H > sqrt(3) tau_y, constant tau_y) on 15 mm layers predicts collapse at layer 27
    (H 0.405 m). Observed: cracks in the bottom strip at 26, obvious compression at 28, printing stopped at 30. The
    prediction lies inside 26-28; it is 2 layers above the authors' stated limit of 25 (0.375 m), i.e. not
    conservative against that limit."""
    r = bd.check([dict(t_start_s=30.0 * k, t_end_s=30.0 * (k + 1), height_mm=15.0) for k in range(40)], "earth_cob")
    assert 26 <= r.first_collapse <= 28
    assert r.first_collapse - 25 == 2
    tau = pm.value("earth_cob", "yield_stress_fresh")["value"]
    rho = pm.value("earth_cob", "density_fresh")["value"]
    assert (tau, rho) == (3891.0, 1700.0)          # Wu 2024 preprint p.12 (3891 Pa) and p.13 (1700 kg/m3)


# ---------------------------------------------------------------- Suiker 2020 square, flat side as a free wall
@pytest.mark.xfail(strict=True, reason="DISAGREEMENT: Roussel 2018's per-metre wall criterion (Eq. 1-2), applied to one "
                   "flat side of Suiker's large square as a free wall (lithocam's Greenhill indicator on that side), "
                   "predicts buckling at layer 19 against the measured 27-28 (-30 %): conservative, outside 15 %. On "
                   "the small square it predicts buckling at 19 where plastic collapse was seen at 23 (wrong mode). "
                   "The corners stiffen the sides; none of the papers read gives a criterion for that. Not tuned.")
def test_suiker2020_large_square_flat_side_as_free_wall_roussel2018(prior):
    """The only flat-wall buckling criterion in the 2026-11-15 papers is the slender-wall one, Roussel 2018 Eq. 1-2
    (Ivanova 2022 Eq. 18 is the same), which ignores any support at the ends. Checked here on one side of the large
    square (side 500 mm between centre lines, corner radius 50 mm, so a 400 mm flat side; for a thin strip I/A = w^2/12
    does not depend on its length). Acceptance as above: buckling, conservative and within 15 % of 27."""
    r = bd.check(_schedule(_line(400), 19.2, 60), "concrete", prior("suiker2020", SUIKER_T3))
    n, mode = _first(r)
    assert _accept(n, mode, 27, "buckling"), (n, mode)


# ---------------------------------------------------------------- Kruger 2019 (circular column, plastic collapse)
KRUGER_TAU = dict(tauS=2995.0, tauD=678.0, R_thix=6.7, A_thix=1.1, rho=2150.0)   # Table 4 p.12 (Pa, Pa/s, kg/m3)
KRUGER_TL = 785.0 / 60.0          # s per layer: path 785 mm at 60 mm/s (Table 2; p.10: 13.08 s)


def _kruger(prior, f_tau):
    """lithocam's concrete path on Kruger's column with fc = f_tau x tau_S(t), tau_S the paper's bilinear build-up
    (Eq. 1-3), i.e. lithocam's 'refloc' law with rD = tau_D/tau_S and t_rf = (tau_S - tau_D)/R_thix. Kruger reports no
    stiffness: the schedule carries no section, so no buckling indicator runs, and E is left undefined (nan)."""
    k = KRUGER_TAU
    p = dict(source="Kruger et al. 2019 Autom Constr 106:102904, Table 4 and Eq. 1-3, 18", rho_kg_m3=k["rho"],
             E0_Pa=float("nan"), dE_dt_Pa_per_min=float("nan"), fc0_Pa=f_tau * k["tauS"],
             dfc_dt_Pa_per_min=f_tau * k["A_thix"] * 60.0)
    bu = bd.BuildUp("refloc", rD=k["tauD"] / k["tauS"], t_rf_min=(k["tauS"] - k["tauD"]) / k["R_thix"] / 60.0,
                    label="refloc: Kruger 2019 Eq. 1-3")
    sched = [dict(t_start_s=KRUGER_TL * i, t_end_s=KRUGER_TL * (i + 1), height_mm=10.0) for i in range(100)]
    return bd.check(sched, "concrete", prior("kruger2019", p), build_up=bu)


def test_kruger2019_column_collapse_with_the_papers_confinement_factor(prior):
    """Measured: plastic collapse after layer 60, no buckling (Table 6, p.11). With the paper's own stress conversion,
    sigma_1 = 2 F_AR tau and F_AR = 1.7 (Eq. 18, Table 2), lithocam's collapse check with the refloc law gives 55, the
    paper's own model value (Table 5), 8.3 % early: conservative and within 15 %. This checks lithocam's refloc law
    and stacking against the paper's closed form (Eq. 26) and the column; F_AR enters through the material input, not
    through a change of lithocam."""
    r = _kruger(prior, 2.0 * 1.7)
    assert r.first_collapse == 55
    assert _accept(r.first_collapse, "collapse", 60, "collapse")


@pytest.mark.xfail(strict=True, reason="DISAGREEMENT: with lithocam's own yield-stress conversion (fc = sqrt(3) tau, von "
                   "Mises, as in buildability.py and Roussel 2018 / Ivanova 2022 Eq. 7) and no confinement, Kruger's "
                   "column collapses at layer 20 against the measured 60 (-67 %): conservative, outside 15 %. Kruger's "
                   "Tresca conversion with F_AR 1.7 (Eq. 18) gives 55; F_AR 1.0 gives 29. Not tuned.")
def test_kruger2019_column_collapse_with_lithocams_von_mises_conversion(prior):
    r = _kruger(prior, math.sqrt(3.0))
    assert _accept(r.first_collapse, "collapse", 60, "collapse"), r.first_collapse


# ---------------------------------------------------------------- Ivanova 2022 (hollow cylinders; numbers only)
# mix: (rho kg/m3 Table 1, layer width mm Table 3, layers at collapse Table 3 (None: 40 printed, no collapse),
#       UUCT 'real' sigma_max kPa and rate kPa/min, CUCT sigma_max kPa and rate, CUCT E 'calc.' MPa and rate MPa/min)
IVANOVA = {
    "2-NA": (2144, 80, 28, 11.25, 0.34, 11.11, 0.43, 0.98, 0.026),
    "2-StF0.75": (2228, 80, 27, None, None, 25.49, 0.47, 1.76, 0.025),
    "2-PF0.5": (2169, 90, 23, None, None, 17.76, 0.38, 0.37, 0.009),
    "2-Clay0.1": (2181, 88, 31, 7.35, 0.17, 18.75, 0.46, 0.48, 0.016),
    "2-CE0.1": (2005, 65, 34, 10.50, 0.11, 23.05, 0.24, 0.46, 0.006),
    "2-Acc4": (2155, 92, None, 23.34, 0.85, 47.81, 2.48, 1.27, 0.068),
    "8-NA": (2227, 80, 33, 6.65, 0.10, 20.20, 0.32, 0.68, 0.013),
    "8-CA": (2217, 62, None, 30.85, 0.45, 52.87, 1.46, 1.03, 0.028),
}


def _ivanova(prior, mix, test="UUCT", n=40):
    """lithocam on Ivanova's cylinder: centre-line radius 200 mm, h0 30 mm, 0.9 min per layer (the measured average,
    p.10), linear build-up of strength and E (Eq. 12-13). Poisson's ratio is not reported: lithocam's default (0.3)
    applies, and it enters only the shell indicator."""
    rho, w, _, su, sud, sc, scd, E, Ed = IVANOVA[mix]
    s, sd = (su, sud) if test == "UUCT" else (sc, scd)
    p = dict(source="Ivanova et al. 2022 CCR 156:106764, Tables 1, 3, 4", rho_kg_m3=float(rho), E0_Pa=E * 1e6,
             dE_dt_Pa_per_min=Ed * 1e6, fc0_Pa=s * 1e3, dfc_dt_Pa_per_min=sd * 1e3)
    th = np.linspace(0.0, 2 * math.pi, 361)
    circle = np.c_[200.0 * np.cos(th), 200.0 * np.sin(th)]
    tl = 54.0
    sched = bd.schedule_from_job_times([[circle]] * n, [k * tl for k in range(n)], [(k + 1) * tl for k in range(n)],
                                       [30.0] * n, float(w))
    return bd.check(sched, "concrete", prior("ivanova2022", p))


def _iv_miss(mix, text):
    return pytest.param(mix, marks=pytest.mark.xfail(strict=True, reason="DISAGREEMENT: " + text + "; Ivanova Eq. 16 "
                                                     "with the same inputs agrees with lithocam within one layer. "
                                                     "Not tuned."))


@pytest.mark.parametrize("mix", [
    _iv_miss("2-NA", "lithocam 35 against 28 measured (+25 %, NOT conservative)"),
    _iv_miss("2-Clay0.1", "lithocam 16 against 31 measured (-48 %)"),
    _iv_miss("2-CE0.1", "lithocam 22 against 34 measured (-35 %)"),
    _iv_miss("8-NA", "lithocam 12 against 33 measured (-64 %)"),
])
def test_ivanova2022_cylinder_collapse_layer_from_unconfined_strength(prior, mix):
    """lithocam's collapse check is unconfined, so its input is the UUCT strength ('real', lateral strain corrected).
    Acceptance, stated before the comparison: the first predicted failure is conservative and within 15 % of the layer
    at collapse. The mode is not compared: the authors could not separate material failure, buckling and defects
    (p.10). All four miss; the paper itself reports that UUCT predicts poorly (p.14)."""
    measured = IVANOVA[mix][2]
    n, _ = _first(_ivanova(prior, mix))
    assert n is not None and 0.85 * measured <= n <= measured, n


@pytest.mark.parametrize("mix", ["2-Acc4", "8-CA"])
def test_ivanova2022_accelerated_mixes_stand_40_layers(prior, mix):
    """The two accelerated mixes reached the printer's 40 layers (1.2 m) without collapse (Table 3, p.10). lithocam,
    with their UUCT strength and CUCT stiffness, predicts no collapse and no buckling within 40 layers."""
    r = _ivanova(prior, mix)
    assert r.first_collapse is None and r.first_buckle is None


@pytest.mark.parametrize("mix", sorted(IVANOVA))
def test_ivanova2022_no_buckling_within_40_layers(prior, mix):
    """Ivanova p.15: a 40-layer cylinder needs E above 0.21-0.23 MPa only (Eq. 19), below every measured E, and no clear
    buckling was seen. lithocam's buckling indicators (Greenhill and shell) with the CUCT stiffness stay below 1 for 40
    layers for all eight mixes. Collapse is not compared here (CUCT strength is confined)."""
    r = _ivanova(prior, mix, test="CUCT")
    assert r.first_buckle is None
    assert max(row.U_greenhill or 0.0 for row in r.rows) < 1.0 and max(row.U_shell or 0.0 for row in r.rows) < 1.0


# ---------------------------------------------------------------- Gu & Khayat 2024 (straight walls; numbers only)
@pytest.mark.xfail(strict=True, reason="DISAGREEMENT: Gu & Khayat 2024's HFA60-R1 wall collapsed plastically after 10 "
                   "layers of 15 mm (Table 6) with a static yield stress below 760 Pa at the time of failure (p.10). "
                   "lithocam's yield-stress check (rho g H > sqrt(3) tau) with tau = 760 Pa and the lightest unit weight "
                   "of the series (2189 kg/m3, p.13) predicts collapse at layer 5 (-50 %): conservative, outside 15 %; "
                   "a lower tau or a heavier mix only makes it earlier. Same direction as Kruger 2019. Not tuned.")
def test_gu2024_plastic_collapse_layer_from_the_yield_stress_at_failure():
    """Gu & Khayat 2024, Cem Concr Res 182:107552, doi 10.1016/j.cemconres.2024.107552 (Elsevier; the PDF reserves
    text and data mining, local TDM confirmed by the user; numbers only): straight walls 300 mm long, 48 mm wide,
    15 mm layers, 6.5 s per layer (Table 4 and p.4). Using the static yield stress AT FAILURE removes any build-up law
    from the check: collapse is predicted when rho g H > sqrt(3) tau(failure). tau < 760 Pa and rho >= 2189 kg/m3 make
    5 an upper bound on lithocam's layer. Acceptance as above: collapse, conservative and within 15 % of 10."""
    sched = [dict(t_start_s=6.5 * k, t_end_s=6.5 * (k + 1), height_mm=15.0) for k in range(20)]
    r = bd.check(sched, "mortar (Gu 2024 HFA60-R1)", yield_stress_Pa=760.0, density_kg_m3=2189.0,
                 user_source="Gu & Khayat 2024 CCR 182:107552, p.10 (tau < 760 Pa at failure), p.13 (unit weight)")
    assert r.first_collapse is not None and r.first_collapse <= 5
    assert _accept(r.first_collapse, "collapse", 10, "collapse"), r.first_collapse
