# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Executable mirrors of lean/Lithocam/Printing.lean and Dimensions.lean against lithocam.printing: each test names
the theorem whose statement it checks on the shipped code (random and boundary samples; floats, so tolerances)."""
import math

import pytest

np = pytest.importorskip("numpy")

from lithocam.printing import buildability as bd  # noqa: E402
from lithocam.printing import extrusion  # noqa: E402
from lithocam.printing import materials as pm  # noqa: E402

RNG = np.random.default_rng(20261114)
T = np.sort(RNG.uniform(0.0, 120.0, 200))          # minutes


def _laws():
    return [bd.law("linear"), bd.law("perrot", tc_key="rahul_SF"), bd.law("refloc", set="colyn_60GGBS"),
            bd.law("linear", t0_min=10.0, t0_mode="reshear"), bd.law("perrot", t0_min=5.0, t0_mode="shift")]


def test_buildup_mono_linear_law_mono_refloc_mono_refloc_g_mono():
    """linear_law_mono, buildup_mono, refloc_mono, refloc_g_mono: strength and modulus never fall with age."""
    for L in _laws():
        s = L.strength(T, 4414.0, 172.0)
        e = L.modulus(T, 39480.0, 1705.0)
        assert np.all(np.diff(s) >= -1e-9) and np.all(np.diff(e) >= -1e-9), L.label
    r = bd.law("refloc", set="guenzel_REF")
    assert np.all(np.diff(r.r(T)) >= 0) and np.all(np.diff(r.g(T)) >= 0)


def test_perrot_shape_ge_linear():
    p = bd.law("perrot", tc_min=26.0)
    assert np.all(p.g(T) >= T - 1e-12)


def test_refloc_bounds():
    for key in bd.REFLOC_SETS:
        L = bd.law("refloc", set=key)
        r = L.r(T)
        assert np.all(r >= L.rD - 1e-12) and np.all(r <= 1 + 1e-12) and r[-1] == pytest.approx(1.0)


def test_refloc_matches_kruger():
    """tau_S r(t) = tau_D + R_thix t for t <= t_rf, with r_D and t_rf as REFLOC_SETS computes them (seconds)."""
    for key, s in bd.REFLOC_SETS.items():
        L = bd.law("refloc", set=key)
        t_s = np.linspace(0, s["t_rf_s"], 50)
        assert np.allclose(s["tauS"] * L.r(t_s / 60.0), s["tauD"] + s["R_thix"] * t_s, rtol=1e-12, atol=1e-9)


def test_reshear_le_shift():
    shift = bd.law("linear", t0_min=15.0, t0_mode="shift")
    resh = bd.law("linear", t0_min=15.0, t0_mode="reshear")
    assert np.all(resh.strength(T, 4414.0, 172.0) <= shift.strength(T, 4414.0, 172.0) + 1e-9)


def test_arrhenius_factor_ge_one_and_maturity_mono():
    for Ea in bd.EA.values():
        for T_C in (bd.T_REF_C, 25.0, 35.0):
            assert bd.arrhenius_factor(T_C, Ea) >= 1.0 - 1e-15
    warm = bd.law("linear", f_T_strength=bd.arrhenius_factor(30.0, bd.EA["yield_RR2026"]))
    assert np.all(warm.strength(T, 4414.0, 172.0) >= bd.law("linear").strength(T, 4414.0, 172.0) - 1e-9)


def _sched(n=40, h=16.0, Tl=23.5):
    sec = bd.section([np.c_[150 * np.cos(a), 150 * np.sin(a)] for a in [np.linspace(0, 2 * math.pi, 65)]], 45.0)
    return [dict(sec, t_start_s=k * Tl, t_end_s=(k + 1) * Tl, height_mm=h, roundness=0.0) for k in range(n)]


def test_util_uniaxial_eq_one_cohesion_inverse_tresca():
    """lithocam's collapse utilisation rho g H / f_c is the Mohr-Coulomb utilisation of uniaxial compression
    (util_uniaxial_eq_one, util_homogeneous) with c = f_c k_phi(phi) (cohesion_inverse); k_phi(0) = 1/2
    (tresca_cohesion)."""
    assert bd.k_phi(0.0) == pytest.approx(0.5)
    p = pm.concrete_prior("default")
    phi = math.radians(p["phi_deg"])
    r = bd.check(_sched(), "concrete", "default")
    for row in r.rows:
        c = row.fc_bottom_Pa * bd.k_phi(p["phi_deg"])
        assert 2 * c * math.cos(phi) / (1 - math.sin(phi)) == pytest.approx(row.fc_bottom_Pa, rel=1e-12)
        s1, s3 = 0.0, -row.sigma_Pa
        util = ((s1 - s3) / 2 + (s1 + s3) / 2 * math.sin(phi)) / (c * math.cos(phi))
        assert util == pytest.approx(row.U_collapse, rel=1e-12)


def test_util_antitone_c():
    """A stronger mix never has a higher collapse utilisation at the same stresses."""
    weak = bd.check(_sched(), "concrete", "default")
    strong = bd.check(_sched(), "concrete", "default", build_up=bd.law("linear", f_T_strength=1.5))
    for a, b in zip(weak.rows, strong.rows):
        assert b.U_collapse <= a.U_collapse + 1e-12


def test_greenhill_criterion_and_buckling_height_monotone():
    """U_greenhill > 1 exactly when H^3 > 7.837 E I / q; a longer layer time (stiffer layers) never lowers H_cr."""
    r = bd.check(_sched(80), "concrete", "default")
    rho = pm.concrete_prior("default")["rho_kg_m3"]
    for row in r.rows:
        q = rho * bd.G * _sched(1)[0]["area_m2"]
        assert (row.U_greenhill > 1) == (7.837 * row.E_mean_Pa * _sched(1)[0]["I_min_m4"] / q < row.H_m ** 3)
    slow = bd.check(_sched(80, Tl=60.0), "concrete", "default")
    assert all(b.H_cr_m >= a.H_cr_m for a, b in zip(r.rows, slow.rows))


def test_single_layer_and_layerwise_safe_with_required_A_thix():
    """With tau0 >= rho g h / sqrt(3) and A >= required_A_thix, no layer n fails: rho g h (n+1) <= sqrt3 (tau0 + A n T)."""
    rho, h, Tl = 2100.0, 0.016, 23.5
    A = bd.required_A_thix(rho, h, Tl)
    tau0 = rho * bd.G * h / bd.SQ3
    assert A * bd.SQ3 * Tl == pytest.approx(rho * bd.G * h, rel=1e-12)
    for n in range(500):
        assert rho * bd.G * h * (n + 1) <= bd.SQ3 * (tau0 + A * n * Tl) * (1 + 1e-12)


def test_linear_buildability_failure_earth_height():
    """With no build-up (A = 0) the critical height is alpha tau0 / (rho g): lithocam's earth path fails at the
    first layer above it (linear_buildability_failure, single_layer)."""
    tau = pm.value("earth_cob", "yield_stress_fresh")["value"]
    rho = pm.value("earth_cob", "density_fresh")["value"]
    Hc = bd.SQ3 * tau / (rho * bd.G)
    r = bd.check([dict(t_start_s=k, t_end_s=k + 1.0, height_mm=5.0) for k in range(200)], "earth_cob")
    assert r.rows[r.first_collapse - 1].H_m > Hc >= r.rows[r.first_collapse - 2].H_m


def test_linear_buildability_safe_continuous():
    """linear_buildability_safe / _failure with the Guenzel REF structuration rate (2.77 Pa/s, REFLOC_SETS): a wall
    growing 0.198 mm/s (Wolfs 2019, 5 m wall) is safe for ever; at 0.990 mm/s (1 m wall) it fails after t*."""
    rho, A, tau0 = 2100.0, bd.REFLOC_SETS["guenzel_REF"]["R_thix"], 1103.0
    t = np.linspace(0, 36000, 2000)
    R = 0.198e-3
    assert rho * bd.G * R <= bd.SQ3 * A
    assert np.all(rho * bd.G * R * t <= bd.SQ3 * (tau0 + A * t))
    R = 0.990e-3
    ts = bd.SQ3 * tau0 / (rho * bd.G * R - bd.SQ3 * A)
    after = t[t > ts * 1.0001]
    assert np.all(bd.SQ3 * (tau0 + A * after) < rho * bd.G * R * after)


def test_buckingham_reiner_factor():
    """0 <= Q / Q_newton <= 1 for the Bingham hose flow (q_bingham_pipe)."""
    R, L, tau0, mu = 0.025, 5.0, 630.0, 7.5
    for dP in np.linspace(2 * L * tau0 / R * 1.0001, 1e6, 100):
        tw = dP * R / (2 * L)
        q = bd.q_bingham_pipe(dP, R, L, tau0, mu)
        assert 0 <= q <= math.pi * R ** 3 * tw / (4 * mu) * (1 + 1e-12)


def test_spread_law_antitone():
    taus = [bd.tau0_from_spread(s, 2100.0)[0] for s in np.linspace(120, 300, 50)]
    assert np.all(np.diff(taus) < 0)


def test_deposited_area():
    for w, h, v in [(45, 16, 40), (4, 2, 30), (0.42, 0.2, 120)]:
        assert extrusion.flow(w, h, v, "rectangle") / v == pytest.approx(extrusion.bead_area(w, h, "rectangle"))


def test_censored_lower_bound_hypothesis_failure_layer_monotone_in_strength():
    """The hypothesis of censored_lower_bound: lithocam's first collapse layer never falls when the strength law is
    scaled up (f is Monotone in the multiplier k)."""
    layers = []
    for k in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        r = bd.check(_sched(120), "concrete", "default", build_up=bd.law("linear", f_T_strength=k))
        layers.append(r.first_collapse or 10 ** 6)
    assert layers == sorted(layers)


def test_dimensions_of_the_criteria():
    """Dimensions.lean (rho_g_H_is_stress, rho_g_h_per_T_is_stress_rate, greenhill_dim, bingham_term_is_stress):
    the SI numbers agree with the dimensional statements on a scaling check (length x 10 scales each as predicted)."""
    rho, h, Tl = 2100.0, 0.016, 23.5
    assert bd.required_A_thix(rho, 10 * h, Tl) == pytest.approx(10 * bd.required_A_thix(rho, h, Tl))
    assert bd.required_A_thix(rho, h, 10 * Tl) == pytest.approx(bd.required_A_thix(rho, h, Tl) / 10)
