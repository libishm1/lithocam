# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Green-state trimming after printing: strength laws and their sources, the window bounds by hand, user mix data,
and the studio step print_trim (refuse / warn, stock removal, post read-back)."""
import math
from pathlib import Path

import numpy as np
import pytest

from cable_example import EXAMPLE_CABLE, example_cable  # noqa: E402,F401

from lithocam.printing import buildability, geom, materials, trimming
from needs_core import needs_core  # noqa: E402


def _law(**kw):
    return trimming.green_law("concrete", "default", buildability.law("linear"), **kw)


def test_concrete_law_is_the_prior_with_its_validity():
    law = _law()
    p = materials.concrete_prior("default")
    k = buildability.k_phi(20.0)
    assert float(law.tau_y(0.0)) == pytest.approx(k * p["fc0_Pa"])
    assert float(law.tau_y(30.0)) == pytest.approx(k * (p["fc0_Pa"] + 30 * p["dfc_dt_Pa_per_min"]))
    assert law.valid_max_min == 90.0 and "10.1016/j.cemconres.2018.02.001" in law.sources["validity"]
    assert law.mu_p == materials.PRIORS["bingham_mortar_cfd"]["mu_p_Pa_s"]
    assert law.set_min is None and "ASTM C403" in law.sources["set"]


def test_wire_sag_closes_the_window_where_the_hand_formula_says():
    law = _law()
    tool = trimming.WireTool(d_mm=1.0, span_mm=400.0, tension_N=500.0, speed_mm_s=10.0, sag_tol_mm=0.5)
    contact = 45.0
    # sag = Np tau d Lc S / (4 T) <= tol  ->  tau_max = 4 T tol / (Np d Lc S)
    tau_max = 4 * 500.0 * 0.0005 / (trimming.NP_ROUGH * 0.001 * 0.045 * 0.4)
    p = materials.concrete_prior("default")
    k = buildability.k_phi(20.0)
    t_max = (tau_max / k - p["fc0_Pa"]) / p["dfc_dt_Pa_per_min"]
    w = trimming.window(law, tool, 0.0, 0.0, 0.05, contact, step_min=0.25)
    assert w["closed_by"] == ["wire_sag"]
    assert w["to_min"] == pytest.approx(t_max, abs=0.25)
    assert w["unchecked"] == ["initial_set"]


def test_ball_force_and_bingham_number_by_hand():
    law = _law()
    tool = trimming.BallTool(d_mm=10.0, rpm=0.0, depth_mm=3.0, chip_mm=0.5, feed_mm_s=20.0, F_max_N=0.5)
    c = trimming.check_window(law, tool, 10.0, 12.0, 0.1)
    tau = float(law.tau_y(10.0))
    A = 3.0 * 2 * math.sqrt(3.0 * 7.0) * 1e-6
    assert c.force_N == pytest.approx((2 + math.pi) * tau * A)
    bn = next(v for v in c.verdicts if v.name == "plastic_cut")
    assert bn.value == pytest.approx(tau * 0.0005 / (7.5 * 0.020))
    # the plastic-cut check uses the edge speed of a turning tool (pi D n)
    fast = trimming.BallTool(d_mm=10.0, rpm=2000.0, depth_mm=3.0, chip_mm=0.5)
    assert trimming.check_window(law, fast, 10.0, 12.0, 0.1).status == "too_early"


def test_self_weight_margin_opens_the_window():
    law = _law()
    tool = trimming.BallTool(rpm=0.0)
    H = 0.25                                         # rho g H = 5.15 kPa; 1.5 x that needs f_c of 7.7 kPa
    w = trimming.window(law, tool, 0.0, 5.0, H)
    p = materials.concrete_prior("default")
    need = 1.5 * p["rho_kg_m3"] * 9.81 * H
    t_open = (need - p["fc0_Pa"]) / p["dfc_dt_Pa_per_min"] - 5.0
    assert w["opened_by"] == ["self_weight"] and w["from_min"] == pytest.approx(t_open, abs=0.5)


def test_user_mix_data_replace_the_prior_and_set_time_refuses():
    law = _law(fc0_Pa=8000.0, dfc_Pa_per_min=300.0, valid_max_min=180.0, set_min=150.0, data_source="lab test X")
    assert law.sources["f_c(t)"] == "lab test X" and law.valid_max_min == 180.0
    tool = trimming.BallTool(rpm=0.0)
    assert trimming.check_window(law, tool, 100.0, 100.0, 0.1).status == "inside"
    late = trimming.check_window(law, tool, 160.0, 160.0, 0.1)
    assert late.status == "too_late" and late.failed()[0].name == "initial_set"


def test_earth_law_interpolates_the_sourced_yield_stresses():
    law = trimming.green_law("earth_cob")
    assert float(law.tau_y(0.0)) == pytest.approx(3891.0)
    assert float(law.tau_y(1440.0)) == pytest.approx(5868.0)
    assert "10.1016/j.conbuildmat.2024.139082" in law.sources["f_c(t)"]
    assert trimming.green_law("clay") is None          # no sourced row: the user must give one


def test_window_scan_with_numpy_ages_reports_the_validity_limit():
    w = trimming.window(_law(), trimming.BallTool(rpm=0.0), np.float64(0.0), np.float64(1.0), 0.05)
    assert w["to_min"] == pytest.approx(90.0, abs=0.5) and w["closed_by"] == ["law_validity"]


# ---------------------------------------------------------------- studio
def _print_and_trim(tmp_path, **trim):
    from lithocam.studio import api
    stl = tmp_path / "c.stl"
    geom.write_stl(stl, geom.cylinder_mesh(100 + 27.5, 80, 32))
    s = api.Session("ur10e")
    example_cable(s, wide=True)   # EXAMPLE: the plan turns the wrist past 270 deg (tests/cable_example.py)
    s.station.spindle = "ur10e_concrete_nozzle"
    s.station.cell_io = str(Path(__file__).resolve().parents[2] / "examples" / "data" / "print_ur10e_concrete_io.json")
    s.set_work_frame([0.55, 0.0, -0.35])
    s.load_part(str(stl))
    s.program("P").add("print_spiral", material="concrete", mix="default", nozzle=50.0, width=55.0, height=20.0,
                       bead_shape="rectangle", speed=40.0, check_samples=3)
    s.program("P").add("print_trim", tcp_z=250.0, **trim)
    return s, s.simulate("P")


@needs_core
def test_trim_step_wire_inside_cuts_and_posts(tmp_path):
    from lithocam.studio import trim_ops
    s, r = _print_and_trim(tmp_path, tool="wire", cure_min=0.1, wire_tension=500.0)
    assert r.ok, r.errors
    t = trim_ops.results(r.expansion)[0]
    assert t.status == "inside_unchecked" and t.unreachable == 0
    assert t.removed_mm3 > 0 and t.remaining_mm3 > 0
    assert any("initial_set" in m for m in r.messages)
    txt = s.post("P", collisions=False, allow_no_collisions=True)                                     # the joint read-back gate runs inside
    assert "trim source" in txt


@needs_core
def test_trim_step_refuses_or_warns_outside_the_window(tmp_path):
    _, r = _print_and_trim(tmp_path, tool="wire", cure_min=60.0, wire_tension=500.0)
    assert any("outside the green-state window (too_late)" in e and "wire sag" in e for e in r.errors)
    _, r = _print_and_trim(tmp_path, tool="ball", cure_min=120.0, window="warn")
    assert not any("green-state" in e for e in r.errors)
    assert any(m.startswith("WARNING") and "strength data" in m for m in r.messages)


@needs_core
def test_trim_step_needs_a_print_before_it(tmp_path):
    from lithocam.studio import api
    s = api.Session("ur10e")
    s.program("P").add("print_trim", tool="wire", cure_min=5.0)
    r = s.simulate("P")
    assert any("needs a print step before it" in e for e in r.errors)
