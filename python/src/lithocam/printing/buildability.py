# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported from the author's earlier 3DCP simulation kit (same author), relicensed under Apache-2.0 by the author.
"""Per-layer buildability of a printed wall from the robot's layer schedule: plastic collapse and buckling
utilisation over time (sim3dcp/analytical.py, thixotropy.py and flow.py of the kit, numpy only).

Criteria (kit analytical.py):
  plastic collapse of the bottom layer carrying n layers:  U = rho g H_n / f_c(age of the bottom layer)
  (unconfined strength; for a yield stress material f_c = sqrt(3) tau_y, von Mises)
  Greenhill self-weight buckling of the section (indicator):  H_cr = (7.837 E I / q)^(1/3), q = rho g A, U = H / H_cr
  local axial shell buckling of a near-circular wall (indicator): sigma_cr = E t / (R sqrt(3 (1 - nu^2)))
E is the mean over the layers' ages (Greenhill) or the bottom layer's (shell), as in the kit. These are indicators;
the kit's FE model (fe_buildability.py, scikit-fem) is the reference and is not ported (`fe_out_of_process`).

Build-up laws (kit thixotropy.py), the prior's magnitudes kept and only the time shape changed:
  linear   g = t                                              Roussel 2006, doi 10.1016/j.cemconres.2006.05.025
  perrot   g = tc (exp(t/tc) - 1)                             Perrot, Rangeard & Pierre 2016, doi 10.1617/s11527-015-0571-0
  refloc   r = rD + (1 - rD) min(t, t_rf)/t_rf, g = max(t - t_rf, 0)
                                                              Kruger et al. 2019 as in Colyn et al. 2024,
                                                              doi 10.1016/j.conbuildmat.2024.135474
with the material age at deposition t0 ('shift' or 'reshear', f_irr from El Bitouri 2023, doi
10.3390/civileng4040066) and the Arrhenius equivalent-age factor (Robens-Radermacher et al. 2026, doi
10.1617/s11527-025-02931-3).

Pumping (kit flow.py): Buckingham-Reiner flow of a Bingham fluid in a hose, an upper bound on the pressure (no
lubrication layer: Choi 2013, doi 10.1016/j.cemconres.2013.07.007). The hose bore is a required input.
Slump flow to yield stress (Roussel & Coussot 2005, doi 10.1122/1.1879041): only without table drops.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from . import materials

G = 9.81
SQ3 = math.sqrt(3.0)
R_GAS = 8.314462618

# kit thixotropy.py: literature parameter sets, read from the source tables
REFLOC_SETS = {
    "guenzel_REF": dict(tauD=1103.0, tauS=1261.0, R_thix=2.77, A_thix=1.06,
                        src="Guenzel et al. 2024 Innov Infrastruct Solut 9:480, Table 3, REF; doi 10.1007/s41062-024-01788-9"),
    "guenzel_REF_3DPC": dict(tauD=520.0, tauS=1064.0, R_thix=2.10, A_thix=0.73,
                             src="Guenzel et al. 2024, Table 3, REF_3DPC; doi 10.1007/s41062-024-01788-9"),
    "colyn_50FA10SF": dict(tauD=1664.0, tauS=2133.4, R_thix=4.1, A_thix=0.55,
                           src="Colyn et al. 2024 CBM 419:135474, Tables 7-8, 50FA10SF; doi 10.1016/j.conbuildmat.2024.135474"),
    "colyn_40FA20MK60": dict(tauD=1757.5, tauS=2684.6, R_thix=6.2, A_thix=0.80,
                             src="Colyn et al. 2024, Tables 7-8, 40FA20MK60; doi 10.1016/j.conbuildmat.2024.135474"),
    "colyn_60GGBS": dict(tauD=2370.9, tauS=3990.2, R_thix=9.3, A_thix=0.61,
                         src="Colyn et al. 2024, Tables 7-8, 60GGBS; doi 10.1016/j.conbuildmat.2024.135474"),
}
for _v in REFLOC_SETS.values():
    _v["rD"] = _v["tauD"] / _v["tauS"]
    _v["t_rf_s"] = (_v["tauS"] - _v["tauD"]) / _v["R_thix"]
# Perrot characteristic time tc (min): Rahul et al. 2019 (doi 10.1016/j.cemconcomp.2018.12.014, p. 25); Perrot 2016
# as quoted by Rahul (secondary)
PERROT_TC_MIN = {"perrot2016_via_rahul": 26.0, "rahul_SF": 34.5, "rahul_NC": 41.5, "rahul_VMA": 46.0}
EA = {"yield_RR2026": 5855.0 * R_GAS, "modulus_RR2026": 5499.0 * R_GAS, "low_Skibicki2018": 34e3}
T_REF_C = 21.5
LAWS = ("linear", "perrot", "refloc")


def arrhenius_factor(T_C: float, Ea: float, Tref_C: float = T_REF_C) -> float:
    return math.exp(Ea / R_GAS * (1.0 / (Tref_C + 273.15) - 1.0 / (T_C + 273.15)))


@dataclass
class BuildUp:
    """Time shape of the build-up after deposition (t in minutes since the layer was placed)."""
    kind: str = "linear"
    tc_min: float = 40.0
    rD: float = 1.0
    t_rf_min: float = 0.0
    f_T_strength: float = 1.0
    f_T_stiffness: float = 1.0
    t0_min: float = 0.0
    t0_mode: str = "shift"
    f_irr: float = 0.073
    label: str = "linear (Roussel 2006)"
    meta: dict = field(default_factory=dict)

    def g(self, t_min, f_T=1.0):
        t = np.maximum(np.asarray(t_min, float), 0.0)
        if self.kind == "refloc":
            t = np.maximum(t - self.t_rf_min, 0.0)
        te = f_T * t
        if self.kind == "perrot":
            return self.tc_min * np.expm1(te / self.tc_min)
        return te

    def r(self, t_min):
        if self.kind != "refloc" or self.t_rf_min <= 0:
            return np.ones_like(np.asarray(t_min, float))
        t = np.maximum(np.asarray(t_min, float), 0.0)
        return self.rD + (1.0 - self.rD) * np.minimum(t, self.t_rf_min) / self.t_rf_min

    def value(self, base0, rate, t_min, f_T):
        t = np.asarray(t_min, float)
        if self.t0_min <= 0:
            return base0 * self.r(t) + rate * self.g(t, f_T)
        if self.t0_mode == "shift":
            return base0 + rate * self.g(t + self.t0_min, f_T)
        kept = self.f_irr * rate * float(self.g(np.array(self.t0_min), f_T))
        return base0 * self.r(t) + kept + rate * self.g(t, f_T)

    def strength(self, t_min, fc0, dfc):
        return self.value(fc0, dfc, t_min, self.f_T_strength)

    def modulus(self, t_min, E0, dE):
        return self.value(E0, dE, t_min, self.f_T_stiffness)


def law(name: str = "linear", **kw) -> BuildUp:
    """A build-up law: "linear", "perrot" (tc_min, or tc_key from PERROT_TC_MIN) or "refloc" (set = a REFLOC_SETS
    key)."""
    if name == "linear":
        return BuildUp("linear", **kw)
    if name == "perrot":
        key = kw.pop("tc_key", "rahul_VMA")
        tc = kw.pop("tc_min", PERROT_TC_MIN[key])
        return BuildUp("perrot", tc_min=tc, label="perrot tc {:g} min ({})".format(tc, key), **kw)
    if name == "refloc":
        s = REFLOC_SETS[kw.pop("set", "guenzel_REF")]
        return BuildUp("refloc", rD=s["rD"], t_rf_min=s["t_rf_s"] / 60.0, label="refloc: " + s["src"], meta=dict(s),
                       **kw)
    raise ValueError("law must be one of {}".format(LAWS))


def k_phi(phi_deg: float) -> float:
    p = math.radians(phi_deg)
    return (1 - math.sin(p)) / (2 * math.cos(p))


# ---------------------------------------------------------------- sections and schedules
def section(paths_xy: Sequence[np.ndarray], width_mm: float) -> Dict[str, float]:
    """Area (m2), centroid, least second moment I_min (m4), equivalent radius R and wall t (m) of one layer from its
    bead centre lines (mm) of width w: every segment is a thin w-wide strip."""
    A = 0.0
    S = np.zeros(2)
    segs = []
    for P in paths_xy:
        P = np.asarray(P, float)[:, :2]
        for a, b in zip(P[:-1], P[1:]):
            L = float(np.linalg.norm(b - a))
            if L > 1e-9:
                segs.append((a, b, L))
                A += L * width_mm
                S += L * width_mm * (a + b) / 2
    if A <= 0:
        return {"area_m2": 0.0, "I_min_m4": 0.0, "R_m": 0.0, "t_m": width_mm / 1000}
    c = S / A
    I = np.zeros((2, 2))
    w = width_mm
    for a, b, L in segs:
        m = (a + b) / 2 - c
        d = (b - a) / L
        n = np.array([-d[1], d[0]])
        I += L * w * (np.outer(m, m) + L * L / 12 * np.outer(d, d) + w * w / 12 * np.outer(n, n))
    Imin = float(np.linalg.eigvalsh(I)[0])
    pts = np.vstack([np.asarray(P, float)[:, :2] for P in paths_xy])
    R = float(np.mean(np.linalg.norm(pts - c, axis=1)))
    return {"area_m2": A * 1e-6, "I_min_m4": Imin * 1e-12, "R_m": R / 1000, "t_m": w / 1000,
            "centroid_mm": c.tolist()}


@dataclass
class LayerCheck:
    layer: int
    t_end_s: float
    H_m: float
    age_bottom_s: float
    sigma_Pa: float
    fc_bottom_Pa: Optional[float]
    U_collapse: Optional[float]
    E_mean_Pa: Optional[float]
    H_cr_m: Optional[float]
    U_greenhill: Optional[float]
    U_shell: Optional[float]


@dataclass
class Buildability:
    material: str
    rows: List[LayerCheck]
    sources: Dict[str, str]
    notes: List[str]
    first_collapse: Optional[int] = None
    first_buckle: Optional[int] = None

    def summary(self) -> str:
        if not self.rows:
            return "buildability: no layers"
        last = self.rows[-1]
        mx_c = max((r.U_collapse or 0.0) for r in self.rows)
        mx_b = max((r.U_greenhill or 0.0) for r in self.rows)
        mx_s = max((r.U_shell or 0.0) for r in self.rows)
        return ("buildability ({}): {} layers, H {:.3f} m, bottom layer age {:.0f} s; max utilisation collapse "
                "{:.2f}, Greenhill {:.2f}, shell {:.2f}; first collapse at layer {}, first buckling at layer {}"
                .format(self.material, len(self.rows), last.H_m, last.age_bottom_s, mx_c, mx_b, mx_s,
                        self.first_collapse or "-", self.first_buckle or "-"))

    def table(self) -> List[Dict[str, object]]:
        return [r.__dict__.copy() for r in self.rows]


def check(schedule: Sequence[Dict[str, float]], material: str = "concrete", mix: str = "default",
          build_up: Optional[BuildUp] = None, yield_stress_Pa: float = 0.0, density_kg_m3: float = 0.0,
          user_source: str = "", shell_circularity: float = 0.15) -> Buildability:
    """Utilisation per layer. `schedule`: per layer {"t_start_s", "t_end_s", "height_mm", "area_m2", "I_min_m4",
    "R_m", "t_m", "roundness"} (roundness = std/mean of the loop radius; the shell check runs below
    `shell_circularity`). Concrete: the mix's active prior (materials.concrete_prior) with the build-up law.
    earth_cob: rho g H against sqrt(3) x the sourced fresh yield stress, with no build-up (no sourced law): a lower
    bound. clay or other: only with yield_stress_Pa and density_kg_m3 given (and `user_source`), else skipped."""
    notes: List[str] = []
    sources: Dict[str, str] = {}
    lay = list(schedule)
    if not lay:
        return Buildability(material, [], sources, ["no layers"])
    t0 = float(lay[0]["t_start_s"])
    E_of = None
    nu = 0.3
    if material == "concrete":
        p = materials.concrete_prior(mix)
        bu = build_up or BuildUp()
        rho = float(p["rho_kg_m3"])
        fc_of = lambda age_s: float(bu.strength(age_s / 60.0, p["fc0_Pa"], p["dfc_dt_Pa_per_min"]))  # noqa: E731
        E_of = lambda age_s: float(bu.modulus(age_s / 60.0, p["E0_Pa"], p["dE_dt_Pa_per_min"]))      # noqa: E731
        nu = float(p.get("nu", 0.3))
        sources = {"prior": "{} (mix {}, measured: {})".format(p["prior"], mix, p["measured"]),
                   "E(t), fc(t), phi": str(p["source"]), "rho": str(p.get("rho_source", "")),
                   "build-up law": bu.label, "criteria": "analytical criteria (plastic collapse, Greenhill, "
                                                         "local shell)"}
        notes.append("material inputs are the literature prior, not measurements of mix {}".format(mix))
    elif material == "earth_cob":
        rt = materials.value("earth_cob", "yield_stress_fresh")
        rr = materials.value("earth_cob", "density_fresh")
        rho = float(rr["value"])
        tau = float(rt["value"])
        fc_of = lambda age_s: SQ3 * tau      # noqa: E731
        sources = {"tau_y": rt["source"], "rho": rr["source"],
                   "criterion": "rho g H > sqrt(3) tau_y (analytical criterion, von Mises)"}
        notes.append("no sourced build-up law for earth: the fresh yield stress is held constant (a lower bound); "
                     "no sourced fresh stiffness: buckling skipped")
        hm = materials.value("earth_cob", "buildable_height_measured")
        notes.append("reference: Wu et al. 2024 measured {} m on a 300 x 300 mm column (predicted by this criterion: "
                     "{:.3f} m)".format(hm["value"], SQ3 * tau / (rho * G)))
    else:
        if yield_stress_Pa > 0 and density_kg_m3 > 0:
            rho, tau = float(density_kg_m3), float(yield_stress_Pa)
            fc_of = lambda age_s: SQ3 * tau     # noqa: E731
            sources = {"tau_y, rho": user_source or "given by the user (no source named)",
                       "criterion": "rho g H > sqrt(3) tau_y"}
            notes.append("constant yield stress (no build-up law given); buckling skipped (no stiffness)")
        else:
            return Buildability(material, [], {}, ["wall stability check SKIPPED: no sourced yield stress and density "
                                                   "for '{}' (materials.report: {})".format(
                                                       material, materials.report(material))])
    rows: List[LayerCheck] = []
    H = 0.0
    first_c = first_b = None
    for n, L in enumerate(lay, start=1):
        H += float(L["height_mm"]) / 1000.0
        age = float(L["t_end_s"]) - t0
        sig = rho * G * H
        fc = fc_of(age)
        Uc = sig / fc if fc > 0 else float("inf")
        Em = Hcr = Ug = Us = None
        if E_of is not None:
            ages = np.array([float(L["t_end_s"]) - float(l2["t_start_s"]) for l2 in lay[:n]])
            Em = float(np.mean([E_of(a) for a in ages]))
            A, I = float(L.get("area_m2", 0.0)), float(L.get("I_min_m4", 0.0))
            if A > 0 and I > 0:
                Hcr = (7.837 * Em * I / (rho * G * A)) ** (1.0 / 3.0)
                Ug = H / Hcr
            R, t = float(L.get("R_m", 0.0)), float(L.get("t_m", 0.0))
            if R > 0 and t > 0 and float(L.get("roundness", 1.0)) < shell_circularity:
                s_cr = E_of(age) * t / (R * math.sqrt(3 * (1 - nu ** 2)))
                Us = sig / s_cr
        rows.append(LayerCheck(n, float(L["t_end_s"]), H, age, sig, fc, Uc, Em, Hcr, Ug, Us))
        if first_c is None and Uc > 1:
            first_c = n
        if first_b is None and ((Ug or 0) > 1 or (Us or 0) > 1):
            first_b = n
    return Buildability(material, rows, sources, notes, first_c, first_b)


def required_A_thix(rho: float, h_m: float, layer_time_s: float) -> float:
    """Least structuration rate (Pa/s) so each layer interval adds one layer's worth of strength (kit
    thixotropy.roussel_required_A): rho g h / (sqrt(3) T)."""
    return rho * G * h_m / (SQ3 * layer_time_s)


def tau0_from_spread(spread_mm: float, rho: float, V_m3: Optional[float] = None):
    """Roussel & Coussot 2005 spread regime (no table drops): (tau0 Pa, mean height m). Default cone: ASTM C230
    mini cone 70/100 mm, 50 mm high."""
    V = V_m3 or math.pi * 0.050 / 12 * (0.070 ** 2 + 0.070 * 0.100 + 0.100 ** 2)
    R = spread_mm / 2000.0
    return 225 * rho * G * V ** 2 / (128 * math.pi ** 2 * R ** 5), V / (math.pi * R ** 2)


def q_bingham_pipe(dP: float, R: float, L: float, tau0: float, mu: float) -> float:
    tw = dP * R / (2 * L)
    if tw <= tau0:
        return 0.0
    x = tau0 / tw
    return math.pi * R ** 3 * tw / (4 * mu) * (1 - 4 / 3 * x + x ** 4 / 3)


def dp_for_flow(Q: float, R: float, L: float, tau0: float, mu: float) -> float:
    """Pressure drop (Pa) to push Q (m3/s) through a hose of radius R and length L (m), Bingham, no slip
    (bisection; the kit uses brentq)."""
    lo = 2 * L * tau0 / R * (1 + 1e-9)
    hi = lo * 2 + 1e3
    while q_bingham_pipe(hi, R, L, tau0, mu) < Q:
        hi *= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if q_bingham_pipe(mid, R, L, tau0, mu) < Q:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-6 * hi:
            break
    return 0.5 * (lo + hi)


def schedule_from_job_times(layers_xy: Sequence[Sequence[np.ndarray]], t_start: Sequence[float],
                            t_end: Sequence[float], heights_mm: Sequence[float], width_mm: float):
    """Schedule rows for `check` from per-layer bead centre lines, times and heights."""
    out = []
    for P, ts, te, h in zip(layers_xy, t_start, t_end, heights_mm):
        s = section(P, width_mm)
        pts = np.vstack([np.asarray(q, float)[:, :2] for q in P]) if P else np.zeros((0, 2))
        rnd = 1.0
        if len(pts) > 3 and "centroid_mm" in s:
            r = np.linalg.norm(pts - np.asarray(s["centroid_mm"]), axis=1)
            rnd = float(r.std() / max(r.mean(), 1e-9))
        out.append(dict(s, t_start_s=float(ts), t_end_s=float(te), height_mm=float(h), roundness=rnd))
    return out


def fe_out_of_process(kit_dir: str, gcode_path: str, timeout_s: float = 60.0) -> Dict[str, object]:
    """Run the kit's FE buildability (scikit-fem) in another Python process when an environment with scikit-fem and
    scipy and the kit exist; never imported into lithocam. Returns {"ran": False, "why": ...} otherwise."""
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path
    kit = Path(kit_dir)
    if not (kit / "sim3dcp" / "fe_buildability.py").exists():
        return {"ran": False, "why": "kit not found at {}".format(kit)}
    if importlib.util.find_spec("skfem") is None or importlib.util.find_spec("scipy") is None:
        return {"ran": False, "why": "scikit-fem or scipy not installed in this Python"}
    code = ("import sys, json; sys.path.insert(0, {!r}); from sim3dcp import fe_buildability as fe; "
            "print(json.dumps(fe.verify_greenhill(), default=str))").format(str(kit))
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"ran": False, "why": "timed out after {:g} s".format(timeout_s)}
    if r.returncode != 0:
        return {"ran": False, "why": (r.stderr or "")[-400:]}
    return {"ran": True, "greenhill_verification": (r.stdout or "").strip()[-400:],
            "note": "the kit's own Greenhill check of its FE model; the full staged FE run of a G-code takes tens of "
                    "minutes (kit README) and is left to the kit"}
