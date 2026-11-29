# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Trimming a printed part in the green (fresh) state: a taut-wire level cut or a ball-end skim of the outer face after
a cure time, with a check of the green-state window. Method, sources and limits: docs/PRINTING.md, "Trimming after
printing".

The window is the span of material ages in which the part is strong enough to keep its shape while it is cut and still
soft enough that the cut stays a plastic (yield-stress) cut with a small tool load. Every constant below names its
source; each can be replaced by values measured on your own mix (`GreenLaw` overrides), which is the intended use.

Strength of the material at the cut, tau_y(age) = k_phi f_c(age) (the Mohr-Coulomb cohesion at zero normal stress, as the
earlier FE model uses it), with f_c from
  concrete   the mix's active prior (lithocam.printing.materials.concrete_prior) and a build-up law
             (lithocam.printing.buildability.BuildUp). The prior's linear fits rest on early-age tests over the first
             90 min (Wolfs, Bos & Salet 2018 CCR 106:103-116, doi 10.1016/j.cemconres.2018.02.001, Sect. 3.3.3: "a linear
             development of strength and stiffness in time was derived for the first 90 mins"); later ages are
             extrapolated and flagged.
  earth_cob  linear in time between the fresh and the 24 h yield stress of Wu et al. 2024 (doi
             10.1016/j.conbuildmat.2024.139082, Sect. 3.5.1: 3891 Pa fresh, 5868 Pa after 24 h at 12-18 C, 30-40 % RH);
             f_c = sqrt(3) tau_y (von Mises, as lithocam.printing.buildability).
  other      user values only (fc0_Pa, dfc_Pa_per_min, valid_max_min); otherwise the check is skipped.

Lower bounds of the window (too early)
  self-weight margin    rho g H / f_c(age of the bottom layer) <= 1 / SF       (the kit's plastic-collapse criterion,
                        lithocam.printing.buildability; SF is your margin while the tool works on the part)
  plastic cut           Bn = tau_y L / (mu_p v) >= Bn_min, L the wire diameter or the chip thickness, v the wire or
                        cutting-edge speed: below Bn ~ 1 viscous stresses dominate and the tool smears the surface
                        (Bingham-number regimes of a translating wire: Yang 2026, doi 10.54254/2753-8818/2026.38143,
                        Sect. 4.2, an analysis without measurements). mu_p: the plastic viscosity of the mortar prior
                        (Spangenberg et al. 2021, doi 10.21809/rilemtechlett.2021.142) or yours.
Upper bounds (too late)
  wire sag              the wire carries P = N_p tau_y d L_c over its contact length L_c; with tension T over the span
                        S it deflects P S / (4 T), which must stay within the tolerance. N_p is the plastic limit load of
                        a cylinder moved sideways through a cohesive material: 9.14 (smooth) to 11.94 (rough), Randolph &
                        Houlsby 1984, Geotechnique 34(4):613-623, doi 10.1680/geot.1984.34.4.613.
  tool force            ball-end: N_c tau_y A <= F_max, A the projected contact area at the depth of cut, N_c = 2 + pi
                        (Prandtl's plastic punch factor); F_max is the limit of your tool and robot (no default).
  law validity          age <= the range of the data behind the strength law (concrete prior: 90 min).
  initial set           age < the initial setting time of your mix (penetration resistance, ASTM C403/C403M, or
                        Vicat, EN 196-3). No value is built in: lithocam warns while it is missing. After setting the
                        material is milled like stone with diamond tools (Zivkovic & Battaglia 2018, ACADIA, doi
                        10.52842/conf.acadia.2018.302: diamond bits on printed concrete after a two-day cure).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import buildability, materials

G = 9.81
SQ3 = math.sqrt(3.0)

SOURCES = {
    "N_p": "Randolph & Houlsby 1984, Geotechnique 34(4):613-623, doi 10.1680/geot.1984.34.4.613 (plastic limit load "
           "of a laterally loaded cylinder: 9.14 smooth, 11.94 rough)",
    "N_c": "Prandtl punch factor 2 + pi (plasticity of a rigid-plastic cohesive material)",
    "Bn": "Bingham-number regimes of wire cutting: Yang 2026, doi 10.54254/2753-8818/2026.38143, Sect. 4.2 (analysis, "
          "no measurements)",
    "mu_p": "Spangenberg et al. 2021, doi 10.21809/rilemtechlett.2021.142 (mortar prior of lithocam.printing.materials)",
    "valid_concrete": "Wolfs, Bos & Salet 2018 CCR, doi 10.1016/j.cemconres.2018.02.001, Sect. 3.3.3 (linear laws "
                      "derived for the first 90 min)",
    "earth": "Wu et al. 2024, doi 10.1016/j.conbuildmat.2024.139082, Sect. 3.5.1 (3891 Pa fresh, 5868 Pa at 24 h)",
    "self_weight": "plastic collapse rho g H / f_c (lithocam.printing.buildability)",
    "set": "initial setting time of the mix: ASTM C403/C403M (penetration resistance) or EN 196-3 (Vicat); a "
           "required input, none built in",
    "hardened": "Zivkovic & Battaglia 2018, ACADIA, doi 10.52842/conf.acadia.2018.302 (diamond tools on printed "
                "concrete after a two-day cure)",
}
NP_SMOOTH, NP_ROUGH = 9.14, 11.94
NC_PRANDTL = 2.0 + math.pi


@dataclass
class GreenLaw:
    """Strength of the printed material against its age (minutes since it was deposited)."""
    material: str
    fc_of: object                         # callable age_min -> f_c (Pa)
    k_phi: float                          # tau_y = k_phi f_c
    valid_max_min: float
    rho: float
    mu_p: Optional[float]
    set_min: Optional[float]
    sources: Dict[str, str] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def tau_y(self, age_min):
        return self.k_phi * np.asarray(self.fc_of(np.asarray(age_min, float)), float)

    def fc(self, age_min):
        return np.asarray(self.fc_of(np.asarray(age_min, float)), float)


def green_law(material: str = "concrete", mix: str = "default", build_up: Optional[buildability.BuildUp] = None,
              fc0_Pa: float = 0.0, dfc_Pa_per_min: float = 0.0, valid_max_min: float = 0.0, set_min: float = 0.0,
              mu_p: float = 0.0, density: float = 0.0, phi_deg: float = 0.0, data_source: str = "") -> Optional[GreenLaw]:
    """The strength law of a print material, with your measured values in place of the sourced ones where given
    (fc0_Pa and dfc_Pa_per_min replace the strength line; any other non-zero value replaces its default)."""
    user = bool(fc0_Pa > 0)
    src = {}
    notes = []
    if material == "concrete":
        p = materials.concrete_prior(mix)
        bu = build_up or buildability.BuildUp()
        phi = phi_deg or float(p.get("phi_deg", 20.0))
        if user:
            fc_of = lambda a: bu.strength(a, fc0_Pa, dfc_Pa_per_min)  # noqa: E731
            src["f_c(t)"] = data_source or "given by the user (no source named)"
        else:
            fc_of = lambda a: bu.strength(a, float(p["fc0_Pa"]), float(p["dfc_dt_Pa_per_min"]))  # noqa: E731
            src["f_c(t)"] = "{} (mix {}, measured: {}): {}".format(p["prior"], mix, p["measured"], p["source"])
            notes.append("strength is the literature prior, not a measurement of mix {}".format(mix))
        src["build-up law"] = bu.label
        k = buildability.k_phi(phi)
        valid = valid_max_min or (0.0 if user else 90.0)
        src["validity"] = (data_source or "user") if valid_max_min or user else SOURCES["valid_concrete"]
        mp = mu_p or float(materials.PRIORS["bingham_mortar_cfd"]["mu_p_Pa_s"])
        src["mu_p"] = (data_source or "user") if mu_p else SOURCES["mu_p"]
        rho = density or float(p["rho_kg_m3"])
    elif material == "earth_cob":
        r0 = materials.value("earth_cob", "yield_stress_fresh")
        r1 = materials.value("earth_cob", "yield_stress_24h")
        rr = materials.value("earth_cob", "density_fresh")
        if user:
            fc_of = lambda a: fc0_Pa + dfc_Pa_per_min * np.asarray(a, float)  # noqa: E731
            src["f_c(t)"] = data_source or "given by the user (no source named)"
        else:
            t0, t1 = float(r0["value"]), float(r1["value"])
            fc_of = lambda a: SQ3 * (t0 + (t1 - t0) * np.clip(np.asarray(a, float), 0, None) / 1440.0)  # noqa: E731
            src["f_c(t)"] = SOURCES["earth"] + "; f_c = sqrt(3) tau_y"
            notes.append("earth: strength gain by drying in the source's climate (12-18 C, 30-40 % RH); yours differs")
        k = 1.0 / SQ3
        valid = valid_max_min or (0.0 if user else 1440.0)
        src["validity"] = (data_source or "user") if valid_max_min or user else SOURCES["earth"]
        mp = mu_p or None
        src["mu_p"] = (data_source or "user") if mu_p else "none sourced for earth: the plastic-cut check is skipped"
        rho = density or float(rr["value"])
    else:
        if not user or density <= 0:
            return None
        fc_of = lambda a: fc0_Pa + dfc_Pa_per_min * np.asarray(a, float)  # noqa: E731
        src["f_c(t)"] = data_source or "given by the user (no source named)"
        k = buildability.k_phi(phi_deg) if phi_deg else 1.0 / SQ3
        valid = valid_max_min
        mp = mu_p or None
        rho = density
    src["set"] = (data_source or "user") if set_min else SOURCES["set"]
    return GreenLaw(material, fc_of, k, float(valid), float(rho), mp, float(set_min) or None, src, notes)


# ---------------------------------------------------------------- tools
@dataclass
class WireTool:
    d_mm: float = 1.0               # wire diameter
    span_mm: float = 400.0          # free length between the bow's clamps
    tension_N: float = 0.0          # required: the wire tension of your bow (no default)
    speed_mm_s: float = 10.0        # cutting speed across the part
    sag_tol_mm: float = 0.5         # allowed deflection of the wire at the cut
    Np: float = NP_ROUGH

    kind = "wire"


@dataclass
class BallTool:
    d_mm: float = 10.0
    rpm: float = 0.0                # 0 = a non-rotating scraper (cutting speed = the feed)
    depth_mm: float = 3.0           # radial depth of cut into the face
    chip_mm: float = 0.5            # chip thickness per edge (the shear-layer length of the plastic-cut check)
    feed_mm_s: float = 20.0
    F_max_N: float = 0.0            # tool / robot force limit (0 = not checked)

    kind = "ball"

    def contact_area_mm2(self) -> float:
        a, D = self.depth_mm, self.d_mm
        return a * 2.0 * math.sqrt(max(a * (D - a), 0.0))

    def edge_speed_mm_s(self) -> float:
        return math.pi * self.d_mm * self.rpm / 60.0 if self.rpm > 0 else self.feed_mm_s


# ---------------------------------------------------------------- the window check
@dataclass
class Verdict:
    name: str
    bound: str                      # "lower" or "upper"
    ok: Optional[bool]              # None = not checked (missing input)
    value: Optional[float]
    limit: Optional[float]
    text: str
    source: str


@dataclass
class WindowCheck:
    age_cut_min: float
    age_base_min: float
    tau_y_Pa: float
    force_N: float
    verdicts: List[Verdict]

    @property
    def status(self) -> str:
        lo = [v for v in self.verdicts if v.bound == "lower" and (v.ok is not None and not v.ok)]
        up = [v for v in self.verdicts if v.bound == "upper" and (v.ok is not None and not v.ok)]
        if lo and up:
            return "no_window"
        if lo:
            return "too_early"
        if up:
            return "too_late"
        return "inside" if all(v.ok is not None for v in self.verdicts) else "inside_unchecked"

    def failed(self) -> List[Verdict]:
        return [v for v in self.verdicts if (v.ok is not None and not v.ok)]

    def unchecked(self) -> List[Verdict]:
        return [v for v in self.verdicts if v.ok is None]

    def summary(self) -> str:
        bad = "; ".join(v.text for v in self.failed()) or "none"
        return ("green-state window: {} at a cut age of {:.1f} min (bottom layer {:.1f} min): tau_y {:.0f} Pa, tool "
                "load {:.3g} N; failed: {}; not checked: {}".format(
                    self.status, self.age_cut_min, self.age_base_min, self.tau_y_Pa, self.force_N, bad,
                    ", ".join(v.name for v in self.unchecked()) or "none"))


def check_window(law: GreenLaw, tool, age_cut_min: float, age_base_min: float, height_m: float, contact_mm: float = 0.0,
                 SF: float = 1.5, Bn_min: float = 1.0) -> WindowCheck:
    """The window verdicts for one cut: material at the cut aged `age_cut_min`, bottom layer `age_base_min`, wall
    height `height_m`, wire contact length `contact_mm` (the wall thickness the wire crosses)."""
    tau = float(law.tau_y(age_cut_min))
    fcb = float(law.fc(age_base_min))
    V: List[Verdict] = []
    U = law.rho * G * height_m / fcb if fcb > 0 else float("inf")
    V.append(Verdict("self_weight", "lower", U <= 1.0 / SF, U, 1.0 / SF,
                     "self-weight utilisation {:.2f} above 1/SF = {:.2f}".format(U, 1.0 / SF), SOURCES["self_weight"]))
    if tool.kind == "wire":
        L, v = tool.d_mm / 1000.0, tool.speed_mm_s / 1000.0
        P = tool.Np * tau * L * contact_mm / 1000.0
        force = P
        if tool.tension_N > 0:
            sag = P * tool.span_mm / 1000.0 / (4.0 * tool.tension_N) * 1000.0
            V.append(Verdict("wire_sag", "upper", sag <= tool.sag_tol_mm, sag, tool.sag_tol_mm,
                             "wire sag {:.2f} mm above the tolerance {:.2f} mm".format(sag, tool.sag_tol_mm),
                             SOURCES["N_p"]))
        else:
            V.append(Verdict("wire_sag", "upper", None, None, tool.sag_tol_mm, "wire tension not given",
                             SOURCES["N_p"]))
    else:
        L, v = tool.chip_mm / 1000.0, tool.edge_speed_mm_s() / 1000.0
        force = NC_PRANDTL * tau * tool.contact_area_mm2() * 1e-6
        if tool.F_max_N > 0:
            V.append(Verdict("tool_force", "upper", force <= tool.F_max_N, force, tool.F_max_N,
                             "tool force {:.3g} N above the limit {:.3g} N".format(force, tool.F_max_N),
                             SOURCES["N_c"]))
    if law.mu_p and v > 0:
        Bn = tau * L / (law.mu_p * v)
        V.append(Verdict("plastic_cut", "lower", Bn >= Bn_min, Bn, Bn_min,
                         "Bingham number {:.2f} below {:.2f}: a viscous cut that smears".format(Bn, Bn_min),
                         SOURCES["Bn"] + "; mu_p: " + law.sources.get("mu_p", "")))
    else:
        V.append(Verdict("plastic_cut", "lower", None, None, Bn_min, "no plastic viscosity: not checked",
                         SOURCES["Bn"]))
    if law.valid_max_min > 0:
        V.append(Verdict("law_validity", "upper", age_cut_min <= law.valid_max_min, age_cut_min, law.valid_max_min,
                         "age {:.0f} min beyond the {:.0f} min of the strength data (extrapolated)".format(
                             age_cut_min, law.valid_max_min), law.sources.get("validity", "")))
    if law.set_min:
        V.append(Verdict("initial_set", "upper", age_cut_min < law.set_min, age_cut_min, law.set_min,
                         "age {:.0f} min after the initial set at {:.0f} min: hardened, cut with diamond tools".format(
                             age_cut_min, law.set_min), law.sources.get("set", "") + "; " + SOURCES["hardened"]))
    elif law.material == "concrete":
        V.append(Verdict("initial_set", "upper", None, None, None, "initial setting time of the mix not given",
                         SOURCES["set"]))
    return WindowCheck(float(age_cut_min), float(age_base_min), tau, float(force), V)


def window(law: GreenLaw, tool, age_cut_at_end_min: float, age_base_at_end_min: float, height_m: float,
           contact_mm: float = 0.0, SF: float = 1.5, Bn_min: float = 1.0, max_cure_min: float = 240.0,
           step_min: float = 0.5) -> Dict[str, object]:
    """Cure times (minutes after the print ends) at which the checked bounds hold: first and last, and the bound
    that ends each side. Unchecked bounds do not limit it (they are listed)."""
    tc = np.arange(0.0, max_cure_min + 1e-9, step_min)
    ok = []
    last = None
    for t in tc:
        w = check_window(law, tool, age_cut_at_end_min + t, age_base_at_end_min + t, height_m, contact_mm, SF, Bn_min)
        ok.append(not w.failed())
        last = w
    ok = np.array(ok)
    idx = np.where(ok)[0]
    if not len(idx):
        return {"from_min": None, "to_min": None, "unchecked": [v.name for v in last.unchecked()]}
    lo, hi = float(tc[idx[0]]), float(tc[idx[-1]])
    before = check_window(law, tool, age_cut_at_end_min + max(lo - step_min, 0), age_base_at_end_min +
                          max(lo - step_min, 0), height_m, contact_mm, SF, Bn_min)
    after = check_window(law, tool, age_cut_at_end_min + hi + step_min, age_base_at_end_min + hi + step_min, height_m,
                         contact_mm, SF, Bn_min)
    return {"from_min": lo, "to_min": hi if hi < max_cure_min else None,
            "contiguous": bool(ok[idx[0]:idx[-1] + 1].all()),
            "opened_by": [v.name for v in before.failed()] if lo > 0 else [],
            "closed_by": [v.name for v in after.failed()] if hi < max_cure_min else [],
            "unchecked": [v.name for v in last.unchecked()]}


# ---------------------------------------------------------------- geometry of the cut on the print stock
def ages_near(stock, t_cut_s: float, pts_mm: np.ndarray, radius_mm: float) -> Tuple[Optional[float], Optional[float]]:
    """Youngest and oldest material age (min) at time t_cut_s among the deposited voxels within radius_mm of the points
    (lithocam.printing.deposit.PrintStock)."""
    filled = stock.filled(t_cut_s)
    if not len(filled):
        return None, None
    C = stock.centres(filled)
    td = stock.t[tuple(filled.T)].astype(float)
    pts = np.asarray(pts_mm, float).reshape(-1, 3)
    near = np.zeros(len(C), bool)
    for s in range(0, len(pts), 256):
        P = pts[s:s + 256]
        d = np.linalg.norm(C[:, None, :] - P[None, :, :], axis=2).min(1)
        near |= d <= radius_mm
    if not near.any():
        return None, None
    a = (t_cut_s - td[near]) / 60.0
    return float(a.min()), float(a.max())


def wire_level_cut(stock, z_cut: float, clearance: float = 20.0, along: str = "x"):
    """A horizontal wire cut at z_cut through the whole printed part: the wire lies across `along`'s normal and moves
    along `along` ("x" or "y") from clearance before the part to clearance after it. Returns the two TCP points
    (mm), the wire direction, the part width the wire must span, and the contact length (the material the wire crosses,
    the widest voxel run along the wire at z_cut)."""
    filled = stock.filled()
    C = stock.centres(filled)
    lay = C[np.abs(C[:, 2] - z_cut) <= stock.cell / 2 + 1e-9]
    if not len(lay):
        raise ValueError("no printed material at z {:.1f} mm".format(z_cut))
    k = 0 if along == "x" else 1
    o = 1 - k
    lo, hi = C[:, :2].min(0), C[:, :2].max(0)
    mid = (lo[o] + hi[o]) / 2
    a = np.zeros(3)
    b = np.zeros(3)
    a[k], b[k] = lo[k] - clearance, hi[k] + clearance
    a[o] = b[o] = mid
    a[2] = b[2] = z_cut
    wire_dir = np.zeros(3)
    wire_dir[o] = 1.0
    # contact: material the wire crosses at each station along the cut, the largest over the stations
    keys = np.round((lay[:, k] - lo[k]) / stock.cell).astype(int)
    contact = 0.0
    for kk in np.unique(keys):
        contact = max(contact, float((keys == kk).sum()) * stock.cell)
    return a, b, wire_dir, float(hi[o] - lo[o]), contact


def remove_above(stock, z_cut: float, t_cut_s: float) -> float:
    """Clear the voxels above z_cut that were printed before t_cut_s; returns the removed volume (mm3)."""
    zc = stock.origin[2] + (np.arange(stock.shape[2]) + 0.5) * stock.cell
    ks = np.where(zc > z_cut)[0]
    if not len(ks):
        return 0.0
    sub = stock.t[:, :, ks[0]:]
    m = sub <= t_cut_s + 1.0           # float32 deposit times: 1 s slack
    n = int(m.sum())
    sub[m] = np.inf
    return n * stock.cell ** 3


def skim_paths(layers_xy: Sequence[Sequence[np.ndarray]], layer_z: Sequence[float], width: float, depth: float,
               ball_d: float, z_from: float, z_to: float, step: float = 5.0):
    """Ball-centre loops for skimming `depth` mm off the outer face of each printed layer between z_from and z_to: the
    layer's outermost bead centre loop grown by width/2 - depth + ball radius (lithocam.printing.geom.offset). Returns
    [(z, loop (n, 3)), ...] in mm."""
    from . import geom
    out = []
    for paths, z in zip(layers_xy, layer_z):
        if z < z_from - 1e-9 or z > z_to + 1e-9 or not paths:
            continue
        loops = [np.asarray(P, float)[:, :2] for P in paths if len(P) >= 4]
        if not loops:
            continue
        P = max(loops, key=lambda q: abs(geom.area(q)))
        if np.linalg.norm(P[0] - P[-1]) < 1e-6:
            P = P[:-1]
        if geom.area(P) < 0:
            P = P[::-1]
        grown = geom.offset([P], width / 2.0 - depth + ball_d / 2.0)
        if not grown:
            continue
        Q = max(grown, key=lambda q: abs(geom.area(q)))
        Q = geom.resample(Q, step, closed=True)
        out.append((float(z), np.c_[Q, np.full(len(Q), float(z))]))
    return out


def remove_outside(stock, layers_xy, layer_z, width: float, depth: float, t_cut_s: float, z_from: float,
                   z_to: float, layer_h: float) -> float:
    """Clear the voxels of the skimmed layers (the band layer_h under each nozzle height) that lie outside the trimmed
    face (the outermost bead centre loop grown by width/2 - depth); returns the removed volume (mm3)."""
    from . import geom
    removed = 0
    zc = stock.origin[2] + (np.arange(stock.shape[2]) + 0.5) * stock.cell
    xs = stock.origin[0] + (np.arange(stock.shape[0]) + 0.5) * stock.cell
    ys = stock.origin[1] + (np.arange(stock.shape[1]) + 0.5) * stock.cell
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    XY = np.c_[X.ravel(), Y.ravel()]
    for paths, z in zip(layers_xy, layer_z):
        if z < z_from - 1e-9 or z > z_to + 1e-9 or not paths:
            continue
        loops = [np.asarray(P, float)[:, :2] for P in paths if len(P) >= 4]
        P = max(loops, key=lambda q: abs(geom.area(q)))
        if geom.area(P) < 0:
            P = P[::-1]
        face = geom.offset([P], width / 2.0 - depth)
        if not face:
            continue
        keep = geom.inside([max(face, key=lambda q: abs(geom.area(q)))], XY).reshape(X.shape)
        ks = np.where((zc <= z + 1e-9) & (zc > z - layer_h))[0]   # the bead lies one layer height under the tip
        for k in ks:
            sl = stock.t[:, :, k]
            m = (~keep) & (sl <= t_cut_s + 1.0)
            removed += int(m.sum())
            sl[m] = np.inf
    return removed * stock.cell ** 3
