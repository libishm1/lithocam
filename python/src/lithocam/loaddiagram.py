"""Load diagrams: one module for robots and positioners. No Qt, no Tesseract.

A load diagram says which mass the maker allows at a centre-of-gravity (CoG) position. `check` takes the mass, the CoG
in the mounting-face frame, optionally the inertia and the tilt, and returns every check with its numbers and margin.

Conventions. CoG (x, y, z) mm in the frame of the mounting face (robot flange or positioner faceplate): z along the
face normal away from the face, so Lz / a2 = z and Lxy / a1 = hypot(x, y). Curves are point lists (distance mm, max
mass kg) read off the maker's figures, so they carry the figure reference and a reading error of about +/-5 %. A
distance beyond the last point, a limit the maker does not publish, or an input that was not given is reported as
"not checked: verify with the maker's tool", never as a pass. There are no default densities or fixture masses.

Sources (vendor specifications read 2026-12-05, kept on the owner's PC, only the numbers are used here):
  KR 120 R2500 pro     Spez KR QUANTEC pro V13 (31.03.2026), p44-46, Fig. 4-16
  KP2-HV2600 HW        Spez KP2-HV HW V1 (26.06.2018), p23-26, Fig. 4-8 (axis data p23)
  KP2-HV1100 HW        same specification, p20-22, Fig. 4-4
  DKP750-2 HW          Spez DKP-2 HW V2 (23.09.2025), p31-39 (nominal CoG distances, torque and inertia limits)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

G = 9.81
NOT_CHECKED = "not checked: verify with the maker's tool"


@dataclass(frozen=True)
class Curve:
    """Maximum mass (kg) against a CoG distance (mm): points sorted by distance, mass falling. Flat up to the first
    point; None beyond the last one (the figure ends there)."""
    name: str
    points: Tuple[Tuple[float, float], ...]       # (distance mm, max mass kg)
    ref: str                                      # figure reference

    def limit(self, d: float) -> Optional[float]:
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        if d <= xs[0]:
            return ys[0]
        if d > xs[-1] + 1e-9:
            return None
        return float(np.interp(d, xs, ys))

    def inverse(self, mass: float) -> Optional[float]:
        """The largest distance at which `mass` is allowed (None when mass is above the first point)."""
        if mass > self.points[0][1] + 1e-9:
            return None
        if mass < self.points[-1][1]:
            return None
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        return float(np.interp(-mass, [-y for y in ys], xs))


@dataclass(frozen=True)
class LoadSpec:
    key: str
    name: str
    kind: str                                          # "robot" | "positioner"
    rated_mass_kg: float
    axial: Optional[Curve] = None                      # limit by Lz / a2 (along the face normal)
    radial: Optional[Curve] = None                     # limit by Lxy / a1 (off the axis)
    axial_ref_radial_mm: Optional[float] = None        # the axial curve holds at this Lxy only (robot diagrams)
    axial_ref_tol_mm: float = 10.0
    nominal: Optional[Dict[str, float]] = None         # {"mass_kg", "axial_mm", "radial_mm"}: one rated point only
    torque_turn_nm: Optional[float] = None             # max load torque about the turn axis (A2)
    inertia_kgm2: Dict[str, Optional[float]] = field(default_factory=dict)    # "tilt" (A1) and "turn" (A2); None = unknown
    tilt_range_deg: Optional[Tuple[float, float]] = None
    note: str = ""


def _c(name, pts, ref):
    return Curve(name, tuple((float(a), float(b)) for a, b in pts), ref)


SPECS: Dict[str, LoadSpec] = {
    "kr120": LoadSpec(
        key="kr120", name="KR 120 R2500 pro", kind="robot", rated_mass_kg=120.0,
        # Lxy caps read off Fig. 4-16 (one flat edge per mass), +/-5 %
        radial=_c("KR 120 R2500 pro Lxy cap", [(335, 120), (372, 110), (411, 100), (455, 90), (495, 80), (585, 70),
                                              (680, 60)], "Spez KR QUANTEC pro V13 Fig. 4-16"),
        # Lz edges, read at Lxy = 113 mm only (the edge slopes with Lxy; other Lxy are not checked)
        axial=_c("KR 120 R2500 pro Lz edge at Lxy 113", [(348, 120), (404, 110), (468, 100), (550, 90)],
                 "Spez KR QUANTEC pro V13 Fig. 4-16"),
        axial_ref_radial_mm=113.0,
        note="payload only; the arm supplementary load (rated 50 kg, max 150 kg) and the mass moment of inertia are "
             "not checked: the maker says to verify both with KUKA Load"),
    "kp2_hv2600_hw": LoadSpec(
        key="kp2_hv2600_hw", name="KP2-HV2600 HW", kind="positioner", rated_mass_kg=2600.0,
        axial=_c("KP2-HV2600 HW a2 (CoG to faceplate)", [(350, 2600), (470, 2000), (600, 1550), (650, 1450),
                                                         (750, 1200), (900, 1000)], "Spez KP2-HV HW Fig. 4-8"),
        radial=_c("KP2-HV2600 HW a1 (CoG off the turn axis)", [(160, 2600), (250, 1800), (300, 1400), (380, 1000),
                                                               (600, 600)], "Spez KP2-HV HW Fig. 4-8"),
        inertia_kgm2={"tilt": None, "turn": 700.0}, tilt_range_deg=(0.0, 120.0),
        note="A2 inertia 700 kgm2 (Spez KP2-HV HW); A1 inertia and torque limits are not in the figures read"),
    "kp2_hv1100_hw": LoadSpec(
        key="kp2_hv1100_hw", name="KP2-HV1100 HW", kind="positioner", rated_mass_kg=1100.0,
        axial=_c("KP2-HV1100 HW a2", [(460, 1000), (600, 870), (800, 700)], "Spez KP2-HV HW Fig. 4-4"),
        radial=_c("KP2-HV1100 HW a1", [(200, 1000), (330, 600), (500, 400)], "Spez KP2-HV HW Fig. 4-4"),
        inertia_kgm2={"tilt": None, "turn": None}, tilt_range_deg=(0.0, 115.0),
        note="optional; the curves start at 1000 kg as read, so 1000 to 1100 kg is refused here (conservative)"),
    "dkp750_2_hw": LoadSpec(
        key="dkp750_2_hw", name="DKP750-2 HW", kind="positioner", rated_mass_kg=750.0,
        nominal={"mass_kg": 750.0, "axial_mm": 150.0, "radial_mm": 125.0},
        torque_turn_nm=920.0, inertia_kgm2={"tilt": 225.0, "turn": 100.0}, tilt_range_deg=(-90.0, 90.0),
        note="Spez DKP-2 HW V2: nominal CoG distances Lx 150 / Lyz 125 mm at 750 kg, A2 load torque 920 Nm, inertia "
             "A1 225 / A2 100 kgm2; no diagram, so other points are bounded by the nominal moment only"),
}
ALIASES = {"kr120": "kr120", "kr120r2500pro": "kr120", "kp2hv2600hw": "kp2_hv2600_hw", "kp2hv1100hw": "kp2_hv1100_hw",
           "dkp7502hw": "dkp750_2_hw"}


def spec_for(name: str) -> Optional[LoadSpec]:
    k = "".join(ch for ch in str(name).lower() if ch.isalnum())
    k = ALIASES.get(k, str(name).lower().replace("-", "_").replace(" ", "_"))
    return SPECS.get(k)


@dataclass
class Item:
    name: str
    state: str                    # "pass" | "refuse" | "not checked"
    text: str
    value: Optional[float] = None
    limit: Optional[float] = None
    margin: Optional[float] = None      # limit - value in the unit of the item (>= 0 passes)


@dataclass
class LoadResult:
    spec: str
    items: List[Item]
    mass_kg: Optional[float] = None
    cog_mm: Optional[Tuple[float, float, float]] = None
    missing: List[str] = field(default_factory=list)       # inputs the caller did not give (the studio shows red)

    @property
    def refused(self) -> bool:
        return any(i.state == "refuse" for i in self.items)

    @property
    def not_checked(self) -> List[Item]:
        return [i for i in self.items if i.state == "not checked"]

    @property
    def status(self) -> str:
        """"not filled" (an input is missing), "refuse", "pass" (every check passed) or "pass, not all checked"."""
        if self.missing:
            return "not filled"
        if self.refused:
            return "refuse"
        return "pass, not all checked" if self.not_checked else "pass"

    @property
    def accepted(self) -> bool:
        return not self.missing and not self.refused

    def lines(self) -> List[str]:
        out = ["{}: {}".format(self.spec, self.status)]
        if self.missing:
            out.append("  missing: " + ", ".join(self.missing))
        out += ["  [{}] {}".format(i.state, i.text) for i in self.items]
        return out


def _curve_item(name: str, cv: Curve, dist: float, mass: float, dist_label: str, only_at: str = "") -> Item:
    lim = cv.limit(dist)
    if lim is None:
        return Item(name, "not checked", "{} {:.0f} mm is beyond the figure's last point ({:.0f} mm; {}): {}".format(
            dist_label, dist, cv.points[-1][0], cv.ref, NOT_CHECKED))
    m = lim - mass
    st = "pass" if m >= -1e-9 else "refuse"
    return Item(name, st, "{} {:.0f} mm: allowed {:.1f} kg, load {:.1f} kg, margin {:.1f} kg ({:.1f} %) [{}{}]".format(
        dist_label, dist, lim, mass, m, 100.0 * m / lim if lim else 0.0, cv.ref, only_at), mass, lim, m)


def check(spec, mass_kg: Optional[float], cog_mm: Optional[Sequence[float]], inertia_kgm2: Optional[Dict[str, float]] = None,
          tilt_deg: Optional[float] = None) -> LoadResult:
    """Check a load against `spec` (a LoadSpec or its name). mass_kg: total mass (kg) of everything on the face.
    cog_mm: its CoG (x, y, z) in the face frame. inertia_kgm2: {"tilt": about the tilt axis (A1), "turn": about the turn
    axis (A2)} for a positioner; a robot's inertia is never checked. tilt_deg: the E1 tilt of the setup (None = not
    given). Returns a LoadResult; a missing mass or CoG gives status "not filled", never a pass."""
    sp = spec if isinstance(spec, LoadSpec) else spec_for(spec)
    if sp is None:
        raise KeyError("no load diagram for '{}' (known: {})".format(spec, ", ".join(sorted(SPECS))))
    res = LoadResult(sp.name, [])
    if mass_kg is None or not (mass_kg > 0):
        res.missing.append("mass")
    if cog_mm is None:
        res.missing.append("centre of gravity")
    if res.missing:
        return res
    mass = float(mass_kg)
    x, y, z = (float(v) for v in cog_mm)
    lxy, lz = math.hypot(x, y), z
    res.mass_kg, res.cog_mm = mass, (x, y, z)
    names = ("Lxy", "Lz") if sp.kind == "robot" else ("a1", "a2")
    its = res.items
    m = sp.rated_mass_kg - mass
    its.append(Item("rated mass", "pass" if m >= -1e-9 else "refuse",
                    "mass {:.1f} kg against the rated {:.0f} kg, margin {:.1f} kg".format(mass, sp.rated_mass_kg, m),
                    mass, sp.rated_mass_kg, m))
    if lz < 0:
        its.append(Item("cog side", "not checked", "CoG {:.0f} mm below the face: {}".format(lz, NOT_CHECKED)))
    if sp.radial is not None:
        its.append(_curve_item("radial curve", sp.radial, lxy, mass, names[0]))
    if sp.axial is not None:
        if sp.axial_ref_radial_mm is not None and abs(lxy - sp.axial_ref_radial_mm) > sp.axial_ref_tol_mm:
            its.append(Item("axial curve", "not checked",
                            "the {} edge was read at {} {:.0f} mm only (this load: {:.0f} mm): {}".format(
                                names[1], names[0], sp.axial_ref_radial_mm, lxy, NOT_CHECKED)))
        else:
            its.append(_curve_item("axial curve", sp.axial, lz, mass, names[1],
                                   "" if sp.axial_ref_radial_mm is None else ", at {} {:g} mm".format(
                                       names[0], sp.axial_ref_radial_mm)))
    if sp.nominal is not None:
        n = sp.nominal
        mom_ax, mom_rad = n["mass_kg"] * n["axial_mm"], n["mass_kg"] * n["radial_mm"]
        for nm, dist, nomd, mom, lab in (("axial nominal", lz, n["axial_mm"], mom_ax, "Lx"),
                                         ("radial nominal", lxy, n["radial_mm"], mom_rad, "Lyz")):
            if mass <= n["mass_kg"] and dist <= nomd:
                its.append(Item(nm, "pass", "{} {:.0f} mm within the nominal {:g} mm at up to {:g} kg".format(
                    lab, dist, nomd, n["mass_kg"]), dist, nomd, nomd - dist))
            elif mass * dist > mom + 1e-9:
                its.append(Item(nm, "refuse", "{} {:.0f} mm at {:.1f} kg: moment {:.0f} kg mm exceeds the nominal "
                                "{:.0f} kg mm ({:g} kg at {:g} mm)".format(lab, dist, mass, mass * dist, mom, n["mass_kg"],
                                                                         nomd), mass * dist, mom, mom - mass * dist))
            else:
                its.append(Item(nm, "not checked", "{} {:.0f} mm is beyond the nominal {:g} mm, inside the nominal moment "
                                "only: {}".format(lab, dist, nomd, NOT_CHECKED)))
    if sp.torque_turn_nm is not None:
        s = 1.0 if tilt_deg is None else abs(math.sin(math.radians(float(tilt_deg))))
        tq = mass * G * lxy / 1000.0 * s
        its.append(Item("turn torque", "pass" if tq <= sp.torque_turn_nm + 1e-9 else "refuse",
                        "A2 load torque {:.0f} Nm against {:.0f} Nm{}".format(
                            tq, sp.torque_turn_nm, "" if tilt_deg is not None else " (worst case, no tilt given)"),
                        tq, sp.torque_turn_nm, sp.torque_turn_nm - tq))
    if sp.kind == "positioner":
        for key, lab in (("tilt", "A1 tilt"), ("turn", "A2 turn")):
            lim = sp.inertia_kgm2.get(key)
            val = (inertia_kgm2 or {}).get(key)
            if lim is None:
                its.append(Item("inertia " + key, "not checked", "{} inertia limit not published in the data read: {}".format(
                    lab, NOT_CHECKED)))
            elif val is None:
                its.append(Item("inertia " + key, "not checked", "{} inertia of the load not given: {}".format(lab, NOT_CHECKED)))
            else:
                its.append(Item("inertia " + key, "pass" if val <= lim + 1e-9 else "refuse",
                                "{} inertia {:.1f} kgm2 against {:.0f} kgm2, margin {:.1f}".format(lab, val, lim, lim - val),
                                val, lim, lim - val))
        if sp.tilt_range_deg is not None:
            if tilt_deg is None:
                its.append(Item("tilt range", "not checked", "tilt not given: {}".format(NOT_CHECKED)))
            else:
                lo, hi = sp.tilt_range_deg
                ok = lo - 1e-9 <= float(tilt_deg) <= hi + 1e-9
                its.append(Item("tilt range", "pass" if ok else "refuse",
                                "tilt {:.1f} deg against the range [{:g}, {:g}] deg".format(float(tilt_deg), lo, hi)))
    else:
        its.append(Item("inertia", "not checked", "mass moment of inertia: the maker says to check it with KUKA Load: " +
                        NOT_CHECKED))
    return res


def allowed_mass(spec, cog_mm: Sequence[float]) -> Optional[float]:
    """The largest mass the curves allow at this CoG (None when a curve does not cover it)."""
    sp = spec if isinstance(spec, LoadSpec) else spec_for(spec)
    x, y, z = (float(v) for v in cog_mm)
    lim = [sp.rated_mass_kg]
    for cv, d in ((sp.radial, math.hypot(x, y)), (sp.axial, z)):
        if cv is not None:
            v = cv.limit(d)
            if v is None:
                return None
            lim.append(v)
    return min(lim)


# ---------------------------------------------------------------- mass from a mesh
def mesh_mass_properties(V, F, density_kg_m3: float, scale: float = 1e-3) -> Dict[str, object]:
    """Mass, CoG (mm) and the inertia tensor about the CoG (kg m2) of a closed triangle mesh, from its volume x
    `density_kg_m3` (no default: the caller states it). V in units of `scale` metres (mm by default)."""
    V = np.asarray(V, dtype=float) * scale
    F = np.asarray(F, dtype=int)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    d6 = np.einsum("ij,ij->i", a, np.cross(b, c))           # 6 x signed tetrahedron volumes with the origin
    if d6.sum() < 0:                                        # inward normals: flip every sign
        d6 = -d6
    vol = d6.sum() / 6.0
    if vol < 1e-12:
        raise ValueError("mesh has no volume (open or degenerate)")
    com = ((a + b + c) / 4.0 * (d6 / 6.0)[:, None]).sum(axis=0) / vol
    P = np.stack([a, b, c], axis=0)                         # (3, n, 3)

    def mom(i, j):                                          # integral of x_i x_j over the volume (Tonon 2004)
        t = (P[:, :, i] * P[:, :, j]).sum(axis=0) + P[:, :, i].sum(axis=0) * P[:, :, j].sum(axis=0)
        return float((t * d6 / 120.0).sum())
    Cxx, Cyy, Czz, Cxy, Cxz, Cyz = mom(0, 0), mom(1, 1), mom(2, 2), mom(0, 1), mom(0, 2), mom(1, 2)
    rho = float(density_kg_m3)
    Io = rho * np.array([[Cyy + Czz, -Cxy, -Cxz], [-Cxy, Cxx + Czz, -Cyz], [-Cxz, -Cyz, Cxx + Cyy]])
    m = rho * vol
    Ic = Io - m * ((com @ com) * np.eye(3) - np.outer(com, com))
    return {"volume_m3": vol, "mass_kg": m, "cog_mm": (com / scale).tolist(), "inertia_cog_kgm2": Ic.tolist()}

def inertia_about_axis(Ic, mass_kg: float, cog_mm: Sequence[float], axis_dir: Sequence[float],
                       axis_point_mm: Sequence[float] = (0.0, 0.0, 0.0)) -> float:
    """Moment of inertia (kg m2) about a line (parallel-axis theorem) of a body with inertia tensor Ic about its CoG."""
    u = np.asarray(axis_dir, dtype=float)
    u = u / np.linalg.norm(u)
    r = (np.asarray(cog_mm, dtype=float) - np.asarray(axis_point_mm, dtype=float)) / 1000.0
    perp = r - (r @ u) * u
    return float(u @ np.asarray(Ic, dtype=float) @ u + mass_kg * (perp @ perp))


def combine(parts: Sequence[Tuple[float, Sequence[float]]]) -> Tuple[float, Tuple[float, float, float]]:
    """Total mass and CoG (mm) of parts [(mass kg, cog mm)]."""
    M = sum(float(m) for m, _ in parts)
    c = sum(float(m) * np.asarray(p, dtype=float) for m, p in parts) / M
    return M, (float(c[0]), float(c[1]), float(c[2]))
