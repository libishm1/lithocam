"""Two-axis tilt-turn positioners (E1 tilt, E2 turn): descriptors and kinematic frames. No Qt, no Tesseract.

A descriptor (cells/positioners/<id>.json) holds our own simplified collision bodies (boxes and cylinders) and the
kinematic frames of a maker's positioner: the tilt axis (point, direction), the turn axis (in the tilt frame), the
faceplate, the motion ranges and the loading height. They are dimensions from the maker's public data, remodelled by
lithocam; the maker's CAD is not shipped. Every number in the JSON carries its source. All lengths are mm, angles
deg, in the positioner's base frame (origin on the floor under the turn axis at tilt 0).

Chain: base --E1 (tilt, about tilt_axis)--> tilt body --E2 (turn, about turn_axis)--> turn body; the faceplate frame
sits on the turn axis `faceplate.offset_mm` along it; the part frame of a setup hangs on that frame.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_HERE = Path(__file__).resolve().parent
_CANDIDATES = (_HERE.parents[2] / "cells" / "positioners", _HERE / "cells" / "positioners")
ALIASES = {"dkp750-2hw": "dkp750_2_hw", "dkp7502hw": "dkp750_2_hw", "kp2-hv2600hw": "kp2_hv2600_hw",
           "kp2hv2600hw": "kp2_hv2600_hw"}


def models() -> List[str]:
    for d in _CANDIDATES:
        if d.is_dir():
            return sorted(p.stem for p in d.glob("*.json"))
    return []


def _key(name: str) -> str:
    k = str(name).strip().lower().replace(" ", "").replace("_", "")
    return ALIASES.get(k, str(name).strip().lower().replace(" ", "_").replace("-", "_"))


def load(model: str) -> dict:
    """The descriptor of `model` (an id such as "kp2_hv2600_hw" or the maker's name "KP2-HV2600 HW")."""
    mid = _key(model)
    for d in _CANDIDATES:
        f = d / (mid + ".json")
        if f.is_file():
            desc = json.loads(f.read_text(encoding="utf-8"))
            if desc.get("schema") != "lithocam.positioner/1":
                raise ValueError("{}: not a lithocam.positioner/1 descriptor".format(f))
            return desc
    raise KeyError("unknown positioner '{}' (known: {})".format(model, ", ".join(models())))


AXIS_MIN_NORM = 1e-12         # a rotation axis this short or shorter (any unit) has no direction: rot_axis refuses it


def rot_axis(axis: Sequence[float], deg: float) -> np.ndarray:
    """4x4 rotation about a unit axis through the origin (Rodrigues). The axis (three finite real numbers) and the angle
    (one) are checked with real_check, never cast: anything else raises PositionerRangeError with the reason. An axis of
    length at or below AXIS_MIN_NORM (a zero axis) has no direction: refused (positioner fix 9), never a NaN matrix."""
    a, why = real_check(axis, "rotation axis", (3,))
    if why:
        raise PositionerRangeError(why)
    n = float(np.linalg.norm(a))
    if n <= AXIS_MIN_NORM:
        raise PositionerRangeError("rotation axis {} has length {:g}, at or below {:g}: no direction".format(
            a.tolist(), n, AXIS_MIN_NORM))
    a = a / n
    t = math.radians(real_deg(deg, "rotation angle"))
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * (K @ K)
    T = np.eye(4)
    T[:3, :3] = R
    return T


def translate(p: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = np.asarray(p, dtype=float)
    return T


def tilt_frame(desc: dict, a1_deg: float) -> np.ndarray:
    """Frame of the tilt body in the base frame (mm): origin on the tilt axis, rotated by E1 about it."""
    ta = desc["tilt_axis"]
    return translate(ta["point"]) @ rot_axis(ta["dir"], a1_deg)


def faceplate_frame(desc: dict, a1_deg: float = 0.0, a2_deg: float = 0.0) -> np.ndarray:
    """Faceplate frame in the base frame (mm): origin at the plate centre, z = plate normal, turned by E2."""
    ua = desc["turn_axis"]
    off = float(desc["faceplate"]["offset_mm"])
    d = np.asarray(ua["dir"], dtype=float)
    d = d / np.linalg.norm(d)
    return (tilt_frame(desc, a1_deg) @ translate(ua["point"]) @ rot_axis(d, a2_deg) @ translate(d * off))


def loading_height_mm(desc: dict) -> float:
    """Height of the faceplate centre above the floor at E1 = E2 = 0 (the data sheet's loading height)."""
    return float(faceplate_frame(desc, 0.0, 0.0)[2, 3])


CONTINUOUS_DEG = 36000.0      # "turns without end" is modelled as 100 turns each way


class PositionerRangeError(ValueError):
    """An E1 or E2 value outside the motion range of the positioner, or an angle, axis or pose value that is not a finite
    real number: the target is refused, never clamped and never cast."""


def _scalar_ok(x) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))


def _type_problem(v) -> Optional[str]:
    """None when every leaf of v is a real number (walked before any np.asarray, which would upcast a bool or parse a
    string), else what the first wrong leaf is."""
    if isinstance(v, np.ndarray):
        return None if v.dtype.kind in "iuf" else "an array of dtype {}".format(v.dtype)
    if isinstance(v, (list, tuple)):
        for x in v:
            why = _type_problem(x)
            if why:
                return why
        return None
    return None if _scalar_ok(v) else "{!r} (type {})".format(v, type(v).__name__)


def real_check(v, name: str = "value", shape: Optional[Tuple[int, ...]] = None,
               finite: bool = True) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """The one strict validator of angle, axis and pose values in the positioner and collision path (positioner fix 7).
    Accepted: a Python int or float, a NumPy integer or floating scalar, a NumPy array of integer or floating dtype, or a
    list or tuple of these. Refused with the reason: a bool (Python or NumPy), a string, bytes, None, an object, NaN or inf
    (with `finite`), and a shape other than `shape` (a tuple, -1 = any length on that axis). Nothing is cast with float()
    before it is checked. Returns (float64 array, None) or (None, reason)."""
    why = _type_problem(v)
    if why:
        return None, "{} holds {}, not a real number (never cast)".format(name, why)
    try:
        a = np.asarray(v, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as e:
        return None, "{} is not an array of real numbers ({})".format(name, e)
    if shape is not None and (a.ndim != len(shape) or any(s not in (-1, d) for s, d in zip(shape, a.shape))):
        return None, "{} has shape {}, not {}".format(name, a.shape, tuple(shape))
    if finite and not bool(np.all(np.isfinite(a))):
        return None, "{} holds a value that is not finite (NaN or inf)".format(name)
    return a, None


def real_deg(v, name: str) -> float:
    """One finite real number (real_check, shape ()) as a float; PositionerRangeError with the reason otherwise."""
    a, why = real_check(v, name, ())
    if why:
        raise PositionerRangeError(why)
    return float(a)


def energy_supply_flag(v) -> bool:
    """True or False only (a Python bool). 0, 1, "false", None or a NumPy bool is refused with the reason
    (PositionerRangeError): read as a truth value, 0 would silently pick the wider range without the energy supply."""
    if v is True or v is False:
        return v
    raise PositionerRangeError("positioner energy_supply {!r} is not true or false (type {}): the range with or without the "
                               "energy supply system is not chosen from it".format(v, type(v).__name__))


def ranges_deg(desc: dict, energy_supply: bool = True) -> Dict[str, Tuple[float, float]]:
    """Motion ranges (deg) of E1 (a1, tilt) and E2 (a2, turn). `energy_supply` True (the default, the conservative range)
    = with the energy supply system; False = the range without it (desc["ranges_deg_no_energy"]; an a2 of null turns
    without end, modelled as +/-CONTINUOUS_DEG). Any other value is refused (energy_supply_flag)."""
    r = desc["ranges_deg"] if energy_supply_flag(energy_supply) else desc.get("ranges_deg_no_energy", desc["ranges_deg"])
    a2 = r["a2"] if r["a2"] is not None else [-CONTINUOUS_DEG, CONTINUOUS_DEG]
    return {"a1": (float(r["a1"][0]), float(r["a1"][1])), "a2": (float(a2[0]), float(a2[1]))}

def _cross2(a, b) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def prism_axis(b: dict) -> int:
    """Extrusion axis index of a prism ("axis": "x" -> 0, default "y" -> 1). Its polygon is (u, z) with u = y for axis x
    and u = x for axis y."""
    return 0 if b.get("axis", "y") == "x" else 1


def prism_polygon(b: dict, ai: int) -> np.ndarray:
    """(n, 2) (u, z) polygon (mm, link frame) of a box or convex prism extruded along axis `ai` (0 = x, 1 = y)."""
    if b["shape"] == "prism":
        return np.asarray(b["polygon"], dtype=float)
    ui = 1 - ai
    c, s = np.asarray(b["center"], dtype=float), np.asarray(b["size"], dtype=float) / 2
    return np.array([[c[ui] - s[ui], c[2] - s[2]], [c[ui] + s[ui], c[2] - s[2]], [c[ui] + s[ui], c[2] + s[2]],
                     [c[ui] - s[ui], c[2] + s[2]]])


def prism_ext(b: dict, ai: int) -> Tuple[float, float]:
    """Extent along the extrusion axis `ai` (mm, link frame)."""
    if b["shape"] == "prism":
        lo, hi = b["x" if ai == 0 else "y"]
        return float(lo), float(hi)
    return float(b["center"][ai] - b["size"][ai] / 2), float(b["center"][ai] + b["size"][ai] / 2)


def _lift(poly: np.ndarray, ai: int, e: float) -> np.ndarray:
    """3D points of a (u, z) polygon at extrusion coordinate e."""
    P = np.zeros((len(poly), 3))
    P[:, 1 - ai], P[:, 2], P[:, ai] = poly[:, 0], poly[:, 1], e
    return P


def convex_prism_mesh(b: dict) -> Tuple[np.ndarray, np.ndarray]:
    """(vertices (2n, 3) mm, triangles) of a convex prism body, for the cell's convex collision mesh."""
    ai = prism_axis(b)
    poly = np.asarray(b["polygon"], dtype=float)
    if _cross2(poly[1] - poly[0], poly[2] - poly[1]) < 0:
        poly = poly[::-1]
    n = len(poly)
    e0, e1 = prism_ext(b, ai)
    V = np.concatenate([_lift(poly, ai, e0), _lift(poly, ai, e1)])
    tri = []
    for i in range(1, n - 1):
        tri += [(0, i + 1, i), (n, n + i, n + i + 1)]
    for i in range(n):
        j = (i + 1) % n
        tri += [(i, j, n + j), (i, n + j, n + i)]
    return V, np.asarray(tri, dtype=int)


def body_corners(body: dict) -> np.ndarray:
    """(n, 3) points of a body in its link frame (mm): box corners, convex-prism vertices, or cylinder rim points."""
    if body["shape"] == "prism":
        ai = prism_axis(body)
        e0, e1 = prism_ext(body, ai)
        poly = np.asarray(body["polygon"], dtype=float)
        return np.concatenate([_lift(poly, ai, e0), _lift(poly, ai, e1)])
    c = np.asarray(body["center"], dtype=float)
    if body["shape"] == "box":
        s = np.asarray(body["size"], dtype=float) / 2
        return np.array([c + s * np.array([i, j, k]) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
    r, h = float(body["diameter"]) / 2, float(body["length"]) / 2
    t = np.linspace(0, 2 * math.pi, 48, endpoint=False)
    ring = np.stack([r * np.cos(t), r * np.sin(t), np.zeros_like(t)], axis=1)
    return np.concatenate([c + ring + [0, 0, h], c + ring - [0, 0, h]])


def link_frames(desc: dict, a1_deg: float, a2_deg: float) -> Dict[str, np.ndarray]:
    """Frames (4x4, mm, base frame) of the links base, tilt and turn at the given E1, E2 (deg)."""
    ft = tilt_frame(desc, a1_deg)
    ua = desc["turn_axis"]
    fu = ft @ translate(ua["point"]) @ rot_axis(ua["dir"], a2_deg)
    return {"base": np.eye(4), "tilt": ft, "turn": fu}


def body_points(desc: dict, a1_deg: float = 0.0, a2_deg: float = 0.0) -> Dict[str, np.ndarray]:
    """Every body's corner points in the base frame at E1, E2: {body name: (n, 3) mm}."""
    F = link_frames(desc, a1_deg, a2_deg)
    out = {}
    for b in desc["bodies"]:
        P = body_corners(b)
        out[b["name"]] = (F[b["link"]][:3, :3] @ P.T).T + F[b["link"]][:3, 3]
    return out


def _sat2d(A: np.ndarray, B: np.ndarray, tol: float) -> bool:
    """True when two convex polygons (n, 2) overlap by more than `tol` (separating-axis test on the edge normals)."""
    for P in (A, B):
        for i in range(len(P)):
            e = P[(i + 1) % len(P)] - P[i]
            n = np.array([-e[1], e[0]])
            L = np.linalg.norm(n)
            if L < 1e-9:
                continue
            n = n / L
            a, b = A @ n, B @ n
            if min(a.max(), b.max()) - max(a.min(), b.min()) <= tol:
                return False
    return True


def tilt_axis_index(desc: dict) -> int:
    ta = np.abs(np.asarray(desc["tilt_axis"]["dir"], dtype=float))
    if np.allclose(ta, [1, 0, 0]):
        return 0
    if np.allclose(ta, [0, 1, 0]):
        return 1
    raise ValueError("tilt axis must be the base x or y axis")


def self_collisions(desc: dict, a1_deg: float, a2_deg: float = 0.0, tol: float = 0.5) -> List[Tuple[str, str]]:
    """Pairs (moving body, base body) that penetrate by more than `tol` mm at E1, E2. The tilt axis is the base x or y axis:
    bodies are extruded polygons (box, convex prism) along it, tested exactly in the plane across it and along it, and
    the turn cylinders by points on their surface. Touching faces are not penetration."""
    ai = tilt_axis_index(desc)
    ui = 1 - ai
    F = link_frames(desc, a1_deg, a2_deg)
    base = [(b["name"], prism_polygon(b, ai), prism_ext(b, ai)) for b in desc["bodies"]
            if b["link"] == "base" and (b["shape"] in ("box", "prism"))]
    out = []
    for b in desc["bodies"]:
        if b["link"] == "base":
            continue
        R, t = F[b["link"]][:3, :3], F[b["link"]][:3, 3]
        if b["shape"] in ("box", "prism"):
            poly = prism_polygon(b, ai)
            P3 = (R @ _lift(poly, ai, 0.0).T).T + t
            e0, e1 = prism_ext(b, ai)
            e0, e1 = e0 + t[ai], e1 + t[ai]
            for n, bp, (b0, b1) in base:
                if min(e1, b1) - max(e0, b0) > tol and _sat2d(P3[:, [ui, 2]], bp, tol):
                    out.append((b["name"], n))
        else:
            r, h = float(b["diameter"]) / 2, float(b["length"]) / 2
            ang = np.linspace(0, 2 * math.pi, 120, endpoint=False)
            pts = np.array([[rr * math.cos(a), rr * math.sin(a), z] for rr in (r, 0.66 * r, 0.33 * r) for a in ang
                            for z in (-h, h)])
            P = (R @ (pts + np.asarray(b["center"], dtype=float)).T).T + t
            for n, bp, (b0, b1) in base:
                inside = np.ones(len(P), bool)
                sgn = 1.0 if _cross2(bp[1] - bp[0], bp[2] - bp[1]) >= 0 else -1.0
                for i in range(len(bp)):
                    e = bp[(i + 1) % len(bp)] - bp[i]
                    nrm = sgn * np.array([e[1], -e[0]]) / np.linalg.norm(e)
                    inside &= (P[:, [ui, 2]] - bp[i]) @ nrm < -tol
                inside &= (P[:, ai] > b0 + tol) & (P[:, ai] < b1 - tol)
                if inside.any():
                    out.append((b["name"], n))
    return out


def check_range(desc: dict, a1_deg: float, a2_deg: float, energy_supply: bool = True) -> List[str]:
    """Problems of an (E1, E2) pair against the motion ranges (empty when inside). A value that is not a finite real
    number (real_check: a bool, a string, None, NaN) is a problem with its reason, never cast."""
    out = []
    rg = ranges_deg(desc, energy_supply)
    for k, v in (("a1", a1_deg), ("a2", a2_deg)):
        lab = "positioner E1 tilt" if k == "a1" else "positioner E2 turn"
        a, why = real_check(v, lab, ())
        if why:
            out.append(why)
            continue
        v = float(a)
        lo, hi = rg[k]
        if not (lo - 1e-9 <= v <= hi + 1e-9):
            out.append("positioner {} = {:.1f} deg is outside its range [{:g}, {:g}] deg ({} the energy supply system)".format(
                "E1 tilt" if k == "a1" else "E2 turn", float(v), lo, hi, "with" if energy_supply else "without"))
    return out


def require_range(desc: dict, a1_deg: float, a2_deg: float, energy_supply: bool = True) -> None:
    """Raise PositionerRangeError (with the reason) when E1 or E2 is outside its range."""
    p = check_range(desc, a1_deg, a2_deg, energy_supply)
    if p:
        raise PositionerRangeError("; ".join(p))


def setup_frame(desc: dict, pose: Optional[dict], a1_deg: float, a2_deg: float, energy_supply: bool = True) -> np.ndarray:
    """4x4 (metres, robot base frame) of the part frame of a setup: the faceplate at (E1, E2) of a positioner placed at
    `pose`. Refuses (PositionerRangeError) a setup outside the motion ranges."""
    require_range(desc, a1_deg, a2_deg, energy_supply)        # also refuses a value that is not a finite real number
    F = pose_matrix(pose) @ faceplate_frame(desc, float(a1_deg), float(a2_deg))
    F[:3, 3] /= 1000.0
    return F

# EXAMPLE pose of the positioner in a KR 120 cell (robot base at the world origin): NOT measured. Marked as such
# everywhere it is shown (owner 2026-12-05: to be measured in the lab later). Pose: base frame origin (floor under the
# turn axis) at x, y in mm and yaw about z in deg.
EXAMPLE_POSE = {"xyz_mm": [1500.0, 0.0, 0.0], "yaw_deg": 180.0, "example": True,
                "note": "EXAMPLE pose, not measured: the lab pose of the positioner next to the KR 120 is not known"}


def pose_matrix(pose: Optional[dict]) -> np.ndarray:
    """4x4 (mm) of a station pose {"xyz_mm", "yaw_deg"}; the EXAMPLE pose when None. xyz_mm must be three finite real
    numbers and yaw_deg one (real_check); anything else is refused (PositionerRangeError) with the reason, never cast."""
    p = EXAMPLE_POSE if pose is None or (isinstance(pose, dict) and not pose) else pose
    if not isinstance(p, dict):
        raise PositionerRangeError("positioner pose {!r} is not a mapping {{\"xyz_mm\", \"yaw_deg\"}}".format(p))
    xyz, why = real_check(p.get("xyz_mm"), "positioner pose xyz_mm", (3,))
    if why:
        raise PositionerRangeError(why)
    return translate(xyz) @ rot_axis([0, 0, 1], real_deg(p.get("yaw_deg", 0.0), "positioner pose yaw_deg"))
