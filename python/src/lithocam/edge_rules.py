# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Edge rules for milled stone: a chamfer (or rounding) wide enough to remove the edge chipping of the milling pass,
and tangent lead-in and lead-out arcs on milling passes.

Chipping (Galos and Gyurika 2014, "Quality measuring numbers of milled edges of granite surfaces", Periodica
Polytechnica Civil Engineering 58(2) 121-129, doi 10.3311/PPci.2158, Creative Commons Attribution):
  * maximal edge chipping depth Mmax = max(d1A .. dnA, d1B .. dnB), the deepest chip measured on the two faces of the
    edge (their Eq. 5); "suitable for defining the minimally needed rounding radius" so that no chipping from the
    milling pass is left (their section 4.2);
  * average edge chipping rate Mavg = 4 sum(Vi) / (pi L), the chipped volume over a quarter cylinder of 1 mm radius
    along the edge length L (their Eq. 4);
  * a chip is replaced by two elliptic quarter cones joined at their bases, the "tapered shell", V = pi a b h / 6 (their
    Eq. 6): a and b the chip depths on the two faces, h half the chip length; within 3 % of the scanned volume.
Only measured rows enter CHIP_ROWS: their Table 1 gives the seven chips of one surface (Gallio Farfalla granite,
up-cut face milling at 188 m/min); Table 2 gives mean chip volumes of all eight surfaces, which carry no depth and so
cannot set a width. A chamfer step takes a measured Mmax (or a list of chips) or one of these rows; nothing else is
assumed.

Two width rules, both from the measured depths:
  "mmax"  the paper's rule: the chamfer's (or rounding's) leg on each face is at least Mmax;
  "shell" stricter, derived here from the paper's replacement body: the chip's cross-section at the edge is a quarter
          ellipse with semi-axes a (on the top face) and b (on the wall); it lies inside a chamfer with legs w (top)
          and v (wall) when (a / w)^2 + (b / v)^2 <= 1 (the support function of the ellipse along the chamfer normal).

Lead arcs: a robot milling study on marble removed the edge chipping it saw with vertical entries by entering and
leaving tangentially (Pappos and Symeonidou 2026, "Digital Marble", eCAADe 2026, doi 10.52842/conf.ecaade.2026.2.555;
no numbers given). `lead_arcs` turns the plunge at a pass start into a plunge beside the pass and a feed arc of radius
r tangent to the pass, and adds the mirrored arc after the pass end. Every arc point is checked with a height
function: it must not lie below the part's drop-cutter height (no gouge) nor below a floor; the other side and then
smaller radii are tried, else the pass keeps its plunge and the report says so.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

GALOS_2014 = ("Galos M, Gyurika IG (2014) Quality measuring numbers of milled edges of granite surfaces. Periodica "
              "Polytechnica Civil Engineering 58(2):121-129, doi 10.3311/PPci.2158 (CC BY)")
PAPPOS_2026 = ("Pappos and Symeonidou (2026) Digital Marble: toward a coherent framework for fabrication-aware design. "
               "eCAADe 2026, doi 10.52842/conf.ecaade.2026.2.555")


@dataclass(frozen=True)
class ChipRow:
    id: str
    stone: str
    process: str
    chips: Tuple[Tuple[float, float, float, float], ...]   # (h half length, a depth face 1, b depth face 2, V mm3)
    source: str

    @property
    def mmax(self) -> float:
        return max_chip_depth(self.chips)


# Galos and Gyurika 2014, Table 1: first sample surface of Gallio Farfalla granite. Columns as printed: radius of
# long axis h, radius of first short axis a, radius of second short axis b (mm), concrete volume (mm3, Rapid Form).
CHIP_ROWS: Dict[str, ChipRow] = {
    "galos2014_G1": ChipRow(
        "galos2014_G1", "Gallio Farfalla granite (coarse grain, quartz 1-10 mm, orthoclase to 15 mm)",
        "face milling, up-cutting, 100 mm face mill of 22 segments, Prussiani NC stone centre, cutting speed "
        "188 m/min, depth 1 mm, width 45 mm; chips under 0.1 mm not counted",
        ((1.4052, 1.0422, 2.1522, 1.3373), (1.9726, 0.9642, 1.5690, 2.1438), (2.2926, 1.4473, 1.4423, 3.0609),
         (1.525, 0.9701, 1.1593, 0.6778), (2.0251, 0.8419, 2.0383, 1.3220), (1.0475, 0.5644, 0.7814, 0.2676),
         (0.9185, 0.7170, 1.8652, 0.6043)),
        GALOS_2014 + ", Table 1"),
}
# Galos and Gyurika 2014, Table 2: mean chip volume (mm3) per surface, measured and by the tapered shell. No depths.
MEAN_VOLUMES = {"G1": (1.3448, 1.3309), "G2": (1.2991, 1.291), "G3": (1.1768, 1.1769), "G4": (1.288, 1.2572),
                "R1": (2.3259, 2.3829), "R2": (1.2104, 1.1845), "R3": (0.7806, 0.7703), "R4": (0.8487, 0.8444)}


def tapered_shell_volume(a: float, b: float, h: float) -> float:
    """Galos and Gyurika 2014 Eq. 6: V = pi a b h / 6 (mm3)."""
    return math.pi * float(a) * float(b) * float(h) / 6.0


def average_chipping_rate(volumes: Sequence[float], length: float, r_h: float = 1.0) -> float:
    """Galos and Gyurika 2014 Eq. 2-4: Mavg = sum(V) / (r_h^2 pi L / 4); r_h = 1 mm as in the paper."""
    if not float(length) > 0:
        raise ValueError("edge length must be > 0 mm")
    return float(sum(volumes)) / (float(r_h) ** 2 * math.pi * float(length) / 4.0)


def max_chip_depth(chips) -> float:
    """Galos and Gyurika 2014 Eq. 5: the largest chip depth on either face. chips: [(h, a, b[, V])] or [(a, b)]."""
    vals = []
    for c in chips:
        c = tuple(float(v) for v in c)
        vals += [c[1], c[2]] if len(c) >= 3 else list(c[:2])
    if not vals:
        raise ValueError("no chips given")
    return max(vals)


def required_width(chips=None, mmax: float = 0.0, rule: str = "mmax", half_angle_deg: float = 45.0) -> float:
    """Smallest chamfer width on the top face (mm) that removes the chips.

    rule "mmax": max(Mmax, Mmax * tan(half angle)) so both legs reach Mmax (the wall leg of a chamfer of width w and
    tool half angle t is w / tan t). rule "shell": every chip (a on the top face, b on the wall) inside the chamfer
    triangle: w >= sqrt(a^2 + (b tan t)^2) per chip (needs the chips, not only Mmax)."""
    t = math.tan(math.radians(float(half_angle_deg)))
    if not t > 0:
        raise ValueError("half angle must be between 0 and 90 degrees")
    if rule == "mmax":
        m = float(mmax) if mmax and float(mmax) > 0 else max_chip_depth(chips or ())
        return max(m, m * t)
    if rule == "shell":
        if not chips:
            raise ValueError("the shell rule needs the chips (a, b per chip), not only Mmax")
        best = 0.0
        for c in chips:
            c = tuple(float(v) for v in c)
            a, b = (c[1], c[2]) if len(c) >= 3 else (c[0], c[1])
            best = max(best, math.hypot(a, b * t), math.hypot(b, a * t))   # either face may be the top
        return best
    raise ValueError("rule must be 'mmax' or 'shell' (got '{}')".format(rule))


def check_chamfer(width: float, chips=None, mmax: float = 0.0, row: str = "", rule: str = "mmax",
                  half_angle_deg: float = 45.0) -> Dict[str, object]:
    """Raise ValueError when the chamfer `width` (mm) is below the width the measured chipping needs; return the
    numbers otherwise. The chipping comes from `chips`, `mmax` or a CHIP_ROWS id; with none of them nothing is
    checked (returned with checked False)."""
    src = "measured on this job"
    if row:
        if row not in CHIP_ROWS:
            raise ValueError("unknown chipping row '{}'; rows: {}".format(row, ", ".join(CHIP_ROWS)))
        chips, src = CHIP_ROWS[row].chips, CHIP_ROWS[row].source
    if not chips and not (mmax and float(mmax) > 0):
        return {"checked": False, "reason": "no measured chipping given"}
    need = required_width(chips, mmax, rule, half_angle_deg)
    out = {"checked": True, "rule": rule, "required_mm": round(need, 4), "width_mm": float(width), "source": src}
    if float(width) < need - 1e-9:
        raise ValueError("chamfer width {:g} mm is below the {:.3f} mm the measured chipping needs (rule '{}', "
                         "{})".format(float(width), need, rule, src))
    return out


# ---------------------------------------------------------------- lead-in and lead-out arcs

@dataclass
class LeadReport:
    passes: int = 0
    lead_in: int = 0
    lead_out: int = 0
    kept_plunge: int = 0
    shrunk: int = 0
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {"passes": self.passes, "lead_in": self.lead_in, "lead_out": self.lead_out,
                "kept_plunge": self.kept_plunge, "shrunk": self.shrunk, "notes": self.notes[:10]}


def _dir_from(P: Sequence[np.ndarray], forward: bool) -> Optional[np.ndarray]:
    seq = P if forward else P[::-1]
    p0 = seq[0]
    for q in seq[1:]:
        v = (q[:2] - p0[:2]) if forward else (p0[:2] - q[:2])
        n = float(np.hypot(*v))
        if n > 1e-9:
            return v / n
    return None


def arc_points(p: np.ndarray, d: np.ndarray, r: float, side: int, sweep_deg: float, entering: bool,
               tol: float = 0.01) -> np.ndarray:
    """Points (k, 3) of a horizontal arc of radius r at height p[2], tangent to the unit direction d at p. side +1:
    centre on the left of d, -1 on the right. entering: the arc ends at p moving along d (the first point is the arc
    start); else it starts at p moving along d. Chord sag below `tol`."""
    n = np.array([-d[1], d[0]]) * side
    c = p[:2] + r * n
    a_p = math.atan2(p[1] - c[1], p[0] - c[0])
    sw = math.radians(float(sweep_deg))
    step = 2 * math.acos(max(1 - tol / r, -1.0)) if tol < r else math.pi / 8
    k = max(int(math.ceil(sw / max(step, math.radians(2.0)))), 3)
    # moving along d at p: the angle increases (counter-clockwise) for a centre on the left (side +1)
    s = 1.0 if side > 0 else -1.0
    if entering:
        ang = a_p - s * sw + s * np.linspace(0.0, sw, k + 1)
    else:
        ang = a_p + s * np.linspace(0.0, sw, k + 1)
    xy = c + r * np.column_stack([np.cos(ang), np.sin(ang)])
    return np.column_stack([xy, np.full(len(xy), float(p[2]))])


def _arc_ok(A: np.ndarray, zfun, floor, tol) -> bool:
    for x, y, z in A:
        if floor is not None and z < float(floor(x, y)) - tol:
            return False
        h = float(zfun(x, y))
        if math.isfinite(h) and z < h - tol:
            return False
    return True


def _choose(p, d, r, sweep, entering, zfun, floor, tol, prefer, rep: LeadReport):
    for rr, k in ((r, 0), (r / 2, 1), (r / 4, 2)):
        for side in (prefer, -prefer):
            A = arc_points(p, d, rr, side, sweep, entering)
            if _arc_ok(A, zfun, floor, tol):
                if k:
                    rep.shrunk += 1
                return A, side
    return None, prefer


def lead_arcs(moves: List[tuple], radius: float, zfun: Callable[[float, float], float],
              floor: Optional[Callable[[float, float], float]] = None, sweep_deg: float = 90.0,
              tol: float = 0.005, lead_out: bool = True, prefer_side: int = 1) -> Tuple[List[tuple], LeadReport]:
    """Moves with tangent lead-in and lead-out arcs (see the module text). moves: (kind, point[, axis, ...]) with the
    cam.py link pattern: rapids over the pass start, a plunge to it, feeds along the pass, a rapid up from its end.
    zfun(x, y): the lowest tip height that does not cut the part (drop-cutter height, -inf off the part). floor(x, y):
    the lowest tip height allowed (the level of a z-level pass), optional. Only 3-axis passes (no tool axis or +z) are
    changed."""
    r = float(radius)
    rep = LeadReport()
    if not r > 0:
        return list(moves), rep
    out: List[tuple] = []
    i, n = 0, len(moves)
    side = 1 if prefer_side >= 0 else -1

    def vertical(m):
        return len(m) < 3 or m[2] is None or abs(float(np.asarray(m[2])[2]) - 1.0) < 1e-9

    while i < n:
        m = moves[i]
        if m[0] != "plunge" or i + 1 >= n or moves[i + 1][0] != "feed" or not vertical(m):
            out.append(m)
            i += 1
            continue
        j = i + 1                                           # the pass: feeds i+1 .. j-1
        while j < n and moves[j][0] == "feed":
            j += 1
        s = np.asarray(m[1], float)
        pts = [s] + [np.asarray(q[1], float) for q in moves[i + 1:j]]
        rep.passes += 1
        d_in = _dir_from(pts, True)
        A_in = None
        if d_in is not None:
            A_in, side = _choose(s, d_in, r, sweep_deg, True, zfun, floor, tol, side, rep)
        if A_in is None:
            rep.kept_plunge += 1
            rep.notes.append("pass at ({:.1f}, {:.1f}, {:.2f}): no arc clears the part, plunge kept".format(*s))
            out.append(m)
        else:
            a0 = A_in[0]
            k = len(out) - 1                                # move the rapids over the pass start to the arc start
            while k >= 0 and out[k][0] == "rapid" and np.allclose(np.asarray(out[k][1])[:2], s[:2], atol=1e-9):
                q = np.asarray(out[k][1], float).copy()
                q[:2] = a0[:2]
                out[k] = (out[k][0], q) + tuple(out[k][2:])
                k -= 1
            out.append(("plunge", a0) + tuple(m[2:]))
            out += [("feed", p) + tuple(m[2:3]) for p in A_in[1:-1]]
            out.append(("feed", s) + tuple(m[2:3]))
            rep.lead_in += 1
        out += list(moves[i + 1:j])
        e = pts[-1]
        d_out = _dir_from(pts, False)
        if lead_out and d_out is not None and len(pts) > 1:
            A_out, _ = _choose(e, d_out, r, sweep_deg, False, zfun, floor, tol, side, rep)
            if A_out is not None:
                ax = tuple(moves[j - 1][2:3])
                out += [("feed", p) + ax for p in A_out[1:]]
                rep.lead_out += 1
                if j < n and moves[j][0] == "rapid" and np.allclose(np.asarray(moves[j][1])[:2], e[:2], atol=1e-9):
                    q = np.asarray(moves[j][1], float).copy()
                    q[:2] = A_out[-1][:2]
                    out.append((moves[j][0], q) + tuple(moves[j][2:]))
                    j += 1
        i = j
    return out, rep


def check_arcs(moves: List[tuple], zfun, floor=None, tol: float = 0.005) -> Dict[str, float]:
    """Smallest clearance of every feed and plunge point above the part's drop-cutter height and above the floor
    (negative: a gouge or a point below the floor). For tests and reports."""
    worst_part, worst_floor = math.inf, math.inf
    for m in moves:
        if m[0] not in ("feed", "plunge"):
            continue
        x, y, z = (float(v) for v in m[1])
        h = float(zfun(x, y))
        if math.isfinite(h):
            worst_part = min(worst_part, z - h)
        if floor is not None:
            worst_floor = min(worst_floor, z - float(floor(x, y)))
    return {"part_clearance_mm": worst_part, "floor_clearance_mm": worst_floor}
