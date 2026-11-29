# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Robotic chiselling with a pneumatic chisel: chisel shapes, strokes over a surface, and the material each stroke
removes from the voxel stock (lithocam.sdfstock.SdfStock.cut_chisel).

Context. Hand stone carving dresses a surface with a point (punch), a tooth (claw) and a flat chisel, struck at an
angle to the surface; robotic carving drives the same chisels with a pneumatic hammer on the arm (Shaked,
Bar-Sinai and Sprecher 2021, "Adaptive robotic stone carving: Method, tools, and experiments", Automation in
Construction 129, doi 10.1016/j.autcon.2021.103809, who record manual strokes and transfer them to a robot with a
pneumatic chisel). lithocam plans the strokes and simulates the removal geometrically; it does not model fracture.

Chisel shapes (ChiselSpec; the axis runs from the tip to the holder):
  point  a cone of half angle `half_angle_deg` (a punch);
  flat   a wedge: the edge `width` mm long, the two faces at +-half_angle_deg from the axis;
  tooth  the flat wedge cut into `teeth` teeth (tooth and gap of equal width, a tooth at each end).
EXAMPLE_* values are example sizes to edit, not data from a catalogue.

A stroke. The chisel leans toward the stroke direction t at the attack angle `attack_deg` between its axis and the
surface: axis a = -cos(attack) t + sin(attack) n (n the surface normal), so the tip points forward and down. The
tip enters at the stroke start, goes down along the surface at the attack angle until it is `depth` below the
surface (a ramp of depth / tan(attack) along the surface), follows the surface at that depth to the stroke end, and
backs out along its axis. The blade lies across the stroke (b = n x t). Removal is the chisel solid swept along the
tip path: a geometric bound of a chip, which in stone breaks out along fractures the sweep does not predict.

Forces. Impact forces and energies are not computed here: no sourced constant for them is in lithocam
(docs/CHISEL.md). Strokes carry their removed volume only.

Strokes over a region (strokes_on_map): rows `spacing` mm apart across the stroke direction, strokes `length` mm long
with `gap` mm between them along a row, every second row shifted by half a pitch (stagger), all laid out in the uv
plane of a conformal map (lithocam.conformal) and mapped to the surface, so the pattern follows a curved surface.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

EXAMPLE_WIDTH = {"point": 0.0, "tooth": 20.0, "flat": 20.0}    # mm, example edge widths
EXAMPLE_TEETH = 5                                               # example tooth count
EXAMPLE_HALF_ANGLE = {"point": 20.0, "tooth": 15.0, "flat": 15.0}   # deg, example (half of the included angle)
EXAMPLE_LENGTH = 40.0                                           # mm, example cutting part along the axis
KINDS = ("point", "tooth", "flat")


@dataclass
class ChiselSpec:
    kind: str = "point"
    width: float = 0.0
    half_angle_deg: float = 20.0
    length: float = EXAMPLE_LENGTH
    teeth: int = 0
    source: str = "example"

    def check(self):
        if self.kind not in KINDS:
            raise ValueError("chisel kind is point, tooth or flat (got '{}')".format(self.kind))
        if self.kind != "point" and self.width <= 0:
            raise ValueError("a {} chisel needs a blade width > 0".format(self.kind))
        if self.kind == "tooth" and self.teeth < 2:
            raise ValueError("a tooth chisel needs at least 2 teeth")
        if not 0 < self.half_angle_deg < 80:
            raise ValueError("half angle must be in (0, 80) deg")
        return self


def example_spec(kind: str) -> ChiselSpec:
    if kind not in KINDS:
        raise ValueError("chisel kind is point, tooth or flat (got '{}')".format(kind))
    return ChiselSpec(kind, EXAMPLE_WIDTH[kind], EXAMPLE_HALF_ANGLE[kind], EXAMPLE_LENGTH,
                      EXAMPLE_TEETH if kind == "tooth" else 0, "example").check()


def spec_from_tool(tool, kind: str = "", width: float = 0.0, teeth: int = 0, half_angle_deg: float = 0.0
                   ) -> ChiselSpec:
    """Chisel shape of a library tool (lithocam ToolKind.Chisel): profile point / tooth / flat, kerf = edge width,
    flutes = teeth, tip_angle = included angle, flute_length = cutting length. Step values override; what is
    missing takes the EXAMPLE_* value of the kind (the source then says so)."""
    k = (kind or str(getattr(tool, "profile", "") or "") or "point").strip().lower()
    if k not in KINDS:
        raise ValueError("chisel kind is point, tooth or flat (got '{}')".format(k))
    ex = example_spec(k)
    used_example = []
    w = float(width) if width and width > 0 else float(getattr(tool, "kerf", 0.0) or 0.0)
    if k == "point":
        w = 0.0
    elif w <= 0:
        w = ex.width
        used_example.append("width")
    n = int(teeth) if teeth and teeth > 0 else int(getattr(tool, "flutes", 0) or 0)
    if k == "tooth" and n < 2:
        n = ex.teeth
        used_example.append("teeth")
    ta = float(getattr(tool, "tip_angle", 0.0) or 0.0)
    ha = float(half_angle_deg) if half_angle_deg and half_angle_deg > 0 else (ta / 2 if ta > 0 else 0.0)
    if ha <= 0:
        ha = ex.half_angle_deg
        used_example.append("angle")
    L = float(getattr(tool, "flute_length", 0.0) or 0.0) or ex.length
    src = "tool {}".format(getattr(tool, "id", "?")) + (" + example " + ", ".join(used_example) if used_example
                                                        else "")
    return ChiselSpec(k, w, ha, L, n if k == "tooth" else 0, src).check()


@dataclass
class Stroke:
    tip: np.ndarray          # (n, 3) tip path, mm
    axis: np.ndarray         # (n, 3) unit, tip to holder
    blade: np.ndarray        # (n, 3) unit, along the edge
    surface: np.ndarray      # (n, 3) surface points under the path
    normal: np.ndarray       # (n, 3)
    removed: float = 0.0     # mm3 (after simulate)


def stroke_from_surface(X: np.ndarray, N: np.ndarray, attack_deg: float, depth: float) -> Optional[Stroke]:
    """A stroke along surface samples X (n, 3) with normals N: the ramp at the attack angle, then `depth` below."""
    X, N = np.asarray(X, float), np.asarray(N, float)
    if len(X) < 2:
        return None
    T = np.gradient(X, axis=0)
    T = T - N * np.sum(T * N, 1, keepdims=True)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    al = math.radians(attack_deg)
    if not 0 < al < math.pi / 2 + 1e-9:
        raise ValueError("attack angle must be in (0, 90] deg")
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
    ramp = depth / math.tan(al) if al < math.pi / 2 - 1e-9 else 0.0
    d = depth * np.clip(s / ramp, 0.0, 1.0) if ramp > 0 else np.full(len(s), depth)
    A = -math.cos(al) * T + math.sin(al) * N
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    B = np.cross(N, T)
    B /= np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    return Stroke(X - N * d[:, None], A, B, X, N)


def stroke_layout(region_uv: Sequence[float], length: float, spacing: float, gap: float = 0.0,
                  direction_deg: float = 90.0, stagger: bool = True, margin: float = 0.0
                  ) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Stroke start and end points in uv over the rectangle (umin, vmin, umax, vmax), rows across the direction."""
    u0, v0, u1, v1 = map(float, region_uv)
    if length <= 0 or spacing <= 0:
        raise ValueError("stroke length and spacing must be > 0")
    a = math.radians(direction_deg)
    t = np.array([math.cos(a), math.sin(a)])
    nrm = np.array([-t[1], t[0]])
    c = np.array([(u0 + u1) / 2, (v0 + v1) / 2])
    R = 0.5 * math.hypot(u1 - u0, v1 - v0)
    pitch = length + max(gap, 0.0)
    out = []
    for r, off in enumerate(np.arange(-R, R + 1e-9, spacing)):
        sh = (pitch / 2 if (stagger and r % 2) else 0.0)
        for s in np.arange(-R - pitch + sh, R, pitch):
            p = c + nrm * off + t * s
            q = p + t * length
            lo, hi = np.minimum(p, q), np.maximum(p, q)
            if lo[0] >= u0 + margin and lo[1] >= v0 + margin and hi[0] <= u1 - margin and hi[1] <= v1 - margin:
                out.append((p, q))
    return out


def strokes_on_map(cmap, region_uv: Sequence[float], length: float, spacing: float, gap: float = 0.0,
                   direction_deg: float = 90.0, stagger: bool = True, attack_deg: float = 30.0,
                   depth: float = 2.0, step: float = 1.0, margin: float = 0.0) -> Tuple[List[Stroke], Dict]:
    """Strokes laid out in uv (stroke_layout) and mapped onto the surface of the conformal map."""
    lay = stroke_layout(region_uv, length, spacing, gap, direction_deg, stagger, margin)
    out, off = [], 0
    smax = float(np.max(cmap.scale[cmap.scale > 0]))
    for p, q in lay:
        n = max(int(math.ceil(length / max(step / smax, 1e-6))), 2) + 1
        P = p + np.linspace(0, 1, n)[:, None] * (q - p)
        X, N, ok = cmap.to_surface(P, tol=1e-6)
        if not ok.all():
            off += 1
            continue
        st = stroke_from_surface(X, N, attack_deg, depth)
        if st is not None:
            out.append(st)
    return out, {"laid_out": len(lay), "off_surface": off, "strokes": len(out)}


def simulate(stock, strokes: List[Stroke], spec: ChiselSpec) -> float:
    """Cut every stroke into the SdfStock; sets Stroke.removed and returns the total (mm3)."""
    spec.check()
    tot = 0.0
    for st in strokes:
        v = 0.0
        for k in range(1, len(st.tip)):
            v += stock.cut_chisel(st.tip[k - 1], st.tip[k], st.axis[k - 1], st.blade[k - 1], spec.kind, spec.width,
                                  spec.half_angle_deg, spec.length, spec.teeth, st.axis[k], st.blade[k])
        st.removed = v
        tot += v
    return tot


def stroke_moves(strokes: List[Stroke], lift: float, skim=None, clearance_z: float = 0.0) -> List[tuple]:
    """Robot moves (cam.py format: kind, tip mm, axis) of the strokes in their order: approach along the chisel
    axis to `lift` mm off the surface, plunge to the surface contact, feed along the tip path, back out along the
    axis until `lift` mm clear of the surface. Links between strokes rise over the surface (skim, a
    drawing.surface.HeightSkim) or to clearance_z."""
    moves = []
    prev = None
    for st in strokes:
        a0 = st.axis[0]
        sin_a = float(a0 @ st.normal[0])
        approach = st.tip[0] + a0 * (lift / max(sin_a, 1e-3))
        depth_end = float((st.surface[-1] - st.tip[-1]) @ st.normal[-1])
        out = st.tip[-1] + st.axis[-1] * ((depth_end + lift) / max(float(st.axis[-1] @ st.normal[-1]), 1e-3))
        if prev is not None:
            if clearance_z > 0:
                zs = clearance_z
            else:
                zs = (skim.max_along(prev, approach) + lift) if skim is not None else -np.inf
            if zs > min(prev[2], approach[2]) + 1e-9:
                zs = max(zs, prev[2], approach[2])
                moves += [("rapid", np.array([prev[0], prev[1], zs]), prev_axis),
                          ("rapid", np.array([approach[0], approach[1], zs]), a0)]
        moves.append(("rapid", approach, a0))
        moves.append(("plunge", st.tip[0], a0))
        for p, a in zip(st.tip[1:], st.axis[1:]):
            moves.append(("feed", p, a))
        moves.append(("rapid", out, st.axis[-1]))
        prev, prev_axis = out, st.axis[-1]
    return moves
