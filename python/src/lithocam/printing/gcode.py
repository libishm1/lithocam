# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Read printer G-code (slicer output) into a toolpath: travel and extrusion moves, arcs, layers, process records.

Inputs: plain .gcode/.gco/.nc/.ngc text, and .gcode.3mf archives (a zip with Metadata/plate_<n>.gcode). Binary
G-code (.bgcode) is refused with a message. Written from the RepRap/Marlin G-code conventions, read for behaviour only.

Handled words and modes
  G0 G1                 linear move (G0 is travel unless it extrudes)
  G2 G3                 arc, clockwise / counter-clockwise seen from the positive normal of the active plane:
                        I J K centre offsets (always incremental from the start point) or R (radius; R < 0 takes the
                        arc over 180 degrees); P = extra full turns; the third axis moves linearly (helix)
  G17 G18 G19           arc plane XY, ZX, YZ
  G20 G21               inch / mm (everything is stored in mm)
  G90 G91               absolute / incremental X Y Z (and E unless M82/M83 say otherwise)
  M82 M83               absolute / relative E
  G92                   set the position of any axis without motion (X Y Z E)
  M104 M109 S           nozzle temperature; M140 M190 S bed temperature; M106 S / M107 fan (process records)
  A-axis .ngc          "#5 = k" header and A[#5*s] (cumulative extrusion on the A axis, s = path length / 10):
                        A[#5<s>] without '*' (the controller reads a parameter number) and a missing #5 header are
                        reported as issues and read as #5 x s, with #5 = 1 when unset.
Layers are numbered by the Z of the extruding moves (a new layer starts when an extruding move runs at a new Z
after a layer has been printed); slicer layer comments (;LAYER_CHANGE, ;LAYER:n, ; CHANGE_LAYER) are counted too.
Feature comments (; FEATURE: x, ;TYPE:x) tag each move.

Arc handling (`arcs`): "arc" (default) samples each arc within a chord tolerance and measures its exact length
sqrt((r theta)^2 + dz^2); "chord" replaces each arc by its straight chord; "lines_only" drops the arc moves but
keeps the position right; "stale" reproduces the reader defect of skipping arcs AND leaving the cursor at the arc
start (the next linear move then spans the arc as a phantom segment). The last two exist to measure what a reader
without arcs loses; never use them for a print.
"""
from __future__ import annotations

import math
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

ARC_MODES = ("arc", "chord", "lines_only", "stale")
_WORD = re.compile(r"([A-Za-z])\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)")
_A_OK = re.compile(r"A\[\s*#5\s*\*\s*([-+0-9.eE]+)\s*\]")
_A_BROKEN = re.compile(r"A\[\s*#5([0-9.]+)\s*\]")
_ASSIGN5 = re.compile(r"^\s*#5\s*=\s*([-+0-9.eE]+)")
_SETTING = re.compile(r"^;\s*([A-Za-z0-9_ \-\[\]]+?)\s*=\s*(.*)$")


class GcodeReadError(ValueError):
    pass


@dataclass
class Toolpath:
    """Moves of a G-code file. Per move i: start[i], end[i] (mm), length[i] (mm, exact for arcs), e[i] (extruder
    delta in the file's E units), feed[i] (mm/min), kind[i] (0..3 = G0..G3), extruding[i], layer[i] (-1 = travel
    before the first layer), feature[i] (index into features), line[i] (1-based source line). poly[i] is the move
    sampled as a polyline (start .. end, arcs within the chord tolerance)."""
    source: str
    start: np.ndarray
    end: np.ndarray
    length: np.ndarray
    e: np.ndarray
    feed: np.ndarray
    kind: np.ndarray
    extruding: np.ndarray
    layer: np.ndarray
    feature: np.ndarray
    line: np.ndarray
    poly: List[np.ndarray]
    features: List[str]
    layer_z: List[float]
    records: List[Tuple[int, str, Dict[str, float]]]      # (move index before which it applies, kind, data)
    settings: Dict[str, str]
    issues: List[str] = field(default_factory=list)
    arcs: str = "arc"
    layer_comments: int = 0
    retractions: int = 0
    e_axis: str = "E"
    multiplier: Optional[float] = None                    # A-axis .ngc: #5

    @property
    def n_layers(self) -> int:
        return len(self.layer_z)

    def lengths(self, feature: Optional[str] = None) -> Tuple[float, float]:
        """(extruding length, travel length) in mm; `feature` limits the extruding length to one feature tag."""
        ex = self.extruding
        if feature is not None:
            fid = self.features.index(feature) if feature in self.features else -1
            ex = ex & (self.feature == fid)
        return float(self.length[ex].sum()), float(self.length[~self.extruding].sum())

    def time_s(self) -> float:
        """Motion time at the programmed feeds (no acceleration), seconds."""
        f = np.where(self.feed > 0, self.feed, np.nan)
        t = self.length / (f / 60.0)
        return float(np.nansum(t))

    def summary(self) -> Dict[str, object]:
        ext, trav = self.lengths()
        zs = np.asarray(self.layer_z)
        hs = np.diff(zs) if len(zs) > 1 else np.array([])
        n_arc = int(np.sum(self.kind >= 2))
        n_arc_ext = int(np.sum((self.kind >= 2) & self.extruding))
        out = {"source": self.source, "moves": int(len(self.length)), "arc_moves": n_arc,
               "arc_moves_extruding": n_arc_ext, "layers": self.n_layers,
               "layer_height_mm": float(np.median(hs)) if len(hs) else None,
               "z_top_mm": float(zs.max()) if len(zs) else None, "extrude_mm": ext, "travel_mm": trav,
               "e_total": float(self.e[self.extruding].sum()), "retractions": self.retractions,
               "time_s": self.time_s(), "layer_comments": self.layer_comments, "arcs": self.arcs,
               "features": {f: self.lengths(f)[0] for f in self.features if f}, "issues": list(self.issues)}
        if self.multiplier is not None:
            out["ngc_#5"] = self.multiplier
        return out

    def setting(self, *keys: str) -> Optional[str]:
        for k in keys:
            if k in self.settings:
                return self.settings[k]
        return None


def _num(s: str) -> float:
    return float(s)


def read_text(path: Union[str, Path], plate: int = 1) -> Tuple[str, Dict[str, str]]:
    """G-code text of a file, and the slicer settings stored beside it in a .gcode.3mf (Metadata/*.config as
    key = value lines or JSON). `plate` picks Metadata/plate_<plate>.gcode in a 3mf."""
    p = Path(path)
    name = p.name.lower()
    if name.endswith(".bgcode"):
        raise GcodeReadError("{}: binary G-code is not read; export plain G-code from the slicer".format(p.name))
    settings: Dict[str, str] = {}
    if name.endswith(".3mf"):
        with zipfile.ZipFile(p) as z:
            names = z.namelist()
            want = "Metadata/plate_{}.gcode".format(plate)
            gc = [n for n in names if n.lower().endswith(".gcode")]
            if want not in names:
                if not gc:
                    raise GcodeReadError("{}: no G-code in the archive (a project 3mf, not a sliced "
                                         ".gcode.3mf?)".format(p.name))
                want = gc[0]
            text = z.read(want).decode("utf-8", errors="replace")
            for n in names:
                if n.lower().endswith(".config") or n.lower().endswith("project_settings.config"):
                    raw = z.read(n).decode("utf-8", errors="replace")
                    if raw.lstrip().startswith("{"):
                        import json
                        try:
                            d = json.loads(raw)
                            for k, v in d.items():
                                if isinstance(v, (str, int, float)):
                                    settings.setdefault(k, str(v))
                                elif isinstance(v, list) and v and isinstance(v[0], (str, int, float)):
                                    settings.setdefault(k, str(v[0]))
                        except ValueError:
                            pass
        return text, settings
    return p.read_text(encoding="utf-8", errors="replace"), settings


def _arc(p0, p1, c, plane, cw, turns, tol):
    """Polyline of an arc from p0 to p1 about centre c (3-vectors, the centre in the plane), the out-of-plane axis
    linear. Returns (points, exact length)."""
    a, b, n = plane
    u0 = np.array([p0[a] - c[a], p0[b] - c[b]])
    u1 = np.array([p1[a] - c[a], p1[b] - c[b]])
    r0, r1 = float(np.hypot(*u0)), float(np.hypot(*u1))
    r = 0.5 * (r0 + r1)
    t0, t1 = math.atan2(u0[1], u0[0]), math.atan2(u1[1], u1[0])
    if cw:
        d = t0 - t1
        while d <= 1e-12:
            d += 2 * math.pi
        sweep = -(d + 2 * math.pi * turns)
    else:
        d = t1 - t0
        while d <= 1e-12:
            d += 2 * math.pi
        sweep = d + 2 * math.pi * turns
    dz = p1[n] - p0[n]
    L = math.hypot(r * abs(sweep), dz)
    if r <= 1e-12:
        return np.array([p0, p1]), float(np.linalg.norm(np.asarray(p1) - np.asarray(p0)))
    # segments so the chord sag r (1 - cos(dth/2)) stays below tol
    dth = 2 * math.acos(max(-1.0, min(1.0, 1 - tol / r))) if tol < r else math.pi / 2
    k = max(2, int(math.ceil(abs(sweep) / max(dth, 1e-6))))
    s = np.linspace(0.0, 1.0, k + 1)
    th = t0 + sweep * s
    rr = r0 + (r1 - r0) * s                      # a slightly inconsistent radius pair is blended, not snapped
    P = np.empty((k + 1, 3))
    P[:, a] = c[a] + rr * np.cos(th)
    P[:, b] = c[b] + rr * np.sin(th)
    P[:, n] = p0[n] + dz * s
    P[0], P[-1] = p0, p1
    return P, L


def parse(source: Union[str, Path], arcs: str = "arc", chord_tol: float = 0.01, plate: int = 1,
          text: Optional[str] = None) -> Toolpath:
    """Read a G-code file (or `text`) into a Toolpath. `chord_tol` (mm) bounds the arc sampling sag."""
    if arcs not in ARC_MODES:
        raise ValueError("arcs must be one of {}".format(ARC_MODES))
    settings: Dict[str, str] = {}
    name = "text"
    if text is None:
        text, settings = read_text(source, plate)
        name = Path(source).name
    lines = text.splitlines()
    pos = np.zeros(3)
    e_pos = 0.0
    absolute, e_abs = True, True
    e_mode_set = False
    unit = 1.0
    plane = (0, 1, 2)
    feed = 0.0
    feature = ""
    features = [""]
    fidx = {"": 0}
    S, E, Ln, De, Fd, Kd, Ft, Li, Po = [], [], [], [], [], [], [], [], []
    records: List[Tuple[int, str, Dict[str, float]]] = []
    issues: List[str] = []
    layer_comments = 0
    mult = None
    a_broken = 0
    a_seen = 0
    e_axis = "E"
    stale_from = None              # "stale" arc mode: the position the buggy reader still believes
    for ln_no, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line:
            continue
        m5 = _ASSIGN5.match(line)
        if m5:
            mult = float(m5.group(1))
            continue
        if line.startswith(";") or line.startswith("("):
            body = line.lstrip(";( ").rstrip(")").strip()
            up = body.upper()
            if up.startswith("FEATURE:") or up.startswith("TYPE:"):
                feature = body.split(":", 1)[1].strip()
                if feature not in fidx:
                    fidx[feature] = len(features)
                    features.append(feature)
            elif up.startswith("LAYER_CHANGE") or up.startswith("LAYER:") or up.startswith("CHANGE_LAYER"):
                layer_comments += 1
            ms = _SETTING.match(line)
            if ms:
                settings.setdefault(ms.group(1).strip(), ms.group(2).strip())
            continue
        code = line.split(";", 1)[0]
        code = re.sub(r"\([^)]*\)", "", code).strip()
        if not code:
            continue
        a_val = None
        if "A[" in code:
            ma = _A_OK.search(code)
            if ma:
                a_val = float(ma.group(1))
            else:
                mb = _A_BROKEN.search(code)
                if mb:
                    a_val = float(mb.group(1))
                    a_broken += 1
            code = re.sub(r"A\[[^\]]*\]", "", code)
            a_seen += 1
        words = [(k.upper(), _num(v)) for k, v in _WORD.findall(code)]
        if not words:
            continue
        g = [int(round(v)) if abs(v - round(v)) < 1e-9 else v for k, v in words if k == "G"]
        mcodes = [int(round(v)) for k, v in words if k == "M"]
        w: Dict[str, float] = {}
        for k, v in words:
            if k not in ("G", "M"):
                w.setdefault(k, v)
        for gc in g:
            if gc == 90:
                absolute = True
                if not e_mode_set:
                    e_abs = True
            elif gc == 91:
                absolute = False
                if not e_mode_set:
                    e_abs = False
            elif gc == 20:
                unit = 25.4
            elif gc == 21:
                unit = 1.0
            elif gc == 17:
                plane = (0, 1, 2)
            elif gc == 18:
                plane = (2, 0, 1)
            elif gc == 19:
                plane = (1, 2, 0)
        for mc in mcodes:
            if mc == 82:
                e_abs, e_mode_set = True, True
            elif mc == 83:
                e_abs, e_mode_set = False, True
            elif mc in (104, 109) and "S" in w:
                records.append((len(S), "nozzle_temp", {"celsius": w["S"], "wait": float(mc == 109)}))
            elif mc in (140, 190) and "S" in w:
                records.append((len(S), "bed_temp", {"celsius": w["S"], "wait": float(mc == 190)}))
            elif mc == 106:
                records.append((len(S), "fan", {"value": w.get("S", 255.0)}))
            elif mc == 107:
                records.append((len(S), "fan", {"value": 0.0}))
        if 92 in g:
            for i, ax in enumerate("XYZ"):
                if ax in w:
                    pos[i] = w[ax] * unit
            if "E" in w:
                e_pos = w["E"]
            stale_from = None
            continue
        motion = [gc for gc in g if gc in (0, 1, 2, 3)]
        if not motion:
            continue
        kind = motion[-1]
        if "F" in w:
            feed = w["F"] * unit
        new = pos.copy()
        for i, ax in enumerate("XYZ"):
            if ax in w:
                new[i] = (w[ax] * unit) if absolute else (pos[i] + w[ax] * unit)
        de = 0.0
        if a_val is not None:                         # A-axis .ngc: cumulative extrusion
            e_axis = "A"
            val = a_val * (mult if mult is not None else 1.0)
            de = val - e_pos
            e_pos = val
        elif "E" in w:
            if e_abs:
                de = w["E"] - e_pos
                e_pos = w["E"]
            else:
                de = w["E"]
                e_pos += w["E"]
        if kind in (2, 3):
            if arcs == "lines_only":
                pos = new
                continue
            if arcs == "stale":
                if stale_from is None:
                    stale_from = pos.copy()
                pos = new
                continue
            a, b, n = plane
            if "R" in w and not any(k in w for k in "IJK"):
                rr = w["R"] * unit
                dx, dy = new[a] - pos[a], new[b] - pos[b]
                dd = math.hypot(dx, dy)
                if dd < 1e-12 or abs(rr) < dd / 2 - 1e-9:
                    issues.append("line {}: arc radius R{} cannot reach the end point; read as a line".format(
                        ln_no, w["R"]))
                    c = None
                else:
                    hh = math.sqrt(max(rr * rr - dd * dd / 4, 0.0))
                    mx, my = (pos[a] + new[a]) / 2, (pos[b] + new[b]) / 2
                    ux, uy = -dy / dd, dx / dd                 # left normal of the chord
                    sgn = 1.0 if (kind == 3) == (rr > 0) else -1.0
                    c = pos.copy()
                    c[a], c[b] = mx + sgn * hh * ux, my + sgn * hh * uy
            else:
                off = {0: "I", 1: "J", 2: "K"}
                c = pos.copy()
                c[a] = pos[a] + w.get(off[a], 0.0) * unit
                c[b] = pos[b] + w.get(off[b], 0.0) * unit
            if c is None or arcs == "chord":
                P = np.array([pos.copy(), new.copy()])
                L = float(np.linalg.norm(new - pos))
            else:
                P, L = _arc(pos.copy(), new.copy(), c, plane, kind == 2, int(w.get("P", 1)) - 1 if "P" in w else 0,
                            chord_tol)
        else:
            start = pos.copy() if stale_from is None else stale_from
            stale_from = None
            P = np.array([start, new.copy()])
            L = float(np.linalg.norm(new - start))
        S.append(P[0].copy())
        E.append(new.copy())
        Ln.append(L)
        De.append(de)
        Fd.append(feed)
        Kd.append(kind)
        Ft.append(fidx[feature])
        Li.append(ln_no)
        Po.append(P)
        pos = new
    n = len(S)
    start = np.array(S).reshape(n, 3)
    end = np.array(E).reshape(n, 3)
    length = np.array(Ln, dtype=float)
    e = np.array(De, dtype=float)
    extruding = (e > 1e-9) & (length > 1e-9)
    retracts = int(np.sum((e < -1e-9) & (length <= 1e-9)))
    # layers: a new layer at each new Z of planar extruding moves. A spiral (vase) path rises in every move and
    # each move starts where the last ended: it stays in one layer until it has risen by one layer height (the
    # slicer's layer_height setting, else the step between the planar layers before it)
    layer = np.full(n, -1, dtype=int)
    layer_z: List[float] = []
    cur, z0, prev_end = -1, 0.0, None
    try:
        href = float(str(settings.get("layer_height", "")).split(",")[0])
    except ValueError:
        href = 0.0
    for i in range(n):
        if extruding[i]:
            zs, ze = float(start[i, 2]), float(end[i, 2])
            rising = ze - zs > 1e-6
            continuous = prev_end is not None and abs(zs - prev_end) < 1e-6
            if cur < 0:
                new = True
            elif rising and continuous:
                h = href if href > 0 else (float(np.median(np.diff(layer_z))) if len(layer_z) > 1 else 0.0)
                new = h > 0 and ze - z0 >= h - 1e-6
            else:
                new = abs(ze - layer_z[cur]) > 1e-3
            if new:
                cur += 1
                layer_z.append(round(ze, 4))
                z0 = ze
            prev_end = ze
        layer[i] = cur
    tp = Toolpath(name, start, end, length, e, np.array(Fd, float), np.array(Kd, int), extruding, layer,
                  np.array(Ft, int), np.array(Li, int), Po, features, layer_z, records, settings, issues, arcs,
                  layer_comments, retracts, e_axis, mult)
    if a_seen:
        if a_broken:
            issues.append("{} of {} moves write A[#5<s>] without '*': a LinuxCNC-type controller reads #5<s> as a "
                          "parameter number, not #5 x s. Read here as #5 x s; fix the file (A[#5 -> A[#5*) before "
                          "printing".format(a_broken, a_seen))
        if mult is None:
            issues.append("no '#5 = <value>' header: the extrusion multiplier is undefined on the controller. Read "
                          "here with #5 = 1; set it for the pump")
        ok = extruding
        if ok.any():
            ratio = float(np.median(length[ok] / (e[ok] / (mult or 1.0) * 10.0)))
            if abs(ratio - 1) > 0.02:
                issues.append("the A axis is not cumulative path length / 10 (median ratio {:.3f})".format(ratio))
    nofeed = sum(1 for f in Fd if f <= 0)
    if nofeed:
        issues.append("{} moves have no feed rate".format(nofeed))
    return tp


def runs(tp: Toolpath, min_len: float = 0.0) -> List[Dict[str, object]]:
    """Continuous extruding runs: {"points": (n, 3) mm, "e_per_mm": (n-1,) per segment, "feed": (n-1,) mm/min,
    "layer": int, "feature": str}. A run breaks at a travel, a retraction, a feature change or a layer change."""
    out: List[Dict[str, object]] = []
    cur = None
    for i in range(len(tp.length)):
        if not tp.extruding[i]:
            cur = None
            continue
        P = tp.poly[i]
        segL = np.linalg.norm(np.diff(P, axis=0), axis=1)
        epm = float(tp.e[i]) / max(float(tp.length[i]), 1e-12)
        if (cur is None or cur["layer"] != int(tp.layer[i]) or cur["feature"] != tp.features[tp.feature[i]]
                or np.linalg.norm(cur["_pts"][-1] - P[0]) > 1e-6):
            cur = {"layer": int(tp.layer[i]), "feature": tp.features[tp.feature[i]], "_pts": [P[0]], "_e": [],
                   "_f": []}
            out.append(cur)
        cur["_pts"].extend(list(P[1:]))
        cur["_e"].extend([epm] * len(segL))
        cur["_f"].extend([float(tp.feed[i])] * len(segL))
    res = []
    for r in out:
        pts = np.asarray(r.pop("_pts"))
        r["points"] = pts
        r["e_per_mm"] = np.asarray(r.pop("_e"))
        r["feed"] = np.asarray(r.pop("_f"))
        if float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) >= min_len:
            res.append(r)
    return res


def arc_loss(source, feature: Optional[str] = None, chord_tol: float = 0.01) -> Dict[str, float]:
    """Extruding path length (mm) read with arcs, lines only, chords and the stale-cursor defect, and the share of
    the true length each reading loses or invents. `feature` limits it to one slicer feature (e.g. Sparse infill)."""
    text, settings = read_text(source)
    out: Dict[str, float] = {}
    for mode in ARC_MODES:
        tp = parse(source, arcs=mode, chord_tol=chord_tol, text=text)
        out[mode] = tp.lengths(feature)[0]
    true = out["arc"] or 1.0
    out["lines_only_loss"] = 1.0 - out["lines_only"] / true
    out["stale_error"] = out["stale"] / true - 1.0
    out["chord_error"] = out["chord"] / true - 1.0
    return out
