# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""URDF linter for the robot library.

Checks come from two places, and every finding says which:

- the error catalogue of D. Tola and P. Corke, "Understanding URDF: A Dataset and Analysis", arXiv:2308.00514
  (2023): the ROS parser failures of its Table VII (A joint limits without effort and velocity, B no link elements,
  C non-unique link, D no robot name, E parent link not found, F XML parsing failed, and the warning for an
  undefined material), the bundles with visual but no collision meshes (Section IV-E), the CAD file types that
  differ between copies of one robot (Table IX) and the frame names "world" and "flange" (Table XIII);
- lithocam's own checks for what its loaders need (marked "lithocam"): mesh paths that resolve, mesh units,
  inertia that is physically possible, consistent joint limits, mimic joints and the REP-199 frames
  (base_link, flange, tool0).

    python -m lithocam.robotlib.lint path/to/robot.urdf [--json]

Mesh URIs are resolved against the URDF's folder (relative paths and package://<pkg>/... looked up in the folder,
its parents and a <pkg> folder above it); `resolve` lets a caller supply its own mapping.
"""
from __future__ import annotations

import json
import math
import re
import struct
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

PAPER = "Tola & Corke 2023, arXiv:2308.00514"
MESH_EXT = (".stl", ".dae", ".obj")          # what lithocam's studio and Tesseract read
MAX_LINK_M = 4.0                             # a link mesh longer than this (m) is likely in millimetres


@dataclass
class Finding:
    code: str           # stable id, e.g. "U-E" (paper Table VII E) or "L-MESH-MISSING"
    severity: str       # "error" (the file cannot be used as is), "warning", "info"
    where: str          # link or joint name, or "" for the file
    message: str
    source: str         # PAPER or "lithocam"


def _f(code, sev, where, msg, src="lithocam"):
    return Finding(code, sev, where, msg, src)


# ---------------------------------------------------------------- mesh readers (bounding boxes only)
def stl_bbox(path: Path) -> Optional[Tuple[List[float], List[float]]]:
    b = Path(path).read_bytes()
    pts = []
    if len(b) >= 84:
        n = struct.unpack_from("<I", b, 80)[0]
        if 84 + 50 * n == len(b):
            for i in range(n):
                v = struct.unpack_from("<9f", b, 84 + 50 * i + 12)
                pts.extend((v[0:3], v[3:6], v[6:9]))
            return _bbox(pts)
    text = b.decode("ascii", "replace")
    for m in re.finditer(r"vertex\s+(\S+)\s+(\S+)\s+(\S+)", text):
        pts.append(tuple(float(x) for x in m.groups()))
    return _bbox(pts)


def _mat_mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def _node_tf(node, ns):
    """4x4 of a COLLADA <node>'s transform elements, in document order."""
    M = [[float(i == j) for j in range(4)] for i in range(4)]
    for e in node:
        tag = e.tag[len(ns):]
        v = [float(x) for x in (e.text or "").split()]
        if tag == "matrix" and len(v) == 16:
            T = [v[0:4], v[4:8], v[8:12], v[12:16]]
        elif tag == "translate" and len(v) == 3:
            T = [[1, 0, 0, v[0]], [0, 1, 0, v[1]], [0, 0, 1, v[2]], [0, 0, 0, 1]]
        elif tag == "scale" and len(v) == 3:
            T = [[v[0], 0, 0, 0], [0, v[1], 0, 0], [0, 0, v[2], 0], [0, 0, 0, 1]]
        elif tag == "rotate" and len(v) == 4:
            x, y, z = v[:3]
            n = math.sqrt(x * x + y * y + z * z) or 1.0
            x, y, z = x / n, y / n, z / n
            c, s = math.cos(math.radians(v[3])), math.sin(math.radians(v[3]))
            C = 1 - c
            T = [[c + x * x * C, x * y * C - z * s, x * z * C + y * s, 0],
                 [y * x * C + z * s, c + y * y * C, y * z * C - x * s, 0],
                 [z * x * C - y * s, z * y * C + x * s, c + z * z * C, 0], [0, 0, 0, 1]]
        else:
            continue
        M = _mat_mul(M, T)
    return M


def dae_bbox(path: Path) -> Optional[Tuple[List[float], List[float]]]:
    """Bounding box in metres of a COLLADA file's geometry as placed by its visual scene (node matrix, translate,
    rotate and scale elements and <unit meter=...> applied). Geometry not instanced by a node is taken as is."""
    root = ET.parse(path).getroot()
    ns = re.match(r"\{.*\}", root.tag)
    ns = ns.group(0) if ns else ""
    unit = root.find(".//{0}asset/{0}unit".format(ns))
    scale = float(unit.get("meter", "1")) if unit is not None else 1.0
    geom_pts = {}
    for g in root.iter(ns + "geometry"):
        pts = []
        for src in g.iter(ns + "source"):
            if "position" not in (src.get("id", "") + src.get("name", "")).lower():
                continue
            fa = src.find(ns + "float_array")
            if fa is None or not fa.text:
                continue
            v = [float(x) for x in fa.text.split()]
            pts.extend(zip(v[0::3], v[1::3], v[2::3]))
        geom_pts[g.get("id")] = pts
    out, used = [], set()

    def walk(node, M):
        M = _mat_mul(M, _node_tf(node, ns))
        for ig in node.findall(ns + "instance_geometry"):
            gid = ig.get("url", "").lstrip("#")
            used.add(gid)
            for p in geom_pts.get(gid, []):
                out.append(tuple(scale * sum(M[i][k] * (p[k] if k < 3 else 1.0) for k in range(4)) for i in range(3)))
        for ch in node.findall(ns + "node"):
            walk(ch, M)
    I4 = [[float(i == j) for j in range(4)] for i in range(4)]
    for vs in root.iter(ns + "visual_scene"):
        for n in vs.findall(ns + "node"):
            walk(n, I4)
    for gid, pts in geom_pts.items():
        if gid not in used:
            out.extend(tuple(scale * c for c in p) for p in pts)
    return _bbox(out)


def obj_bbox(path: Path):
    pts = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("v "):
            p = line.split()
            pts.append((float(p[1]), float(p[2]), float(p[3])))
    return _bbox(pts)


def _bbox(pts):
    if not pts:
        return None
    lo = [min(p[k] for p in pts) for k in range(3)]
    hi = [max(p[k] for p in pts) for k in range(3)]
    return lo, hi


def mesh_bbox(path: Path):
    ext = Path(path).suffix.lower()
    try:
        return {".stl": stl_bbox, ".dae": dae_bbox, ".obj": obj_bbox}[ext](path)
    except (KeyError, ET.ParseError, ValueError, struct.error, OSError):
        return None


# ---------------------------------------------------------------- resolution
def default_resolver(urdf_path: Path) -> Callable[[str], Optional[Path]]:
    base = Path(urdf_path).resolve().parent

    def resolve(uri: str) -> Optional[Path]:
        if uri.startswith("file://"):
            p = Path(uri[7:].lstrip("/") if re.match(r"file:///[A-Za-z]:", uri) else uri[7:])
            return p if p.is_file() else None
        if uri.startswith("package://"):
            pkg, _, rest = uri[len("package://"):].partition("/")
            for d in [base] + list(base.parents)[:4]:
                for cand in (d / rest, d / pkg / rest):
                    if cand.is_file():
                        return cand
                if d.name == pkg and (d / rest).is_file():
                    return d / rest
            return None
        p = Path(uri) if Path(uri).is_absolute() else base / uri
        return p if p.is_file() else None
    return resolve


# ---------------------------------------------------------------- the linter
def lint_text(text: str, resolve: Optional[Callable[[str], Optional[Path]]] = None,
              check_meshes: bool = True) -> List[Finding]:
    out: List[Finding] = []
    try:
        root = ET.fromstring(text)
    except ET.ParseError as e:
        return [_f("U-F", "error", "", "XML parsing failed: {}".format(e), PAPER)]
    if root.tag != "robot":
        return [_f("U-F", "error", "", "root element is <{}>, not <robot>".format(root.tag), PAPER)]
    if not root.get("name"):
        out.append(_f("U-D", "error", "", "no name given for robot", PAPER))
    links = root.findall("link")
    joints = root.findall("joint")
    if not links:
        out.append(_f("U-B", "error", "", "no link elements found", PAPER))
        return out
    names = [l.get("name") for l in links]
    for n in sorted({n for n in names if names.count(n) > 1}):
        out.append(_f("U-C", "error", n, "link name is not unique", PAPER))
    jn = [j.get("name") for j in joints]
    for n in sorted({n for n in jn if jn.count(n) > 1}):
        out.append(_f("L-JOINT-DUP", "error", n, "joint name is not unique"))
    materials = {m.get("name") for m in root.findall("material") if m.get("name")}
    lset = set(names)
    children = {}
    for j in joints:
        name = j.get("name")
        p, c = j.find("parent"), j.find("child")
        pl = p.get("link") if p is not None else None
        cl = c.get("link") if c is not None else None
        if pl not in lset:
            out.append(_f("U-E", "error", name, "parent link '{}' not found".format(pl), PAPER))
        if cl not in lset:
            out.append(_f("L-CHILD", "error", name, "child link '{}' not found".format(cl)))
        if cl in children:
            out.append(_f("L-TREE", "error", name, "link '{}' has two parent joints".format(cl)))
        children[cl] = pl
        typ = j.get("type")
        lim = j.find("limit")
        if typ in ("revolute", "prismatic"):
            if lim is None or lim.get("effort") is None or lim.get("velocity") is None:
                out.append(_f("U-A", "error", name, "{} joint needs a <limit> with effort and velocity".format(typ),
                              PAPER))
            if lim is not None:
                lo, hi = float(lim.get("lower", 0)), float(lim.get("upper", 0))
                if lo >= hi:
                    out.append(_f("L-LIMIT-ORDER", "error", name, "lower {} >= upper {}".format(lo, hi)))
                if typ == "revolute" and (hi - lo) > 4 * math.pi + 1e-6:
                    out.append(_f("L-LIMIT-RANGE", "warning", name,
                                  "range {:.1f} deg is more than two turns: check it against the controller (some "
                                  "wrists turn +-400 deg; degrees written as radians give thousands)".format(
                                      math.degrees(hi - lo))))
                if lim.get("velocity") is not None and float(lim.get("velocity") or 0) <= 0:
                    # a zero speed is no limit at all: the planner and the time estimate need the maker's speed
                    out.append(_f("L-LIMIT-VEL", "error", name, "velocity limit is zero: give the maker's speed"))
                if float(lim.get("effort", 1) or 0) <= 0:
                    out.append(_f("L-LIMIT-EFFORT", "info", name, "effort limit is zero (no torque data)"))
        elif typ == "continuous" and lim is not None and (lim.get("lower") or lim.get("upper")):
            out.append(_f("L-CONT-LIMIT", "info", name, "continuous joint carries position limits (ignored)"))
        elif typ not in ("fixed", "continuous", "revolute", "prismatic", "floating", "planar"):
            out.append(_f("L-JOINT-TYPE", "error", name, "unknown joint type '{}'".format(typ)))
        ax = j.find("axis")
        if typ in ("revolute", "continuous", "prismatic") and ax is not None:
            v = [float(x) for x in ax.get("xyz", "1 0 0").split()]
            nrm = math.sqrt(sum(x * x for x in v))
            if nrm < 1e-9:
                out.append(_f("L-AXIS", "error", name, "zero joint axis"))
            elif abs(nrm - 1) > 1e-6:
                out.append(_f("L-AXIS", "warning", name, "axis length {:.6f}, not unit".format(nrm)))
        if j.find("mimic") is not None:
            out.append(_f("L-MIMIC", "info", name, "mimic joint (lithocam chains and Tesseract groups leave it out)"))
    roots = [n for n in names if n not in children]
    if "world" in lset and roots and roots[0] != "world" and "world" in children:
        out.append(_f("U-WORLD", "warning", "world", "link 'world' is not the root (it hangs below '{}'); frames "
                                                     "named world vary by source (Table XIII)".format(children["world"]),
                      PAPER))
    if len(roots) != 1:
        out.append(_f("L-TREE", "error", "", "{} root links ({}); a URDF is one tree".format(
            len(roots), ", ".join(roots[:5]))))
    # cycles
    for start in children:
        seen, cur = set(), start
        while cur in children:
            if cur in seen:
                out.append(_f("L-TREE", "error", start, "joint cycle"))
                break
            seen.add(cur)
            cur = children[cur]
    # links: collision, visual, inertia, meshes
    resolve = resolve or (lambda uri: None)
    exts = set()
    for l in links:
        name = l.get("name")
        vis, col = l.findall("visual"), l.findall("collision")
        if vis and not col:
            out.append(_f("U-NOCOLL", "warning", name, "visual geometry but no collision geometry", PAPER))
        for v in vis:
            m = v.find("material")
            if m is not None and m.find("color") is None and m.find("texture") is None and \
                    m.get("name") and m.get("name") not in materials:
                out.append(_f("U-MAT", "info", name, "material '{}' is not defined".format(m.get("name")), PAPER))
        inert = l.find("inertial")
        if vis or col:
            if inert is None:
                out.append(_f("L-INERTIA-MISSING", "info", name, "no <inertial> (kinematics only; no dynamics)"))
            else:
                mass = inert.find("mass")
                mv = float(mass.get("value", 0)) if mass is not None else 0.0
                if mv <= 0:
                    out.append(_f("L-MASS", "warning", name, "mass {} (zero or negative)".format(mv)))
                it = inert.find("inertia")
                if it is not None:
                    I = {k: float(it.get(k, 0)) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")}
                    d = (I["ixx"], I["iyy"], I["izz"])
                    if min(d) <= 0:
                        out.append(_f("L-INERTIA-ZERO", "warning", name, "zero or negative principal inertia"))
                    elif (d[0] + d[1] < d[2] - 1e-12 or d[1] + d[2] < d[0] - 1e-12 or
                          d[0] + d[2] < d[1] - 1e-12):
                        out.append(_f("L-INERTIA-TRIANGLE", "warning", name, "inertia breaks the triangle inequality"))
        for kind, els in (("visual", vis), ("collision", col)):
            for e in els:
                g = e.find("geometry")
                m = g.find("mesh") if g is not None else None
                if m is None:
                    continue
                uri = m.get("filename", "")
                ext = Path(uri).suffix
                exts.add((kind, ext.lower()))
                if ext.lower() not in MESH_EXT:
                    out.append(_f("L-MESH-FORMAT", "warning", name, "{} mesh format '{}' is not read".format(kind, ext)))
                elif ext != ext.lower():
                    out.append(_f("L-MESH-CASE", "info", name, "upper-case extension '{}' (case-sensitive file "
                                                               "systems)".format(ext)))
                if re.match(r"^([A-Za-z]:[\\/]|/)", uri):
                    out.append(_f("L-MESH-ABS", "warning", name, "absolute mesh path {}".format(uri)))
                if not check_meshes:
                    continue
                p = resolve(uri)
                if p is None:
                    out.append(_f("L-MESH-MISSING", "error", name, "{} mesh not found: {}".format(kind, uri)))
                    continue
                sc = [float(s) for s in m.get("scale", "1 1 1").split()]
                bb = mesh_bbox(p)
                if bb is None:
                    out.append(_f("L-MESH-READ", "warning", name, "cannot read {}".format(p.name)))
                    continue
                size = max((hi - lo) * abs(s) for lo, hi, s in zip(bb[0], bb[1], sc))
                if size > MAX_LINK_M:
                    out.append(_f("L-MESH-UNITS", "error", name, "{} mesh {} spans {:.0f} m: millimetres without "
                                                                 "scale=\"0.001\"?".format(kind, p.name, size)))
                elif size < 1e-3:
                    out.append(_f("L-MESH-UNITS", "warning", name, "{} mesh {} spans {:.2g} m".format(kind, p.name,
                                                                                                    size)))
    vex = {e for k, e in exts if k == "visual"}
    cex = {e for k, e in exts if k == "collision"}
    if len(vex | cex) > 1:
        out.append(_f("U-CADTYPE", "info", "", "mixed mesh file types: visual {} collision {}".format(
            sorted(vex), sorted(cex)), PAPER))
    for frame in ("base_link", "tool0"):
        if frame not in lset:
            out.append(_f("L-REP199", "info", "", "no '{}' link (REP-199 frame)".format(frame)))
    if "flange" not in lset:
        out.append(_f("U-NAMES", "info", "", "no 'flange' link (naming varies by source, Table XIII)", PAPER))
    return out


def lint_file(path, resolve=None, check_meshes: bool = True) -> List[Finding]:
    path = Path(path)
    return lint_text(path.read_text(encoding="utf-8", errors="replace"), resolve or default_resolver(path),
                     check_meshes)


def summary(findings: List[Finding]) -> Dict[str, int]:
    out = {"error": 0, "warning": 0, "info": 0}
    for f in findings:
        out[f.severity] += 1
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m lithocam.robotlib.lint", description=__doc__.split("\n")[0])
    ap.add_argument("urdf", nargs="+")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    bad = 0
    for p in a.urdf:
        fs = lint_file(p)
        bad += summary(fs)["error"] > 0
        if a.json:
            print(json.dumps({"urdf": p, "findings": [asdict(f) for f in fs]}, indent=1))
        else:
            print("{}: {}".format(p, summary(fs)))
            for f in fs:
                print("  {:8s} {:18s} {:20s} {}".format(f.severity, f.code, f.where, f.message))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
