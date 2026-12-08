# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Cell enclosure bodies, zones and the tool-direction cone (owner plan 2026-12-05, plans/PLAN_ENCLOSURE_CONE_2026-12-05.md;
design: research/reports/Robot cell enclosures and tool limits.md). No Qt.

Station.enclosure (robot base frame, mm, deg; job data, NO defaults: a missing value is "not known" and refuses the
post, never substituted):
  "bodies": solid collision bodies, each {"name", "type" (BODY_TYPES), "shape", "clearance_mm" (the gap every moving
            body keeps from it), "source" (SOURCES)} and by shape:
              box      "size_mm": [x, y, z], "origin": {"xyz": mm, "rpy": deg} (the box centre)
              plane    "point_mm": [x, y, z], "normal": [x, y, z] pointing to the side the robot works on; the body
                       fills the other side (a roof, a wall); modelled as a slab twice the arm's reach bound wide
              mesh     "mesh": file, "scale" (file units to mm), "origin"
              capsule  "a_mm", "b_mm", "radius_mm"
              fence    "footprint_mm": [[x, y], ...] (a polyline, "closed": true closes it), "height_mm",
                       "base_z_mm", "panel_thickness_mm", "doors": [segment index] (an interlocked door is closed while
                       the robot runs: a panel like the others, named as a door)
            Every body goes into the collision cell (lithocam.cellscene), so every check path has it: the sampled and
            the swept checks, links, routes, unwinds. Its clearance is a pair margin of the cell (robot.Cell).
  "zones":  keep-in and keep-out volumes, checked the way a safety controller checks them: on its tool model only
            (spheres and capsules), never on the full arm. {"name", "kind": "keep_out" | "keep_in", "shape": "box"
            ("size_mm", "origin") | "plane" ("point_mm", "normal" toward the allowed side), "active" (false: a
            switched-off zone), "source"}. A cell with zones and no fence is valid (ISO 10218-2:2025).
  "tool_model": {"spheres": [{"frame", "xyz_mm", "radius_mm"}], "capsules": [{"frame", "a_mm", "b_mm",
            "radius_mm"}], "source"}; frame "flange" (tool0), "tcp" (moves with the mounted tool) or a robot link
            (an elbow sphere). Needed when there are zones.
  "near_miss_mm": the band in which a body gap or a zone distance is a near miss (recorded, not blocking). None: no
            near-miss state (said in the messages).

Station.tool_direction:
  "default_rule": {"off": true, "reason": text}: turns the tool-upright rule off for an upward-milling cell (owner
            2026-12-05: explicitly, by name, with a written reason; the studio warns, the program header and the setup
            sheet record it). Without a reason the rule stays on (an error says so).
  "cone":   {"name", "preset" (PRESETS) or "axis": [x, y, z] (world = robot base frame, after the positioner moves the
            part), "half_angle_deg" (0 < a <= 90), "source"}; "facing_forward" needs "tip_deg" (below horizontal),
            "facing_wall" a plane body "wall". It can only narrow: every cone in force is checked. With the rule on its
            axis must be at or below horizontal ("upward_milling" only with the rule off). With the rule off a cone is
            REQUIRED: machine posts are refused until one is entered (simulation only).
  "controller": a mirrored controller cone, read-only: {"maker", "function", "axis", "half_angle_deg", "margin_deg",
            "source"}. Planning uses it narrowed by margin_deg (no default). lithocam never writes controller safety
            settings (claim C11); the header says "copied from the controller, the controller enforces".

Controller import. No public, documented file format for a UR Tool Direction limit was found: the research report
found no tool that imports UR, SafeMove, SafeOperation or DCS safety files, and the UR installation file is not a
published format. So the mirrored cone is entered by hand from the controller's screen, with its source; no importer
is offered here.

Records (one per blocking limit, Expansion.stats["limits"]["records"]): {"move_index" (record) or "sample" (segment
sample), "step", "link_role", "parameter" (along the move), "limit_kind" (collision, clearance, roof, zone, cone, rule),
"limit_source", "pair" (link and body, monitored point and zone, or "tool axis"), "measured", "limit", "margin", "unit",
"state" ("violation", "near_miss", "warning"), "certificate" (sampled, swept, joint-sum bound, SLERP bound, Cartesian
bound), "first"}. The post gate refuses on any violation.

Proofs between samples (zones). A monitored point p on a link moves at most sum_i R_i |dq_i| on a straight joint
move, R_i the sum of the joint-origin offsets from joint i to p's frame plus |p| in that frame (the distance from
joint i's axis to p cannot exceed it); on a linear move at most |dp_tcp| + |p_tcp| phi. A zone's distance function f
is 1-Lipschitz, so a piece with end values f0, f1 and path bound D stays clear when (f0 + f1 - D) / 2 >= radius; else
it is halved (upright.HALVINGS times); a piece still not proven is a violation (never assumed).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import upright as _up

BODY_TYPES = ("fence", "wall", "roof", "riser", "tool_rack", "extraction_hood", "duct", "dress_pack", "splash_wall",
              "sump", "load_station")
SHAPES = ("box", "plane", "mesh", "capsule", "fence")
SOURCES = ("measured", "drawing", "taught", "controller screen", "controller file", "EXAMPLE", "simulated")
# values that are not the cell's: EXAMPLE values, and "simulated" (taken from the studio's simulated robot, e.g. a fence
# corner set from the tool tip; audit 2026-12-06 round 2). Planned and shown; a machine post is refused until the cell's
# own (measured, drawing, taught on the cell, controller) are entered
NOT_FOR_MACHINE = ("EXAMPLE", "simulated")
# the starter cone's widest half-angle (studio.cell_setup's starter rule: a narrow tool-down cone): a cone with the
# source "starter" wider than this is not a starter (refused)
STARTER_CONE_MAX_DEG = 30.0
# the cell's own cone may also be a safe starter value (studio.cell_setup, owner 2026-12-05): "starter", accepted by
# the user; it can only narrow (every cone in force is checked) and the post header says STARTER VALUES. Bodies, zones
# and the controller cone have no starter (enter or teach)
CONE_SOURCES = SOURCES + ("starter",)
PRESETS = ("tool_down", "facing_forward", "facing_wall", "upward_milling")
PREFIX = "encl_"
ZONE_KINDS = ("keep_out", "keep_in")
FRAMES = ("flange", "tcp")


# ------------------------------------------------------------------ input
def _num(v) -> Optional[float]:
    if v is None or isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _vec(v, n=3) -> Optional[np.ndarray]:
    if not isinstance(v, (list, tuple, np.ndarray)) or len(v) != n:
        return None
    out = [_num(x) for x in v]
    return None if any(x is None for x in out) else np.array(out, float)


def _slug(s) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in str(s))


def _origin(o) -> Optional[np.ndarray]:
    """4x4 (mm) of {"xyz": mm, "rpy": deg}, None when not given or not numbers."""
    if not isinstance(o, dict):
        return None
    xyz, rpy = _vec(o.get("xyz")), _vec(o.get("rpy", [0.0, 0.0, 0.0]))
    if xyz is None or rpy is None:
        return None
    from ..endeffector import frame
    return frame({"xyz": xyz.tolist(), "rpy": rpy.tolist()})


def _basis_z(n) -> np.ndarray:
    """A rotation whose z axis is the unit n."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    e = np.eye(3)[int(np.argmin(np.abs(n)))]
    x = e - (e @ n) * n
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(n, x), n])


def _mm_to_m(T) -> np.ndarray:
    T = np.asarray(T, float).copy()
    T[:3, 3] /= 1000.0
    return T


def _reach_m(station) -> float:
    from ..endeffector import reach_bound_mm
    return (reach_bound_mm(getattr(station, "robot", "")) or 3000.0) / 1000.0


def _body(b, k: int, reach_m: float, bodies_by_name: dict):
    """(obstacles, errors, example) of one body entry."""
    errs = []
    if not isinstance(b, dict):
        return [], [("ENCLOSURE_INVALID", "enclosure body {}: not a dict".format(k + 1))], False
    name = str(b.get("name") or "").strip()
    who = "enclosure body '{}'".format(name or k + 1)
    if not name:
        errs.append(("ENCLOSURE_NOT_KNOWN", "{}: name not known (no default)".format(who)))
    typ, shape = b.get("type"), b.get("shape")
    if typ not in BODY_TYPES:
        errs.append(("ENCLOSURE_INVALID", "{}: type {!r} is not one of {}".format(who, typ, ", ".join(BODY_TYPES))))
    if shape not in SHAPES:
        errs.append(("ENCLOSURE_INVALID", "{}: shape {!r} is not one of {}".format(who, shape, ", ".join(SHAPES))))
    src = b.get("source")
    if src is None:
        errs.append(("ENCLOSURE_NOT_KNOWN", "{}: source not known (measured, drawing, taught, ...; no default)"
                     .format(who)))
    elif src not in SOURCES:
        errs.append(("ENCLOSURE_INVALID", "{}: source {!r} is not one of {}".format(who, src, ", ".join(SOURCES))))
    clr = _num(b.get("clearance_mm"))
    if b.get("clearance_mm") is None:
        errs.append(("ENCLOSURE_NOT_KNOWN", "{}: clearance_mm not known (enter it; no default)".format(who)))
    elif clr is None or clr < 0:
        errs.append(("ENCLOSURE_INVALID", "{}: clearance_mm {!r} is not a number of mm >= 0".format(
            who, b.get("clearance_mm"))))

    def need(key, check=None, what="a number"):
        v = b.get(key)
        if v is None:
            errs.append(("ENCLOSURE_NOT_KNOWN", "{}: {} not known (enter it or teach it; no default)".format(who, key)))
            return None
        out = check(v) if check is not None else _num(v)
        if out is None:
            errs.append(("ENCLOSURE_INVALID", "{}: {} {!r} is not {}".format(who, key, v, what)))
        return out
    base = dict(type=typ, label=name, clearance_mm=clr, parent="world", touches_part=False, box=None, mesh=None,
                capsule=None, source=src)
    stem = PREFIX + _slug(typ) + "_" + _slug(name)
    obs = []
    if shape == "box":
        size, T = need("size_mm", _vec, "[x, y, z] mm"), need("origin", _origin, '{"xyz": mm, "rpy": deg}')
        if size is not None and (size <= 0).any():
            errs.append(("ENCLOSURE_INVALID", "{}: size_mm must be over 0".format(who)))
        elif size is not None and T is not None:
            obs.append(dict(base, name=stem, box=tuple(size / 1000.0), T=_mm_to_m(T)))
    elif shape == "plane":
        p, n = need("point_mm", _vec, "[x, y, z] mm"), need("normal", _vec, "[x, y, z]")
        if n is not None and float(np.linalg.norm(n)) < 1e-9:
            errs.append(("ENCLOSURE_INVALID", "{}: normal is zero".format(who)))
        elif p is not None and n is not None:
            n = n / np.linalg.norm(n)
            T = np.eye(4)
            T[:3, :3] = _basis_z(n)
            T[:3, 3] = n * (float(n @ p) / 1000.0 - reach_m / 2.0)
            obs.append(dict(base, name=stem, box=(4 * reach_m, 4 * reach_m, reach_m), T=T, plane=(p / 1000.0, n)))
    elif shape == "mesh":
        path, sc = need("mesh", lambda v: str(v) if str(v).strip() else None, "a file"), need("scale")
        T = need("origin", _origin, '{"xyz": mm, "rpy": deg}')
        if sc is not None and sc <= 0:
            errs.append(("ENCLOSURE_INVALID", "{}: scale must be over 0".format(who)))
        elif path is not None and sc is not None and T is not None:
            obs.append(dict(base, name=stem, mesh=path, scale=sc / 1000.0, T=_mm_to_m(T)))
    elif shape == "capsule":
        a, c, r = need("a_mm", _vec, "[x, y, z] mm"), need("b_mm", _vec, "[x, y, z] mm"), need("radius_mm")
        if r is not None and r <= 0:
            errs.append(("ENCLOSURE_INVALID", "{}: radius_mm must be over 0".format(who)))
        elif a is not None and c is not None and r is not None:
            d = c - a
            L = float(np.linalg.norm(d))
            T = np.eye(4)
            T[:3, :3] = _basis_z(d if L > 1e-9 else [0.0, 0.0, 1.0])
            T[:3, 3] = (a + c) / 2000.0
            obs.append(dict(base, name=stem, capsule=(r / 1000.0, L / 1000.0), T=T))
    elif shape == "fence":
        fp = b.get("footprint_mm")
        pts = None
        if fp is None:
            errs.append(("ENCLOSURE_NOT_KNOWN", "{}: footprint_mm not known (enter it or teach it; no default)"
                         .format(who)))
        else:
            pts = [_vec(x, 2) for x in fp] if isinstance(fp, (list, tuple)) else [None]
            if len(pts) < 2 or any(x is None for x in pts):
                errs.append(("ENCLOSURE_INVALID", "{}: footprint_mm must be two or more [x, y] points".format(who)))
                pts = None
        h, z0, t = need("height_mm"), need("base_z_mm"), need("panel_thickness_mm")
        for key, v in (("height_mm", h), ("panel_thickness_mm", t)):
            if v is not None and v <= 0:
                errs.append(("ENCLOSURE_INVALID", "{}: {} must be over 0".format(who, key)))
        doors = {int(d) for d in (b.get("doors") or []) if _num(d) is not None}
        if pts is not None and None not in (h, z0, t) and h > 0 and t > 0:
            segs = list(zip(pts, pts[1:])) + ([(pts[-1], pts[0])] if b.get("closed") else [])
            if all(float(np.linalg.norm(p1 - p0)) < 1e-9 for p0, p1 in segs):
                # a fence of zero length: until 2026-12-07 it gave no body and no error
                errs.append(("ENCLOSURE_INVALID", "{}: footprint_mm has no panel of non-zero length".format(who)))
            for i, (p0, p1) in enumerate(segs):
                L = float(np.linalg.norm(p1 - p0))
                if L < 1e-9:
                    continue
                T = np.eye(4)
                yaw = math.atan2(*(p1 - p0)[::-1])
                T[:3, :3] = [[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0, 0, 1]]
                T[:3, 3] = [(p0[0] + p1[0]) / 2000.0, (p0[1] + p1[1]) / 2000.0, (z0 + h / 2.0) / 1000.0]
                obs.append(dict(base, name="{}_{}{}".format(stem, i, "_door" if i in doors else ""),
                                box=((L + t) / 1000.0, t / 1000.0, h / 1000.0), T=T,
                                label="{} panel {}{}".format(name, i, " (door)" if i in doors else "")))
    if errs:
        return [], errs, src in NOT_FOR_MACHINE
    return obs, [], src in NOT_FOR_MACHINE


def _zone(z, k: int):
    """(zone dict or None, errors, example)."""
    if not isinstance(z, dict):
        return None, [("ZONE_INVALID", "zone {}: not a dict".format(k + 1))], False
    name = str(z.get("name") or "").strip() or str(k + 1)
    who = "zone '{}'".format(name)
    errs = []
    kind, shape, src = z.get("kind"), z.get("shape"), z.get("source")
    if kind not in ZONE_KINDS:
        errs.append(("ZONE_INVALID", "{}: kind {!r} is not keep_out or keep_in".format(who, kind)))
    if src is None:
        errs.append(("ENCLOSURE_NOT_KNOWN", "{}: source not known (no default)".format(who)))
    elif src not in SOURCES:
        errs.append(("ZONE_INVALID", "{}: source {!r} is not one of {}".format(who, src, ", ".join(SOURCES))))
    out = {"name": name, "kind": kind, "shape": shape, "source": src, "active": z.get("active", True) is not False}
    if shape == "box":
        size, T = _vec(z.get("size_mm")), _origin(z.get("origin"))
        if size is None or T is None or (size <= 0).any():
            errs.append(("ENCLOSURE_NOT_KNOWN" if z.get("size_mm") is None or z.get("origin") is None
                         else "ZONE_INVALID", "{}: size_mm and origin not known or not valid (no default)".format(who)))
        else:
            out.update(T=_mm_to_m(T), half=size / 2000.0)
    elif shape == "plane":
        p, n = _vec(z.get("point_mm")), _vec(z.get("normal"))
        if p is None or n is None or float(np.linalg.norm(n)) < 1e-9:
            errs.append(("ENCLOSURE_NOT_KNOWN", "{}: point_mm and normal not known or not valid (no default)"
                         .format(who)))
        else:
            out.update(p=p / 1000.0, n=n / np.linalg.norm(n))
    else:
        errs.append(("ZONE_INVALID", "{}: shape {!r} is not box or plane".format(who, shape)))
    return (None if errs else out), errs, src in NOT_FOR_MACHINE


def _tool_model(tm):
    """(primitives [{"frame", "a", "b", "r", "label"}] in m, errors, example)."""
    if not isinstance(tm, dict):
        return None, [("ZONE_TOOL_MODEL_NOT_KNOWN", "zones need the controller's tool model (enclosure.tool_model: "
                                                    "spheres and capsules); not known, no default")], False
    errs, prims = [], []
    src = tm.get("source")
    if src is None:
        errs.append(("ENCLOSURE_NOT_KNOWN", "tool_model: source not known (no default)"))
    elif src not in SOURCES:
        errs.append(("ZONE_INVALID", "tool_model: source {!r} is not one of {}".format(src, ", ".join(SOURCES))))
    def _items(key):
        v = tm.get(key)
        if v is None:
            return []
        if not isinstance(v, (list, tuple)):
            errs.append(("ZONE_INVALID", "tool_model {}: a list".format(key)))
            return []
        return [x if isinstance(x, dict) else {} for x in v]       # a non-dict entry: every field not known
    for k, s in enumerate(_items("spheres")):
        c, r = _vec((s or {}).get("xyz_mm")), _num((s or {}).get("radius_mm"))
        if c is None or r is None or r <= 0 or not (s or {}).get("frame"):
            errs.append(("ENCLOSURE_NOT_KNOWN", "tool_model sphere {}: frame, xyz_mm and radius_mm > 0 needed (no "
                                                "default)".format(k + 1)))
            continue
        prims.append({"frame": str(s["frame"]), "a": c / 1000.0, "b": c / 1000.0, "r": r / 1000.0,
                      "label": str(s.get("name") or "sphere {}".format(k + 1))})
    for k, s in enumerate(_items("capsules")):
        a, b, r = _vec((s or {}).get("a_mm")), _vec((s or {}).get("b_mm")), _num((s or {}).get("radius_mm"))
        if a is None or b is None or r is None or r <= 0 or not (s or {}).get("frame"):
            errs.append(("ENCLOSURE_NOT_KNOWN", "tool_model capsule {}: frame, a_mm, b_mm and radius_mm > 0 needed "
                                                "(no default)".format(k + 1)))
            continue
        prims.append({"frame": str(s["frame"]), "a": a / 1000.0, "b": b / 1000.0, "r": r / 1000.0,
                      "label": str(s.get("name") or "capsule {}".format(k + 1))})
    if not prims and not errs:
        errs.append(("ZONE_TOOL_MODEL_NOT_KNOWN", "tool_model has no sphere or capsule (no default)"))
    return prims, errs, src in NOT_FOR_MACHINE


def settings(station) -> dict:
    """The enclosure in use: {"obstacles" (cellscene form, with clearance_mm), "zones", "prims", "near_miss_mm",
    "errors": [(code, text)], "example": [what], "present": bool}."""
    e = getattr(station, "enclosure", None)
    out = {"obstacles": [], "zones": [], "prims": [], "near_miss_mm": None, "errors": [], "example": [],
           "present": bool(e)}
    if not e:
        return out
    if not isinstance(e, dict):
        out["errors"].append(("ENCLOSURE_INVALID", "enclosure: a dict with bodies, zones, tool_model"))
        return out
    unknown = [k for k in e if k not in ("bodies", "zones", "tool_model", "near_miss_mm", "note")]
    if unknown:
        out["errors"].append(("ENCLOSURE_INVALID", "enclosure: unknown key(s) {}".format(", ".join(sorted(unknown)))))
    reach = _reach_m(station)
    names = set()

    def _list(key):
        v = e.get(key)
        if v is None:
            return []
        if not isinstance(v, (list, tuple)):
            out["errors"].append(("ENCLOSURE_INVALID", "enclosure {}: a list".format(key)))
            return []
        return list(v)
    # the station's body-class clearances (Station.body_clearance): the enclosure bodies are pedestal-class obstacles
    # for them (cell_limits.obstacle_class), as in the cell's pair margins
    from . import cell_limits
    try:
        out["class_clearance"] = cell_limits.clearance_settings(getattr(station, "body_clearance", None))[0]
    except ValueError as err:
        out["errors"].append(("ENCLOSURE_INVALID", "body_clearance: {}".format(err)))
        out["class_clearance"] = {}
    for k, b in enumerate(_list("bodies")):
        obs, errs, ex = _body(b, k, reach, {})
        out["errors"] += errs
        for o in obs:
            if o["name"] in names:
                out["errors"].append(("ENCLOSURE_INVALID", "enclosure body '{}': the name is used twice".format(
                    o["label"])))
            names.add(o["name"])
        out["obstacles"] += obs
        if ex:
            out["example"].append("body '{}'{}".format(b.get("name"), " (simulated, not measured)" if
                                                          b.get("source") == "simulated" else ""))
    for k, z in enumerate(_list("zones")):
        zz, errs, ex = _zone(z, k)
        out["errors"] += errs
        if zz is not None and zz["active"]:
            out["zones"].append(zz)
        if ex:
            out["example"].append("zone '{}'".format(z.get("name")))
    if out["zones"]:
        prims, errs, ex = _tool_model(e.get("tool_model"))
        out["errors"] += errs
        out["prims"] = prims or []
        if ex:
            out["example"].append("tool model")
    nm = e.get("near_miss_mm")
    if nm is not None:
        v = _num(nm)
        if v is None or v < 0:
            out["errors"].append(("ENCLOSURE_INVALID", "enclosure near_miss_mm {!r} is not a number of mm >= 0"
                                  .format(nm)))
        else:
            out["near_miss_mm"] = v
    return out


# ------------------------------------------------------------------ the cone
def preset_axis(cone: dict, bodies: Optional[list] = None) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """(unit axis in the world frame, error text) of a cone entry: its preset or its axis."""
    p = cone.get("preset")
    if p is None:
        a = _vec(cone.get("axis"))
        if a is None or float(np.linalg.norm(a)) < 1e-9:
            return None, "axis not known: a preset ({}) or an axis [x, y, z]".format(", ".join(PRESETS))
        return a / np.linalg.norm(a), None
    if p not in PRESETS:
        return None, "preset {!r} is not one of {}".format(p, ", ".join(PRESETS))
    if p == "tool_down":
        return np.array([0.0, 0.0, -1.0]), None
    if p == "upward_milling":
        return np.array([0.0, 0.0, 1.0]), None
    if p == "facing_forward":
        t = _num(cone.get("tip_deg"))
        if t is None or not 0.0 <= t <= 90.0:
            return None, "the preset facing_forward needs tip_deg (0 to 90 deg below horizontal; no default)"
        t = math.radians(t)
        return np.array([math.cos(t), 0.0, -math.sin(t)]), None
    wall = next((o for o in (bodies or []) if o.get("label") == cone.get("wall") and o.get("plane") is not None), None)
    if wall is None:
        return None, "the preset facing_wall needs 'wall': the name of a plane body of the enclosure"
    return -np.asarray(wall["plane"][1], float), None


def axis_from_pose(T) -> np.ndarray:
    """'Use current tool direction as the axis' (UR's Copy TCP): the tool axis (TCP z) of a pose."""
    z = np.asarray(T, float)[:3, 2]
    return z / np.linalg.norm(z)


def half_angle_from_pose(T, axis) -> float:
    """'Set limit from this pose': the angle (deg) between the pose's tool axis and the cone axis."""
    return float(math.degrees(math.acos(max(-1.0, min(1.0, float(axis_from_pose(T) @ np.asarray(axis, float)))))))


def orientation_limits(station) -> dict:
    """{"cones": the upright.Cone tuple in force, "rule_on", "rule_off_reason", "cone_required" (the rule is off and
    no cone is entered), "errors": [(code, text)], "example": [what], "lines": [header text]}. Never raises: a bad
    entry is an error here and the rule stays on."""
    td = getattr(station, "tool_direction", None) or {}
    out = {"cones": (_up.RULE,), "rule_on": True, "rule_off_reason": None, "cone_required": False, "errors": [],
           "example": [], "lines": []}
    if not td:
        return out
    if not isinstance(td, dict):
        out["errors"].append(("TOOL_DIRECTION_INVALID", "tool_direction: a dict with default_rule, cone, controller"))
        return out
    unknown = [k for k in td if k not in ("default_rule", "cone", "controller", "note")]
    if unknown:
        out["errors"].append(("TOOL_DIRECTION_INVALID", "tool_direction: unknown key(s) {}".format(
            ", ".join(sorted(unknown)))))
    dr = td.get("default_rule")
    if dr is not None and not isinstance(dr, dict):
        out["errors"].append(("TOOL_DIRECTION_INVALID", "tool_direction.default_rule: a dict {off, reason}; the rule "
                              "stays on"))
        dr = None
    if dr is not None:
        off = dr.get("off") if isinstance(dr, dict) else None
        if off is True:
            # a written reason: text, not blank (until 2026-12-07 str() of True or 123 passed as a reason)
            rv = dr.get("reason")
            reason = rv.strip() if isinstance(rv, str) else ""
            if reason:
                out["rule_on"], out["rule_off_reason"] = False, reason
            else:
                out["errors"].append(("TOOL_DIRECTION_INVALID", "the tool-upright rule is turned off without a "
                                      "written reason (tool_direction.default_rule.reason): it stays on"))
        elif off not in (None, False):
            out["errors"].append(("TOOL_DIRECTION_INVALID", "tool_direction.default_rule.off must be true or false"))
    cones = [_up.RULE] if out["rule_on"] else []
    cell_cone = False          # the cell's own cone (the planned limit); a mirrored controller cone only narrows it
    bodies = settings(station)["obstacles"]
    c = td.get("cone")
    if c is not None and not isinstance(c, dict):
        out["errors"].append(("TOOL_DIRECTION_INVALID", "tool_direction.cone: a dict with preset or axis, "
                              "half_angle_deg and source"))
        c = None
    if c is not None:
        name = str((c or {}).get("name") or (c or {}).get("preset") or "cell cone").strip()
        ax, why = preset_axis(c or {}, bodies)
        half = _num((c or {}).get("half_angle_deg"))
        src = (c or {}).get("source")
        bad = []
        if why:
            bad.append(why)
        if (c or {}).get("half_angle_deg") is None:
            bad.append("half_angle_deg not known (no default)")
        elif half is None or not 0.0 < half <= 90.0:
            bad.append("half_angle_deg {!r} must be over 0 and at most 90".format((c or {}).get("half_angle_deg")))
        if src is None:
            bad.append("source not known (no default)")
        elif src not in CONE_SOURCES:
            bad.append("source {!r} is not one of {}".format(src, ", ".join(CONE_SOURCES)))
        elif src == "starter" and half is not None and half > STARTER_CONE_MAX_DEG:
            bad.append("a starter cone is at most {:g} deg (the starter rule); {:g} deg is entered with its own source "
                       "(measured, drawing, controller)".format(STARTER_CONE_MAX_DEG, half))
        if bad:
            out["errors"].append(("TOOL_DIRECTION_NOT_KNOWN", "tool-direction cone '{}': {}".format(
                name, "; ".join(bad))))
        else:
            if out["rule_on"] and float(ax @ np.array([0.0, 0.0, -1.0])) < -1e-9:
                out["errors"].append(("TOOL_DIRECTION_INVALID", "tool-direction cone '{}': its axis points above "
                                      "horizontal; an upward cone is only allowed with the tool-upright rule turned "
                                      "off (tool_direction.default_rule)".format(name)))
            cones.append(_up.Cone(tuple(float(x) for x in ax), float(half), "cone '{}'".format(name), "cell cone"))
            cell_cone = True
            out["lines"].append("tool-direction cone '{}': axis {} (world), half-angle {:g} deg ({})".format(
                name, _up.axis_words(ax), half, src))
            if src in NOT_FOR_MACHINE:
                out["example"].append("cone '{}'".format(name))
    m = td.get("controller")
    if m is not None and not isinstance(m, dict):
        out["errors"].append(("TOOL_DIRECTION_INVALID", "tool_direction.controller: a dict with maker, function, "
                              "axis, half_angle_deg, margin_deg and source"))
        m = None
    if m is not None:
        m = m or {}
        lab = "{} {}".format(m.get("maker") or "controller", m.get("function") or "tool cone").strip()
        ax = _vec(m.get("axis"))
        half, mg = _num(m.get("half_angle_deg")), _num(m.get("margin_deg"))
        bad = []
        if ax is None or float(np.linalg.norm(ax)) < 1e-9:
            bad.append("axis not known")
        if half is None or not 0.0 < half <= 180.0:
            bad.append("half_angle_deg not known or not valid")
        if m.get("margin_deg") is None:
            bad.append("margin_deg not known (the controller's deviation tolerance and stopping overshoot; no "
                       "default)")
        elif mg is None or mg < 0:
            bad.append("margin_deg must be a number >= 0")
        msrc = m.get("source")
        if msrc is None or msrc == "":
            bad.append("source not known")
        elif msrc not in SOURCES:
            # until 2026-12-07 any text passed ("example" or a made-up word), and only "EXAMPLE" refused a machine post
            bad.append("source {!r} is not one of {}".format(msrc, ", ".join(SOURCES)))
        if not bad and half - mg <= 0:
            bad.append("the margin leaves no cone")
        if bad:
            out["errors"].append(("TOOL_DIRECTION_NOT_KNOWN", "mirrored controller cone '{}': {}; it is not used "
                                  "and nothing is posted".format(lab, "; ".join(bad))))
        else:
            ax = ax / np.linalg.norm(ax)
            plan = float(min(90.0, half - mg)) if out["rule_on"] else float(half - mg)
            cones.append(_up.Cone(tuple(float(x) for x in ax), plan,
                                  "controller cone '{}' minus {:g} deg margin".format(lab, mg), "mirrored controller"))
            # the angle planning holds (the rule on clamps a wider cone to 90 deg; until 2026-12-07 the text said
            # half - margin)
            out["lines"].append("controller cone '{}': axis {}, {:g} deg, planned at {:g} deg ({:g} deg margin{}); "
                                "copied from the controller, the controller enforces ({})".format(
                                    lab, _up.axis_words(ax), half, plan, mg,
                                    ", held to 90 deg by the tool-upright rule" if plan < half - mg else "", msrc))
            if m.get("source") in NOT_FOR_MACHINE:
                out["example"].append("controller cone")
    if not out["rule_on"]:
        out["lines"].insert(0, "TOOL-UPRIGHT RULE OFF for this cell (owner: {}); the cell's cones are the only "
                               "orientation limit".format(out["rule_off_reason"]))
        # owner 2026-12-05: with the rule off the cell's cone is required. A mirrored controller cone alone does not
        # stand for it (until 2026-12-07 half 175, margin 5 planned at 170 deg and lifted the requirement): it is
        # the controller's monitoring limit, the cell cone is the planned one; the controller cone only narrows it
        if not cell_cone:
            out["cone_required"] = True
    if cones:
        # the cones must hold a direction in common (upright.common_direction): else nothing can be planned and the
        # routes' home direction would lie outside one of them
        _d, why = _up.common_direction(tuple(cones))
        if _d is None:
            out["errors"].append(("TOOL_DIRECTION_INVALID", why))
    out["cones"] = tuple(cones)
    return out


# ------------------------------------------------------------------ zones on the controller's tool model
def zone_value(zone: dict, P) -> np.ndarray:
    """f (m) at world points P (n, 3): 1-Lipschitz; a sphere of radius r is clear of the zone when f >= r. plane: the
    distance on the allowed side; keep_in box: the least distance to a face, inside; keep_out box: the signed distance
    from the box."""
    P = np.asarray(P, float).reshape(-1, 3)
    if zone["shape"] == "plane":
        return (P - zone["p"]) @ zone["n"]
    T = zone["T"]
    x = np.abs((P - T[:3, 3]) @ T[:3, :3])
    d = x - zone["half"]
    if zone["kind"] == "keep_in":
        return np.min(-d, axis=1)
    return np.linalg.norm(np.maximum(d, 0.0), axis=1) + np.minimum(np.max(d, axis=1), 0.0)


def segment_value(zone: dict, A, B) -> np.ndarray:
    """The least zone_value over the segments A -> B (n, 3) each: the ends for a plane and a keep-in box (linear and
    concave along a segment); a keep-out box's signed distance is convex along it (a golden-section search)."""
    A, B = np.asarray(A, float).reshape(-1, 3), np.asarray(B, float).reshape(-1, 3)
    fa, fb = zone_value(zone, A), zone_value(zone, B)
    out = np.minimum(fa, fb)
    if zone["shape"] == "plane" or zone["kind"] == "keep_in":
        return out
    seg = np.linalg.norm(B - A, axis=1) > 1e-12
    if not seg.any():
        return out
    a, b = np.zeros(len(A)), np.ones(len(A))
    g = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(48):
        c, d = b - g * (b - a), a + g * (b - a)
        fc = zone_value(zone, A + (B - A) * c[:, None])
        fd = zone_value(zone, A + (B - A) * d[:, None])
        left = fc < fd
        b = np.where(left, d, b)
        a = np.where(left, a, c)
    m = (a + b) / 2.0
    return np.where(seg, np.minimum(out, zone_value(zone, A + (B - A) * m[:, None])), out)


def _path_to(robot, link: str) -> List:
    by_child = {j.child: j for j in robot.joints}
    out, cur = [], link
    while cur in by_child:
        j = by_child[cur]
        out.append(j)
        cur = j.parent
    return out[::-1]


def displacement_factors(robot, link: str, point_norm_m: float) -> np.ndarray:
    """R_i (m per rad; 1 for a prismatic joint) of a point on `link` at point_norm_m from the link's origin: a bound of
    the point's distance from joint i's axis (module text). 0 for a joint that does not carry the link."""
    idx = {j.name: i for i, j in enumerate(robot.active)}
    path = _path_to(robot, link)
    R = np.zeros(robot.dof)
    for p, j in enumerate(path):
        if j.name not in idx:
            continue
        if j.kind == "prismatic":
            R[idx[j.name]] = 1.0
            continue
        tot = point_norm_m
        for jj in path[p + 1:]:
            tot += float(np.linalg.norm(np.asarray(jj.origin, float)[:3, 3]))
            if jj.kind == "prismatic":
                tot += max(abs(float(jj.lower)), abs(float(jj.upper)))
        R[idx[j.name]] = tot
    return R


def _frames(robot, prim, Q, tcp) -> np.ndarray:
    """(n, 4, 4) world frames of a primitive's frame at joint rows Q under the TCP `tcp`."""
    Q = np.asarray(Q, float).reshape(-1, robot.dof)
    fr = prim["frame"]
    if fr in FRAMES:
        keep = np.asarray(robot.tcp_offset, float).copy()
        try:
            robot.tcp_offset = np.asarray(tcp, float)
            T = robot.tcp_many(Q)
        finally:
            robot.tcp_offset = keep
        return T if fr == "tcp" else T @ np.linalg.inv(np.asarray(tcp, float))
    return np.array([robot.link_transforms(q)[fr] for q in Q]).reshape(-1, 4, 4)


def _ends(F, prim):
    A = F[:, :3, :3] @ prim["a"] + F[:, :3, 3]
    B = F[:, :3, :3] @ prim["b"] + F[:, :3, 3]
    return A, B


def _prove(g, g0: float, g1: float, D: float) -> Tuple[bool, bool, float, Optional[float]]:
    """(violated, proven, least value seen, parameter of the first value below 0) of g on [0, 1] with path bound D
    (the bisection of the module text)."""
    worst = min(g0, g1)
    if g0 < 0.0 or g1 < 0.0:
        return True, False, worst, 0.0 if g0 < 0.0 else 1.0
    pieces = [(0.0, 1.0, g0, g1)]
    for depth in range(_up.HALVINGS + 1):
        nxt = []
        for a, b, ga, gb in pieces:
            if (ga + gb - D * (b - a)) / 2.0 >= 0.0:
                continue
            if depth == _up.HALVINGS:
                return True, False, worst, None
            m = (a + b) / 2.0
            gm = float(g(m))
            worst = min(worst, gm)
            if gm < 0.0:
                return True, False, worst, m
            nxt += [(a, m, ga, gm), (m, b, gm, gb)]
        pieces = nxt
        if not pieces:
            break
    return False, True, worst, None


def _motions(records):
    """[(record index, kind "joint" | "linear" | "both", qa, qb, Pa or None, Pb or None, tcp)] of the posted motions
    (the first motion has no qa: its end is checked alone)."""
    out, prev, tcp = [], None, np.eye(4)
    for k, r in enumerate(records):
        if r.kind == "tool":
            tcp = np.asarray(r.data.get("tcp", np.eye(4)), float)
        elif r.kind in ("movej", "movel"):
            q = np.asarray(r.data["q"], float)
            pose = r.data.get("pose") if r.kind == "movel" else None
            kind = "joint" if r.kind == "movej" else ("linear" if pose is not None else "both")
            out.append((k, kind, prev, q, None, None if pose is None else np.asarray(pose, float).reshape(4, 4),
                        tcp))
            prev = q
        elif r.kind in ("movec", "movep"):
            # a motion whose path is not modelled here (a circle, a blended move): not proven (until 2026-12-07 it was
            # left out, so a movec through a keep-out zone gave no record)
            q = r.data.get("q")
            q = None if q is None else np.asarray(q, float)
            out.append((k, "unmodelled", prev, q, None, None, tcp))
            prev = q if q is not None else prev
    return out


def _role(records, k) -> str:
    r = records[k]
    if r.kind == "movel" and r.data.get("cut"):
        return "cut"
    if r.kind in ("movec", "movep"):
        return r.kind
    mv = [j for j, x in enumerate(records) if x.kind in ("movej", "movel", "movec", "movep")]
    i = mv.index(k)
    nxt = records[mv[i + 1]] if i + 1 < len(mv) else None
    prv = records[mv[i - 1]] if i > 0 else None
    if r.kind == "movel" and nxt is not None and nxt.kind == "movel" and nxt.data.get("cut"):
        return "linear approach"
    if r.kind == "movel" and prv is not None and prv.kind == "movel" and prv.data.get("cut"):
        return "linear retract"
    return "transit" if r.kind == "movej" else "transit (linear)"


_MEMO = dict        # check_zones's per-input memos (a test swaps in one that never hits: values computed afresh)


class _ZoneFrames:
    """check_zones's frames, kept per exact (frame, joints, TCP): _frames(robot, prim, q, tcp)[0] with _frames's own
    expressions, one tcp_many for both TCP frames and one link_transforms for every link frame of a pose."""

    def __init__(self, robot):
        self.robot = robot
        self.f, self.t, self.l = _MEMO(), _MEMO(), _MEMO()

    def __call__(self, prim_, q, tcp_):
        q = np.asarray(q, float)
        fr = prim_["frame"]
        key = (fr, q.tobytes(), np.asarray(tcp_, float).tobytes())
        F = self.f.get(key)
        if F is None:
            if fr in FRAMES:
                T = self.t.get(key[1:])
                if T is None:
                    T = self.t[key[1:]] = _frames(self.robot, {"frame": "tcp"}, q, tcp_)
                F = T[0] if fr == "tcp" else (T @ np.linalg.inv(np.asarray(tcp_, float)))[0]
            else:
                lt_ = self.l.get(key[1])
                if lt_ is None:
                    lt_ = self.l[key[1]] = self.robot.link_transforms(q)
                F = np.array([lt_[fr]]).reshape(-1, 4, 4)[0]
            self.f[key] = F
        return F


def check_zones(robot, records, st: dict) -> List[dict]:
    """Records (module text) of every zone a posted motion's monitored point enters (violation) or comes within the
    near-miss band of (near_miss), proven between the samples. A movel without a pose is checked both ways (a joint
    line and a straight line), as the upright rule does."""
    zones, prims = st["zones"], st["prims"]
    if not zones or not prims:
        return []
    band = st.get("near_miss_mm")
    mv = _motions(records)
    out = []
    from .program import interp_pose
    links = {j.child for j in robot.joints}
    # Kept per exact input (2026-12-07, handoffs/enclosure_speed.md): a frame per (frame, joints, TCP), a zone value
    # per (zone, primitive, frame), a linear move's IK samples per (ends, start joints, TCP), the displacement factors
    # per (link, reach). Each is a pure function of those inputs, so the values (and every record) are the ones
    # computed afresh; a motion's start is the previous motion's end, and every zone and primitive shares the frames.
    vmemo, ikmemo, rmemo = _MEMO(), _MEMO(), _MEMO()
    frame = _ZoneFrames(robot)

    def factors(link_, nrm):
        key = (link_, float(nrm))
        R_ = rmemo.get(key)
        if R_ is None:
            R_ = rmemo[key] = displacement_factors(robot, link_, nrm)
        return R_
    for pi, prim in enumerate(prims):
        if prim["frame"] not in FRAMES and prim["frame"] not in links:
            out.append({"move_index": None, "step": None, "link_role": "", "parameter": None, "limit_kind": "zone",
                        "limit_source": "tool model", "pair": [prim["label"], prim["frame"]], "measured": None,
                        "limit": None, "margin": None, "unit": "mm", "state": "violation", "proven": False,
                        "certificate": "not checked: the frame '{}' is not a link of the robot".format(prim["frame"])})
            continue
        link = robot.tcp_link if prim["frame"] in FRAMES else prim["frame"]
        for zi, zone in enumerate(zones):
            def pt(F, zone=zone, prim=prim, zi=zi, pi=pi):
                key = (zi, pi, np.asarray(F, float).tobytes())
                v_ = vmemo.get(key)
                if v_ is None:
                    A, B = _ends(F[None], prim)
                    v_ = vmemo[key] = float(segment_value(zone, A, B)[0]) - prim["r"]
                return v_
            for k, kind, qa, qb, _, Pb, tcp in mv:
                if kind == "unmodelled":
                    out.append({"move_index": int(k), "step": None, "link_role": _role(records, k), "parameter": None,
                                "limit_kind": "zone", "limit_source": "zone '{}' ({}, {})".format(
                                    zone["name"], zone["kind"], zone["source"]), "pair": [prim["label"], zone["name"]],
                                "measured": None, "limit": 0.0, "margin": None, "unit": "mm", "state": "violation",
                                "certificate": "{} path not modelled, not proven".format(records[k].kind),
                                "proven": False})
                    continue
                gb = pt(frame(prim, qb, tcp))
                if qa is None:
                    res = [(gb < 0.0, gb >= 0.0, gb, 1.0 if gb < 0.0 else None, "sampled (the first motion's end)")]
                else:
                    ga = pt(frame(prim, qa, tcp))
                    res = []
                    # the ends of the primitive in its link frame (tool0 for flange and tcp points)
                    if prim["frame"] == "tcp":
                        ends_l = [(tcp @ np.append(prim["a"], 1.0))[:3], (tcp @ np.append(prim["b"], 1.0))[:3]]
                    else:
                        ends_l = [prim["a"], prim["b"]]
                    if kind in ("joint", "both"):
                        R = factors(link, max(float(np.linalg.norm(e_)) for e_ in ends_l))
                        v, p, w, t = _prove(lambda s: pt(frame(prim, qa + (qb - qa) * s, tcp)), ga, gb,
                                            float(np.abs(qb - qa) @ R))
                        res.append((v, p, w, t, "joint-sum bound ({} halvings)".format(_up.HALVINGS)))
                    if kind in ("linear", "both"):
                        Pa = frame({"frame": "tcp"}, qa, tcp)
                        Pb_ = Pb if Pb is not None else frame({"frame": "tcp"}, qb, tcp)
                        if prim["frame"] in FRAMES:
                            off = np.linalg.inv(tcp) if prim["frame"] == "flange" else np.eye(4)
                            # the ends in the TCP frame: the turn about the TCP moves them by |c| phi at most
                            ct = [(off @ np.append(e_, 1.0))[:3] for e_ in (prim["a"], prim["b"])]
                            _, phi = _up._rot_axis_angle(Pb_[:3, :3] @ Pa[:3, :3].T)
                            D = float(np.linalg.norm(Pb_[:3, 3] - Pa[:3, 3])) + \
                                max(float(np.linalg.norm(c_)) for c_ in ct) * phi
                            v, p, w, t = _prove(lambda s: pt(interp_pose(Pa, Pb_, s) @ off), ga, pt(Pb_ @ off), D)
                            res.append((v, p, w, t, "Cartesian bound ({} halvings)".format(_up.HALVINGS)))
                        else:
                            res.append(_linear_link_point(robot, prim, Pa, Pb_, qa, tcp, pt, frame, ikmemo, factors))
                v = any(r_[0] for r_ in res)
                p = all(r_[1] for r_ in res)
                w = min(r_[2] for r_ in res)
                hit = next((r_ for r_ in res if r_[0]), res[0])
                state = "violation" if v else ("near_miss" if band is not None and w * 1000.0 < band else None)
                if state is None:
                    continue
                out.append({"move_index": int(k), "step": None, "link_role": _role(records, k),
                            "parameter": None if hit[3] is None else round(float(hit[3]), 6),
                            "limit_kind": "zone", "limit_source": "zone '{}' ({}, {})".format(
                                zone["name"], zone["kind"], zone["source"]),
                            "pair": [prim["label"], zone["name"]],
                            "measured": None if not math.isfinite(w) else round(w * 1000.0, 3), "limit": 0.0,
                            "margin": None if not math.isfinite(w) else round(w * 1000.0, 3), "unit": "mm",
                            "state": state, "certificate": hit[4] + ("" if p or v else ", not proven"),
                            "proven": bool(p)})
    return out


def _linear_link_point(robot, prim, Pa, Pb, qa, tcp, pt, frame=None, ikmemo=None, factors=None):
    """A point on a robot link during a linear move: the joints along the move (closed-form IK every
    upright.ROUTE_STEP_MM / ROUTE_STEP_DEG), then the joint-sum bound between them. No continuous solution: a
    violation (not proven). `frame`, `ikmemo`, `factors`: check_zones's per-input memos (None: computed here)."""
    from .analytic_ik import solve_path
    if frame is None:
        def frame(prim_, q, tcp_):
            return _frames(robot, prim_, q, tcp_)[0]
    if factors is None:
        def factors(link_, nrm_):
            return displacement_factors(robot, link_, nrm_)
    key = tuple(np.asarray(x, float).tobytes() for x in (Pa, Pb, qa, tcp))
    got = None if ikmemo is None else ikmemo.get(key)
    if got is None:
        keep = np.asarray(robot.tcp_offset, float).copy()
        try:
            robot.tcp_offset = np.asarray(tcp, float)
            poses = _up._leg(Pa, Pb)
            Q, ok = solve_path(robot, poses, qa)
        finally:
            robot.tcp_offset = keep
        got = (np.vstack([qa[None], np.asarray(Q, float).reshape(-1, robot.dof)]), list(ok))
        if ikmemo is not None:
            ikmemo[key] = got
    Q, ok = got
    if not all(ok) or float(np.max(np.abs(np.diff(Q, axis=0)))) > math.radians(_up.ROUTE_JUMP_DEG):
        return True, False, float("inf"), None, "IK samples (no continuous solution), not proven"
    nrm = float(np.linalg.norm((prim["a"] + prim["b"]) / 2.0)) + float(np.linalg.norm(prim["a"] - prim["b"])) / 2.0
    R = factors(prim["frame"], nrm)
    worst = float("inf")
    for i in range(1, len(Q)):
        qa_, qb_ = Q[i - 1], Q[i]
        ga = pt(frame(prim, qa_, tcp))
        gb = pt(frame(prim, qb_, tcp))
        v, p, w, t = _prove(lambda s: pt(frame(prim, qa_ + (qb_ - qa_) * s, tcp)), ga, gb,
                            float(np.abs(qb_ - qa_) @ R))
        worst = min(worst, w)
        if v:
            return True, False, worst, (i - 1 + (t if t is not None else 0.5)) / (len(Q) - 1), \
                "IK samples and joint-sum bound"
    return False, True, worst, None, "IK samples and joint-sum bound"


# ------------------------------------------------------------------ solid bodies: the per-sample report
SWEPT_STEP_DEG = 2.0       # a swept piece turns the joints and the table by at most this much, summed (program's)
DEV_FACTOR = 0.5           # the cast's allowance: DEV_FACTOR * S^2 * rho (gpu.swept's, see BodyCheck)
# The broad phase of BodyCheck.path (2026-12-07, handoffs/enclosure_speed.md). Samples whose whole neighbourhood is
# proven far from every body are not given to Tesseract; the argument is in BodyCheck._clear_until.
def is_body_hit(d_mm: float, clearance_mm: float) -> bool:
    """The cell's touch rule for an enclosure body (robot.TOUCH_TOL_MM, closed set): a Bullet distance d_mm at or
    under clearance_mm + TOUCH_TOL_MM is a hit; with clearance 0, touching is a hit."""
    from ..robot import TOUCH_TOL_MM
    return float(d_mm) <= float(clearance_mm) + TOUCH_TOL_MM


BROAD_SLACK_MM = 5.0      # kept beyond the largest margin (Tesseract's distances: 1 mm, collfield.CERT_TOL_MM)
BROAD_BALL_M = 0.02        # a link capsule is cut into balls over pieces of at most this length (m)
BROAD_WINDOW = 512         # samples looked ahead from one reference pose
BROAD_BACKOFF_FAILS = 16   # after this many reference poses in a row with a body near ...
BROAD_BACKOFF_SAMPLES = 64  # ... the next samples go to Tesseract without trying (an attempt costs a little numpy)
BROAD_COUNTS = {"skipped": 0, "checked": 0, "references": 0, "off": 0}   # work counters (tests, timing runs)


def _cover_balls(geom, O) -> Optional[list]:
    """Balls [(centre (3,), radius)] in the link frame (m) whose union contains the collision element and, for every
    convex piece Bullet uses for it (a mesh's hull included), that piece: each capsule of collfield.element_capsules
    (convex, holding the element, or a ball cover of a cylinder) is cut along its axis into pieces of at most
    BROAD_BALL_M, each held by the ball at its middle of radius r + piece / 2. A mesh with a scale other than 1 is
    covered both scaled and not (whichever Tesseract applied). None: an unsupported element."""
    from ..collfield import _GEO_MESHES, _vertices, bounding_capsule, element_capsules
    caps = None
    if int(geom.getType()) in _GEO_MESHES:
        V = _vertices(geom)
        if not len(V):
            return None
        sc = np.ones(3)
        if hasattr(geom, "getScale"):
            try:
                sc = np.asarray(geom.getScale(), float).ravel()[:3]
            except Exception:  # noqa: BLE001 - no scale: the vertices as they are
                sc = np.ones(3)
        V = np.vstack([V, V * sc]) @ O[:3, :3].T + O[:3, 3]
        caps = [bounding_capsule(V)]
    else:
        caps = element_capsules(geom, O)
    if caps is None:
        return None
    out = []
    for a, b, r in caps:
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = float(np.linalg.norm(b - a))
        k = max(1, int(math.ceil(L / BROAD_BALL_M)))
        for t in (np.arange(k) + 0.5) / k:
            out.append((a + (b - a) * t, float(r) + L / (2.0 * k)))
    return out


def _body_box(geom, O) -> Optional[tuple]:
    """(centre (3,), rotation (3, 3), half sizes (3,)) in the link frame (m) of a box holding the collision element
    (and its hull): exact for a box, the bounding box of a sphere, cylinder, cone or capsule in its own frame, the
    bounding box of a mesh's vertices (scaled and not, as _cover_balls). None: an unsupported element."""
    from ..collfield import _GEO_BOX, _GEO_CAPSULE, _GEO_CONE, _GEO_CYLINDER, _GEO_MESHES, _GEO_SPHERE, _vertices
    t = int(geom.getType())
    R = np.asarray(O[:3, :3], float)
    if t == _GEO_BOX:
        return O[:3, 3].copy(), R, np.array([geom.getX(), geom.getY(), geom.getZ()], float) / 2.0
    if t == _GEO_SPHERE:
        r = float(geom.getRadius())
        return O[:3, 3].copy(), R, np.array([r, r, r])
    if t in (_GEO_CYLINDER, _GEO_CONE):
        r = float(geom.getRadius())
        return O[:3, 3].copy(), R, np.array([r, r, float(geom.getLength()) / 2.0])
    if t == _GEO_CAPSULE:
        r = float(geom.getRadius())
        return O[:3, 3].copy(), R, np.array([r, r, float(geom.getLength()) / 2.0 + r])
    if t in _GEO_MESHES:
        V = _vertices(geom)
        if not len(V):
            return None
        sc = np.ones(3)
        if hasattr(geom, "getScale"):
            try:
                sc = np.asarray(geom.getScale(), float).ravel()[:3]
            except Exception:  # noqa: BLE001
                sc = np.ones(3)
        V = np.vstack([V, V * sc])
        lo, hi = V.min(0), V.max(0)
        return O[:3, :3] @ ((lo + hi) / 2.0) + O[:3, 3], R, (hi - lo) / 2.0
    return None


def motion_rho_m(cell) -> Optional[float]:
    """A bound (m) of the distance of any point of any moving collision body from the axis of any joint that moves it:
    the joint-origin offsets from the root down to the body's link plus the body's reach from its link frame (its
    capsule cover, collfield.element_capsules), a prismatic joint adding its larger end value. None when a body has no
    cover (not proven)."""
    from ..collfield import _mat, element_capsules
    env = cell.env
    sg = env.getSceneGraph()
    best = 0.0
    for name in env.getActiveLinkNames():
        name = str(name)
        lk = env.getLink(name)
        if not len(lk.collision):
            continue
        e = 0.0
        for k in range(len(lk.collision)):
            cov = element_capsules(lk.collision[k].geometry, _mat(lk.collision[k].origin))
            if cov is None:
                return None
            for a, b, r in cov:
                e = max(e, float(np.linalg.norm(a)) + r, float(np.linalg.norm(b)) + r)
        cur = name
        for _ in range(256):
            inb = sg.getInboundJoints(cur)
            if not len(inb):
                break
            j = inb[0]
            e += float(np.linalg.norm(_mat(j.parent_to_joint_origin_transform)[:3, 3]))
            if int(j.type) == 3:                                   # PRISMATIC
                lim = j.limits
                e += max(abs(float(lim.lower)), abs(float(lim.upper)))
            cur = str(j.parent_link_name)
        best = max(best, e)
    return best


def ext_axes_problem(cell) -> Optional[str]:
    """Why the enclosure checks cannot hold on this cell's external axes, or None. Supported: none, or one axis that
    carries the part only (a table driven as E1: the segments and records carry E1). Refused: more than one external
    axis (a positioner's second axis, a rail: the samples carry E1 alone, the other values would be assumed), and an
    axis that carries the robot (the zones and the cone use the arm's own kinematics, the robot base as the world)."""
    ext = [str(j) for j in (getattr(cell, "ext_joints", None) or [])]
    if not ext:
        return None
    if len(ext) > 1:
        return ("the cell has {} external axes ({}): the enclosure bodies, zones and cone are checked with E1 alone; "
                "not supported, so not checked (refused)".format(len(ext), ", ".join(ext)))
    sg = cell.env.getSceneGraph()
    for jn in cell.joint_names:
        cur = str(cell.env.getJoint(jn).parent_link_name)
        for _ in range(256):
            inb = sg.getInboundJoints(cur)
            if not len(inb):
                break
            if str(inb[0].getName()) in ext:
                return ("the external axis {} carries the robot: the zones and the cone use the arm's own kinematics "
                        "with the robot base as the world; not supported, so not checked (refused)".format(ext[0]))
            cur = str(inb[0].parent_link_name)
    return None


EXT_ROLES = ("table", "turntable")              # the one supported external-axis role: E1 carrying the part
EXT_EXTRA = ("e2", "e3", "e4", "e5", "e6")       # record values of external axes the enclosure checks do not hold


def records_axes_problem(records) -> Optional[str]:
    """Why the enclosure checks cannot hold on the external axes the records declare or drive, or None (the records'
    side of ext_axes_problem). Supported: E1 alone, in the role of a table carrying the part. Refused: a start
    record's "axes" naming another axis or role (a rail carries the robot, a second positioner axis), and a record
    driving E2 or above (the checks place the scene with E1 alone; a posted E2 would move the cell unchecked)."""
    for k, r in enumerate(records):
        d = getattr(r, "data", None)
        if not isinstance(d, dict):
            continue
        kind = getattr(r, "kind", "")
        if kind == "start" and "axes" in d:
            ax = d.get("axes")
            bad = (not isinstance(ax, dict) or any(str(a).lower() != "e1" for a in ax) or
                   any(str(v).lower() not in EXT_ROLES for v in ax.values()))
            if bad:
                return ("record {} (start) declares the external axes {!r}: the enclosure bodies, zones and cone "
                        "support one external axis, E1, as a table carrying the part (not an axis carrying the "
                        "robot, not a second axis); not supported, so not checked (refused)".format(k, ax))
        for e in EXT_EXTRA:
            if d.get(e) is not None:
                return ("record {} ({}) drives the external axis {} ({!r}): the enclosure bodies, zones and cone are "
                        "checked with E1 alone; not supported, so not checked (refused)".format(
                            k, kind, e.upper(), d.get(e)))
    return None


class BodyCheck:
    """The enclosure bodies against joint paths of one cell (body_report, post_validator.swept_pass). Each moving
    link keeps from each enclosure body its gap: the body's own clearance_mm and, for a link the arm moves, the
    station's body-class clearance against a pedestal-class obstacle (Station.body_clearance, as the cell's pair
    margins; a link only the external axes drive keeps the body's own). A sample: the cell's discrete check. Between
    two samples: the motion is cut into pieces whose joint and table turns sum to at most SWEPT_STEP_DEG, each cast
    (Bullet: the hull of each link's shapes at the two ends of the piece) with the gap grown by the displacement
    bound DEV_FACTOR * S^2 * rho (S the summed turn of the piece, rho motion_rho_m): a point of a link leaves the
    straight chord between its two end places by at most S^2 rho / 4 on a joint-linear path, so a piece the cast
    finds farther than gap + bound from a body is proven clear; nearer than the gap is a violation; between the two
    it is not proven, also a violation (fail closed). Until 2026-12-07 one unsplit cast per sample pair: a J1 swing of
    70 deg passed an outer-arc post between its samples, and only the body's own clearance was used.

    Broad phase (2026-12-07, handoffs/enclosure_speed.md): a run of samples is not given to Tesseract only when a bound
    proves every moving link, at every sample and in every cast piece of the run, farther from every body than the
    largest margin Tesseract is asked about (_clear_until has the argument). Then Tesseract reports nothing for them,
    so path() returns the same records. `broad` False turns it off (equivalence runs)."""

    broad = True

    def __init__(self, backend, st: dict):
        self._backend, self._settings = backend, st
        self.broad = bool(type(self).broad)          # this checker's switch, fixed at construction
        self._build()

    def _signature(self, cell):
        """What the checker was built from: the cell object, its environment's revision (every scene command: a body
        added or removed, the cutter or the tool mode changed, the part moved), its obstacle list, the settings it
        reads (each body's name, type and clearance, the near-miss band, the class clearances; held by reference, so
        an edit in place counts; until 2026-12-07 only the cell). The broad-phase switch is fixed per checker."""
        st = self._settings or {}
        conf = (tuple((o.get("name"), o.get("type"), o.get("clearance_mm")) for o in (st.get("obstacles") or ())),
                st.get("near_miss_mm"), tuple(sorted((st.get("class_clearance") or {}).items())))
        if cell is None:
            return (None, conf)
        return (id(cell), int(cell.env.getRevision()), tuple(getattr(cell, "obstacles", ()) or ()), conf)

    def refresh(self) -> bool:
        """Built again when the backend's cell changed since (_signature; until 2026-12-07 the contact managers and
        the broad phase's bodies were kept from the first build, so a body added or a longer cutter after it gave
        false clears). Returns ok."""
        cell = getattr(self._backend, "cell", None) if self._backend is not None else None
        if self._signature(cell) != self._sig:
            self._build()
        return self.ok

    def _build(self):
        backend, st = self._backend, self._settings
        self.ok, self.why = False, ""
        self._bp = None
        self._memo: Dict[bytes, list] = {}
        cell = getattr(backend, "cell", None) if backend is not None else None
        self._sig = None
        try:
            self._make(backend, st, cell)
        finally:
            self._sig = self._signature(cell)

    def _make(self, backend, st, cell):
        self.by_name = {o["name"]: o for o in st["obstacles"]}
        if cell is None or not self.by_name:
            return
        # every body of the settings must be a link of the cell now (until 2026-12-07 a body removed from the cell, or
        # never added, was left out without a word and its motions passed)
        links_now = {str(n) for n in cell.env.getLinkNames()}
        gone = sorted(n for n in self.by_name if n not in links_now)
        if gone:
            self.why = ("the enclosure bodies {} are not in the collision cell: not checked (refused)"
                        .format(", ".join(gone)))
            return
        self.encl = [n for n in cell.obstacles if n in self.by_name]
        if not self.encl:
            return
        self.why = ext_axes_problem(cell) or ""
        if self.why:
            return                      # not checked: body_report says why, the post gate refuses (no result)
        from tesseract_robotics.tesseract_common import CollisionMarginData
        from . import cell_limits
        self.cell = cell
        self.band = float(st.get("near_miss_mm") or 0.0)
        cc = st.get("class_clearance") or {}
        if getattr(cell, "_solver", None) is None or cell._mgr is None:
            cell.in_collision(np.zeros(len(cell.joint_names)), 0.0,
                              None if not cell.ext_joints else np.asarray(cell.ext_values, float))
        self.active = [str(n) for n in cell.env.getActiveLinkNames()]
        driven = set(cell.driven_links()) if hasattr(cell, "driven_links") else set()
        names = [str(n) for n in cell.env.getLinkNames()]
        self.dm = cell.env.getDiscreteContactManager()
        self.cm = cell.env.getContinuousContactManager()
        for m in (self.dm, self.cm):
            m.setActiveCollisionObjects(self.active)
        keep = set(self.active) | set(self.encl)
        for n in names:
            if n not in keep:
                for m in (self.dm, self.cm):
                    try:
                        m.disableCollisionObject(n)
                    except Exception:  # noqa: BLE001 - a link without collision geometry
                        pass
        self.rho = motion_rho_m(cell)
        self.dev_mm = None if self.rho is None else \
            1000.0 * DEV_FACTOR * math.radians(SWEPT_STEP_DEG) ** 2 * self.rho
        self.gap = {}
        md, mc = CollisionMarginData(0.0), CollisionMarginData(0.0)
        # touch is a hit here too (robot.TOUCH_TOL_MM, closed set): Bullet's distance may overestimate by up to the
        # touch tolerance, so every margin carries it and a distance at or under gap + TOUCH_TOL_MM is a violation
        # (audit 2026-12-07: until then these margins and the verdict d < gap had no tolerance)
        from ..robot import TOUCH_TOL_MM
        for a in self.active:
            b = cell_limits.body_class(a) if a not in driven else None
            for o in self.encl:
                g = float(self.by_name[o]["clearance_mm"])
                if b is not None:
                    g = max(g, float(cc.get((b, cell_limits.obstacle_class(o)), 0.0)))
                self.gap[(a, o)] = g
                md.setCollisionMargin(a, o, (g + TOUCH_TOL_MM + self.band) / 1000.0)
                mc.setCollisionMargin(a, o, (g + TOUCH_TOL_MM + (self.dev_mm or 0.0)) / 1000.0)
        self.dm.setCollisionMarginData(md)
        self.cm.setCollisionMarginData(mc)
        self.ok = True
        if self.broad:
            try:
                self._bp = self._broad_setup(cell)
            except Exception:  # noqa: BLE001 - no bound: every sample goes to Tesseract, as before
                self._bp = None
            if self._bp is None:
                BROAD_COUNTS["off"] += 1

    # ------------------------------------------------------------ broad phase
    def _broad_setup(self, cell) -> Optional[dict]:
        """The broad phase's data, or None (off) when a bound cannot be given: a driven joint not revolute, a body
        that moves, an element without a cover. Links: every active link with collision geometry as balls in its frame
        (_cover_balls) and, per driven joint j (the arm's, then E1), R[L, j]: no point of the balls is farther than
        that from j's axis in any configuration (the joint-origin offsets from j's child frame down to L plus the
        balls' reach from L's origin; the axis passes through the child frame's origin). Bodies: boxes holding each
        element (_body_box) in the world (the bodies are fixed links). thr[L, b]: the largest margin Tesseract is
        asked about for the pair (gap + the near-miss band for the samples, gap + dev_mm for the casts) plus
        BROAD_SLACK_MM, in m."""
        from tesseract_robotics.tesseract_scene_graph import (JointType_CONTINUOUS, JointType_FIXED,
                                                              JointType_REVOLUTE)
        from ..collfield import _mat
        env = cell.env
        sg = env.getSceneGraph()
        jn = list(cell.joint_names) + list(cell.ext_joints or [])
        rev = (int(JointType_REVOLUTE), int(JointType_CONTINUOUS))
        for name in jn:
            if int(env.getJoint(name).type) not in rev:
                return None
        if any(o in self.active for o in self.encl):
            return None
        links, cen, rad, li, Rf = [], [], [], [], []
        for name in self.active:
            lk = env.getLink(name)
            if not len(lk.collision):
                continue
            balls = []
            for k in range(len(lk.collision)):
                b = _cover_balls(lk.collision[k].geometry, _mat(lk.collision[k].origin))
                if b is None:
                    return None
                balls += b
            if not balls:
                continue
            acc = max(float(np.linalg.norm(c)) + r for c, r in balls)
            row = np.zeros(len(jn))
            cur = name
            for _ in range(256):
                inb = sg.getInboundJoints(cur)
                if not len(inb):
                    break
                j = inb[0]
                nm = str(j.getName())
                if nm in jn:
                    row[jn.index(nm)] = max(row[jn.index(nm)], acc)
                elif int(j.type) != int(JointType_FIXED):
                    return None            # a joint the checks do not drive (a mimic, a free joint): no bound
                acc += float(np.linalg.norm(_mat(j.parent_to_joint_origin_transform)[:3, 3]))
                cur = str(j.parent_link_name)
            else:
                return None
            k = len(links)
            links.append(name)
            Rf.append(row)
            for c, r in balls:
                cen.append(c)
                rad.append(r)
                li.append(k)
        if not links:
            return None
        state = self.cell._solver.getState()          # kept alive while its transforms are read (robot.py)
        lt = state.link_transforms
        oc, orr, oh, ob = [], [], [], []
        for bi, o in enumerate(self.encl):
            Wo = _mat(lt[o])
            lk = env.getLink(o)
            for k in range(len(lk.collision)):
                box = _body_box(lk.collision[k].geometry, _mat(lk.collision[k].origin))
                if box is None:
                    return None
                c, R, h = box
                oc.append(Wo[:3, :3] @ c + Wo[:3, 3])
                orr.append(Wo[:3, :3] @ R)
                oh.append(h)
                ob.append(bi)
        if not oc:
            return None
        from ..robot import TOUCH_TOL_MM
        extra = max(self.band, self.dev_mm if self.dev_mm is not None else 0.0) + TOUCH_TOL_MM
        thr = np.array([[(self.gap[(a, o)] + extra + BROAD_SLACK_MM) / 1000.0 for o in self.encl] for a in links])
        li = np.asarray(li, int)
        ob = np.asarray(ob, int)
        return {"links": links, "c": np.asarray(cen, float), "r": np.asarray(rad, float), "li": li,
                "R": np.asarray(Rf, float), "oc": np.asarray(oc, float), "or": np.asarray(orr, float),
                "oh": np.asarray(oh, float), "thr": thr[li][:, ob], "nx": len(cell.ext_joints or [])}

    def _slack(self, lt) -> np.ndarray:
        """Per link (m): the least, over its balls and the body boxes, of distance - ball radius - thr at the link
        transforms lt. Every point the link covers is at least thr + that far from every body."""
        from ..collfield import _mat
        bp = self._bp
        T = np.stack([_mat(lt[n]) for n in bp["links"]])
        Tb = T[bp["li"]]
        P = np.einsum("bij,bj->bi", Tb[:, :3, :3], bp["c"]) + Tb[:, :3, 3]
        loc = np.einsum("bkj,kji->bki", P[:, None, :] - bp["oc"][None], bp["or"])
        d = np.linalg.norm(np.maximum(np.abs(loc) - bp["oh"][None], 0.0), axis=2)
        s = (d - bp["r"][:, None] - bp["thr"]).min(axis=1)
        out = np.full(len(bp["links"]), np.inf)
        np.minimum.at(out, bp["li"], s)
        return out

    def _clear_until(self, Q, E, i: int) -> int:
        """The first sample index >= i that the broad phase does not prove clear (i when it proves nothing).

        Argument. Take the reference r = i - 1 (i = 0: r = 0) and its link transforms. For a link L, every point of
        Bullet's geometry of L at a sample k, and every point of a cast piece's hull (the convex hull of a convex
        element at the piece's two ends, Tesseract's cast model), is lambda T_a p + (1 - lambda) T_b p' with p, p' in a
        convex element C of L and T_a, T_b the link poses at the ends. Each pose differs from the reference pose on a
        straight joint path; a point at distance at most R[L, j] from joint j's axis moves at most R[L, j] |dq_j|
        under joint j, so |T_a p - T_r p| <= D_L = sum_j R[L, j] max_k |q_kj - q_rj| over the samples r..k of the
        run (a piece's joints lie between its two samples, so the maximum over the samples bounds it), the same for
        p'. Hence that point is within D_L of T_r (lambda p + (1 - lambda) p'), a point of T_r C (C convex), which
        lies in the link's balls. So its distance from a body is at least (ball's distance from the body's box -
        ball radius) - D_L, and the box holds the body. When D_L < slack_L (_slack: that bound less thr) for every
        link, every Tesseract distance of the run's samples and pieces exceeds the pair's margin + BROAD_SLACK_MM:
        Tesseract reports no contact of a body (its margins: gap + near-miss band for samples, gap + dev_mm for the
        casts), so path() would record nothing for them. Samples i..j - 1 with that true for r..j - 1 are skipped:
        their samples and the pieces into them (from i - 1 = r on)."""
        bp = self._bp
        n = len(Q)
        r = i - 1 if i > 0 else 0
        e_r = None if E is None else float(E[r])
        BROAD_COUNTS["references"] += 1
        s = self._slack(self._st(Q[r], e_r)[0])
        if not np.all(s > 0.0):
            return i
        hi = min(n, r + BROAD_WINDOW)
        M = np.abs(Q[r:hi] - Q[r])
        if bp["nx"]:
            col = np.zeros((hi - r, 1)) if E is None else np.abs(np.asarray(E[r:hi], float) - float(E[r]))[:, None]
            M = np.hstack([M, col] + [np.zeros((hi - r, 1))] * (bp["nx"] - 1))
        M = np.maximum.accumulate(M, axis=0)
        D = M @ bp["R"].T                                   # (samples, links): the displacement bound per link
        good = np.all(D < s[None, :], axis=1)
        bad = np.flatnonzero(~good)
        j = r + (int(bad[0]) if len(bad) else hi - r)
        return max(j, i)

    def _st(self, q, e) -> list:
        """[link transforms, TransformMap of the active links or None, state] of joints q and E1 e (or None), kept
        per exact input (the same bytes give the same state, so a pose shared by two pieces or a piece and a sample
        is set once; values are those of _state)."""
        key = np.asarray(q, float).tobytes() + (b"-" if e is None else np.float64(e).tobytes())
        hit = self._memo.get(key)
        if hit is None:
            state = self._state(q, e)          # kept with its transforms (they may refer to it, robot.py)
            hit = [state.link_transforms, None, state]
            if len(self._memo) >= 64:
                self._memo.pop(next(iter(self._memo)))
            self._memo[key] = hit
        return hit

    def _active_map(self, hit):
        if hit[1] is None:
            from tesseract_robotics.tesseract_common import TransformMap
            m = TransformMap()
            lt = hit[0]
            for n in self.active:
                m[n] = lt[n]
            hit[1] = m
        return hit[1]

    def _state(self, q, e):
        cell = self.cell
        nx = len(cell.ext_joints)
        if nx:
            ev = np.asarray(cell.ext_values, float).reshape(nx).copy()
            if e is not None:
                ev[0] = float(e)              # the table driven as E1 (the segments carry E1 alone)
            cell._solver.setState(cell.joint_names + cell.ext_joints, np.concatenate([np.asarray(q, float), ev]))
        else:
            cell._solver.setState(cell.joint_names, np.asarray(q, float))
        return cell._solver.getState()

    def _contacts(self, m):
        from tesseract_robotics.tesseract_collision import (ContactRequest, ContactResultMap, ContactResultVector,
                                                            ContactTestType_ALL)
        res = ContactResultMap()
        m.contactTest(res, ContactRequest(ContactTestType_ALL))
        vec = ContactResultVector()
        res.flattenMoveResults(vec)
        for i in range(len(vec)):
            a, b = str(vec[i].link_names[0]), str(vec[i].link_names[1])
            if (a in self.by_name) == (b in self.by_name):
                continue
            o, lk = (a, b) if a in self.by_name else (b, a)
            yield o, lk, 1000.0 * float(vec[i].distance)

    def path(self, Q, E=None, feed=None):
        """[(sample index i, body, link, distance mm, gap mm, "sampled" | "swept" | "swept, not proven")] of the
        joint path Q (n, dof) with E1 angles E (n,, rad, or None: the cell's values): every contact closer than
        gap + near-miss band at a sample, and every swept piece between samples i - 1 and i closer than its gap
        (violation) or than gap + bound (not proven). A cell changed since the build is checked as it is now
        (refresh); one that can no longer be checked raises (never a silent pass)."""
        if not self.refresh():
            raise RuntimeError("enclosure bodies: the cell changed and cannot be checked ({})".format(
                self.why or "no enclosure body in the cell"))
        Q = np.asarray(Q, float).reshape(-1, len(self.cell.joint_names))
        out = []
        self._memo = {}                       # the cell's E1 value may have changed since the last path
        n = len(Q)
        i, fails, cool = 0, 0, 0
        while i < n:
            if self._bp is not None and cool == 0:
                j = self._clear_until(Q, E, i)
                if j > i:
                    BROAD_COUNTS["skipped"] += j - i
                    fails = 0
                    i = j
                    continue
                fails += 1
                if fails >= BROAD_BACKOFF_FAILS:
                    cool, fails = BROAD_BACKOFF_SAMPLES, 0
            elif cool:
                cool -= 1
            BROAD_COUNTS["checked"] += 1
            self._sample(Q, E, i, out)
            i += 1
        return out

    def _sample(self, Q, E, i: int, out: list) -> None:
        """Tesseract's checks of sample i and of the pieces from sample i - 1 to it (path's narrow phase; until
        2026-12-07 the body of path's loop, with the same states: _st sets a pose once per exact joint values)."""
        step = math.radians(SWEPT_STEP_DEG)
        e_i = None if E is None else float(E[i])
        self.dm.setCollisionObjectsTransform(self._st(Q[i], e_i)[0])
        for o, lk, d in self._contacts(self.dm):
            out.append((i, o, lk, d, self.gap.get((lk, o), 0.0), "sampled"))
        if i == 0:
            return
        dq = np.abs(Q[i] - Q[i - 1])
        de = 0.0 if E is None else abs(float(E[i]) - float(E[i - 1]))
        S = float(np.sum(dq)) + de
        m = max(1, int(math.ceil(S / step - 1e-9)))
        for t0, t1 in zip(np.linspace(0.0, 1.0, m + 1)[:-1], np.linspace(0.0, 1.0, m + 1)[1:]):
            ea = None if E is None else float(E[i - 1]) + (float(E[i]) - float(E[i - 1])) * t0
            eb = None if E is None else float(E[i - 1]) + (float(E[i]) - float(E[i - 1])) * t1
            sa = self._st(Q[i - 1] + (Q[i] - Q[i - 1]) * t0, ea)
            sb = self._st(Q[i - 1] + (Q[i] - Q[i - 1]) * t1, eb)
            self.cm.setCollisionObjectsTransform(sa[0])
            self.cm.setCollisionObjectsTransform(self._active_map(sa), self._active_map(sb))
            for o, lk, d in self._contacts(self.cm):
                g = self.gap.get((lk, o), 0.0)
                if self.dev_mm is None or is_body_hit(d, g):
                    out.append((i, o, lk, d, g, "swept" if self.dev_mm is not None else
                                "swept, not proven (no displacement bound)"))
                elif is_body_hit(d, g + self.dev_mm):
                    out.append((i, o, lk, d, g, "swept, not proven within the {:.2f} mm bound".format(
                        self.dev_mm)))

    def contact(self, Q, E=None) -> bool:
        """The path has a violation (closer than a gap at a sample, or a swept piece not proven clear)."""
        for i, o, lk, d, g, cert in self.path(Q, E):
            if cert != "sampled" or is_body_hit(d, g):
                return True
        return False


def mount_scene(backend, tool_id, spindle_tool: bool = False) -> bool:
    """Put on the backend's cell the scene tool `tool_id` was planned with (planner.tool_scene: its collision mode,
    its cutter). No tool, or a tool the expansion recorded nothing for (a nozzle, a probe; program sets no cutter for
    them): no cutter. False, the scene left as it is, when it cannot be known exactly: a tool recorded with more than
    one mode or cutter, a spindle tool with no recorded cutter (`spindle_tool`, or its recorded mode "spindle"); the
    caller refuses (no result, or a not-checked violation). Until 2026-12-07 such rows kept the last tool's cutter."""
    sc = backend.tool_scene(tool_id) if tool_id else None
    if sc is False:
        return False
    if sc is None:
        if spindle_tool:
            return False
        backend.set_cutter(None)
        return True
    mode, args = sc
    if args is None and (spindle_tool or mode == "spindle"):
        return False
    if mode is not None:
        backend.set_tool_mode(mode)
    if args is not None:
        backend.set_cutter(*args)
    return True


def body_report(backend, segments, st: dict) -> List[dict]:
    """Records of the enclosure bodies against the planned samples (the segments: cuts and links): a sample closer
    to a body than its gap (violation; "collision" when they touch, "roof" for a roof) or within the near-miss band
    beyond it (near_miss), by the cell's discrete check; and the move between two samples of a segment that crosses
    a body's gap, by the cell's swept check in pieces with the displacement bound (BodyCheck). One record per step,
    body, link and state: the closest place."""
    if not any(len(s.q) for s in segments):
        return []
    bc = BodyCheck(backend, st)
    if not bc.ok:
        if bc.why:              # not checked on this cell (ext_axes_problem): a violation, never a silent pass
            return [{"move_index": None, "sample": None, "step": None, "link_role": "", "parameter": None,
                     "limit_kind": "collision", "limit_source": "the enclosure bodies", "pair": ["cell", "enclosure"],
                     "measured": None, "limit": None, "margin": None, "unit": "mm", "state": "violation",
                     "certificate": "not checked: " + bc.why, "proven": False}]
        return []
    found: Dict[tuple, dict] = {}

    def note(step, o, lk, d, clr, cert, sample, role):
        ob = bc.by_name[o]
        if cert != "sampled" or is_body_hit(d, clr):
            stt = "violation"          # a swept piece is reported only at or under its gap + tolerance, or not proven
        elif is_body_hit(d, clr + bc.band):
            stt = "near_miss"
        else:
            return
        kind = "roof" if ob["type"] == "roof" else ("collision" if is_body_hit(d, 0.0) else "clearance")
        # one record per step, body, link, state and check (sampled or swept): the closest place (a link that crosses
        # the body in one piece and passes within the bound in the next is one swept record, its crossing)
        key = (step, o, lk, stt, "sampled" if cert == "sampled" else "swept")
        if key in found and found[key]["measured"] <= d:
            return
        found[key] = {"move_index": None, "sample": int(sample), "step": step, "link_role": role, "parameter": None,
                      "limit_kind": kind, "limit_source": "cell body '{}' ({}, {})".format(
                          ob["label"], ob["type"], ob["source"]),
                      "pair": [lk, ob["label"]], "measured": round(d, 3), "limit": clr, "margin": round(d - clr, 3),
                      "unit": "mm", "state": stt, "certificate": cert, "proven": cert in ("sampled", "swept")}
    g = 0
    # each step with the scene its tool was planned with (planner.tool_scene: the collision mode and the cutter;
    # until 2026-12-07 every step was checked with the last tool's cutter), the cell's own scene put back after
    keep = backend.scene_now() if hasattr(backend, "tool_scene") else None
    unchecked = []
    try:
        for s in segments:
            Q = np.asarray(s.q, float)
            if not len(Q):
                continue
            if keep is not None and not mount_scene(backend, getattr(s, "tool", "")):
                unchecked.append((int(s.step), g, s.tool))
                g += len(Q)
                continue
            E = np.asarray(s.e1, float) if getattr(s, "e1", None) is not None and len(s.e1) == len(Q) else \
                np.full(len(Q), float(getattr(s, "yaw", 0.0) or 0.0))
            feed = np.asarray(s.feed, bool)
            for i, o, lk, d, clr, cert in bc.path(Q, E):
                note(int(s.step), o, lk, d, clr, cert, g + i, "cut" if feed[i] else "link")
            g += len(Q)
    finally:
        if keep is not None:
            backend.set_scene(keep)
    out = sorted(found.values(), key=lambda r: (r["sample"], r["pair"]))
    for step, sample, tid in unchecked:        # never a silent pass: a step whose scene is not known exactly
        out.append({"move_index": None, "sample": sample, "step": step, "link_role": "", "parameter": None,
                    "limit_kind": "collision", "limit_source": "the enclosure bodies", "pair": [str(tid), "enclosure"],
                    "measured": None, "limit": None, "margin": None, "unit": "mm", "state": "violation",
                    "certificate": "not checked: the collision mode and cutter tool {} was planned with are not "
                    "known exactly".format(tid), "proven": False})
    return out


# ------------------------------------------------------------------ the expansion's check, the gate, the sheet
def present(station) -> bool:
    return bool(getattr(station, "enclosure", None)) or bool(getattr(station, "tool_direction", None))


def mesh_digests(station) -> Dict[str, str]:
    """{path: SHA-256 of the file's bytes} of the enclosure's mesh bodies (the path as cellscene opens it;
    program.file_sha256: a missing file never matches)."""
    from .program import file_sha256
    e = getattr(station, "enclosure", None)
    bodies = e.get("bodies") if isinstance(e, dict) else None
    out = {}
    for b in bodies if isinstance(bodies, (list, tuple)) else []:
        if isinstance(b, dict) and b.get("shape") == "mesh" and b.get("mesh"):
            out[str(b["mesh"])] = file_sha256(b["mesh"])
    return out


def verdict_digest(station) -> str:
    """The digest a motion's enclosure result (post_validator.encl_key) holds: the whole station and the bytes of
    every file it references (program.station_digest; the fields left out are program.KEY_EXCLUDED, each with its
    reason). Any change after the swept pass makes every result stale and the validator refuses (until 2026-12-07 the
    key held the motion alone, then a field list that missed the spindle, the work rotation and file bytes)."""
    from .program import station_digest
    return station_digest(station)


def record_text(r: dict) -> str:
    """A Problems record in words."""
    lead = "step {}: ".format(r["step"] + 1) if r.get("step") is not None else ""
    if r.get("move_index") is not None:
        where = "record {}".format(r["move_index"])
    elif r.get("sample") is not None:
        where = "sample {}".format(r["sample"])
    else:
        where = "tool model"
    at = "" if r.get("parameter") is None else " at {:.2f} of the move".format(r["parameter"])
    if r["limit_kind"] == "zone":
        if r.get("measured") is None:
            what = "{} not proven clear of {}".format(r["pair"][0], r["limit_source"])
        elif r["measured"] < 0:
            what = "{} enters {} by {:.1f} mm".format(r["pair"][0], r["limit_source"], -r["measured"])
        else:
            what = "{} {:.1f} mm from {}".format(r["pair"][0], r["measured"], r["limit_source"])
    elif r["limit_kind"] in ("cone", "rule"):
        what = "tool axis {:.1f} deg from the axis of {} (limit {:g} deg)".format(
            r["measured"], r["limit_source"], r["limit"])
    elif r.get("measured") is None or r.get("limit") is None:
        what = "{} not checked against {}".format(r["pair"][0], r["limit_source"])
    else:
        what = "{} {:.1f} mm from {} (clearance {:g} mm, {})".format(
            r["pair"][0], r["measured"], r["limit_source"], r["limit"], r["limit_kind"])
    return "{}{} ({}): {}{} [{}; {}]".format(lead, where, r.get("link_role", ""), what, at, r["state"].replace(
        "_", " "), r.get("certificate", ""))


def final_check(robot, records, segments, station, rec_step, backend, upright_records=None) -> dict:
    """The expansion's enclosure check (studio.program._expand, after the tool-upright check): the settings' errors,
    the rule-off, cone-required and EXAMPLE warnings, the zones on the posted records, the bodies on the planned
    samples, and every limit record (the upright check's included). Returns {"issues": [(code, severity, step, text,
    value, limit)], "messages", "stats": {"records", ...}}. A station without enclosure and tool_direction gives no
    issue and no message."""
    import bisect
    import time
    t0 = time.perf_counter()
    recs_ = [dict(r) for r in (upright_records or [])]
    if not present(station):
        return {"issues": [], "messages": [], "stats": {"records": recs_}}
    st, ol = settings(station), orientation_limits(station)
    issues, msgs = [], []
    starts = [s for s, _ in rec_step]

    def step_at(k):
        j = bisect.bisect_right(starts, k) - 1
        return rec_step[j][1] if j >= 0 else None
    for code, text in st["errors"] + ol["errors"]:
        issues.append((code, "error", None, text, None, None))
    cell_ = getattr(backend, "cell", None) if backend is not None else None
    why_ = ext_axes_problem(cell_) if cell_ is not None else None
    if why_:
        text = "the cell's enclosure and tool-direction limits: " + why_
        msgs.append("ERROR " + text)
        issues.append(("ENCLOSURE_INVALID", "error", None, text, None, None))
    why_ = records_axes_problem(records)
    if why_:
        text = "the cell's enclosure and tool-direction limits: " + why_
        msgs.append("ERROR " + text)
        issues.append(("ENCLOSURE_INVALID", "error", None, text, None, None))
    if not ol["rule_on"]:
        text = ("WARNING: the tool-upright rule is OFF for this cell (owner's reason: {}); {}".format(
            ol["rule_off_reason"], "the cell's cones are the only orientation limit" if ol["cones"] else
            "no cone is entered"))
        msgs.append(text)
        issues.append(("UPRIGHT_RULE_OFF", "warning", None, text, None, None))
    if ol["cone_required"]:
        text = ("WARNING: the tool-upright rule is off and no cell tool-direction cone is entered (a mirrored "
                "controller cone only narrows it): planned with {} for simulation; a machine post is refused until "
                "a cell cone is entered (SIMULATION ONLY)".format(
                    "the controller cone alone" if ol["cones"] else "no orientation limit"))
        msgs.append(text)
        issues.append(("CONE_REQUIRED", "warning", None, text, None, None))
    ex_ = st["example"] + ol["example"]
    if ex_:
        text = ("WARNING: the cell holds EXAMPLE values ({}): planned and shown, a machine post is refused "
                "(SIMULATION ONLY)".format(", ".join(ex_)))
        msgs.append(text)
        issues.append(("ENCLOSURE_EXAMPLE", "warning", None, text, None, None))
    if (st["obstacles"] or st["zones"]) and st["near_miss_mm"] is None:
        msgs.append("enclosure: no near_miss_mm entered: gaps are recorded as violations only (no near-miss state)")
    zrec = check_zones(robot, records, st)
    for r in zrec:
        if r.get("move_index") is not None:
            r["step"] = step_at(r["move_index"])
    has_cell = backend is not None and getattr(backend, "cell", None) is not None and \
        getattr(backend, "checks_collision", True)
    if st["obstacles"] and not has_cell:
        msgs.append("WARNING: the enclosure bodies are collision geometry of the Tesseract cell: this plan has no "
                    "collision checks, so they are not checked (a post needs collisions on)")
    brec = body_report(backend, segments, st) if (st["obstacles"] and has_cell) else []
    recs_ += zrec + brec
    viol = [r for r in recs_ if r["state"] == "violation"]
    if viol:
        viol[0]["first"] = True
    groups: Dict[tuple, list] = {}
    for r in zrec + brec:
        groups.setdefault((r["step"], r["limit_kind"] == "zone", r["state"]), []).append(r)
    for (i, z, stt), rows in sorted(groups.items(), key=lambda kv: (-1 if kv[0][0] is None else kv[0][0],
                                                                    kv[0][1], kv[0][2])):
        lead = "step {}: ".format(i + 1) if i is not None else ""
        body = "; ".join(record_text(dict(r, step=None)) for r in rows[:3])
        if stt == "violation":
            text = "{}{} {} violation(s), refused (not posted): {}".format(
                lead, len(rows), "zone" if z else "enclosure body", body)
            issues.append(("ZONE_VIOLATION" if z else "ENCLOSURE_VIOLATION", "error", i, text,
                           rows[0]["measured"], rows[0]["limit"]))
        else:
            text = "WARNING: {}{} near miss(es) of {} (within near_miss_mm {:g}): {}".format(
                lead, len(rows), "zones" if z else "enclosure bodies", st["near_miss_mm"] or 0.0, body)
            msgs.append(text)
            issues.append(("ZONE_NEAR_MISS" if z else "ENCLOSURE_NEAR_MISS", "warning", i, text,
                           rows[0]["measured"], rows[0]["limit"]))
    msgs.append("enclosure: {} bodies, {} zones; {} violations, {} near misses; orientation limits: {}".format(
        len(st["obstacles"]), len(st["zones"]), len(viol), sum(1 for r in recs_ if r["state"] == "near_miss"),
        ", ".join(c.name for c in ol["cones"]) or "none"))
    stats = {"records": recs_, "bodies": len(st["obstacles"]), "zones": len(st["zones"]), "violations": len(viol),
             "near_misses": sum(1 for r in recs_ if r["state"] == "near_miss"), "rule_on": ol["rule_on"],
             "cones": [c.name for c in ol["cones"]], "example": ex_, "seconds": time.perf_counter() - t0}
    return {"issues": issues, "messages": msgs, "stats": stats}


def gate(station, ex, sim_ok: bool, robot=None) -> Tuple[Optional[str], Optional[tuple], List[str], List[str]]:
    """The post gate's enclosure check: (refusal text or None, the place of the field, header lines, what makes the
    post simulation only). Refused always: an error in the settings, a violation record of the plan, a zone entered
    by the posted records (checked again here). Refused for the machine (simulation only allowed): EXAMPLE values,
    the rule off with no cone."""
    if not present(station):
        return None, None, [], []
    st, ol = settings(station), orientation_limits(station)
    errs = st["errors"] + ol["errors"]
    place = ("station", {"name": "enclosure" if st["errors"] else "tool_direction"})
    if errs:
        return ("not posted: the cell's enclosure or tool-direction data is not complete ({}): {}".format(
            len(errs), "; ".join(t for _, t in errs[:3])), place, [], [])
    why = records_axes_problem(getattr(ex, "records", None) or [])
    if why:
        return ("not posted: the cell's enclosure and tool-direction limits: " + why, None, [], [])
    recs = (((getattr(ex, "stats", None) or {}).get("limits") or {}).get("records") or [])
    viol = [r for r in recs if r.get("state") == "violation" and r.get("limit_kind") not in ("cone", "rule")]
    if viol:
        return ("not posted: {} enclosure or zone violation(s) in the plan, first: {}".format(
            len(viol), record_text(viol[0])), None, [], [])
    if st["zones"]:
        if robot is None:
            from .program import load_robot
            robot = load_robot(station.robot)
        zv = [r for r in check_zones(robot, ex.records, st) if r["state"] == "violation"]
        if zv:
            return ("not posted: {} posted motion(s) enter a zone, first: {}".format(len(zv), record_text(zv[0])),
                    None, [], [])
    sim = []
    exm = st["example"] + ol["example"]
    if exm:
        if not sim_ok:
            return ("not posted: the cell holds EXAMPLE values ({}); enter the cell's own (measured, drawing, "
                    "taught or from the controller), or post SIMULATION ONLY".format(", ".join(exm)),
                    ("station", {"name": "enclosure"}), [], [])
        sim.append("enclosure and tool-direction values other than EXAMPLE")
    if ol["cone_required"]:
        if not sim_ok:
            return ("not posted: the tool-upright rule is off for this cell and no cell tool-direction cone is entered "
                    "(a mirrored controller cone only narrows it); a cone is required. Enter it, or post SIMULATION "
                    "ONLY",("station", {"name": "tool_direction"}),
                    [], [])
        sim.append("tool-direction cone (the tool-upright rule is off)")
    head = list(ol["lines"])
    if st["obstacles"]:
        head.append("enclosure bodies: " + "; ".join("{} '{}' clearance {:g} mm ({})".format(
            o["type"], o["label"], o["clearance_mm"], o["source"]) for o in st["obstacles"]))
    if st["zones"]:
        head.append("zones (checked on the controller's tool model): " + "; ".join(
            "{} '{}' ({})".format(z["kind"], z["name"], z["source"]) for z in st["zones"]))
    return None, None, head, sim


def sheet_lines(station) -> List[str]:
    """Setup-sheet lines (studio.sheet): the rule's state, the cones, the bodies and zones, EXAMPLE values."""
    if not present(station):
        return []
    st, ol = settings(station), orientation_limits(station)
    out = ["- Tool-upright rule: " + ("ON" if ol["rule_on"] else "OFF (owner's reason: {})".format(
        ol["rule_off_reason"]))]
    out += ["- " + ln for ln in ol["lines"] if not ln.startswith("TOOL-UPRIGHT RULE OFF")]
    if ol["cone_required"]:
        out.append("- No tool-direction cone entered: SIMULATION ONLY")
    if st["obstacles"]:
        out.append("- Enclosure bodies: " + "; ".join("{} '{}' ({:g} mm, {})".format(
            o["type"], o["label"], o["clearance_mm"], o["source"]) for o in st["obstacles"]))
    if st["zones"]:
        out.append("- Zones: " + "; ".join("{} '{}'".format(z["kind"], z["name"]) for z in st["zones"]))
    if st["example"] + ol["example"]:
        out.append("- EXAMPLE values: {} (SIMULATION ONLY)".format(", ".join(st["example"] + ol["example"])))
    for code, text in st["errors"] + ol["errors"]:
        out.append("- NOT POSTABLE: " + text)
    return out
