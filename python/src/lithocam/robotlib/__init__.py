# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Robot library: industrial arms as data (descriptors), their URDFs and meshes fetched on demand.

A descriptor (`descriptors/<id>.json`, schema `schema.json`, "lithocam.robot/1") holds where the robot's URDF and
meshes come from (a GitHub repository at a fixed commit, every file with its size and git blob SHA-1), the licence
of the source package, the kinematic family read from the URDF chain (opw, ur or generic) with its geometric
parameters, the joint limits of the URDF, the controller family and the plug-in posts that write its programs
(lithocam.posts_compat), the controller base frame and a home pose. Descriptors are written by
python/tools/make_robot_library.py from the sources it lists; nothing in a descriptor is typed in by hand except
the source, the licence facts read from the source and the controller pairing.

Nothing of the robots is in this repository. `fetch(id)` downloads the descriptor's files into the user cache
(lithocam.statue.cache_dir()/robot_library/lithocam_robot_<id>/src, outside the repository), checks each file's size and git blob
SHA-1, and writes three files next to them:

  <id>.urdf             the source URDF with mesh paths made relative to it, a `world` root and a `tool0` frame
                        (added on the tip link when the source has none), ROS-only elements (gazebo, transmission,
                        ros2_control) dropped
  <id>.srdf             group `manipulator` (base link to tool0) and adjacent-link collision exclusions
  <id>_plugins.yaml     Tesseract kinematics plugins (KDL); lithocam.robot.Cell adds its closed-form IK itself

so `load_robot(id)` gives the studio's numpy model, `cell(id)` the Tesseract cell (collision meshes, convex hulls)
and `register(id)` makes the robot selectable in a studio station like a shipped cell.

Licences. Only descriptors whose source licence is permissive are fetched by default; a descriptor marked
"check licence" records where the model is but `fetch` refuses it unless allow_unclear=True (the user's own
decision). Nothing is redistributed by lithocam: the files come from their original repository.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.request
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
DESCRIPTORS = HERE / "descriptors"
SCHEMA_PATH = HERE / "schema.json"
RAW = "https://raw.githubusercontent.com/{owner}/{repo}/{commit}/{path}"

# Robots whose ranges and speeds no maker document confirms (maker_data.status "not verified";
# docs/ROBOT_DATA.md, "Open items for the owner"). Their values are the source URDF's. Loading one warns.
KNOWN_UNVERIFIED = {
    "fanuc_m6ib": "discontinued; no maker-hosted document found",
    "motoman_mh5": "no maker document on disk (the maker page is gone)",
    "staubli_tx90": "no maker document on disk (the maker site refuses scripted reads)",
    "cpr_mover6": "the maker's driver code only, no data sheet",
}
# Ranges left as the source wrote them: the joint's zero or direction against the maker drawing is not
# established, so the maker numbers are not written in (docs/ROBOT_DATA.md). Loading one of these robots warns.
UNSETTLED_RANGES = {
    "nachi_mz07": ("J2", "J3"),
    "comau_nj220_foundry": ("Joint_2", "Joint_3"),
    "comau_ns16hand": ("Joint_2",),
    "fanuc_lrmate200id": ("joint_3",),
}


class RobotDataWarning(UserWarning):
    """A library robot whose ranges or speeds no maker document confirms."""


def data_warnings(rid: str) -> List[str]:
    """What is not settled in library robot `rid`'s data against its maker's documents (empty when nothing)."""
    out = []
    if rid in KNOWN_UNVERIFIED:
        out.append("{}: ranges and speeds not verified against a maker document ({}); check them against the "
                   "robot's data sheet before posting (docs/ROBOT_DATA.md)".format(rid, KNOWN_UNVERIFIED[rid]))
    if rid in UNSETTLED_RANGES:
        out.append("{}: range of {} not settled (joint convention against the maker drawing not established); "
                   "check it on the robot before posting (docs/ROBOT_DATA.md)".format(
                       rid, ", ".join(UNSETTLED_RANGES[rid])))
    return out


def _warn_data(rid: str) -> None:
    import warnings
    for m in data_warnings(rid):
        warnings.warn(m, RobotDataWarning, stacklevel=3)

GetFn = Callable[[str], bytes]


# ---------------------------------------------------------------- descriptors and their validation
@lru_cache(maxsize=1)
def schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}


def _type_ok(v, t) -> bool:
    if t == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    if t == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    return isinstance(v, _TYPES[t])


def _check(v, s, path, errs):
    """The subset of JSON Schema the descriptor schema uses (type, enum, required, properties,
    additionalProperties, items, min/maxItems, minLength, minimum, maximum, pattern)."""
    t = s.get("type")
    if t is not None:
        ts = t if isinstance(t, list) else [t]
        if not any(_type_ok(v, x) for x in ts):
            errs.append("{}: {!r} is not {}".format(path or "/", v if not isinstance(v, (dict, list)) else type(v).__name__,
                                                   "/".join(ts)))
            return
    if "enum" in s and v not in s["enum"]:
        errs.append("{}: {!r} not in {}".format(path, v, s["enum"]))
    if isinstance(v, dict):
        for k in s.get("required", []):
            if k not in v:
                errs.append("{}: missing '{}'".format(path or "/", k))
        props = s.get("properties", {})
        ap = s.get("additionalProperties", True)
        for k, x in v.items():
            if k in props:
                _check(x, props[k], path + "/" + k, errs)
            elif ap is False:
                errs.append("{}: unknown key '{}'".format(path or "/", k))
            elif isinstance(ap, dict):
                _check(x, ap, path + "/" + k, errs)
    if isinstance(v, list):
        if len(v) < s.get("minItems", 0):
            errs.append("{}: fewer than {} items".format(path, s["minItems"]))
        if "maxItems" in s and len(v) > s["maxItems"]:
            errs.append("{}: more than {} items".format(path, s["maxItems"]))
        if "items" in s:
            for i, x in enumerate(v):
                _check(x, s["items"], "{}/{}".format(path, i), errs)
    if isinstance(v, str):
        if len(v) < s.get("minLength", 0):
            errs.append("{}: shorter than {}".format(path, s["minLength"]))
        if "pattern" in s and not re.search(s["pattern"], v):
            errs.append("{}: {!r} does not match {}".format(path, v, s["pattern"]))
    if _type_ok(v, "number"):
        if "minimum" in s and v < s["minimum"]:
            errs.append("{}: {} < {}".format(path, v, s["minimum"]))
        if "maximum" in s and v > s["maximum"]:
            errs.append("{}: {} > {}".format(path, v, s["maximum"]))


def validate(d: dict) -> List[str]:
    """Schema errors plus the cross-field rules: joint limits name the chain's joints in order, no speed is zero,
    home has one value per joint inside the limits, the URDF is among the files, the byte count is the files' sum,
    a "check licence" model is not marked redistributable, the posts exist."""
    errs: List[str] = []
    _check(d, schema(), "", errs)
    if errs:
        return errs
    names = [j["name"] for j in d["joint_limits"]]
    if names != d["kinematics"]["joints"]:
        errs.append("joint_limits names differ from kinematics.joints")
    if len(d["home"]) != len(names):
        errs.append("home has {} values for {} joints".format(len(d["home"]), len(names)))
    else:
        for q, j in zip(d["home"], d["joint_limits"]):
            if not j["lower"] - 1e-9 <= q <= j["upper"] + 1e-9:
                errs.append("home {} outside the limits of {}".format(q, j["name"]))
    for j in d["joint_limits"]:
        if j["lower"] >= j["upper"]:
            errs.append("{}: lower >= upper".format(j["name"]))
        if j["velocity"] is not None and j["velocity"] <= 0:
            errs.append("{}: velocity {} (a speed of zero or less is an error: give the maker's speed)".format(
                j["name"], j["velocity"]))
    m = d.get("maker_data")
    if m is not None and m.get("upstream_limits"):
        if [j["name"] for j in m["upstream_limits"]] != names:
            errs.append("maker_data.upstream_limits names differ from joint_limits")
    paths = [f["path"] for f in d["source"]["files"]]
    if d["source"]["urdf"] not in paths:
        errs.append("source.urdf is not among source.files")
    if len(set(paths)) != len(paths):
        errs.append("duplicate file paths")
    if sum(f["size"] for f in d["source"]["files"]) != d["source"]["bytes"]:
        errs.append("source.bytes is not the sum of the file sizes")
    if d["licence"]["status"] == "check licence" and d["licence"]["redistribute"]:
        errs.append("a 'check licence' model cannot be marked redistributable")
    if d.get("dof") is not None and d["dof"] != len(names):
        errs.append("dof differs from the number of joints")
    try:
        from .. import posts_compat
        known = set(posts_compat.names())
        for p in d["controller"]["posts"]:
            if known and p not in known:
                errs.append("unknown post '{}'".format(p))
    except Exception:  # noqa: BLE001  (posts_compat missing or broken: the posts are not checked)
        pass
    return errs


def ids() -> List[str]:
    return sorted(p.stem for p in DESCRIPTORS.glob("*.json"))


@lru_cache(maxsize=None)
def _load(rid: str) -> str:
    return (DESCRIPTORS / (rid + ".json")).read_text(encoding="utf-8")


def get(rid: str) -> dict:
    """The descriptor of library robot `rid` (a fresh dict)."""
    if not (DESCRIPTORS / (rid + ".json")).is_file():
        raise KeyError("unknown library robot '{}'; known: {}".format(rid, ", ".join(ids())))
    return json.loads(_load(rid))


def all_descriptors() -> Dict[str, dict]:
    return {r: get(r) for r in ids()}


def search(text: str = "", maker: str = "", dialect: str = "", payload_min: float = 0.0, reach_min: float = 0.0,
           permissive_only: bool = False) -> List[dict]:
    """Descriptors matching every given filter: `text` in id, name or maker; `maker` (case-insensitive equal);
    `dialect` a post id or native dialect; payload and reach at least the given values (kg, m)."""
    out = []
    t = text.lower().strip()
    for d in all_descriptors().values():
        if t and t not in (d["id"] + " " + d["name"] + " " + d["maker"]).lower():
            continue
        if maker and d["maker"].lower() != maker.lower():
            continue
        if dialect and dialect not in d["controller"]["posts"] and dialect != d["controller"].get("native"):
            continue
        if payload_min and (d.get("payload_kg") or 0) < payload_min:
            continue
        if reach_min and d.get("reach_m", 0) < reach_min:
            continue
        if permissive_only and d["licence"]["status"] != "permissive":
            continue
        out.append(d)
    return out


def makers() -> List[str]:
    return sorted({d["maker"] for d in all_descriptors().values()})


# ---------------------------------------------------------------- fetching
def git_blob_sha1(data: bytes) -> str:
    """git's object id of a file's content (what the repository tree lists for it)."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def cache_dir() -> Path:
    from ..statue import cache_dir as _c
    return _c() / "robot_library"


def robot_dir(rid: str) -> Path:
    """cache_dir()/lithocam_robot_<id>: the folder is a package of that name (package.xml) so that
    package://lithocam_robot_<id>/... resolves in Tesseract with the cache folder on TESSERACT_RESOURCE_PATH."""
    return cache_dir() / ("lithocam_robot_" + rid)


def raw_url(repo: str, commit: str, path: str) -> str:
    owner, name = repo.rstrip("/").split("/")[-2:]
    return RAW.format(owner=owner, repo=name, commit=commit, path=urllib.request.quote(path))


def http_get(url: str, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "lithocam"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def is_fetched(rid: str) -> bool:
    d = get(rid)
    root = robot_dir(rid)
    return (root / (rid + ".urdf")).is_file() and all(
        (root / "src" / f["path"]).is_file() and (root / "src" / f["path"]).stat().st_size == f["size"]
        for f in d["source"]["files"])


def fetch(rid: str, get_fn: Optional[GetFn] = None, progress: Optional[Callable[[int, int], None]] = None,
          allow_unclear: bool = False) -> Path:
    """Download (or reuse from the cache) every file of `rid` at the descriptor's commit, check size and git blob
    SHA-1, and write the normalised URDF, SRDF and plugin files. Returns the path of <id>.urdf. `get_fn(url)` replaces
    the HTTP reader (tests)."""
    d = get(rid)
    if d["licence"]["status"] != "permissive" and not allow_unclear:
        raise PermissionError("{}: licence is '{}' ({}); fetch it only after checking the licence yourself "
                              "(allow_unclear=True)".format(rid, d["licence"]["status"], d["licence"]["spdx"]))
    root = robot_dir(rid)
    repo_root = Path(__file__).resolve().parents[3]
    try:
        root.resolve().relative_to(repo_root)
        raise RuntimeError("the cache folder {} lies inside the repository; set LITHOCAM_DATA".format(root))
    except ValueError:
        pass
    get_fn = get_fn or http_get
    src = d["source"]
    total, done = src["bytes"], 0
    for f in src["files"]:
        dest = root / "src" / f["path"]
        ok = dest.is_file() and dest.stat().st_size == f["size"] and git_blob_sha1(dest.read_bytes()) == f["git_sha1"]
        if not ok:
            data = get_fn(raw_url(src["repo"], src["commit"], f["path"]))
            if len(data) != f["size"] or git_blob_sha1(data) != f["git_sha1"]:
                raise IOError("{}: {} differs from the descriptor (size {} vs {}, or git SHA-1)".format(
                    rid, f["path"], len(data), f["size"]))
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_name(dest.name + ".part")
            part.write_bytes(data)
            part.replace(dest)
        done += f["size"]
        if progress:
            progress(done, total)
    write_cell_files(d, root)
    return root / (rid + ".urdf")


# ---------------------------------------------------------------- normalised URDF, SRDF, plugins
DROP = ("gazebo", "transmission", "ros2_control")


def apply_joint_limits(root, limits: List[dict], tol: float = 1e-6) -> List[str]:
    """Write the descriptor's joint limits into the URDF tree `root` where they differ from the source by more than
    `tol` (rad, m, rad/s or m/s): the descriptor holds the maker's values (maker_data), the source URDF may not. A
    continuous joint given a range becomes revolute. A null velocity keeps the source's. Returns the joints changed."""
    by_name = {j.get("name"): j for j in root.findall("joint")}
    changed = []
    for e in limits:
        j = by_name.get(e["name"])
        if j is None:
            continue
        lim = j.find("limit")
        typ = j.get("type")
        src = {k: (float(lim.get(k)) if lim is not None and lim.get(k) not in (None, "") else None)
               for k in ("lower", "upper", "velocity")}
        want = {"lower": e["lower"], "upper": e["upper"], "velocity": e.get("velocity")}
        diff = [k for k in want if want[k] is not None and (src[k] is None or abs(src[k] - want[k]) > tol)]
        if typ == "continuous":
            diff = diff or ["lower", "upper"]
        if not diff:
            continue
        if lim is None:
            lim = ET.SubElement(j, "limit")
        if lim.get("effort") is None:
            lim.set("effort", "0")
        for k in diff:
            lim.set(k, repr(float(want[k])))
        if typ == "continuous":
            j.set("type", "revolute")
            for k in ("lower", "upper"):
                lim.set(k, repr(float(want[k])))
        changed.append(e["name"])
    return changed


def normalise_urdf(d: dict, text: str) -> str:
    """The source URDF as lithocam loads it: mesh URIs mapped to the fetched files (package://<package_name(id)>/
    src/<repository path>; the robot folder is that package, with a package.xml, for Tesseract's resource locator,
    and the studio loader resolves the same URI next to <id>.urdf), the descriptor's joint limits where they differ
    from the source (apply_joint_limits: the maker's values, see maker_data), a `world` root, a `tool0` frame,
    ROS-only elements removed, Tesseract's make_convex flag set."""
    root = ET.fromstring(text)
    pre = "package://{}/".format(package_name(d["id"]))
    uri_map = {f["uri"]: "src/" + f["path"] for f in d["source"]["files"] if f.get("uri")}
    for el in list(root):
        if el.tag in DROP:
            root.remove(el)
    paths = ["src/" + f["path"] for f in d["source"]["files"]]
    for m in root.iter("mesh"):
        fn = m.get("filename", "")
        hit = []
        if fn in uri_map:
            hit = [uri_map[fn]]
        elif fn.startswith("package://"):          # the same file under another spelling of its URI
            tail = "/" + fn[len("package://"):]
            hit = [p for p in paths if p.endswith(tail)] or \
                  [p for p in paths if p.endswith("/" + tail.split("/", 2)[-1])]
        else:                                       # a path written by $(find ...): match the repository path
            norm = fn.replace("\\", "/")
            hit = [p for p in paths if norm.endswith("/" + p[4:]) or norm == p[4:]]
        if hit:
            m.set("filename", pre + hit[0])
    apply_joint_limits(root, d.get("joint_limits") or [])
    links = {l.get("name") for l in root.findall("link")}
    kin = d["kinematics"]
    if "tool0" not in links:
        root.append(ET.fromstring('<link name="tool0"/>'))
        root.append(ET.fromstring('<joint name="{0}-tool0" type="fixed"><parent link="{0}"/><child link="tool0"/>'
                                  '<origin xyz="0 0 0" rpy="0 0 0"/></joint>'.format(kin["tip_link"])))
    children = {j.find("child").get("link") for j in root.findall("joint")}
    roots = [l.get("name") for l in root.findall("link") if l.get("name") not in children]
    if roots and roots[0] != "world" and "world" not in links:   # a source "world" below the base stays as it is
        root.insert(0, ET.fromstring('<link name="world"/>'))
        root.append(ET.fromstring('<joint name="world-{0}" type="fixed"><parent link="world"/><child link="{0}"/>'
                                  '<origin xyz="0 0 0" rpy="0 0 0"/></joint>'.format(roots[0])))
    root.set("name", d["id"])
    for k in [k for k in root.attrib if k.startswith("{")]:     # the source's own make_convex: set again below
        del root.attrib[k]
    body = ET.tostring(root, encoding="unicode")
    body = body.replace("<robot ", '<robot xmlns:tesseract="https://github.com/tesseract-robotics/tesseract" '
                        'tesseract:make_convex="true" ', 1)
    return '<?xml version="1.0"?>\n<!-- lithocam robot library: {} from {} @ {} ({}); licence {} -->\n{}\n'.format(
        d["name"], d["source"]["repo"], d["source"]["commit"][:12], d["source"]["urdf"], d["licence"]["spdx"], body)


PLUGINS = """kinematic_plugins:
  search_libraries:
    - tesseract_kinematics_kdl_factories
  fwd_kin_plugins:
    manipulator:
      default: KDLFwdKinChain
      plugins:
        KDLFwdKinChain:
          class: KDLFwdKinChainFactory
          config: {{base_link: {b}, tip_link: tool0}}
  inv_kin_plugins:
    manipulator:
      default: KDLInvKinChainLMA
      plugins:
        KDLInvKinChainLMA:
          class: KDLInvKinChainLMAFactory
          config: {{base_link: {b}, tip_link: tool0}}
"""

CONTACT = """contact_manager_plugins:
  search_libraries:
    - tesseract_collision_bullet_factories
    - tesseract_collision_fcl_factories
  discrete_plugins:
    default: BulletDiscreteBVHManager
    plugins:
      BulletDiscreteBVHManager:
        class: BulletDiscreteBVHManagerFactory
  continuous_plugins:
    default: BulletCastBVHManager
    plugins:
      BulletCastBVHManager:
        class: BulletCastBVHManagerFactory
"""


def package_name(rid: str) -> str:
    """The package name of a fetched robot's folder (cache_dir()/<id>, with a package.xml of that name)."""
    return "lithocam_robot_" + rid


def _uri(p: Path) -> str:
    return "package://{}/{}".format(p.parent.name, p.name)       # the robot folder is named as its package


def srdf_text(d: dict, urdf_text: str, plugins: Path, contact: Path) -> str:
    """Group `manipulator` and collision exclusions, from the normalised URDF: links joined by fixed joints form one
    rigid body and are never checked against each other; bodies joined by a moving joint, or one body apart (as in
    cells/make_cells.py), are not checked either. Every other pair is."""
    root = ET.fromstring(urdf_text)
    joints = [(j.find("parent").get("link"), j.find("child").get("link"), j.get("type")) for j in root.findall("joint")]
    body = {l.get("name"): l.get("name") for l in root.findall("link")}

    def find(x):
        while body[x] != x:
            body[x] = body[body[x]]
            x = body[x]
        return x
    for p, c, t in joints:
        if t == "fixed" and p in body and c in body:
            body[find(c)] = find(p)
    groups: Dict[str, List[str]] = {}
    for l in body:
        groups.setdefault(find(l), []).append(l)
    gpar = {find(c): find(p) for p, c, t in joints if t != "fixed" and p in body and c in body}
    gpairs = set()
    for c, p in gpar.items():
        gpairs.add((c, p))
        if p in gpar:
            gpairs.add((c, gpar[p]))
    pairs = set()
    for g in groups.values():
        pairs |= {tuple(sorted((a, b))) for a in g for b in g if a < b}
    for a, b in gpairs:
        pairs |= {tuple(sorted((x, y))) for x in groups[a] for y in groups[b]}
    rows = "".join('  <disable_collisions link1="{}" link2="{}" reason="Adjacent"/>\n'.format(a, b)
                   for a, b in sorted(pairs))
    return ('<?xml version="1.0"?>\n<robot name="{}">\n  <group name="manipulator"><chain base_link="{}" '
            'tip_link="tool0"/></group>\n  <kinematics_plugin_config filename="{}"/>\n'
            '  <contact_managers_plugin_config filename="{}"/>\n{}</robot>\n').format(
        d["id"], d["kinematics"]["base_link"], _uri(plugins), _uri(contact), rows)


def source_urdf_text(d: dict, src_root: Path) -> str:
    """The source URDF text: the file itself, or the expansion of its xacro (lithocam.robotlib.xacro_lite) with
    the descriptor's package map and args."""
    p = src_root / d["source"]["urdf"]
    if d["source"].get("xacro"):
        from .xacro_lite import expand
        x = d["source"]["xacro"]
        return expand(p, {k: src_root / v for k, v in x["packages"].items()}, x.get("args"))
    return p.read_text(encoding="utf-8", errors="replace")


LIMITS_STAMP = "{}.joint_limits.json"     # the descriptor limits the cached <id>.urdf was written with


def _limits_stamp(d: dict) -> str:
    return json.dumps(d["joint_limits"], sort_keys=True)


def write_cell_files(d: dict, root: Path) -> Path:
    rid = d["id"]
    text = source_urdf_text(d, root / "src")
    urdf = normalise_urdf(d, text)
    (root / (rid + ".urdf")).write_text(urdf, encoding="utf-8")
    (root / LIMITS_STAMP.format(rid)).write_text(_limits_stamp(d), encoding="utf-8")
    plugins, contact = root / (rid + "_plugins.yaml"), root / "contact_manager_plugins.yaml"
    plugins.write_text(PLUGINS.format(b=d["kinematics"]["base_link"]), encoding="utf-8")
    contact.write_text(CONTACT, encoding="utf-8")
    (root / (rid + ".srdf")).write_text(srdf_text(d, urdf, plugins, contact), encoding="utf-8")
    (root / "package.xml").write_text(
        '<?xml version="1.0"?>\n<package format="3">\n  <name>{}</name>\n  <version>0.0.0</version>\n'
        '  <description>{} fetched by the lithocam robot library (see SOURCE.txt)</description>\n'
        '  <maintainer email="none@example.com">none</maintainer>\n  <license>{}</license>\n</package>\n'.format(
            package_name(rid), d["name"], d["licence"]["spdx"]), encoding="utf-8")
    (root / "SOURCE.txt").write_text(
        "{}\nfrom {} at commit {}\nURDF {}\nlicence {} ({}); package.xml: {}; licence file: {}\n{}\n".format(
            d["name"], d["source"]["repo"], d["source"]["commit"], d["source"]["urdf"], d["licence"]["spdx"],
            d["licence"]["status"], d["licence"]["package_xml"], d["licence"]["licence_file"],
            d["licence"].get("mesh_notice", "")), encoding="utf-8")
    return root / (rid + ".urdf")


# ---------------------------------------------------------------- models
def urdf_path(rid: str) -> Path:
    """The fetched robot's normalised URDF. When the descriptor's joint limits changed since it was written (a
    maker data correction), the cell files are written again from the cached source files first."""
    p = robot_dir(rid) / (rid + ".urdf")
    if not p.is_file():
        raise FileNotFoundError("{} is not fetched; call lithocam.robotlib.fetch('{}')".format(rid, rid))
    d = get(rid)
    stamp = robot_dir(rid) / LIMITS_STAMP.format(rid)
    if not stamp.is_file() or stamp.read_text(encoding="utf-8") != _limits_stamp(d):
        write_cell_files(d, robot_dir(rid))
    return p


def load_robot(rid: str, fetch_missing: bool = False):
    """The studio's numpy model (lithocam.studio.kinematics.Robot) of a library robot, tcp link tool0."""
    from ..studio.kinematics import load_urdf
    _warn_data(rid)
    if fetch_missing and not is_fetched(rid):
        fetch(rid)
    return load_urdf(urdf_path(rid), "tool0")


def cell(rid: str):
    """The Tesseract cell (lithocam.robot.Cell) of a fetched library robot: collision meshes as convex hulls,
    KDL kinematics plus lithocam's closed-form IK for opw and ur chains. Needs tesseract-robotics."""
    import os
    _warn_data(rid)
    urdf_path(rid)
    paths = os.environ.get("TESSERACT_RESOURCE_PATH", "")
    if str(cache_dir()) not in paths.split(os.pathsep):        # package://lithocam_robot_<id>/ resolves here
        from .. import robot as _r                               # (importing it sets its own default first)
        os.environ["TESSERACT_RESOURCE_PATH"] = os.pathsep.join(
            p for p in (os.environ.get("TESSERACT_RESOURCE_PATH", ""), str(cache_dir())) if p)
    from .. import robot
    return robot.Cell(rid, cells_dir=robot_dir(rid))


def ik_family(robot) -> Tuple[str, object]:
    """("opw" | "ur" | "generic", the closed-form solver or None), decided from the URDF chain itself
    (lithocam.studio.analytic_ik), not from the robot's name."""
    from ..studio import analytic_ik
    if robot.dof != 6:
        return "generic", None
    try:
        ik = analytic_ik.AnalyticIK(robot)
    except analytic_ik.NotAnalytic:
        return "generic", None
    return ik.kind, ik


def solve(robot, target, seed) -> Tuple[object, bool]:
    """IK of the TCP pose `target`: the closed form when the chain has one (all branches, nearest to `seed`),
    else damped least squares from `seed` (lithocam.studio.kinematics.Robot.solve_pose)."""
    return robot.solve_pose(target, seed)


def register(rid: str, fetch_missing: bool = False) -> str:
    """Make library robot `rid` selectable in a studio station: program.ROBOTS, HOME and POST_OPTIONS get an entry
    (the URDF path is absolute, so program.load_robot finds it in the cache). The station's native dialect is the
    descriptor's (urscript, krl, rapid) or else its default plug-in post. Returns the station robot name."""
    from ..studio import program
    d = get(rid)
    _warn_data(rid)
    if fetch_missing and not is_fetched(rid):
        fetch(rid)
    path = urdf_path(rid)
    dialect = d["controller"].get("native") or d["controller"].get("default_post") or \
        (d["controller"]["posts"][0] if d["controller"]["posts"] else "")
    program.ROBOTS[rid] = (d["name"], str(path), dialect)
    program.HOME[rid] = list(d["home"])
    program.POST_OPTIONS.setdefault(rid, {})
    return rid


def lint_robot(rid: str):
    """Linter findings (lithocam.robotlib.lint) of a fetched robot's normalised URDF."""
    import importlib
    return importlib.import_module(__name__ + ".lint").lint_file(urdf_path(rid))


# ---------------------------------------------------------------- quantities read from a URDF chain
def _axes(robot, q=None):
    import numpy as np
    q = np.zeros(robot.dof) if q is None else np.asarray(q, float)
    tf = robot.link_transforms(q)
    w, p = [], []
    for j in robot.active:
        F = tf[j.parent] @ j.origin
        a = F[:3, :3] @ (np.asarray(j.axis, float) / np.linalg.norm(j.axis))
        w.append(a / np.linalg.norm(a))
        p.append(F[:3, 3].copy())
    return np.array(w), np.array(p), tf[robot.tcp_link]


def _closest(p1, w1, p2, w2):
    """Closest point between two lines (midpoint) and their distance."""
    import numpy as np
    n = np.cross(w1, w2)
    if np.linalg.norm(n) < 1e-12:
        d = p2 - p1
        return p1, float(np.linalg.norm(d - (d @ w1) * w1))
    A = np.array([[w1 @ w1, -(w1 @ w2)], [w1 @ w2, -(w2 @ w2)]])
    b = np.array([(p2 - p1) @ w1, (p2 - p1) @ w2])
    s, t = np.linalg.solve(A, b)
    a, c = p1 + s * w1, p2 + t * w2
    return (a + c) / 2, float(np.linalg.norm(a - c))


def _perp_dist(p1, p2, w):
    """Distance between parallel lines through p1 and p2 with direction w."""
    import numpy as np
    d = p2 - p1
    return float(np.linalg.norm(d - (d @ w) * w))


def kin_params(robot, family: str) -> Dict[str, float]:
    """Geometric parameters of the chain at the URDF zero pose (metres, magnitudes; signs and joint offsets are the
    closed-form solver's business, read from the chain):
    opw  a1 shoulder offset, a2 elbow offset, b lateral offset, c1 shoulder height, c2 upper arm, c3 forearm,
         c4 wrist to tool0 (Brandstoetter et al. 2014)
    ur   d1 shoulder height, a2 upper arm, a3 forearm, d4 lateral offset, d5 wrist 1 to wrist 2, d6 wrist 2 to tool0
         (the UR DH parameter names)."""
    import numpy as np
    w, p, T = _axes(robot)
    o = robot.link_transforms(np.zeros(robot.dof))[robot.active[0].parent][:3, 3]
    r = lambda v: round(float(v), 6)   # noqa: E731
    if family == "opw":
        W, _ = _closest(p[3], w[3], p[4], w[4])
        n12 = np.cross(w[0], w[1])
        n12 /= np.linalg.norm(n12)
        P2, _ = _closest(p[0], w[0], p[1], w[1])
        v = W - p[2]
        v = v - (v @ w[1]) * w[1]
        return {"a1": r(abs((p[1] - p[0]) @ n12)), "a2": r(np.linalg.norm(v - (v @ w[3]) * w[3])),
                "b": r(abs((W - p[0]) @ w[1])), "c1": r(abs((P2 - o) @ w[0])),
                "c2": r(_perp_dist(p[1], p[2], w[1])), "c3": r(abs(v @ w[3])), "c4": r(abs((T[:3, 3] - W) @ w[5]))}
    if family == "ur":
        P45, _ = _closest(p[3], w[3], p[4], w[4])
        P56, _ = _closest(p[4], w[4], p[5], w[5])
        return {"d1": r(abs((p[1] - o) @ w[0])), "a2": r(_perp_dist(p[1], p[2], w[1])),
                "a3": r(_perp_dist(p[2], p[3], w[1])), "d4": r(abs((P45 - p[0]) @ w[1])),
                "d5": r(np.linalg.norm(P56 - P45)), "d6": r(abs((T[:3, 3] - P56) @ w[5]))}
    return {}


def wrist_point(robot, q, family: str):
    """The point whose distance from axis 1 defines the reach: the wrist centre (opw), the wrist 2/3 axis
    intersection (ur), tool0 otherwise."""
    w, p, T = _axes(robot, q)
    if family == "opw":
        return _closest(p[3], w[3], p[4], w[4])[0]
    if family == "ur":
        return _closest(p[4], w[4], p[5], w[5])[0]
    return T[:3, 3]


def reach(robot, family: str, n: int = 61) -> float:
    """Largest distance of the wrist point from axis 1 over the joint 2 and 3 ranges (other joints at zero; the
    other joints of a 7-axis arm are left at zero too): the vendors' working-envelope reach for spherical-wrist
    arms."""
    import numpy as np
    lo, hi = robot.lower, robot.upper
    w0, p0, _ = _axes(robot)
    best = 0.0
    for a in np.linspace(max(lo[1], -math.pi), min(hi[1], math.pi), n):
        for b in np.linspace(max(lo[2], -math.pi), min(hi[2], math.pi), n):
            q = np.zeros(robot.dof)
            q[1], q[2] = a, b
            x = wrist_point(robot, q, family) - p0[0]
            best = max(best, float(np.linalg.norm(x - (x @ w0[0]) * w0[0])))
    return best


def home_pose(robot, family: str) -> List[float]:
    """A home pose read from the chain: upper arm vertical (joint 2 at the quarter turn that points it up),
    forearm level and forward (joint 3 likewise), wrist bent 30 degrees off the singularity (joint 5); for the UR
    chain the ur_description home [0, -90, 90, -90, -90, 0] deg. Each choice stays inside the limits; for arms with
    other than 6 axes, joint 4 is bent 60 degrees and the second-to-last joint 30 degrees."""
    import numpy as np
    lo, hi = robot.lower, robot.upper
    q = np.clip(np.zeros(robot.dof), lo, hi)
    ok = lambda v: bool(np.all(v >= lo - 1e-12) and np.all(v <= hi + 1e-12))   # noqa: E731
    if family == "ur":
        h = np.array([0.0, -math.pi / 2, math.pi / 2, -math.pi / 2, -math.pi / 2, 0.0])
        if ok(h):
            return [round(float(x), 6) for x in h]
    if robot.dof == 6:
        quarter = [0.0, math.pi / 2, -math.pi / 2, math.pi, -math.pi]
        best = None
        for a in quarter:
            v = q.copy()
            v[1] = a
            if not ok(v):
                continue
            w, p, _ = _axes(robot, v)
            u = p[2] - p[1]
            if np.linalg.norm(u) < 1e-9:
                continue
            s = u[2] / np.linalg.norm(u)
            if best is None or s > best[0] + 1e-9:
                best = (s, a)
        if best:
            q[1] = best[1]
        best = None
        for b in quarter:
            v = q.copy()
            v[2] = b
            if not ok(v):
                continue
            x = wrist_point(robot, v, "opw" if family == "opw" else "generic") - _axes(robot, v)[1][2]
            if np.linalg.norm(x) < 1e-9:
                continue
            x = x / np.linalg.norm(x)
            score = -abs(x[2]) + 0.5 * x[0]
            if best is None or score > best[0] + 1e-9:
                best = (score, b)
        if best:
            q[2] = best[1]
        for a5 in (math.radians(30), -math.radians(30)):
            v = q.copy()
            v[4] = a5
            if ok(v):
                q = v
                break
    else:
        for k, ang in ((3, math.radians(60)), (robot.dof - 2, math.radians(30))):
            for s in (1, -1):
                v = q.copy()
                v[k] = s * ang
                if ok(v) and robot.tcp(v)[2, 3] > 0:
                    q = v
                    break
    return [round(float(x), 6) for x in q]


def controller_base(robot, link: str = "base"):
    """The REP-199 `base` frame (the controller's base frame) in the URDF base_link frame, or None."""
    import numpy as np
    tf = robot.link_transforms(np.zeros(robot.dof))
    if link not in tf or robot.active[0].parent not in tf:
        return None
    M = np.linalg.inv(tf[robot.active[0].parent]) @ tf[link]
    return [[round(float(x), 9) for x in row] for row in M]
