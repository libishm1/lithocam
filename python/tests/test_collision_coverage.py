# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Collision coverage audit (2026-11-17): every moving body against every obstacle, in every shipped cell.

The owner's rule: no contact, ever, with the table, the turntable, the wire or bow, or the robot itself; a coarser
simulation may never relax it. For each pair that must be checked this file places the two bodies in contact and
asserts the planner refuses the pose (the single check, the batched check, and the check with the distance-field
prefilter off), then places them 3 mm apart and asserts the pose passes (a near miss). Pairs that must be checked
but are not are marked xfail(strict=True) with the reason, so a fix turns them into a failure that asks for the
marker to go. The matrix and its reading are in COVERAGE_MATRIX.md of the audit (outputs/2026-11-17/end_effector).

How a pair is placed. The robot holds its home pose. The obstacle (an 8 mm probe of the obstacle's own kind: the part
as convex pieces, the fixed turntable box, the E1 turntable disc, the part on the E1 table) is put at a point inside
the body for contact. For the near miss it is sphere-traced in from outside along a direction where the body is the
first thing it meets, until the closest checked pair is that body at 3 mm (Tesseract's own distances). Obstacle size
does not decide whether a pair is checked; the allowed-collision matrix, the enabled flags and the active links do.
"""
from __future__ import annotations

import itertools
import math
import re
import shutil

import numpy as np
import pytest

tesseract = pytest.importorskip("tesseract_robotics")

from lithocam.studio import planner, program, spindles  # noqa: E402
from needs_core import needs_core  # noqa: E402

CELLS_ALL = ["ur10e", "kr120", "kr480_r3330_mt", "kr500_r2830_mt", "irb6700"]
E1_CELLS = CELLS_ALL[1:]                 # the UR10e has no external axis (program.table_validation refuses e1)
GAP_M = 0.003                            # near-miss clearance
PROBE_M = 0.008                          # probe obstacle edge / diameter (below the smallest body, the shank)
MESH_PROBE_M = 0.006                     # triangle-mesh part probe edge (smaller than every body)
E1_PART_Z_M = 0.30                       # the part probe sits this far above the E1 table link (away from the disc)


class _T:
    """A tool record with the fields studio.spindles reads (as tests/test_collision_shank.py)."""

    def __init__(self, **kw):
        self.id, self.kind = kw.pop("id", "T1"), kw.pop("kind", "FlatEndMill")
        for k in ("diameter", "flute_length", "shank_diameter", "stickout", "holder_diameter", "holder_length",
                  "neck_diameter", "kerf", "bore_diameter"):
            setattr(self, k, float(kw.pop(k, 0.0)))
        assert not kw


# 12 mm end mill, 30 mm flutes, 45 mm stickout, 30 x 25 mm holder: shank and holder (cutter_body), flutes (cutter_tip)
TOOL = _T(diameter=12, flute_length=30, shank_diameter=12, stickout=45, holder_diameter=30, holder_length=25)


# ----------------------------------------------------------------------------- scene helpers
def _cube_obj(path, centre_mm=(0.0, 0.0, 0.0), edge_mm=PROBE_M * 1000):
    c, h = np.asarray(centre_mm, float), edge_mm / 2
    V = [c + [x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)]
    with open(path, "w", encoding="ascii") as f:
        f.write("o probe\n" + "".join("v {} {} {}\n".format(*v) for v in V))
        f.write("f 1 2 3\nf 1 3 4\nf 1 4 5\nf 1 5 6\nf 1 6 7\nf 1 7 8\n")


def _cube_stl(path, edge_mm=PROBE_M * 1000):
    h = edge_mm / 2
    P = np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)])
    F = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4),
         (1, 5, 7), (1, 7, 3)]
    with open(path, "w", encoding="ascii") as f:
        f.write("solid probe\n")
        for a, b, c in F:
            n = np.cross(P[b] - P[a], P[c] - P[a])
            n = n / np.linalg.norm(n)
            f.write("facet normal {} {} {}\nouter loop\n".format(*n))
            for i in (a, b, c):
                f.write("vertex {} {} {}\n".format(*P[i]))
            f.write("endloop\nendfacet\n")
        f.write("endsolid probe\n")


def _iso(T):
    from lithocam.robot import _iso as iso
    return iso(T)


_BACKENDS: dict = {}


def _backend(robot: str, kind: str, tmp_factory):
    """One CellBackend per (robot, kind), shared by the tests (each test sets the mode, the cutter and the obstacle
    placement it needs). kind: "fixed" (part as convex pieces with the prefilter, fixed turntable box), "mesh" (part as
    a triangle mesh STL), "e1_table" (E1 turntable disc, no part), "e1_part" (E1 turntable with the part on it)."""
    key = (robot, kind)
    if key in _BACKENDS:
        return _BACKENDS[key]
    from lithocam.studio.core import lc
    d = tmp_factory.mktemp("cov_{}_{}".format(robot, kind))
    st = program.Station(robot=robot)
    sp = st.spindle_model()
    if sp.tcp_flange is not None:       # a Q-LAB preset (LITHOCAM_QLAB set): the matrix uses the coaxial example stack
        sp = spindles.PRESETS["kr120_example"]
    tt = {"diameter": PROBE_M, "height": PROBE_M}
    if kind == "fixed":
        if not hasattr(lc, "build_part_field"):
            pytest.skip("core without build_part_field (prefilter)")
        obj = str(d / "probe.obj")
        _cube_obj(obj)
        be = planner.CellBackend(robot, program.CELLS, sp, obj, np.eye(4), tt, part_convex=True, prefilter=True)
        assert be.cell.part_field is not None
    elif kind == "mesh":
        stl = str(d / "probe.stl")
        _cube_stl(stl, MESH_PROBE_M * 1000)   # a triangle mesh reports surface crossings only: smaller than
        #                                       the bodies, so its surface lies inside the body it is put in
        be = planner.CellBackend(robot, program.CELLS, sp, stl, np.eye(4), None)
    elif kind == "e1_table":
        be = planner.CellBackend(robot, program.CELLS, sp, "", np.eye(4), dict(tt, driven="e1"))
    elif kind == "e1_part":
        obj = str(d / "probe.obj")
        _cube_obj(obj, (0.0, 0.0, E1_PART_Z_M * 1000))
        be = planner.CellBackend(robot, program.CELLS, sp, obj, np.eye(4), dict(tt, driven="e1"), part_convex=True,
                                 prefilter=False)
    else:
        raise ValueError(kind)
    _BACKENDS[key] = be
    return be


# obstacle name -> (backend kind, joint moved to place it, links of the obstacle, the probe centre in the joint frame)
OBSTACLES = {
    "part": ("fixed", "part_joint", ("part",), (0.0, 0.0, 0.0)),
    "part_mesh": ("mesh", "part_joint", ("part",), (0.0, 0.0, 0.0)),
    "turntable": ("fixed", "turntable_joint", ("turntable",), (0.0, 0.0, 0.0)),
    "turntable_e1": ("e1_table", "turntable_e1", ("turntable_e1_link",), (0.0, 0.0, -PROBE_M / 2 - 0.002)),
    "part_on_e1": ("e1_part", "turntable_e1", ("part", "turntable_e1_link"), (0.0, 0.0, E1_PART_Z_M)),
}


def _set_mode(be, mode: str):
    be.set_tool_mode(mode)
    if mode == "spindle":
        be.set_cutter(TOOL)
    else:
        be.set_cutter(None)


def _state(be, q):
    cell = be.cell
    if cell._mgr is None:
        cell.in_collision(q, ext=[0.0] if be.table_axis else None)
    if be.table_axis:
        cell._solver.setState(cell.joint_names + cell.ext_joints, np.concatenate([q, [0.0]]))
    else:
        cell._solver.setState(cell.joint_names, np.asarray(q, float))
    return cell._solver.getState()


def _query_mgr(be, margin):
    from tesseract_robotics.tesseract_common import CollisionMarginData
    m = be.cell.env.getDiscreteContactManager()
    m.setActiveCollisionObjects(be.cell.env.getActiveLinkNames())
    m.setCollisionMarginData(CollisionMarginData(margin))
    return m


def _pairs(mgr, transforms) -> dict:
    """{(link a, link b) sorted: distance m} of every checked pair within the manager's margin."""
    from tesseract_robotics.tesseract_collision import (ContactRequest, ContactResultMap, ContactResultVector,
                                                        ContactTestType_ALL)
    mgr.setCollisionObjectsTransform(transforms)
    res = ContactResultMap()
    mgr.contactTest(res, ContactRequest(ContactTestType_ALL))
    vec = ContactResultVector()
    res.flattenMoveResults(vec)
    out = {}
    for i in range(len(vec)):
        k = tuple(sorted((str(vec[i].link_names[0]), str(vec[i].link_names[1]))))
        out[k] = min(out.get(k, math.inf), float(vec[i].distance))
    return out


def _move_obstacle(be, joint, T):
    from tesseract_robotics.tesseract_environment import ChangeJointOriginCommand
    assert be.cell.env.applyCommand(ChangeJointOriginCommand(joint, _iso(T)))
    be.cell._mgr = None
    if hasattr(be, "_placed"):
        be._placed = None


_CENTRES: dict = {}


def _body_point(be, q, link) -> np.ndarray:
    """A point inside link's collision geometry at q (world, m): the centre of its chosen shape (the spindle body, the
    shank of the cutter, the cutting end of the cutter, the mean of a mesh hull's vertices, a primitive's centre)."""
    st = _state(be, q)
    L = np.asarray(st.link_transforms[link].matrix())
    col = be.cell.env.getLink(link).collision
    n = len(col)
    pick = {"spindle": 1 if n > 1 else 0, "cutter_body": n - 1, "cutter_tip": 0}.get(link, 0)
    C = col[pick]
    O = np.asarray(C.origin.matrix())
    key = (id(be), link, pick)
    if key not in _CENTRES:
        try:
            Vs = C.geometry.getVertices()                     # index it: iterating yields raw SWIG pointers
            V = np.array([np.asarray(Vs[i], float).ravel() for i in range(len(Vs))])
            _CENTRES[key] = V.mean(axis=0)
        except Exception:  # noqa: BLE001 - a primitive (no vertices): its centre is the origin
            _CENTRES[key] = np.zeros(3)
    local = _CENTRES[key]
    return (L @ O @ np.r_[local, 1.0])[:3]


def _obstacle_T(p, centre):
    T = np.eye(4)
    T[:3, 3] = np.asarray(p, float) - np.asarray(centre, float)
    return T


def _directions():
    out = []
    for v in itertools.product((-1, 0, 1), repeat=3):
        if any(v):
            out.append(np.asarray(v, float) / np.linalg.norm(v))
    return out


def _trace_near(be, q, body, obstacle, gap=GAP_M):
    """Obstacle placement with the closest checked pair = (body, obstacle link) at gap..gap+1 mm and every other
    checked pair farther, or None. Sphere tracing from 1.5 m out along each of 26 directions, nearest-first to the
    direction away from the robot base."""
    _, joint, olinks, centre = OBSTACLES[obstacle]
    p = _body_point(be, q, body)
    st = _state(be, q)
    tf = st.link_transforms
    mgr = _query_mgr(be, 0.5)
    dirs = sorted(_directions(), key=lambda d: -float(d @ (p / (np.linalg.norm(p) + 1e-12))))
    Lk = np.asarray(st.link_transforms[body].matrix())[:3, :3]   # and square to the link's z (a shank, a bow arm)
    dirs += [Lk @ [math.cos(a), math.sin(a), 0.0] for a in np.radians(np.arange(0, 360, 30))]
    rel = {}
    for ol in olinks:   # obstacle link transforms relative to the moved joint's origin
        J = np.asarray(st.link_transforms[ol].matrix())
        rel[ol] = J
    # the joint origin now: for fixed links the link frame is the joint origin; on the E1 table both links sit at it
    origin_now = np.asarray(st.link_transforms[olinks[-1] if obstacle == "part_on_e1" else olinks[0]].matrix())
    for d in dirs:
        x = p + d * 1.5
        for _ in range(200):
            T = _obstacle_T(x, centre)
            M = {}
            for ol in olinks:
                M[ol] = T @ np.linalg.inv(origin_now) @ rel[ol]
            for ol, Mi in M.items():
                mgr.setCollisionObjectsTransform(ol, _iso(Mi))
            from tesseract_robotics.tesseract_collision import (ContactRequest, ContactResultMap,
                                                                ContactResultVector, ContactTestType_ALL)
            for name in be.cell.env.getActiveLinkNames():
                if str(name) not in olinks:
                    mgr.setCollisionObjectsTransform(str(name), tf[str(name)])
            res = ContactResultMap()
            mgr.contactTest(res, ContactRequest(ContactTestType_ALL))
            vec = ContactResultVector()
            res.flattenMoveResults(vec)
            ds = {}
            for i in range(len(vec)):
                a, b = str(vec[i].link_names[0]), str(vec[i].link_names[1])
                if (a in olinks) == (b in olinks):
                    continue
                other = b if a in olinks else a
                ds[other] = min(ds.get(other, math.inf), float(vec[i].distance))
            if not ds:
                x = x - d * 0.4
                if float((x - p) @ d) < 0:
                    break
                continue
            near = min(ds, key=ds.get)
            dm = ds[near]
            if dm < gap - 1e-4 or (near != body and dm <= gap + 1e-3):
                break                    # something else (or the body, too deep) is in the way along this ray
            if near == body and dm <= gap + 1e-3:
                others = [v for k, v in ds.items() if k != body]
                if not others or min(others) > gap:
                    return T, dm
                break
            x = x - d * (dm - gap)
            if float((x - p) @ d) < 0:
                break
    return None


def _refused(be, q):
    """The planner's answers at q: single check (prefilter as configured), batched check, and the single check
    with LITHOCAM_COLLISION_FIELD=0 (no prefilter). All three must agree for a pair to count as checked."""
    import os
    e = [0.0] if be.table_axis else None
    be.cell._mgr = None
    a = bool(be.in_collision(q))
    be.cell._mgr = None
    b = bool(planner.collides_many(be, np.asarray([q], float), None if e is None else np.asarray(e))[0])
    old = os.environ.get("LITHOCAM_COLLISION_FIELD")
    os.environ["LITHOCAM_COLLISION_FIELD"] = "0"
    try:
        be.cell._mgr = None
        c = bool(be.in_collision(q))
    finally:
        if old is None:
            os.environ.pop("LITHOCAM_COLLISION_FIELD", None)
        else:
            os.environ["LITHOCAM_COLLISION_FIELD"] = old
        be.cell._mgr = None
    return a, b, c


ROBOT_LINKS = {"ur10e": ["shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link",
                         "wrist_3_link"]}
for _r in CELLS_ALL[1:]:
    ROBOT_LINKS[_r] = ["link_1", "link_2", "link_3", "link_4", "link_5", "link_6"]
BOW_LINKS = ["wiresaw_plate", "wiresaw_beam", "wiresaw_arm_a", "wiresaw_arm_b", "wiresaw_pulley_a",
             "wiresaw_pulley_b", "wiresaw_motor", "wiresaw_wire"]      # the wire: a body since round 2
TOOL_LINKS = ["spindle", "cutter_body"]           # cutter_tip: against the part allowed, the rest checked


def _cases():
    out = []
    for robot in CELLS_ALL:
        obs = ["part", "turntable"] + (["turntable_e1", "part_on_e1"] if robot in E1_CELLS else [])
        for o in obs:
            for b in ROBOT_LINKS[robot] + TOOL_LINKS:
                out.append((robot, "spindle", b, o))
            if o != "part" and o != "part_on_e1":
                out.append((robot, "spindle", "cutter_tip", o))
            for b in BOW_LINKS:
                if b == "wiresaw_wire" and o in ("part", "part_on_e1"):
                    continue                            # the wire in the part is the cut (test_wire_through_part)
                out.append((robot, "wire", b, o))
        out.append((robot, "spindle", "spindle", "part_mesh"))
        out.append((robot, "spindle", "cutter_body", "part_mesh"))
    return out


CASES = _cases()


def _setup(case, tmp_path_factory):
    robot, mode, body, obstacle = case
    kind = OBSTACLES[obstacle][0]
    be = _backend(robot, kind, tmp_path_factory)
    _set_mode(be, mode)
    q = np.asarray(program.HOME[robot], float)
    if be.table_axis:
        be.e1 = 0.0
    far = np.eye(4)
    far[:3, 3] = [50.0, 50.0, 50.0]
    names = {str(n) for n in be.cell.env.getJointNames()}
    if kind == "e1_part":
        _move_obstacle(be, "part_joint", np.eye(4))     # the part's mount on the E1 table (never moved by a test)
    for j in ("turntable_e1",) if kind.startswith("e1") else ("part_joint", "turntable_joint"):
        if j in names:                                  # park every obstacle; the test places its own
            _move_obstacle(be, j, far)
    return be, q


@needs_core
@pytest.mark.parametrize("case", CASES, ids=["-".join(c) for c in CASES])
def test_contact_refused(case, tmp_path_factory):
    robot, mode, body, obstacle = case
    be, q = _setup(case, tmp_path_factory)
    _, joint, olinks, centre = OBSTACLES[obstacle]
    p = _body_point(be, q, body)
    _move_obstacle(be, joint, _obstacle_T(p, centre))
    st = _state(be, q)
    pairs = _pairs(_query_mgr(be, 0.0), st.link_transforms)
    hit = [k for k, v in pairs.items() if body in k and set(k) & set(olinks) and v < 0]
    assert hit, "{} at {} is not a checked contact pair: {}".format(body, obstacle, pairs)
    assert _refused(be, q) == (True, True, True)


# The KR 480 and KR 500 cells refuse every pose: their primitive link_3 box and link_6 cylinder overlap in all of
# 2000 seeded samples within the joint limits (2026-11-17 audit), and that pair is not excluded. Their obstacle pairs
# are checked (test_contact_refused finds each pair in the contact list) but no near miss can pass. Round 2: better
# shapes need the arms' own geometry, which is in neither the repository nor the robot library (only the unlicensed
# Q-LAB clone holds KR 500 link meshes, and nothing for the KR 480); the owner's ruling is needed.
ALWAYS_REFUSED = {"kr480_r3330_mt", "kr500_r2830_mt"}
_NEAR = [pytest.param(c, marks=pytest.mark.xfail(strict=True, reason="cell refuses every pose (link_3 and link_6 "
                                                                     "hulls always overlap; no geometry source)"))
         if c[0] in ALWAYS_REFUSED else c for c in CASES]


@needs_core
@pytest.mark.parametrize("case", _NEAR, ids=["-".join(c) for c in CASES])
def test_near_miss_passes(case, tmp_path_factory):
    robot, mode, body, obstacle = case
    be, q = _setup(case, tmp_path_factory)
    _, joint, olinks, centre = OBSTACLES[obstacle]
    found = _trace_near(be, q, body, obstacle)
    if found is None:
        pytest.skip("no direction reaches {} first from outside at the home pose".format(body))
    T, dm = found
    _move_obstacle(be, joint, T)
    assert GAP_M - 1e-4 <= dm <= GAP_M + 1e-3
    assert _refused(be, q) == (False, False, False)


# ----------------------------------------------------------------------------- allowed by design
@needs_core
@pytest.mark.parametrize("robot", CELLS_ALL)
def test_cutting_part_against_part_is_allowed(robot, tmp_path_factory):
    """The flutes inside the part: allowed (the CAM kernel and the stock simulation own that contact); the same probe
    at the shank is refused."""
    be, q = _setup((robot, "spindle", "cutter_tip", "part"), tmp_path_factory)
    p = _body_point(be, q, "cutter_tip")
    _move_obstacle(be, "part_joint", _obstacle_T(p, (0, 0, 0)))
    st = _state(be, q)
    pairs = _pairs(_query_mgr(be, 0.0), st.link_transforms)
    assert not any("part" in k for k, v in pairs.items() if v < 0)
    if robot not in ALWAYS_REFUSED:              # those cells refuse every pose for link_3 / link_6 (see above)
        assert _refused(be, q) == (False, False, False)


@needs_core
@pytest.mark.parametrize("robot", CELLS_ALL)
def test_wire_mode_turns_spindle_off_and_spindle_mode_turns_bow_off(robot, tmp_path_factory):
    be, q = _setup((robot, "spindle", "spindle", "part"), tmp_path_factory)
    p = _body_point(be, q, "spindle")
    _set_mode(be, "wire")
    _move_obstacle(be, "part_joint", _obstacle_T(p, (0, 0, 0)))
    st = _state(be, q)
    pairs = _pairs(_query_mgr(be, 0.0), st.link_transforms)
    assert not any("spindle" in k or "cutter_body" in k or "cutter_tip" in k for k in pairs)
    _set_mode(be, "spindle")
    p = _body_point(be, q, "wiresaw_beam")
    _move_obstacle(be, "part_joint", _obstacle_T(p, (0, 0, 0)))
    st = _state(be, q)
    pairs = _pairs(_query_mgr(be, 0.0), st.link_transforms)
    assert not any(k[0].startswith("wiresaw") or k[1].startswith("wiresaw") for k in pairs)


# ----------------------------------------------------------------------------- robot self-collision
def _srdf_disabled(robot):
    s = (program.CELLS / (robot + ".srdf")).read_text(encoding="utf-8")
    return {tuple(sorted(p)) for p in re.findall(r'link1="([^"]+)" link2="([^"]+)"', s)}


_SELF: dict = {}


def _self_samples(robot):
    """Seeded samples within the joint limits: per checked robot-robot pair, the first pose where the shipped cell
    reports exactly that pair (and nothing else)."""
    if robot in _SELF:
        return _SELF[robot]
    from lithocam.robot import Cell
    c = Cell(robot)
    c.set_wire_tool(False)
    c.in_collision(np.zeros(len(c.joint_names)))
    mgr = c.env.getDiscreteContactManager()
    mgr.setActiveCollisionObjects(c.env.getActiveLinkNames())
    rng = np.random.default_rng(7)
    lim = c.limits
    found = {}
    for q in lim[:, 0] + rng.random((3000, len(lim))) * (lim[:, 1] - lim[:, 0]):
        c._solver.setState(c.joint_names, q)
        state = c._solver.getState()          # kept alive while its transforms are used
        pr = _pairs(mgr, state.link_transforms)
        hit = [k for k, v in pr.items() if v < 0]
        if len(hit) == 1 and hit[0] not in found:
            found[hit[0]] = q
    _SELF[robot] = (c, found)
    return _SELF[robot]


def _self_cases():
    out = []
    for robot in CELLS_ALL:
        links = ["base_link"] + ROBOT_LINKS[robot]
        dis = _srdf_disabled(robot)
        for a, b in itertools.combinations(links, 2):
            if tuple(sorted((a, b))) not in dis:
                out.append((robot, a, b))
    return out


SELF_CASES = _self_cases()


@pytest.mark.parametrize("case", SELF_CASES, ids=["-".join(c) for c in SELF_CASES])
def test_self_collision_checked_pair(case):
    """A checked pair of robot links: a pose where exactly this pair touches is refused (single, batched, swept from
    a free pose); the last free pose before it on the joint line passes."""
    robot, a, b = case
    c, found = _self_samples(robot)
    q = found.get(tuple(sorted((a, b))))
    if q is None:
        pytest.skip("no sample of 3000 within the joint limits brings only {} and {} into contact".format(a, b))
    c._mgr = None
    assert c.in_collision(q)
    assert c.in_collision_many(np.asarray([q]))[0]
    home = np.asarray(program.HOME[robot], float)
    c._mgr = None
    if c.in_collision(home):
        pytest.skip("home pose not free")
    lo, hi = 0.0, 1.0
    for _ in range(16):          # bracket of 1.5e-5 of the joint line; stop short of the touching boundary
        m = (lo + hi) / 2
        if c.in_collision(home + (q - home) * m):
            hi = m
        else:
            lo = m
    m = lo - 2 * (hi - lo)       # a little before the boundary, where Bullet's answer does not flip
    q_free = home + (q - home) * max(m, 0.0)
    assert not c.in_collision(q_free)
    assert c.in_collision_swept(q_free, q)


# ----------------------------------------------------------------------------- round 2 (2026-11-17): the gaps closed
# Pairs the old SRDF rule excluded ("every pair up to two links apart") although their hulls meet inside the joint
# limits. make_cells now samples them (SELF_COLLISION: 10,000 samples, seed 20261117) and checks every pair that met.
NEWLY_CHECKED = [("ur10e", "forearm_link", "wrist_2_link"), ("irb6700", "link_4", "link_6"),
                 ("kr480_r3330_mt", "link_1", "link_3")]
# Pairs round 2 checked under the old ranges whose hulls no longer meet inside the maker ranges (2026-11-25), so
# make_cells samples them as Never and excludes them again. test_self_collision_never_pair_cannot_meet checks that
# the exclusion holds: no seeded pose inside the shipped limits brings the pair together.
#   ur10e elbow -160/+160 deg (was +-180): UR10e User Manual, PolyScope 5, 711-039-00, section 3.1, printed p. 18.
#   kr120 A2 -140/-5, A3 -120/+155 deg: KUKA Typenuebersicht RR/DE/10/0416, PDF page 3, column 21 'KR QUANTEC pro', 120 kg row.
NEVER_UNDER_MAKER_RANGES = [("ur10e", "upper_arm_link", "wrist_1_link"), ("ur10e", "forearm_link", "shoulder_link"),
                            ("kr120", "base_link", "link_2"), ("kr120", "link_1", "link_3")]


def _oracle(robot, d):
    """The shipped URDF with an SRDF without exclusions: every pair of hulls that meets is reported."""
    from lithocam.robot import Cell
    shutil.copy(program.CELLS / (robot + ".urdf"), d / (robot + ".urdf"))
    s = (program.CELLS / (robot + ".srdf")).read_text(encoding="utf-8")
    (d / (robot + ".srdf")).write_text(re.sub(r"\s*<disable_collisions[^>]*/>", "", s), encoding="utf-8")
    orc = Cell(robot, cells_dir=d)
    orc.in_collision(np.zeros(6))
    mo = orc.env.getDiscreteContactManager()
    mo.setActiveCollisionObjects(orc.env.getActiveLinkNames())
    return orc, mo


@pytest.mark.parametrize("case", NEWLY_CHECKED, ids=["-".join(c) for c in NEWLY_CHECKED])
def test_self_collision_sampled_pair_is_checked(case, tmp_path_factory):
    """The pair is no longer excluded, and the first seeded pose where its hulls meet is refused."""
    from lithocam.robot import Cell
    robot, a, b = case
    pair = tuple(sorted((a, b)))
    assert pair not in _srdf_disabled(robot)
    orc, mo = _oracle(robot, tmp_path_factory.mktemp("oracle_" + robot))
    ship = Cell(robot)
    rng = np.random.default_rng(1)
    lim = ship.limits
    for q in lim[:, 0] + rng.random((4000, 6)) * (lim[:, 1] - lim[:, 0]):
        orc._solver.setState(orc.joint_names, q)
        state = orc._solver.getState()
        if _pairs(mo, state.link_transforms).get(pair, 1.0) < 0:
            break
    else:
        pytest.skip("no sample of 4000 brings the pair together")
    assert ship.in_collision(q), "{}: {} and {} meet at q = {} deg and the cell reports the pose free".format(
        robot, a, b, np.round(np.degrees(q), 2).tolist())


@pytest.mark.parametrize("case", NEVER_UNDER_MAKER_RANGES, ids=["-".join(c) for c in NEVER_UNDER_MAKER_RANGES])
def test_self_collision_never_pair_cannot_meet(case, tmp_path_factory):
    """The pair is excluded as Never, and no seeded pose inside the shipped (maker) limits brings its hulls
    together in the oracle without exclusions."""
    from lithocam.robot import Cell
    robot, a, b = case
    pair = tuple(sorted((a, b)))
    assert pair in _srdf_disabled(robot)
    s = (program.CELLS / (robot + ".srdf")).read_text(encoding="utf-8")
    assert re.search(r'link1="{}" link2="{}" reason="Never"'.format(*pair), s), pair
    orc, mo = _oracle(robot, tmp_path_factory.mktemp("oracle_never_" + robot))
    lim = Cell(robot).limits
    rng = np.random.default_rng(1)
    # 4000 seeded poses, the 64 corners of the joint range box, and each joint at either end with the others
    # mid-range (closest approach found 2026-11-28: 77 mm kr120 link_1/link_3, 52 mm ur10e forearm/shoulder,
    # 40 mm ur10e upper_arm/wrist_1).
    corners = np.array([[lim[j, (k >> j) & 1] for j in range(6)] for k in range(64)])
    mid = lim.mean(axis=1)
    ends = [np.where(np.arange(6) == j, lim[j, e], mid) for j in range(6) for e in (0, 1)]
    poses = np.vstack([lim[:, 0] + rng.random((4000, 6)) * (lim[:, 1] - lim[:, 0]), corners, ends])
    for q in poses:
        orc._solver.setState(orc.joint_names, q)
        state = orc._solver.getState()                 # held: link_transforms point into it
        d = _pairs(mo, state.link_transforms).get(pair, 1.0)
        assert d >= 0, "{}: {} and {} meet at q = {} deg but the SRDF excludes the pair".format(
            robot, a, b, np.round(np.degrees(q), 2).tolist())


@pytest.mark.parametrize("robot", CELLS_ALL)
def test_srdf_exclusions_are_sampled(robot):
    """Every exclusion is Adjacent (joined links, the bolted bow) or Never (sampled, cells/make_cells.py
    SELF_COLLISION), and the file states the sample count and the seed."""
    s = (program.CELLS / (robot + ".srdf")).read_text(encoding="utf-8")
    reasons = set(re.findall(r'reason="([^"]+)"', s))
    assert reasons <= {"Adjacent", "Never"}
    assert "sampled 10000 times" in s and "default_rng(20261117)" in s


def _wire_mid(robot):
    from importlib import util
    spec = util.spec_from_file_location("lithocam_make_cells_cov", str(program.CELLS / "make_cells.py"))
    mod = util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    t = mod.WIRE_TOOLS[robot]
    return float(t["half"]), float(t["depth"])


def _wire_point(be, q, robot):
    _, depth = _wire_mid(robot)
    st = _state(be, q)
    T0 = np.asarray(st.link_transforms["tool0"].matrix())
    return (T0 @ np.array([0.0, 0.0, depth, 1.0]))[:3], T0


@pytest.mark.parametrize("robot,obstacle", [(r, "turntable") for r in CELLS_ALL] +
                         [(r, "turntable_e1") for r in E1_CELLS])
@needs_core
def test_wire_line_against_table(robot, obstacle, tmp_path_factory):
    """The wire is a collision body (wiresaw_wire): through the turntable it is refused, in every cell."""
    be, q = _setup((robot, "wire", "wiresaw_wire", obstacle), tmp_path_factory)
    p, _ = _wire_point(be, q, robot)
    _, joint, olinks, centre = OBSTACLES[obstacle]
    _move_obstacle(be, joint, _obstacle_T(p, centre))
    st = _state(be, q)
    pairs = _pairs(_query_mgr(be, 0.0), st.link_transforms)
    assert any("wiresaw_wire" in k and set(k) & set(olinks) for k in pairs), pairs
    assert all(_refused(be, q))


@needs_core
@pytest.mark.parametrize("robot", CELLS_ALL)
def test_wire_through_part_is_the_cut(robot, tmp_path_factory):
    """The wire inside the part is the cut: allowed (no contact pair with the part)."""
    be, q = _setup((robot, "wire", "wiresaw_wire", "part"), tmp_path_factory)
    p, _ = _wire_point(be, q, robot)
    _move_obstacle(be, "part_joint", _obstacle_T(p, (0, 0, 0)))
    st = _state(be, q)
    assert not any("part" in k for k, v in _pairs(_query_mgr(be, 0.0), st.link_transforms).items() if v < 0)


@pytest.mark.xfail(strict=True, reason="cut intent not built (DESIGN.md section 5): the wire may touch the part "
                                       "anywhere, also outside the ruling being cut and on link moves")
@pytest.mark.parametrize("robot", ["ur10e", "kr120", "irb6700"])
def test_wire_outside_the_cut_is_refused(robot, tmp_path_factory):
    be, q = _setup((robot, "wire", "wiresaw_wire", "part"), tmp_path_factory)
    p, _ = _wire_point(be, q, robot)
    _move_obstacle(be, "part_joint", _obstacle_T(p, (0, 0, 0)))        # a link move with the wire in the stone
    assert all(_refused(be, q))


@pytest.mark.parametrize("robot", CELLS_ALL)
def test_wire_line_against_robot(robot):
    """A seeded pose where the wire line (wiresaw_wire, wire mode) passes through a robot link is refused."""
    from lithocam.robot import Cell
    ship = Cell(robot)
    ship.set_wire_tool(True)
    ship.in_collision(np.zeros(6))
    m = ship.env.getDiscreteContactManager()
    m.setActiveCollisionObjects(ship.env.getActiveLinkNames())
    rng = np.random.default_rng(3)
    lim = ship.limits
    links = set(ROBOT_LINKS[robot]) | {"base_link"}
    for q in lim[:, 0] + rng.random((6000, 6)) * (lim[:, 1] - lim[:, 0]):
        ship._solver.setState(ship.joint_names, q)
        state = ship._solver.getState()
        po = {k for k, v in _pairs(m, state.link_transforms).items() if v < 0}
        if any("wiresaw_wire" in k and set(k) & links for k in po):
            break
    else:
        pytest.skip("no sample with the wire line in a robot link")
    ship._mgr = None
    assert ship.in_collision(q)


@needs_core
@pytest.mark.parametrize("robot", ["ur10e", "kr120", "irb6700"])
def test_wire_diameter_from_the_tool(robot, tmp_path_factory):
    """The cell carries the wire's centre line; set_wire_diameter gives it the wire tool's size, keeping its place,
    its enabled state and its allowed pairs."""
    be, q = _setup((robot, "wire", "wiresaw_wire", "turntable"), tmp_path_factory)
    cell = be.cell
    try:
        assert cell.set_wire_diameter(0.010)
        g = cell.env.getLink("wiresaw_wire").collision[0].geometry
        assert abs(g.getRadius() - 0.005) < 1e-12
        assert cell.env.getAllowedCollisionMatrix().isCollisionAllowed("wiresaw_wire", "wiresaw_pulley_a")
        assert bool(cell.env.getLinkCollisionEnabled("wiresaw_wire"))
        p, T0 = _wire_point(be, q, robot)
        off = T0[:3, 1] * (0.003 + PROBE_M / 2)     # the probe's face 3 mm off the axis: in a 10 mm wire only
        _move_obstacle(be, "turntable_joint", _obstacle_T(p + off, (0, 0, 0)))
        assert all(_refused(be, q))
        cell.set_wire_diameter(0.0001)
        assert not any(_refused(be, q))
    finally:
        cell.set_wire_diameter(0.0001)                # the shipped centre line again for the shared backend


# ----------------------------------------------------------------------------- station obstacles (cellscene)
@pytest.mark.parametrize("name", ["feasmap_run.py", "o72_cyl.py", "o72_referee.py"])
def test_an_offline_tool_sets_its_cell_up_as_the_planner(name):
    """Audit of 2026-12-06: an offline tool that builds a planner backend for a station gives it the station's table,
    floor, fixtures and clearances (cellscene.prepare), right after make_backend, before any check."""
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "tools" / name).read_text(encoding="utf-8")
    lines = [ln.strip() for ln in src.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    built = [i for i, ln in enumerate(lines) if re.search(r"\bbe = planner\.make_backend\(station,", ln)]
    assert built, name
    for i in built:
        assert any(re.match(r"serr, swarn = cellscene\.prepare\(be, station\)", ln) for ln in lines[i + 1:i + 4]), name


@pytest.mark.parametrize("name", ["feasmap_run.py", "o72_cyl.py", "o72_referee.py"])
def test_an_offline_tool_prints_what_prepare_reports(name, monkeypatch, capsys):
    """Round 4 audit: dropping the print of prepare's errors and warnings passed the source check above. The tool's own
    statements from make_backend up to the backend's first use are run here (a stand-in backend and station; prepare
    returns one error and one warning): prepare is called once with that backend and station, and both lines are
    printed before the backend is used. Round 5 audit (fail closed, owner decision 2026-12-06): the tool then stops
    (cellscene.SceneError) instead of checking on that cell; with a warning only it goes on."""
    import ast
    from pathlib import Path
    from types import SimpleNamespace
    from lithocam import cellscene
    path = Path(__file__).resolve().parents[1] / "tools" / name
    tree = ast.parse(path.read_text(encoding="utf-8"))

    def built(st):
        return (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)
                and st.targets[0].id == "be" and isinstance(st.value, ast.Call)
                and ast.unparse(st.value.func) == "planner.make_backend")

    def uses_be(st):
        return any(isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "be"
                   for n in ast.walk(st))
    blocks = [body for node in ast.walk(tree) for body in (getattr(node, "body", None),) if isinstance(body, list)
              and any(built(s) for s in body)]
    assert len(blocks) >= 1, name
    for body in blocks:
        i = next(k for k, s in enumerate(body) if built(s))
        stmts = []
        for s in body[i + 1:]:
            if uses_be(s):
                break
            stmts.append(s)
        for errs in (["ERR planted by the test"], []):
            calls = []
            be, station = SimpleNamespace(cell=None), SimpleNamespace(robot="x")

            def prepare(b, s):
                calls.append((b, s))
                return list(errs), ["WARNING planted by the test"]
            monkeypatch.setattr(cellscene, "prepare", prepare)
            capsys.readouterr()
            code = compile(ast.Module(body=stmts, type_ignores=[]), str(path), "exec")
            if errs:
                with pytest.raises(cellscene.SceneError, match="ERR planted by the test"):
                    exec(code, {"be": be, "station": station})
            else:
                exec(code, {"be": be, "station": station})
            out = capsys.readouterr().out
            assert len(calls) == 1 and calls[0][0] is be and calls[0][1] is station, (name, calls)
            assert all(e in out for e in errs) and "WARNING planted by the test" in out, (name, out)


def test_the_statue_example_counts_collisions_on_a_prepared_cell(monkeypatch, capsys):
    """Round 4 audit: examples/statue_turntable.py counted the collisions-off pass of the first program on a backend no
    expansion had set up yet (no table, floor, fixtures or clearances). count_collisions now takes the station and
    runs cellscene.prepare before its first check, printing what it reports. Round 5 audit (fail closed): with an error
    it counts nothing (cellscene.SceneError, never 0 collisions); with a warning only it counts."""
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace
    from lithocam import cellscene
    path = Path(__file__).resolve().parents[2] / "examples" / "statue_turntable.py"
    spec = importlib.util.spec_from_file_location("statue_turntable_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    order = []
    be, station = SimpleNamespace(table_axis=True), SimpleNamespace(robot="x")
    errs = ["ERR planted by the test"]

    def prepare(b, s):
        order.append(("prepare", b, s))
        return list(errs), ["WARNING planted by the test"]

    def collides(b, q, e):
        order.append(("check", b, None))
        return True
    monkeypatch.setattr(cellscene, "prepare", prepare)
    monkeypatch.setattr(planner, "collides", collides)
    seg = SimpleNamespace(q=np.zeros((3, 6)), e1=np.zeros(3), yaw=0.0)
    ex = SimpleNamespace(segments=[seg, seg])
    with pytest.raises(cellscene.SceneError, match="ERR planted by the test"):
        mod.count_collisions(be, ex, station, every=1)
    assert order == [("prepare", be, station)], order
    out = capsys.readouterr().out
    assert "ERR planted by the test" in out and "WARNING planted by the test" in out
    errs.clear()
    order.clear()
    assert mod.count_collisions(be, ex, station, every=1) == 6
    assert order[0] == ("prepare", be, station) and [o[0] for o in order[1:]] == ["check"] * 6, order
    assert "WARNING planted by the test" in capsys.readouterr().out
    # every call in the example passes the station (a call without it would count on a bare cell or fail)
    src = path.read_text(encoding="utf-8")
    uses = re.findall(r"count_collisions\(([^)]*)\)", src)
    assert len(uses) >= 4 and all(u.split(",")[2].strip() for u in uses), uses
    assert all("station" in u.split(",")[2] for u in uses), uses


def test_the_bunny_example_posts_nothing_with_errors(monkeypatch, tmp_path, capsys):
    """Round 5 audit: examples/bunny_wire_and_mill.py run() wrote post.write(ex.records) whatever ex.errors held, so a
    cell with set-up errors (the expansion's errors) still gave a posted program. It now posts only an expansion
    without errors and prints the errors of the one it refuses."""
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace
    from lithocam import post
    from lithocam.studio import cam
    from lithocam.studio.core import lc
    path = Path(__file__).resolve().parents[2] / "examples" / "bunny_wire_and_mill.py"
    spec = importlib.util.spec_from_file_location("bunny_example_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # the example posts through post_gated (program.gate_records, then program.write_checked, then progwrite) since the
    # round 5 audit: the station names its robot, and the gate stand-in refuses an expansion with errors as the real
    # gate does ("not posted, fix first", test_cell_limits); the writer stand-in records what reaches it
    st = SimpleNamespace(robot="ur10e", tool_library="", part_path="", programs=[SimpleNamespace(name="P")])
    errors = ["the robot's base_link touches the fixed fixture_block (89.0 mm deep)"]
    rec = post.Rec("movej", {"q": [0.0] * 6})
    ex = SimpleNamespace(errors=errors, records=[rec], messages=[], unreachable=0, joints=lambda: np.zeros((0, 6)),
                         collisions=False, key="")
    written = []

    def gate(st_, ex_, **k):
        if ex_.errors:
            raise program.PostRefused("not posted, fix first:\n  " + "\n  ".join(ex_.errors))
        return list(ex_.records)
    monkeypatch.setattr(program, "gate_records", gate)
    monkeypatch.setattr(program, "write_checked",
                        lambda st_, robot_, recs, dialect, **k: written.append(recs) or SimpleNamespace(files=["G0\n"]))
    monkeypatch.setattr(program.Station, "load", staticmethod(lambda p: st))
    monkeypatch.setattr(lc, "read_tool_library", lambda p: SimpleNamespace(tools=[]))
    monkeypatch.setattr(cam, "load_stl", lambda p: np.zeros((0, 3, 3)))
    monkeypatch.setattr(cam, "trimesh", lambda t: None)
    monkeypatch.setattr(program, "load_robot", lambda n: None)
    monkeypatch.setattr(planner, "make_backend", lambda s, c: None)
    monkeypatch.setattr(program, "expand", lambda *a, **k: ex)
    monkeypatch.setattr(program, "post_options", lambda *a, **k: {})
    monkeypatch.setattr(post, "write", lambda recs, *a, **k: written.append(recs) or "G0\n")
    from lithocam.studio import progwrite
    monkeypatch.setattr(progwrite, "write_files",
                        lambda pairs, name: [p for p, data in pairs if Path(p).write_text(data) is not None])
    mod.run(tmp_path, robots=("ur10e",))
    out = capsys.readouterr().out
    assert written == [] and "not posted" in out and errors[0] in out, out
    assert not list(tmp_path.iterdir())
    errors.clear()
    mod.run(tmp_path, robots=("ur10e",))
    assert written == [[rec]] and len(list(tmp_path.iterdir())) == 1


def test_scan_poses_refuse_a_cell_with_setup_errors():
    """Round 5 audit: studio.api Session.scan_poses(collisions=True) prepared the cell, dropped its errors and returned
    every view's status as checked. It now refuses (ApiError) on a cell with set-up errors."""
    from lithocam.studio import api
    s = api.Session(robot="kr120")
    s.set_stock(-100.0, 100.0, -100.0, 100.0, 0.0, 200.0)
    W = s.station.work_frame()
    s.station.fixtures = [{"name": "block", "size_mm": [200, 200, 200],
                           "origin": {"xyz": (-W[:3, 3] * 1000 + [-450.0, 0.0, -11.0]).tolist(), "rpy": [0, 0, 0]}}]
    with pytest.raises(api.ApiError, match="refused.*base_link"):
        s.scan_poses(collisions=True)
    s.station.fixtures = []
    res = s.scan_poses(collisions=True)
    assert len(res["views"]) > 0


def _scene_backend(robot, station_kw):
    from lithocam import cellscene
    st = program.Station(robot=robot, **station_kw)
    be = planner.CellBackend(robot, program.CELLS, st.spindle_model(), "", st.work_frame(), st.turntable)
    be.set_tool_mode("spindle")
    be.set_cutter(TOOL)                              # the tip (cutting part) is what goes into the table
    errs, warns = cellscene.prepare(be, st)
    return be, st, errs, warns


def _down_sols(be, st, p_mm):
    """IK branches with the cutter tip of TOOL at p_mm (work frame), pointing down."""
    T = program.down_pose(st.work_frame(), np.asarray(p_mm, float)) @ np.linalg.inv(
        be.spindle.tcp(spindles.stickout(TOOL)))
    return be.cell.ik(T)


@pytest.mark.parametrize("robot", ["ur10e", "kr120", "irb6700"])
def test_table_under_the_stock_is_refused(robot):
    """No turntable, a stock box: a table slab under the stock footprint; the tool 20 mm into it is refused, 3 mm
    above its top a branch passes."""
    work = [0.6 if robot == "ur10e" else 1.2, 0.0, 0.0]
    stock = {"xmin": -150.0, "xmax": 150.0, "ymin": -150.0, "ymax": 150.0, "zmin": 0.0, "zmax": 100.0}
    be, st, errs, warns = _scene_backend(robot, dict(work_xyz=work, stock=stock))
    assert not errs and any("table modelled as the stock footprint" in w for w in warns)
    top = -program.BELOW_STOCK_MM
    deep = _down_sols(be, st, [0.0, 0.0, top - 20.0])
    assert deep and all(be.in_collision(q) for q in deep)
    assert any(not be.in_collision(q) for q in _down_sols(be, st, [0.0, 0.0, top + 3.0]))


def test_floor_body():
    be, st, errs, warns = _scene_backend("ur10e", dict(work_xyz=[0.6, 0.0, 0.0], floor_z_mm=-200.0))
    assert "floor" in [str(n) for n in be.cell.env.getLinkNames()]
    assert all(be.in_collision(q) for q in _down_sols(be, st, [0.0, 0.0, -230.0]))
    assert any(not be.in_collision(q) for q in _down_sols(be, st, [0.0, 0.0, -150.0]))


def test_station_fixtures():
    fx = [{"name": "clamp A", "size_mm": [60, 60, 60], "origin": {"xyz": [0, 0, 30], "rpy": [0, 0, 0]}}]
    be, st, errs, warns = _scene_backend("ur10e", dict(work_xyz=[0.6, 0.0, 0.0], fixtures=fx))
    assert "fixture_clamp_A" in [str(n) for n in be.cell.env.getLinkNames()]
    assert all(be.in_collision(q) for q in _down_sols(be, st, [0.0, 0.0, 40.0]))
    assert any(not be.in_collision(q) for q in _down_sols(be, st, [200.0, 0.0, 40.0]))


@pytest.mark.parametrize("robot", CELLS_ALL)
def test_static_check_base_against_fixed_obstacles(robot):
    """A fixed turntable or a fixture placed into the robot base is reported once at set-up; a station clear of
    the base is not."""
    be, st, errs, _ = _scene_backend(robot, dict(work_xyz=[0.0, 0.0, 0.10],
                                                turntable={"diameter": 0.2, "height": 0.04}))
    assert any("base_link touches the fixed turntable" in e for e in errs), errs
    fx = [{"name": "block", "size_mm": [80, 80, 80], "origin": {"xyz": [0, 0, 0], "rpy": [0, 0, 0]}}]
    be, st, errs, _ = _scene_backend(robot, dict(work_xyz=[0.0, 0.0, 0.05], fixtures=fx))
    assert any("fixture_block" in e for e in errs), errs
    be, st, errs, _ = _scene_backend(robot, dict(work_xyz=[1.0, 0.0, 0.0],
                                                turntable={"diameter": 0.4, "height": 0.04}))
    assert not errs


def test_no_table_is_a_warning():
    be, st, errs, warns = _scene_backend("ur10e", dict())
    assert any("no table modelled" in w for w in warns)


# ----------------------------------------------------------------------------- spindle and tool bodies
def test_side_mounted_spindle_without_geometry_says_so():
    sp = spindles.Spindle("side", "side-mounted", tcp_flange=(150.0, 0.0, 250.0, 0.0, 90.0, 0.0))
    assert not spindles.has_body(sp)
    be = planner.CellBackend("kr120", program.CELLS, sp, "", np.eye(4), None)
    assert "spindle" not in [str(n) for n in be.cell.env.getLinkNames()]


def test_side_mounted_spindle_with_geometry_has_a_body():
    """A side-mounted preset with body cylinders (enclosing_cylinder of its own mesh) enters the cell."""
    tcp = spindles.Spindle("x", "x", tcp_flange=(150.0, 0.0, 250.0, 0.0, 90.0, 0.0)).tcp(0.0)
    R = tcp[:3, :3]
    o = tcp[:3, 3] * 1000
    V = np.array([o + R @ [x, y, z] for x in (-60, 60) for y in (-60, 60) for z in (-300, 0)])
    body = spindles.enclosing_cylinder(V, tcp)
    assert body is not None and abs(body[1] - 2 * math.hypot(60, 60)) < 1e-6 and abs(body[2] - 300) < 1e-6
    sp = spindles.Spindle("side", "side-mounted", tcp_flange=(150.0, 0.0, 250.0, 0.0, 90.0, 0.0),
                          body_cylinders=[body])
    assert spindles.has_body(sp)
    be = planner.CellBackend("kr120", program.CELLS, sp, "", np.eye(4), None)
    assert "spindle" in [str(n) for n in be.cell.env.getLinkNames()]
    assert spindles.from_dict(spindles.to_dict(sp)).body_cylinders == sp.body_cylinders


def test_qlab_kr500_spindle_body_from_its_mesh():
    """With the Q-LAB clone present the KR500 spindle preset gets the cylinder enclosing its own mesh (read at run
    time); the KR480 backups hold no mesh and their presets stay without a body."""
    from lithocam import robomove as rm
    if rm.qlab_root() is None:
        pytest.skip("Q-LAB clone not found (set LITHOCAM_QLAB)")
    spindles.register_qlab()
    assert spindles.has_body(spindles.PRESETS["qlab_kr500"])
    assert not spindles.has_body(spindles.PRESETS["qlab_kr480mt_d"])


@needs_core
@pytest.mark.parametrize("robot", CELLS_ALL)
def test_disc_saw_blade_is_a_body(robot, tmp_path_factory):
    """A saw blade from the tool table (diameter, kerf) is a cutting body centred on the TCP with its arbor: in the
    turntable it is refused."""
    be, q = _setup((robot, "spindle", "spindle", "turntable"), tmp_path_factory)
    saw = _T(id="SAW", kind="DiscSaw", diameter=350, stickout=60, kerf=3.2, bore_diameter=50)
    try:
        assert not be.set_cutter(saw)
        names = [str(n) for n in be.cell.env.getLinkNames()]
        assert "cutter_tip" in names and "cutter_body" in names          # blade and arbor
        p = _body_point(be, q, "cutter_tip")
        _move_obstacle(be, "turntable_joint", _obstacle_T(p, (0, 0, 0)))
        st = _state(be, q)
        assert any("cutter_tip" in k and "turntable" in k for k in _pairs(_query_mgr(be, 0.0), st.link_transforms))
        assert all(_refused(be, q))
    finally:
        be.set_cutter(TOOL)                          # the shared backend as the other tests expect it


def test_arbor_tool_without_kerf_says_unchecked():
    b = spindles.collision_cutter(_T(kind="DiscSaw", diameter=350, stickout=60))
    assert not b.cutting and any("not collision geometry" in n and "kerf" in n for n in b.notes)
    b = spindles.collision_cutter(_T(kind="CupWheel", diameter=100))
    assert not b.cutting and any("length" in n for n in b.notes)
