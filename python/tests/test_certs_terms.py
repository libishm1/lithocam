# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Independent checks of the safe-ball certificate terms and of their refusal branches (lithocam.collfield,
docs/COLLISION.md section 4).

Each expected value is made here, not read back from the prefilter: by hand from the cell's geometry (the radius of the
table's bodies about its axis, a slide's 1:1 motion, a positioner's exact radii), by dense sampling of the arm (the
largest distance of a body point from each joint axis over random poses), or from distances that a separate wide
Tesseract query reports, cross-checked against the exact reference (lithocam.verify.exactdist). The pose cache keys a
slide by its value (a slide 2 pi m away is another pose). The refusal branches (part on the arm, slide under an arm
joint, part margin above the capsule gap, a pair without a finite distance, a slide outside its travel) and a contact
margin m > 0 each have a test."""
import math
import os
from types import SimpleNamespace

import numpy as np
import pytest

from lithocam import collfield
from needs_core import needs_core  # noqa: E402

import test_certs as T  # noqa: E402

TOL_MM = 1.0            # the documented allowance for Tesseract's distances (docs/COLLISION.md), not the module's
FLOOR_MM = 20.0         # the documented reporting distance of the certificate manager beyond each pair's margin


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in T.GPU_SWITCHES:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("LITHOCAM_COLLISION_FIELD", "1")
    monkeypatch.delenv("LITHOCAM_CERT", raising=False)
    yield


def _add_link(cell, name, parent, jtype, axis, xyz, box, limits=(-2 * math.pi, 2 * math.pi), ext=True):
    """A link `name + "_link"` with one box (centred on its frame) on a joint `name` from `parent`: "revolute",
    "continuous", "prismatic" or "fixed". A moving joint is appended to the cell's external axes when `ext`."""
    from tesseract_robotics.tesseract_common import Isometry3d, Translation3d
    from tesseract_robotics.tesseract_environment import AddLinkCommand
    from tesseract_robotics.tesseract_geometry import Box
    from tesseract_robotics.tesseract_scene_graph import (Collision, Joint, JointLimits, JointType_CONTINUOUS,
                                                          JointType_FIXED, JointType_PRISMATIC, JointType_REVOLUTE,
                                                          Link, Visual)
    lk = Link(name + "_link")
    c, v = Collision(), Visual()
    g = Box(*box)
    c.geometry, v.geometry = g, g
    lk.collision.push_back(c)
    lk.visual.push_back(v)
    j = Joint(name)
    j.parent_link_name = parent
    j.child_link_name = name + "_link"
    j.type = {"revolute": JointType_REVOLUTE, "continuous": JointType_CONTINUOUS, "prismatic": JointType_PRISMATIC,
              "fixed": JointType_FIXED}[jtype]
    j.axis = np.asarray(axis, float)
    if jtype != "fixed":
        j.limits = JointLimits(float(limits[0]), float(limits[1]), 0.0, 1.0, 1.0, 1.0)
    j.parent_to_joint_origin_transform = Isometry3d.Identity() * Translation3d(*[float(x) for x in xyz])
    assert cell.env.applyCommand(AddLinkCommand(lk, j))
    if jtype != "fixed" and ext:
        cell.ext_joints.append(name)
        cell.ext_values = np.zeros(len(cell.ext_joints))
    cell._mgr = None
    return name + "_link"


def _bare_cell():
    pytest.importorskip("tesseract_robotics")
    from lithocam import robot
    return robot.Cell("ur10e")


def _prefilter(cell, part):
    """A prefilter whose bounds are read from the scene (no distance field: the refusal and bound tests need none)."""
    pf = collfield.PartFieldPrefilter(cell, part)
    active = [str(n) for n in cell.env.getActiveLinkNames()]
    pf.reach, pf.reach_ext, pf.cert_why = pf._reach_bounds(active), pf._ext_reach_bounds(), None
    return pf


def _ref(cell, Q, E=None, margin=0.0):
    old = os.environ.get("LITHOCAM_COLLISION_FIELD")
    os.environ["LITHOCAM_COLLISION_FIELD"] = "0"
    try:
        return np.array([cell.in_collision(Q[i], margin, None if E is None else E[i]) for i in range(len(Q))])
    finally:
        os.environ["LITHOCAM_COLLISION_FIELD"] = old if old is not None else "1"


@pytest.fixture(scope="module")
def e1(tmp_path_factory):
    return T._e1(tmp_path_factory.mktemp("certs_terms_e1"))


# ------------------------------------------------------------------------------------- the pose cache and a slide
@pytest.fixture(scope="module")
def slide(tmp_path_factory):
    """The E1 cell with a sled on a slide along world x (travel -7 m .. 7 m) as a second external axis. At the slide
    value v0 the sled stands on the spindle; at v0 + 2 pi (metres) it is 6.28 m away, in free space."""
    be, work, sp, inv, P, bs = T._e1(tmp_path_factory.mktemp("certs_slide"), post=False, fixture=False)
    cell = be.cell
    q = T._ik_path(cell, work, inv, bs, [P + [0.0, 0.0, 80.0], P + [0.0, 0.0, 85.0]], per_leg=1)[0]
    assert not cell.in_collision(q, 0.0, [0.0])
    st = cell._solver.getState()                   # kept alive while its transforms are read
    s = collfield._mat(st.link_transforms["spindle"])[:3, 3]
    v0 = -0.5
    _add_link(cell, "slide_x", "world", "prismatic", (1.0, 0.0, 0.0), (s[0] - v0, s[1], s[2]), (0.12, 0.12, 0.12),
              (-7.0, 7.0))
    assert not cell.in_collision(q, 0.0, [0.0, v0 + 2 * math.pi])      # the prefilter prepared for both axes
    return cell, q, v0


def test_pose_key_wraps_turning_joints_only():
    q = np.array([0.3, -2.0])
    e = np.array([0.4, 0.4])
    tau = 2 * math.pi
    turn, both = np.array([True, True]), np.array([True, False])
    k = collfield.pose_key
    assert k(q, e, turn, turn) == k(q + tau, e - tau, turn, turn)              # winds of turning joints: one pose
    assert k(q, e, turn, both) != k(q, e + [0.0, tau], turn, both)             # a slide 2 pi m away: another pose
    assert k(q, e, turn, both) == k(q, e + [tau, 0.0], turn, both)
    assert k(q, e, np.array([True, False]), None) != k(q + [0.0, tau], e, np.array([True, False]), None)
    assert k(q, e) != k(q + tau, e)                                           # no mask: nothing wrapped
    assert k(q, e, turn, np.array([True])) != k(q, e + tau, turn, np.array([True]))   # a mask of another length


@needs_core
def test_a_continuous_joint_wraps_and_a_slide_does_not():
    """wrap_mask reads a continuous joint as turning (its value plus 2 pi is the same place) and a slide as not: the
    pose key of a continuous axis wraps 2 pi, a slide 2 pi m away is another key."""
    cell = _bare_cell()
    _add_link(cell, "spin_c", "world", "continuous", (0.0, 0.0, 1.0), (1.5, 0.0, 0.1), (0.1, 0.1, 0.1))
    _add_link(cell, "turn_r", "world", "revolute", (0.0, 0.0, 1.0), (-1.5, 0.0, 0.1), (0.1, 0.1, 0.1))
    _add_link(cell, "slide_s", "world", "prismatic", (1.0, 0.0, 0.0), (0.0, 1.5, 0.1), (0.1, 0.1, 0.1), (-7.0, 7.0))
    mask = collfield.wrap_mask(cell.env, ["spin_c", "turn_r", "slide_s"])
    assert mask is not None and mask.tolist() == [True, True, False]
    q = np.zeros(len(cell.joint_names))
    turn = np.ones(len(q), bool)
    e = np.array([0.3, -0.2, 0.4])
    k = collfield.pose_key
    assert k(q, e, turn, mask) == k(q, e + [2 * math.pi, 0.0, 0.0], turn, mask)     # the continuous axis wraps
    assert k(q, e, turn, mask) != k(q, e + [0.0, 0.0, 2 * math.pi], turn, mask)     # the slide does not


@needs_core
def test_slide_poses_two_pi_metres_apart_are_two_poses(slide):
    """A free sled pose and a colliding one 2 pi m before it: every path gives [free, contact] with no cache hit (the
    key wrapped every axis modulo 2 pi before: the second pose read the first one's answer). The turning axes still
    share one answer between winds, and the GPU spot key keys the slide by its value too."""
    cell, q, v0 = slide
    Q = np.repeat(q[None], 2, axis=0)
    E = np.array([[0.0, v0 + 2 * math.pi], [0.0, v0]])
    assert list(_ref(cell, Q, E)) == [False, True]
    for certify in (True, False):
        cell.in_collision_many(Q[:1], 0.0, E[:1], certify=certify)
        cell.part_field.cache.clear()
        collfield.COUNTS.clear()
        got = cell.in_collision_many(Q, 0.0, E, certify=certify)
        assert list(got) == [False, True] and not collfield.COUNTS.get("pose_cache_hits"), (certify, got)
    cell.part_field.cache.clear()
    assert [cell.in_collision(q, 0.0, E[i]) for i in range(2)] == [False, True]
    pf = cell.part_field
    assert pf.wrap_q.all() and list(pf.wrap_e) == [True, False]
    assert pf.pose_key(q, [0.3, v0]) == pf.pose_key(q, [0.3 + 2 * math.pi, v0])
    assert pf.pose_key(q, [0.3, v0]) != pf.pose_key(q, [0.3, v0 + 2 * math.pi])
    assert cell.pose_key(q, E[0]) != cell.pose_key(q, E[1])
    collfield.COUNTS.clear()                                     # E1 one turn on: the same pose, one cache hit
    assert not cell.in_collision(q, 0.0, [2 * math.pi, v0 + 2 * math.pi])
    assert collfield.COUNTS["pose_cache_hits"] == 1


def _worst_ratio(cell, pairs, Rarm, Rx, links):
    return T._worst_ratio(cell, pairs, Rarm, Rx, links)


@needs_core
def test_slide_term_is_its_travel_one_to_one(slide):
    """A slide moves every point on it by its own travel: Rx = 1000 mm per m by hand, and the sled's corners move
    exactly that much."""
    cell, q, v0 = slide
    pf = cell.part_field
    assert pf.reach_ext[1] == 1000.0
    rng = np.random.default_rng(6)
    pairs = [((q, np.array([0.0, v])), (q, np.array([0.0, v + dv]))) for v, dv in
             zip(rng.uniform(-3, 3, 20), rng.normal(0, 0.2, 20))]
    w = _worst_ratio(cell, pairs, np.zeros(6), pf.reach_ext, ["slide_x_link"])
    assert abs(w - 1.0) < 1e-9, w


# -------------------------------------------------------------------------------- the external-axis terms by hand
@needs_core
def test_table_term_is_at_least_the_table_radius_by_hand(e1):
    """E1: Rx is no less than the farthest point of the disc, the fixture and the block from the axis (150 mm: the
    disc rim), and at most 10 % above it (the disc's capsule cover)."""
    be, work, sp, inv, P, bs = e1
    cell = be.cell
    cell.set_body_clearance({})
    Q, E = T._sweep_e(cell, work, inv, bs, P)
    T._cert(cell, Q[:1], E[:1])
    r = T._table_radius_mm(cell, Q[0])
    assert abs(r - 150.0) < 1e-6, r
    Rx = cell.part_field.reach_ext
    assert r <= Rx[0] <= 1.1 * r, (r, Rx)


@needs_core
def test_positioner_terms_are_at_least_the_exact_radii_by_hand(tmp_path):
    """Tilt-turn positioner (test_certs._positioner): the turn axis C's term is no less than the work box's farthest
    corner from C's line; the tilt axis A's term no less than the largest distance from A's line of any point on C over
    every C angle, sqrt(rho^2 + (0.12 + z)^2) for a corner at radius rho from C's line and height z above C's origin."""
    cell = T._positioner(tmp_path)
    Rx = collfield.PartFieldPrefilter(cell, "work")._ext_reach_bounds()
    h = np.array([0.05, 0.03, 0.125])
    work = np.array([[0.08 + a * h[0], 0.05 + b * h[1], 0.14 + c * h[2]] for a in (-1, 1) for b in (-1, 1)
                     for c in (-1, 1)])
    plate_c = np.array([[a * 0.15, b * 0.15, c * 0.01] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])
    on_c = np.vstack([work, plate_c])
    rho = np.hypot(on_c[:, 0], on_c[:, 1])
    rc = 1000.0 * float(rho.max())
    plate_a = np.array([[a * 0.2, b * 0.2, c * 0.015] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])
    ra = 1000.0 * max(float(np.sqrt(rho ** 2 + (0.12 + on_c[:, 2]) ** 2).max()),
                      float(np.hypot(plate_a[:, 1], plate_a[:, 2]).max()))
    assert Rx[1] >= rc - 1e-6 and Rx[0] >= ra - 1e-6, (Rx, ra, rc)
    assert Rx[1] <= rc + 1e-6                                  # C's bodies are fixed to C: its radius is exact


def _turn_slide():
    """A turn axis C about z at (0.9, 0, 0.3) with a plate, a slide along C's x on it (travel -0.5 .. 0.5 m) carrying a
    box: a slide below a turning axis."""
    cell = _bare_cell()
    _add_link(cell, "pos_c", "world", "revolute", (0.0, 0.0, 1.0), (0.9, 0.0, 0.3), (0.3, 0.3, 0.02))
    _add_link(cell, "pos_s", "pos_c_link", "prismatic", (1.0, 0.0, 0.0), (0.0, 0.0, 0.05), (0.1, 0.06, 0.05),
              (-0.5, 0.5))
    cell.in_collision(np.zeros(6), 0.0, [0.0, 0.0])
    return cell


@needs_core
def test_slide_below_a_turning_axis_bounds_by_its_travel_and_refuses_outside_it():
    """C's term with a slide on it: no less than the box's farthest corner with the slide at an end of its travel
    (sqrt(0.55^2 + 0.03^2) m, by hand); dense C turns with the slide anywhere in its travel stay inside the bound.
    Outside the travel the bound does not hold (dense turns exceed it), so a row there refuses certificates."""
    cell = _turn_slide()
    pf = _prefilter(cell, "pos_s_link")
    Rx = pf.reach_ext
    assert Rx is not None and Rx[1] == 1000.0
    assert Rx[0] >= 1000.0 * math.hypot(0.55, 0.03) - 1e-6, Rx
    assert pf.ext_travel == [(1, -0.5, 0.5)]
    rng = np.random.default_rng(8)
    q = np.zeros(6)

    def turns(lo, hi):
        return [((q, np.array([c, s])), (q, np.array([c + d, s]))) for c, s, d in
                zip(rng.uniform(-3, 3, 40), rng.uniform(lo, hi, 40), rng.normal(0, 0.3, 40))]
    links = ["pos_c_link", "pos_s_link"]
    assert _worst_ratio(cell, turns(-0.5, 0.5), np.zeros(6), Rx, links) <= 1.0 + 1e-9
    assert _worst_ratio(cell, turns(1.5, 2.0), np.zeros(6), Rx, links) > 1.0
    assert pf.cert_refusal(np.array([[0.2, 0.5], [1.0, -0.5]])) is None
    assert pf.cert_refusal(np.array([[0.2, 0.4], [0.2, 0.6]])) == "ext_reach"
    cell.ext_values = np.array([0.0, -0.7])
    assert pf.cert_refusal() == "ext_reach"
    cell.ext_values = np.zeros(2)


@needs_core
@pytest.mark.parametrize("limits, ext", [((-math.inf, math.inf), True), ((math.nan, math.nan), False),
                                         ((-0.5, math.nan), True), ((math.nan, math.nan), True)])
def test_a_slide_below_a_turning_axis_with_a_non_finite_bound_refuses(limits, ext):
    """Audit of 2026-12-06: a slide below a turning axis with an unbounded or NaN travel has no lever bound. A NaN
    bound of a slide that is no external axis was dropped by max() (the lever of a 5 m arm on it left out: a false
    clear); an unbounded one gave an inf term and a RuntimeWarning. Any non-finite bound refuses certificates."""
    import warnings
    cell = _bare_cell()
    _add_link(cell, "pos_c", "world", "revolute", (0.0, 0.0, 1.0), (0.9, 0.0, 0.3), (0.3, 0.3, 0.02))
    _add_link(cell, "pos_s", "pos_c_link", "prismatic", (1.0, 0.0, 0.0), (0.0, 0.0, 0.05), (0.1, 0.06, 0.05),
              limits, ext=ext)
    _add_link(cell, "pos_arm", "pos_s_link", "fixed", (0.0, 0.0, 1.0), (2.5, 0.0, 0.0), (5.0, 0.05, 0.05))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        pf = _prefilter(cell, "pos_arm_link")
    assert pf.reach_ext is None, pf.reach_ext
    assert pf.cert_refusal() == "ext_reach"
    assert pf.cert_refusal(np.zeros((2, len(cell.ext_joints)))) == "ext_reach"


# --------------------------------------------------------------------------------------------- the arm term, dense
@needs_core
def test_arm_terms_are_at_least_the_dense_distances_from_each_axis(e1):
    """R_j is no less than the largest distance from joint j's axis of any point of a body that joint j moves, over
    300 random poses within the limits (dense sampling; the bodies are the links that move when only j moves)."""
    be, work, sp, inv, P, bs = e1
    cell = be.cell
    cell.set_body_clearance({})
    Q, E = T._sweep_e(cell, work, inv, bs, P)
    T._cert(cell, Q[:1], E[:1])
    R = cell.part_field.reach
    Rm = T._dense_arm_reach(cell, Q[0])
    assert np.all(R >= Rm - 1e-6), (R, Rm)
    assert np.all(Rm > 0.2 * R), (R, Rm)                       # the sampling reaches every joint's bodies


# ------------------------------------------------------------------------------- pair slack and radii by distances
def _exact_mm(cell, st, a, b):
    """(lb, ub) mm of the distance between links a and b (boxes and cylinders) by the exact reference."""
    from lithocam.verify import exactdist as X
    lt = st.link_transforms

    def sets(name):
        lk = cell.env.getLink(name)
        W = collfield._mat(lt[name])
        out = []
        for k in range(len(lk.collision)):
            c = lk.collision[k]
            g = c.geometry
            M = W @ collfield._mat(c.origin)
            t = int(g.getType())
            if t == collfield._GEO_CYLINDER:
                out.append(X.cylinder_polytopes(float(g.getRadius()), float(g.getLength()) / 2, M))
            elif t == collfield._GEO_BOX:
                h = np.array([float(g.getX()), float(g.getY()), float(g.getZ())]) / 2
                V = np.array([[x, y, z] for x in (-h[0], h[0]) for y in (-h[1], h[1]) for z in (-h[2], h[2])])
                V = V @ M[:3, :3].T + M[:3, 3]
                out.append((V, V))
            else:
                return None
        return out
    A, B = sets(a), sets(b)
    if A is None or B is None:
        return None
    bs = [X.bound_pair(ao, ai, bo, bi) for ao, ai in A for bo, bi in B]
    return 1000.0 * min(p.lb for p in bs), 1000.0 * min(p.ub for p in bs)


def _approach(cell, work, inv, bs, P):
    """The tool sliding towards the post, the table still (test_certs: unreported gap pair), stopping 3 mm short."""
    Q = T._ik_path(cell, work, inv, bs, [P + [80.0, 60.0, 80.0], P + [190.0, 60.0, 80.0]], per_leg=600)
    E = np.zeros((len(Q), 1))
    d = T._distances(cell, Q, E, "spindle", "post")
    near = np.flatnonzero(~(d > 3.0))
    if len(near):
        Q, E, d = Q[:near[0]], E[:near[0]], d[:near[0]]
    return Q, E, d


@needs_core
def test_certificate_radii_equal_the_rule_on_distances_measured_apart(e1):
    """On the approach to the post with a 12 mm spindle-post gap, at contact margins m = 0 and 15 mm: each certificate's
    pair radius is (min(20 - m, smallest d - M) - 1) / 2 - 0.001 mm, with every d from a separate wide Tesseract query
    and M from the verdict margins, max(m, gap) (the halving, the 1 mm allowance, each pair's own margin and the
    unreported floor 20 - m are all in the expected value); the spindle-post distance agrees with the exact reference;
    and the part radius is no more than the smallest d - M of the part pairs and is exactly the field's proven
    clearance less m and 1e-3 mm (the pair radius within 2e-4 mm: a lost 1e-3 mm or 35 % of m fails)."""
    be, work, sp, inv, P, bs = e1
    cell = be.cell
    cell.set_body_clearance({})
    Q, E, d = _approach(cell, work, inv, bs, P)
    pick = sorted(set(range(0, len(Q), 12)) | set(np.flatnonzero((d > 14.0) & (d < 22.0))[::2]))
    S = [T._sweep_e(cell, work, inv, bs, P, step=0.05, off=(0.0, 0.0, z)) for z in (19.0, 25.0)]   # near the block
    Qs, Es = np.vstack([s[0] for s in S]), np.vstack([s[1] for s in S])
    Q, E = np.vstack([Q[pick], Qs]), np.vstack([E[pick], Es])
    cell.set_body_clearance({("spindle", "pedestal"): 12.0})
    try:
        for m in (0.0, 0.015):
            floor = FLOOR_MM - 1000.0 * m
            seen = {"pair": 0, "floor": 0, "exact": 0, "part_near": 0, "part_m": 0}
            for i in range(len(Q)):
                pf = cell.part_field
                pf.cache.clear()
                pf.last_cert = None
                cell.in_collision_many(Q[i][None], m, E[i][None], certify=True)
                c = pf.last_cert
                if c is None:
                    continue
                sl, st = T._wide_slacks(cell, Q[i], E[i], m)
                pair = [v for k, v in sl.items() if "part" not in k]
                part = [v for k, v in sl.items() if "part" in k]
                s = min([floor] + pair)
                qc, ec, c_part, c_pair, sp_ = c
                want = (s - TOL_MM) / 2.0 - 1e-3
                # tight: the 1e-3 mm safety term and a small drift of the tolerance are seen
                assert abs(c_pair - want) < 2e-4, (m, i, c_pair, want, sp_)
                assert c_part <= min(part, default=math.inf) + 1e-6, (m, i, c_part, min(part))
                # the part radius is exactly the field's proven clearance less all of m and 1e-3 mm; the clearance is
                # read here by the prefilter's per-pose path (proven_clear). On E1 the part turns (pf.tree is None),
                # so the certificate read it by the same path: the batch path (tree_fk) is checked on a fixed part in
                # test_fixed_part_batch_clearance_equals_the_per_pose_clearance
                ok_, clear = pf.proven_clear(st)
                from lithocam.robot import TOUCH_TOL_MM   # the part pair's verdict margin carries it (touch is a hit)
                assert ok_ and abs(c_part - (clear - 1000.0 * m - TOUCH_TOL_MM - 1e-3)) < 1e-6, (m, i, c_part, clear)
                seen["part_m"] += 1
                seen["pair" if s < floor else "floor"] += 1
                seen["part_near"] += min(part, default=math.inf) < 40.0
                if sp_ is not None and {sp_[0], sp_[1]} == {"spindle", "post"}:
                    ex = _exact_mm(cell, st, "spindle", "post")
                    assert ex is not None and ex[0] - 0.01 <= sp_[2] <= ex[1] + 0.01, (ex, sp_)
                    seen["exact"] += 1
            assert seen["pair"] >= 3 and seen["floor"] >= 3 and seen["exact"] >= (3 if m == 0 else 0), (m, seen)
            assert seen["part_near"] >= 10 and seen["part_m"] >= 10, (m, seen)
    finally:
        cell.set_body_clearance({})
        cell._mgr = None


BOX_LO_MM, BOX_HI_MM = np.array([0.0, 0.0, 0.0]), np.array([200.0, 200.0, 40.0])     # the box part (work frame)


def _box_backend(tmp_path, spindle=True):
    """The relief backend's cell (UR10e, cm_pds spindle, work at (0.55, -0.1, 0) m) with a fixed box part: one
    convex piece BOX_LO_MM .. BOX_HI_MM, so its exact distance is the point-to-box distance. spindle=False: no
    spindle (the probe test mounts its own bodies)."""
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import planner, program, spindles
    from lithocam.studio.core import lc
    if not hasattr(lc, "build_part_field"):
        pytest.skip("core without build_part_field")
    lo, hi = BOX_LO_MM, BOX_HI_MM
    v = [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    f = [(1, 3, 4, 2), (5, 6, 8, 7), (1, 2, 6, 5), (3, 7, 8, 4), (1, 5, 7, 3), (2, 4, 8, 6)]
    obj = tmp_path / "box.obj"
    obj.write_text("o box\n" + "".join("v {} {} {}\n".format(*p) for p in v) +
                   "".join("f {} {} {} {}\n".format(*q) for q in f))
    work = np.eye(4)
    work[:3, 3] = [0.55, -0.1, 0.0]
    sp = spindles.PRESETS["cm_pds"] if spindle else None
    be = planner.CellBackend("ur10e", program.CELLS, sp, str(obj), work, None, part_convex=True)
    be.set_tool_mode("spindle")
    return be, work, sp, program


def _box_dist_mm(P):
    """Exact distance of points P (mm, part frame) from the box part."""
    return np.sqrt((np.maximum(np.maximum(BOX_LO_MM - P, P - BOX_HI_MM), 0.0) ** 2).sum(-1))


def _element_points_mm(geom, origin, step_mm=1.0):
    """(points, r): points (element frame -> link frame, mm) on or inside a collision element, read from the element's
    own geometry (its radius, length, sizes or vertices; not from the prefilter's covers, collfield.element_capsules),
    and a radius r, so that min over the points of (distance - r) is at least the element's own distance from a solid
    (a point of the element is never nearer to the solid than the element). A sphere is its centre and radius (exact),
    a capsule its sampled axis and radius; a cylinder its rims, side and end faces sampled every step_mm; a box its
    faces; a cone its axis (inside it); a mesh its vertices. Another type fails the test (no link is left out)."""
    t = int(geom.getType())
    O = np.asarray(origin, dtype=np.float64)

    def frame(P):
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        return 1000.0 * (P @ O[:3, :3].T + O[:3, 3])
    s = step_mm / 1000.0
    if t == 1:                                                            # sphere
        return frame([0.0, 0.0, 0.0]), 1000.0 * float(geom.getRadius())
    if t in (2, 3, 4):                                                    # cylinder, capsule, cone
        R, h = float(geom.getRadius()), float(geom.getLength()) / 2
        zs = np.linspace(-h, h, max(2, int(math.ceil(2 * h / s)) + 1))
        if t != 2:                                     # a capsule's axis with its radius; a cone's axis lies inside it
            return frame(np.c_[np.zeros_like(zs), np.zeros_like(zs), zs]), 1000.0 * R if t == 3 else 0.0
        a = np.linspace(0.0, 2 * math.pi, max(36, int(math.ceil(2 * math.pi * R / s))), endpoint=False)
        ring = np.c_[np.cos(a), np.sin(a)]
        side = [np.c_[R * ring, np.full(len(a), z)] for z in zs]
        faces = [np.c_[rr * ring, np.full(len(a), z)] for z in (-h, h)
                 for rr in np.linspace(0.0, R, max(2, int(math.ceil(R / s)) + 1))]
        return frame(np.vstack(side + faces)), 0.0
    if t == 5:                                                            # box: its six faces
        hx, hy, hz = float(geom.getX()) / 2, float(geom.getY()) / 2, float(geom.getZ()) / 2
        g = [np.linspace(-v, v, max(2, int(math.ceil(2 * v / s)) + 1)) for v in (hx, hy, hz)]
        out = []
        for ax in range(3):
            u, w = [g[i] for i in range(3) if i != ax]
            U, Wg = np.meshgrid(u, w, indexing="ij")
            for sgn in (-1.0, 1.0):
                P = np.zeros((U.size, 3))
                P[:, [i for i in range(3) if i != ax]] = np.c_[U.ravel(), Wg.ravel()]
                P[:, ax] = sgn * (hx, hy, hz)[ax]
                out.append(P)
        return frame(np.vstack(out)), 0.0
    if t in (7, 8, 9, 11):                                                # meshes: their vertices lie on them
        v = geom.getVertices()
        return frame([np.asarray(v[i], dtype=np.float64).ravel() for i in range(len(v))]), 0.0
    raise AssertionError("collision element type {} has no geometry reading here".format(t))


def _geom_clear_box_mm(cell, st, cache):
    """min over the links Tesseract pairs with the part (active, collision on, not allowed against it) and their
    collision elements of (distance from the box - r) over _element_points_mm, mm; link frames from Tesseract's state
    st. Read from the link geometry itself, apart from collfield (element_capsules, pf.caps, pf.field,
    field_check_poses). Never below the links' own distance from the box (an upper bound of it: sphere exact, every
    other element sampled on or inside it). `cache`: {} reused across poses (element points per link)."""
    env = cell.env
    acm = env.getAllowedCollisionMatrix()
    lt = st.link_transforms
    Pi = np.linalg.inv(np.asarray(lt["part"].matrix(), dtype=np.float64))
    best = math.inf
    for name in [str(x) for x in env.getActiveLinkNames()]:
        lk = env.getLink(name)
        if name == "part" or not len(lk.collision) or not bool(env.getLinkCollisionEnabled(name)) or \
                acm.isCollisionAllowed(name, "part"):
            continue
        if name not in cache:
            cache[name] = [_element_points_mm(lk.collision[k].geometry,
                                              np.asarray(lk.collision[k].origin.matrix(), dtype=np.float64))
                           for k in range(len(lk.collision))]
        W = Pi @ np.asarray(lt[name].matrix(), dtype=np.float64)
        for P, r in cache[name]:
            best = min(best, float(_box_dist_mm(P @ W[:3, :3].T + 1000.0 * W[:3, 3]).min()) - r)
    return best


@needs_core
@pytest.mark.parametrize("part", ["relief", "box"])
def test_fixed_part_batch_clearance_equals_the_per_pose_clearance(tmp_path, part):
    """A fixed part (no external axis): the prefilter reads link frames of a whole batch through tree_fk (pf.tree is
    set) and the certificates take the part clearance from that batch. Over a path near the part, at m = 0 and 8 mm:
    the batch proofs and clearances of all rows equal proven_clear of each row's Tesseract state (1e-6 mm), and every
    certificate of a batch call has c_part equal to that pose's proven_clear less m and 1e-3 mm, and no more than
    Tesseract's smallest link-part distance less m (a separate wide query).

    Both sides of the equalities read the same capsules (pf.caps) and field (round 4 audit: capsules 5 mm thinner than
    the cover passed; Tesseract's distances leave the cover's overshoot and the field's halved walk as slack, about
    19 mm on the relief). So on the box the clearances are also held to a value made apart from collfield: the links'
    own geometry at its distance from the box (_geom_clear_box_mm: radii, lengths, sizes and vertices of each element,
    never collfield.element_capsules; round 5 audit: a check against element_capsules passed a cover 2 mm thinner).
    A proven clearance is a lower bound of the distance less the radius over covers that contain the links
    (partfield.hpp), so every proven row keeps at least the field's margin (pf.margin_mm + m) from the link geometry,
    and its clearance and every certificate's c_part + m + 1e-3 mm is at most the geometry's clearance (+ 1e-6 mm).
    The path ends with the spindle nose 8 mm over the box (geometry; 21 proven rows within 10 mm at m = 0). Covers that overshoot the links (the spindle's
    ball covers, the meshes' capsules) leave slack there; test_box_clearances_hold_to_a_probe_s_own_geometry holds
    bodies whose covers are tight to the same oracle."""
    if part == "relief":
        from test_collfield import _relief_backend
        be, work, sp, program = _relief_backend(tmp_path)
        pts = ([30, 30, 50], [170, 160, 40], [60, 170, 32])
    else:
        be, work, sp, program = _box_backend(tmp_path)
        pts = ([30, 30, 22], [170, 160, 14], [60, 170, 8])      # the spindle nose 48 .. 8 mm over the box top
    cell = be.cell
    tcp = sp.tcp(40.0)
    ends = []
    for p in pts:
        sols = cell.ik(program.down_pose(work, p) @ np.linalg.inv(tcp))
        assert sols
        ends.append(np.asarray(sols[0], float) if not ends else
                    min((np.asarray(s, float) for s in sols), key=lambda s: float(np.abs(s - ends[-1]).sum())))
    Q = np.vstack([a + (b - a) * t for a, b in zip(ends[:-1], ends[1:]) for t in np.linspace(0, 1, 120)])
    cover = None                                       # the links' geometry clearance per row (box only)
    pts = {}
    for m in (0.0, 0.008):
        cell._mgr = None
        cell.in_collision(Q[0], m)
        pf = cell.part_field
        assert pf is not None and pf.tree is not None
        if part == "box" and cover is None:            # per row, apart from the prefilter (the same at every m)
            cover = []
            for i in range(len(Q)):
                cell._solver.setState(cell.joint_names, Q[i])
                cover.append(_geom_clear_box_mm(cell, cell._solver.getState(), pts))
            cover = np.asarray(cover)
        ok_b, clear_b = pf.proofs_q(Q, None, True)
        per = []
        for i in range(len(Q)):
            cell._solver.setState(cell.joint_names, Q[i])
            per.append(pf.proven_clear(cell._solver.getState()))
        ok_p = np.array([o for o, _ in per])
        clear_p = np.array([c for _, c in per])
        assert np.array_equal(np.asarray(ok_b, bool), ok_p), m
        assert ok_p.sum() >= 20 and np.all(np.abs(np.asarray(clear_b) - clear_p)[ok_p] < 1e-6), m
        if cover is not None:
            near = ok_p & (cover < 10.0)               # at m = 8 mm the rows that close are not proven
            assert near.sum() >= (10 if m == 0.0 else 0), (m, int(near.sum()))
            over = np.asarray(clear_b)[ok_p] - cover[ok_p]
            assert np.all(over <= 1e-6), (m, float(over.max()), int(np.argmax(over)))
            low = cover[ok_p] - (pf.margin_mm + 1000.0 * m)      # a proof keeps the margin from the geometry
            assert np.all(low >= -1e-6), (m, float(low.min()), int(np.argmin(low)))
        certs = []
        collfield.COUNTS.clear()
        for k in range(0, len(Q), 40):                 # batches of 40 rows: each certificate taken from its batch
            pf.cache.clear()
            pf.last_cert = None
            cell.in_collision_many(Q[k:k + 40], m, certify=True)
            c = pf.last_cert
            if c is None:
                continue
            qc, _, c_part, _, _ = c
            cell._solver.setState(cell.joint_names, qc)
            st = cell._solver.getState()
            ok_, clear = pf.proven_clear(st)
            from lithocam.robot import TOUCH_TOL_MM       # the part pair's verdict margin carries it (touch is a hit)
            assert ok_ and abs(c_part - (clear - 1000.0 * m - TOUCH_TOL_MM - 1e-3)) < 1e-6, (m, k, c_part, clear)
            sl, _ = T._wide_slacks(cell, np.asarray(qc, float), np.zeros(0), m)        # d - M, M = m (no gap)
            assert c_part <= min([v for kk, v in sl.items() if "part" in kk], default=math.inf) + 1e-6, (m, k, c_part)
            if cover is not None:
                cv = _geom_clear_box_mm(cell, st, pts)
                assert c_part + 1000.0 * m + 1e-3 <= cv + 1e-6, (m, k, c_part, cv)
            certs.append(c)
        assert collfield.COUNTS["tree_proofs"] > 0 and len(certs) >= 3, (m, len(certs), dict(collfield.COUNTS))
    cell._mgr = None


def _mount_probe(cell, kind):
    """A body `probe` on tool0, 150 mm along its z (down at a down pose): "sphere", radius 15 mm, or "disc", a cylinder
    of radius 5 mm and length 4 mm with its axis along tool0 x (its rim faces down). Returns the tool0 -> probe centre
    frame (m)."""
    from tesseract_robotics.tesseract_common import AllowedCollisionMatrix
    from tesseract_robotics.tesseract_environment import (AddLinkCommand, ModifyAllowedCollisionsCommand,
                                                          ModifyAllowedCollisionsType_ADD)
    from tesseract_robotics.tesseract_geometry import Cylinder, Sphere
    from tesseract_robotics.tesseract_scene_graph import Collision, Joint, JointType_FIXED, Link
    from lithocam.robot import _iso
    lk = Link("probe")
    c = Collision()
    M = np.eye(4)
    M[2, 3] = 0.15
    if kind == "sphere":
        c.geometry = Sphere(0.015)
    else:
        c.geometry = Cylinder(0.005, 0.004)
        M[:3, :3] = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
    c.origin = _iso(M)
    lk.collision.push_back(c)
    j = Joint("probe_joint")
    j.parent_link_name, j.child_link_name, j.type = "tool0", "probe", JointType_FIXED
    assert cell.env.applyCommand(AddLinkCommand(lk, j))
    acm = AllowedCollisionMatrix()
    for o in ("tool0", "flange", "wrist_3_link"):
        acm.addAllowedCollision("probe", o, "mounted")
    cell.env.applyCommand(ModifyAllowedCollisionsCommand(acm, ModifyAllowedCollisionsType_ADD))
    cell._mgr = None
    return M


@needs_core
@pytest.mark.parametrize("kind", ["sphere", "disc"])
def test_box_clearances_hold_to_a_probe_s_own_geometry(tmp_path, kind):
    """Round 5 audit: on the cm_pds spindle the covers overshoot the bodies (balls 0.6 x their step past a cylinder,
    capsules past a mesh), so a cover 0.1 mm thinner than built (pf.caps, collfield.py prepare) or cylinder balls
    2 mm thinner (element_capsules) still read as less clearance than the geometry leaves: no oracle sees them there.
    Here the arm carries a probe whose cover is tight: a sphere (its cover is the sphere) or a thin disc (one ball,
    0.385 mm past its rim, under the 2 mm a thinner ball loses). The box's faces lie on the field's grid nodes (box from
    0 mm, 2 mm or 1 mm nodes, 40 mm pad), so over the top face the field reads the face distance exactly; a proof needs
    a free step of 0.05 cell (partfield.cpp min_step) and reads min(lb - step) - r. Rows put the probe at chosen
    geometry clearances g of the top face (0.5 .. 60 mm) at three places, at m = 0 and 8 mm, on the shipped 2 mm field
    and on a 1 mm one. Held to the geometry (_geom_clear_box_mm, not collfield): a proven row keeps
    g >= pf.margin_mm + m and its clearance <= g + 1e-6 mm; the batch clearances equal the per-pose ones. Sphere caps
    0.1 mm thin: on the 2 mm field the proof's own 0.101 mm slack hides it (it proves g >= 1.0 mm and reads g - 0.001:
    still a lower bound, so no oracle of the geometry can see it); on the 1 mm field it proves g = 0.96 mm and reads
    g + 0.049 mm. Disc balls 2 mm thin: it proves g = 0.5 mm and reads 1.5 mm at g = 1.5 mm."""
    be, work, _, program = _box_backend(tmp_path, spindle=False)
    cell = be.cell
    M = _mount_probe(cell, kind)
    tcp = np.eye(4)
    tcp[:3, 3] = M[:3, 3]
    r = 15.0 if kind == "sphere" else 5.0                      # the probe's extent below its centre, mm
    gs = (0.5, 0.96, 0.98, 1.02, 1.06, 1.08, 1.12, 1.2, 1.5, 2.0, 2.4, 5.0, 9.5, 9.7, 30.0, 60.0)
    Q, want = [], []
    for x, y in ((100.0, 100.0), (30.0, 160.0), (170.0, 40.0)):
        for g in gs:
            sols = cell.ik(program.down_pose(work, [x, y, BOX_HI_MM[2] + r + g]) @ np.linalg.inv(tcp))
            assert sols, (x, y, g)
            Q.append(sols[0] if not Q else min(sols, key=lambda s: float(np.abs(s - Q[-1]).sum())))
            want.append(g)
    Q, want = np.asarray(Q, float), np.asarray(want)
    cell.in_collision(Q[0], 0.0)                               # the state solver
    pts = {}
    geo = []
    for i in range(len(Q)):
        cell._solver.setState(cell.joint_names, Q[i])
        geo.append(_geom_clear_box_mm(cell, cell._solver.getState(), pts))
    geo = np.asarray(geo)
    assert np.allclose(geo, want, atol=1e-3), np.c_[want, geo]      # the probe is the body nearest the box
    for cell_mm in (collfield.CELL_MM, 1.0):
        # the shipped field, then a 1 mm one: a proof walks no step under 0.05 cell (partfield.cpp min_step) and
        # keeps eps 1e-3 mm, so at 2 mm a cover 0.1 mm thinner still proves only g >= 1.0 mm and reads g - 0.001
        # (sound, so no geometry oracle can see it); at 1 mm the slack is 0.051 mm and it proves g = 0.96 mm
        cell.part_field = collfield.PartFieldPrefilter(cell, "part", cell_mm=cell_mm)
        for m in (0.0, 0.008):
            cell._mgr = None
            cell.in_collision(Q[0], m)
            pf = cell.part_field
            assert pf is not None and pf.tree is not None and pf.info["cell_mm"] == cell_mm
            ok_b, clear_b = pf.proofs_q(Q, None, True)
            ok_b, clear_b = np.asarray(ok_b, bool), np.asarray(clear_b, float)
            per = []
            for i in range(len(Q)):
                cell._solver.setState(cell.joint_names, Q[i])
                per.append(pf.proven_clear(cell._solver.getState()))
            assert np.array_equal(ok_b, np.array([o for o, _ in per]))
            assert np.all(np.abs(clear_b - np.array([c for _, c in per]))[ok_b] < 1e-6), m
            low = geo[ok_b] - (pf.margin_mm + 1000.0 * m)
            assert np.all(low >= -1e-6), (kind, cell_mm, m, np.c_[geo, ok_b, clear_b])
            over = clear_b[ok_b] - geo[ok_b]
            assert np.all(over <= 1e-6), (kind, cell_mm, m, np.c_[geo, ok_b, clear_b])
            assert ok_b.sum() >= (24 if m == 0.0 else 6), (kind, cell_mm, m, int(ok_b.sum()))
    cell._mgr = None


# ------------------------------------------------------------------------------------------------ refusal branches
@needs_core
def test_part_on_an_arm_joint_refuses():
    """A part held by the tool moves with the arm, which the arm bound leaves out: part_moves_with_arm."""
    cell = _bare_cell()
    from lithocam import robot
    cell.add_box_obstacle("held", (0.1, 0.1, 0.1), (0.0, 0.0, 0.1), parent=robot.TIP)
    pf = collfield.PartFieldPrefilter(cell, "held")
    assert pf._cert_scene_refusal(0.0) == "part_moves_with_arm"
    cell2 = _bare_cell()
    cell2.add_box_obstacle("held", (0.1, 0.1, 0.1), (1.0, 0.0, 0.1))
    assert collfield.PartFieldPrefilter(cell2, "held")._cert_scene_refusal(0.0) is None


@needs_core
def test_slide_below_an_arm_joint_refuses_the_arm_bound():
    """A telescoping slide on the tool (0 .. 0.4 m) lengthens the arm joints' levers by its travel: no arm bound
    (arm_reach). With the slide out, the box on it is farther from the wrist 2 axis than the arm's whole bound for that
    joint read without the slide."""
    from lithocam import robot
    cell = _bare_cell()
    R0 = collfield.PartFieldPrefilter(cell, "part")._reach_bounds([str(n) for n in cell.env.getActiveLinkNames()])
    assert R0 is not None
    _add_link(cell, "tele", robot.TIP, "prismatic", (0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.05, 0.05, 0.05), (0.0, 0.4),
              ext=False)
    pf = collfield.PartFieldPrefilter(cell, "part")
    assert pf._reach_bounds([str(n) for n in cell.env.getActiveLinkNames()]) is None
    pf.reach, pf.reach_ext, pf.cert_why = None, np.zeros(0), None
    assert pf.cert_refusal() == "arm_reach"
    J = cell.env.getJoint(cell.joint_names[4])
    solver = cell.env.getStateSolver()
    solver.setState(cell.joint_names + ["tele"], np.array([0.0, -1.2, 1.2, 0.3, 1.0, 0.2, 0.4]))
    st = solver.getState()
    lt = st.link_transforms
    F, C = collfield._mat(lt["tele_link"]), collfield._mat(lt[str(J.child_link_name)])
    a = C[:3, :3] @ np.asarray(J.axis, float).ravel()
    W = T._surface_points(cell.env.getLink("tele_link")) @ F[:3, :3].T + F[:3, 3] - C[:3, 3]
    far = 1000.0 * float(np.linalg.norm(W - np.outer(W @ a, a), axis=1).max())
    assert far > R0[4], (far, R0)


@needs_core
def test_part_margin_above_the_capsule_gap_refuses(e1, monkeypatch):
    """Tesseract's spindle-part margin (6 mm) above the gap the capsules grow by (0 mm here: the gap read as 0): the
    part term c_p - m would not keep the margin, so the scene issues no certificate (part_margin, every pose of the
    batch counted). The verdicts are not compared: the field proof itself does not keep that margin either."""
    be, work, sp, inv, P, bs = e1
    cell = be.cell
    cell.set_body_clearance({})
    Q, E = T._sweep_e(cell, work, inv, bs, P, step=0.02)
    cell.set_body_clearance({("spindle", "stock"): 6.0})
    try:
        T._cert(cell, Q[:1], E[:1])
        assert cell.part_field.cert_refusal(E) is None           # the gap read as it is: certificates
        with monkeypatch.context() as mp:
            mp.setattr(cell, "part_extra_mm", lambda link: 0.0, raising=False)
            cell._mgr = None
            collfield.COUNTS.clear()
            T._cert(cell, Q, E)
            assert cell.part_field.cert_refusal(E) == "part_margin"
            c = collfield.COUNTS
            assert c["cert_refused.part_margin"] == len(Q) and not c.get("certified_skips") and not c.get("certificates")
    finally:
        cell.set_body_clearance({})
        cell._mgr = None


class _Res:
    def __init__(self, d, a="spindle", b="post"):
        self.distance, self.link_names = d, [a, b]


@needs_core
def test_pair_without_a_finite_distance_issues_no_certificate(e1, monkeypatch):
    """A reported pair whose distance is nan or +-inf: slack -inf and the reason pair_no_distance (a finite pair gives
    d - M). In a sequence such a pose is checked, counted, and issues no certificate."""
    from tesseract_robotics import tesseract_collision as TC
    from tesseract_robotics.tesseract_common import CollisionMarginData
    be, work, sp, inv, P, bs = e1
    cell = be.cell
    cell.set_body_clearance({})
    Q, E = T._sweep_e(cell, work, inv, bs, P, step=0.05)
    T._cert(cell, Q[:1], E[:1])
    pf = cell.part_field
    results = []

    class Map:
        def flattenMoveResults(self, vec):
            vec.extend(results)

    class Mgr:
        def setCollisionObjectsTransform(self, lt):
            pass

        def contactTest(self, res, req):
            pass
    md = CollisionMarginData(0.0)
    md.setCollisionMargin("spindle", "post", 0.004)
    st = SimpleNamespace(link_transforms=None)
    with monkeypatch.context() as mp:
        mp.setattr(TC, "ContactResultMap", Map)
        mp.setattr(TC, "ContactResultVector", list)
        mp.setattr(pf, "cert_manager", lambda: Mgr())
        mp.setattr(pf, "_md", md, raising=False)
        for ds, want in (([0.009], (5.0, None)), ([0.012, 0.007], (3.0, None)), ([math.nan], None),
                         ([0.010, math.inf], None), ([-math.inf], None), ([0.03, math.nan, 0.01], None)):
            results[:] = [_Res(x) for x in ds]
            s, why = pf._pair_slack_mm(st, 0.0)
            if want is None:
                assert s == -math.inf and why == "pair_no_distance", (ds, s, why)
            else:
                assert abs(s - want[0]) < 1e-9 and why is None, (ds, s, why)
    ref = _ref(cell, Q, E)
    monkeypatch.setattr(pf, "_pair_slack_mm", lambda state, m_mm: (-math.inf, "pair_no_distance"))
    collfield.COUNTS.clear()
    assert np.array_equal(T._cert(cell, Q, E), ref)
    c = collfield.COUNTS
    assert not c.get("certificates") and not c.get("certified_skips")
    assert c["cert_refused.pair_no_distance"] > 0


# ------------------------------------------------------------------------------------------------- margin m > 0
def _margin_equal(cell, paths, m):
    try:
        for Q, E in paths:
            cell._mgr = None                   # the cell's manager takes the margin it is built with
            ref = _ref(cell, Q, E, m)
            assert ref.any() and not ref.all()
            cell.part_field.cache.clear()
            collfield.COUNTS.clear()
            got = np.asarray(cell.in_collision_many(Q, m, E, certify=True), bool)
            assert np.array_equal(got, ref), "{} false clears".format(T._false_clears(got, ref))
            assert collfield.COUNTS["certified_skips"] > 0, dict(collfield.COUNTS)
    finally:
        cell._mgr = None


@needs_core
def test_contact_margin_above_zero_certificates_equal_tesseract(tmp_path):
    """m = 15 mm: Tesseract's verdicts at the same margin, with poses skipped, on a small table disc turning the block
    past the tool through the 15 mm band, and on the fixture on the table passing a post 10 mm from its path (a pair
    first beyond the certificate manager's reporting distance). The radii themselves at m > 0:
    test_certificate_radii_equal_the_rule_on_distances_measured_apart."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    be, work, sp, inv, P, bs = T._e1(tmp_path / "a", post=False, fixture=False, diameter=0.05)
    cell = be.cell
    _margin_equal(cell, [T._sweep_e(cell, work, inv, bs, P, step=0.002, off=o)
                         for o in ((0.0, 0.0, 0.0), (-30.0, -40.0, 0.0), (0.0, 0.0, 12.0))], 0.015)
    be, work, sp, inv, P, bs = T._e1(tmp_path / "b", post=False, fixture=True)
    cell = be.cell
    Q, E = T._sweep_e(cell, work, inv, bs, P, step=0.002, off=(0.0, 0.0, 60.0))
    cell.in_collision(Q[0], 0.0, [0.0])
    st = cell._solver.getState()
    tab = collfield._mat(st.link_transforms["turntable_e1_link"])
    corner = math.hypot(0.06 + 0.015, 0.10 + 0.015)            # the fixture's farthest corner from the axis
    u = tab[:3, :3] @ np.array([1.0, 0.0, 0.0])
    c = tab[:3, 3] + u * (corner + 0.010 + 0.02) + tab[:3, :3] @ np.array([0.0, 0.0, 0.12])
    cell.add_box_obstacle("post", (0.04, 0.04, 0.12), tuple(c))
    d = T._distances(cell, Q, E, "fixture", "post")
    assert 9.0 < float(np.min(d)) < 11.0, float(np.min(d))
    _margin_equal(cell, [(Q, E)], 0.015)


# ------------------------------------------------------------------------------------- margins that change later
@needs_core
def test_a_raised_margin_or_clearance_is_used_at_once(e1):
    """A pose 8 to 12 mm from the post: free at m = 0, so the cell's managers exist; then the same pose at m = 20 mm and
    with a 20 mm spindle-post clearance must be in contact on every path (in_collision with and without the field,
    in_collision_many, the swept cast). Before 2026-12-05 the manager kept the margin it was first built with, and
    the higher margin read free on the paths that use it."""
    be, work, sp, inv, P, bs = e1
    cell = be.cell
    cell.set_body_clearance({})
    Q, E, d = _approach(cell, work, inv, bs, P)
    k = int(np.flatnonzero((d > 8.0) & (d < 12.0))[0])
    q, e = Q[k], E[k]
    try:
        for field in ("1", "0"):
            os.environ["LITHOCAM_COLLISION_FIELD"] = field
            cell._mgr = None
            assert not cell.in_collision(q, 0.0, e)
            assert cell.in_collision(q, 0.02, e), field
            assert not cell.in_collision(q, 0.0, e)
            assert cell.in_collision_many(q[None], 0.02, e[None])[0], field
            assert cell.in_collision_many(q[None], 0.02, e[None], certify=False)[0], field
            assert not cell.in_collision_swept(q, q, 0.0, e, e)
            assert cell.in_collision_swept(q, q, 0.02, e, e), field
            cell.set_body_clearance({("spindle", "pedestal"): 20.0})
            assert cell.in_collision(q, 0.0, e) and cell.in_collision_many(q[None], 0.0, e[None])[0], field
            assert cell.in_collision_swept(q, q, 0.0, e, e), field
            cell.set_body_clearance({})
            assert not cell.in_collision(q, 0.0, e)
    finally:
        os.environ["LITHOCAM_COLLISION_FIELD"] = "1"
        cell.set_body_clearance({})
        cell._mgr = None


def _near_block(tmp, n=None):
    """The block cell without post and fixture (a 50 mm table disc) and the tool 12 mm over the block's sweep: the
    part pair passes the 20 mm band, so poses are free at m = 0 and in contact at m = 20 mm, and the field does not
    prove the part clear near it (the check falls back to the cell's own manager)."""
    be, work, sp, inv, P, bs = T._e1(tmp, post=False, fixture=False, diameter=0.05)
    Q, E = T._sweep_e(be.cell, work, inv, bs, P, step=0.01, off=(0.0, 0.0, 12.0))
    return be.cell, Q, E, (work, inv, bs, P)


@needs_core
def test_a_stale_batch_of_one_row_on_two_axes_takes_the_whole_row(slide):
    """in_collision_many of one row with a 1-D ext of two axis values (a table and a slide) when the manager is
    rebuilt (none yet, another margin, a clearance change): the answer of in_collision, no crash. Before 2026-12-05
    the rebuild read ext[0], one value, for two axes (ValueError), while a warm cell answered."""
    cell, q, v0 = slide
    try:
        for e in (np.array([0.0, v0 + 2 * math.pi]), np.array([0.0, v0])):      # free, then the sled on the spindle
            want = {m: bool(cell.in_collision(q, m, e)) for m in (0.02, 0.0)}
            cell._mgr = None
            assert bool(cell.in_collision_many(q[None], 0.0, e)[0]) == want[0.0]
            assert bool(cell.in_collision_many(q[None], 0.02, e)[0]) == want[0.02]
            assert bool(cell.in_collision_many(q[None], 0.0, e, certify=False)[0]) == want[0.0]
            cell.set_body_clearance({("spindle", "pedestal"): 5.0})
            assert bool(cell.in_collision_many(q[None], 0.0, e)[0]) == bool(cell.in_collision(q, 0.0, e))
            cell.set_body_clearance({})
        assert want[0.0] and not bool(cell.in_collision(q, 0.0, np.array([0.0, v0 + 2 * math.pi])))
    finally:
        cell.set_body_clearance({})
        cell._mgr = None


@needs_core
def test_a_batch_after_a_margin_change_checks_at_the_new_margin_near_the_part(tmp_path):
    """Near the part (the field falls back to the cell's manager): the manager is built at m = 0 first, then the batch
    at m = 20 mm (certificates on and off) gives Tesseract's verdicts at 20 mm, and back at 0. in_collision_many must
    rebuild the manager itself (Cell._stale): with the old test only in_collision did, before any batch."""
    cell, Q, E, _ = _near_block(tmp_path)
    ref20 = _ref(cell, Q, E, 0.02)
    ref0 = _ref(cell, Q, E, 0.0)
    assert (ref20 & ~ref0).sum() >= 5 and not ref20.all(), (ref20.sum(), ref0.sum())
    try:
        for certify in (True, False):
            cell.in_collision_many(Q[:1], 0.0, E[:1], certify=certify)          # the managers at m = 0
            assert cell._mgr_margin == 0.0
            got = np.asarray(cell.in_collision_many(Q, 0.02, E, certify=certify), bool)
            assert np.array_equal(got, ref20), (certify, T._false_clears(got, ref20))
            got = np.asarray(cell.in_collision_many(Q, 0.0, E, certify=certify), bool)
            assert np.array_equal(got, ref0), (certify, T._false_clears(got, ref0))
    finally:
        cell._mgr = None


@needs_core
def test_a_swept_batch_after_a_margin_change_checks_at_the_new_margin(tmp_path, monkeypatch):
    """The GPU swept clear on (LITHOCAM_GPU_SWEPT=1): segments near the part, the manager built at m = 0, then
    in_collision_swept_many at m = 20 mm gives the casts at 20 mm one by one, and back at 0; the cell's manager is
    the one of the margin asked (Cell._stale in the swept batch), also after a batch the GPU cleared whole (no
    Bullet cast rebuilt it on the way: every later consumer keys on the margin too, so this is the only place the
    rebuild shows)."""
    from test_gpu_clear import _need_gpu
    from lithocam.gpu import clear as GC
    from lithocam.gpu import swept as SW
    _need_gpu()
    for k, v in ((GC.ENV_SWITCH, "1"), (SW.ENV_SWITCH, "1"), ("LITHOCAM_GPU_CLEAR_MIN_BATCH", "1"),
                 ("LITHOCAM_GPU_SWEPT_MIN_BATCH", "1"), ("LITHOCAM_GPU_CLEAR_RESERVE_MB", "0"),
                 ("LITHOCAM_GPU_CLEAR_SPOT", "0")):
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("LITHOCAM_FORCE_CPU", raising=False)
    cell, Q, E, geo = _near_block(tmp_path)
    QA, QB, EA, EB = Q[:-1], Q[1:], E[:-1], E[1:]
    try:
        if cell._gpu_swept() is None:
            pytest.skip("no GPU swept clear")
        ref = {m: np.array([bool(cell.in_collision_swept(QA[i], QB[i], m, EA[i], EB[i])) for i in range(len(QA))])
               for m in (0.02, 0.0)}
        assert (ref[0.02] & ~ref[0.0]).sum() >= 5 and not ref[0.02].all(), (ref[0.02].sum(), ref[0.0].sum())
        for m in (0.02, 0.0):
            cell.in_collision(QA[0], 0.0 if m else 0.02, EA[0])                  # the managers at the other margin
            got = np.asarray(cell.in_collision_swept_many(QA, QB, m, EA, EB), bool)
            assert np.array_equal(got, ref[m]), (m, T._false_clears(got, ref[m]))
            assert cell._mgr_margin == m
        Qf, Ef = T._sweep_e(cell, *geo, step=0.05, off=(0.0, 0.0, 150.0))     # far over the block: all cleared
        for m in (0.02, 0.0):
            cell.in_collision(Qf[0], 0.0 if m else 0.02, Ef[0])
            n0 = SW.COUNTS["certified"]
            assert not np.asarray(cell.in_collision_swept_many(Qf[:-1], Qf[1:], m, Ef[:-1], Ef[1:]), bool).any()
            assert SW.COUNTS["certified"] - n0 == len(Qf) - 1, (m, SW.COUNTS["certified"] - n0)
            assert cell._mgr_margin == m, m
    finally:
        GC.release_slot()
        cell._mgr = None