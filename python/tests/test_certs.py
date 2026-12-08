# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Safe-ball certificates with body clearances and external axes (lithocam.collfield.PartFieldPrefilter.check_sequence,
docs/COLLISION.md section 4).

The tests state: in_collision_many with certificates gives Tesseract's own answer pose by pose (no field, no
certificate, no cache) on cells with per-pair margins and with a table turning as E1; LITHOCAM_CERT=0 turns them off;
the displacement bounds hold on dense samples (arm, E1 table, both axes of a tilt-turn positioner); a boundary set of
poses just under and just over each certificate edge lands on the side the rule says, and every pose just under is
free for Tesseract; a second boundary set takes its edges from values made here (radii by hand, dense arm levers,
distances from a separate wide query), not from the prefilter; each bound term has a planted fault that the
equivalence check catches. LITHOCAM_GPU_CLEAR x LITHOCAM_CERT x ext given or None give one verdict. The GPU swept
clear's external-axis term has its own planted fault (needs a CUDA device). The terms one by one:
test_certs_terms.py."""
import math
import os

import numpy as np
import pytest

from lithocam import collfield
from needs_core import needs_core  # noqa: E402

GPU_SWITCHES = ("LITHOCAM_GPU_CLEAR", "LITHOCAM_GPU_SWEPT", "LITHOCAM_GPU_SELF", "LITHOCAM_GPU_CONTACT")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in GPU_SWITCHES:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("LITHOCAM_COLLISION_FIELD", "1")
    monkeypatch.delenv("LITHOCAM_CERT", raising=False)
    yield


def _ref(cell, Q, E=None):
    """Tesseract alone: every pose on the full scene, no field, no certificate, no cache."""
    old = os.environ.get("LITHOCAM_COLLISION_FIELD")
    os.environ["LITHOCAM_COLLISION_FIELD"] = "0"
    try:
        return np.array([cell.in_collision(Q[i], 0.0, None if E is None else E[i]) for i in range(len(Q))])
    finally:
        os.environ["LITHOCAM_COLLISION_FIELD"] = old if old is not None else "1"


def _cert(cell, Q, E=None):
    cell.part_field.cache.clear()
    return np.asarray(cell.in_collision_many(Q, 0.0, E, certify=True), bool)


def _false_clears(got, ref):
    return int(np.count_nonzero(~got & ref))


# ------------------------------------------------------------------------------------------------- cells and paths
def _bs():
    from test_gpu_clear import _bs as b
    return b()


def _e1(tmp, post=True, fixture=True, diameter=0.3):
    """The block cell (tools/bench_stages.build_fixture) with its table turning as E1, a fixture box standing on the
    table beside the block (turns with it) and a post fixed in the world beside the tool's region."""
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import planner, program
    bs = _bs()
    try:
        be0, work, sp, inv, P = bs.build_fixture(tmp)
    except RuntimeError as e:
        pytest.skip(str(e))
    be = planner.CellBackend("ur10e", program.CELLS, sp, str(tmp / "block.obj"), work,
                             {"diameter": diameter, "height": 0.04, "driven": "e1"}, part_convex=True)
    be.set_tool_mode("spindle")
    cell = be.cell
    if fixture:
        cell.add_box_obstacle("fixture", (0.03, 0.03, 0.12), (-0.06, -0.10, 0.12), parent="turntable_e1_link")
        cell.allow_collision("fixture", "turntable_e1_link", "stands on it")
        cell.allow_collision("fixture", "part", "beside it")
    if post:
        o = work[:3, 3]
        cell.add_box_obstacle("post", (0.04, 0.04, 0.5), (o[0] + 0.30, o[1] + 0.06, 0.25))
    return be, work, sp, inv, P, bs


def _ik_path(cell, work, inv, bs, pts, spin=0.4, per_leg=80):
    """Joint-linear path through the IK solutions of down poses at pts (mm, work frame), branch nearest the last."""
    from lithocam.studio import program
    qs = []
    for p in pts:
        sols = cell.ik(program.down_pose(work, np.asarray(p, float)) @ bs._rz(spin) @ inv)
        if not sols:
            continue
        sols = [np.asarray(s, float) for s in sols]
        qs.append(sols[0] if not qs else min(sols, key=lambda s: float(np.abs(s - qs[-1]).sum())))
    assert len(qs) >= 2
    return np.vstack([a + (b - a) * t for a, b in zip(qs[:-1], qs[1:])
                      for t in np.linspace(0.0, 1.0, per_leg, endpoint=False)] + [qs[-1][None]])


def _distances(cell, Q, E, a, b):
    """Tesseract's distance (mm) between links a and b at each pose (inf when farther than 0.3 m)."""
    from tesseract_robotics.tesseract_collision import (ContactRequest, ContactResultMap, ContactResultVector,
                                                        ContactTestType_ALL)
    from tesseract_robotics.tesseract_common import CollisionMarginData
    if cell._mgr is None:
        cell.in_collision(Q[0], 0.0, E[0])                 # builds the state solver
    env = cell.env
    m = env.getDiscreteContactManager()
    m.setActiveCollisionObjects(env.getActiveLinkNames())
    m.setCollisionMarginData(CollisionMarginData(0.3))
    out = []
    names = cell.joint_names + cell.ext_joints
    for i in range(len(Q)):
        cell._solver.setState(names, np.concatenate([Q[i], E[i]]))
        st = cell._solver.getState()
        m.setCollisionObjectsTransform(st.link_transforms)
        r = ContactResultMap()
        m.contactTest(r, ContactRequest(ContactTestType_ALL))
        v = ContactResultVector()
        r.flattenMoveResults(v)
        d = [1000.0 * float(v[k].distance) for k in range(len(v)) if {str(v[k].link_names[0]),
                                                                       str(v[k].link_names[1])} == {a, b}]
        out.append(min(d) if d else math.inf)
    return np.asarray(out)


@pytest.fixture(scope="module")
def e1(tmp_path_factory):
    return _e1(tmp_path_factory.mktemp("certs_e1"))


def _sweep_e(cell, work, inv, bs, P, step=0.004, off=(0.0, 0.0, 0.0)):
    """One tool pose near the block, the table turning a whole turn in small steps: the block and the fixture pass
    the tool."""
    p = P + np.asarray(off, float)
    q = _ik_path(cell, work, inv, bs, [p, p + [0.0, 0.0, 5.0]], per_leg=1)[0]
    E = np.arange(-math.pi, math.pi, step)[:, None]
    return np.repeat(q[None], len(E), axis=0), E


def _mixed_path(cell, work, inv, bs, P, n=4000, seed=1):
    """The tool moving past the block (close to it) and towards the post while the table turns, in steps of about a
    tenth of a millimetre at the tool: q and E1 both change."""
    pts = [P + [90.0, -60.0, 10.0], P + [35.0, 0.0, 0.0], P + [25.0, 20.0, 10.0], P + [120.0, 40.0, 30.0],
           P + [170.0, 0.0, 60.0], P + [60.0, 80.0, 20.0]]
    Q = _ik_path(cell, work, inv, bs, pts, per_leg=n // 5)
    E = np.linspace(-0.6, 0.9, len(Q))[:, None] + 0.15 * np.sin(np.linspace(0, 9, len(Q)))[:, None]
    return Q, E


def _with_clearances(cell, Q, E):
    """Body clearances with the spindle-post gap at the median spindle-post distance of the path, so the path has
    poses inside and outside that gap. Returns the gap (mm)."""
    d = _distances(cell, Q, E, "spindle", "post")
    fin = d[np.isfinite(d) & (d > 0)]
    assert len(fin) > 20, "the path never comes near the post"
    gap = float(np.clip(np.median(fin), 25.0, 120.0))
    cell.set_body_clearance({("spindle", "stock"): 6.0, ("arm", "stock"): 12.0, ("spindle", "pedestal"): gap,
                             ("arm", "pedestal"): 5.0, ("spindle", "table"): 4.0})
    return gap


# ------------------------------------------------------------------------------------------------ equivalence
@needs_core
def test_e1_turntable_certificates_equal_tesseract(e1):
    """Table turning as E1, no clearances: certificates now run (they were off with external axes) and the verdicts
    are Tesseract's, on a whole-turn sweep of the table and on a path where the arm and the table both move."""
    be, work, sp, inv, P, bs = e1
    cell = be.cell
    cell.set_body_clearance({})
    for k, (Q, E) in enumerate((_sweep_e(cell, work, inv, bs, P), _mixed_path(cell, work, inv, bs, P))):
        ref = _ref(cell, Q, E)
        assert not ref.all() and (ref.any() or k == 1)
        collfield.COUNTS.clear()
        got = _cert(cell, Q, E)
        assert np.array_equal(got, ref), "{} differ, {} false clears".format(int((got != ref).sum()),
                                                                          _false_clears(got, ref))
        c = collfield.COUNTS
        assert c["certified_skips"] > 0 and c["cert_poses"] == len(Q), dict(c)
        assert not any(c.get("cert_refused." + r) for r in ("off", "ext_reach", "arm_reach", "part_margin"))


@needs_core
def test_e1_with_body_clearances_certificates_equal_tesseract(e1):
    """Table as E1 and per-pair margins (a spindle-post gap that the path enters and leaves): Tesseract's verdicts,
    and some certificates are set by a pair with a gap."""
    be, work, sp, inv, P, bs = e1
    cell = be.cell
    cell.set_body_clearance({})
    Q, E = _mixed_path(cell, work, inv, bs, P)
    gap = _with_clearances(cell, Q, E)
    try:
        ref = _ref(cell, Q, E)
        d = _distances(cell, Q, E, "spindle", "post")
        assert ((d < gap) & ref).any() and ((d > gap + 2) & ~ref).any()     # inside the gap and out of it
        collfield.COUNTS.clear()
        got = _cert(cell, Q, E)
        assert np.array_equal(got, ref), "{} false clears".format(_false_clears(got, ref))
        assert collfield.COUNTS["certified_skips"] > 0, dict(collfield.COUNTS)
        Qs, Es = _sweep_e(cell, work, inv, bs, P)
        assert np.array_equal(_cert(cell, Qs, Es), _ref(cell, Qs, Es))
    finally:
        cell.set_body_clearance({})


@needs_core
def test_relief_with_body_clearances_certificates_equal_tesseract(tmp_path):
    """No external axis, per-pair margins on the part and on a post: certificates now run (they were off with body
    clearances) and give Tesseract's verdicts."""
    from test_collfield import _relief_backend
    be, work, sp, program = _relief_backend(tmp_path)
    cell = be.cell
    o = work[:3, 3]
    cell.add_box_obstacle("post", (0.04, 0.04, 0.5), (o[0] + 0.25, o[1] + 0.1, 0.25))
    tcp = sp.tcp(40.0)
    ends = []
    for p in ([30, 30, 60], [170, 160, 45], [190, 100, 40], [60, 170, 30]):
        sols = cell.ik(program.down_pose(work, p) @ np.linalg.inv(tcp))
        assert sols
        ends.append(np.asarray(sols[0], float) if not ends else
                    min((np.asarray(s, float) for s in sols), key=lambda s: float(np.abs(s - ends[-1]).sum())))
    Q = np.vstack([a + (b - a) * t for a, b in zip(ends[:-1], ends[1:]) for t in np.linspace(0, 1, 200)])
    noisy = Q + np.random.default_rng(5).normal(0, 0.03, Q.shape) * (np.arange(len(Q)) % 7 == 0)[:, None]
    for g in (0.0, 8.0, 30.0):
        cell.set_body_clearance({("spindle", "stock"): g, ("arm", "stock"): g / 2, ("spindle", "pedestal"): 3 * g})
        for X in (Q, noisy):
            ref = _ref(cell, X)
            collfield.COUNTS.clear()
            got = _cert(cell, X)
            assert np.array_equal(got, ref), "gap {}: {} false clears".format(g, _false_clears(got, ref))
            assert collfield.COUNTS["certified_skips"] > 0
    cell.set_body_clearance({})


@needs_core
def test_switch_off_checks_every_pose_and_counts_the_reason(e1, monkeypatch):
    be, work, sp, inv, P, bs = e1
    cell = be.cell
    Q, E = _sweep_e(cell, work, inv, bs, P, step=0.02)
    ref = _ref(cell, Q, E)
    monkeypatch.setenv("LITHOCAM_CERT", "0")
    collfield.COUNTS.clear()
    assert np.array_equal(_cert(cell, Q, E), ref)
    c = collfield.COUNTS
    assert c["cert_refused.off"] == len(Q) and not c.get("certified_skips") and not c.get("cert_poses")
    assert collfield.cert_share(c) == 0.0


# ------------------------------------------------------------------------------------------ displacement bounds
def _surface_points(lk):
    """Points of the link's collision geometry in its frame: mesh vertices, box corners, cylinder rims."""
    P = []
    for k in range(len(lk.collision)):
        c = lk.collision[k]
        g = c.geometry
        O = collfield._mat(c.origin)
        t = int(g.getType())
        if t in collfield._GEO_MESHES:
            V = collfield._vertices(g)
        elif t == collfield._GEO_BOX:
            x, y, z = float(g.getX()) / 2, float(g.getY()) / 2, float(g.getZ()) / 2
            V = np.array([[a, b, c_] for a in (-x, x) for b in (-y, y) for c_ in (-z, z)])
        elif t == collfield._GEO_CYLINDER:
            r, h = float(g.getRadius()), float(g.getLength()) / 2
            th = np.linspace(0, 2 * math.pi, 24, endpoint=False)
            V = np.vstack([np.c_[r * np.cos(th), r * np.sin(th), np.full(24, z)] for z in (-h, h)])
        else:
            continue
        P.append(V @ O[:3, :3].T + O[:3, 3])
    return np.vstack(P) if P else np.zeros((0, 3))


def _worst_ratio(cell, pairs, Rarm, Rx, links):
    """Largest (point move) / (bound) over the links' points and the pose pairs; bound = dq + de (mm)."""
    names = cell.joint_names + cell.ext_joints
    env = cell.env
    pts = {n: _surface_points(env.getLink(n)) for n in links}
    worst = 0.0
    for (qa, ea), (qb, eb) in pairs:
        X = []
        for q, e in ((qa, ea), (qb, eb)):
            cell._solver.setState(names, np.concatenate([q, e]))
            st = cell._solver.getState()
            lt = st.link_transforms
            X.append({n: pts[n] @ collfield._mat(lt[n])[:3, :3].T + collfield._mat(lt[n])[:3, 3] for n in links})
        bound = float(np.abs(qb - qa) @ Rarm) + float(np.abs(eb - ea) @ Rx)
        for n in links:
            if len(pts[n]):
                mv = 1000.0 * float(np.max(np.linalg.norm(X[1][n] - X[0][n], axis=1)))
                worst = max(worst, mv / max(bound, 1e-12))
    return worst


@needs_core
def test_e1_displacement_bound_holds_and_a_smaller_table_term_fails(e1):
    """No point of any body moves farther than dq + de between two poses (R, Rx of the prefilter), for arm moves,
    table turns and both; the table term is tight (the disc rim and the block reach it), so 0.9 Rx fails."""
    be, work, sp, inv, P, bs = e1
    cell = be.cell
    cell.set_body_clearance({})
    Q, E = _mixed_path(cell, work, inv, bs, P, n=200)
    _cert(cell, Q[:2], E[:2])
    pf = cell.part_field
    R, Rx = pf.reach, pf.reach_ext
    assert R is not None and Rx is not None and len(Rx) == 1 and Rx[0] > 100.0
    rng = np.random.default_rng(2)
    links = [str(n) for n in cell.env.getActiveLinkNames() if len(cell.env.getLink(str(n)).collision)]
    pairs = []
    for _ in range(60):
        i = int(rng.integers(len(Q)))
        qa, ea = Q[i], E[i]
        kind = rng.integers(3)
        dq = rng.normal(0, 0.05, 6) * (kind != 1)
        de = rng.normal(0, 0.3, 1) * (kind != 0)
        pairs.append(((qa, ea), (qa + dq, ea + de)))
    assert _worst_ratio(cell, pairs, R, Rx, links) <= 1.0 + 1e-9
    ext_only = [n for n in links if n in ("part", "fixture", "turntable_e1_link")]
    table = [p for p in pairs if not np.any(p[0][0] != p[1][0])]
    w = _worst_ratio(cell, table, R, Rx, ext_only)
    assert 0.9 < w <= 1.0 + 1e-9, w                                   # tight: a planted 0.9 Rx is exceeded
    assert _worst_ratio(cell, table, R, 0.9 * Rx, ext_only) > 1.0


def _positioner(tmp):
    """A ur10e cell with a tilt-turn positioner: A turns about x at (0.9, 0, 0.6), C about z on A's plate 0.12 m up,
    a plate on A and a work box off C's axis."""
    pytest.importorskip("tesseract_robotics")
    from tesseract_robotics.tesseract_common import Isometry3d, Translation3d
    from tesseract_robotics.tesseract_environment import AddLinkCommand
    from tesseract_robotics.tesseract_geometry import Box
    from tesseract_robotics.tesseract_scene_graph import (Collision, Joint, JointLimits, JointType_REVOLUTE, Link,
                                                          Visual)
    from lithocam import robot
    cell = robot.Cell("ur10e")

    def add(name, parent, xyz, axis, box):
        lk = Link(name + "_link")
        c, v = Collision(), Visual()
        g = Box(*box)
        c.geometry, v.geometry = g, g
        lk.collision.push_back(c)
        lk.visual.push_back(v)
        j = Joint(name)
        j.parent_link_name = parent
        j.child_link_name = name + "_link"
        j.type = JointType_REVOLUTE
        j.axis = np.asarray(axis, float)
        j.limits = JointLimits(-2 * math.pi, 2 * math.pi, 0.0, 1.0, 1.0, 1.0)
        j.parent_to_joint_origin_transform = Isometry3d.Identity() * Translation3d(*xyz)
        assert cell.env.applyCommand(AddLinkCommand(lk, j))
    add("pos_a", "world", (0.9, 0.0, 0.6), (1.0, 0.0, 0.0), (0.4, 0.4, 0.03))
    add("pos_c", "pos_a_link", (0.0, 0.0, 0.12), (0.0, 0.0, 1.0), (0.3, 0.3, 0.02))
    cell.ext_joints = ["pos_a", "pos_c"]
    cell.ext_values = np.zeros(2)
    cell._mgr = None
    cell.add_box_obstacle("work", (0.1, 0.06, 0.25), (0.08, 0.05, 0.14), parent="pos_c_link")
    cell.in_collision(np.zeros(6), 0.0, [0.0, 0.0])
    return cell


@needs_core
def test_positioner_reach_per_axis_holds_and_each_axis_term_is_needed(tmp_path):
    """Two-axis positioner: Rx per axis (the turn axis C exactly about its line; the tilt axis A through the joint
    origins, C moving between) bounds every point's move; zeroing either axis's term is exceeded."""
    cell = _positioner(tmp_path)
    pf = collfield.PartFieldPrefilter(cell, "work")
    Rx = pf._ext_reach_bounds()
    assert Rx is not None and len(Rx) == 2 and np.all(Rx > 0)
    rng = np.random.default_rng(4)
    q = np.zeros(6)
    pairs = []
    for k in range(90):
        ea = rng.uniform(-math.pi, math.pi, 2)
        de = rng.normal(0, 0.2, 2) * [(k % 3) != 1, (k % 3) != 0]
        pairs.append(((q, ea), (q, ea + de)))
    links = ["pos_a_link", "pos_c_link", "work"]
    zero = np.zeros(6)
    assert _worst_ratio(cell, pairs, zero, Rx, links) <= 1.0 + 1e-9
    assert _worst_ratio(cell, pairs, zero, Rx * [0.0, 1.0], links) > 1.0      # without the tilt term
    assert _worst_ratio(cell, pairs, zero, Rx * [1.0, 0.0], links) > 1.0      # without the turn term
    # C's own radius is exact: the work box's far corner about C's line
    w = _worst_ratio(cell, [p for p in pairs if p[0][1][0] == p[1][1][0]], zero, Rx, ["work", "pos_c_link"])
    assert w > 0.9


# ------------------------------------------------------------------- independent references (no prefilter values)
def _table_radius_mm(cell, q):
    """The largest distance of a point of any body that turns with E1 from E1's axis, by hand: the links that move when
    only E1 moves, their geometry's points in the table frame, the radius in the table's xy plane."""
    env = cell.env
    names = [str(n) for n in env.getActiveLinkNames() if len(env.getLink(str(n)).collision)
             and bool(env.getLinkCollisionEnabled(str(n)))]
    F = []
    for e in (0.0, 0.3):
        cell._solver.setState(cell.joint_names + cell.ext_joints, np.concatenate([q, [e]]))
        st = cell._solver.getState()
        lt = st.link_transforms
        F.append({n: collfield._mat(lt[n]) for n in names})
    tab = F[0]["turntable_e1_link"]
    r = 0.0
    for n in names:
        if np.allclose(F[0][n], F[1][n]):
            continue
        W = _surface_points(env.getLink(n)) @ F[0][n][:3, :3].T + F[0][n][:3, 3]
        L = (W - tab[:3, 3]) @ tab[:3, :3]
        r = max(r, 1000.0 * float(np.hypot(L[:, 0], L[:, 1]).max()))
    return r


def _dense_arm_reach(cell, q0, n=300, seed=1):
    env = cell.env
    names = [str(n_) for n_ in env.getActiveLinkNames() if len(env.getLink(str(n_)).collision) and str(n_) != "part"
             and bool(env.getLinkCollisionEnabled(str(n_)))]
    pts = {n_: _surface_points(env.getLink(n_)) for n_ in names}
    allj = cell.joint_names + cell.ext_joints
    e0 = np.zeros(len(cell.ext_joints))

    def frames(q):
        cell._solver.setState(allj, np.concatenate([q, e0]))
        st = cell._solver.getState()
        lt = st.link_transforms
        return {k: collfield._mat(lt[k]) for k in set(names) | {str(env.getJoint(j).child_link_name)
                                                              for j in cell.joint_names}}
    rng = np.random.default_rng(seed)
    lim = np.asarray(cell.limits, float)
    samples = [lim[:, 0] + rng.random(len(lim)) * (lim[:, 1] - lim[:, 0]) for _ in range(n)]
    Rm = np.zeros(len(cell.joint_names))
    for j, jn in enumerate(cell.joint_names):
        J = env.getJoint(jn)
        ax = np.asarray(J.axis, float).ravel()
        ch = str(J.child_link_name)
        q1 = np.array(q0, float)
        q1[j] += 0.3
        F0, F1 = frames(q0), frames(q1)
        below = [k for k in names if not np.allclose(F0[k], F1[k])]
        for q in samples:
            F = frames(q)
            o, a = F[ch][:3, 3], F[ch][:3, :3] @ ax
            for k in below:
                W = pts[k] @ F[k][:3, :3].T + F[k][:3, 3] - o
                Rm[j] = max(Rm[j], 1000.0 * float(np.linalg.norm(W - np.outer(W @ a, a), axis=1).max()))
    return Rm


def _wide_slacks(cell, q, e, margin=0.0):
    """{(a, b): d - M} (mm) of every pair within 300 mm at (q, e): a separate Tesseract query (contact distance
    300 mm), M the pair's verdict margin (cell.margin_data, max(m, gap))."""
    from tesseract_robotics.tesseract_collision import (ContactRequest, ContactResultMap, ContactResultVector,
                                                        ContactTestType_ALL)
    from tesseract_robotics.tesseract_common import CollisionMarginData
    env = cell.env
    m = env.getDiscreteContactManager()
    m.setActiveCollisionObjects(env.getActiveLinkNames())
    m.setCollisionMarginData(CollisionMarginData(0.3))
    md = cell.margin_data(margin)
    cell._solver.setState(cell.joint_names + cell.ext_joints, np.concatenate([q, e]))
    st = cell._solver.getState()
    m.setCollisionObjectsTransform(st.link_transforms)
    r = ContactResultMap()
    m.contactTest(r, ContactRequest(ContactTestType_ALL))
    v = ContactResultVector()
    r.flattenMoveResults(v)
    out = {}
    for k in range(len(v)):
        a, b = str(v[k].link_names[0]), str(v[k].link_names[1])
        s = 1000.0 * (float(v[k].distance) - float(md.getCollisionMargin(a, b)))
        out[(a, b)] = min(out.get((a, b), math.inf), s)
    return out, st


# ------------------------------------------------------------------------------------------------ boundary set
def _one(cell, q, e):
    """Check a single pose as a sequence (fresh cache): the certificate it issues, or None."""
    pf = cell.part_field
    pf.cache.clear()
    pf.last_cert = None
    cell.in_collision_many(q[None], 0.0, e[None], certify=True)
    return pf.last_cert


def _skipped(cell, qc, ec, q, e):
    """Was (q, e) covered by the certificate of (qc, ec) (the sequence [issuing pose, pose])?"""
    pf = cell.part_field
    pf.cache.clear()
    before = collfield.COUNTS["certified_skips"]
    cell.in_collision_many(np.vstack([qc, q]), 0.0, np.vstack([ec, e]), certify=True)
    return collfield.COUNTS["certified_skips"] - before == 1


@needs_core
def test_boundary_poses_land_on_the_side_the_rule_says_and_just_under_is_free(e1):
    """For certificates near contact on the cell with clearances, poses at 0.999 and 1.001 of the edge along a table
    turn, an arm move and both: just under is covered, just over is checked, and Tesseract finds every pose just
    under free. Kinds seen: the part term binds, the pair term binds, a pair with a gap sets the slack."""
    be, work, sp, inv, P, bs = e1
    cell = be.cell
    cell.set_body_clearance({})
    Q, E = _mixed_path(cell, work, inv, bs, P, n=1000)
    _with_clearances(cell, Q, E)
    Qs, Es = _sweep_e(cell, work, inv, bs, P, step=0.01)
    Q, E = np.vstack([Qs[::3], Q[::4]]), np.vstack([Es[::3], E[::4]])    # near the block, then past the post
    try:
        pf = cell.part_field
        _cert(cell, Q[:1], E[:1])
        R, Rx = pf.reach, pf.reach_ext
        rng = np.random.default_rng(7)
        kinds, under = {}, []
        for i in range(len(Q)):
            c = _one(cell, Q[i], E[i])
            if c is None:
                continue
            qc, ec, c_part, c_pair, sp_ = c
            for mode in ("e", "q", "qe"):
                u = rng.normal(size=6) * (mode != "e")
                u = u / max(np.linalg.norm(u), 1e-12) * 0.01 if mode != "e" else u
                w = np.array([rng.choice([-1.0, 1.0]) * 0.01]) * (mode != "q")
                a = float(np.abs(u) @ R)               # dq per unit t
                b = float(np.abs(w) @ Rx)              # de per unit t
                t_edge = min(c_part / (a + 2 * b), c_pair / (a + b))
                part_binds = c_part / (a + 2 * b) < c_pair / (a + b)
                for f, want in ((0.999, True), (1.001, False)):
                    q, e = qc + f * t_edge * u, ec + f * t_edge * w
                    assert _skipped(cell, qc, ec, q, e) == want, (mode, f, c_part, c_pair)
                    if want:
                        under.append((q, e))
                key = "part" if part_binds else ("gap_pair" if sp_ is not None and sp_[3] > 0 else "pair")
                kinds[key + "_" + mode] = kinds.get(key + "_" + mode, 0) + 1
        Qu = np.array([u[0] for u in under])
        Eu = np.array([u[1] for u in under])
        assert not _ref(cell, Qu, Eu).any(), "a pose under a certificate edge is in contact"
        assert kinds.get("part_e") and kinds.get("pair_e", 0) + kinds.get("gap_pair_e", 0), kinds
        assert any(k.startswith("gap_pair") for k in kinds), kinds
        assert len(under) >= 30, len(under)
    finally:
        cell.set_body_clearance({})


def _probe(rng, mode):
    """A direction (u per arm joint, w for E1), 0.01 rad per unit: a table turn (e), an arm move (q), one arm joint (j),
    or both (qe)."""
    u = np.zeros(6)
    if mode == "j":
        u[int(rng.integers(6))] = rng.choice([-1.0, 1.0]) * 0.01
    elif mode in ("q", "qe"):
        u = rng.normal(size=6)
        u = u / np.linalg.norm(u) * 0.01
    w = np.array([rng.choice([-1.0, 1.0]) * 0.01]) * (mode in ("e", "qe"))
    return u, w


@needs_core
def test_boundary_set_sides_come_from_measured_distances(e1):
    """The boundary set without the prefilter's own numbers. For each certificate on the cell with clearances (near the
    block, then past the post), the edge along a table turn, an arm move, one arm joint and both is computed here:
        t = min(c_p / (a + 2 b), c_s / (a + b)),  a = |dq| . R_meas,  b = |de| Rx_hand,
    R_meas the dense distances of the bodies from each arm axis, Rx_hand the table radius by hand, c_p the smallest
    d - M of the part pairs and c_s = (min(20, smallest d - M of the other pairs) - 1) / 2 - 0.001 mm, each d from a
    separate wide Tesseract query and M the verdict margins. None of these is tighter than the prefilter's own value
    (test_certs_terms), so a pose at 1.001 t must be checked, never covered: a smaller R or Rx, an unhalved pair radius
    or no 1 mm allowance covers some. Every pose the set covers is free for Tesseract, the certificates cover poses at
    0.5 t, and both terms bind (the pair term on table turns)."""
    be, work, sp, inv, P, bs = e1
    cell = be.cell
    cell.set_body_clearance({})
    Q, E = _mixed_path(cell, work, inv, bs, P, n=1000)
    _with_clearances(cell, Q, E)
    Qs, Es = _sweep_e(cell, work, inv, bs, P, step=0.01)
    Q, E = np.vstack([Qs[::3], Q[::4]]), np.vstack([Es[::3], E[::4]])    # near the block, then past the post
    try:
        _cert(cell, Q[:1], E[:1])
        Rm = _dense_arm_reach(cell, Q[0])
        rx = _table_radius_mm(cell, Q[0])
        rng = np.random.default_rng(7)
        kinds, covered, over, half = {}, [], 0, [0, 0]
        for i in range(len(Q)):
            c = _one(cell, Q[i], E[i])
            if c is None:
                continue
            qc, ec = c[0], c[1]
            sl, _ = _wide_slacks(cell, qc, ec)
            c_p = min([v for k, v in sl.items() if "part" in k], default=math.inf)
            c_s = (min([20.0] + [v for k, v in sl.items() if "part" not in k]) - 1.0) / 2.0 - 1e-3
            for mode in ("e", "q", "j", "qe"):
                u, w = _probe(rng, mode)
                a, b = float(np.abs(u) @ Rm), float(abs(w[0]) * rx)
                tp, ts = c_p / (a + 2.0 * b), c_s / (a + b)
                t = min(tp, ts)
                if not (math.isfinite(t) and t > 0):
                    continue
                assert not _skipped(cell, qc, ec, qc + 1.001 * t * u, ec + 1.001 * t * w), (i, mode, t, c_p, c_s)
                over += 1
                q, e = qc + 0.5 * t * u, ec + 0.5 * t * w
                half[0] += 1
                if _skipped(cell, qc, ec, q, e):
                    half[1] += 1
                    covered.append((q, e))
                key = ("part_" if tp < ts else "pair_") + mode
                kinds[key] = kinds.get(key, 0) + 1
        assert over >= 200, over
        assert half[1] >= 0.25 * half[0], half
        assert not _ref(cell, np.array([x[0] for x in covered]), np.array([x[1] for x in covered])).any()
        assert kinds.get("part_e") and kinds.get("pair_e") and kinds.get("pair_q") and kinds.get("pair_j"), kinds
    finally:
        cell.set_body_clearance({})


# ------------------------------------------------------------------------------- GPU clear x certificates x ext=None
@needs_core
def test_gpu_clear_and_certificate_switches_give_one_verdict(e1, tmp_path, monkeypatch):
    """LITHOCAM_GPU_CLEAR on and off x LITHOCAM_CERT on and off x ext given and ext=None (the cell's present table
    angle), on E1 cells without and with body clearances: every combination gives Tesseract's verdicts. ext=None
    with the GPU on and certificates off crashed before (the lazy state indexed the missing rows). With the GPU on,
    certificates on still skip poses (a certified sequence does not go through the GPU batch), and certificates off
    send the rows to the GPU on the cell the GPU mirrors (no post: the mirror refuses a table-post pair, and that cell
    keeps Bullet). The GPU combinations skip without a CUDA device."""
    from lithocam.gpu import available
    from lithocam.gpu import clear as GC
    from test_gpu_clear import _env_on
    gpus = (False, True) if available() else (False,)
    runs = 0
    be, work, sp, inv, P, bs = e1
    nopost = _e1(tmp_path, post=False)[0].cell
    for cell, mirrored in ((be.cell, False), (nopost, True)):
        cell.set_body_clearance({})
        Q, E = _mixed_path(cell, work, inv, bs, P, n=600)
        Qs, Es = _sweep_e(cell, work, inv, bs, P, step=0.02)          # the block turning past the tool
        Q, E = np.vstack([Qs, Q]), np.vstack([Es, E])
        runs += _switch_combinations(cell, Q, E, gpus, mirrored, monkeypatch, GC, _env_on)
    assert runs == 2 * 2 * len(gpus) * 2 * 3


def _switch_combinations(cell, Q, E, gpus, mirrored, monkeypatch, GC, _env_on):
    e0 = np.array(E[len(E) // 2], float)
    Ec = np.repeat(e0[None], len(Q), axis=0)
    runs = 0
    try:
        for clr in (False, True):
            cell.set_body_clearance({})
            if clr:
                cell.set_body_clearance({("spindle", "stock"): 6.0, ("arm", "stock"): 12.0, ("spindle", "table"): 4.0,
                                         ("arm", "table"): 5.0, ("spindle", "pedestal"): 30.0})
            ref = {"rows": _ref(cell, Q, E), "const": _ref(cell, Q, Ec)}
            assert (ref["rows"].any() or ref["const"].any()) and not ref["rows"].all() and not ref["const"].all()
            for gpu in gpus:
                if gpu:
                    _env_on(monkeypatch)
                else:
                    monkeypatch.delenv(GC.ENV_SWITCH, raising=False)
                cell.gpu_clear = None
                for cert in ("1", "0"):
                    monkeypatch.setenv("LITHOCAM_CERT", cert)
                    for ext in ("rows", "const", "none"):
                        if cell.part_field is not None:
                            cell.part_field.cache.clear()
                        collfield.COUNTS.clear()
                        GC.COUNTS.clear()
                        if ext == "none":
                            cell.ext_values = e0.copy()
                            got = cell.in_collision_many(Q, 0.0, None)
                        else:
                            got = cell.in_collision_many(Q, 0.0, E if ext == "rows" else Ec)
                        want = ref["rows" if ext == "rows" else "const"]
                        tag = (clr, gpu, cert, ext)
                        assert np.array_equal(np.asarray(got, bool), want), (tag, _false_clears(got, want))
                        if cert == "1":
                            assert collfield.COUNTS["certified_skips"] > 0, (tag, dict(collfield.COUNTS))
                        elif gpu and mirrored:
                            assert GC.COUNTS["gpu_rows"] > 0, (tag, dict(GC.COUNTS))
                        runs += 1
    finally:
        cell.set_body_clearance({})
        cell.gpu_clear = None
        GC.release_slot()
    return runs


# ------------------------------------------------------------------------------------------------ planted faults
@needs_core
def test_planted_fault_no_table_term_gives_false_clears(e1, monkeypatch):
    """Rx = 0 (the table's motion left out of the bound): a table sweep past a fixed tool is certified through the
    contacts."""
    be, work, sp, inv, P, bs = e1
    cell = be.cell
    cell.set_body_clearance({})
    Q, E = _sweep_e(cell, work, inv, bs, P)
    ref = _ref(cell, Q, E)
    _cert(cell, Q[:1], E[:1])
    monkeypatch.setattr(cell.part_field, "reach_ext", np.zeros(1))
    assert _false_clears(_cert(cell, Q, E), ref) > 0


@needs_core
def test_planted_fault_part_motion_left_out_of_the_part_term_gives_false_clears(tmp_path, monkeypatch):
    """The part's own motion left out of the part term (dq < c_p - m): the block turns into the tool uncounted. A
    small table disc and no fixture, so the block is what turns farthest from the axis."""
    be, work, sp, inv, P, bs = _e1(tmp_path, post=False, fixture=False, diameter=0.05)
    cell = be.cell
    pairs = []                    # (last certificate before the first contact of a sweep, that contact)
    for o in ((0.0, 0.0, 0.0), (-30.0, -40.0, 0.0)):
        Q, E = _sweep_e(cell, work, inv, bs, P, step=0.002, off=o)
        ref = _ref(cell, Q, E)
        assert np.array_equal(_cert(cell, Q, E), ref)                       # the rule: no false clear
        k = int(np.flatnonzero(ref)[0])
        i = next(j for j in range(k - 1, 0, -1) if _one(cell, Q[j], E[j]) is not None)
        pairs.append((np.vstack([Q[i], Q[k]]), np.vstack([E[i], E[k]])))
    for Q2, E2 in pairs:
        assert np.array_equal(_cert(cell, Q2, E2), [False, True])
    monkeypatch.setattr(collfield.PartFieldPrefilter, "_covered",
                        staticmethod(lambda dq, de, cp, cc: dq < cp and dq + de < cc))
    assert sum(_false_clears(_cert(cell, Q2, E2), np.array([False, True])) for Q2, E2 in pairs) > 0


@needs_core
def test_planted_fault_table_motion_left_out_of_the_pair_term_gives_false_clears(e1, monkeypatch):
    """The table's motion left out of the pair term (dq < (s - tol)/2): the fixture on the table turns into the tool
    uncounted."""
    be, work, sp, inv, P, bs = e1
    cell = be.cell
    cell.set_body_clearance({})
    Q, E = _sweep_e(cell, work, inv, bs, P, step=0.002)
    ref = _ref(cell, Q, E)
    monkeypatch.setattr(collfield.PartFieldPrefilter, "_covered",
                        staticmethod(lambda dq, de, cp, cc: dq + 2.0 * de < cp and dq < cc))
    assert _false_clears(_cert(cell, Q, E), ref) > 0


@needs_core
def test_planted_fault_pair_margin_ignored_gives_false_clears(e1, monkeypatch):
    """Each pair's own margin replaced by m = 0 in the slack: poses inside the spindle-post gap read free."""
    from tesseract_robotics.tesseract_common import CollisionMarginData
    be, work, sp, inv, P, bs = e1
    cell = be.cell
    cell.set_body_clearance({})
    Q, E = _mixed_path(cell, work, inv, bs, P)
    _with_clearances(cell, Q, E)
    try:
        ref = _ref(cell, Q, E)
        _cert(cell, Q[:1], E[:1])
        pf = cell.part_field
        pf.cert_manager()
        monkeypatch.setattr(pf, "_md", CollisionMarginData(0.0))
        assert _false_clears(_cert(cell, Q, E), ref) > 0
    finally:
        cell.set_body_clearance({})


@needs_core
def test_planted_fault_unreported_gap_pair_floor_gives_false_clears(e1, monkeypatch):
    """The certificate manager reporting a gap pair only up to max(20 mm, gap) (the margins of before): a pair it
    does not report is taken 20 mm beyond its gap when it may be at the gap, and an approach to the post is
    certified into the gap. The rule reports every gap pair up to gap + 20 mm."""
    be, work, sp, inv, P, bs = e1
    cell = be.cell
    cell.set_body_clearance({})
    # the tool sliding towards the post in small steps, the table still; the path stops 3 mm short of the post
    Q = _ik_path(cell, work, inv, bs, [P + [80.0, 60.0, 80.0], P + [190.0, 60.0, 80.0]], per_leg=600)
    E = np.zeros((len(Q), 1))
    d = _distances(cell, Q, E, "spindle", "post")
    near = np.flatnonzero(~(d > 3.0))
    if len(near):
        Q, E, d = Q[:near[0]], E[:near[0]], d[:near[0]]
    assert len(Q) > 100 and np.isfinite(d[-1]) and d[-1] < 40.0, (len(Q), d[-1] if len(d) else None)
    gap = float(d[-1]) + 25.0                              # the path ends 25 mm inside the gap
    cell.set_body_clearance({("spindle", "pedestal"): gap})
    try:
        ref = _ref(cell, Q, E)
        assert ref.any()
        assert np.array_equal(_cert(cell, Q, E), ref)       # the rule: no false clear
        pf = cell.part_field

        def old_manager(self=pf):
            if self.cmgr_cert is None:
                env = self.cell.env
                m = env.getDiscreteContactManager()
                m.setActiveCollisionObjects(env.getActiveLinkNames())
                m.setCollisionMarginData(self.cell.margin_data(collfield.CERT_DISTANCE_MM / 1000.0))
                m.disableCollisionObject(self.part)
                self._md = self.cell.margin_data(self.margin)
                self.cmgr_cert = m
            return self.cmgr_cert
        pf.cmgr_cert = None
        monkeypatch.setattr(pf, "cert_manager", old_manager)
        assert _false_clears(_cert(cell, Q, E), ref) > 0
    finally:
        cell.set_body_clearance({})


# --------------------------------------------------------------------------------------- GPU swept: the E1 term
@needs_core
def test_gpu_swept_table_term_planted_fault_is_exceeded(tmp_path, monkeypatch):
    """The GPU swept clear (gpu.swept.motion_rates) has the table term: the part's points move no farther than the
    world-link rate; with the E1 deltas zeroed in the rate (the table term left out) the part's motion exceeds it."""
    from test_gpu_clear import _need_gpu
    from lithocam.gpu import clear as GC
    from lithocam.gpu import swept as SW
    _need_gpu()
    for k, v in ((GC.ENV_SWITCH, "1"), (SW.ENV_SWITCH, "1"), ("LITHOCAM_GPU_CLEAR_MIN_BATCH", "1"),
                 ("LITHOCAM_GPU_SWEPT_MIN_BATCH", "1"), ("LITHOCAM_GPU_CLEAR_SPOT", "0"),
                 ("LITHOCAM_GPU_CLEAR_RESERVE_MB", "0")):
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("LITHOCAM_FORCE_CPU", raising=False)
    be, work, sp, inv, P, bs = _e1(tmp_path, post=False, fixture=False)
    cell = be.cell
    try:
        gc = cell._gpu_clear()
        if gc is None:
            pytest.skip("no GPU clear slot")
        Q, E = _sweep_e(cell, work, inv, bs, P, step=0.05)
        cell.in_collision(Q[0], 0.0, E[0])                 # the state solver the mirror checks its tree against
        m = gc._mirror(0.0)
        assert m is not None and m.ne == 1 and "part" in m.world_links
        rng = np.random.default_rng(3)
        FA = m.full_q(Q[:40], E[:40])
        FB = FA.copy()
        FB[:, m.nq:] += rng.normal(0, 0.2, (40, 1))
        w = m.world_links.index("part")
        T = m.frames(np.vstack([FA, FB]), ["part"])["part"]
        C = np.vstack([np.array([[x, y, z] for x in (p.lo[0], p.hi[0]) for y in (p.lo[1], p.hi[1])
                                 for z in (p.lo[2], p.hi[2])]) for p in m.problem.world[w]])
        X = np.einsum("nij,pj->npi", T[:, :3, :3], C) + T[:, None, :3, 3]
        moved = np.linalg.norm(X[40:] - X[:40], axis=2).max(axis=1)
        # the arm stands still: every pair rate of the part's row is the part's own rate
        rate, _ = SW.motion_rates(m, FA, FB, 0.0)
        rate0, _ = SW.motion_rates(m, FA, np.hstack([FB[:, :m.nq], FA[:, m.nq:]]), 0.0)
        assert (moved <= rate[:, w, :].min(axis=1) + 1e-9).all() and moved.max() > 1e-3
        assert (moved > rate0[:, w, :].max(axis=1) + 1e-6).any()
    finally:
        GC.release_slot()
