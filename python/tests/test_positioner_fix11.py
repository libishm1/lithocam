"""Positioner fix 11 (round 11 of handoffs/positioner_fix10.md): CellChecker and linkplan pass one value per external joint
(an (E1, E2) pair on a two-axis positioner), never one angle copied to every joint; linkplan, BackendChecker,
PooledBackend, the worker scene and program.hold_hits take the axes from the cell that runs the check (planner.ext_axes);
StockGuard and CutterGuard take (E1, E2) pairs on a two-axis positioner."""
import math
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("tesseract_robotics")

from lithocam import linkplan  # noqa: E402
from lithocam.planning import checkers  # noqa: E402
from lithocam.studio import parallel, planner, program, stock_guard as SG  # noqa: E402
from lithocam.studio.statue_ops import CutterGuard  # noqa: E402
from lithocam.worker import tasks  # noqa: E402
from test_positioner_fix10 import PI, Q0, _fixed, _probe, _table_probe, _two_axis  # noqa: E402

Q1 = Q0.copy()
Q1[0] = math.radians(20.0)                     # the tip 0.54 m off the turn axis: E2 swings the probe away
HIT, CLEAR = (0.0, 1.0), (0.0, -1.0)            # only E2 differs; (1.0, 1.0) (E2's angle copied to E1) is clear too
QQ = np.array([Q1, Q1])


@pytest.fixture(scope="module")
def pb():
    be = _two_axis()
    _probe_at(be, Q1, HIT)
    return be


def _probe_at(be, q, ext):
    c = be.cell
    c.in_collision(q, ext=list(ext))
    from lithocam.robot import TIP
    s = c._solver.getState(c.joint_names + c.ext_joints, np.concatenate([q, ext]))
    link = be.positioner_info["turn_link"]
    p = np.asarray(s.link_transforms[TIP].matrix())[:, 3]
    centre = (np.linalg.inv(np.asarray(s.link_transforms[link].matrix())) @ p)[:3]
    c.add_box_obstacle("positioner_probe", (0.25, 0.25, 0.25), tuple(centre), 0.0, parent=link)


@pytest.fixture(scope="module")
def tb():
    return _table_probe()


def test_the_probe_is_touched_only_at_the_e2_angle(pb):
    c = pb.cell
    assert c.in_collision(Q1, ext=list(HIT)) is True
    assert c.in_collision(Q1, ext=list(CLEAR)) is False and c.in_collision(Q1, ext=[1.0, 1.0]) is False


# ------------------------------------------------------------------------------------------------ item 1
def test_cell_checker_passes_e1_and_e2_per_axis(pb):
    ch = checkers.CellChecker(pb.cell)
    assert not ch.check(Q1, ea=HIT) and ch.check(Q1, ea=CLEAR)
    assert not ch.check(Q1, Q1, HIT, HIT) and ch.check(Q1, Q1, CLEAR, CLEAR)
    assert ch.distance(Q1, HIT) < 0 and ch.distance(Q1, CLEAR) > 0
    for e in (1.0, (0.0, 1.0, 2.0), [[0.0, 1.0]], (0.0, True), ("0", "1"), (0.0, float("nan"))):
        v = ch.check(Q1, ea=e)                                  # one angle copied to both, or another width: refused
        assert not v and "refused" in v.source, (e, v)
        assert not ch.check(Q1, Q1, CLEAR, e) and ch.distance(Q1, e) == -math.inf, e
    assert linkplan.cell_ext(pb.cell, HIT) == (list(HIT), None)
    with pytest.raises(ValueError, match="refused"):
        linkplan._cell_detail(pb.cell, Q1, 1.0)
    d = linkplan._cell_detail(pb.cell, Q1, HIT)
    assert "positioner_probe" in (d["a"], d["b"]), d


# ------------------------------------------------------------------------------------------------ item 2
def _chk(backend, driven=True):
    c = object.__new__(linkplan._Checker)
    c.backend, c.coll, c.swept_ok, c.placed, c.n_discrete, c.n_swept = backend, True, True, None, 0, 0
    c.scene = SimpleNamespace(work=np.eye(4), e1_driven=driven, e_goal=0.0)
    c._arm_swept = lambda qa, qb, e: None                       # the backend's own swept check decides here
    return c


def test_linkplan_backend_checker_and_contact_detail_take_the_table_from_the_cell(tb):
    t = planner.TesseractBackend(tb.cell)                       # no flags: the cell's table joint decides
    for held, e, hit in ((PI, 0.0, True), (0.0, PI, False)):
        tb.cell.ext_values = np.array([held])
        assert _chk(t).free(Q0, e) is (not hit), (held, e)
        tb.cell.ext_values = np.array([held])
        assert _chk(t).swept_free(Q0, Q0, e, e + 1e-3) is (not hit), (held, e)
        tb.cell.ext_values = np.array([held])
        assert bool(checkers.BackendChecker(t).check(Q0, None, e)) is (not hit), (held, e)
        tb.cell.ext_values = np.array([held])
        assert bool(checkers.BackendChecker(t).check(Q0, Q0, e, e)) is (not hit), (held, e)
    tb.cell.ext_values = np.array([PI])
    c = linkplan.contact_detail(t, Q0, 0.0)
    assert c is not None and "turntable_probe" in (c["a"], c["b"]), c


def test_flags_that_disagree_with_the_cell_fail_every_check():
    be = _fixed()
    be.cell.add_rotary_table("turntable_e1", (0.0, 0.0, 0.0), -PI, PI)
    assert be.in_collision(Q0) is True and "another scene" in be.cell.last_refusal       # CellBackend itself
    assert be.in_collision_swept(Q0, Q0) is True and list(be.in_collision_many(np.array([Q0]))) == [True]
    with pytest.raises(ValueError, match="place_part refused"):
        be.place_part(np.eye(4), 0.3)
    assert _chk(be).free(Q0, 0.3) is False and _chk(be).swept_free(Q0, Q0, 0.3, 0.3) is False
    v = checkers.BackendChecker(be).check(Q0, None, 0.3)
    assert not v and "refused" in v.source
    assert parallel.PooledBackend(be, None)._scene() is None
    links = object.__new__(program._Links)
    links.coll, links.backend, links.station = True, be, SimpleNamespace(work_frame=lambda: np.eye(4))
    assert links.hold_hits(Q0, 0.2, 0.4) == pytest.approx(math.degrees(0.2))
    with pytest.raises(ValueError, match="worker scene refused"):
        tasks._scene(SimpleNamespace(cell=lambda: be), {"e1": 0.3})


def test_a_two_axis_positioner_holds_its_pair_in_linkplan_and_is_never_placed(pb):
    with pytest.raises(ValueError, match="two-axis positioner"):
        pb.place_part(np.eye(4), 0.3)                           # the part rides on the turn link
    for held, free in ((HIT, False), (CLEAR, True)):
        pb.e12 = held
        assert _chk(pb).free(Q1, 0.3) is free and _chk(pb).swept_free(Q1, Q1, 0.3, 0.3) is free, held
        assert bool(checkers.BackendChecker(pb, work=np.eye(4)).check(Q1)) is free, held
        assert not checkers.BackendChecker(pb, work=np.eye(4)).check(Q1, None, 0.3)     # fix 12: a value is refused
    c = _chk(pb)
    c.restore()                                                 # the goal angle: nothing placed on a positioner
    c.place(0.3)
    assert c.placed is None
    pb.e12 = (0.0, 0.0)


def test_hold_hits_takes_the_table_from_the_cell(tb, pb):
    links = object.__new__(program._Links)
    links.coll, links.station = True, SimpleNamespace(work_frame=lambda: np.eye(4))
    links.backend = planner.TesseractBackend(tb.cell)
    tb.cell.ext_values = np.array([PI])                         # the held angle is clear: dropping the angle shows
    assert links.hold_hits(Q0, PI, 0.0) not in (0.0, None)
    assert links.hold_hits(Q0, PI, PI - 0.3) == 0.0
    links.backend = pb                                          # a two-axis positioner: no table index, refused
    assert links.hold_hits(Q0, 0.1, 0.2) == pytest.approx(math.degrees(0.1))


def test_pooled_scene_and_chunks_carry_the_pair(pb, tb, monkeypatch):
    pb.e12 = CLEAR
    s = parallel.PooledBackend(pb, None)._scene()
    assert s["e12"] == list(CLEAR) and "placed" not in s and "e1" not in s
    assert parallel.PooledBackend(tb, None)._scene()["e1"] == float(tb.e1)
    sent = []
    run = SimpleNamespace(key="k", pool=SimpleNamespace(cell_ready_idle=lambda key: 1), stats=Counter(),
                          _submit_chunk=lambda kind, obj: sent.append(obj) or obj,
                          _chunk_result=lambda obj: pb.in_collision_many(obj["Q"], obj["E"]))
    monkeypatch.setattr(parallel, "CHUNK_MIN", 4)
    Q = np.tile(Q1, (8, 1))
    out = parallel.PooledBackend(pb, run).in_collision_many(Q, HIT)
    assert out.tolist() == [True] * 8 and sent and np.array_equal(sent[0]["E"], np.tile(HIT, (len(sent[0]["Q"]), 1)))
    sent.clear()
    assert parallel.PooledBackend(pb, run).in_collision_many(Q).tolist() == [False] * 8      # the held pair (CLEAR)
    assert np.array_equal(sent[0]["E"], np.tile(CLEAR, (len(sent[0]["Q"]), 1)))
    pb.e12 = (0.0, 0.0)


def test_the_worker_scene_takes_the_parents_pair_and_refuses_a_mismatch(pb, tb):
    c2, c1 = SimpleNamespace(cell=lambda: pb), SimpleNamespace(cell=lambda: tb)
    assert tasks._scene(c2, {"e12": [0.1, 0.2]}).e12 == (0.1, 0.2)
    for c, obj in ((c2, {"e1": 0.3}), (c2, {}), (c2, {"e12": [0.1]}), (c2, {"e12": [0.1, True]}), (c1, {}),
                   (c1, {"e12": [0.1, 0.2]})):
        with pytest.raises(ValueError, match="worker scene refused"):
            tasks._scene(c, obj)
    assert tasks._scene(c1, {"e1": 0.25}).e1 == 0.25
    pb.e12, tb.e1 = (0.0, 0.0), 0.0


# ------------------------------------------------------------------------------------------------ item 3
def _guards(inner, seen):
    arm = SimpleNamespace(dof=6)
    sg = SG.StockGuard(inner, arm, np.eye(4), np.eye(4), 0.0, SimpleNamespace(cell=6.0), [], {})
    sg._arm_swept = lambda *a: False
    cg = CutterGuard(inner, arm, np.eye(4), np.eye(4), 0.0, SimpleNamespace(field=SimpleNamespace(cell=1.0)),
                     SimpleNamespace(centre_offset=lambda: 0.0, r=1.0))
    for g in (sg, cg):                                          # the guards' own checks pass and record their angles
        g.joint_moves_hit = lambda A, B, EA, EB: seen.append(("swept", list(EA), list(EB))) or np.zeros(len(A), bool)
        g.hits = lambda Q, E: seen.append(("hits", list(np.ravel(E)))) or np.zeros(len(Q), bool)
    return sg, cg


def test_the_guards_take_a_two_axis_pair(pb):
    seen = []
    pb.e12 = (0.0, 0.0)                                         # the guard's tilt: the held E1 (0.0)
    for g in _guards(pb, seen):
        name = type(g).__name__
        assert g.in_collision(Q1, HIT) is True and g.in_collision(Q1, CLEAR) is False, name
        assert g.in_collision_swept(Q1, Q1, HIT, HIT) is True and g.in_collision_swept(Q1, Q1, CLEAR, CLEAR) is False, name
        assert list(g.in_collision_many(QQ, np.array([HIT, CLEAR]))) == [True, False], name
        assert list(g.in_collision_swept_many(QQ, QQ, np.array([HIT, CLEAR]), np.array([HIT, CLEAR]))) == [True, False], name
        assert list(g.in_collision_many(QQ, HIT)) == [True, True], name                      # one pair on every row
        seen.clear()
        g.in_collision_swept(Q1, Q1, CLEAR, (0.0, -0.5))
        assert seen[0] == ("swept", [-1.0], [-0.5]), (name, seen)                             # the guard's angle is E2
        pb.e12 = HIT                                            # the held pair is the other one: dropping shows
        assert g.in_collision_swept(Q1, Q1, CLEAR, CLEAR) is False and g.in_collision(Q1, CLEAR) is False, name
        pb.e12 = (0.0, 0.0)
        for e in ((0.5, 1.0), (0.0, 1.0, 2.0), (0.0, "1"), (True, 1.0)):                  # E1 off the tilt, a bad pair
            pb.cell.last_refusal = None
            assert g.in_collision_swept(Q1, Q1, e, e) is True and pb.cell.last_refusal, (name, e)
            assert g.in_collision(Q1, e) is True, (name, e)
        assert list(g.in_collision_swept_many(QQ, QQ, np.array([CLEAR, (0.5, 0.0)]), None)) == [True, True], name
        g.tilt = 0.5                                            # frames held at another tilt: E1 = 0.0 is refused
        assert g.in_collision(Q1, CLEAR) is True
        g.tilt = None
        pb.e12 = (0.0, 0.7)                                     # no value given: the guard's angle is the held E2
        assert g._angle_now() == 0.7, name
        pb.e12 = (0.0, 0.0)
