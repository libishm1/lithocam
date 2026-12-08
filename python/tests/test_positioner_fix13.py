"""Positioner fix 13 (audit handoffs/positioner_round12_audit.md): a link on a two-axis positioner takes only the held E2
and finite values; each setup part starts where the part before left the arm, the move to its first motion planned and
checked by linkplan, a part of held motions reoriented too; SampledSegment never drops one end's axis value; the stone
guard checker and the guards' held angle check the tilt, refused flags and the held e1; PooledBackend around a
TesseractBackend checks row by row."""
import math
import types
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("tesseract_robotics")

from lithocam import linkplan, post  # noqa: E402
from lithocam.planning import checkers  # noqa: E402
from lithocam.studio import parallel, planner, positioner_plan as pp, program  # noqa: E402
from test_positioner_fix10 import Q0, _fixed, _table_probe, _two_axis  # noqa: E402
from test_positioner_fix11 import CLEAR, HIT, Q1, QQ, _probe_at  # noqa: E402
from test_positioner_fix12 import _guards, _robot, _scene  # noqa: E402

NAN = float("nan")


@pytest.fixture(scope="module")
def pb():
    be = _two_axis()
    _probe_at(be, Q1, HIT)
    return be


@pytest.fixture(scope="module")
def tb():
    return _table_probe()


@pytest.fixture(scope="module")
def late():
    be = _fixed()
    be.cell.add_rotary_table("turntable_e1", (0.0, 0.0, 0.0), -math.pi, math.pi)
    return be


# ------------------------------------------------------------------------------------------------ item 1
def test_a_two_axis_link_takes_only_the_held_e2_and_finite_values(pb):
    robot = _robot()
    pb.e12 = CLEAR                                            # held E2 -1: clear; an angle +1 would post HIT
    for es, eg in ((1.0, 1.0), (0.0, 0.0), (NAN, 0.0), (NAN, NAN), (math.inf, math.inf)):
        r = linkplan.plan_link(robot, pb, Q1, Q1, _scene(es, eg, True))
        assert not r.ok and r.checks.get("positioner_moves"), (es, eg, r.reason)
        if not (es == es and abs(es) < math.inf):
            assert "not all finite" in r.reason, r.reason
    for E in ([1.0, 1.0], [0.0, NAN], [NAN, NAN]):
        v = linkplan.verify_link(robot, pb, [Q1, Q1], E, _scene(-1.0, -1.0, True))
        assert v["ok"] is False and v.get("refused"), (E, v)
    v = linkplan.verify_link(robot, pb, [Q1, Q1], [-1.0, -1.0 + 1e-4], _scene(-1.0, -1.0, True))
    assert v["ok"] is False and "moves a 2-axis positioner" in v["refused"], v     # a small move is a move
    ok = linkplan.plan_link(robot, pb, Q1, Q1, _scene(-1.0, -1.0, True))
    assert ok.ok, ok.reason
    assert linkplan.verify_link(robot, pb, [Q1, Q1], [-1.0, -1.0], _scene(-1.0, -1.0, True))["ok"] is True
    pb.e12 = HIT                                              # the held E2: planned, and the cell finds the probe
    r = linkplan.plan_link(robot, pb, Q1, Q1, _scene(1.0, 1.0, True))
    assert not r.ok and not r.checks.get("positioner_moves"), r.reason
    pb.e12 = (0.0, True)                                      # a held pair that is not real numbers
    r = linkplan.plan_link(robot, pb, Q1, Q1, _scene(1.0, 1.0, True))
    assert not r.ok and "held pair" in r.reason, r.reason
    pb.e12 = (0.0, 0.0)


def test_a_link_angle_that_is_not_finite_is_refused_on_a_table_too(tb):
    r = linkplan.plan_link(_robot(), tb, Q0, Q0, _scene(NAN, NAN, True))
    assert not r.ok and r.checks.get("positioner_moves") and "not all finite" in r.reason, r.reason


def test_a_checker_backend_link_compares_with_its_cells_held_pair(pb):
    robot = _robot()
    cb = checkers.CheckerBackend(checkers.CellChecker(pb.cell))
    pb.cell.ext_values = np.array(CLEAR)
    assert not linkplan.plan_link(robot, cb, Q1, Q1, _scene(1.0, 1.0, True)).ok
    assert linkplan.verify_link(robot, cb, [Q1, Q1], [1.0, 1.0], _scene(1.0, 1.0, True))["ok"] is False
    assert linkplan.plan_link(robot, cb, Q1, Q1, _scene(-1.0, -1.0, True)).ok
    pb.cell.ext_values = np.zeros(2)


# ------------------------------------------------------------------------------------------------ item 2
QA = [0.0, -math.pi / 2, math.pi / 2, 0.0, 0.0, 0.0]
QB = [0.4, -math.pi / 2, math.pi / 2, 0.0, 0.0, 0.0]


def _station(tmp_path, tilts):
    from test_positioner_setup_tilt import _stone_station
    st = _stone_station(tmp_path)
    st.positioner["setup_tilts"] = list(tilts)
    return st


def _parts(qs, hold=(False, False)):
    """Fake parts: part k holds the arm at qs[k], table angle 0 (or bare "axes": "hold" motions); the q0 each got."""
    got = []

    def fn(st_k, robot, prog, tools, part, q0, mfp, progress, be, leftover, cancel, mode):
        k = len(got)
        got.append(None if q0 is None else list(q0))
        d = {"q": list(qs[k]), "axes": "hold"} if hold[k] else {"q": list(qs[k]), "e1": 0.0}
        recs = [post.Rec("start", {"name": "p"}), post.Rec("movej", d), post.Rec("end")]
        return program.Expansion(segments=[types.SimpleNamespace(ok=np.array([True]), q=np.zeros((1, 6)))],
                                 records=recs, messages=[], key="j{}".format(k), collisions=True)
    fn.got = got
    return fn


def test_each_part_starts_at_the_last_posted_q_and_the_move_to_it_is_planned(tmp_path, monkeypatch):
    st = _station(tmp_path, [0.0, 0.0])
    robot = program.load_robot("kr120")
    fn = _parts([QA, QB])
    ex = pp.expand_per_setup(st, robot, program.Program("P", [program.Step("setup", {"yaw": 0.0}),
                                                              program.Step("setup", {"yaw": 0.0})]), {}, None, fn)
    assert fn.got[1] == QA, fn.got                                     # part 2 expanded from part 1's last q
    assert not ex.errors, ex.errors
    mv = [r for r in ex.records if r.kind in pp.MOTIONS]
    assert len(mv) >= 3 and mv[0].data["q"] == QA and mv[-2].data["q"] == QB == mv[-1].data["q"], \
        [r.data["q"] for r in mv]                                      # part 1, the planned link to QB, part 2
    assert all(r.data["e1"] == 0.0 and r.data["e2"] == 0.0 for r in mv[1:-1])
    seen = []

    def refused(robot_, be, qa, qb, scene, *a, **kw):
        seen.append((list(qa), list(qb), tuple(be.e12), scene.e_start))
        return linkplan.LinkResult(False, 0, reason="blocked (planted)")
    monkeypatch.setattr(linkplan, "plan_link", refused)
    ex = pp.expand_per_setup(st, robot, program.Program("P", [program.Step("setup", {"yaw": 0.0}),
                                                              program.Step("setup", {"yaw": 0.0})]), {}, None,
                             _parts([QA, QB]))
    assert seen == [(QA, QB, (0.0, 0.0), 0.0)], seen
    assert any("arm move before setup part 2" in e and "blocked (planted)" in e for e in ex.errors), ex.errors


def test_a_part_of_held_motions_is_reoriented_and_its_move_checked(tmp_path, monkeypatch):
    st = _station(tmp_path, [0.0, 20.0])
    robot = program.load_robot("kr120")
    seen = []
    real = linkplan.plan_link

    def spy(robot_, be, qa, qb, scene, *a, **kw):
        seen.append(tuple(be.e12))
        return real(robot_, be, qa, qb, scene, *a, **kw)
    monkeypatch.setattr(linkplan, "plan_link", spy)
    ex = pp.expand_per_setup(st, robot, program.Program("P", [program.Step("setup", {"yaw": 0.0}),
                                                              program.Step("setup", {"yaw": 0.0})]), {}, None,
                             _parts([QA, QB], hold=(False, True)))
    assert not ex.errors, ex.errors
    e1 = [r.data.get("e1") for r in ex.records if r.kind in pp.MOTIONS]
    assert 5.0 in e1 and 20.0 in e1, e1                               # the ramp to part 2's tilt was run
    assert seen == [(math.radians(20.0), 0.0)], seen                   # the move checked at the new tilt, E2 held
    out = pp.hold_axes(ex.records)
    last = [r for r in out if r.kind in pp.MOTIONS][-1]
    assert last.data["q"] == QB and last.data["e1"] == 20.0 and last.data["e2"] == 0.0


# ------------------------------------------------------------------------------------------------ item 3
def test_sampled_segment_never_drops_one_ends_axis_value(pb):
    cb = checkers.CheckerBackend(checkers.CellChecker(pb.cell))
    pb.cell.ext_values = np.array(CLEAR)
    assert cb.in_collision_swept(Q1, Q1, None, HIT) is True and cb.in_collision_swept(Q1, Q1, HIT, None) is True
    assert cb.in_collision_swept(Q1, Q1, None, CLEAR) is True                  # refused, not guessed
    assert cb.in_collision_swept(Q1, Q1) is False and cb.in_collision_swept(Q1, Q1, CLEAR, CLEAR) is False
    v = checkers.SampledSegment(checkers.CellChecker(pb.cell), 0.05).check(Q1, Q1, ea=None, eb=HIT)
    assert not v.ok and "refused" in v.source, v
    pb.cell.ext_values = np.zeros(2)


# ------------------------------------------------------------------------------------------------ item 4
def test_stone_guard_checker_checks_the_held_tilt_with_no_value(pb):
    for g in _guards(pb, []):
        sc = checkers.StoneGuardChecker(g)
        name = type(g).__name__
        g.tilt = 0.0
        pb.e12 = (0.0, -1.0)
        assert sc.check(Q1).ok and sc.check(Q1, Q1).ok, name
        pb.e12 = (0.5, -1.0)                                           # the held E1 is not the guard's tilt
        assert not sc.check(Q1).ok and not sc.check(Q1, Q1).ok and sc.distance(Q1) == -math.inf, name
        g.tilt = NAN
        pb.e12 = (0.0, -1.0)
        assert not sc.check(Q1).ok, name
        g.tilt = None
        pb.e12 = (NAN, -1.0)
        assert not sc.check(Q1).ok, name
    pb.e12 = (0.0, 0.0)


def test_held_angle_refuses_stale_flags_and_a_bad_held_e1(tb, late):
    for g in _guards(late, []):
        a, why = g._held_angle()
        assert a is None and "another scene" in why, (type(g).__name__, why)
        assert g._axis_rows(0.3, 1)[2] and "another scene" in g._axis_rows(0.3, 1)[2]
        assert not checkers.StoneGuardChecker(g).check(Q0).ok
    for g in _guards(tb, []):
        for bad in (True, NAN, math.inf, "0.5"):
            tb.e1 = bad
            a, why = g._held_angle()
            assert a is None and why, (type(g).__name__, bad)
        tb.e1 = 0.25
        assert g._held_angle() == (0.25, None)
    tb.e1 = 0.0


# ------------------------------------------------------------------------------------------------ round 12 survivors
def test_round12_survivors_r05_r06_r08_r09_r12_r15(pb):
    pb.e12 = (0.0, -1.0)
    for g in _guards(pb, []):
        g.tilt = 0.0
        sc = checkers.StoneGuardChecker(g)
        assert sc.axes() == (2, None)                                                       # R05
        assert planner.ext_axes(checkers.CheckerBackend(sc)) == (2, None)
        assert sc.check(Q1, ea=CLEAR).ok                                                    # R06: a pair at the tilt
        for bad in ((0.0, -math.inf), -1.0, (0.5, -1.0)):
            assert not sc.check(Q1, ea=bad).ok and sc.distance(Q1, bad) == -math.inf, bad
        pb.e12 = (float(np.nextafter(0.0, 1.0)), -1.0)                                     # R15: 1 ULP off the tilt
        assert not sc.check(Q1).ok and _refused_now(pb, lambda: g.in_collision(Q1)), type(g).__name__
        pb.e12 = (0.0, -1.0)
    seg = checkers.SampledSegment(checkers.CellChecker(pb.cell), 0.05)
    for ea, eb in (((0.0, 0.0), 0.0), (True, True), (CLEAR, (0.0, True))):                # R08, R09
        v = seg.check(Q1, Q1, ea, eb)
        assert not v.ok and "refused" in v.source, (ea, eb, v)
    for n in ((True, None), (-1, None), (1.5, None)):                                      # R12
        got, why = planner.ext_axes(SimpleNamespace(scene_axes=lambda n=n: n))
        assert got is None and why, n
    pb.e12 = (0.0, 0.0)


def _refused_now(be, call):
    be.cell.last_refusal = None
    return bool(call()) and bool(be.cell.last_refusal)


def test_round12_survivor_r14_pooled_one_axis_rows_split(tb, monkeypatch):
    sent = []
    run = SimpleNamespace(key="k", pool=SimpleNamespace(cell_ready_idle=lambda key: 1), stats={"chunks_many": 0},
                          _submit_chunk=lambda kind, obj: sent.append(obj) or obj, _chunk_result=lambda obj: None)
    monkeypatch.setattr(parallel, "CHUNK_MIN", 4)
    Q8 = np.tile(Q0, (8, 1))
    E = np.linspace(-0.4, 0.3, 8)
    tb.e1 = 0.0
    got = parallel.PooledBackend(tb, run).in_collision_many(Q8, E)
    assert len(sent) == 1 and len(sent[0]["E"]) == len(sent[0]["Q"]), sent
    a = 8 - len(sent[0]["E"])
    assert np.array_equal(sent[0]["E"], E[a:]) and sent[0]["e1"] == 0.0                   # each row its own angle
    assert got.tolist() == [planner.collides(tb, q, float(e)) for q, e in zip(Q8, E)]


# ------------------------------------------------------------------------------------------------ item 5
def test_pooled_tesseract_backend_checks_many_row_by_row(pb):
    t = planner.TesseractBackend(pb.cell)
    p = parallel.PooledBackend(t, None)
    pb.cell.ext_values = np.array(HIT)
    assert p.in_collision_many(QQ).tolist() == [True, True]
    pb.cell.ext_values = np.array(CLEAR)
    assert p.in_collision_many(QQ).tolist() == [False, False]
    assert p.in_collision_many(QQ, np.array([HIT, CLEAR])).tolist() == [True, False]
    pb.cell.ext_values = np.zeros(2)
