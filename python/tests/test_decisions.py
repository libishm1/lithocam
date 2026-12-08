# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam.decisions (bandit audit phase A): the counters add up (tried = won + failed, calls = won + none,
ms = ms_won + ms_lost, one winner rank per won call), and a plan is bit-identical with the counters on and off
(link tiers on the fin cell of test_linkplan.py; the posture plan of test_statue_posture.py under a tight wrist
limit, where the table offsets and the other configurations are tried). The stage files carry the counters and
the log to bench.json (tools/bench_planner.merge_stage_files)."""
import importlib.util
import json
import math
from collections import Counter
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
from lithocam import decisions  # noqa: E402
from needs_core import needs_core  # noqa: E402

TOOLS = Path(__file__).resolve().parents[1] / "tools"
_spec = importlib.util.spec_from_file_location("bandit_audit", str(TOOLS / "bandit_audit.py"))
BA = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(BA)
FIRED = Counter()       # decision point -> decisions.COUNTS calls of the real code paths run by the tests above


def assert_real_log(counts, log):
    """The counters and log of a real planner code path: each point's calls go to FIRED (the coverage test reads
    them), and every logged decision replayed in its own (fixed) order costs what it cost, so the bandit audit
    sees no gain where the order was not changed (bandit audit fix 3: step.cable_wrist replayed 0 of 5000 ms)."""
    for p in _points(counts):
        FIRED[p] += counts[p + ".calls"]
    for e in log:
        c = BA.Call(*e[:5], run="r")
        # to the float rounding of the sum (Python 3.12 sum() is compensated, replay_cost adds in turn)
        assert BA.replay_cost(c, c.arms, lambda a: 0.0) == pytest.approx(c.total, rel=1e-12, abs=1e-9), e


def _points(counts):
    return sorted({k.rsplit(".", 1)[0] for k in counts if k.endswith(".calls")})


def assert_add_up(counts, log=None):
    for p in _points(counts):
        g = lambda k: counts.get(p + "." + k, 0)  # noqa: E731
        assert g("tried") == g("won") + g("failed"), p
        assert g("calls") == g("won") + g("none"), p
        assert g("ms") == pytest.approx(g("ms_won") + g("ms_lost"), abs=1e-6), p
        assert sum(g("rank{}".format(r)) for r in range(1, 10)) == g("won"), p
        arms = [k for k in counts if k.startswith(p + ".arm.") and k.endswith(".tried")]
        assert sum(counts[k] for k in arms) == g("tried"), p
    if log is not None:
        for p in _points(counts):
            rows = [e for e in log if e[0] == p]
            assert len(rows) == counts[p + ".calls"]
            assert sum(len(e[3]) for e in rows) == counts[p + ".tried"]
            assert sum(sum(r[2] for r in e[3]) for e in rows) == counts.get(p + ".won", 0)   # 0: no call won
            assert sum(e[4] >= 0 for e in rows) == counts.get(p + ".won", 0)
            assert sum(e[4] < 0 for e in rows) == counts.get(p + ".none", 0)


@pytest.fixture()
def fresh():
    decisions.reset()
    on = decisions.ON
    yield decisions
    decisions.ON = on
    decisions.reset()


def test_record_and_trial_add_up(fresh):
    d = fresh
    d.record("x", [("a", 0.01), ("b", 0.02)], 1)
    d.record("x", [("a", 0.01)], None)
    d.record("y", [("p", 0.5), ("q", 0.1)], 0, kind="best", prunable=[False, True])
    tr = d.Trial("z")
    for arm in ("u", "v", "w"):
        tr.next(arm)
        if arm == "v":
            break
    tr.finish(True)
    c = dict(d.COUNTS)
    assert c["x.calls"] == 2 and c["x.tried"] == 3 and c["x.won"] == 1 and c["x.none"] == 1 and c["x.rank2"] == 1
    assert c["x.arm.b.won"] == 1 and c["z.rank2"] == 1 and c["z.arm.v.won"] == 1 and c["z.failed"] == 1
    assert d.LOG[2] == ["y", "best", "", [["p", 500.0, 1, 0], ["q", 100.0, 0, 1]], 0]
    assert_add_up(c, d.LOG)


def test_off_records_nothing(fresh):
    fresh.ON = False
    fresh.record("x", [("a", 1.0)], 0)
    tr = fresh.Trial("z")
    tr.next("a")
    tr.finish(True)
    assert not fresh.COUNTS and not fresh.LOG


def test_link_tiers_are_counted_and_the_link_is_the_same_with_the_counters_off(fresh):
    pytest.importorskip("tesseract_robotics", reason="tesseract-robotics not installed")
    from lithocam import linkplan
    from test_linkplan import _fin

    def plan(on):
        fresh.ON = on
        robot, be, qa, qb, scene = _fin()
        opt = linkplan.LinkOptions(tiers=(1, 2, linkplan.TIER_RETREAT, 3), seed=1, retreat_mm=(40.0, 80.0))
        return linkplan.plan_link(robot, be, qa, qb, scene, options=opt)
    a = plan(True)
    c, log = dict(fresh.COUNTS), list(fresh.LOG)
    b = plan(False)
    assert a.ok and b.ok and a.tier == b.tier
    for x, y in ((a.waypoints, b.waypoints), (a.samples, b.samples), (a.samples_e, b.samples_e)):
        assert np.array_equal(np.asarray(x), np.asarray(y))
    assert a.kinds == b.kinds and a.motion_s == b.motion_s
    assert c["link.tier.calls"] == 1 and c["link.tier.tried"] == len(a.attempts)
    assert c["link.tier.arm.t{}.won".format(a.tier)] == 1
    assert [r[0] for r in log[-1][3]] == ["t{}".format(t["tier"]) for t in a.attempts]
    assert_add_up(c, log)
    assert_real_log(c, log)


def test_posture_plan_is_the_same_with_the_counters_off_and_its_tries_add_up(fresh):
    from lithocam.studio import posture, program
    from test_statue_posture import _Cell
    from lithocam.studio import planner
    robot = program.load_robot("irb6700")
    be = planner.TesseractBackend(_Cell(robot))
    work = np.eye(4)
    work[:3, 3] = [1.6, 0.0, 0.6]
    moves = []
    for j in range(3):
        y = -100.0 + 100.0 * j
        ax = np.array([0.0, 0.0, 1.0])
        moves += [("rapid", np.array([0.0, y, 40.0]), ax, {"e1": 0.0}),
                  ("rapid", np.array([0.0, y, 2.0]), ax, {"e1": 0.0}),
                  ("plunge", np.array([0.0, y, 0.0]), ax, {"e1": 0.0})]
        moves += [("feed", np.array([20.0 * i, y, 0.0]), ax, {"e1": 0.0}) for i in range(1, 6)]
        moves.append(("rapid", np.array([100.0, y, 15.0]), ax, {"e1": 0.0}))
    home = np.asarray(program.HOME["irb6700"], float)
    spins = [2 * math.pi * k / 8 for k in range(8)]
    cfg = posture.wrist_settings({"axis4_deg": 2, "axis6_deg": 2})

    def plan(on):
        fresh.ON = on
        with posture.wrist_scope(robot, be, cfg) as (rw, bw):
            return posture.plan(rw, bw, work, np.eye(4), moves, home, spins, np.zeros(len(moves)), 0.0, 10.0,
                                posture.settings(None))
    a = plan(True)
    c, log = dict(fresh.COUNTS), list(fresh.LOG)
    b = plan(False)
    mv_a, e_a, qs_a, oks_a, ch_a, rep_a = a
    mv_b, e_b, qs_b, oks_b, ch_b, rep_b = b
    assert np.array_equal(np.asarray(e_a), np.asarray(e_b)) and list(oks_a) == list(oks_b)
    assert np.array_equal(np.asarray(qs_a, float), np.asarray(qs_b, float))
    assert all(x[0] == y[0] and np.array_equal(x[1], y[1]) for x, y in zip(mv_a, mv_b))
    assert {k: v for k, v in rep_a.items() if not k.endswith("_s")} == \
        {k: v for k, v in rep_b.items() if not k.endswith("_s")}
    n_table = rep_a.get("posture_table_tried", 0) + rep_a.get("posture_table_bound_skipped", 0)
    assert c.get("posture.table.tried", 0) == n_table > 0           # the wrist limit leaves samples out: tried
    assert c["posture.table.calls"] == c["posture.table.won"] + c.get("posture.table.none", 0)
    assert_add_up(c, log)
    assert_real_log(c, log)


def test_a_studio_program_is_bit_identical_with_the_counters_off(fresh, monkeypatch):
    """The KR120 relief of test_speed3b.py (collisions on, serial): joints, records, posted text, messages and
    report dicts equal with the counters on and off; the step re-plan point is counted once per planned step."""
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import planner, program, sidestate
    from test_speed3b import NAMES, _relief_session, _summary
    monkeypatch.setenv("LITHOCAM_WORKERS", "1")
    s = _relief_session(("face", "rough_plane"))
    pr, tools = s._prog(s.station.programs[0].name), s._tool_map()
    out = {}
    for on in (True, False):
        fresh.ON = on
        sidestate.reset()
        be = planner.make_backend(s.station, program.CELLS)
        ex = program.expand(s.station, s.robot, pr, tools, s.part, None, backend=be)
        out[on] = _summary(ex, s.station)
        if on:
            c, log = dict(fresh.COUNTS), list(fresh.LOG)
    for k, name in enumerate(NAMES):
        assert out[True][k] == out[False][k], name
    assert_add_up(c, log)
    assert_real_log(c, log)


# ------------------------------------------------------------------------------------------------------------
# Every decision point through its real code path (test audit wave 2, sections 13-14: 9 of 12 never fired).
# Each case runs with the counters on and off: the counters and the log entries are asserted, and the output of
# the planner function is the same, bit for bit, with the counters off (timings excluded: keys ending in _s).
POINTS = ("link.tier", "link.retreat", "link.reuse", "link.end_alt", "posture.table", "posture.alt",
          "reach.end_spin", "reach.end_tilt", "reach.end_repair", "reach.exit_retreat", "step.replan",
          "step.cable_wrist")


def _same(a, b, path="out"):
    """Deep equality, exact: arrays bit for bit, floats exact; dict keys of times (ending in _s, "seconds") left out."""
    if isinstance(a, dict) or isinstance(b, dict):
        assert isinstance(a, dict) and isinstance(b, dict), path
        ka = {k for k in a if not (str(k).endswith("_s") or k == "seconds")}
        kb = {k for k in b if not (str(k).endswith("_s") or k == "seconds")}
        assert ka == kb, (path, ka ^ kb)
        for k in ka:
            _same(a[k], b[k], "{}[{!r}]".format(path, k))
    elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        assert np.array_equal(np.asarray(a), np.asarray(b)), path
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, "{}[{}]".format(path, i))
    else:
        assert a == b, (path, a, b)


def _on_off(d, run):
    """run() with the counters on, then off: (output on, counts, log). The outputs are the same, the counters stay
    empty when off, and the counters add up."""
    d.reset()
    d.ON = True
    a = run()
    c, log = dict(d.COUNTS), [list(e) for e in d.LOG]
    d.reset()
    d.ON = False
    b = run()
    assert not d.COUNTS and not d.LOG
    d.ON = True
    _same(a, b)
    assert_add_up(c, log)
    assert_real_log(c, log)
    return a, c, log


def _entries(log, point):
    return [e for e in log if e[0] == point]


def _arms(e):
    return [r[0] for r in e[3]]


def _link(res):
    return {"ok": res.ok, "tier": res.tier, "engine": res.engine, "kinds": list(res.kinds), "reason": res.reason,
            "W": np.asarray(res.waypoints), "Q": np.asarray(res.samples), "E": np.asarray(res.samples_e),
            "motion": res.motion_s, "used": dict(res.used), "tried": list(res.tried),
            "checks": {k: v for k, v in (res.checks or {}).items() if not isinstance(v, float)}}


def test_link_retreat_reuse_and_end_alternates_fire_and_keep_the_link(fresh):
    pytest.importorskip("tesseract_robotics", reason="tesseract-robotics not installed")
    from lithocam import linkplan
    from test_linkplan import _fin, _q
    from test_link_typed import _setup
    robot, be, qa, qb, scene = _fin()
    # link.retreat: the retreat tier backs away at both ends; the length pair that passed won
    opt = linkplan.LinkOptions(tiers=(linkplan.TIER_RETREAT,), seed=2, retreat_mm=(40.0, 80.0))
    res, c, log = _on_off(fresh, lambda: _link(linkplan.plan_link(robot, be, qa, qb, scene, options=opt)))
    assert res["ok"] and res["tier"] == linkplan.TIER_RETREAT
    (e,) = _entries(log, "link.retreat")
    info = res["checks"]["retreat"]
    win = "{:g}/{:g}".format(info["start_mm"], info["goal_mm"])
    assert e[1] == "first" and e[4] == len(e[3]) - 1 and _arms(e)[-1] == win
    assert c["link.retreat.calls"] == 1 and c["link.retreat.won"] == 1
    assert c["link.retreat.arm.{}.won".format(win)] == 1
    assert c["link.tier.arm.t{}.won".format(linkplan.TIER_RETREAT)] == 1
    # refused: one length pair tried, none won
    opt1 = linkplan.LinkOptions(tiers=(linkplan.TIER_RETREAT,), retreat_mm=(40.0,), retreat_tiers=(1,))
    res, c, log = _on_off(fresh, lambda: _link(linkplan.plan_link(robot, be, qa, qb, scene, options=opt1)))
    assert not res["ok"]
    (e,) = _entries(log, "link.retreat")
    assert _arms(e) == ["40/40"] and e[4] == -1 and c["link.retreat.none"] == 1 and c["link.retreat.failed"] == 1
    assert c.get("link.retreat.won", 0) == 0 and c["link.tier.none"] == 1
    # link.reuse: the remembered link of a tier 3 plan proposed for nearby ends, the first candidate wins
    mem = []
    assert linkplan.plan_link(robot, be, qa, qb, scene, options=linkplan.LinkOptions(tiers=(3,), seed=1,
                                                                                     memory=mem)).ok
    qa2, qb2 = _q(robot, [-30, -300, 80], qa), _q(robot, [-30, 300, 80], qb)
    ru = linkplan.LinkOptions(tiers=(linkplan.TIER_REUSE,), memory=mem)
    res, c, log = _on_off(fresh, lambda: _link(linkplan.plan_link(robot, be, qa2, qb2, scene, options=ru)))
    assert res["ok"] and res["engine"] == "reuse"
    (e,) = _entries(log, "link.reuse")
    assert _arms(e) == ["near1"] and e[4] == 0 and c["link.reuse.tried"] == res["checks"]["reuse"]["tried"] == 1
    res, c, log = _on_off(fresh, lambda: _link(linkplan.plan_link(robot, be, qb2, qa2, scene, options=ru)))
    assert res["ok"] and _arms(_entries(log, "link.reuse")[0]) == ["near1r"]          # the remembered link reversed
    # refused: the only remembered link is the straight move through the fin; its reverse is too far: none won
    bad = [{"qs": qa, "qg": qb, "es": 0.0, "eg": 0.0, "W": np.vstack([qa, qb]), "E": np.zeros(2)}]
    ru_bad = linkplan.LinkOptions(tiers=(linkplan.TIER_REUSE,), memory=bad)
    res, c, log = _on_off(fresh, lambda: _link(linkplan.plan_link(robot, be, qa, qb, scene, options=ru_bad)))
    assert not res["ok"]
    (e,) = _entries(log, "link.reuse")
    assert _arms(e) == ["near1"] and e[4] == -1 and [r[2] for r in e[3]] == [0]
    assert c["link.reuse.none"] == 1 and c["link.reuse.failed"] == 1 and c.get("link.reuse.won", 0) == 0
    # link.end_alt: the goal end in the fin; its other postures in the caller's order, the second one is clear
    robot, be, qa, qb, inside, scene = _setup()
    alts = lambda end, q, e: [(inside, "still inside"), (qb, "clear")]          # noqa: E731
    res, c, log = _on_off(fresh, lambda: _link(linkplan.plan_link(robot, be, qa, inside, scene, alternates=alts)))
    assert res["ok"] and res["used"]["goal"][0] == "clear"
    (e,) = _entries(log, "link.end_alt")
    assert _arms(e) == ["still_inside", "clear"] and e[4] == 1 and [r[2] for r in e[3]] == [0, 1]
    assert c["link.end_alt.rank2"] == 1 and c["link.end_alt.arm.still_inside.tried"] == 1
    same = lambda end, q, e: [(inside, "same")]                                  # noqa: E731
    res, c, log = _on_off(fresh, lambda: _link(linkplan.plan_link(robot, be, qa, inside, scene, alternates=same)))
    assert not res["ok"] and c["link.end_alt.none"] == 1 and c["link.end_alt.tried"] == 1


def test_posture_alt_fires_where_another_configuration_reaches_more(fresh):
    """Two passes: one in front of the IRB 6700, one behind it (3.2 m back in the work frame) that only the back
    configuration reaches; the table is off (table_deg []), so the other configurations are tried (posture.alt)."""
    from lithocam.studio import planner, posture, program
    from test_statue_posture import _Cell
    robot = program.load_robot("irb6700")
    be = planner.TesseractBackend(_Cell(robot))
    work = np.eye(4)
    work[:3, 3] = [1.6, 0.0, 0.6]
    ax = np.array([0.0, 0.0, 1.0])
    moves = []
    for xo in (0.0, -3200.0):
        moves += [("rapid", np.array([xo, 0.0, 40.0]), ax, {"e1": 0.0}),
                  ("rapid", np.array([xo, 0.0, 2.0]), ax, {"e1": 0.0}),
                  ("plunge", np.array([xo, 0.0, 0.0]), ax, {"e1": 0.0})]
        moves += [("feed", np.array([xo + 20.0 * i, 0.0, 0.0]), ax, {"e1": 0.0}) for i in range(1, 6)]
        moves.append(("rapid", np.array([xo + 100.0, 0.0, 15.0]), ax, {"e1": 0.0}))
    home = np.asarray(program.HOME["irb6700"], float)
    spins = [2 * math.pi * k / 8 for k in range(8)]
    out, c, log = _on_off(fresh, lambda: posture.plan(robot, be, work, np.eye(4), moves, home, spins,
                                                      np.zeros(len(moves)), 0.0, 10.0,
                                                      posture.settings({"table_deg": []})))
    rep = out[5]
    assert rep["posture_choice"] == "regions" and rep["posture_alt_tried"] == 1
    (e,) = _entries(log, "posture.alt")
    assert e[1] == "best" and _arms(e) == ["back"] and e[4] == 0
    assert c["posture.alt.tried"] == rep["posture_alt_tried"] + rep.get("posture_alt_bound_skipped", 0)
    assert c["posture.alt.arm.back.won"] == 1 and "posture.table.calls" not in c       # the table is off


class _TieSolver:
    """posture._Solver for the prunable flags (bandit audit fix 4): the IK bound of every configuration and table
    offset is the whole pass (5 cut samples, nothing blocked); the n-th ladder run of a plan follows min(n + 2, 5)
    cut samples (pass 1: 3, then 4, then 5). So the first offset or configuration tried after pass 1 follows 4 and
    loses to the next one, which follows all 5: the bound of the loser (5) is not above the winner's result, so the
    winner known first would have skipped it (prunable)."""

    def __init__(self, *a, **k):
        self.ladder_calls = self.bound_checks = 0
        self.node_cost = None

    def rungs(self, moves, e_deg):
        return [float(e) for e in e_deg]

    def mask(self, rungs):
        return np.ones((len(rungs), 8), bool)

    def blocked(self, *a, **k):
        return 0

    def solve(self, moves, e_deg, q, branches, e_seed=None, rungs=None):
        self.ladder_calls += 1
        got, oks = min(self.ladder_calls + 2, 5), []
        for m in moves:
            cut = m[0] in ("feed", "plunge")
            oks.append(got > 0 if cut else True)
            got -= int(cut)
        return [np.zeros(6) for _ in moves], oks, [0.0] * len(moves)


@pytest.mark.parametrize("point", ["posture.table", "posture.alt"])
def test_posture_best_of_points_flag_the_losers_the_winner_prunes(fresh, monkeypatch, point):
    from lithocam.studio import posture, program
    monkeypatch.setattr(posture, "_Solver", _TieSolver)
    robot = program.load_robot("irb6700")
    ax = np.array([0.0, 0.0, 1.0])
    moves = [("rapid", np.array([0.0, 0.0, 40.0]), ax, {"e1": 0.0}), ("plunge", np.array([0.0, 0.0, 0.0]), ax,
                                                                       {"e1": 0.0})]
    moves += [("feed", np.array([20.0 * i, 0.0, 0.0]), ax, {"e1": 0.0}) for i in range(1, 5)]
    moves.append(("rapid", np.array([80.0, 0.0, 15.0]), ax, {"e1": 0.0}))
    home = np.asarray(program.HOME["irb6700"], float)
    cfg = posture.settings({"table_deg": [5.0]} if point == "posture.table" else {"table_deg": []})
    out, c, log = _on_off(fresh, lambda: posture.plan(robot, object(), np.eye(4), np.eye(4), moves, home, [0.0],
                                                      np.zeros(len(moves)), 0.0, 10.0, cfg))
    (e,) = _entries(log, point)
    assert e[1] == "best" and len(e[3]) == 2 and e[4] == 1
    assert [r[2] for r in e[3]] == [0, 1] and [r[3] for r in e[3]] == [1, 0]       # the loser is prunable
    if point == "posture.table":
        assert _arms(e) == ["de+5", "de-5"] and out[5]["posture_table_tried"] == 2
        assert out[5]["posture_table_offsets"] == {"5": 1} and "posture.alt.calls" not in c
    else:
        assert out[5]["posture_alt_tried"] == 2 and out[5]["posture_alt_skipped"] == 1   # the third: bound <= 5
        assert out[5]["posture_choice"] == "regions" and "posture.table.calls" not in c
    spec = importlib.util.spec_from_file_location("bandit_audit", str(TOOLS / "bandit_audit.py"))
    ba = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ba)
    call = ba.Call(*e, run="r")
    assert call.oracle_saving() == e[3][0][1] == call.wasted()


def test_reach_end_spin_fires_and_counts_every_posture_tried(fresh):
    from lithocam.studio import statue_ops
    from test_rough_end_clear import LIM, W, _step

    def run(spins, bad):
        robot, moves, qs, oks, chosen, e_deg, Fr, wk = _step()
        q_end0 = qs[-1].copy()
        rep = statue_ops.clear_step_ends(robot, moves, qs, oks, chosen, e_deg, 0.0, W, np.eye(4), np.radians(spins),
                                         LIM, (lambda q, e: bad(q, q_end0)), None, lambda q, e, k: False)
        return rep, qs, chosen
    near = lambda q, q0: abs(statue_ops._ang(q[5] - q0[5])) < math.radians(20.0)       # noqa: E731
    (rep, qs, ch), c, log = _on_off(fresh, lambda: run([0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0], near))
    assert rep["last"] == "fixed"
    (e,) = _entries(log, "reach.end_spin")
    assert c["reach.end_spin.tried"] == rep["last_tried"] == len(e[3]) and e[4] == len(e[3]) - 1
    assert c["reach.end_spin.won"] == 1 and _arms(e)[0].startswith("s+0b")       # the cut's own spin first
    assert _arms(e)[-1].startswith("s{:+.0f}b".format(math.degrees(ch[-1])))
    (rep, qs, ch), c, log = _on_off(fresh, lambda: run([0.0, 30.0], lambda q, q0: True))
    assert rep["last"] == "not found" and c["reach.end_spin.none"] == 1
    assert c["reach.end_spin.tried"] == c["reach.end_spin.failed"] == rep["last_tried"] >= 2


def test_reach_end_tilt_fires_and_counts_every_tilt_tried(fresh):
    from lithocam.studio import statue_ops
    from test_rough_end_tilt import LIM, W, _near_miss, _step, _tilt_of

    def run(need):
        robot, moves, qs, oks, chosen, e_deg, Fr, wk = _step()
        a0 = robot.tcp(qs[-1])[:3, 2].copy()
        bad = (lambda q, e: _tilt_of(robot, q, a0) < 3.0 - 1e-6) if need is None else _near_miss(robot, qs, a0, need)
        rep = statue_ops.tilt_step_ends(robot, moves, qs, oks, chosen, e_deg, 0.0, W, np.eye(4), LIM, ["last"],
                                        bad, None, lambda q, e, k: False, 5.0)
        return rep, qs, [np.asarray(m[2], float) for m in moves]
    (rep, qs, axes), c, log = _on_off(fresh, lambda: run(None))
    assert rep["last"] == "tilted"
    (e,) = _entries(log, "reach.end_tilt")
    assert c["reach.end_tilt.tried"] == rep["last_tilt_tried"] == len(e[3]) and e[4] == len(e[3]) - 1
    assert c["reach.end_tilt.won"] == 1 and _arms(e)[-1].startswith("t{:g}p".format(rep["last_tilt_deg"]))
    (rep, qs, axes), c, log = _on_off(fresh, lambda: run(20.0))                # no tilt up to 5 deg clears it
    assert rep["last"] == "not found" and c["reach.end_tilt.none"] == 1
    assert c["reach.end_tilt.tried"] == c["reach.end_tilt.failed"] == rep["last_tilt_tried"] > 0


@needs_core
def test_reach_end_repair_fires_on_the_repair_ladder(fresh):
    """statue_ops.fix_link_ends with the repair ladder: a retract end no lift frees (the cell meets the cutter above
    20 mm at x 10 mm) is freed by a table turn of 2.5 deg (the tip leaves x 10 mm); the spin rungs before it do not
    move the tip of this robot and fail. With the table rung left out nothing frees it: none won. Three spin sizes:
    every arm label names its rung, lift and size, so no two arms of a call share a label (bandit audit fix 2: the
    label without the size repeated 'spin@<lift>' and the audit merged the repeats into one try)."""
    from lithocam import statue as S
    from lithocam.studio import statue_ops as O, statue_repair as RP
    from test_statue import grid_block
    from test_statue_links import _TipRobot, _fake_inner, _q
    V, F = grid_block(61, 61, (60.0, 60.0), 20.0, lambda X, Y: np.zeros_like(X))
    model = S.make_model(V, F, table_radius=0.0, field_cell=1.0, field_max=20.0)
    cut = S.Cutter("ball", 3.0, 3.0, 10.0, 3.0, 25.0)
    a = np.array([0.0, 0.0, 1.0])
    mv = lambda k, x, z: (k, np.array([x, 30.0, z]), a, {"e1": 0.0})      # noqa: E731

    def run(rungs):
        moves = [mv("feed", 8, 20), mv("feed", 10, 20), mv("rapid", 10, 25), mv("rapid", 30, 40),
                 mv("rapid", 50, 22), mv("plunge", 50, 20), mv("feed", 52, 20)]
        qs = [_q(8, 30, 20), _q(10, 30, 20), _q(10, 30, 25), _q(30, 30, 40), _q(50, 30, 22), _q(50, 30, 20),
              _q(52, 30, 20)]
        stuck = O.CutterGuard(_fake_inner(lambda q: abs(q[0] - 0.010) < 1e-9 and q[2] > 0.0201), _TipRobot(),
                              np.eye(4), np.eye(4), 0.0, model, cut, body=False)
        e_deg = np.zeros(7)
        rp = RP.settings({"rungs": rungs, "spin_deg": [5.0, 10.0, 15.0], "table_deg": [2.5]})
        changed, rep, _ = O.fix_link_ends(_TipRobot(), stuck, np.eye(4), np.eye(4), 0.0, moves, qs, [True] * 7,
                                          [0.0] * 7, e_deg, np.radians(10.0), repair=rp)
        return changed, rep, qs, e_deg, moves
    (changed, rep, qs, e_deg, moves), c, log = _on_off(fresh, lambda: run(["spin", "table"]))
    assert changed == [2] and rep.get("ends_repaired") == 1 and rep["ends_by_rung"] == {"table": 1}
    (e,) = _entries(log, "reach.end_repair")
    arms = _arms(e)
    assert arms[-1].startswith("table@") and e[4] == len(arms) - 1 and c["reach.end_repair.won"] == 1
    assert {x.split("@")[0] for x in arms[:-1]} == {"spin"} and c["reach.end_repair.failed"] == len(arms) - 1
    case = rep["repair_cases"][0]
    assert arms[-1] == "table@{:g}:{:g}".format(case["lift_mm"], case["value"]) == "table@{:g}:2.5".format(
        case["lift_mm"])
    assert len(set(arms)) == len(arms) > 3                                   # one label per arm
    lifts = sorted({x.split("@")[1].split(":")[0] for x in arms[:-1]})
    assert sorted(arms[:-1]) == sorted("spin@{}:{:g}".format(L, v) for L in lifts for v in (5, 10, 15))
    assert all(c["reach.end_repair.arm.{}.tried".format(a)] == 1 for a in arms)
    (changed, rep, qs, e_deg, moves), c, log = _on_off(fresh, lambda: run(["spin"]))
    assert changed == [] and rep["ends_unfixed"] == 1
    (e,) = _entries(log, "reach.end_repair")
    assert e[4] == -1 and c["reach.end_repair.none"] == 1 and all(x.startswith("spin@") for x in _arms(e))
    assert len(set(_arms(e))) == len(_arms(e)) and {x.rsplit(":", 1)[1] for x in _arms(e)} == {"5", "10", "15"}


@needs_core
def test_reach_exit_retreat_fires_on_a_shorter_retract(fresh):
    """statue_ops.shorten_exits (the fixture of test_setup_in_rule.py): contact above 15 mm frees the quarter
    retract after the half failed; contact from 2 mm frees none; an exit after the last cut is not tried."""
    from lithocam.studio import program, statue_ops
    robot = program.load_robot("irb6700")
    work = np.eye(4)
    work[:3, 3] = [1.6, 0.0, 0.6]
    a = np.array([0.0, 0.0, 1.0])
    mv = lambda kind, x, z: (kind, np.array([float(x), 0.0, float(z)]), a, {"e1": 0.0})       # noqa: E731
    moves = [mv("rapid", 0, 40), mv("plunge", 0, 0), mv("feed", 30, 0), mv("rapid", 30, 40), mv("rapid", 60, 40),
             mv("plunge", 60, 0), mv("feed", 90, 0), mv("rapid", 90, 40)]
    Fr, wk = statue_ops._frames(work, np.eye(4), 0.0)
    q = np.asarray(program.HOME["irb6700"], float)
    qs = []
    for m in moves:
        q, ok = robot.solve_pose(statue_ops._pose_of(m, 0.0, 0.0, Fr, wk, 0.0), q)
        assert ok
        qs.append(np.asarray(q, float))

    class B:
        checks_collision = True

        def __init__(self, z_hit):
            self.z = work[2, 3] + z_hit / 1000.0

        def in_collision(self, qq, e1=None):
            return bool(robot.tcp(np.asarray(qq, float))[2, 3] > self.z)

        def in_collision_many(self, Q, e1=None, certify=True):
            return np.array([self.in_collision(x) for x in np.asarray(Q, float)])

    def run(z_hit, exits):
        mv_, q_, ok_ = list(moves), [x.copy() for x in qs], [True] * len(moves)
        for s in exits:
            ok_[s] = False
        still = statue_ops.shorten_exits(robot, B(z_hit), work, np.eye(4), 0.0, mv_, q_, ok_, [0.0] * len(moves),
                                         np.zeros(len(moves)), exits, math.radians(10.0))
        return still, mv_, q_, ok_
    (still, mv_, q_, ok_), c, log = _on_off(fresh, lambda: run(15.0, [3]))
    assert still == [] and np.allclose(mv_[3][1], [30.0, 0.0, 10.0])
    (e,) = _entries(log, "reach.exit_retreat")
    assert _arms(e) == ["f0.5", "f0.25"] and e[4] == 1 and c["reach.exit_retreat.arm.f0.25.won"] == 1
    (still, mv_, q_, ok_), c, log = _on_off(fresh, lambda: run(2.0, [3]))
    (e,) = _entries(log, "reach.exit_retreat")
    assert still == [3] and _arms(e) == ["f0.5", "f0.25", "f0.125"] and e[4] == -1
    assert c["reach.exit_retreat.none"] == 1
    (still, mv_, q_, ok_), c, log = _on_off(fresh, lambda: run(15.0, [7]))
    assert still == [7] and "reach.exit_retreat.calls" not in c


def _fake_steps(monkeypatch, refuse_first, dropped=None):
    """program._plan_steps faked (as in test_body_clearance.py), the decision code of program._plan_cl real: the
    first `refuse_first` plans refuse a link; with `dropped` = (first plan, wrist fixed) the report gives the cut
    samples the cable allowance leaves out."""
    from lithocam.studio import program, statue_ops
    calls = []

    def fake(i, p, label, moves, F, wk, q, robot, backend, links, *a, **k):
        cfg = p.get("arm_configuration")
        calls.append(cfg)
        if len(calls) <= refuse_first:
            links.refused += 1
            links.errors.append("step {}: {}: link refused (not posted): try {}".format(i + 1, label, len(calls)))
        fixed = isinstance(cfg, dict) and cfg.get("wrist") == "fixed"
        r = {"posture_mode": "one" if cfg is None else cfg["mode"],
             "posture_choice": "regions" if cfg is None else "one configuration",
             "posture_wrist": "fixed" if fixed else "free"}
        if dropped is not None:
            r.update(wrist_out_of_reach_samples=5, reach_dropped_points=dropped[1] if fixed else dropped[0])
        statue_ops.REPORTS["k"] = r
        statue_ops._LAST_STEP["key"] = "k"
        return program.ClPlan(np.zeros(6), rmoves=[], qs=[], oks=[], e1m=np.zeros(0))
    monkeypatch.setattr(program, "_plan_steps", fake)
    return calls


def test_step_replan_fires_through_the_refused_link_chain(fresh, monkeypatch):
    from types import SimpleNamespace
    from lithocam.studio import program, statue_ops

    def run(refuse):
        calls = _fake_steps(monkeypatch, refuse)
        links = SimpleNamespace(errors=[], refused=0, cfg={}, station=SimpleNamespace(robot="x"))
        msgs = []
        program._plan_cl(4, {}, "Detail B6W", [], None, None, np.zeros(3), SimpleNamespace(dof=3), None, links,
                         None, 0.0, "e1", 4000, msgs)
        return calls, links.refused, list(links.errors), msgs, dict(statue_ops.REPORTS["k"])
    (calls, refused, errs, msgs, rep), c, log = _on_off(fresh, lambda: run(2))
    assert refused == 0 and len(calls) == 3
    (e,) = _entries(log, "step.replan")
    assert _arms(e) == ["default", "single", "single+fixed"] and e[4] == 2 and e[2] == "step 5: Detail B6W"
    assert c["step.replan.rank3"] == 1 and c["step.replan.failed"] == 2
    (calls, refused, errs, msgs, rep), c, log = _on_off(fresh, lambda: run(9))   # every plan refuses: none won
    (e,) = _entries(log, "step.replan")
    assert refused == 1 and len(e[3]) == 3 and e[4] == -1 and c["step.replan.none"] == 1
    (calls, refused, errs, msgs, rep), c, log = _on_off(fresh, lambda: run(0))   # the first plan stands
    (e,) = _entries(log, "step.replan")
    assert len(calls) == 1 and _arms(e) == ["default"] and e[4] == 0


@pytest.mark.cable_unset
@pytest.mark.parametrize("second,won", [(4, True), (12, False)])
def test_step_cable_wrist_fires_when_the_cable_allowance_leaves_samples_out(fresh, monkeypatch, second, won):
    from types import SimpleNamespace
    from lithocam.studio import program, statue_ops
    robot = program.load_robot("irb6700")

    def run():
        calls = _fake_steps(monkeypatch, 0, dropped=(10, second))
        links = SimpleNamespace(errors=[], refused=0, cfg={}, robot=None, backend=None,
                                station=SimpleNamespace(robot="irb6700", cable_allowance=None))
        msgs = []
        program._plan_cl(2, {}, "Finish", [], None, None, np.zeros(6), robot, None, links, None, 0.0, "e1", 4000,
                         msgs)
        return calls, msgs, dict(statue_ops.REPORTS["k"])
    (calls, msgs, rep), c, log = _on_off(fresh, run)
    assert calls == [None, {"mode": "one", "wrist": "fixed"}]
    assert rep["reach_dropped_points"] == (second if won else 10)
    # a best-of decision between the plan made (keep_free: no extra seconds) and the wrist-fixed plan; one of them
    # is kept. The oracle, knowing the free plan stays, skips the wrist-fixed plan: its seconds are the oracle gain
    # (bandit audit fix 3: with the wrist-fixed plan as the only arm the oracle gain was 0 whether it won or lost).
    # Logged in the order paid (wrist_fixed, then keep_free), so the fixed order replays the real seconds (fix 3 of
    # round 2: keep_free first replayed 0 of them, a fake full recovery); no learner replays it (NO_LEARNER)
    (e,) = _entries(log, "step.cable_wrist")
    assert e[1] == "best" and _arms(e) == ["wrist_fixed", "keep_free"] and e[4] == (0 if won else 1)
    assert [r[2] for r in e[3]] == [int(won), int(not won)] and [r[3] for r in e[3]] == [int(not won), 0]
    assert e[3][0][1] > 0.0 and e[3][1][1] == 0.0
    assert c["step.cable_wrist.calls"] == 1 and c["step.cable_wrist.won"] == 1
    assert c.get("step.cable_wrist.arm.wrist_fixed.won", 0) == int(won)
    assert c.get("step.cable_wrist.arm.keep_free.won", 0) == int(not won)
    call = BA.Call(*e, run="r")
    assert call.oracle_saving() == call.wasted() == (0.0 if won else e[3][0][1])
    assert BA.replay_cost(call, call.arms, lambda a: 0.0) == call.total == e[3][0][1]
    runs = [{"name": "r{}".format(k), "date": str(k), "wrapped_s": 1.0, "calls": [BA.Call(*e, run=str(k))] * 2}
            for k in range(3)]
    a = BA.audit(runs)["step.cable_wrist"]
    assert a["ucb1"] is None and a["thompson"] is None and a["runs"] == 3
    assert a["gate"] == "no learner: " + BA.NO_LEARNER["step.cable_wrist"]
    assert a["oracle_ms"] == (0.0 if won else 6 * e[3][0][1])


def test_stage_poll_writes_the_decision_counters_and_log_of_a_child_process(tmp_path):
    """tools/stage_poll/sitecustomize.py in a real child process: its stage file carries counters.decisions and the
    decision log, and bench_planner.merge_stage_files puts the process id first in each log entry."""
    import os
    import subprocess
    import sys
    code = ("from lithocam import decisions as d\n"
            "d.record('link.tier', [('t1', 0.25), ('t3', 0.5)], 1)\n"
            "t = d.Trial('reach.end_spin')\n"
            "t.next('s+0b0')\n"
            "t.finish(False)\n")
    env = dict(os.environ, LITHOCAM_STAGE_DIR=str(tmp_path), LITHOCAM_STAGE_PERIOD="1000", LITHOCAM_DECISIONS="1")
    src = Path(__file__).resolve().parents[1] / "src"
    env["PYTHONPATH"] = os.pathsep.join([str(TOOLS / "stage_poll"), str(src), env.get("PYTHONPATH", "")])
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    (f,) = list(tmp_path.glob("stage_*.json"))
    st = json.loads(f.read_text())
    assert st["decisions"]["link.tier.calls"] == 1 and st["decisions"]["link.tier.arm.t3.won"] == 1
    assert st["decisions"]["reach.end_spin.none"] == 1
    assert st["decision_log"][0] == ["link.tier", "first", "", [["t1", 250.0, 0, 0], ["t3", 500.0, 1, 0]], 1]
    assert st["decision_log"][1][0] == "reach.end_spin" and st["decision_log"][1][4] == -1
    spec = importlib.util.spec_from_file_location("bench_planner", str(TOOLS / "bench_planner.py"))
    bp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bp)
    m = bp.merge_stage_files(tmp_path)
    assert m["counters"]["decisions"]["link.tier.tried"] == 2
    assert [e[:2] for e in m["decision_log"]] == [[st["pid"], "link.tier"], [st["pid"], "reach.end_spin"]]


def test_assert_real_log_rejects_a_real_cost_mismatch():
    """Kills the tolerance mutation rel=1e-12 -> 1e-3: a call whose replay in its own order drops a 0.001 ms prunable try
    (decisions.record rounds to 0.001 ms) on a 10.0 ms winner is a real cost mismatch and must fail; the entry in
    the order paid (a failed try, then the winner) passes."""
    before = Counter(FIRED)
    ok = ["p", "first", "", [["a", 0.001, 0, 0], ["b", 10.0, 1, 0]], 1]
    assert_real_log({"p.calls": 1}, [ok])                                      # exact: replays to its total
    bad = ["p", "best", "", [["b", 10.0, 1, 0], ["a", 0.001, 0, 1]], 0]        # the pruned loser is not replayed: 10.0 of 10.001
    with pytest.raises(AssertionError):
        assert_real_log({"p.calls": 1}, [bad])
    FIRED.clear()
    FIRED.update(before)                                                       # "p" is not a planner point

# Needs the whole file, in order: FIRED is filled by the tests above (not for -k, xdist or random order).
def test_every_decision_point_has_a_test_that_fires_it():
    """The points listed here are exactly the ones the planner instruments (each a literal in its source), and
    each fired at run time in a real code path of a test above (its decisions.COUNTS calls, collected in FIRED by
    assert_real_log; a string literal in this file proves nothing). Runs after those tests: run the whole file."""
    import re
    src = Path(__file__).resolve().parents[1] / "src" / "lithocam"
    text = "".join(p.read_text(encoding="utf-8") for p in src.rglob("*.py"))
    found = set(re.findall(r'_dec\.(?:Trial|record)\(\s*"([a-z_.]+)"', text))
    assert found == set(POINTS)
    assert {p: FIRED[p] for p in POINTS if FIRED[p] < 1} == {}


def test_the_planner_never_reads_the_counters():
    """Measurements only: no planner module reads COUNTS, LOG, ON or snapshot of lithocam.decisions (only
    decisions.py itself), so no plan can depend on them."""
    import re
    src = Path(__file__).resolve().parents[1] / "src" / "lithocam"
    for p in src.rglob("*.py"):
        if p.name == "decisions.py":
            continue
        t = p.read_text(encoding="utf-8")
        assert not re.search(r"(_dec|decisions)\.(COUNTS|LOG|ON|snapshot|reset)\b", t), p.name


def test_bench_merge_carries_the_decision_counters_and_log(tmp_path):
    spec = importlib.util.spec_from_file_location("bench_planner", str(TOOLS / "bench_planner.py"))
    bp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bp)
    for pid in (1, 2):
        (tmp_path / "stage_{}.json".format(pid)).write_text(json.dumps({
            "pid": pid, "acc": [], "decisions": {"link.tier.calls": 1, "link.tier.tried": 2},
            "decision_log": [["link.tier", "first", "", [["t1", 1.0, 0, 0], ["t3", 2.0, 1, 0]], 1]]}))
    m = bp.merge_stage_files(tmp_path)
    assert m["counters"]["decisions"] == {"link.tier.calls": 2, "link.tier.tried": 4}
    assert [e[0] for e in m["decision_log"]] == [1, 2] and m["decision_log"][0][1] == "link.tier"
