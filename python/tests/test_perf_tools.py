# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""python/tools/perf_ledger.py, bandit_audit.py and run_advisor.py (bandit audit phases B to D): the ledger rows
and the like-for-like check, the oracle gain and the frozen-per-run replay of UCB1 and Thompson sampling, the gate,
the advisor's choice, the advice frozen in bench.json, and plans that do not depend on the advised settings."""
import importlib.util
import json
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
BA = None


def _load(name):
    spec = importlib.util.spec_from_file_location(name, str(TOOLS / (name + ".py")))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def pl():
    return _load("perf_ledger")


@pytest.fixture(scope="module")
def ba():
    global BA
    BA = _load("bandit_audit")
    return BA


@pytest.fixture(scope="module")
def ra():
    return _load("run_advisor")


def _bench(folder, wall, workers, gpu, unreachable=2, commit="abc1234", stages=None, log=None):
    folder.mkdir(parents=True)
    d = {"kind": "full", "station": "D:/x/st/round_06.lcs.json", "wall_s": wall,
         "environment": {"time": "2026-12-0{}T10:00:00".format(len(str(folder)) % 9 + 1), "commit": commit,
                         "cpu_logical": 16, "env": {"LITHOCAM_WORKERS": str(workers),
                                                    "LITHOCAM_GPU_CLEAR": "1" if gpu else "0",
                                                    "LITHOCAM_FORCE_CPU": None if gpu else "1"}},
         "rows": {"programs": [{"program": "Rough", "seconds": wall - 10, "samples": 100,
                                "unreachable_or_colliding": unreachable, "refused_links": 0, "errors": 0}]},
         "ranked": {"Rough": {"total_wrapped_s": 50.0, "mechanisms": [
             {"mechanism": k, "calls": 1, "seconds": v} for k, v in (stages or {"posture": 10.0}).items()]}},
         "counters": {"gpu_clear": {}}}
    if log is not None:
        d["decision_log"] = log
    (folder / "bench.json").write_text(json.dumps(d))
    return folder / "bench.json"


def test_ledger_rows_attribution_and_like_for_like(pl, tmp_path):
    _bench(tmp_path / "a" / "p10_gpu_w2", 300, 2, True, stages={"rough_chain": 50.0})
    _bench(tmp_path / "a" / "o99_gpu_w2", 600, 2, True, unreachable=15, stages={"rough_chain": 50.0, "cutter.gap": 300})
    _bench(tmp_path / "a" / "cutcheck_gpu_w2", 400, 2, True, unreachable=15, stages={"rough_chain": 50.0})
    (tmp_path / "a" / "mdonly").mkdir()
    (tmp_path / "a" / "mdonly" / "bench.md").write_text("| Rough | 12.5 | 10 | 1 | 0 | 0 |\n")
    rows = pl.build([tmp_path / "a"])
    by = {r["run"]: r for r in rows}
    assert by["p10_gpu_w2"]["wall_min"] == 5.0 and by["p10_gpu_w2"]["workers"] == "2"
    assert by["mdonly"]["planning_s"] == 12.5 and by["mdonly"]["samples"] == 10
    att = {a["step"]: a for a in pl.attribution(rows)}
    o99 = att["O99 cut-move check (+cost, more checks)"]
    assert o99["like_for_like"].startswith("no: counts") and o99["speedup"] == 0.5
    cc = att["Cut-check speed-up, same verdicts"]
    assert cc["like_for_like"] == "yes" and "cutter.gap -300" in cc["moved"]
    pl.write(tmp_path / "out", rows)
    assert (tmp_path / "out" / "ledger.csv").read_text().splitlines()[0].startswith("run,date,commit")
    assert "| Cut-check speed-up" in (tmp_path / "out" / "ledger.md").read_text()


def _call(arms, ms, winner, kind="first", prunable=None, ctx=""):
    return ["p", kind, ctx, [[a, m, int(i == winner), int(bool(prunable and prunable[i]))]
                              for i, (a, m) in enumerate(zip(arms, ms))], winner]


def test_oracle_and_wasted_time(ba):
    c = ba.Call(*_call(["t1", "t2", "t3"], [10, 20, 30], 2), run="r")
    assert c.oracle_saving() == 30 and c.wasted() == 30
    b = ba.Call("p", "best", "", [["a", 5, 0, 1], ["b", 7, 1, 0], ["c", 9, 0, 0]], 1, "r")
    assert b.oracle_saving() == 5 and b.wasted() == 14
    n = ba.Call("p", "first", "", [["a", 5, 0, 0], ["b", 7, 0, 0]], -1, "r")
    assert n.oracle_saving() == 0                     # nothing won: refusing needs every arm


def _runs(winners_per_run, arms=("t1", "t2", "t3"), ms=(10.0, 10.0, 10.0)):
    runs = []
    for k, ws in enumerate(winners_per_run):
        calls = []
        for w in ws:
            i = arms.index(w)
            calls.append(_call(list(arms[:i + 1]), list(ms[:i + 1]), i))
        runs.append([BA.Call(*c, run=str(k)) for c in calls])
    return runs


def test_replay_recovers_a_stable_winner_and_not_a_random_one(ba):
    stable = _runs([["t3"] * 20] * 4)
    r1 = ba.replay(stable, "ucb1")
    r2 = ba.replay(stable, "thompson")
    assert r1["recovered"] == pytest.approx(1.0) and r2["recovered"] > 0.9
    import random
    rng = random.Random(3)
    noisy = _runs([[rng.choice(["t1", "t2", "t3"]) for _ in range(30)] for _ in range(4)])
    assert ba.replay(noisy, "ucb1")["recovered"] < 0.5
    assert ba.stability(stable) == 1.0
    # Thompson samples: a bound over ten fixed seeds (measured: stable 1.0 on every seed, noisy 0.13 to 0.20)
    th_stable = [ba.replay(stable, "thompson", s)["recovered"] for s in range(1, 11)]
    th_noisy = [ba.replay(noisy, "thompson", s)["recovered"] for s in range(1, 11)]
    assert min(th_stable) >= 0.95 and max(th_noisy) <= 0.25, (th_stable, th_noisy)


def test_gate_verdicts(ba):
    a = {"runs": 2, "oracle_share": 0.5, "ucb1": 1.0, "thompson": 1.0}
    assert ba.gate(a).startswith("no verdict")
    assert ba.gate(dict(a, runs=3, oracle_share=0.05)).startswith("keep the fixed order: oracle")
    assert ba.gate(dict(a, runs=3, ucb1=0.2, thompson=0.3)).startswith("keep the fixed order: learners")
    assert ba.gate(dict(a, runs=3)).startswith("candidate")
    # split learner scores: the better learner decides (either one), a missing score does not count
    assert ba.gate(dict(a, runs=3, ucb1=0.6, thompson=0.2)).startswith("candidate")
    assert ba.gate(dict(a, runs=3, ucb1=0.2, thompson=0.6)).startswith("candidate")
    assert ba.gate(dict(a, runs=3, ucb1=None, thompson=0.6)).startswith("candidate")
    assert ba.gate(dict(a, runs=3, ucb1=None, thompson=None)) == "keep the fixed order: learners recover 0% < 50%"


def test_gate_thresholds_on_both_sides(ba):
    """Each threshold of plans/PLAN_BANDIT_AUDIT_2026-12-05.md phase C at its value and just below it."""
    a = {"runs": 3, "oracle_share": 0.10, "ucb1": 0.5, "thompson": None}
    assert (ba.GATE_RUNS, ba.GATE_ORACLE, ba.GATE_RECOVER) == (3, 0.10, 0.5)
    assert ba.gate(a).startswith("candidate")                                   # every threshold met exactly
    assert ba.gate(dict(a, runs=2)) == "no verdict: 2 run(s) with counters (needs 3)"
    assert ba.gate(dict(a, oracle_share=0.0999)) == "keep the fixed order: oracle gain 10.0% < 10% of plan time"
    assert ba.gate(dict(a, ucb1=0.4999)) == "keep the fixed order: learners recover 50% < 50%"
    assert ba.gate(dict(a, runs=2, oracle_share=0.0, ucb1=0.0)).startswith("no verdict")   # runs checked first
    assert ba.gate(dict(a, oracle_share=0.05, ucb1=0.0)).startswith("keep the fixed order: oracle")


def test_wasted_oracle_and_shares_by_hand_on_a_small_ledger(ba):
    """Two calls of a best-of point: a (5 ms, prunable) lost, b (7 ms) won, c (9 ms, not prunable) lost; then a
    call nothing won (a 4 ms, b 6 ms). By hand: ms 31, wasted 5 + 9 + 4 + 6 = 24, oracle 5 (only the prunable
    loser of the won call), one winner, at rank 2."""
    calls = [ba.Call("q", "best", "s1", [["a", 5, 0, 1], ["b", 7, 1, 0], ["c", 9, 0, 0]], 1, "r"),
             ba.Call("q", "best", "s1", [["a", 4, 0, 0], ["b", 6, 0, 0]], -1, "r")]
    p = ba.audit_point(calls)
    assert p == {"calls": 2, "tries": 5, "won": 1, "ms": 31.0, "wasted_ms": 24.0, "oracle_ms": 5.0,
                 "first_rank_share": 0.0, "top_winner": ("b", 1), "kind": "best"}
    f = [ba.Call("p", "first", "", [["t1", 10, 0, 0], ["t2", 20, 0, 0], ["t3", 30, 1, 0]], 2, "r"),
         ba.Call("p", "first", "", [["t1", 10, 1, 0]], 0, "r"),
         ba.Call("p", "first", "", [["t1", 10, 1, 0]], 0, "r")]
    p = ba.audit_point(f)
    assert p["wasted_ms"] == 30.0 and p["oracle_ms"] == 30.0 and p["ms"] == 80.0
    assert p["first_rank_share"] == pytest.approx(2 / 3) and p["top_winner"] == ("t1", 2)


def test_replay_cost_and_recovered_gain_by_hand(ba):
    c = ba.Call("p", "first", "", [["t1", 10, 0, 0], ["t2", 20, 1, 0]], 1, "r")
    assert ba.replay_cost(c, ["t2", "t1"], lambda a: 99.0) == 20.0                  # the winner first
    assert ba.replay_cost(c, ["t1", "t2"], lambda a: 99.0) == 30.0                  # the fixed order
    assert ba.replay_cost(c, ["x", "t2"], lambda a: 3.0) == 23.0                    # an arm never tried: its mean
    assert ba.replay_cost(c, ["x"], lambda a: 3.0) == 23.0                          # winner not listed: tried last
    b = ba.Call("q", "best", "", [["a", 5, 0, 1], ["b", 7, 1, 0], ["c", 9, 0, 0]], 1, "r")
    assert ba.replay_cost(b, ["b", "a", "c"], lambda a: 0.0) == 16.0                # a pruned, c is not prunable
    assert ba.replay_cost(b, ["a", "b", "c"], lambda a: 0.0) == 21.0
    n = ba.Call("p", "first", "", [["t1", 4, 0, 0]], -1, "r")
    assert ba.replay_cost(n, ["t1"], lambda a: 0.0) == 4.0
    # two runs of that first-success call: UCB1 learns t2 from run 1 (index t1 0/10, t2 1/20) and tries it first in
    # run 2: base 30, oracle 20, learner 20, recovered (30 - 20) / (30 - 20) = 1
    runs = [[ba.Call("p", "first", "", [["t1", 10, 0, 0], ["t2", 20, 1, 0]], 1, str(k))] for k in range(2)]
    assert ba.replay(runs, "ucb1") == {"base_ms": 30.0, "oracle_ms": 20.0, "learner_ms": 20.0, "recovered": 1.0}
    one = ba.replay(runs[:1], "ucb1")                                               # one run: nothing to replay
    assert one["base_ms"] == 0.0 and one["recovered"] is None


def test_audit_reads_bench_logs(ba, tmp_path):
    log = [[7] + _call(["t1", "t2", "t3"], [10, 20, 30], 2) for _ in range(5)]
    for k in range(3):
        _bench(tmp_path / "r{}".format(k), 100, 2, True, log=log)
    runs = [ba.load_run(tmp_path / "r{}".format(k) / "bench.json") for k in range(3)]
    assert all(r["wrapped_s"] == 50.0 for r in runs) and len(runs[0]["calls"]) == 5
    res = ba.audit(runs)
    p = res["p"]
    assert p["calls"] == 15 and p["oracle_ms"] == 15 * 30 and p["runs"] == 3
    assert p["wasted_ms"] == 15 * 30 and p["ms"] == 15 * 60
    # oracle share: 450 ms of oracle gain over 3 x 50 s of process time = 0.003
    assert p["oracle_share"] == pytest.approx(0.45 / 150.0, rel=1e-12)
    assert p["gate"] == "keep the fixed order: oracle gain 0.3% < 10% of plan time"
    # UCB1 by hand: after run 1 (N 5, each arm tried 5 times, t3 won 5) the index per ms is t1 0.80/10, t2 0.80/20,
    # t3 1.80/30, so t1 then t3 (40 ms a call against 60 fixed and 30 oracle); after run 2 (N 10) the same order.
    # Recovered: (120 - 80) / (120 - 60) = 2/3
    assert p["stable"] == 1.0 and p["ucb1"] == pytest.approx(2 / 3, rel=1e-12)
    text = ba.write_report(None, res, [], None, runs)
    assert "| p | first | 3 | 15 | 45 | 0.9 | 0.5 | 0.5 | 0.30% | 0% | t3 (15) | 100% | 67% |" in text


def test_a_label_repeated_in_a_call_stays_one_arm_per_try(ba):
    """Three tries with one label (the old reach.end_repair label without the size) then the winner: each try is its
    own arm, so the replay in the fixed order costs every try (103 ms) and UCB1, which keeps that order here (the
    1 ms tries have the higher index per ms), recovers nothing. Merged into one arm it reported 2/3 recovered."""
    rows = [["spin@5", 1.0, 0, 0]] * 3 + [["table@5", 100.0, 1, 0]]
    c = ba.Call("reach.end_repair", "first", "", rows, 3, "r")
    assert c.arms == ["spin@5", "spin@5#2", "spin@5#3", "table@5"] and c.winner == 3
    assert ba.replay_cost(c, c.arms, lambda a: 0.0) == 103.0 == c.total
    assert ba.replay_cost(c, ["table@5"] + c.arms[:3], lambda a: 0.0) == 100.0
    assert c.oracle_saving() == 3.0 and c.wasted() == 3.0
    runs = [[ba.Call("reach.end_repair", "first", "", rows, 3, str(k)) for _ in range(10)] for k in range(2)]
    assert ba.replay(runs, "ucb1") == {"base_ms": 1030.0, "oracle_ms": 1000.0, "learner_ms": 1030.0,
                                       "recovered": 0.0}
    p = ba.audit_point(runs[0])
    assert p["tries"] == 40 and p["top_winner"] == ("table@5", 10)


def test_a_suffixed_label_never_collides_with_a_literal_one(ba):
    """The "#k" suffix counts up until the label is free: a label that already ends in "#2" keeps its arm."""
    def arms(labels):
        return ba.Call("p", "first", "", [[a, 1.0, 0, 0] for a in labels], len(labels) - 1, "r").arms
    assert arms(["a#2", "a", "a"]) == ["a#2", "a", "a#3"]
    assert arms(["a", "a", "a#2"]) == ["a", "a#2", "a#2#2"]
    assert arms(["a", "a#2", "a", "a"]) == ["a", "a#2", "a#3", "a#4"]
    for labels in (["a#2", "a", "a"], ["a", "a", "a#2"], ["x", "x#2", "x", "x#3", "x"]):
        assert len(set(arms(labels))) == len(labels), labels


def _cable_wrist(won, t, old=False):
    """A step.cable_wrist row as studio.program logs it (old: the round-2 order, keep_free first)."""
    if old:
        return _cw_call(["keep_free", "wrist_fixed"], [0.0, t], 1 if won else 0, [False, not won])
    return _cw_call(["wrist_fixed", "keep_free"], [t, 0.0], 0 if won else 1, [not won, False])


def _cw_call(arms, ms, winner, prunable):
    rows = [[a, m, int(i == winner), int(p)] for i, (a, m, p) in enumerate(zip(arms, ms, prunable))]
    return BA.Call("step.cable_wrist", "best", "", rows, winner, "r")


def test_the_fixed_order_replays_what_each_logged_call_cost(ba):
    """replay_cost(c, c.arms) == c.total for every shape the planner logs: first-success (winner last, none won),
    best-of with the prunable loser before the winner (posture.table, posture.alt), repeated labels, and
    step.cable_wrist won and lost. The round-2 cable_wrist order (keep_free first) broke it: 0 of 5000 ms."""
    calls = [ba.Call(*_call(["t1", "t2", "t3"], [10, 20, 30], 2), run="r"),
             ba.Call("p", "first", "", [["a", 5, 0, 0], ["b", 7, 0, 0]], -1, "r"),
             ba.Call("q", "best", "", [["de+5", 5, 0, 1], ["de-5", 7, 1, 0]], 1, "r"),
             ba.Call("q", "best", "", [["a", 5, 0, 1], ["b", 7, 1, 0], ["c", 9, 0, 0]], 1, "r"),
             ba.Call("reach.end_repair", "first", "", [["spin@5", 1.0, 0, 0]] * 3 + [["table@5", 100.0, 1, 0]], 3,
                     "r"),
             _cable_wrist(True, 5000.0), _cable_wrist(False, 5000.0)]
    for c in calls:
        assert ba.replay_cost(c, c.arms, lambda a: 0.0) == c.total, (c.point, c.arms)
    old = _cable_wrist(False, 5000.0, old=True)
    assert ba.replay_cost(old, old.arms, lambda a: 0.0) == 0.0 != old.total == 5000.0
    lost, won = _cable_wrist(False, 5000.0), _cable_wrist(True, 5000.0)
    assert lost.oracle_saving() == lost.wasted() == 5000.0 and won.oracle_saving() == won.wasted() == 0.0


def test_cable_wrist_gets_no_learner_replay(ba):
    """A 50/50 split of free plan and wrist-fixed plan over three runs: no learner score and no "candidate" gate
    (round 2 reported UCB1 and Thompson 100 % and "candidate" with no reordering), the oracle gain still reported."""
    import random
    rng = random.Random(5)
    runs = [{"name": "r{}".format(k), "date": "2026-12-0{}".format(k + 1), "wrapped_s": 10.0,
             "calls": [_cable_wrist(rng.random() < 0.5, 5000.0) for _ in range(20)]} for k in range(3)]
    lost = sum(1 for r in runs for c in r["calls"] if c.winner == 1)
    a = ba.audit(runs)["step.cable_wrist"]
    assert 0 < lost < 60 and a["oracle_ms"] == 5000.0 * lost == a["wasted_ms"]
    assert a["ucb1"] is None and a["thompson"] is None
    assert a["gate"] == "no learner: " + ba.NO_LEARNER["step.cable_wrist"] and "candidate" not in a["gate"]
    assert set(ba.NO_LEARNER) == {"step.cable_wrist"}


def test_replay_refuses_calls_of_a_no_learner_point(ba):
    """bandit_audit.replay() on step.cable_wrist calls (audit() never sends them) raises with the reason rather
    than reporting recovered=1.0 on a 50/50 split; a point with a learner still replays."""
    runs = [[_cable_wrist(k % 2 == 0, 5000.0) for k in range(10)] for _ in range(2)]
    for how in ("ucb1", "thompson"):
        with pytest.raises(ValueError, match="no learner: " + ba.NO_LEARNER["step.cable_wrist"][:20]):
            ba.replay(runs, how)
    ok = [[ba.Call("p", "first", "", [["a", 1.0, 0, 0], ["b", 2.0, 1, 0]], 1, "r")] for _ in range(2)]
    assert ba.replay(ok, "ucb1")["base_ms"] == 3.0


def test_the_report_prints_the_cable_wrist_row_with_no_learner_and_its_oracle_seconds(ba):
    """write_report() renders step.cable_wrist as "-" for UCB1 and Thompson, the "no learner: ..." gate, and the
    wasted and oracle seconds (5000 ms lost on each of 3 calls = 15.0 s)."""
    runs = [{"name": "r{}".format(k), "date": "2026-12-0{}".format(k + 1), "wrapped_s": 100.0,
             "calls": [_cable_wrist(False, 5000.0) for _ in range(3)]} for k in range(2)]
    res = ba.audit(runs)
    text = ba.write_report(None, res, [], None, runs)
    row = [ln for ln in text.splitlines() if ln.startswith("| step.cable_wrist ")]
    assert len(row) == 1
    cells = [x.strip() for x in row[0].strip("|").split("|")]
    assert cells[5] == "30.0" and cells[6] == "30.0" and cells[7] == "30.0"        # s, wasted s, oracle s
    assert cells[12] == "-" and cells[13] == "-" and cells[14] == "no learner: " + ba.NO_LEARNER["step.cable_wrist"]

def test_runs_without_counters_do_not_dilute_the_oracle_share(ba):
    """oracle_share divides by the process seconds of the runs with decision counters only: three counted runs
    (100 calls, 10 ms oracle gain each, 5 s) give 3 s / 15 s = 0.2 with or without three older uncounted runs."""
    def call():
        return ba.Call("p", "first", "", [["t1", 10.0, 0, 0], ["t2", 20.0, 1, 0]], 1, "r")
    counted = [{"name": "c{}".format(k), "date": "2026-12-0{}".format(k + 1), "calls": [call() for _ in range(100)],
                "wrapped_s": 5.0} for k in range(3)]
    blank = [{"name": "u{}".format(k), "date": "2026-11-0{}".format(k + 1), "calls": [], "wrapped_s": 5.0}
             for k in range(3)]
    alone = ba.audit(counted)["p"]
    mixed = ba.audit(counted + blank)["p"]
    assert alone["oracle_share"] == pytest.approx(0.2, rel=1e-12) and alone["runs"] == 3
    assert mixed["oracle_share"] == alone["oracle_share"] and mixed["runs"] == 3
    assert mixed["gate"] == alone["gate"]
    big = [dict(b, wrapped_s=1000.0) for b in blank]                 # however long the uncounted runs were
    assert ba.audit(counted + big)["p"]["oracle_share"] == alone["oracle_share"]
    assert ba.audit(blank) == {}


def test_lcr_link_winners_and_the_past_results_table(ba, tmp_path):
    """--lcr: the link tier winners read from a result file's messages (lcr_link_winners) and the Past results table
    of the report (main)."""
    np = pytest.importorskip("numpy")
    h = {"messages": ["step 1: Rough: link replanned, tier 1", "step 2: Rough: posture plan", "step 3: Finish B: "
                      "link replanned, tier 2", "a note: link replanned, tier 5", "step 4: x link replanned, tier 3"]}
    run = tmp_path / "r0"
    run.mkdir()
    np.savez(run / "res.lcr.npz", header=np.frombuffer(json.dumps(h).encode("utf-8"), dtype=np.uint8))
    assert ba.lcr_link_winners(run / "res.lcr.npz") == [("step 1", 1), ("step 3", 2), ("step 4", 3)]
    assert ba.main([str(tmp_path / "audit.md"), "--lcr", str(run / "res.lcr.npz")]) == 0
    text = (tmp_path / "audit.md").read_text()
    assert "## Past results: link tier winners" in text
    assert "| r0 | 3 | {1: 1, 2: 1, 3: 1} | {1: 3, 2: 2, 6: 1, 3: 1, 5: 0} | 0.0 | None |" in text
    assert "Modal-winner share per run: 33%; cross-run prediction (modal winner of the runs before, same step): -." \
        in text


def test_link_tier_past_by_hand(ba):
    """Past results without counters: the winners per tier, the tries the fixed order 1, 2, 6, 3, 5 implies, and
    the seconds lost on tiers that lost, from the phase timers (each try of a tier at that tier's mean)."""
    runs = [{"name": "r0", "winners": [("step 1", 1), ("step 2", 1), ("step 3", 2), ("step 4", 3)],
             "phases": {"t1": 10.0, "t1.verify": 2.0, "t2": 4.0, "t3": 30.0, "t3.tree": 6.0, "tc": 5.0, "other": 99.0},
             "wrapped_s": 120.0, "plan_s": 100.0}]
    (row,) = ba.link_tier_past(runs)
    # t1 tried 4 times, won 2: 12 s * 2/4 = 6; t2 tried 2, won 1: 4 s * 1/2 = 2; t3 tried 1, won 1: 0; tc not tried
    assert row == {"run": "r0", "links": 4, "won_by_tier": {1: 2, 2: 1, 3: 1},
                   "tries_by_tier": {1: 4, 2: 2, 6: 1, 3: 1, 5: 0}, "lost_s_est": 8.0,
                   "wrapped_s": 120.0, "plan_s": 100.0}
    (row,) = ba.link_tier_past([dict(runs[0], order=[2, 1, 3])])
    assert row["tries_by_tier"] == {2: 4, 1: 3, 3: 1} and row["lost_s_est"] == round(4 * 3 / 4 + 12 * 1 / 3, 1)
    st = ba.winner_stability_labels([[("step 1", 1), ("step 2", 2)], [("step 1", 1), ("step 2", 3)]])
    assert st == {"modal_share": [0.5, 0.5], "predict": 0.5}
    text = ba.write_report(None, {}, ba.link_tier_past(runs), st, [])
    assert "| r0 | 4 | {1: 2, 2: 1, 3: 1} | {1: 4, 2: 2, 6: 1, 3: 1, 5: 0} | 8.0 | 120.0 |" in text
    assert "Modal-winner share per run: 50%, 50%; cross-run prediction" in text and "step): 50%." in text


def test_bandit_audit_only_reads(ba, tmp_path):
    """The audit reads bench.json and writes its report only: the inputs are unchanged and nothing else is made."""
    log = [[7] + _call(["t1", "t2"], [10, 20], 1) for _ in range(2)]
    paths = [_bench(tmp_path / "r{}".format(k), 100, 2, True, log=log) for k in range(3)]
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert ba.main([str(tmp_path / "audit.md")] + [str(p) for p in paths]) == 0
    after = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert set(after) - set(before) == {tmp_path / "audit.md"} and all(after[p] == before[p] for p in before)


def _arow(run, commit, date, mode, w, wall, samples=100):
    return {"run": run, "commit": commit, "date": date, "station": "st", "machine": "16 logical CPUs",
            "samples": samples, "unreachable": 2, "refused": 0, "errors": 0, "plan_cache": "",
            "force_cpu": "1" if mode == "cpu" else "", "gpu_clear": "0" if mode == "cpu" else "1",
            "service": "0", "workers": str(w), "gpu_procs": "" if mode == "cpu" else str(w + 1), "wall_min": wall}


def test_advisor_takes_the_latest_like_for_like_winner(ra, monkeypatch):
    monkeypatch.setattr(ra, "detect_gpu", lambda: True)          # advise() without gpu_present asks detect_gpu
    row = _arow
    rows = [row("a", "c1", "2026-12-01", "cpu", 8, 10.0), row("b", "c1", "2026-12-01", "cpu", 2, 12.0),
            row("g", "c1", "2026-12-01", "gpu", 2, 2.0),                       # a GPU run in the CPU comparison
            row("c", "c2", "2026-12-02", "gpu", 2, 5.0), row("d", "c2", "2026-12-02", "cpu", 2, 8.0),
            row("e", "c3", "2026-12-03", "gpu", 4, 1.0, samples=99),          # counts differ: no comparison
            row("f", "c3", "2026-12-03", "cpu", 2, 9.0)]
    adv = ra.advise(rows, "16 logical CPUs")
    assert adv["suggest"] == {"setting": ["gpu-inproc", "2", "3"], "from_commit": "c2", "margin": 1.6}
    assert adv["env"] == {"LITHOCAM_WORKERS": "2", "LITHOCAM_FORCE_CPU": "0", "LITHOCAM_GPU_CLEAR": "1",
                          "LITHOCAM_GPU_SERVICE": "0", "LITHOCAM_GPU_CLEAR_PROCS": "3"}
    assert [c["margin"] for c in adv["evidence"]] == [5.0, 1.6]                # c1: gpu 2.0 vs cpu 10.0
    cpu = ra.advise(rows, "16 logical CPUs", gpu_present=False)
    # without a GPU only c1 is a comparison (c2 has one CPU setting): cpu 8 workers 10.0 vs 2 workers 12.0
    assert cpu["suggest"] == {"setting": ["cpu", "8", ""], "from_commit": "c1", "margin": 1.2}
    assert cpu["env"] == {"LITHOCAM_WORKERS": "8"} and cpu["ledger_rows"] == len(rows)
    assert [[s["setting"] for s in c["settings"]] for c in cpu["evidence"]] == [[["cpu", "8", ""], ["cpu", "2", ""]]]
    assert "LITHOCAM_GPU_CHUNK" not in cpu["not_measured"] and "LITHOCAM_GPU_CHUNK" in adv["not_measured"]
    named = json.dumps({k: cpu[k] for k in ("suggest", "env", "evidence", "not_measured")}).lower()
    assert "gpu" not in named                                                    # no GPU setting or margin named


@pytest.mark.parametrize("present", [True, False])
def test_advisor_main_follows_the_detected_gpu(ra, tmp_path, monkeypatch, present):
    """run_advisor.main asks detect_gpu (mocked here): with a GPU the GPU winner and its margin, without one the
    CPU winner and the CPU margin, and no GPU key in the environment it suggests."""
    rows = [_arow("a", "c1", "2026-12-01", "cpu", 8, 10.0), _arow("b", "c1", "2026-12-01", "cpu", 2, 12.0),
            _arow("g", "c1", "2026-12-01", "gpu", 2, 2.0)]
    (tmp_path / "ledger.json").write_text(json.dumps(rows))
    monkeypatch.setattr(ra, "detect_gpu", lambda: present)
    import os
    env0 = dict(os.environ)
    assert ra.main([str(tmp_path / "ledger.json"), "--machine", "16 logical CPUs", "--out",
                    str(tmp_path / "adv.json")]) == 0
    adv = json.loads((tmp_path / "adv.json").read_text())
    assert adv["gpu_present"] is present
    if present:
        assert adv["suggest"]["setting"] == ["gpu-inproc", "2", "3"] and adv["suggest"]["margin"] == 5.0
        assert adv["env"]["LITHOCAM_GPU_CLEAR"] == "1"
    else:
        assert adv["suggest"]["setting"] == ["cpu", "8", ""] and adv["suggest"]["margin"] == 1.2
        assert adv["env"] == {"LITHOCAM_WORKERS": "8"}
    assert ra.main([str(tmp_path / "ledger.json"), "--no-gpu", "--out", str(tmp_path / "b.json")]) == 0
    assert json.loads((tmp_path / "b.json").read_text())["suggest"]["margin"] == 1.2     # --no-gpu wins over a GPU
    assert dict(os.environ) == env0                                              # advice only, never applied


def test_detect_gpu_reads_lithocam_gpu(ra, monkeypatch):
    from lithocam import gpu
    monkeypatch.setattr(gpu, "warp", lambda: None)
    assert ra.detect_gpu() is False
    monkeypatch.setattr(gpu, "warp", lambda: object())
    assert ra.detect_gpu() is True

    def boom():
        raise RuntimeError("driver")
    monkeypatch.setattr(gpu, "warp", boom)
    assert ra.detect_gpu() is False


@pytest.mark.parametrize("gib,present", [(2.0, False), (3.9, False), (3.99, False), (4.0, True), (8.0, True)])
def test_detect_gpu_refuses_a_gpu_under_4_gib(ra, monkeypatch, tmp_path, gib, present):
    """detect_gpu through the real lithocam.gpu.warp and gpu.devices.chosen on a fake device list (no GPU needed):
    a device under LITHOCAM_GPU_MIN_GIB (default 4) is refused, so the advice is the CPU one; 4 GiB and more pass."""
    import sys
    import types
    from lithocam import gpu
    from lithocam.gpu import devices as D
    for k in (D.ENV_MIN_GIB, D.ENV_DEVICE):
        monkeypatch.delenv(k, raising=False)
    dev = D.Dev(ordinal=0, name="Fake GPU", arch=75, sm_count=40, total_memory=int(gib * D.GIB))
    monkeypatch.setattr(D, "snapshot", lambda refresh=False: D.Snapshot(devices=[dev]))
    fake_wp = types.ModuleType("warp")
    fake_wp.config, fake_wp.LOG_WARNING = types.SimpleNamespace(log_level=None), 30
    monkeypatch.setitem(sys.modules, "warp", fake_wp)
    for k in ("_wp", "_wp_error", "_device"):
        monkeypatch.setattr(gpu, k, None)                 # the module cache: detect afresh, restored after the test
    assert ra.detect_gpu() is present
    if not present:
        assert "the minimum is 4 GiB" in gpu._wp_error and gpu._device is None
    else:
        assert gpu._wp is fake_wp and gpu._device == "cuda:0"
    rows = [_arow("a", "c1", "2026-12-01", "cpu", 8, 10.0), _arow("b", "c1", "2026-12-01", "cpu", 2, 12.0),
            _arow("g", "c1", "2026-12-01", "gpu", 2, 2.0)]
    (tmp_path / "ledger.json").write_text(json.dumps(rows))
    assert ra.main([str(tmp_path / "ledger.json"), "--out", str(tmp_path / "adv.json")]) == 0
    adv = json.loads((tmp_path / "adv.json").read_text())
    assert adv["gpu_present"] is present
    assert adv["suggest"]["setting"] == (["gpu-inproc", "2", "3"] if present else ["cpu", "8", ""])
    assert adv["suggest"]["margin"] == (5.0 if present else 1.2)


@pytest.mark.parametrize("present", [True, False])
def test_advise_detects_the_gpu_when_not_told(ra, monkeypatch, present):
    """advise(rows, machine) with gpu_present left out asks detect_gpu: without a GPU the GPU runs are left out (CPU
    winner, CPU margin, no GPU setting), with one the GPU winner. An explicit gpu_present is used as given."""
    rows = [_arow("a", "c1", "2026-12-01", "cpu", 8, 10.0), _arow("b", "c1", "2026-12-01", "cpu", 2, 12.0),
            _arow("g", "c1", "2026-12-01", "gpu", 2, 2.0)]
    asked = []
    monkeypatch.setattr(ra, "detect_gpu", lambda: asked.append(1) or present)
    adv = ra.advise(rows, "16 logical CPUs")
    assert asked == [1] and adv["gpu_present"] is present
    if present:
        assert adv["suggest"] == {"setting": ["gpu-inproc", "2", "3"], "from_commit": "c1", "margin": 5.0}
    else:
        assert adv["suggest"] == {"setting": ["cpu", "8", ""], "from_commit": "c1", "margin": 1.2}
        assert adv["env"] == {"LITHOCAM_WORKERS": "8"}
    told = ra.advise(rows, "16 logical CPUs", gpu_present=not present)
    assert asked == [1] and told["gpu_present"] is (not present)


def test_mode_of_reads_force_cpu_as_the_gpu_module_does(ra, monkeypatch):
    """force_cpu "1", "true", "yes", "on" (any case, spaces) is the CPU path, as lithocam.gpu.forced_cpu reads
    LITHOCAM_FORCE_CPU; anything else leaves the GPU clear switch to decide."""
    from lithocam import gpu
    for v in ("1", "true", "True", " TRUE ", "yes", "on"):
        assert ra.mode_of({"force_cpu": v, "gpu_clear": "1", "service": "0"}) == "cpu", v
    for v in ("0", "false", "", None, "off", "no"):
        assert ra.mode_of({"force_cpu": v, "gpu_clear": "1", "service": "0"}) == "gpu-inproc", v
        assert ra.mode_of({"force_cpu": v, "gpu_clear": "1", "service": "1"}) == "gpu-service", v
        assert ra.mode_of({"force_cpu": v, "gpu_clear": "0"}) == "cpu", v
    for v in ("1", "true", " TRUE ", "yes", "on", "0", "false", "", "off"):
        monkeypatch.setenv(gpu.ENV_FORCE_CPU, v)
        assert (ra.mode_of({"force_cpu": v, "gpu_clear": "1"}) == "cpu") is gpu.forced_cpu(), v


def test_advisor_and_audit_are_advisory_only(ra, tmp_path, monkeypatch):
    """The advisor and the audit never apply anything: the process environment is the same after advise, main and
    bench_planner.run_settings (the advice is recorded beside the settings used, never set), and no planner module
    reads the advice or imports the tools."""
    import os
    import re
    rows = [_arow("a", "c1", "2026-12-01", "cpu", 13, 10.0), _arow("b", "c1", "2026-12-01", "cpu", 2, 12.0)]
    (tmp_path / "ledger.json").write_text(json.dumps(rows))
    monkeypatch.setattr(ra, "detect_gpu", lambda: False)
    env0 = dict(os.environ)
    adv = ra.advise(rows, "16 logical CPUs")
    assert adv["env"]["LITHOCAM_WORKERS"] == "13" != os.environ.get("LITHOCAM_WORKERS")   # an applied advice shows
    ra.main([str(tmp_path / "ledger.json"), "--out", str(tmp_path / "adv.json")])
    assert dict(os.environ) == env0
    monkeypatch.setenv("LITHOCAM_RUN_ADVICE", str(tmp_path / "adv.json"))
    env1 = dict(os.environ)
    rs = _load("bench_planner").run_settings({"LITHOCAM_WORKERS": "2"})
    assert rs["applied"] == {"LITHOCAM_WORKERS": "2"} and rs["differs_from_advice"] == ["LITHOCAM_WORKERS"]
    assert dict(os.environ) == env1
    src = Path(__file__).resolve().parents[1] / "src" / "lithocam"
    for p in src.rglob("*.py"):
        t = p.read_text(encoding="utf-8")
        assert not re.search(r"LITHOCAM_RUN_ADVICE|(?:import|from)\s+[\w.]*(?:run_advisor|bandit_audit|perf_ledger)"
                             r"|[\"'](?:run_advisor|bandit_audit|perf_ledger)", t), p.name


def test_bench_records_the_advice_frozen_with_the_run(tmp_path, monkeypatch):
    bp = _load("bench_planner")
    adv = {"key": "k1", "suggest": {"setting": ["cpu", "2", ""]}, "env": {"LITHOCAM_WORKERS": "2"}}
    (tmp_path / "a.json").write_text(json.dumps(adv))
    monkeypatch.setenv("LITHOCAM_RUN_ADVICE", str(tmp_path / "a.json"))
    rs = bp.run_settings({"LITHOCAM_WORKERS": "4", "LITHOCAM_CORE": "x"})
    assert rs["applied"] == {"LITHOCAM_WORKERS": "4"} and rs["advice"]["key"] == "k1"
    assert rs["differs_from_advice"] == ["LITHOCAM_WORKERS"]


def test_plans_do_not_depend_on_the_advised_cpu_settings(ra, monkeypatch, tmp_path):
    """Every CPU setting the advisor can name (workers 1, 2, 4; GPU off here: the GPU clear keeps the verdicts,
    tests/test_gpu_*.py under tools/gpu_guard.py) gives the same plan of the KR120 relief, bit for bit, collisions
    on (the cell backend). Workers 1 run without advice; workers 2 and 4 with LITHOCAM_RUN_ADVICE pointing at an
    advice that names other settings: the advice is never read by the planner."""
    np = pytest.importorskip("numpy")  # noqa: F841
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import planner, program, sidestate
    from lithocam.worker import pool as wpool
    from test_speed3b import NAMES, _relief_session, _summary
    adv = ra.advise([_arow("a", "c1", "2026-12-01", "cpu", 8, 10.0), _arow("b", "c1", "2026-12-01", "cpu", 2, 12.0)],
                    "16 logical CPUs", gpu_present=False)
    assert adv["env"] == {"LITHOCAM_WORKERS": "8"}
    (tmp_path / "advice.json").write_text(json.dumps(adv))
    s = _relief_session(("face", "rough_plane"))
    pr, tools = s._prog(s.station.programs[0].name), s._tool_map()
    out = {}
    for w in (1, 2, 4):
        env = ra.env_of(("cpu", str(w), ""))
        for k in ra.KEYS:
            monkeypatch.delenv(k, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        if w == 1:
            monkeypatch.delenv("LITHOCAM_RUN_ADVICE", raising=False)
        else:
            monkeypatch.setenv("LITHOCAM_RUN_ADVICE", str(tmp_path / "advice.json"))
        sidestate.reset()
        be = planner.make_backend(s.station, program.CELLS)
        assert be.checks_collision
        ex = program.expand(s.station, s.robot, pr, tools, s.part, None, backend=be)
        out[w] = _summary(ex, s.station)
    wpool.shutdown_pool()
    for w in (2, 4):
        for k, name in enumerate(NAMES):
            assert out[w][k] == out[1][k], "{} differ with {} workers".format(name, w)
