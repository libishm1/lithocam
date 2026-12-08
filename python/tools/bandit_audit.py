# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Bandit audit (plans/PLAN_BANDIT_AUDIT_2026-12-05.md, phases B and C): per decision point of the planner, from
the decision counters of benchmark runs (bench.json: counters.decisions and decision_log, lithocam.decisions):
  wasted   the seconds spent on alternatives that lost;
  oracle   the seconds saved had the winner been tried first (first-success points: every loser before it; best-of
           points: the tries the winner's result would have skipped, the "prunable" ones);
  stable   how well past winners predict the next one (the modal winner of the runs before, per context);
  replay   UCB1 and Thompson sampling (own code, no dependency), state frozen per run (learned from the runs
           before only, as the plan rule asks), replayed over the recorded calls: the fraction of the oracle gain
           they recover;
  gate     build a learner only when, over >= 3 runs, the oracle gain is >= 10 % of the plan time (process
           seconds) and a learner recovers >= half of it. Points in NO_LEARNER (no bound realises their oracle
           gain) get no replay and no gate, with the reason.
Replaying a logged call in its own (fixed) order costs what it cost: replay_cost(c, c.arms) == c.total.
Past results without counters still tell the link tier that won each link (lcr messages "link replanned, tier N"):
--lcr adds their winner distribution and stability and an estimate of the seconds spent on losing tiers from the
phase timers (t1, t2, t3, tc), assuming every try of a tier costs that tier's mean.

python tools/bandit_audit.py OUT.md BENCH.json [BENCH.json ...] [--lcr RESULT.lcr.npz ...] [--seed 1]

Reads only. A learner here never decides anything in a plan: this is the evidence for the gate."""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Optional, Sequence

GATE_RUNS = 3
GATE_ORACLE = 0.10
GATE_RECOVER = 0.5
# Points kept out of the learner replay, with the reason. Their wasted seconds and oracle gain are still reported.
NO_LEARNER = {
    "step.cable_wrist": "a skip decision, no bound: the free plan's result does not show whether the wrist-fixed "
                        "plan leaves fewer samples out, so a learner that keeps the free plan first skips that plan "
                        "blind, and the replay prices seconds, not the cut samples lost when it would have won",
}


# ------------------------------------------------------------------------------------------------- input
class Call:
    """One recorded decision: arms in the order tried with their milliseconds, which one won (-1: none), whether
    each loser was prunable (best-of points), the context, the run."""
    __slots__ = ("point", "kind", "ctx", "arms", "ms", "prunable", "winner", "run")

    def __init__(self, point, kind, ctx, rows, winner, run):
        self.point, self.kind, self.ctx, self.run = point, kind, ctx, run
        # a label repeated in one call is another arm each time ("#2", "#3"): the replay keys on labels and would
        # otherwise keep one try of the repeats (a 67 % recovery with no reordering, test audit B9). The suffix
        # counts up until the label is free, so a label that already ends in "#2" does not collide
        used = set()
        self.arms = []
        for r in rows:
            a = lab = str(r[0])
            k = 1
            while lab in used:
                k += 1
                lab = "{}#{}".format(a, k)
            used.add(lab)
            self.arms.append(lab)
        self.ms = [float(r[1]) for r in rows]
        self.prunable = [bool(r[3]) if len(r) > 3 else False for r in rows]
        self.winner = int(winner)

    @property
    def total(self) -> float:
        return sum(self.ms)

    def oracle_saving(self) -> float:
        if self.winner < 0:
            return 0.0                    # nothing won: every arm had to be tried to refuse
        if self.kind == "best":
            return sum(m for i, m in enumerate(self.ms) if i != self.winner and self.prunable[i])
        return sum(self.ms[:self.winner])

    def wasted(self) -> float:
        return sum(m for i, m in enumerate(self.ms) if i != self.winner)


def load_run(path) -> dict:
    """{"name", "date", "calls": [Call], "counts": {}, "plan_s", "wrapped_s"} of one bench.json."""
    p = Path(path)
    d = json.loads(p.read_text())
    name = p.parent.name
    rows = (d.get("rows") or {}).get("programs") or []
    wrapped = sum(float(r.get("total_wrapped_s") or 0) for r in (d.get("ranked") or {}).values())
    calls = []
    for e in d.get("decision_log") or []:
        e = list(e)
        if e and not isinstance(e[0], str):
            e = e[1:]                      # the process id bench_planner puts first
        point, kind, ctx, rws, w = e[:5]
        calls.append(Call(point, kind, ctx, rws, w, name))
    return {"name": name, "date": (d.get("environment") or {}).get("time", ""), "calls": calls,
            "counts": (d.get("counters") or {}).get("decisions") or {},
            "plan_s": sum(float(r.get("seconds") or 0) for r in rows), "wrapped_s": wrapped,
            "phases": {ph["phase"]: float(ph["seconds"]) for rk in (d.get("ranked") or {}).values()
                       for ph in rk.get("phases") or []}}


LINK_RE = re.compile(r"^(step \d+)[^\n]*?link replanned, tier (\d+)")


def lcr_link_winners(path) -> List[tuple]:
    """[(context, tier)] of every planned link in a result file (its messages)."""
    import numpy as np
    z = np.load(str(path))
    h = json.loads(bytes(z["header"]).decode("utf-8", "replace"))
    out = []
    for m in h.get("messages") or []:
        mm = LINK_RE.match(str(m))
        if mm:
            out.append((mm.group(1), int(mm.group(2))))
    return out


# ------------------------------------------------------------------------------------------------- phase B
def audit_point(calls: List[Call]) -> dict:
    tot = sum(c.total for c in calls)
    won = [c for c in calls if c.winner >= 0]
    ranks = Counter(c.winner + 1 for c in won)
    arms = Counter(c.arms[c.winner] for c in won)
    return {"calls": len(calls), "tries": sum(len(c.arms) for c in calls), "won": len(won),
            "ms": tot, "wasted_ms": sum(c.wasted() for c in calls), "oracle_ms": sum(c.oracle_saving() for c in calls),
            "first_rank_share": (ranks.get(1, 0) / len(won)) if won else None,
            "top_winner": arms.most_common(1)[0] if arms else None, "kind": calls[0].kind if calls else ""}


def stability(calls_by_run: List[List[Call]]) -> Optional[float]:
    """The fraction of won calls of run k (k >= 2) whose winner equals the modal winner of the runs before in the
    same context (or, with no such context, of the point overall). None with fewer than two runs."""
    hit = n = 0
    for k in range(1, len(calls_by_run)):
        past = [c for r in calls_by_run[:k] for c in r if c.winner >= 0]
        if not past:
            continue
        by_ctx = defaultdict(Counter)
        allc = Counter()
        for c in past:
            by_ctx[c.ctx][c.arms[c.winner]] += 1
            allc[c.arms[c.winner]] += 1
        for c in calls_by_run[k]:
            if c.winner < 0:
                continue
            ref = by_ctx.get(c.ctx) or allc
            n += 1
            hit += ref.most_common(1)[0][0] == c.arms[c.winner]
    return hit / n if n else None


def winner_stability_labels(runs_winners: List[List[tuple]]) -> dict:
    """Past results (context, arm) per run: modal-winner share per run and the cross-run prediction rate."""
    shares = []
    for w in runs_winners:
        cnt = Counter(a for _, a in w)
        shares.append(cnt.most_common(1)[0][1] / len(w) if w else None)
    calls = [[Call("link.tier", "first", ctx, [[a, 0, 1, 0]], 0, str(i)) for ctx, a in w]
             for i, w in enumerate(runs_winners)]
    return {"modal_share": shares, "predict": stability(calls)}


# ------------------------------------------------------------------------------------------------- phase C
class _Arms:
    """Per-arm statistics a learner uses: tries, wins, mean cost, mean rank in the fixed order."""

    def __init__(self):
        self.n = Counter()
        self.w = Counter()
        self.cost = defaultdict(float)
        self.rank = defaultdict(float)
        self.N = 0

    def update(self, c: Call):
        self.N += 1
        for i, a in enumerate(c.arms):
            self.n[a] += 1
            self.w[a] += int(i == c.winner)
            self.cost[a] += c.ms[i]
            self.rank[a] += i

    def mean_cost(self, a, default):
        return self.cost[a] / self.n[a] if self.n[a] else default

    def mean_rank(self, a):
        return self.rank[a] / self.n[a] if self.n[a] else 1e9


def _order(stats: _Arms, arms: Sequence[str], how: str, rng: random.Random, fixed: Sequence[str]) -> List[str]:
    """The order a learner gives the arms of a call: by (success estimate / mean cost), ties in the fixed order.
    With no statistics at all: the fixed order (the first run of a replay)."""
    if stats.N == 0:
        return list(fixed)
    allc = [stats.mean_cost(a, 1.0) for a in arms if stats.n[a]]
    dflt = sum(allc) / len(allc) if allc else 1.0
    idx = {}
    for a in arms:
        n, w = stats.n[a], stats.w[a]
        if how == "ucb1":
            p = (w / n + math.sqrt(2.0 * math.log(max(stats.N, 1)) / n)) if n else 1e9
        else:                                                        # Thompson sampling, Beta(1 + w, 1 + n - w)
            p = rng.betavariate(1 + w, 1 + n - w)
        idx[a] = p / max(stats.mean_cost(a, dflt), 1e-6)
    pos = {a: i for i, a in enumerate(fixed)}
    return sorted(arms, key=lambda a: (-idx[a], pos.get(a, 1e9)))


def replay_cost(c: Call, order: Sequence[str], mean_cost) -> float:
    """The milliseconds of a call had its arms been tried in `order`. First-success: every arm before the winner
    (an arm this call never tried counts as failing at its mean cost: pessimistic for the learner), then the
    winner. Best-of: the tries placed before the winner in full, the winner, after it only those not prunable.
    A call nothing won costs what it cost (every arm must be tried)."""
    if c.winner < 0:
        return c.total
    obs = {a: (c.ms[i], c.prunable[i]) for i, a in enumerate(c.arms)}
    win = c.arms[c.winner]
    cost, seen = 0.0, False
    for a in order:
        if a == win:
            cost += obs[a][0]
            seen = True
            if c.kind != "best":
                break
            continue
        if a in obs:
            ms, pr = obs[a]
            cost += ms if (not seen or not pr) else 0.0
        elif not seen and c.kind != "best":
            cost += mean_cost(a)
    if not seen:                                          # the winner not in the learner's list: it is tried last
        cost += obs[win][0]
    return cost


def replay(calls_by_run: List[List[Call]], how: str, seed: int = 1) -> dict:
    """Frozen-per-run replay of one decision point: the learner's statistics are those of the runs before; within
    a run they do not change. Returns base, oracle and learner milliseconds over the runs after the first and the
    recovered fraction of the oracle gain."""
    for c in (c for run in calls_by_run for c in run):
        if c.point in NO_LEARNER:
            raise ValueError("no learner: " + NO_LEARNER[c.point])
    rng = random.Random(seed)
    stats = _Arms()
    base = orc = got = 0.0
    for k, run in enumerate(calls_by_run):
        if k > 0:
            fixed_all = sorted(stats.n, key=lambda a: stats.mean_rank(a))
            for c in run:
                arms = list(dict.fromkeys(list(c.arms) + [a for a in fixed_all if a not in c.arms]))
                if c.kind == "best":
                    arms = list(c.arms)                    # best-of: only the candidates of this call exist
                fixed = [a for a in fixed_all if a in arms] + [a for a in arms if a not in fixed_all]
                order = _order(stats, arms, how, rng, fixed)
                base += c.total
                orc += c.total - c.oracle_saving()
                got += replay_cost(c, order, lambda a: stats.mean_cost(a, 0.0))
        for c in run:                                      # the state is updated after the run: frozen per run
            stats.update(c)
    gain = base - orc
    return {"base_ms": base, "oracle_ms": orc, "learner_ms": got,
            "recovered": ((base - got) / gain) if gain > 1e-9 else None}


def gate(points: dict) -> str:
    if points["runs"] < GATE_RUNS:
        return "no verdict: {} run(s) with counters (needs {})".format(points["runs"], GATE_RUNS)
    if points["oracle_share"] < GATE_ORACLE:
        return "keep the fixed order: oracle gain {:.1%} < {:.0%} of plan time".format(points["oracle_share"],
                                                                                         GATE_ORACLE)
    best = max([r for r in (points["ucb1"], points["thompson"]) if r is not None] or [0.0])
    if best < GATE_RECOVER:
        return "keep the fixed order: learners recover {:.0%} < {:.0%}".format(best, GATE_RECOVER)
    return "candidate: write its own plan (owner yes needed)"


# ------------------------------------------------------------------------------------------------- report
def audit(runs: List[dict], seed: int = 1) -> dict:
    runs = sorted(runs, key=lambda r: r["date"])
    pts = sorted({c.point for r in runs for c in r["calls"]})
    proc_s = sum(r["wrapped_s"] for r in runs if r["calls"]) or 1.0     # runs with counters only: the others
    #                                                                       have no oracle gain to share the time
    out = {}
    for p in pts:
        by_run = [[c for c in r["calls"] if c.point == p] for r in runs]
        by_run = [b for b in by_run if b]
        allc = [c for b in by_run for c in b]
        a = audit_point(allc)
        a["runs"] = len(by_run)
        a["oracle_share"] = a["oracle_ms"] / 1000.0 / proc_s
        a["stable"] = stability(by_run)
        if p in NO_LEARNER:
            a["ucb1"] = a["thompson"] = None
            a["gate"] = "no learner: " + NO_LEARNER[p]
        else:
            a["ucb1"] = replay(by_run, "ucb1", seed)["recovered"]
            a["thompson"] = replay(by_run, "thompson", seed)["recovered"]
            a["gate"] = gate(a)
        out[p] = a
    return out


def link_tier_past(runs_lcr: List[dict]) -> List[dict]:
    """Past results: per run, the winners per tier, tries implied by the fixed order, and the estimated seconds on
    losing tiers from the phase timers (process seconds)."""
    rows = []
    for r in runs_lcr:
        w = Counter(t for _, t in r["winners"])
        order = r.get("order") or [1, 2, 6, 3, 5]        # the station tiers (1, 2, 3) + reuse and retreat; clearance off
        left = len(r["winners"])
        est = 0.0
        tries = {}
        for t in order:
            tries[t] = left
            left -= w.get(t, 0)
        ph = r.get("phases") or {}
        for t, pre in ((1, "t1"), (2, "t2"), (3, "t3"), (4, "tc")):
            sec = sum(v for k, v in ph.items() if k == pre or k.startswith(pre + "."))
            if tries.get(t):
                est += sec * (tries[t] - w.get(t, 0)) / tries[t]
        rows.append({"run": r["name"], "links": len(r["winners"]), "won_by_tier": dict(sorted(w.items())),
                     "tries_by_tier": tries, "lost_s_est": round(est, 1),
                     "wrapped_s": r.get("wrapped_s"), "plan_s": r.get("plan_s")})
    return rows


def write_report(path, res: dict, past: List[dict], past_stab: Optional[dict], runs: List[dict]) -> str:
    L = ["# Bandit audit", "",
         "Runs with decision counters: {}. Gate: >= {} runs, oracle gain >= {:.0%} of plan time (process seconds), "
         "a learner (UCB1 or Thompson, state frozen per run) recovers >= {:.0%}.".format(
             sum(1 for r in runs if r["calls"]), GATE_RUNS, GATE_ORACLE, GATE_RECOVER), ""]
    if res:
        L += ["| point | kind | runs | calls | tries | s | wasted s | oracle s | oracle % | winner 1st | top winner "
              "| stable | UCB1 | Thompson | gate |", "|" + "---|" * 15]
        for p, a in res.items():
            f = lambda v: "-" if v is None else "{:.0%}".format(v)  # noqa: E731
            L.append("| {} | {} | {} | {} | {} | {:.1f} | {:.1f} | {:.1f} | {:.2%} | {} | {} | {} | {} | {} | {} |".format(
                p, a["kind"], a["runs"], a["calls"], a["tries"], a["ms"] / 1000, a["wasted_ms"] / 1000,
                a["oracle_ms"] / 1000, a["oracle_share"], f(a["first_rank_share"]),
                "{} ({})".format(*a["top_winner"]) if a["top_winner"] else "-", f(a["stable"]), f(a["ucb1"]),
                f(a["thompson"]), a["gate"]))
    else:
        L.append("No run has decision counters yet (phase A lands with this audit; the first statue benchmark after "
                 "it gives the first row).")
    if past:
        L += ["", "## Past results: link tier winners (no per-try times; lost seconds estimated from phase timers)", "",
              "| run | links | won by tier | tries by tier (fixed order 1,2,6,3,5) | lost s est | wrapped s |",
              "|---|---|---|---|---|---|"]
        for r in past:
            L.append("| {} | {} | {} | {} | {} | {} |".format(r["run"], r["links"], r["won_by_tier"],
                                                          r["tries_by_tier"], r["lost_s_est"], r["wrapped_s"]))
        if past_stab:
            L.append("")
            L.append("Modal-winner share per run: {}; cross-run prediction (modal winner of the runs before, same "
                     "step): {}.".format(", ".join("-" if s is None else "{:.0%}".format(s)
                                                  for s in past_stab["modal_share"]),
                                         "-" if past_stab["predict"] is None else "{:.0%}".format(past_stab["predict"])))
    text = "\n".join(L) + "\n"
    if path:
        Path(path).write_text(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("bench", nargs="*")
    ap.add_argument("--lcr", nargs="*", default=[], help="result files (.lcr.npz) of past runs: link tier winners")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    runs = [load_run(b) for b in a.bench]
    res = audit(runs, a.seed)
    past, past_stab = [], None
    if a.lcr:
        lr = []
        for f in a.lcr:
            fp = Path(f)
            bj = fp.parent / "bench.json"
            info = load_run(bj) if bj.exists() else {"name": fp.parent.name, "phases": {}, "date": ""}
            lr.append(dict(info, winners=lcr_link_winners(fp), name=fp.parent.name))
        lr.sort(key=lambda r: r.get("date", ""))
        past = link_tier_past(lr)
        past_stab = winner_stability_labels([r["winners"] for r in lr])
    print(write_report(a.out, res, past, past_stab, runs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
