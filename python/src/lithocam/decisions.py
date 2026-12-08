# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Decision counters (bandit audit phase A, plans/PLAN_BANDIT_AUDIT_2026-12-05.md): at every place the planner tries
alternatives in turn (link tiers, end postures, reach tricks, posture candidates, step re-plans) the tries are
recorded: which arms, in which order, the seconds of each, which one won. Measurements only: nothing here is read
by the planner, so a plan is the same with the counters on or off (LITHOCAM_DECISIONS=0 turns them off).

Per decision point p (flat numeric counters, summed over processes by tools/bench_planner.py):
  p.calls   decisions made;  p.tried  arms tried;  p.won  arms that won;  p.failed  arms that lost
  p.none    decisions no arm won;  p.ms  milliseconds of all tries = p.ms_won + p.ms_lost
  p.rank<r> the winner was the r-th arm tried (r = 1..9, 9 = 9 or later)
  p.arm.<a>.tried / .won / .ms  per arm label
Invariants: tried == won + failed; calls == won + none for first-success points ("first"); a best-of point
("best": every candidate is evaluated and the best kept) has won == calls - none too (one winner per call).
LOG keeps the decisions themselves (bounded): [point, kind, context, [[arm, ms, ok, prunable], ...], winner or -1],
for tools/bandit_audit.py (wasted time, oracle gain, winner stability, the replay of UCB1 and Thompson sampling).
CONTEXT["step"] is the step being planned (set by studio.program), the context of a decision."""
from __future__ import annotations

import os
import time
from collections import Counter
from typing import List, Optional, Sequence

COUNTS: Counter = Counter()
LOG: List[list] = []
LOG_MAX = 60000
CONTEXT = {"step": ""}
ON = os.environ.get("LITHOCAM_DECISIONS", "1") not in ("0", "off", "false")
_pc = time.perf_counter


def _arm(a) -> str:
    return str(a).replace(" ", "_")[:40]


def record(point: str, tries: Sequence[Sequence], winner: Optional[int], kind: str = "first",
           prunable: Optional[Sequence[bool]] = None, context: Optional[str] = None) -> None:
    """One decision. tries: [(arm, seconds), ...] in the order tried; winner: index of the arm that won (None: none
    won). prunable (best-of points): per try, True when the winner's result known first would have skipped it.
    Never raises (a counter must not stop a plan)."""
    if not ON:
        return
    try:
        n = len(tries)
        p = point
        COUNTS[p + ".calls"] += 1
        COUNTS[p + ".tried"] += n
        rows = []
        for i, t in enumerate(tries):
            arm, sec = _arm(t[0]), float(t[1])
            ms = sec * 1000.0
            ok = winner is not None and i == winner
            COUNTS[p + ".ms"] += ms
            COUNTS[p + (".ms_won" if ok else ".ms_lost")] += ms
            COUNTS[p + (".won" if ok else ".failed")] += 1
            COUNTS["{}.arm.{}.tried".format(p, arm)] += 1
            COUNTS["{}.arm.{}.ms".format(p, arm)] += ms
            if ok:
                COUNTS["{}.arm.{}.won".format(p, arm)] += 1
            pr = bool(prunable[i]) if prunable is not None and i < len(prunable) else False
            rows.append([arm, round(ms, 3), int(ok), int(pr)])
        if winner is None or not (0 <= winner < n):
            COUNTS[p + ".none"] += 1
            w = -1
        else:
            w = int(winner)
            COUNTS["{}.rank{}".format(p, min(w + 1, 9))] += 1
        if len(LOG) < LOG_MAX:
            LOG.append([p, kind, CONTEXT.get("step", "") if context is None else str(context), rows, w])
        else:
            COUNTS["log_dropped"] += 1
    except Exception:  # noqa: BLE001 - measurements only
        COUNTS["record_errors"] += 1


class Trial:
    """A first-success loop measured in place: next(arm) before each try (it closes the try before it as lost),
    finish(won) after the loop (the open try won when won is True). Costs one clock read per try."""
    __slots__ = ("point", "tries", "t", "kind", "context")

    def __init__(self, point: str, kind: str = "first", context: Optional[str] = None):
        self.point, self.tries, self.t, self.kind, self.context = point, [], None, kind, context

    def next(self, arm) -> None:
        if not ON:
            return
        now = _pc()
        if self.t is not None:
            self.tries[-1][1] = now - self.t
        self.tries.append([arm, 0.0])
        self.t = now

    def finish(self, won: bool) -> None:
        if not ON or not self.tries:
            return
        if self.t is not None:
            self.tries[-1][1] = _pc() - self.t
            self.t = None
        record(self.point, self.tries, len(self.tries) - 1 if won else None, self.kind, context=self.context)
        self.tries = []


def snapshot() -> dict:
    """The counters and the log (a copy), for the stage files and a run record."""
    return {"counts": dict(COUNTS), "log": list(LOG)}


def reset() -> None:
    """Counters, log and the step context (a plan before leaves its last step there) back to the start."""
    COUNTS.clear()
    del LOG[:]
    CONTEXT["step"] = ""
