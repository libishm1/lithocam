# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Tier 3 stop rule (2026-11-17, statue_links item 2): a count of edge checks (tier3_budget "extends") gives the same
search whatever the machine load; the old wall-clock deadline (tier3_budget "deadline") stays as a switch."""
import time

import numpy as np

from lithocam import linkplan


def _edge(slow=0.0, log=None):
    """A 2-D world with a wall at x in [0.4, 0.6] except a gap at y > 0.9: an edge is free when its samples are."""
    def edge(x, y):
        if slow:
            time.sleep(slow)
        if log is not None:
            log.append((tuple(x), tuple(y)))
        for t in np.linspace(0, 1, 11):
            p = np.asarray(x) + (np.asarray(y) - np.asarray(x)) * t
            if 0.4 <= p[0] <= 0.6 and p[1] < 0.9:
                return False
        return True
    return edge


def _run(max_ext, slow=0.0, deadline=None):
    rng = np.random.default_rng(0)
    st = {"extends": 0}
    log = []
    path = linkplan._rrt_connect(None, np.array([0.1, 0.1]), np.array([0.9, 0.1]), np.zeros(2), np.ones(2), rng, 0.05,
                                 deadline, 100000, _edge(slow, log), max_ext, st)
    return path, st, log


def test_the_extends_budget_is_deterministic_under_load():
    fast, sf, lf = _run(40)
    slow, ss, ls = _run(40, slow=0.002)
    assert sf == ss and lf == ls                              # the same checks in the same order, slow or fast
    assert (fast is None) == (slow is None)
    assert sf["stop"] == "extends" and 40 <= sf["extends"] <= 40 + 40   # a connect step may finish its run
    found, st, _ = _run(100000)
    assert found is not None and st["stop"] == "found"
    again, st2, _ = _run(st["extends"])                      # a budget at least as large finds the same path
    assert again is not None and len(again) == len(found) and all(np.allclose(a, b) for a, b in zip(again, found))


def test_the_deadline_switch_still_stops_on_time():
    t = time.perf_counter()
    path, st, _ = _run(None, slow=0.001, deadline=time.perf_counter() + 0.05)
    assert st["stop"] in ("deadline", "found") and time.perf_counter() - t < 2.0
    opt = linkplan.LinkOptions()
    assert opt.tier3_budget == "extends" and opt.rrt_max_extends == 2000 and opt.rrt_max_extends_swept == 800
    from lithocam.studio import program
    st = program.Station(robot="ur10e")
    assert program._Links(st, None, None, None, [], [], [], "e1").options().tier3_budget == "extends"
    st.link_planning = {"tier3_budget": "deadline", "budget_s": 15.0}          # the old rule, as a switch
    o = program._Links(st, None, None, None, [], [], [], "e1").options()
    assert o.tier3_budget == "deadline" and o.budget_s == 15.0
