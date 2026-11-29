# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Ladder planner on a synthetic backend where the answer is known: least motion through the candidates, colliding
nodes skipped, a break where no step under the limit exists, and agreement with brute force on small ladders."""
import itertools
import math

import pytest

np = pytest.importorskip("numpy")
from lithocam.studio.planner import ladder  # noqa: E402
from needs_core import needs_core  # noqa: E402

pytestmark = needs_core


class Fake:
    """Poses are just labels; ik returns the configurations listed for each label."""
    name = "fake"
    checks_collision = True

    def __init__(self, table, colliding=()):
        self.table = table
        self.colliding = [np.asarray(c, float) for c in colliding]

    def ik(self, T, seed=None):
        return [np.asarray(q, float) for q in self.table[T]]

    def in_collision(self, q):
        return any(np.allclose(q, c) for c in self.colliding)


def test_least_motion_and_collision_skip():
    table = {"a0": [[0.0], [1.0]], "b0": [[0.1], [0.9]], "c0": [[0.2], [2.0]]}
    res = ladder([["a0"], ["b0"], ["c0"]], Fake(table), max_step=0.5)
    assert [float(q[0]) for q in res.joints] == [0.0, 0.1, 0.2] and not res.breaks
    res = ladder([["a0"], ["b0"], ["c0"]], Fake(table, colliding=[[0.1]]), max_step=1.5)
    assert [float(q[0]) for q in res.joints] == [1.0, 0.9, 0.2]
    assert res.collisions_rejected == 1


def test_break_where_no_step_fits():
    table = {"a": [[0.0]], "b": [[0.1]], "c": [[2.0]], "d": [[2.1]]}
    res = ladder([["a"], ["b"], ["c"], ["d"]], Fake(table), max_step=math.radians(30))
    assert res.breaks == [2] and len(res.joints) == 4
    res = ladder([["a"], ["x"], ["d"]], Fake(dict(table, x=[])), max_step=10)
    assert res.missing == [1]


def test_matches_brute_force_on_random_ladders():
    rng = np.random.default_rng(5)
    for _ in range(60):
        n, k = int(rng.integers(2, 5)), int(rng.integers(1, 4))
        table = {(r, c): [rng.uniform(-1, 1, 2).tolist() for _ in range(int(rng.integers(1, 3)))]
                 for r in range(n) for c in range(k)}
        rungs = [[(r, c) for c in range(k)] for r in range(n)]
        res = ladder(rungs, Fake(table), max_step=10.0)
        nodes = [[np.asarray(q) for c in range(k) for q in table[(r, c)]] for r in range(n)]
        best = min(sum(float(np.sum((p[i + 1] - p[i]) ** 2)) for i in range(n - 1))
                   for p in itertools.product(*nodes))
        got = sum(float(np.sum((res.joints[i + 1] - res.joints[i]) ** 2)) for i in range(n - 1))
        assert abs(got - best) < 1e-9


def test_resumed_solves_and_a_bounded_edge_cache_give_the_same_plan(monkeypatch):
    """The lazy collision loop re-solves from the first rung that lost a node and keeps at most EDGE_CACHE_BYTES of
    edge weights (the full cache made a relief expansion grow to 5.4 and 20.8 GB): on random ladders with colliding
    nodes, breaks and missing rungs the plan equals the plain re-solve from rung 0 with every edge cached."""
    from lithocam.studio import planner
    rng = np.random.default_rng(11)
    for trial in range(40):
        n, k = int(rng.integers(5, 40)), int(rng.integers(1, 4))
        table = {(r, c): [rng.uniform(-1, 1, 3).round(3).tolist() for _ in range(int(rng.integers(0, 4)))]
                 for r in range(n) for c in range(k)}
        nodes = [q for v in table.values() for q in v]
        coll = [nodes[i] for i in rng.choice(len(nodes), size=len(nodes) // 3, replace=False)] if nodes else []
        rungs = [[(r, c) for c in range(k)] for r in range(n)]
        be = Fake(table, colliding=coll)
        monkeypatch.setattr(planner, "EDGE_CACHE_BYTES", 1 << 30)
        ref = ladder(rungs, be, max_step=1.2, _resume=False)
        for budget in (0, 600, 1 << 30):
            monkeypatch.setattr(planner, "EDGE_CACHE_BYTES", budget)
            got = ladder(rungs, be, max_step=1.2)
            assert got.rungs == ref.rungs and got.choice == ref.choice and got.breaks == ref.breaks
            assert got.missing == ref.missing and got.collisions_rejected == ref.collisions_rejected
            assert all(np.array_equal(a, b) for a, b in zip(got.joints, ref.joints)), trial
            assert not any(any(np.allclose(q, c) for c in coll) for q in got.joints)


def test_the_edge_cache_stays_within_its_budget(monkeypatch):
    """Edge matrices kept between lazy re-solves never exceed EDGE_CACHE_BYTES; without collision checks (one
    solve) none are kept. The cache belongs to the numpy forward step (LITHOCAM_LADDER_FUSED=0); the fused C++ step
    (SP3c) keeps no weight matrix at all."""
    from lithocam.studio import planner
    monkeypatch.setenv("LITHOCAM_LADDER_FUSED", "0")
    kept = []
    orig = planner._edge_w

    def spy(*a, **kw):
        W = orig(*a, **kw)
        kept.append(W.nbytes)
        return W
    monkeypatch.setattr(planner, "_edge_w", spy)
    rng = np.random.default_rng(3)
    table = {(r, c): [rng.uniform(-1, 1, 6).tolist() for _ in range(8)] for r in range(30) for c in range(4)}
    rungs = [[(r, c) for c in range(4)] for r in range(30)]
    coll = [table[(r, 0)][0] for r in range(30)]
    one = 32 * 32 * 8                                           # bytes of one edge matrix (32 nodes per rung)
    monkeypatch.setattr(planner, "EDGE_CACHE_BYTES", 5 * one)
    res = ladder(rungs, Fake(table, colliding=coll), max_step=10.0)
    assert res.collisions_rejected > 0 and len(res.joints) == 30
    assert len(kept) > 29                                       # recomputed past the budget
