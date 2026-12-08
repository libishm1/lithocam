# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Every cut a roughing plan drops reaches the closure's floor file with a typed cause (2026-12-03, per-tool floors P1).

Three drop paths kept their cause out of the record's "left" rows, so tools/rough_close.py floored their pixels as
"not posted (no cause recorded)": cut samples beyond the tool's reach (not planned), the O71 body and arm drops
(rough_end_check), and the joint-jump rule of rough_posted. statue_ops.rough_cut_report now lists them with their
cause; the closure's cause matching is unchanged. What is posted does not change."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("lithocam.studio.core")

from lithocam import statue as S  # noqa: E402
from lithocam.studio import causes, rough_closure as RC, statue_ops as SO  # noqa: E402
from lithocam.studio.core import lc  # noqa: E402

from test_rough_close import ROUGH, SETUPS, cell, rc  # noqa: E402,F401  (fixtures)

CUT = ("feed", "plunge")


@pytest.fixture()
def chain(cell):
    from lithocam.studio import cam
    tmp, st = cell
    tools = {t.id: t for t in lc.read_tool_library(st.tool_library).tools}
    tris = cam.load_stl(st.part_path)
    ch = SO._rough_chain(tris, tools["R8"], st.stock, SO.parse_setups(SETUPS), 10.0, 6.0, 1.0, 0.0, "", 60.0, 20.0,
                         20.0, 3.0, 180.0)
    return ch["results"][0]


def _plan(r, oks=None, qs=None, **kw):
    mv = list(r.moves)
    n = len(mv)
    return SimpleNamespace(rmoves=mv, qs=qs if qs is not None else [np.zeros(6)] * n,
                           oks=list(oks if oks is not None else [True] * n), spans=[], bad_spans=[], left_at=[],
                           done=False, **kw)


def _pick(r, count=40):
    """Cut samples in the middle of the setup's generated cuts: `count` consecutive ones."""
    k = [i for i, m in enumerate(r.moves) if m[0] in CUT]
    mid = len(k) // 2
    return k[mid:mid + count]


def _floor_causes(r, rep, tmp_path):
    """Run the closure's own steps on a record entry: the pixels taken out with their cause, the floor saved and
    read back as the loop writes it (cause_names, cause)."""
    cuts = {"posted": rep["posted"], "left": rep["left"], "drop": rep["drop"]}
    taken = RC.not_posted(r, cuts)
    by = {}
    for _, take, cause in taken:
        for c in cause[take]:
            by[str(c)] = by.get(str(c), 0) + 1
    fl, names, code = RC.raise_floor(r, taken, 10.0, None)
    f = tmp_path / "floor.npz"
    fl.save(f, cause=code, cause_names=np.array(names or [""], dtype=np.str_))
    z = np.load(f)
    got = {str(z["cause_names"][c]) for c in np.unique(z["cause"]) if c >= 0}
    return by, got


def test_cuts_beyond_the_reach_reach_the_floor_with_their_cause(chain, tmp_path):
    r = chain
    bad = _pick(r)
    oks = [i not in set(bad) for i in range(len(r.moves))]
    # the plan does not post them (statue_ops.reach_cut removes them from its moves; here they stay as samples not ok,
    # so the posted pieces do not bridge the gap); the reach record lists them
    pl = _plan(r, oks, beyond_reach={"samples": len(bad), "all": False,
                                     "rows": [[float(v) for v in np.asarray(r.moves[i][1], float)[:3]] +
                                              ["shank", -1.0] for i in bad]})
    rep = SO.rough_cut_report(pl)
    rows = [a for a in rep["left"] if a[3] == "beyond_tool_reach"]
    assert len(rows) == len({tuple(a[:3]) for a in rows}) and len(rows) > 0
    assert all(a[4] == SO.LEDGER_ROW for a in rows)
    by, got = _floor_causes(r, rep, tmp_path)
    assert by.get("beyond_tool_reach", 0) > 0 and RC.NO_CAUSE not in by
    assert "beyond_tool_reach" in got and RC.NO_CAUSE not in got
    # a step whose every cut is beyond the reach posts nothing, yet its rows are listed
    done = SimpleNamespace(rmoves=[], qs=[], oks=[], spans=[], bad_spans=[], left_at=[], done=True,
                           beyond_reach=pl.beyond_reach)
    rep2 = SO.rough_cut_report(done)
    assert rep2["posted"] == [] and [a[3] for a in rep2["left"]] == ["beyond_tool_reach"] * len(bad)


def test_the_o71_drops_reach_the_floor_with_their_body_cause(chain, tmp_path):
    r = chain
    bad = _pick(r, 60)
    oks = [i not in set(bad) for i in range(len(r.moves))]
    cs = ["tool_body_stone_shank", "tool_body_stone_holder", "tool_body_stone_spindle", "arm_stone"]
    assert all(c in causes.CAUSES for c in cs)
    rows = [[round(float(v), 6) for v in np.asarray(r.moves[i][1], float)[:3]] + [cs[j % 4], "b", 1.0, 2.0]
            for j, i in enumerate(bad)]
    rep = SO.rough_cut_report(_plan(r, oks, unreachable_at=rows))
    assert {a[3] for a in rep["left"]} == set(cs)
    by, got = _floor_causes(r, rep, tmp_path)
    assert RC.NO_CAUSE not in by and RC.NO_CAUSE not in got
    assert got <= set(cs) and len(got) >= 2
    # without the rows in the record the same drops are named "no cause recorded", as before
    plain = SO.rough_cut_report(_plan(r, oks))
    by0, _ = _floor_causes(r, plain, tmp_path)
    assert by0.get(RC.NO_CAUSE, 0) > 0


def test_the_joint_jump_rule_names_its_cause_and_posts_what_it_posted(chain, tmp_path):
    r = chain
    n = len(r.moves)
    a = _pick(r, 1)[0]
    # joint 1 swings 40 deg from sample to sample over a stretch of the moves: its cut samples are not posted
    qs = [np.zeros(6) for _ in range(n)]
    for j, i in enumerate(range(a, a + 80)):
        qs[i] = np.array([np.radians(40.0 * (j % 2)), 0, 0, 0, 0, 0])
    marks = SO.rough_jump_marks(r.moves, qs, [True] * n)
    assert len(marks) > 10 and all(r.moves[i][0] in CUT for i in marks)
    rep = SO.rough_cut_report(_plan(r, qs=qs))
    jj = [a for a in rep["left"] if a[3] == "joint_jump"]
    assert len(jj) == len(marks) and all(a[4] == SO.LEDGER_ROW for a in jj)
    by, got = _floor_causes(r, rep, tmp_path)
    assert by.get("joint_jump", 0) > 0 and "joint_jump" in got
    assert causes.CAUSES[14] == "joint_jump" and causes.TEXT["joint_jump"]


def _posted_before(moves, qs, oks, jump_deg=SO.ROUGH_CUT_JUMP_DEG):
    """rough_posted as it was before rough_jump_marks (planner10 787ab5b), kept here as the reference."""
    import math
    n = len(moves)
    lim = math.radians(jump_deg)
    P = [np.asarray(m[1], float) for m in moves]
    oks = [bool(v) for v in oks]
    for k in range(1, n):
        if moves[k][0] in CUT and oks[k] and \
                float(np.max(np.abs(np.asarray(qs[k], float) - np.asarray(qs[k - 1], float)))) > lim:
            oks[k] = False
    out, in_piece, cur = [], set(), None
    for k in range(1, n):
        if moves[k][0] != "feed" or not (oks[k - 1] and oks[k]):
            continue
        in_piece.update((k - 1, k))
        a, b = P[k - 1], P[k]
        if cur is not None and cur[2] == k - 1:
            u, v = cur[1] - cur[0], b - a
            if float(np.linalg.norm(np.cross(u, v))) <= 1e-9 * max(float(np.linalg.norm(u) * np.linalg.norm(v)),
                                                                   1e-12) and float(u @ v) > 0:
                cur[1], cur[2] = b, k
                continue
        if cur is not None:
            out.append(np.r_[cur[0], cur[1]])
        cur = [a, b, k]
    if cur is not None:
        out.append(np.r_[cur[0], cur[1]])
    for k in range(n):
        if moves[k][0] in CUT and oks[k] and k not in in_piece:
            out.append(np.r_[P[k], P[k]])
    return [[round(float(v), 6) for v in row] for row in out]


def test_the_posted_samples_are_the_same_with_and_without_the_cause_rows(chain):
    r = chain
    n = len(r.moves)
    rng = np.random.default_rng(7)
    qs = [np.zeros(6) for _ in range(n)]
    for i in rng.choice(n, 30, replace=False):               # joint jumps at random samples
        qs[int(i)] = np.radians(rng.uniform(-60.0, 60.0, 6))
    oks = [bool(v) for v in rng.random(n) > 0.05]
    assert SO.rough_posted(r.moves, qs, oks) == _posted_before(r.moves, qs, oks)
    assert SO.rough_posted(r.moves, qs, oks, 5.0) == _posted_before(r.moves, qs, oks, 5.0)
    base = SO.rough_cut_report(_plan(r, oks, qs))
    rich = SO.rough_cut_report(_plan(r, oks, qs, unreachable_at=[[0.0, 0.0, 0.0, "arm_stone", "l", 1.0, 2.0]],
                                     beyond_reach={"rows": [[1.0, 2.0, 3.0, "shank", 0.0]]}))
    assert base["posted"] == rich["posted"] == SO.rough_posted(r.moves, qs, oks) and base["drop"] == rich["drop"]
    json.dumps(rich)
