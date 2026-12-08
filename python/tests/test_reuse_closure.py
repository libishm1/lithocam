# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""W4, the incremental closure (studio.reuse): planned pieces and roughing step plans are reused between rounds when
every input is the same. Small fixtures (the mushroom station of test_rough_close); no statue run.

* a plan with reuse (cold store, then warm) is the plan without it: record, errors, samples and posted cuts byte for
  byte;
* a changed piece replans exactly that piece (the others of the step hit);
* a stored piece that was changed in the store is caught by the reuse-equals-fresh guard, which turns reuse off with
  CLOSURE_REUSE_MISSMATCH's typed diagnostic;
* LITHOCAM_WORKERS=1 and 2 give the same plan with reuse."""
import json
import math

import numpy as np
import pytest

pytest.importorskip("lithocam.studio.core")

from lithocam import cellscene  # noqa: E402
from lithocam.studio import api, program, reuse, rough_closure as RC, statue_ops as SO  # noqa: E402
from lithocam.studio.planner import make_backend  # noqa: E402

from cable_example import example_cable  # noqa: E402
from test_rough_close import HOME, ROUGH, cell  # noqa: E402,F401  (fixture)

ONE = "0,0"


@pytest.fixture(autouse=True)
def _clean():
    from lithocam.studio import sidestate
    reuse.off()
    reuse.STATE.update(bypass=0, cell_key=None)
    SO._CACHE.clear()
    yield
    reuse.off()


def _one_setup(st, setups=ONE):
    steps = [program.Step("movej", dict(HOME)), program.Step("set_tool", {"tool": "R8"})]
    for k, su in enumerate(SO.parse_setups(setups)):
        steps += [program.Step("setup", {"yaw": su[0]}), program.Step("statue_rough", dict(ROUGH, index=k, setups=setups)),
                  program.Step("movej", dict(HOME))]
    st.programs = [program.Program("Rough", steps)]
    return st


def _plan(st, tmp, name, workers=1, monkeypatch=None):
    from lithocam.studio import sidestate
    monkeypatch.setenv("LITHOCAM_WORKERS", str(workers))
    sidestate.reset()
    SO.REST_LAST.clear()
    f = tmp / "{}.lcs.json".format(name)
    example_cable(api.Session(station=st)).save(str(f))
    return RC.plan_session(f, "Rough")


def _same(a, b):
    assert a["record"] == b["record"] and a["errors"] == b["errors"]
    sa, sb = a["expansion"].segments, b["expansion"].segments
    assert len(sa) == len(sb)
    for x, y in zip(sa, sb):
        assert np.asarray(x.q).tobytes() == np.asarray(y.q).tobytes()
        assert np.asarray(x.feed, bool).tobytes() == np.asarray(y.feed, bool).tobytes()
        assert np.asarray(x.ok, bool).tobytes() == np.asarray(y.ok, bool).tobytes()


def test_a_plan_with_reuse_is_the_plan_without_it_cold_and_warm(cell, tmp_path, monkeypatch):
    tmp, st = cell
    st = _one_setup(st)
    base = _plan(st, tmp, "base", monkeypatch=monkeypatch)
    reuse.configure(tmp / "store", 0, min_seconds=0.0)
    cold = _plan(st, tmp, "cold", monkeypatch=monkeypatch)
    rep0 = reuse.report(tmp / "store", 0)
    assert rep0["steps_replanned"] >= 1 and rep0["steps_reused"] == 0
    _same(base, cold)
    reuse.set_round(1)
    warm = _plan(st, tmp, "warm", monkeypatch=monkeypatch)
    rep1 = reuse.report(tmp / "store", 1)
    assert rep1["steps_reused"] >= 1 and rep1["steps_replanned"] == 0 and rep1["pieces_replanned"] == 0
    _same(base, warm)
    assert rep1["guard_mismatch"] == 0 and not reuse.disabled(tmp / "store")
    print("PLAN SECONDS without reuse {} cold {} warm {}; round 1 saved about {} s (estimate)".format(
        base["seconds"], cold["seconds"], warm["seconds"], rep1["seconds_saved_estimate"]))


def _ladder_inputs(st, tmp):
    s = example_cable(api.Session(station=st))
    tools = s._tool_map()
    be = make_backend(s.station, program.CELLS)
    cellscene.prepare(be, s.station)
    reuse.attach(be, reuse.cell_key(s.station, s.robot, tools, s.part))
    s.robot.tcp_offset = s.station.tool_tcp(tools["R8"])
    program._cl_backend_state(be, s.station.work_frame(), 0.0)
    c, setups, ch = RC.chain_of(s, "Rough")
    mv = list(ch["results"][0].moves)
    n = min(len(mv), 3 * SO.LADDER_PIECE)
    mv = mv[:n]
    spins = [2 * math.pi * k / 4 for k in range(4)]
    q0 = np.radians(np.asarray(HOME["joints"], float))
    return s, be, mv, spins, q0


def _solve(s, be, mv, spins, q0):
    return SO.solve_e1_moves(s.robot, be, s.station.work_frame(), np.eye(4), mv, q0, spins, np.zeros(len(mv)), 0.0)


def _perturbed_last_piece(mv):
    bounds = SO._chain_starts(mv) + [len(mv)]
    a, out = 0, []
    starts = []
    while a < len(mv):
        starts.append(a)
        a = next((x for x in bounds if x >= a + SO.LADDER_PIECE), len(mv))
    mv2 = list(mv)
    k = len(mv) - 1                                      # a cut move in the last piece, 0.5 mm higher
    while mv2[k][0] not in ("feed", "plunge"):
        k -= 1
    m = list(mv2[k])
    m[1] = np.asarray(m[1], float) + np.array([0.0, 0.0, 0.5])
    mv2[k] = tuple(m)
    return mv2, len(starts)


def test_a_changed_piece_replans_that_piece_and_the_others_are_reused(cell, tmp_path):
    tmp, st = cell
    st = _one_setup(st)
    s, be, mv, spins, q0 = _ladder_inputs(st, tmp)
    mv2, npieces = _perturbed_last_piece(mv)
    assert npieces >= 2
    plain = _solve(s, be, mv, spins, q0)
    reuse.configure(tmp / "store", 0, min_seconds=0.0)
    cold = _solve(s, be, mv, spins, q0)
    r0 = reuse.report(tmp / "store", 0)
    assert r0["pieces_replanned"] == npieces and r0["pieces_reused"] == 0
    for a, b in zip(plain[:3], cold[:3]):
        assert np.asarray(a, float).tobytes() == np.asarray(b, float).tobytes()
    reuse.set_round(1)
    again = _solve(s, be, mv, spins, q0)
    assert reuse.report(tmp / "store", 1)["pieces_reused"] == npieces
    for a, b in zip(plain[:3], again[:3]):
        assert np.asarray(a, float).tobytes() == np.asarray(b, float).tobytes()
    reuse.set_round(2)
    got = _solve(s, be, mv2, spins, q0)
    r2 = reuse.report(tmp / "store", 2)
    assert r2["pieces_replanned"] == 1 and r2["pieces_reused"] == npieces - 1       # exactly the touched piece
    with reuse.bypass():
        fresh = _solve(s, be, mv2, spins, q0)
    for a, b in zip(fresh[:3], got[:3]):
        assert np.asarray(a, float).tobytes() == np.asarray(b, float).tobytes()


def test_a_corrupted_store_entry_is_caught_by_the_guard_and_reuse_goes_off(cell, tmp_path):
    import hashlib
    import pickle
    tmp, st = cell
    st = _one_setup(st)
    s, be, mv, spins, q0 = _ladder_inputs(st, tmp)
    reuse.configure(tmp / "store", 0, guard_every=1, min_seconds=0.0)       # every hit is checked
    plain = _solve(s, be, mv, spins, q0)
    files = sorted((tmp / "store").rglob("l*.pkl"))
    assert files
    for f in files:                                                          # a wrong answer under the right key
        e = pickle.loads(f.read_bytes())
        res = pickle.loads(e["payload"])
        assert res.joints
        res.joints = [np.asarray(j, float) + 1e-3 for j in res.joints]
        e["payload"] = pickle.dumps(res, protocol=5)
        e["sha"] = hashlib.sha1(e["payload"]).hexdigest()                    # the checksum still holds
        f.write_bytes(pickle.dumps(e, protocol=5))
    reuse.set_round(1)
    got = _solve(s, be, mv, spins, q0)
    for a, b in zip(plain[:3], got[:3]):                                     # the fresh result is the one used
        assert np.asarray(a, float).tobytes() == np.asarray(b, float).tobytes()
    dis = reuse.disabled(tmp / "store")
    assert dis and dis["code"] == "CLOSURE_REUSE_MISMATCH", reuse.report(tmp / "store", 1)
    assert reuse.report(tmp / "store", 1)["guard_mismatch"] >= 1
    assert reuse.folder() is None                                            # off for the run


def test_a_damaged_file_is_a_miss(cell, tmp_path):
    tmp, st = cell
    st = _one_setup(st)
    s, be, mv, spins, q0 = _ladder_inputs(st, tmp)
    reuse.configure(tmp / "store", 0, min_seconds=0.0)
    plain = _solve(s, be, mv, spins, q0)
    for f in (tmp / "store").rglob("l*.pkl"):
        f.write_bytes(f.read_bytes()[:-20])
    got = _solve(s, be, mv, spins, q0)
    assert np.asarray(plain[1], float).tobytes() == np.asarray(got[1], float).tobytes()
    assert reuse.report(tmp / "store", 0)["damaged"] >= 1


def test_workers_one_and_two_give_the_same_plan_with_reuse(cell, tmp_path, monkeypatch):
    from lithocam.worker import pool as wpool
    tmp, st = cell
    st = _one_setup(st, "0,0; 0,90")
    out = {}
    for w in (1, 2):
        reuse.configure(tmp / "store{}".format(w), 0, min_seconds=0.0)
        out[w] = _plan(st, tmp, "w{}".format(w), workers=w, monkeypatch=monkeypatch)
        reuse.set_round(1)
        out[(w, "warm")] = _plan(st, tmp, "w{}b".format(w), workers=w, monkeypatch=monkeypatch)
    wpool.shutdown_pool()
    _same(out[1], out[2])
    _same(out[1], out[(1, "warm")])
    _same(out[2], out[(2, "warm")])
    print("WORKER PLAN SECONDS", {str(k): v["seconds"] for k, v in out.items()})
    assert reuse.report(tmp / "store2", 1)["steps_reused"] >= 1 or reuse.report(tmp / "store2", 1)["pieces_reused"] >= 1


def test_close_loop_with_reuse_reports_per_round_and_restores_the_switch(cell, monkeypatch):
    from test_rough_close import _fake_plan
    tmp, st = cell
    monkeypatch.setattr(SO, "_CACHE", {})
    s = example_cable(api.Session(station=st))
    s.save(str(tmp / "st.lcs.json"))
    fp = _fake_plan(RC, ([-60.0, -60.0, 45.0], [0.0, 60.0, 80.0]))
    out = RC.close_loop(tmp / "st.lcs.json", tmp / "c", rounds=3, plan=lambda cur, pn, idxs, rdir: fp(cur, pn),
                        log=lambda *_: None, reuse=True)
    assert all("reuse" in r and r["reuse"]["pieces_reused"] == 0 for r in out["rounds"])
    assert out["reuse"]["disabled"] is None and out["reuse"]["guard_checked"] == 0
    assert reuse.folder() is None                      # the switch is as it was before the loop

# ------------------------------------------------------------------------------------------------ W4b: links and stages
def _link_case(st, tmp):
    """A cell backend with its key, and two joint poses a link joins."""
    from lithocam import linkplan
    s = example_cable(api.Session(station=st))
    tools = s._tool_map()
    be = make_backend(s.station, program.CELLS)
    cellscene.prepare(be, s.station)
    reuse.attach(be, reuse.cell_key(s.station, s.robot, tools, s.part))
    s.robot.tcp_offset = s.station.tool_tcp(tools["R8"])
    program._cl_backend_state(be, s.station.work_frame(), 0.0)
    qa = np.radians(np.asarray(HOME["joints"], float))
    qb = qa + np.radians([25.0, 10.0, -8.0, 30.0, 12.0, 20.0])
    scene = linkplan.scene_from_station(s.station, {"yaw_start": 0.0, "yaw_goal": 0.0}, s.part)
    opt = linkplan.LinkOptions(tiers=(1, 2, 3), engine="rrtc", seed=3, tier3_budget="extends")

    def plan(a=qa, b=qb, o=opt):
        return linkplan.plan_link(s.robot, be, a, b, scene, options=o)
    return s, be, scene, opt, qa, qb, plan


def _view(res):
    return reuse.digest(reuse._link_view(res))


def test_a_link_through_the_store_is_the_link_planned_fresh_and_a_refused_one_is_stored_refused(cell, tmp_path):
    tmp, st = cell
    s, be, scene, opt, qa, qb, plan = _link_case(st, tmp)
    fresh = plan()
    reuse.configure(tmp / "store", 0, min_seconds=0.0, guard_every=10 ** 9)
    cold = reuse.link_call(plan, s.robot, be, qa, qb, scene, opt)
    assert reuse.report(tmp / "store", 0)["links_replanned"] == 1
    reuse.set_round(1)
    warm = reuse.link_call(lambda: pytest.fail("planned again"), s.robot, be, qa, qb, scene, opt)
    assert reuse.report(tmp / "store", 1)["links_reused"] == 1
    assert _view(fresh) == _view(cold) == _view(warm)
    # another seed or another end is another key
    opt2 = linkplan_options(opt, seed=4)
    assert reuse.link_key(s.robot, be, qa, qb, scene, opt) != reuse.link_key(s.robot, be, qa, qb, scene, opt2)
    assert reuse.link_key(s.robot, be, qa, qb, scene, opt) != reuse.link_key(s.robot, be, qa, qb + 1e-9, scene, opt)
    # a wall-time or non-seeded tier 3 has no key (planned each time)
    assert reuse.link_key(s.robot, be, qa, qb, scene, linkplan_options(opt, tier3_budget="deadline")) is None
    assert reuse.link_key(s.robot, be, qa, qb, scene, linkplan_options(opt, engine="ompl")) is None
    # an end in collision (the goal under the floor) is refused, and the refusal is stored with its typed cause
    bad = qb.copy()
    bad[1] = np.radians(80.0)
    bad[2] = np.radians(80.0)
    ref = plan(qa, bad)
    reuse.set_round(2)
    c2 = reuse.link_call(lambda: plan(qa, bad), s.robot, be, qa, bad, scene, opt)
    reuse.set_round(3)
    w2 = reuse.link_call(lambda: pytest.fail("planned again"), s.robot, be, qa, bad, scene, opt)
    assert _view(ref) == _view(c2) == _view(w2)
    assert (not ref.ok) == (not w2.ok) and w2.failure == ref.failure


def linkplan_options(opt, **kw):
    import dataclasses
    return dataclasses.replace(opt, **kw)


def test_a_corrupted_link_entry_is_caught_by_the_guard(cell, tmp_path):
    import hashlib
    import pickle
    tmp, st = cell
    s, be, scene, opt, qa, qb, plan = _link_case(st, tmp)
    reuse.configure(tmp / "store", 0, guard_every=1, min_seconds=0.0)
    first = reuse.link_call(plan, s.robot, be, qa, qb, scene, opt)
    files = sorted((tmp / "store").rglob("k*.pkl"))
    assert len(files) == 1
    for f in files:
        e = pickle.loads(f.read_bytes())
        res = pickle.loads(e["payload"])
        res.waypoints = np.asarray(res.waypoints, float) + 1e-3
        e["payload"] = pickle.dumps(res, protocol=5)
        e["sha"] = hashlib.sha1(e["payload"]).hexdigest()
        f.write_bytes(pickle.dumps(e, protocol=5))
    reuse.set_round(1)
    got = reuse.link_call(plan, s.robot, be, qa, qb, scene, opt)
    assert _view(got) == _view(first)                                  # the fresh link is the one used
    dis = reuse.disabled(tmp / "store")
    assert dis and dis["code"] == "CLOSURE_REUSE_MISMATCH" and dis["what"] == "link"
    assert reuse.folder() is None


def test_a_stage_through_the_store_puts_back_what_it_changed_and_a_corrupt_entry_is_caught(cell, tmp_path):
    import hashlib
    import pickle
    tmp, st = cell
    calls = []

    def compute(oks, arr, msgs):
        calls.append(1)
        oks[1] = False
        arr[2] = 7.5
        msgs.append("note")
        return {"n": 3}
    mk = lambda: ([True, True, True], np.arange(4.0), ["a"])          # noqa: E731
    key = lambda: reuse.stage_key("t", None, [], [1, 2])               # noqa: E731
    reuse.configure(tmp / "store", 0, min_seconds=0.0, guard_every=10 ** 9)
    o1, a1, m1 = mk()
    v1 = reuse.stage("t", key, lambda: compute(o1, a1, m1), muts=(o1, a1), effects=(m1,))
    o2, a2, m2 = mk()
    reuse.set_round(1)
    v2 = reuse.stage("t", key, lambda: compute(o2, a2, m2), muts=(o2, a2), effects=(m2,))
    assert len(calls) == 1 and v1 == v2 == {"n": 3}                    # the second was a hit
    assert o1 == o2 == [True, False, True] and a1.tobytes() == a2.tobytes() and m1 == m2 == ["a", "note"]
    rep = reuse.report(tmp / "store", 1)
    assert rep["stages_reused"] == 1 and rep["stages_recomputed"] == 0
    for f in (tmp / "store").rglob("e*.pkl"):                          # a wrong answer under the right key
        e = pickle.loads(f.read_bytes())
        pk = pickle.loads(e["payload"])
        pk["delta"]["muts"][0] = {1: True}
        e["payload"] = pickle.dumps(pk, protocol=5)
        e["sha"] = hashlib.sha1(e["payload"]).hexdigest()
        f.write_bytes(pickle.dumps(e, protocol=5))
    reuse.configure(tmp / "store", 2, guard_every=1, min_seconds=0.0)
    o3, a3, m3 = mk()
    v3 = reuse.stage("t", key, lambda: compute(o3, a3, m3), muts=(o3, a3), effects=(m3,))
    assert o3 == [True, False, True] and v3 == {"n": 3}                # the fresh result stands
    dis = reuse.disabled(tmp / "store")
    assert dis and dis["code"] == "CLOSURE_REUSE_MISMATCH"


def test_the_stone_model_digest_changes_with_the_stock_and_the_floors_and_is_stable():
    from lithocam.studio.stock_guard import StockModel
    sdf = np.full((12, 12, 12), 5.0)
    sdf[3:8, 3:8, 0:4] = -1.0
    a = StockModel(sdf, [0.0, 0.0, 0.0], 3.0)
    b = StockModel(sdf.copy(), [0.0, 0.0, 0.0], 3.0)
    assert reuse.model_digest(a) == reuse.model_digest(b) and reuse.model_digest(a)
    sdf2 = sdf.copy()
    sdf2[3, 3, 3] = 5.0                                            # one stone node less: a floor changed
    assert reuse.model_digest(StockModel(sdf2, [0.0, 0.0, 0.0], 3.0)) != reuse.model_digest(a)
    assert reuse.model_digest(StockModel(sdf, [0.0, 0.0, 3.0], 3.0)) != reuse.model_digest(a)
    assert reuse.model_digest(StockModel(sdf, [0.0, 0.0, 0.0], 3.0, allowance=1.0)) != reuse.model_digest(a)


def test_links_and_stages_are_reused_when_the_step_plan_is_not_and_the_closure_is_the_same(cell, tmp_path,
                                                                                           monkeypatch):
    tmp, st = cell
    st = _one_setup(st, "0,0; 0,90")
    base = _plan(st, tmp, "base", monkeypatch=monkeypatch)
    inner = ("ladder", "link", "stage")                       # the step level off: its stages and links are asked
    reuse.configure(tmp / "store", 0, min_seconds=0.0, levels=inner)
    cold = _plan(st, tmp, "cold", monkeypatch=monkeypatch)
    r0 = reuse.report(tmp / "store", 0)
    _same(base, cold)
    reuse.set_round(1)
    warm = _plan(st, tmp, "warm", monkeypatch=monkeypatch)
    r1 = reuse.report(tmp / "store", 1)
    _same(base, warm)
    print("ROUND 0", r0)
    print("ROUND 1", r1)
    print("PLAN SECONDS without reuse {} cold {} warm {}".format(base["seconds"], cold["seconds"], warm["seconds"]))
    assert r1["stages_recomputed"] == 0 and r1["stages_reused"] >= 1 and r1["links_replanned"] == 0
    assert r1["guard_mismatch"] == 0 and not reuse.disabled(tmp / "store")
