# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""python/tools/bench_stages.py (GPU plan S0 and S2), CPU only: the capture and replay round trip on a small ur10e
fixture (bit exact verdicts), the STAGES.md writer, the ranking of a tiny bench.json, a fake GPU function that flips
one contact verdict (a false clear: the gate fails), the new stage timers and their overhead, the sitecustomize
route of the capture in a child process, and the ladder oracle study (S2)."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from needs_core import needs_core  # noqa: E402

TOOLS = Path(__file__).resolve().parents[1] / "tools"
SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.fixture(scope="module")
def bs():
    spec = importlib.util.spec_from_file_location("bench_stages", str(TOOLS / "bench_stages.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules["bench_stages"] = m          # the module is also imported by name when a patch is installed
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def fx(bs, tmp_path_factory):
    """One small capture (contact, swept, six ladders), shared by the tests below."""
    pytest.importorskip("tesseract_robotics")
    d = tmp_path_factory.mktemp("capture")
    bs.run_fixture(d, n_ladders=4, n_contact=60, n_swept=12, tmp=d / "files_fixture")
    return d


# ------------------------------------------------------------------------------------- capture and replay
@needs_core
def test_inputs_are_stored_bit_exact_and_replay_gives_the_same_verdicts(bs, tmp_path):
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import program
    cap = bs.install_capture(tmp_path / "cap", cap_max=500, study=False)
    try:
        be, work, sp, inv, P = bs.build_fixture(tmp_path / "fx")
        rng = np.random.default_rng(3)
        qs, out = [], []
        while len(qs) < 40:
            T = program.down_pose(work, P + rng.normal(0, 30, 3)) @ bs._rz(rng.uniform(0, 6.28)) @ inv
            qs += [np.asarray(q, float) for q in be.cell.ik(T)[:1]]
        for q in qs:
            out.append(bool(be.in_collision(q)))
        cap.flush()
    finally:
        bs.uninstall_capture()
    sid = next(iter(bs.load_scenes(tmp_path / "cap")))
    with np.load(tmp_path / "cap" / "s{}_contact.npz".format(sid)) as z:
        assert np.array_equal(z["Q"], np.array(qs)) and z["Q"].tobytes() == np.array(qs).tobytes()
        assert z["v"].tolist() == [int(v) for v in out]
    assert 0 < sum(out) < len(out)                                # the fixture has both verdicts
    rows = bs.replay(tmp_path / "cap", repeat=2, gpu_funcs={})        # no GPU function: the GPU column stays empty
    r = [x for x in rows if x["case"] == "contact"][0]
    assert r["valid"] and r["mismatches"] == 0 and r["sampled"] == len(qs)
    assert r["cpu_median_s"] > 0 and r["cpu_iqr_s"] >= 0 and r["gpu_s"] is None and r["speedup"] is None
    assert bs.gate(rows)["ok"]


@needs_core
def test_capture_changes_no_answer(bs, tmp_path):
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import program
    be, work, sp, inv, P = bs.build_fixture(tmp_path / "fx")
    rng = np.random.default_rng(5)
    qs = []
    while len(qs) < 30:
        T = program.down_pose(work, P + rng.normal(0, 30, 3)) @ bs._rz(rng.uniform(0, 6.28)) @ inv
        qs += [np.asarray(q, float) for q in be.cell.ik(T)[:1]]
    plain = [bool(be.in_collision(q)) for q in qs]
    plain_many = list(be.cell.in_collision_many(np.array(qs), certify=False))
    bs.install_capture(tmp_path / "cap", cap_max=50, study=True)
    try:
        be.cell._mgr = None
        assert [bool(be.in_collision(q)) for q in qs] == plain
        assert list(be.cell.in_collision_many(np.array(qs), certify=False)) == plain_many
    finally:
        bs.uninstall_capture()


@needs_core
def test_a_capture_that_does_not_replay_is_invalid(bs, fx, tmp_path):
    import shutil
    d = tmp_path / "bad"
    shutil.copytree(fx, d)
    f = next(d.glob("s*_contact.npz"))
    with np.load(f) as z:
        a = {k: z[k] for k in z.files}
    a["v"] = (1 - a["v"]).astype(np.uint8)                       # every captured verdict wrong
    np.savez(f, **a)
    rows = bs.replay(d, repeat=1)
    r = [x for x in rows if x["case"] == "contact"][0]
    assert r["valid"] is False and "capture invalid" in r["why"] and not bs.gate(rows)["ok"]


@needs_core
def test_sitecustomize_route_captures_in_a_child_process(bs, tmp_path):
    pytest.importorskip("tesseract_robotics")
    code = ("import sys, numpy as np\n"
            "sys.path.insert(0, r'{t}')\n"
            "import bench_stages as b\n"
            "be, work, sp, inv, P = b.build_fixture(r'{f}')\n"
            "from lithocam.studio import program\n"
            "T = program.down_pose(work, P) @ inv\n"
            "q = be.cell.ik(T)[0]\n"
            "print(be.in_collision(q), be.cell.in_collision_many(np.array([q, q]), certify=False).tolist())\n"
            ).format(t=str(TOOLS), f=str(tmp_path / "f"))
    env = dict(os.environ, LITHOCAM_CAPTURE_DIR=str(tmp_path / "cap"), LITHOCAM_WORKERS="1")
    env["PYTHONPATH"] = os.pathsep.join([str(TOOLS / "stage_poll"), str(SRC), env.get("PYTHONPATH", "")])
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert list((tmp_path / "cap").glob("scenes_*.json")) and list((tmp_path / "cap").glob("s*_contact.npz"))
    rows = bs.replay(tmp_path / "cap", repeat=1)
    assert rows and all(x["valid"] for x in rows)


# -------------------------------------------------------------------------------------------- the table
def _row(**kw):
    r = dict(scene="s1", case="contact", sampled=100, cpu_median_s=1.5e-3, cpu_iqr_s=2e-4, valid=True, mismatches=0,
             gpu_s=None, speedup=None, effective_speedup=None, false_clears=0, false_flags=0, true_clears=0,
             true_flags=0, borderline=0)
    r.update(kw)
    return r


def test_table_writer_one_row_per_case_and_the_gate_line(bs):
    rows = [_row(), _row(case="swept", cpu_median_s=4e-3, gpu_s=1e-3, speedup=4.0, effective_speedup=3.2,
                         true_clears=60, true_flags=30, false_flags=10)]
    text = bs.stages_md(rows, {"commit": "abc"})
    assert "commit: abc" in text and "**PASS**" in text
    lines = [x for x in text.splitlines() if x.startswith("| s1 |")]
    assert len(lines) == 2
    assert "| s1 | contact | 100 | 1500.0 | 200.0 | n/a | n/a | n/a |" in lines[0]
    assert "| s1 | swept | 100 | 4000.0 | 200.0 | 1000.0 | 4.00 | 3.20 | 60 | 0 | 0 | 0 | 30 | 10 | 0 | yes |" in lines[1]
    bad = bs.stages_md([_row(false_clears=2)])
    assert "**FAIL**" in bad and "2 false clears" in bad
    inv = bs.stages_md([_row(valid=False, why="capture invalid: 3 of 100 CPU verdicts differ")])
    assert "**FAIL**" in inv and "NO: capture invalid" in inv


def test_profile_ranks_by_wall_saving_per_hour(bs, tmp_path):
    bench = {"environment": {"env": {"LITHOCAM_WORKERS": "2"}},
             "ranked": {"Rough": {"mechanisms": [
                 {"mechanism": "cell.contact", "calls": 100, "seconds": 2000.0, "share": 0.6},
                 {"mechanism": "edt", "calls": 10, "seconds": 100.0, "share": 0.03},
                 {"mechanism": "ik.layer", "calls": 10, "seconds": 400.0, "share": 0.1},
                 {"mechanism": "field", "calls": 10, "seconds": 900.0, "share": 0.2},
                 {"mechanism": "unknown.thing", "calls": 1, "seconds": 5000.0, "share": 0.9}]}}}
    p = tmp_path / "bench.json"
    p.write_text(json.dumps(bench))
    rows = bs.profile_rank(p)
    assert [r["mechanism"] for r in rows] == ["ik.layer", "cell.contact", "edt"]       # unmapped ones are left out
    ik = rows[0]
    assert ik["process_saving_s"] == pytest.approx(320.0) and ik["wall_saving_s"] == pytest.approx(160.0)
    assert ik["wall_saving_per_hour"] == pytest.approx(160.0 / 18.0, abs=0.01)
    # with the S2 bound, cell.contact takes the measured share instead of the 20 % placeholder
    rows2 = bs.profile_rank(bench, workers=4, oracle={"all": {"saved_share": 0.5}})
    cc = [r for r in rows2 if r["mechanism"] == "cell.contact"][0]
    assert cc["cap"] == 0.5 and cc["process_saving_s"] == pytest.approx(1000.0) and cc["wall_saving_s"] == pytest.approx(250.0)
    assert "ik.layer" in bs.profile_text(rows)


# ----------------------------------------------------------------------------------------------- the gate
def test_gpu_table_reports_a_flipped_contact_as_a_false_clear(bs):
    cpu = np.array([0, 0, 1, 1, 0, 1], np.uint8)
    good = np.array([0, 0, 1, 2, 2, 1])            # a borderline and a false flag are not errors
    t = bs.gpu_table(good, cpu, 6e-6, 1e-3)
    assert t["false_clears"] == 0 and t["true_clears"] == 2 and t["true_flags"] == 3 and t["false_flags"] == 1
    assert t["true_contacts"] == 2 and t["false_contacts"] == 0
    assert t["borderline"] == 2 and t["gpu_s"] == pytest.approx(1e-6)
    assert t["speedup"] == pytest.approx(1000.0)
    assert t["effective_speedup"] == pytest.approx(1e-3 / (1e-6 + 2 / 6 * 1e-3))
    flipped = good.copy()
    flipped[2] = 0                                  # one contact verdict becomes a clear
    f = bs.gpu_table(flipped, cpu, 6e-6, 1e-3)
    assert f["false_clears"] == 1 and f["true_flags"] == 2
    assert not bs.gate([_row(**f)])["ok"] and bs.gate([_row(**t)])["ok"]
    wrong = good.copy()
    wrong[4] = 1                                    # a contact called on a CPU clear: a false contact
    w = bs.gpu_table(wrong, cpu, 6e-6, 1e-3)
    assert w["false_contacts"] == 1 and w["false_clears"] == 0
    g = bs.gate([_row(**w)])
    assert not g["ok"] and g["false_contacts"] == 1 and "1 false contacts" in g["reasons"][0]
    assert "False contacts: 1" in bs.stages_md([_row(**w)])


@needs_core
def test_a_fake_gpu_function_that_flips_one_contact_fails_the_gate(bs, fx):
    seen = {}

    def honest(ctx, A):
        seen["n"] = len(A["v"])
        return np.where(A["v"] == 1, bs.CONTACT, bs.CLEAR), 0.001

    def flipping(ctx, A):
        codes = np.where(A["v"] == 1, bs.CONTACT, bs.CLEAR)
        codes[np.flatnonzero(A["v"] == 1)[0]] = bs.CLEAR      # the first contact is called clear
        return codes, 0.001
    ok = [r for r in bs.replay(fx, repeat=1, gpu_funcs={"contact": honest}) if r["case"] == "contact"][0]
    assert ok["false_clears"] == 0 and ok["gpu_s"] == pytest.approx(0.001 / seen["n"])
    assert bs.gate([ok])["ok"]
    rows = bs.replay(fx, repeat=1, gpu_funcs={"contact": flipping})
    bad = [r for r in rows if r["case"] == "contact"][0]
    assert bad["false_clears"] == 1
    g = bs.gate(rows)
    assert not g["ok"] and g["false_clears"] == 1 and "1 false clears" in g["reasons"][0]
    assert "**FAIL**" in bs.stages_md(rows)
    # the swept case has no function: its GPU column stays empty
    sw = [r for r in rows if r["case"] == "swept"][0]
    assert sw["gpu_s"] is None and sw["false_clears"] == 0


# ------------------------------------------------------------------------------------------------ S2
def _rec(rounds, **kw):
    r = {"v": 1, "pid": 1, "label": "Rough", "scene": "1_1", "rungs": 3, "s": 0.1, "contacts": 0, "missing": 0,
         "capped": False, "rounds": rounds}
    r.update(kw)
    return r


def test_oracle_replay_counts_the_calls_on_colliding_and_abandoned_nodes(bs):
    # round 1: path a b c; a collides (1 call); b and c clear (1 call each). Round 2: path d b c; d clear (1 call).
    # b and c come from the cache (no new row). Final path d b c: a perfect order spends d, b, c = 3 of 4 calls.
    rounds = [{"path": [[0, "a"], [1, "b"], [2, "c"]], "q": [["a", 1, 1.0], ["b", 0, 1.0], ["c", 0, 1.0]]},
              {"path": [[0, "d"], [1, "b"], [2, "c"]], "q": [["d", 0, 1.0]]}]
    r = bs.oracle_replay(_rec(rounds, contacts=4))
    assert r["contacts"] == 4 and r["oracle_contacts"] == 3 and r["saved"] == 1
    assert r["on_hits"] == 1 and r["on_clear_off_final"] == 0 and r["rounds"] == 2 and not r["unclean"]
    # a clear node on an abandoned path is saved too
    rounds = [{"path": [[0, "a"], [1, "b"]], "q": [["a", 0, 1.0], ["b", 1, 1.0]]},
              {"path": [[0, "e"], [1, "f"]], "q": [["e", 0, 1.0], ["f", 0, 0.0]]}]
    r = bs.oracle_replay(_rec(rounds))
    assert r["contacts"] == 3 and r["oracle_contacts"] == 1 and r["on_clear_off_final"] == 1 and r["on_hits"] == 1


def test_ladder_study_gate_at_twenty_percent(bs, tmp_path):
    def write(name, recs):
        (tmp_path / name).write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    cheap = [{"path": [[0, "a"]], "q": [["a", 0, 1.0]]}]
    waste = [{"path": [[0, "a"]], "q": [["a", 1, 1.0], ["b", 0, 1.0]]}, {"path": [[0, "b"]], "q": []}]
    write("ladder_1.jsonl", [_rec(cheap, label="Finish"), _rec(waste, label="Rough")])
    st = bs.ladder_study(tmp_path)
    assert st["cases"]["Finish"]["saved_share"] == 0 and st["cases"]["Finish"]["verdict"] == "S4 not worth doing"
    assert st["cases"]["Rough"]["saved_share"] == 0.5 and st["cases"]["Rough"]["gate"] is True
    assert st["all"]["saved_share"] == pytest.approx(1 / 3, abs=1e-3) and st["all"]["verdict"] == "S4 worth doing"
    assert "| Rough | 1 | 2 | 2 | 1 | 50.0% |" in bs.ladder_md(st)
    assert bs.ladder_study(tmp_path, threshold=0.4)["all"]["verdict"] == "S4 not worth doing"


@needs_core
def test_ladder_recorder_matches_the_ladders_own_counters(bs, fx):
    recs = bs.read_ladders(fx)
    assert len(recs) == 4
    for rec in recs:
        r = bs.oracle_replay(rec)
        assert r["contacts"] == pytest.approx(rec["contacts"])      # the modelled per-node calls add up to the count
        assert r["oracle_contacts"] <= r["contacts"] and r["saved"] == pytest.approx(r["contacts"] - r["oracle_contacts"])
        assert not r["unclean"] and r["final_path"] == rec["rungs"]
        last = rec["rounds"][-1]
        assert all(h == 0 for _, h, _ in last["q"])                  # the last round is the clean one
    st = bs.ladder_study(fx)
    a = st["all"]
    assert a["contacts"] == pytest.approx(a["measured"]) and 0.0 < a["saved_share"] < 1.0
    assert a["on_hits"] > 0                                            # the fixture block does reject nodes


@needs_core
def test_ladder_recorder_changes_no_result(bs, tmp_path):
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import planner
    be, work, sp, inv, P = bs.build_fixture(tmp_path / "fx")
    rungs = bs.fixture_rungs(work, inv, P)
    a = planner.ladder(rungs, be, seed=np.zeros(6))
    be.cell.part_field.cache.clear()
    bs.install_capture(tmp_path / "cap", cap_max=10, study=True)
    try:
        b = planner.ladder(rungs, be, seed=np.zeros(6))
    finally:
        bs.uninstall_capture()
    assert a.rungs == b.rungs and a.choice == b.choice and a.collisions_rejected == b.collisions_rejected
    assert all(np.array_equal(x, y) for x, y in zip(a.joints, b.joints))


# ------------------------------------------------------------------------------------------- stage timers
def _child(code, tmp_path):
    env = dict(os.environ, LITHOCAM_STAGE_DIR=str(tmp_path), LITHOCAM_STAGE_PERIOD="1000")
    env.pop("LITHOCAM_CAPTURE_DIR", None)
    env["PYTHONPATH"] = os.pathsep.join([str(TOOLS / "stage_poll"), str(SRC), env.get("PYTHONPATH", "")])
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)


W5 = """
import numpy as np, time
import sitecustomize as sc
from lithocam.studio import planner
from lithocam import statue
print("wrapped", [hasattr(f, "__wrapped__") for f in (planner._edge_w, planner._solve_layers, planner.collides_many,
      planner.collides, planner.TesseractBackend.ik_layer_fn, statue.occupancy, statue._edt_pass)])
Qa, Qb = np.zeros((5, 6)), np.ones((6, 6)) * 0.1
for _ in range(3):
    planner._edge_w(Qa, Qb, None, None, 0.5)
f = sc._wrap(lambda: None, "x")
g = lambda: None
N = 200000
t = time.perf_counter()
for _ in range(N):
    g()
t0 = time.perf_counter() - t
t = time.perf_counter()
for _ in range(N):
    f()
t1 = time.perf_counter() - t
print("overhead_us", (t1 - t0) / N * 1e6)
"""


def test_new_stage_timers_are_wrapped_and_cheap(tmp_path):
    pytest.importorskip("numpy")
    r = _child(W5, tmp_path)
    assert r.returncode == 0, r.stderr
    assert "wrapped [True, True, True, True, True, True, True]" in r.stdout, r.stdout + r.stderr
    over = float([x for x in r.stdout.splitlines() if x.startswith("overhead_us")][0].split()[1])
    print("stage timer overhead per wrapped call: {:.2f} us".format(over))
    assert over < 10.0                                                 # about 1 us on a quiet machine
    d = json.loads(next(tmp_path.glob("stage_*.json")).read_text())
    acc = {a[2]: a[3] for a in d["acc"]}
    assert acc["ladder.edge"] == 3
