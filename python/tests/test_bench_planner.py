# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""python/tools/bench_planner.py: the case statistics, the merge of the stage files, the ranked tables, the status
file, and the stage timers themselves (tools/stage_poll) in a child process: off without LITHOCAM_STAGE_DIR, on with
it, exclusive seconds that add up, the label read from the label file."""
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.fixture(scope="module")
def bp():
    spec = importlib.util.spec_from_file_location("bench_planner", str(TOOLS / "bench_planner.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_stats_row_median_and_spread(bp):
    r = bp.stats_row("x", [0.4, 0.1, 0.2, 0.3, 1.0], first=2.0, unit="pose", per=10.0)
    assert r["median_s"] == pytest.approx(0.03) and r["min_s"] == pytest.approx(0.01)
    assert r["max_s"] == pytest.approx(0.1) and r["first_s"] == pytest.approx(0.2)
    assert r["repeats"] == 5 and r["unit"] == "pose" and r["iqr_s"] > 0


def test_bench_warms_up_then_repeats(bp):
    calls = []
    r = bp.bench("sleep", lambda: (calls.append(1), time.sleep(0.002)), repeats=4, warmup=2)
    assert len(calls) == 6 and r["repeats"] == 4
    assert 0.001 < r["median_s"] < 0.2 and r["first_s"] is not None
    assert r["min_s"] <= r["median_s"] <= r["max_s"]


def _stage(folder, pid, acc, **extra):
    Path(folder, "stage_{}.json".format(pid)).write_text(json.dumps(dict({"pid": pid, "acc": acc,
                                                                        "phase_now": ["other", "t3"]}, **extra)))


def test_merge_and_ranked(bp, tmp_path):
    _stage(tmp_path, 1, [["Finish", "t3", "guard.query", 10, 5.0, 5.0], ["Finish", "t3", "tier", 2, 9.0, 1.0],
                         ["Detail", "t1", "cell.contact", 4, 2.0, 2.0]], robot={"swept_queries": 3})
    _stage(tmp_path, 2, [["Finish", "t3", "guard.query", 30, 3.0, 3.0], ["Finish", "after", "guard", 5, 1.0, 1.0]],
           robot={"swept_queries": 4})
    Path(tmp_path, "stage_3.json").write_text("{ not json")           # a file being written: skipped
    m = bp.merge_stage_files(tmp_path)
    assert m["processes"] == 2 and m["counters"]["robot"]["swept_queries"] == 7
    assert m["acc"][("Finish", "t3", "guard.query")] == [40, 8.0, 8.0]
    rk = bp.ranked(m["acc"], "Finish")
    assert rk["total_wrapped_s"] == 10.0
    top = rk["mechanisms"][0]
    assert top["mechanism"] == "guard.query" and top["calls"] == 40 and top["share"] == 0.8
    assert top["s_per_call"] == pytest.approx(0.2)
    assert [r["phase"] for r in rk["phases"]] == ["t3", "after"]
    assert bp.ranked(m["acc"], "Detail")["mechanisms"][0]["mechanism"] == "cell.contact"
    assert bp.ranked(m["acc"])["total_wrapped_s"] == 12.0
    text = bp.table_text(rk, "Finish")
    assert "| guard.query | 40 | 8.0 | 80.0% |" in text and "| t3 | 9.0 | 90.0% |" in text


def test_status_file(bp, tmp_path):
    stage = tmp_path / "stages"
    stage.mkdir()
    _stage(stage, 7, [["Finish", "ladder", "ladder", 1, 4.0, 4.0]])
    (tmp_path / "now.json").write_text(json.dumps({"program": "Finish", "since": 1.0}))
    st = bp.write_status(tmp_path, stage, time.time() - 12.0, [10.0, 30.0], None)
    back = json.loads((tmp_path / "status.json").read_text())
    assert back["running"] is True and back["now"]["program"] == "Finish"
    assert back["cpu_load_percent_mean"] == 20.0 and 11.0 < back["elapsed_s"] < 20.0
    assert back["ranked"]["Finish"]["mechanisms"][0]["mechanism"] == "ladder"
    assert back["phase_now"] == {"7": "t3"} and st["stage_processes"] == 1


def test_micro_table_pairs_numpy_and_native(bp):
    cases = [bp.stats_row("guard swept [numpy]", [0.02, 0.02, 0.02], 0.03, "segment"),
             bp.stats_row("guard swept [native]", [0.002, 0.002, 0.002], 0.002, "segment"),
             bp.skipped("field proof", "no field")]
    text = bp.micro_text(cases)
    assert "| guard swept | 20 ms | 2 ms | 10.0x |" in text
    assert "skipped: no field" in text


def _child(code, tmp_path, stage):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(TOOLS / "stage_poll"), str(SRC), env.get("PYTHONPATH", "")])
    env.pop("LITHOCAM_STAGE_DIR", None)
    if stage:
        env["LITHOCAM_STAGE_DIR"] = str(tmp_path)
        env["LITHOCAM_STAGE_PERIOD"] = "1000"
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)


CODE = """
import sys, time
import sitecustomize as sc
from lithocam import linkplan as LP
on = hasattr(LP._tier3, "__wrapped__")
print("wrapped", on)
if on:
    inner = sc._wrap(lambda: time.sleep(0.05), "guard.query")
    outer = sc._wrap(lambda: (time.sleep(0.05), inner()), "tier", "t3")
    outer()
"""


def test_stage_timers_are_off_without_the_folder(tmp_path):
    pytest.importorskip("numpy", reason="the child imports lithocam.linkplan, which needs numpy")
    r = _child(CODE, tmp_path, False)
    assert r.returncode == 0, r.stderr
    assert "wrapped False" in r.stdout and not list(tmp_path.glob("stage_*.json"))


def test_stage_timers_book_exclusive_seconds_under_the_label(tmp_path):
    pytest.importorskip("numpy", reason="the child imports lithocam.linkplan, which needs numpy")
    (tmp_path / "label.txt").write_text("Finish")
    r = _child(CODE, tmp_path, True)
    assert r.returncode == 0, r.stderr
    assert "wrapped True" in r.stdout
    files = list(tmp_path.glob("stage_*.json"))
    assert len(files) == 1                                          # written at exit
    d = json.loads(files[0].read_text())
    acc = {(a[0], a[1], a[2]): a[3:] for a in d["acc"]}
    c_t, i_t, e_t = acc[("Finish", "t3", "tier")]
    c_q, i_q, e_q = acc[("Finish", "t3", "guard.query")]
    assert c_t == 1 and c_q == 1
    assert i_t >= 0.09 and 0.04 <= e_q <= i_t
    assert e_t == pytest.approx(i_t - i_q, abs=1e-3)                # exclusive = inclusive minus the wrapped callee
    assert d["phase_now"] == ["other"]
