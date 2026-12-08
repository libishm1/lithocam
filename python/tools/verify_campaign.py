# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""End-to-end random campaign (plans/PLAN_INDEPENDENT_CHECKER_AND_FUZZ_2026-12-05.md part 2, a first step).

Seeded and reproducible: each seed makes one station and program (robot, work frame, a part, a turntable or none,
fixture boxes, milling steps of the CAM generators, edge values: NaN, inf, 0, negative and huge stepovers and feeds),
plans it with collisions, posts it with the independent checker on (LITHOCAM_VERIFY=1) and classifies the outcome:
  ok              posted, the checker agrees;
  refused         the plan has errors or the post gate refuses, with a reason;
  FINDING         a crash (an exception that is not the API's refusal), a refusal without a reason, or the independent
                  checker disagreeing with the planner (a bug by definition; its reproducer is saved by the checker).
Each run is a child process with a time limit (--timeout; over it: a finding, a hang). A finding is shrunk: steps, fixtures, the turntable and edge values are taken out one at a time while the same class
of finding remains. Every value here is an EXAMPLE input of a random test, not a cell's.

Example (PowerShell, from python/):  $env:PYTHONPATH="src"; python tools/verify_campaign.py --seeds 0-49 --out D:/x
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent / "tests"
ROBOTS = {"ur10e": ([0.55, 0.15, 0.05], "urscript"), "kr120": ([1.6, 0.0, 0.3], "krl"),
          "irb6700": ([1.6, 0.0, 0.3], "rapid")}
KINDS = ("raster", "rough_plane", "face", "surfacing5", "waterline", "steep_shallow", "slice_passes")
EDGE = (0.0, -1.0, float("nan"), float("inf"), 1e6)


def gen(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    robot = str(rng.choice(list(ROBOTS)))
    w = list(np.asarray(ROBOTS[robot][0]) + rng.uniform(-0.08, 0.08, 3) * [1, 1, 0.5])
    spec = {"seed": seed, "robot": robot, "work": [round(float(v), 4) for v in w],
            "part": str(rng.choice(["dome", "relief"])), "turntable": str(rng.choice(["none", "none", "operator"])),
            "fixtures": [], "steps": []}
    for k in range(int(rng.integers(0, 3))):
        spec["fixtures"].append({"name": "fx{}".format(k), "size_mm": [float(v) for v in rng.uniform(10, 80, 3).round(1)],
                                 "origin": {"xyz": [float(v) for v in (rng.uniform(-150, 150, 3).round(1) +
                                                                       [0, 0, 120])], "rpy": [0, 0, 0]},
                                 "touches_part": False})
    for _ in range(int(rng.integers(1, 4))):
        kind = str(rng.choice(KINDS))
        st = {"kind": kind, "tool": str(rng.choice(["W7", "W2"])),
              "stepover": round(float(rng.uniform(2.0, 12.0)), 2), "feed": float(rng.choice([300.0, 600.0, 1200.0]))}
        if kind == "rough_plane":
            st.update(stepdown=round(float(rng.uniform(3.0, 10.0)), 1), allowance=1.0)
        if rng.random() < 0.15:
            st[str(rng.choice(["stepover", "feed"]))] = float(rng.choice(EDGE))
        spec["steps"].append(st)
    return spec


def _session(spec: dict, d: Path):
    sys.path.insert(0, str(TESTS))
    from cable_example import example_cable
    from test_studio_api import write_dome_stl
    from lithocam.studio import api, program
    s = api.Session(spec["robot"], material="granite")
    if spec["part"] == "dome":
        stl = d / "dome.stl"
        write_dome_stl(stl)
        s.load_part(stl, stock_margin=3.0)
    else:
        n = 32
        x = np.linspace(-1.0, 1.0, n)
        X, Y = np.meshgrid(x, x)
        np.savez(d / "relief.npz", heights=np.clip(1.0 - (X ** 2 + Y ** 2), 0.0, None) * 8.0,
                 width_mm=np.float64(120.0), relief_mm=np.float64(8.0), base_mm=np.float64(20.0))
        s.load_part(str(d / "relief.npz"))
    s.set_work_frame(spec["work"])
    if spec["turntable"] == "operator":
        s.set_turntable(0.8, 0.04)
    if ROBOTS[spec["robot"]][1] == "krl":
        s.set_generation("KR C4", note="campaign EXAMPLE")
    s.station.fixtures = copy.deepcopy(spec["fixtures"]) or None
    example_cable(s)
    home = np.degrees(program.HOME[spec["robot"]]).tolist()
    p = s.program("Main")
    p.add("set_tool", tool=spec["steps"][0]["tool"] if spec["steps"] else "W7")
    p.add("movej", joints=home)
    for st in spec["steps"]:
        kw = {k: v for k, v in st.items() if k != "kind"}
        p.add(st["kind"], **kw)
    p.add("movej", joints=home)
    return s


def run(spec: dict) -> dict:
    from lithocam.studio import api
    os.environ["LITHOCAM_VERIFY"] = "1"
    os.environ["LITHOCAM_WORKERS"] = "1"          # no worker processes: a timed-out child leaves none behind
    t0 = time.time()
    with tempfile.TemporaryDirectory() as td:
        try:
            s = _session(spec, Path(td))
        except api.ApiError as e:
            return _out("refused" if str(e).strip() else "FINDING", "setup: " + str(e), t0)
        except Exception as e:  # noqa: BLE001
            return _out("FINDING", "setup crash: {}: {}".format(type(e).__name__, e), t0, traceback.format_exc())
        try:
            r = s.simulate("Main", collisions=True)
        except api.ApiError as e:
            return _out("refused" if str(e).strip() else "FINDING", "plan: " + str(e), t0)
        except Exception as e:  # noqa: BLE001
            return _out("FINDING", "plan crash: {}: {}".format(type(e).__name__, e), t0, traceback.format_exc())
        if not r.ok:
            errs = [x for x in r.errors if str(x).strip()]
            return _out("refused" if errs else "FINDING", "plan errors: " + (errs[0] if errs else "(no reason)"), t0)
        try:
            s.post("Main", ROBOTS[spec["robot"]][1], result=r)
        except api.ApiError as e:
            m = str(e)
            if "independent checker" in m:
                return _out("FINDING", "checker: " + m, t0)
            return _out("refused" if m.strip() else "FINDING", "post: " + m, t0)
        except Exception as e:  # noqa: BLE001
            return _out("FINDING", "post crash: {}: {}".format(type(e).__name__, e), t0, traceback.format_exc())
        v = s.last_post.verify
        return _out("ok", "posted; checker {}".format("PASS" if v is not None and v.ok else "not run"), t0,
                    cost=None if v is None else v.cost)


def _out(state, text, t0, tb=None, cost=None) -> dict:
    o = {"state": state, "text": str(text)[:600], "s": round(time.time() - t0, 1)}
    if tb:
        o["traceback"] = tb[-2000:]
    if cost:
        o["checker_cost"] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in cost.items()}
    return o


def _cls(o: dict) -> str:
    return o["text"].split(":")[0] if o["state"] == "FINDING" else o["state"]


def shrink(spec: dict, first: dict, budget: int = 3, timeout: float = 900.0) -> dict:
    """Greedy: take one thing out at a time while the same class of finding remains."""
    want = _cls(first)
    cur = copy.deepcopy(spec)
    tries = 0
    changed = True
    while changed and tries < budget:
        changed = False
        cands = []
        for i in range(len(cur["steps"])):
            if len(cur["steps"]) > 1:
                c = copy.deepcopy(cur)
                del c["steps"][i]
                cands.append(c)
        for i in range(len(cur["fixtures"])):
            c = copy.deepcopy(cur)
            del c["fixtures"][i]
            cands.append(c)
        if cur["turntable"] != "none":
            c = copy.deepcopy(cur)
            c["turntable"] = "none"
            cands.append(c)
        for c in cands:
            if tries >= budget:
                break
            tries += 1
            o = run_sub(c, timeout)
            if o["state"] == "FINDING" and _cls(o) == want:
                cur, changed = c, True
                break
    return cur


def run_sub(spec: dict, timeout: float) -> dict:
    """run(spec) in a child process with a time limit: a run over it is a finding (a hang)."""
    import subprocess
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "spec.json"
        sp.write_text(json.dumps(spec), encoding="utf-8")
        t0 = time.time()
        try:
            p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--spec", str(sp)],
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return _out("FINDING", "timeout: no outcome within {:g} s (a hang or a runaway plan)".format(timeout), t0)
        last = [ln for ln in p.stdout.splitlines() if ln.startswith("OUTCOME ")]
        if not last:
            return _out("FINDING", "child crash: exit {}: {}".format(p.returncode, p.stderr[-400:]), t0)
        return json.loads(last[-1][len("OUTCOME "):])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--out")
    ap.add_argument("--no-shrink", action="store_true")
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--spec", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.spec:                                   # the child: one run, its outcome on the last line
        o = run(json.loads(Path(a.spec).read_text(encoding="utf-8")))
        print("OUTCOME " + json.dumps(o, default=str), flush=True)
        return 0
    lo, _, hi = a.seeds.partition("-")
    seeds = range(int(lo), int(hi or lo) + 1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "campaign.jsonl"
    for seed in seeds:
        spec = gen(seed)
        o = run_sub(spec, a.timeout)
        row = {"seed": seed, "spec": spec, "outcome": o}
        if o["state"] == "FINDING" and not a.no_shrink:
            row["shrunk"] = shrink(spec, o, timeout=a.timeout)
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")
        print(seed, o["state"], o["text"][:160], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
