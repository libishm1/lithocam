# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Run-settings advisor (bandit audit phase D, the part that cannot change a plan): from the performance ledger
(tools/perf_ledger.py ledger.json) of THIS machine, the run settings (CPU workers, GPU clear in-process or as a
service or off, GPU slots) that were fastest in like-for-like comparisons: the same commit and station, the same
plan counts, at least two settings measured. The most recent such comparison decides; older ones are listed as
evidence. Settings never measured on this machine (GPU chunk, threads) are left at their defaults and named.

It only suggests. The user (or lithocam-compute) decides; the planner never reads the advice. A plan does not
depend on these settings (workers: tests/test_speed3b.py and the advisor test; GPU clear: same verdicts, gpu tests).
The advice is frozen per run: write it to a file and point LITHOCAM_RUN_ADVICE at it; tools/bench_planner.py then
stores it, with the settings the run actually used, in bench.json (run_settings).

Without a GPU (none detected, or --no-gpu) the GPU runs are left out of the comparisons: the advice names no GPU
setting and its margin is that of the CPU settings.

python tools/run_advisor.py LEDGER.json [--machine TEXT] [--no-gpu] [--out ADVICE.json]"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

KEYS = ("LITHOCAM_WORKERS", "LITHOCAM_FORCE_CPU", "LITHOCAM_GPU_CLEAR", "LITHOCAM_GPU_CLEAR_PROCS",
        "LITHOCAM_GPU_SERVICE")


FORCE_CPU_ON = ("1", "true", "yes", "on")     # as lithocam.gpu.forced_cpu reads LITHOCAM_FORCE_CPU


def mode_of(r: dict) -> str:
    if str(r.get("force_cpu")).strip().lower() in FORCE_CPU_ON or str(r.get("gpu_clear")) in ("", "0", "None"):
        return "cpu"
    return "gpu-service" if str(r.get("service")) == "1" else "gpu-inproc"


def setting_of(r: dict) -> tuple:
    return (mode_of(r), str(r.get("workers") or ""), str(r.get("gpu_procs") or ""))


def env_of(setting: tuple) -> Dict[str, str]:
    """The environment of a setting (the keys the advisor speaks about)."""
    mode, w, procs = setting
    env = {"LITHOCAM_WORKERS": w}
    if mode == "cpu":
        env.update(LITHOCAM_FORCE_CPU="1", LITHOCAM_GPU_CLEAR="0")
    else:
        env.update(LITHOCAM_FORCE_CPU="0", LITHOCAM_GPU_CLEAR="1",
                   LITHOCAM_GPU_SERVICE="1" if mode == "gpu-service" else "0")
        if mode == "gpu-inproc":
            env["LITHOCAM_GPU_CLEAR_PROCS"] = procs or str(int(w or 1) + 1)
    return env


def comparisons(rows: List[dict], machine: Optional[str] = None) -> List[dict]:
    """Like-for-like groups: same machine, commit, station and plan counts, >= 2 settings. Each group: its date
    (latest run), the settings with their wall minutes (best of repeats), the winner."""
    g = defaultdict(list)
    for r in rows:
        if machine and r.get("machine") != machine:
            continue
        if not r.get("wall_min") or r.get("errors"):
            continue
        key = (r.get("machine"), r.get("commit"), r.get("station"), r.get("samples"), r.get("unreachable"),
               r.get("refused"), r.get("plan_cache") or "")
        g[key].append(r)
    out = []
    for key, rs in g.items():
        best: Dict[tuple, dict] = {}
        for r in rs:
            s = setting_of(r)
            if s not in best or r["wall_min"] < best[s]["wall_min"]:
                best[s] = r
        if len(best) < 2:
            continue
        ranked = sorted(best.items(), key=lambda kv: kv[1]["wall_min"])
        out.append({"machine": key[0], "commit": key[1], "station": key[2], "plan_cache": key[6],
                    "date": max(str(r.get("date")) for r in rs),
                    "settings": [{"setting": list(s), "wall_min": r["wall_min"], "run": r["run"]} for s, r in ranked],
                    "winner": list(ranked[0][0]),
                    "margin": round(ranked[1][1]["wall_min"] / ranked[0][1]["wall_min"], 3)})
    out.sort(key=lambda c: c["date"])
    return out


def advise(rows: List[dict], machine: Optional[str] = None, gpu_present: Optional[bool] = None) -> dict:
    """The advice: the winner of the most recent like-for-like comparison (with a GPU only if this machine has one),
    its environment, the evidence and what was never measured. gpu_present None: detect_gpu() decides."""
    if gpu_present is None:
        gpu_present = detect_gpu()
    n_rows = len(rows)
    if gpu_present is False:
        # no GPU here: the GPU runs are left out before the comparison, so the winner, the margin (runner-up over
        # winner), the date and the evidence come from CPU runs only, and no GPU setting is named (test audit B9)
        rows = [r for r in rows if mode_of(r) == "cpu"]
    comps = comparisons(rows, machine)
    adv = {"machine": machine, "made": time.strftime("%Y-%m-%dT%H:%M:%S"), "ledger_rows": n_rows,
           "rule": "fastest setting of the most recent like-for-like comparison on this machine",
           "suggest": None, "env": {}, "evidence": comps, "gpu_present": gpu_present,
           "not_measured": ["LITHOCAM_THREADS", "LITHOCAM_WORKER_THREADS"] +
                           ([] if gpu_present is False else ["LITHOCAM_GPU_CHUNK"]),
           "note": "a suggestion only; the planner never reads it; plans do not depend on these settings"}
    if comps:
        last = comps[-1]
        adv["suggest"] = {"setting": last["winner"], "from_commit": last["commit"], "margin": last["margin"]}
        adv["env"] = env_of(tuple(last["winner"]))
        if gpu_present is False:                       # the GPU switches mean nothing on a machine without one
            adv["env"] = {k: v for k, v in adv["env"].items() if "GPU" not in k and k != "LITHOCAM_FORCE_CPU"}
        agree = [c for c in comps if c["winner"] == last["winner"]]
        adv["agreeing_comparisons"] = "{} of {}".format(len(agree), len(comps))
    adv["key"] = hashlib.sha256(json.dumps([adv["suggest"], adv["env"]], sort_keys=True).encode()).hexdigest()[:16]
    return adv


def detect_gpu() -> bool:
    """A CUDA device the GPU path can use on this machine (lithocam.gpu: warp importable and a device found). Only
    read; LITHOCAM_FORCE_CPU does not hide a present GPU here. False when lithocam.gpu cannot be imported."""
    try:
        from lithocam import gpu
        return gpu.warp() is not None
    except Exception:  # noqa: BLE001 - no GPU stack: no GPU
        return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ledger")
    ap.add_argument("--machine", default=None)
    ap.add_argument("--no-gpu", action="store_true", help="advise as if this machine had no GPU")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    rows = json.loads(Path(a.ledger).read_text())
    adv = advise(rows, a.machine, False if a.no_gpu or not detect_gpu() else True)
    text = json.dumps(adv, indent=1)
    if a.out:
        Path(a.out).write_text(text)
    print(json.dumps({k: adv[k] for k in ("suggest", "env", "agreeing_comparisons", "key") if k in adv}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
