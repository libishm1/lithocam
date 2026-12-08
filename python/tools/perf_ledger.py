# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Performance ledger: every planner benchmark run (bench.json, or bench.md when the JSON is missing) as one row, and
the attribution of each optimisation step on one station (before / after pairs, like-for-like checked).

python tools/perf_ledger.py OUT_DIR ROOT [ROOT ...] [--reports DIR]

ROOT: a folder searched for */bench.json (one or two levels down). --reports: the office runs folder; its *.ps1
scripts name the run folders and their plan-cache setting, its *.md reports name the run. Writes OUT_DIR/ledger.csv,
OUT_DIR/ledger.md and OUT_DIR/ledger.json (the rows with every stage time, for tools/bandit_audit.py and the run
settings advisor). Reads only; nothing in a run folder is changed."""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

COLUMNS = ["run", "date", "commit", "station", "core", "workers", "threads", "worker_threads", "force_cpu",
           "gpu_clear", "gpu_procs", "service", "plan_cache", "wall_min", "planning_s", "programs", "samples",
           "unreachable", "refused", "errors", "cpu_load_mean", "stage_processes", "wrapped_s", "top_stages",
           "report", "source"]

# Optimisation steps on the statue Rough (station round_06): (step, run before, run after, note). A pair is
# like-for-like only when station, workers, GPU mode and the plan counts agree; attribution() checks that itself.
STEPS = [
    ("GPU clear pre-filter in workers (w8, 1 slot each)", "gpuclear_0_r06", "gpuclear_1_r06", ""),
    ("GPU in-process, fewer CPU workers (w8 CPU -> w2 GPU)", "gpuclear_0_r06", "gpufewer_w2",
     "workers and commit change together"),
    ("GPU service process (w4 in-process -> w4 service)", "gpufewer_w4", "gpusvc_w4", ""),
    ("EDT fold (GPU w2)", "gpufewer_w2", "edtfold_inproc_w2", "commit range also holds the GPU service code"),
    ("EDT fold (service w4)", "gpusvc_w4", "edtfold_service_w4", ""),
    ("Rough-chain cache, cold folder (GPU w2)", "edtfold_inproc_w2", "chain_gpu_w2", "cache folder new and empty"),
    ("Rough-chain cache, cold folder (service w8)", "gpusvc_w8", "chain_gpusvc_w8", "cache folder new and empty"),
    ("zbuffer / dilate / gouge speed-up (GPU w2)", "chain_gpu_w2", "p10_gpu_w2", ""),
    ("zbuffer / dilate / gouge speed-up (CPU w2)", "chain_cpu_w2", "p10_cpu_w2", ""),
    ("O99 cut-move check (+cost, more checks)", "p10_gpu_w2", "o99_gpu_w2", "behaviour change by design"),
    ("Cut-check speed-up, same verdicts", "o99_gpu_w2", "cutcheck_gpu_w2", ""),
    ("P1 (w8 CPU) vs 84d0905 w8 CPU", "w8", "rough_pack_plane20_p1_4955891", ""),
]
# Worker-count studies: (title, [runs]).
WORKER_STUDIES = [
    ("CPU only, 84d0905", ["rough_pack_plane20_clr2_reach_84d0905", "w4", "w6", "w8"]),
    ("GPU in-process, bd094fd", ["gpufewer_w1", "gpufewer_w2", "gpufewer_w4"]),
    ("CPU only, rough-chain cache d6db831", ["chain_cpu_w2", "chain_cpu_w8"]),
    ("GPU service, e6bb20e", ["gpusvc_w4", "gpusvc_w8"]),
    ("GPU in-process vs service after EDT fold, 9ae5d0c", ["edtfold_inproc_w2", "edtfold_service_w4"]),
]


def _num(x) -> Optional[float]:
    try:
        return None if x is None or x == "" else float(x)
    except (TypeError, ValueError):
        return None


def find_runs(roots) -> List[Path]:
    """bench.json (or a lone bench.md) folders under each root, one or two levels down."""
    out = []
    for r in roots:
        r = Path(r)
        for pat in ("*/bench.json", "*/*/bench.json", "*/bench.md", "*/*/bench.md"):
            for f in sorted(r.glob(pat)):
                if f.parent not in [p.parent for p in out]:
                    out.append(f)
    return out


def _md_programs(text: str) -> List[dict]:
    """The program rows of a bench.md (| program | planning s | samples | unreachable | refused links | errors |)."""
    rows = []
    for m in re.finditer(r"^\| (\w+) \| ([\d.]+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \|$", text, re.M):
        rows.append({"program": m.group(1), "seconds": float(m.group(2)), "samples": int(m.group(3)),
                     "unreachable_or_colliding": int(m.group(4)), "refused_links": int(m.group(5)),
                     "errors": int(m.group(6))})
    return rows


def script_facts(reports: Optional[Path]) -> List[dict]:
    """Per office *.ps1: its text, the report it writes, and its plan-cache settings in order."""
    out = []
    if reports is None or not Path(reports).is_dir():
        return out
    for p in sorted(Path(reports).glob("*.ps1")):
        t = p.read_text(errors="replace")
        rep = re.search(r"\$rep\s*=\s*['\"]?([^'\"\r\n]+\.md)", t)
        out.append({"name": p.name, "text": t, "report": Path(rep.group(1)).name if rep else ""})
    return out


def _script_for(run: str, scripts) -> Optional[dict]:
    keys = [run, run.split("_")[0] + "_"]
    for k in keys:
        for s in scripts:
            if "planner10_runs\\" + k in s["text"] or "planner10_runs/" + k in s["text"]:
                return s
    return None


def _plan_cache(run: str, s: Optional[dict]) -> str:
    """The plan-cache setting the script gave the benchmark: the last LITHOCAM_PLAN_CACHE assignment before the
    line that names the run folder. 'off' ('0'), 'cold' (a new empty folder), '' when unknown."""
    if s is None:
        return ""
    t = s["text"]
    i = max(t.find("planner10_runs\\" + run), t.find("planner10_runs\\" + run.split("_")[0] + "_"))
    head = t[:i] if i > 0 else t
    a = re.findall(r"LITHOCAM_PLAN_CACHE\s*=\s*(\S+)", head)
    if not a:
        return ""
    v = a[-1].strip("'\";")
    return "off" if v == "0" else ("cold" if v.startswith("$") else v)


def row_of(f: Path, scripts=()) -> dict:
    """One ledger row from a bench.json (or bench.md)."""
    run = f.parent.name if f.parent.name not in ("run",) else f.parent.parent.name + "/" + f.parent.name
    d: dict = {}
    md = f.parent / "bench.md"
    if f.suffix == ".json":
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            d = {}
    progs = ((d.get("rows") or {}).get("programs")) or []
    if not progs and md.exists():
        progs = _md_programs(md.read_text(errors="replace"))
    env_all = d.get("environment") or {}
    env = env_all.get("env") or {}
    gc = (d.get("counters") or {}).get("gpu_clear") or {}
    service = bool(gc.get("svc_requests") or gc.get("svc_served"))
    ranked = d.get("ranked") or {}
    mech: Dict[str, List[float]] = {}
    wrapped = 0.0
    for lb, rk in ranked.items():
        wrapped += float(rk.get("total_wrapped_s") or 0)
        for m in rk.get("mechanisms") or []:
            e = mech.setdefault(m["mechanism"], [0, 0.0])
            e[0] += int(m.get("calls") or 0)
            e[1] += float(m.get("seconds") or 0)
    top = sorted(mech.items(), key=lambda kv: -kv[1][1])[:5]
    s = _script_for(run.split("/")[-1], scripts) if scripts else None
    par = [p.get("parallel") or {} for p in progs]
    row = {
        "run": run, "date": env_all.get("time", ""), "commit": (env_all.get("commit") or "")[:7],
        "station": "/".join(Path(str(d.get("station", ""))).parts[-2:]),
        "core": Path(str(env.get("LITHOCAM_CORE") or "")).name,
        "workers": env.get("LITHOCAM_WORKERS") or (par[0].get("workers") if par else ""),
        "threads": env.get("LITHOCAM_THREADS") or (par[0].get("threads_per_worker") if par else "") or "",
        "worker_threads": env.get("LITHOCAM_WORKER_THREADS") or "",
        "force_cpu": env.get("LITHOCAM_FORCE_CPU") or "",
        "gpu_clear": env.get("LITHOCAM_GPU_CLEAR") or "", "gpu_procs": env.get("LITHOCAM_GPU_CLEAR_PROCS") or "",
        "service": "1" if service else "0",
        "plan_cache": env.get("LITHOCAM_PLAN_CACHE") or _plan_cache(run.split("/")[-1], s),
        "wall_min": round(float(d["wall_s"]) / 60.0, 2) if d.get("wall_s") is not None else "",
        "planning_s": round(sum(float(p.get("seconds") or 0) for p in progs), 1),
        "programs": ",".join(str(p.get("program")) for p in progs),
        "samples": sum(int(p.get("samples") or 0) for p in progs),
        "unreachable": sum(int(p.get("unreachable_or_colliding") or 0) for p in progs),
        "refused": sum(int(p.get("refused_links") or 0) for p in progs),
        "errors": sum(int(p.get("errors") or 0) for p in progs),
        "cpu_load_mean": d.get("cpu_load_percent_mean", ""),
        "stage_processes": d.get("stage_processes", ""),
        "wrapped_s": round(wrapped, 1),
        "top_stages": "; ".join("{} {:.1f}s/{}".format(k, v[1], v[0]) for k, v in top),
        "report": s["report"] if s else "", "source": str(f),
        # not in the CSV: every stage, the counters, the run's parallel block
        "stages": {k: {"calls": v[0], "seconds": round(v[1], 2)} for k, v in mech.items()},
        "counters": d.get("counters") or {},
        "parallel": par[0] if par else {},
        "cpu_logical": env_all.get("cpu_logical"),
        # the machine (older runs name no GPU: the CPU count alone names the machine, the GPU name is apart)
        "machine": "{} logical CPUs".format(env_all.get("cpu_logical")),
        "gpu_name": ((d.get("gpu") or {}).get("chosen") or {}).get("name") or "",
    }
    return row


def gpu_mode(r: dict) -> str:
    if r.get("force_cpu") == "1" or r.get("gpu_clear") in ("", "0"):
        return "cpu"
    return "gpu-service" if r.get("service") == "1" else "gpu-inproc"


def like_for_like(a: dict, b: dict, behaviour_change: bool = False) -> List[str]:
    """Reasons a before / after pair is not like-for-like (empty list: it is)."""
    why = []
    if a["station"] != b["station"]:
        why.append("station")
    if str(a["workers"]) != str(b["workers"]):
        why.append("workers {}->{}".format(a["workers"], b["workers"]))
    if gpu_mode(a) != gpu_mode(b):
        why.append("mode {}->{}".format(gpu_mode(a), gpu_mode(b)))
    if (a["samples"], a["unreachable"], a["refused"]) != (b["samples"], b["unreachable"], b["refused"]):
        why.append("counts {}/{}/{}->{}/{}/{}".format(a["samples"], a["unreachable"], a["refused"],
                                                    b["samples"], b["unreachable"], b["refused"]))
    if (a["plan_cache"] or "?") != (b["plan_cache"] or "?"):
        why.append("cache {}->{}".format(a["plan_cache"] or "?", b["plan_cache"] or "?"))
    return why


def _moved(a: dict, b: dict, n: int = 3) -> str:
    """The stages that moved most from a to b (wrapped seconds, all processes)."""
    ks = set(a["stages"]) | set(b["stages"])
    dl = [(k, b["stages"].get(k, {}).get("seconds", 0.0) - a["stages"].get(k, {}).get("seconds", 0.0)) for k in ks]
    dl.sort(key=lambda kv: abs(kv[1]), reverse=True)
    return ", ".join("{} {:+.0f}".format(k, v) for k, v in dl[:n] if abs(v) >= 0.5)


def attribution(rows: List[dict]) -> List[dict]:
    by = {r["run"].split("/")[-1]: r for r in rows}
    out = []
    for step, a_name, b_name, note in STEPS:
        a, b = by.get(a_name), by.get(b_name)
        if a is None or b is None or not a.get("wall_min") or not b.get("wall_min"):
            continue
        why = like_for_like(a, b)
        out.append({"step": step, "before": a_name, "after": b_name, "before_min": a["wall_min"],
                    "after_min": b["wall_min"], "delta_min": round(b["wall_min"] - a["wall_min"], 2),
                    "speedup": round(a["wall_min"] / b["wall_min"], 2),
                    "like_for_like": "yes" if not why else "no: " + "; ".join(why) + ("; " + note if note else ""),
                    "moved": _moved(a, b)})
    return out


def worker_studies(rows: List[dict]) -> List[dict]:
    by = {r["run"].split("/")[-1]: r for r in rows}
    out = []
    for title, names in WORKER_STUDIES:
        pts = [(by[n]["workers"], by[n]["wall_min"], by[n]["commit"]) for n in names if n in by]
        if pts:
            out.append({"study": title, "points": pts})
    return out


def _md_table(head, rows) -> List[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return out


def write(out_dir: Path, rows: List[dict]) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: str(r["date"]))
    with open(out_dir / "ledger.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    (out_dir / "ledger.json").write_text(json.dumps(rows, indent=1, default=str))
    md = ["# Performance ledger", "", "{} runs. Wall = whole benchmark process; planning s = the program's own "
          "time; wrapped s = stage-timer seconds summed over parent and workers.".format(len(rows)), ""]
    md += _md_table(["run", "date", "commit", "station", "w", "mode", "procs", "cache", "wall min", "plan s",
                     "samples/unr/ref/err", "top stages (s/calls)"],
                    [[r["run"], str(r["date"])[:16], r["commit"], r["station"], r["workers"], gpu_mode(r),
                      r["gpu_procs"], r["plan_cache"], r["wall_min"], r["planning_s"],
                      "{}/{}/{}/{}".format(r["samples"], r["unreachable"], r["refused"], r["errors"]),
                      r["top_stages"]] for r in rows])
    md += ["", "## Attribution (statue Rough, station round_06)", ""]
    md += _md_table(["step", "before", "after", "min before", "min after", "x", "like-for-like", "stages moved (s)"],
                    [[a["step"], a["before"], a["after"], a["before_min"], a["after_min"], a["speedup"],
                      a["like_for_like"], a["moved"]] for a in attribution(rows)])
    md += ["", "## Worker-count studies (wall min)", ""]
    for s in worker_studies(rows):
        md.append("- {}: ".format(s["study"]) + ", ".join("w{} {} min".format(w, m) for w, m, _ in s["points"]))
    (out_dir / "ledger.md").write_text("\n".join(md) + "\n")


def build(roots, reports=None) -> List[dict]:
    scripts = script_facts(Path(reports)) if reports else []
    return [row_of(f, scripts) for f in find_runs(roots)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out_dir")
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--reports", default=None)
    a = ap.parse_args(argv)
    rows = build(a.roots, a.reports)
    write(Path(a.out_dir), rows)
    print("{} runs -> {}".format(len(rows), a.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
