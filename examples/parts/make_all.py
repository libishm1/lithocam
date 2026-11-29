# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Build, check, plan and render every part recipe, each step in its own process and environment.

    python make_all.py OUT_DIR [--model-python PY] [--lithocam-python PY] [--recipes a,b] [--no-plan]
                       [--no-collisions] [--no-render]

--model-python runs the recipes, check_step.py and render_part.py (build123d, OCP, Pillow; default
$LITHOCAM_MODEL_PYTHON, else this Python). --lithocam-python runs plan_part.py (the studio environment; default
$LITHOCAM_PYTHON, else this Python). Both get PYTHONPATH = <repo>/python/src. Writes per recipe
<name>.step, .stl, .check.json, (.ruled.json), .lcs.json, .plan.json, .path.npz, .png, and summary.json and
summary.md for all of them.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent.parent / "python" / "src"
RECIPES = ["chamfered_block", "cornice_moulding", "fluted_panel", "sink_tray", "bullnose_tread", "voussoir",
           "hypar_block"]
WIRE = {"voussoir", "hypar_block"}
VIEWS = {"cornice_moulding": (120.0, 35.0), "sink_tray": (-60.0, 50.0), "fluted_panel": (-60.0, 40.0)}   # az, el


def run(py, args, cwd, timeout=3600):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    t0 = time.perf_counter()
    p = subprocess.run([py] + [str(a) for a in args], cwd=str(cwd), env=env, capture_output=True, text=True,
                       timeout=timeout)
    dt = time.perf_counter() - t0
    lines = (p.stdout or "").strip().splitlines() or (p.stderr or "").strip().splitlines() or [""]
    return p.returncode, lines[-1], dt, (p.stdout or "") + (p.stderr or "")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--model-python", default=os.environ.get("LITHOCAM_MODEL_PYTHON", sys.executable))
    ap.add_argument("--lithocam-python", default=os.environ.get("LITHOCAM_PYTHON", sys.executable))
    ap.add_argument("--recipes", default=",".join(RECIPES))
    ap.add_argument("--no-plan", action="store_true")
    ap.add_argument("--no-collisions", action="store_true")
    ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in [r for r in a.recipes.split(",") if r]:
        row = {"recipe": name}
        step = out / (name + ".step")
        rc, last, dt, log = run(a.model_python, [HERE / (name + ".py"), "--out", step], out)
        row.update(build=last, build_s=round(dt, 1), build_ok=rc == 0 and last.startswith("PASS"))
        (out / (name + ".build.log")).write_text(log, encoding="utf-8")
        print(last, flush=True)
        if not row["build_ok"]:
            rows.append(row)
            continue
        chk = [HERE / "check_step.py", step, "--json", out / (name + ".check.json"), "--stl", out / (name + ".stl")]
        if name in WIRE:
            chk += ["--ruled", out / (name + ".ruled.json")]
        rc, last, dt, log = run(a.model_python, chk, out)
        row.update(check=last, check_s=round(dt, 1), check_ok=rc == 0 and last.startswith("PASS"))
        print(last, flush=True)
        if not a.no_plan and row["check_ok"]:
            pl = [HERE / "plan_part.py", name, out / (name + ".stl"), "--out-dir", out]
            if name in WIRE:
                pl += ["--ruled", out / (name + ".ruled.json")]
            if a.no_collisions:
                pl.append("--no-collisions")
            rc, last, dt, log = run(a.lithocam_python, pl, out)
            (out / (name + ".plan.log")).write_text(log, encoding="utf-8")
            row.update(plan=last, plan_s=round(dt, 1), plan_ok=rc == 0 and last.startswith("PASS"))
            print(last, flush=True)
        if not a.no_render:
            b = row["build"].split()
            title = "{}: {} mm, {} faces, {} edges".format(name, b[-3], b[-2], b[-1])
            if row.get("plan"):
                title += "   |   " + row["plan"]
            az, el = VIEWS.get(name, (-60.0, 32.0))
            rn = [HERE / "render_part.py", step, out / (name + ".png"), "--title", title, "--az", az, "--el", el]
            if (out / (name + ".path.npz")).exists() and not a.no_plan:
                rn += ["--path", out / (name + ".path.npz")]
            rc, last, dt, log = run(a.model_python, rn, out)
            row.update(render=last, render_s=round(dt, 1))
        rows.append(row)
    (out / "summary.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    md = ["| recipe | build | build s | check | plan | plan s |", "|---|---|---|---|---|---|"]
    for r in rows:
        md.append("| {} | {} | {} | {} | {} | {} |".format(r["recipe"], r.get("build", ""), r.get("build_s", ""),
                                                         r.get("check", ""), r.get("plan", "-"), r.get("plan_s", "-")))
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    bad = [r["recipe"] for r in rows if not r.get("build_ok") or not r.get("check_ok")
           or (not a.no_plan and not r.get("plan_ok"))]
    print("summary:", out / "summary.md", "failed:", ", ".join(bad) or "none")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
