# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The Windows CI jobs on this machine: build the core from this worktree into a fresh folder, make a clean virtual
environment with the CI extras, set the CI environment, run the CI shards, print one summary table.

    python tools/local_ci.py [--out DIR] [--shards 0/2,1/2] [--files python/tests/test_x.py ...]
                             [--python PY] [--core DIR] [--meshopt DIR] [--max-wait S]

Mirrors `python_windows` in .github/workflows/ci.yml: extras test,features,ruled,robot,mesh,studio; QT_QPA_PLATFORM
offscreen, LITHOCAM_FORCE_CPU=1, LITHOCAM_WORKERS=2, LITHOCAM_WORKER_RESERVE_MB=1024, LITHOCAM_TEST_SHARD per shard;
the Qt screen, scale, DPI and font conditions come from python/tests/conftest.py, as in CI. Each shard is one pytest
process with its own junit file. What only a hosted Linux run covers: docs/PLATFORMS.md, Continuous integration.

The machine is shared. The script takes the benchmark lock (LOCK: created exclusively, its line names the branch,
the pid and the start; removed in a finally only while it still holds that line), waits for it up to --max-wait
seconds (exit 9 when it stays held), and refuses to start inside a blackout window (BLACKOUTS; exit 8).

--python PY reuses an environment and --core DIR a built core (no venv, no build): for checking the script's parts.
--files runs those test files instead of the whole suite, still once per shard.
Exit 0 when every shard passed, 1 when a test failed, 8 blackout, 9 lock not free, 2 a setup step failed.
"""
from __future__ import annotations

import argparse
import datetime
import os
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LOCK = Path(os.environ["LITHOCAM_LOCK"]) if os.environ.get("LITHOCAM_LOCK") else None   # no default; set LITHOCAM_LOCK or --lock
# local times when nothing of ours may run on this machine (owner's schedule)
BLACKOUTS = []
EXTRAS = "test,features,ruled,robot,mesh,studio"           # as python_windows in ci.yml
CI_ENV = {"QT_QPA_PLATFORM": "offscreen", "LITHOCAM_FORCE_CPU": "1", "LITHOCAM_WORKERS": "2",
          "LITHOCAM_WORKER_RESERVE_MB": "1024"}
DROP_ENV = ("QT3D_RENDERER", "QSG_RHI_BACKEND", "QT_QPA_FONTDIR", "QT_SCALE_FACTOR", "QT_FONT_DPI",
            "QT_ENABLE_HIGHDPI_SCALING", "LITHOCAM_TEST_SHARD", "PYTHONPATH")   # the conftest and CI set these
MESHOPT_TAG = "v1.3"


def in_blackout(now: datetime.datetime) -> bool:
    return any(a <= now < b for a, b in BLACKOUTS)


def blackout_ahead(now: datetime.datetime, hours: float) -> bool:
    """A blackout starts within `hours` of now: the run would still be going."""
    return any(now < a <= now + datetime.timedelta(hours=hours) for a, _ in BLACKOUTS)


def branch() -> str:
    r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or "?"


def take_lock(lock: Path, line: str, max_wait: float, say=print) -> bool:
    t0 = time.time()
    while True:
        try:
            with open(lock, "x", encoding="utf-8") as f:
                f.write(line + "\n")
            return True
        except FileExistsError:
            if time.time() - t0 >= max_wait:
                return False
            try:
                holder = lock.read_text(encoding="utf-8").strip()
            except OSError:
                holder = "?"
            say("lock held ({}), waiting".format(holder))
            time.sleep(min(30.0, max(1.0, max_wait / 10)))


def release_lock(lock: Path, line: str) -> None:
    try:
        if lock.exists() and lock.read_text(encoding="utf-8").strip() == line:
            lock.unlink()
    except OSError:
        pass


def run(cmd, **kw) -> None:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def make_venv(out: Path) -> Path:
    venv = out / "venv"
    run([sys.executable, "-m", "venv", "--clear", venv])
    py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    run([py, "-m", "pip", "install", "--upgrade", "pip"])
    run([py, "-m", "pip", "install", "-e", "{}[{}]".format(REPO / "python", EXTRAS), "nanobind"])
    return py


def build_core(py: Path, out: Path, meshopt: Path | None) -> Path:
    if meshopt is None:
        meshopt = out / "meshoptimizer"
        if not meshopt.is_dir():
            run(["git", "clone", "--depth", "1", "-b", MESHOPT_TAG, "https://github.com/zeux/meshoptimizer", meshopt])
    build = out / "build_py"
    run(["cmake", "-S", REPO / "bindings", "-B", build, "-DCMAKE_BUILD_TYPE=Release",
         "-DPython_EXECUTABLE={}".format(Path(py).as_posix()), "-DLITHOCAM_MESHQUERY=ON",
         "-DLITHOCAM_MESHOPT_DIR={}".format(Path(meshopt).as_posix())])
    run(["cmake", "--build", build, "--config", "Release", "--parallel", str(max(1, (os.cpu_count() or 2) // 2))])
    core = out / "core"
    core.mkdir(exist_ok=True)
    for f in list(build.glob("_lithocam*.pyd")) + list(build.glob("Release/_lithocam*.pyd")) + \
            list(build.glob("_lithocam*.so")):
        (core / f.name).write_bytes(f.read_bytes())
    run([py, REPO / "bindings" / "test_bindings.py", core])
    return core


def ci_env(core: Path, shard: str) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in DROP_ENV}
    env.update(CI_ENV)
    env["LITHOCAM_CORE"] = str(core)
    env["LITHOCAM_TEST_SHARD"] = shard
    return env


def junit_counts(path: Path) -> dict:
    t = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0, "time": 0.0, "failed": []}
    if not path.is_file():
        return t
    for s in ET.parse(path).iter("testsuite"):
        for k in ("tests", "failures", "errors", "skipped"):
            t[k] += int(s.get(k, 0))
        t["time"] += float(s.get("time", 0.0))
    for tc in ET.parse(path).iter("testcase"):
        if tc.find("failure") is not None or tc.find("error") is not None:
            t["failed"].append("{}::{}".format(tc.get("classname"), tc.get("name")))
    return t


def table(rows) -> str:
    head = "| shard | tests | failures | errors | skipped | time s | exit |"
    out = [head, "|---|---|---|---|---|---|---|"]
    tot = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0, "time": 0.0}
    for shard, c, code in rows:
        out.append("| {} | {} | {} | {} | {} | {:.0f} | {} |".format(shard, c["tests"], c["failures"], c["errors"],
                                                                  c["skipped"], c["time"], code))
        for k in tot:
            tot[k] += c[k]
    out.append("| all | {} | {} | {} | {} | {:.0f} | |".format(tot["tests"], tot["failures"], tot["errors"],
                                                             tot["skipped"], tot["time"]))
    for shard, c, _ in rows:
        out += ["FAILED ({}) {}".format(shard, n) for n in c["failed"]]
    return "\n".join(out)


def run_shards(py: Path, core: Path, shards, files, out: Path):
    rows = []
    for shard in shards:
        junit = out / "junit_{}.xml".format(shard.replace("/", "of"))
        cmd = [str(py), "-m", "pytest", "-rs", "-p", "no:cacheprovider", "--junitxml", str(junit)]
        cmd += [str(REPO / f) for f in files] if files else [str(REPO / "python")]
        print("+ shard {}: {}".format(shard, " ".join(cmd)), flush=True)
        code = subprocess.run(cmd, cwd=str(REPO), env=ci_env(core, shard)).returncode
        rows.append((shard, junit_counts(junit), code))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=None, help="work folder (default: a new folder under the temp dir)")
    ap.add_argument("--shards", default="0/2,1/2")
    ap.add_argument("--files", nargs="*", default=[], help="test files relative to the repo root")
    ap.add_argument("--python", type=Path, default=None, help="reuse this Python (no venv)")
    ap.add_argument("--core", type=Path, default=None, help="reuse this core folder (no build)")
    ap.add_argument("--meshopt", type=Path, default=None, help="a meshoptimizer v1.3 source tree (else cloned)")
    ap.add_argument("--max-wait", type=float, default=6 * 3600, help="seconds to wait for the lock")
    ap.add_argument("--lock", type=Path, default=LOCK, help="benchmark lock file (default: env LITHOCAM_LOCK; none means no lock)")
    ap.add_argument("--now", default=None, help=argparse.SUPPRESS)                       # for checking this script
    a = ap.parse_args(argv)
    now = datetime.datetime.fromisoformat(a.now) if a.now else datetime.datetime.now()
    if in_blackout(now) or blackout_ahead(now, 1.5):
        print("refused: {} is inside or within 1.5 h of a blackout {}".format(now.isoformat(timespec="minutes"),
                                                                            BLACKOUTS))
        return 8
    out = a.out or Path(tempfile.mkdtemp(prefix="lithocam_local_ci_"))
    out.mkdir(parents=True, exist_ok=True)
    line = "{} pid={} started={} local_ci".format(branch(), os.getpid(), now.isoformat(timespec="seconds"))
    if a.lock is not None and not take_lock(a.lock, line, a.max_wait):
        print("lock not free after {:.0f} s; nothing was run".format(a.max_wait))
        return 9
    t0 = time.time()
    try:
        print("lock: {}\nworktree: {}\nwork folder: {}".format(line, REPO, out), flush=True)
        try:
            py = a.python or make_venv(out)
            core = a.core or build_core(py, out, a.meshopt)
        except (subprocess.CalledProcessError, OSError) as e:
            print("setup failed: {}".format(e))
            return 2
        rows = run_shards(py, core, [s.strip() for s in a.shards.split(",") if s.strip()], a.files, out)
        print("\n" + table(rows))
        print("\nwall time {:.0f} s; head {}".format(time.time() - t0, subprocess.run(
            ["git", "-C", str(REPO), "log", "--oneline", "-1"], capture_output=True, text=True).stdout.strip()))
        return 0 if all(code in (0, 5) for _, _, code in rows) else 1    # 5: no test of the files in a shard
    finally:
        if a.lock is not None:
            release_lock(a.lock, line)


if __name__ == "__main__":
    sys.exit(main())
