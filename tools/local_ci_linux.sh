#!/usr/bin/env bash
# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
#
# The Linux CI job (python_linux 3.12 in .github/workflows/ci.yml) in WSL: build the core, install the package with
# the same extras in a virtual environment, run the same shards with one pytest process per test file, print the
# same summary. Run it from an exported tree of the commit (tools/local_ci_linux.cmd does that from Windows) or
# from any checkout:
#
#   tools/local_ci_linux.sh [--shards 0/3,1/3,2/3] [--files python/tests/test_a.py ...] [--build-only]
#                           [--march ARCH] [--work DIR] [--max-wait S]
#
# --work DIR   where the venv, the meshoptimizer clone, the build and the core live (default ~/lithocam_ci)
# --march ARCH compile the core for ARCH as well (-march=ARCH; x86-64-v3 is what GCC 15 on the hosted image targets
#              by default)
# --build-only build the core and stop (no lock: nothing is measured)
#
# On a shared machine: with LITHOCAM_LOCK set (a file path; no default) the tests run under that benchmark lock
# (created exclusively, its
# line names the branch, the pid and the start; removed on exit only while it still holds that line) at nice 19, and
# with LITHOCAM_BLACKOUT_START and LITHOCAM_BLACKOUT_END set (ISO local times; no default) the script refuses to
# start inside or within 1.5 h of that blackout (Windows local time under WSL). Exit 0 all passed, 1 a test
# failed, 2 setup failed, 8 blackout, 9 lock not free.
set -u
LOCK="${LITHOCAM_LOCK:-}"                          # no default: unset means no lock
BLACKOUT_START="${LITHOCAM_BLACKOUT_START:-}"      # local time, for example 2026-01-31T06:30; unset: no blackout
BLACKOUT_END="${LITHOCAM_BLACKOUT_END:-}"
EXTRAS="test,features,ruled,mesh,studio"     # as python_linux 3.12 in ci.yml
MESHOPT_TAG="v1.3"
SRC="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$HOME/lithocam_ci"
SHARDS="0/3,1/3,2/3"
FILES=()
BUILD_ONLY=0
MARCH=""
MAX_WAIT=21600
while [ $# -gt 0 ]; do
  case "$1" in
    --shards) SHARDS="$2"; shift 2 ;;
    --files) shift; while [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; do FILES+=("$1"); shift; done ;;
    --build-only) BUILD_ONLY=1; shift ;;
    --march) MARCH="$2"; shift 2 ;;
    --work) WORK="$2"; shift 2 ;;
    --max-wait) MAX_WAIT="$2"; shift 2 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
HEAD_LINE="${LITHOCAM_CI_HEAD:-$(git -C "$SRC" log --oneline -1 2>/dev/null || echo unknown)}"
BRANCH="${LITHOCAM_CI_BRANCH:-$(git -C "$SRC" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)}"

# ---------------------------------------------------------------- blackout (Windows local time)
win_now() {
  /mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe -NoProfile -Command "Get-Date -Format s" \
    2>/dev/null | tr -d '\r'
}
NOW="${LITHOCAM_CI_NOW:-$(win_now)}"
NOW="${NOW:-$(date +%Y-%m-%dT%H:%M:%S)}"
if [ -n "$BLACKOUT_START" ] && [ -n "$BLACKOUT_END" ]; then
python3 - "$NOW" "$BLACKOUT_START" "$BLACKOUT_END" <<'PY' || exit 8
import datetime as d, sys
now, a, b = (d.datetime.fromisoformat(x) for x in sys.argv[1:4])
if a <= now < b or now < a <= now + d.timedelta(hours=1.5):
    print("refused: {} is inside or within 1.5 h of the blackout {} to {}".format(now, a, b))
    sys.exit(1)
PY
fi

# ---------------------------------------------------------------- build the core and the environment
set -e
mkdir -p "$WORK"
export PIP_CONFIG_FILE=/dev/null        # pip takes no index or option from the user's pip config: plain PyPI, as CI
# The Python of the CI job is 3.12. Taken from LITHOCAM_CI_BASE_PYTHON, else a 3.12 under $WORK/python (for example
# `uv python install 3.12` with UV_PYTHON_INSTALL_DIR=$WORK/python), else python3. Python 3.10 aborts in the studio
# tests (none_dealloc, docs/PLATFORMS.md).
BASE="${LITHOCAM_CI_BASE_PYTHON:-$(ls -d "$WORK"/python/cpython-3.12*/bin/python3.12 2>/dev/null | head -1)}"
BASE="${BASE:-python3}"
PYV="$("$BASE" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
PY="$WORK/venv-$PYV/bin/python"
if [ ! -x "$PY" ]; then
  "$BASE" -m venv "$WORK/venv-$PYV"
  "$PY" -m pip install -q --upgrade pip
fi
"$PY" -m pip install -q -e "$SRC/python[$EXTRAS]" nanobind
[ -d "$WORK/meshoptimizer" ] || git clone -q --depth 1 -b "$MESHOPT_TAG" https://github.com/zeux/meshoptimizer "$WORK/meshoptimizer"
BUILD="$WORK/build_py$PYV${MARCH:+_$MARCH}"
CORE="$WORK/core$PYV${MARCH:+_$MARCH}"
echo "$(g++ --version | head -1); target$(g++ -Q --help=target ${MARCH:+-march=$MARCH} | grep -E '^ +-march=' | tr -s ' \t' ' ')"
t0=$(date +%s)
nice -n 19 cmake -S "$SRC/bindings" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$PY" \
  -DLITHOCAM_MESHQUERY=ON -DLITHOCAM_MESHOPT_DIR="$WORK/meshoptimizer" ${MARCH:+-DCMAKE_CXX_FLAGS=-march=$MARCH} >/dev/null
nice -n 19 cmake --build "$BUILD" --parallel 4 >/dev/null
echo "core built in $(( $(date +%s) - t0 )) s"
rm -rf "$CORE"; mkdir -p "$CORE"
cp "$BUILD"/_lithocam*.so "$CORE"/
"$PY" "$SRC/bindings/test_bindings.py" "$CORE"
set +e
[ "$BUILD_ONLY" = 1 ] && exit 0

# ---------------------------------------------------------------- the lock
if [ -n "$LOCK" ]; then
LINE="$BRANCH pid=$$ started=$NOW local_ci_linux"
waited=0
until ( set -o noclobber; echo "$LINE" > "$LOCK" ) 2>/dev/null; do
  if [ "$waited" -ge "$MAX_WAIT" ]; then echo "lock not free after $waited s; nothing was run"; exit 9; fi
  echo "lock held ($(cat "$LOCK" 2>/dev/null)), waiting"; sleep 30; waited=$((waited + 30))
done
release() { [ "$(cat "$LOCK" 2>/dev/null)" = "$LINE" ] && rm -f "$LOCK"; }
trap release EXIT
echo "lock: $LINE"
else
echo "lock: none (LITHOCAM_LOCK is not set)"
fi

# ---------------------------------------------------------------- the shards, as python_linux in ci.yml
export QT_QPA_PLATFORM=offscreen LITHOCAM_FORCE_CPU=1 LITHOCAM_WORKERS=2 LITHOCAM_WORKER_RESERVE_MB=1024
export LITHOCAM_CORE="$CORE"
unset PYTHONPATH QT_QPA_FONTDIR QT3D_RENDERER QSG_RHI_BACKEND
X=""
if command -v xvfb-run >/dev/null; then X="xvfb-run -a"; elif [ -z "${DISPLAY:-}" ]; then
  echo "no xvfb-run and no DISPLAY: the studio tests need an X display for Qt3D"; exit 2
fi
# No core dumps: WSL pipes every dump to its crash collector on the Windows drive, and no size limit applies to a pipe
# (one studio crash wrote 15.6 GB on 2026-11-24). PR_SET_DUMPABLE 0, set inside the pytest process, stops them.
PYTEST=("$PY" -c "import ctypes, runpy, sys; ctypes.CDLL(None).prctl(4, 0, 0, 0, 0); sys.argv[0] = 'pytest'; runpy.run_module('pytest', run_name='__main__', alter_sys=True)")
ulimit -c 0
OUT="$WORK/junit"; rm -rf "$OUT"; mkdir -p "$OUT"
cd "$SRC"
rc=0
T0=$(date +%s)
IFS=',' read -ra SH <<< "$SHARDS"
for shard in "${SH[@]}"; do
  if [ ${#FILES[@]} -gt 0 ]; then list=("${FILES[@]}"); else
    mapfile -t list < <(LITHOCAM_TEST_SHARD="$shard" "$PY" -c "import glob, os, zlib; i, n = map(int, os.environ['LITHOCAM_TEST_SHARD'].split('/')); print('\n'.join(f for f in sorted(glob.glob('python/tests/test_*.py')) if zlib.crc32(os.path.basename(f).encode()) % n == i))")
  fi
  for f in "${list[@]}"; do
    LITHOCAM_TEST_SHARD="$shard" nice -n 19 $X "${PYTEST[@]}" -rs -p no:cacheprovider \
      --junitxml="$OUT/$(echo "$shard" | tr / of)_$(basename "$f" .py).xml" "$f"
    r=$?
    if [ $r -ne 0 ] && [ $r -ne 5 ]; then rc=1; echo "FILE FAILED: $f (exit $r)"; fi
  done
done
"$PY" - "$OUT" <<'PY'
import glob, os, sys, xml.etree.ElementTree as ET
rows = {}
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.xml"))):
    shard = os.path.basename(f).split("_")[0].replace("of", "/")
    t = rows.setdefault(shard, {"tests": 0, "failures": 0, "errors": 0, "skipped": 0, "time": 0.0, "failed": []})
    for s in ET.parse(f).iter("testsuite"):
        for k in ("tests", "failures", "errors", "skipped"):
            t[k] += int(s.get(k, 0))
        t["time"] += float(s.get("time", 0.0))
    for tc in ET.parse(f).iter("testcase"):
        if tc.find("failure") is not None or tc.find("error") is not None:
            t["failed"].append("{}::{}".format(tc.get("classname"), tc.get("name")))
print("\n| shard | tests | failures | errors | skipped | time s |\n|---|---|---|---|---|---|")
tot = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
for shard, t in rows.items():
    print("| {} | {} | {} | {} | {} | {:.0f} |".format(shard, t["tests"], t["failures"], t["errors"], t["skipped"], t["time"]))
    for k in tot:
        tot[k] += t[k]
print("all files:", tot)
for shard, t in rows.items():
    for n in t["failed"]:
        print("FAILED ({}) {}".format(shard, n))
PY
echo "wall time $(( $(date +%s) - T0 )) s; head $HEAD_LINE"
exit $rc
