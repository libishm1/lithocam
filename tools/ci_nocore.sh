#!/usr/bin/env bash
# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
#
# CI job `nocore`: the package alone (extra `test` only: pytest, ruckig), no numpy, no core. The test modules that
# need either skip with the reason; everything else must pass. Same script in CI and on a developer machine:
#
#   tools/ci_nocore.sh [VENV_DIR]     with VENV_DIR: make a fresh virtual environment there first
set -eu
cd "$(dirname "$0")/.."
if [ $# -ge 1 ]; then
  python -m venv "$1"
  if [ -x "$1/Scripts/python.exe" ]; then PY="$1/Scripts/python.exe"; else PY="$1/bin/python"; fi
else
  PY=python
fi
"$PY" -m pip install -q -e "python[test]"
mkdir -p junit
"$PY" -m pytest -q -rs --durations=10 -p no:cacheprovider --junitxml=junit/nocore.xml python
