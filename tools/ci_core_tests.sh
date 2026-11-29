#!/usr/bin/env bash
# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
#
# CI job `core`: the test suite on the built core (LITHOCAM_CORE set by .github/actions/core).
#   tools/ci_core_tests.sh MARKER_EXPR     "not slow" = tier 1 (every push), "" = tier 1 and tier 2 (nightly)
# LITHOCAM_TEST_SHARD=i/n keeps the test files whose name has CRC-32 % n == i (python/tests/conftest.py).
# Linux: one pytest process per test file under Xvfb (the studio tests on software OpenGL grow one process past the
# runner's memory). Elsewhere: one process. Exit 1 when any file failed (exit 5, no tests collected, is fine).
set -u
cd "$(dirname "$0")/.."
M=()
[ -n "${1:-}" ] && M=(-m "$1")
mkdir -p junit
if [ "$(uname -s)" = Linux ]; then
  rc=0
  for f in $(python -c "import glob, os, zlib; i, n = map(int, os.environ.get('LITHOCAM_TEST_SHARD', '0/1').split('/')); print(' '.join(f for f in sorted(glob.glob('python/tests/test_*.py')) if zlib.crc32(os.path.basename(f).encode()) % n == i))"); do
    xvfb-run -a pytest -q -rs -p no:cacheprovider "${M[@]}" --junitxml="junit/$(basename "$f" .py).xml" "$f"
    r=$?
    if [ $r -ne 0 ] && [ $r -ne 5 ]; then rc=1; echo "FILE FAILED: $f (exit $r)"; fi
  done
else
  pytest -q -rs --durations=40 -p no:cacheprovider "${M[@]}" --junitxml=junit/all.xml python
  rc=$?
fi
python -c "
import glob, xml.etree.ElementTree as ET
t = {'tests': 0, 'failures': 0, 'errors': 0, 'skipped': 0}
for f in glob.glob('junit/*.xml'):
    for s in ET.parse(f).iter('testsuite'):
        for k in t: t[k] += int(s.get(k, 0))
print('all files:', t)"
exit $rc
