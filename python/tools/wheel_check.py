# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Clean-install check of an installed lithocam wheel (run it with the wheel's Python, from any folder):

    python wheel_check.py [--keep DIR]

1. imports lithocam, lithocam._lithocam and lithocam._lithocam_meshquery (isolated mode, so no source tree shadows them);
2. runs `python -m lithocam.studio --smoke out.png` with QT_QPA_PLATFORM=offscreen (needs the `studio` extra);
3. runs a pytest subset that needs the core, from a copy of python/tests outside the source tree (the repo's pytest
   configuration puts python/src on the path, which would test the source and not the wheel).
Exit code 0 only when all three pass."""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# tests that need the compiled core and no files outside the package
SUBSET = ["test_core_present.py", "test_batch_kernels.py", "test_guard_meshquery.py", "test_bad_input_core.py"]
DESELECT = []


def run(cmd, cwd, env=None, timeout=1800):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], cwd=str(cwd), env=env, timeout=timeout).returncode


def main() -> int:
    tests = Path(__file__).resolve().parents[1] / "tests"
    work = Path(tempfile.mkdtemp(prefix="lithocam_wheel_check_"))
    try:
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
        env.pop("PYTHONPATH", None)
        code = ("import lithocam, lithocam._lithocam as m, lithocam._lithocam_meshquery as q; "
                "print('import ok', lithocam.__version__, m.__file__)")
        if run([sys.executable, "-I", "-c", code], work, env):
            return 1
        out = work / "smoke.png"
        if run([sys.executable, "-m", "lithocam.studio", "--smoke", out], work, env, timeout=600) or not out.is_file():
            print("studio smoke FAILED")
            return 2
        print("smoke ok", out.stat().st_size, "bytes")
        copy = work / "tests"
        shutil.copytree(tests, copy, ignore=shutil.ignore_patterns("__pycache__"))
        cmd = [sys.executable, "-m", "pytest", "-c", os.devnull, "--rootdir", copy, "-p", "no:cacheprovider", "-q",
               "-m", "not slow"] + [SUBSET[i] for i in range(len(SUBSET))]
        for d in DESELECT:
            cmd += ["--deselect", d]
        if run(cmd, copy, env):
            return 3
        return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
