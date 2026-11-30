# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Release gate for a standalone studio. Unpacks the archive into a fresh folder and runs the program from there.

    python packaging/app_gate.py ARCHIVE.zip|.tar.gz [--exe PATH_INSIDE]     (plain Python, no lithocam needed)

1. `lithocam-studio --selfcheck` : core, Qt3D, numpy, OCP (and tesseract on Windows) import inside the frozen app
2. `lithocam-studio --smoke out.png` with QT_QPA_PLATFORM=offscreen : the studio starts, simulates the demo, saves a PNG
3. THIRD_PARTY/README.txt and LGPL-3.0.txt exist; on Windows every Tesseract DLL and .pyd is listed in INVENTORY.csv
Prints the archive size and the time of each run. Exit 0 only when all pass."""
import os
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path


def run(cmd, env, timeout, cwd):
    t = time.time()
    r = subprocess.run([str(c) for c in cmd], env=env, cwd=str(cwd), timeout=timeout, capture_output=True, text=True)
    return r.returncode, time.time() - t, (r.stdout or "") + (r.stderr or "")


def main() -> int:
    arc = Path(sys.argv[1]).resolve()
    print("archive {} {:.1f} MB".format(arc.name, arc.stat().st_size / 1e6))
    root = Path(tempfile.mkdtemp(prefix="lithocam_gate_"))
    t = time.time()
    if arc.suffix == ".zip":
        zipfile.ZipFile(arc).extractall(root)
    else:
        with tarfile.open(arc) as tf:
            tf.extractall(root)
    print("unpacked in {:.1f} s into {}".format(time.time() - t, root))
    app = next(p for p in root.iterdir() if p.is_dir())
    exe = app / ("lithocam-studio.exe" if sys.platform == "win32" else "lithocam-studio")
    if not exe.is_file():
        print("FAIL no program", exe)
        return 1
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", LITHOCAM_FORCE_CPU="1")
    for k in ("PYTHONPATH", "PYTHONHOME", "LITHOCAM_CORE", "VIRTUAL_ENV"):
        env.pop(k, None)
    work = Path(tempfile.mkdtemp(prefix="lithocam_gate_run_"))
    bad = 0
    code, sec, out = run([exe, "--selfcheck"], env, 300, work)
    print(out.strip())
    print("selfcheck exit {} in {:.1f} s".format(code, sec))
    bad += code != 0
    png = work / "smoke.png"
    code, sec, out = run([exe, "--smoke", png], env, 600, work)
    ok = code == 0 and png.is_file() and png.stat().st_size > 1000
    print("smoke exit {} in {:.1f} s, png {} bytes".format(code, sec, png.stat().st_size if png.is_file() else 0))
    if not ok:
        print(out[-3000:])
    bad += not ok
    for f in ("README.txt", "LGPL-3.0.txt"):
        if not (app / "THIRD_PARTY" / f).is_file():
            print("FAIL missing THIRD_PARTY/" + f)
            bad += 1
    inv = app / "THIRD_PARTY" / "tesseract_libs" / "INVENTORY.csv"
    if inv.is_file():      # Windows build: every Tesseract DLL and .pyd must have an inventory row
        import csv
        listed = {r["file"].split(" (")[0].split("/")[-1] for r in csv.DictReader(open(inv, encoding="utf-8", newline=""))}
        found = [p.name for p in (app / "_internal").rglob("*") if p.suffix in (".dll", ".pyd") and
                 ("tesseract_robotics" in p.parts or "tesseract_robotics.libs" in p.parts)]
        miss = sorted(n for n in found if n not in listed)
        print("tesseract files {}, not in INVENTORY.csv {}".format(len(found), len(miss)))
        if miss:
            print("FAIL not in INVENTORY.csv:", miss[:5])
            bad += 1
    print("GATE", "PASS" if not bad else "FAIL")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
