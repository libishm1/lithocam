# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Performance switches: report whether the GPU path can run, then plan and post the quickstart relief twice, once
with the default settings and once on the CPU reference path in one process, and compare the posted programs.

    python perf_switches.py
    python perf_switches.py --set REFERENCE_ENV="{'LITHOCAM_FORCE_CPU': '1', 'LITHOCAM_WORKERS': '1'}"

The switches change speed, never results: the posted programs must be equal byte for byte (the station key line aside: it hashes the station's file paths). If they differ, that is
a defect to report, not a setting to keep. Timings here are one small run each, under whatever else the machine is
doing; they are not benchmark numbers. Simulation only.
"""
PARAMS = {
    "CHECK_GPU": True,                 # import Warp and ask for a CUDA device (lithocam.gpu.available, why_not)
    "REFERENCE_ENV": {"LITHOCAM_FORCE_CPU": "1", "LITHOCAM_WORKERS": "1", "LITHOCAM_THREADS": "1"},
    "QUICKSTART_ARGS": ["--set", "GRID=40"],
    "TIMEOUT_S": 240,
    "OUT_DIR": "",
}


def _bootstrap():
    import sys
    from pathlib import Path
    try:
        import lithocam  # noqa: F401
        return
    except ImportError:
        pass
    for p in Path(__file__).resolve().parents:
        if (p / "python" / "src" / "lithocam").is_dir():
            sys.path.insert(0, str(p / "python" / "src"))
            return
    raise SystemExit("FIX: lithocam is not importable: set PYTHONPATH to <lithocam>/python/src")


def _params(defaults):
    import argparse
    import ast
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    out = dict(defaults)
    for kv in ap.parse_args().set:
        k, _, v = kv.partition("=")
        k = k.strip().upper()
        if k not in out:
            raise SystemExit("FIX: unknown parameter {}. Parameters: {}".format(k, ", ".join(out)))
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def main():
    P = _params(PARAMS)
    _bootstrap()
    import os
    import subprocess
    import sys
    import tempfile
    import time
    from pathlib import Path
    import lithocam

    out = Path(P["OUT_DIR"] or tempfile.mkdtemp(prefix="lithocam_perf_"))
    out.mkdir(parents=True, exist_ok=True)
    if P["CHECK_GPU"]:
        try:
            from lithocam import gpu
            print("gpu: available = {}; {}".format(gpu.available(), gpu.why_not() or "ready"))
        except Exception as e:  # noqa: BLE001
            print("gpu: not importable ({}); the CPU reference runs".format(str(e).splitlines()[0][:100]))
    quick = Path(__file__).resolve().parents[2] / "lithocam-quickstart" / "examples" / "relief_quickstart.py"
    if not quick.is_file():
        raise SystemExit("FIX: {} is missing: keep the skills folder whole".format(quick))
    src = str(Path(lithocam.__file__).resolve().parents[1])
    texts, times = {}, {}
    for label, extra in (("default", {}), ("reference", dict(P["REFERENCE_ENV"]))):
        env = dict(os.environ, PYTHONPATH=src + os.pathsep + os.environ.get("PYTHONPATH", ""), **extra)
        d = out / label
        t0 = time.perf_counter()
        cp = subprocess.run([sys.executable, str(quick), "--set", "OUT_DIR=" + str(d)] + list(P["QUICKSTART_ARGS"]),
                            env=env, capture_output=True, text=True, timeout=float(P["TIMEOUT_S"]))
        times[label] = time.perf_counter() - t0
        last = (cp.stdout.strip().splitlines() or [""])[-1]
        if cp.returncode != 0:
            raise SystemExit("FIX: the {} run failed: {}".format(label, (last or cp.stderr.strip()[-300:])))
        progs = sorted(p for p in d.iterdir() if p.stem == "Program1")
        # the station key line names the station's file paths (two folders here), so it is left out of the compare
        texts[label] = [ln for ln in (progs[0].read_bytes() if progs else b"").splitlines()
                        if b"station key" not in ln]
        print("{}: {:.1f} s wall ({})".format(label, times[label], ", ".join(
            "{}={}".format(k, v) for k, v in extra.items()) or "no switches"))
    if texts["default"] != texts["reference"]:
        raise SystemExit("FIX: the posted programs differ between the default and the reference path: report this "
                         "defect with both folders under {}".format(out))
    print("PASS perf_switches: default {:.1f} s, reference {:.1f} s, posted programs equal byte for byte "
          "(station key line aside)".format(times["default"], times["reference"]))


if __name__ == "__main__":
    main()
