# Platforms

lithocam runs on Windows and Linux. macOS is untested and CPU only. This page lists what runs where, how to build
the C++ core on each system, and how to start the studio.

## Support

| | Windows 10/11 x64 | Linux x64 | macOS (arm64, x64) |
|---|---|---|---|
| Status | supported, the development system | supported, tested on Ubuntu 22.04 (WSL2); the planner on Ubuntu 24.04 (WSL2) | untested (no Mac available); CPU only |
| C++ core + property tests | MSVC 2022 | GCC 11.4 (C++20) | Apple Clang (Xcode command line tools), not built |
| Python module `_lithocam` | `_lithocam.cp3XX-win_amd64.pyd` in `build_py/Release` | `_lithocam.cpython-3XX-x86_64-linux-gnu.so` in `build_py` | `_lithocam.cpython-3XX-darwin.so` in `build_py` (a `.so`, not a `.dylib`) |
| Studio (PySide6, Qt3D) | yes | yes; headless with `--offscreen` | expected to work (PySide6 ships macOS wheels); not run |
| Planner on Tesseract (`robot` extra) | yes, `tesseract-robotics` wheel | yes on glibc 2.39+ (Ubuntu 24.04 or newer; see Tesseract below) | not tested |
| GPU kernels (NVIDIA Warp, optional) | CUDA | CUDA on a native Linux or WSL2 driver | no: the Apple Silicon Warp wheel is CPU-only; the CPU reference runs |
| Thermal guard `tools/gpu_guard.py` | GPU (nvidia-smi), NVMe SSD temperature, System-log disk errors | GPU (nvidia-smi), NVMe temperature from /sys hwmon when present; no disk-error check | no GPU reading; SSD "not available"; no disk-error check |

The CPU code is the reference everywhere. `LITHOCAM_FORCE_CPU=1` keeps every kernel on the CPU.

## Wheels

`pip install lithocam-<version>-<tag>.whl` (from the release page) installs the package with the core built in:
`lithocam._lithocam` and `lithocam._lithocam_meshquery` sit inside the package, so no build step and no
`LITHOCAM_CORE` are needed. Tags: `win_amd64` and `manylinux_2_28_x86_64`, for CPython 3.11, 3.12 and 3.13
(`.github/workflows/wheels.yml`, built with scikit-build-core and cibuildwheel; the Linux wheel carries its own
libgomp). The core search order is `LITHOCAM_CORE` (an override), the bundled module, then `build_py`. The wheel
also bundles `cells/` (robot descriptions). The `manylinux_2_28` Linux wheel is unverified until the first CI run
of `wheels.yml`; a wheel built locally on Ubuntu 22.04 has the tag `manylinux_2_35` and passed the clean-install
check there.
The Windows wheel needs the Microsoft Visual C++ runtime (OpenMP, `vcomp140.dll`), which Python installers provide.
macOS has no wheel.

## Start the studio

All logic is in `python/src/lithocam/launcher.py`. It finds the core, sets `LITHOCAM_CORE` and `PYTHONPATH`, prints
the branch, commit and core path, checks PySide6 (with Qt3D) and numpy, then starts the studio. When something is
missing it prints what to run and exits 2 (no core) or 3 (a Python package is missing).

```text
Windows   lithocam-studio.cmd [--check] [--core DIR] [--offscreen] [studio options]
Linux     ./lithocam-studio.sh [--check] [--core DIR] [--offscreen] [studio options]
macOS     ./lithocam-studio.sh ...                 (same script)
any       python -m lithocam.launcher ...          (with python/src on PYTHONPATH, or after pip install -e python)
any       lithocam-studio ...                      (console script after pip install -e "python[studio]")
```

Python is taken from `LITHOCAM_PYTHON`, else the active virtual environment (`.sh`), else `python3`/`python` on the
path (`.cmd`: `python`, then `py -3`). The core is searched in `LITHOCAM_CORE` (a folder or the module file), then
`build_py/Release` (Visual Studio, Xcode), then `build_py` (Makefiles, Ninja). `--check` prints the diagnosis only.
Studio options (`--robot`, `--smoke OUT.png`, `--record DIR N`, a station `.json`) pass through unchanged.

## Build

### Windows

A Visual Studio 2022 developer prompt, CMake 3.20 or newer:

```bat
python -m pip install nanobind
cmake -S bindings -B build_py -DPython_EXECUTABLE=C:\path\to\python.exe
cmake --build build_py --config Release
cmake -S . -B build && cmake --build build --config Release && ctest --test-dir build -C Release
```

### Linux (Ubuntu 22.04 tested)

Use Python 3.11 or newer on Linux. Python 3.10 ran the suite but aborted at interpreter exit (`none_dealloc`,
cause not found), and the GPU package drops 3.10 in its next release. The Linux workflow tests 3.11 and 3.12.

```sh
sudo apt install build-essential cmake python3-venv python3-dev git \
    libgl1 libegl1 libxkbcommon0 libxkbcommon-x11-0 libfontconfig1 libdbus-1-3 libxcb-cursor0
python3 -m venv ~/venvs/lithocam && . ~/venvs/lithocam/bin/activate
pip install -e "python[test,studio,mesh,gpu,ruled]" nanobind
cmake -S bindings -B build_py -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$(which python)"
cmake --build build_py -j4
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j4 && ctest --test-dir build
./lithocam-studio.sh --check
LITHOCAM_FORCE_CPU=1 QT_QPA_PLATFORM=offscreen pytest -q python
```

`libxcb-cursor0` is needed only for the X11 (xcb) Qt platform since Qt 6.5; offscreen runs do not need it.

### macOS (untested; first steps to try)

```sh
xcode-select --install                     # Apple Clang with C++20
python3 -m venv ~/venvs/lithocam && . ~/venvs/lithocam/bin/activate
pip install cmake -e "python[test,studio,mesh,gpu]" nanobind
cmake -S bindings -B build_py -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$(which python)"
cmake --build build_py -j4
./lithocam-studio.sh --check
LITHOCAM_FORCE_CPU=1 pytest -q python
```

Report what fails. Expected differences: no GPU path (CPU reference instead), no Tesseract planner unless a
`tesseract-robotics` wheel exists for macOS, and `gpu_guard.py` reads no temperatures.

## Tesseract

The planner, robot and collision code import `tesseract_robotics` (the `robot` extra). On Windows it comes from the
`tesseract-robotics` wheel on PyPI. Tests that need it skip when it is missing, so the rest of the suite runs without
it on any system.

The 0.35.0 release on PyPI lists (file names read from the index on 2026-11-21): Windows `win_amd64` for CPython 3.8
to 3.14; Linux `manylinux_2_39` x86_64 and aarch64, which needs glibc 2.39 or newer (Ubuntu 24.04 or newer; Ubuntu
22.04 has glibc 2.35, so pip will not install it there); macOS 15 `arm64` and `x86_64` for CPython 3.12 and newer.
None of these was installed or run on macOS for this page.

Linux planner: the segmentation fault seen on 2026-11-23 in `isStateWaypoint` was a use-after-free in lithocam, not
a fault of the wheel. `lithocam.linkplan` read a waypoint through a temporary (`InstructionPoly_as_MoveInstructionPoly(ins)
.getWaypoint()`): the cast returns an owning copy, `getWaypoint()` a reference into it, and the copy was freed at the
end of the statement. It is fixed (the cast result is held while the waypoint is used) and covered by
`test_linkplan_uaf.py`. The Linux wheel needs glibc 2.39 (Ubuntu 24.04 or newer), so Ubuntu 22.04 still cannot
install it. The Linux planner was tested in Ubuntu 24.04 (WSL2): `test_linkplan.py` 15 passed.

## Continuous integration

The hosted workflow `ci` (`.github/workflows/ci.yml`) runs on every pull request and on every push to `main` and
`integrate-*`. "[skip ci]" in the head commit message skips the run. It uses no secrets. A newer run on the same
branch cancels the older one. A nightly run (03:17 UTC) and `workflow_dispatch` with `tier=2` run every test.

Two tiers. Tier 1 (push, pull request) runs `pytest -m "not slow"`. Tier 2 (nightly) runs every test. The `slow`
marker is put on whole files by `SLOW_FILES` in `python/tests/conftest.py`: `test_meshsim`, `test_ruled`,
`test_ruledmesh`, `test_wiresim`, `test_statue_plan_cache` (about 10 of the 31 minutes of the with-core suite in the
WSL run of 2026-11-23).

| Job | System | What runs |
|---|---|---|
| `nocore` | Ubuntu 3.12, Windows 3.12, Ubuntu 22.04 3.9 | `tools/ci_nocore.sh`: the package with extra `test` only, no numpy, no core. Tests that need either skip with the reason. 0 failures required |
| `core`, 3 shards each | Ubuntu, Windows, Python 3.12 | the core (`_lithocam`, `_lithocam_meshquery`, `_lithocam_meshopt` on meshoptimizer v1.3, built by CMake and nanobind, cached), extras `test,features,ruled,mesh,studio` (Windows also `robot`), `tools/ci_core_tests.sh`. Linux: Xvfb with Mesa software OpenGL, one pytest process per test file. No `robot` extra on Linux (see Tesseract) |
| `cpp` | Ubuntu, Windows | the C++ core and its property tests (`ctest`), build cached |
| `sanitize` | Ubuntu | the same tests built with AddressSanitizer and UndefinedBehaviorSanitizer (`-fno-sanitize-recover=all`) |
| `lean` | Ubuntu | by hand (`extra_jobs`): the Lean proofs build; a `sorry` fails the job |
| `studio_pictures` | Ubuntu | by hand (`extra_jobs`): the studio with its 3D view on Xvfb (xcb, software OpenGL), light and dark, as pictures (artifact) |

The older manual workflows `linux.yml` and `macos.yml` stay as they were; `ci.yml` replaces their jobs.

Local run of job `nocore`: `tools/ci_nocore.sh <new venv dir>`.

The table below measured the previous layout (2 Windows shards, manual run), so it is a guide only. The first run of
this layout has not been measured.

Billed minutes of one full run (2026-11-23, run 45235890667; each job rounded up to a minute, Windows counts double):

| Job | Minutes | Billed |
|---|---|---|
| python_windows shard 0/2 | 27.7 | 56 |
| python_windows shard 1/2 | 18.0 | 36 |
| cpp, Windows | 6.1 | 14 |
| bindings, Windows | 1.4 | 4 |
| python_linux 3.12, three shards | 5.6, 5.9, 8.6 | 21 |
| cpp, Ubuntu | 4.5 | 5 |
| lean | 3.6 | 4 |
| bindings, Ubuntu | 1.1 | 2 |
| python_linux 3.9 | 0.8 | 1 |
| all | | 143 |

pip downloads and the built core are cached (the core by a hash of `bindings/`, `src/` and `include/`), so a second
run spends less; not measured yet.

Settings in the Python jobs: `QT_QPA_PLATFORM=offscreen`, `LITHOCAM_FORCE_CPU=1`, `LITHOCAM_WORKERS=2`,
`LITHOCAM_WORKER_RESERVE_MB=1024` (the runners measured 2 logical CPUs and under 8 GB of memory; the 4 GB desktop
reserve leaves room for no worker). `LITHOCAM_TEST_SHARD=i/n` keeps the test files
whose name has CRC-32 % n == i (`python/tests/conftest.py`); unset, every test runs. On Linux each test file runs in
its own pytest process: the studio tests on software OpenGL grow one process past the runner's memory.

The studio window tests state their own Qt conditions (`python/tests/conftest.py`): no high-DPI scaling, scale 1,
96 dpi, on Windows the system font folder as `QT_QPA_FONTDIR`, and the application font Segoe UI 9 pt (Liberation
Sans where Segoe UI is missing). Measured 2026-11-23: without `QT_QPA_FONTDIR` the offscreen plug-in on Windows finds
no font at all and the studio window asks for 2018 px; with it, 1303 px in Segoe UI. The offscreen screen is
800 x 800 at 96 dpi and scale 1 on Windows and Linux.

The core modules are compiled without floating-point contraction (`-ffp-contract=off` for GCC and Clang,
`bindings/CMakeLists.txt`). GCC 15 on the ubuntu-latest image of that run (Ubuntu 26.04) targets x86-64-v3 (with FMA) by default and then fuses
multiply-adds; four tests that compare the core with numpy bit for bit, or meshoptimizer's result with a bound,
failed until the flag was set (run 45243217216). MSVC does not contract by default.

A test module whose top-level import fails only because an optional package of the extras or the core is absent is
skipped with the reason (`pytest -rs` prints it). A core that `LITHOCAM_CORE` names but that does not load stays an
error.

### Local checks

`python tools/local_ci.py` repeats `python_windows` on this machine: it builds the core from the worktree into a
fresh folder, makes a clean virtual environment with the same extras, sets the same environment, runs the two shards
and prints one table. It takes the benchmark lock the path in the `LITHOCAM_LOCK` environment variable or `--lock` and refuses to start in a
blackout window. `tools/local_ci_linux.sh` does the same for `python_linux` in WSL.

What only a hosted run covers:

- The compiler of the hosted Linux image (GCC 15, x86-64-v3 by default). WSL Ubuntu 22.04 has GCC 11.4 with the
  x86-64 baseline (no FMA), so a contraction difference shows there only with `-march=x86-64-v3`.
- The Linux window system of the runner (Xvfb with Mesa on ubuntu-latest, its fonts).
- The Linux planner wheel: it needs glibc 2.39 (Ubuntu 24.04 or newer); WSL Ubuntu 22.04 has 2.35.
- The windows-latest image itself: its fonts (56 families against 261 on the development machine, measured on the
  runner of that time).

Not covered by CI:

- The GPU kernels. `LITHOCAM_FORCE_CPU=1` and no CUDA device: the GPU tests skip and the CPU reference runs.
- The planner on Tesseract on Linux (known limit above). It runs on Windows.
- Tests that read data outside the repository: the Q-LAB clone (`LITHOCAM_QLAB`), the user cache (statue, bunny),
  scanner E57, G-code and 3MF samples, pretrained weights. Network tests (`LITHOCAM_FETCH=1`) and the URSim test.
  Each skips with its reason.
- Packages in no extra: build123d, scipy, pyclipper, jsonschema, trimesh, pybullet. Their tests skip.
- macOS.
- What the studio looks like. The tests check sizes, states and texts offscreen. `studio_pictures` makes pictures
  for a person to look at; nothing judges them automatically.
- The 3.9 job checks the modules that import without numpy and without the core. It does not run Rhino.

## GPU

`lithocam.gpu` uses NVIDIA Warp when `warp-lang` is installed and `wp.is_cuda_available()` is true; otherwise the
CPU reference runs. Warp's documentation (Warp 1.19.0, nvidia.github.io/warp/stable) states: "The Apple Silicon macOS
wheel is CPU-only", and Linux and Windows wheels "require an NVIDIA R580-series or newer driver and a Turing
(`sm_75`) or newer GPU for CUDA acceleration". See docs/GPU.md for the kernels and the thermal policy.
