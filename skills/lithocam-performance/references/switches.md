# Environment switches (large models)

Collected from the code and docs on this branch (`grep -r LITHOCAM_ python/src docs`). The default is the shipped
behaviour.

The switches marked "equivalence" exist so a run can be compared with the old path. They must give the same plan
and the same posted text (docs/VERIFICATION.md rows 16 to 19). Use them for comparisons and diagnosis, not to
change an answer.

## Devices and parallelism

| Switch | Default | Effect |
|---|---|---|
| `LITHOCAM_FORCE_CPU` | unset | `1` forces the CPU reference in every GPU entry point. It is read on every call. Per call: `force_cpu=True` |
| `LITHOCAM_GPU_STOCK` | on where a GPU is present | `0` runs the stock simulations on the CPU. The tests set `0` (python/tests/conftest.py) |
| `LITHOCAM_FINE_STOCK` | off | `1` gives a finer statue stock on grids cropped to the regions (docs/GPU.md). `LITHOCAM_FINE_STOCK_MAX_VOXELS` caps it |
| `LITHOCAM_WORKERS` | automatic | `1` runs Generate serially. `n` uses n worker processes. Results are equal for any count |
| `LITHOCAM_WORKER_DEFAULT` | unset | `sp3` restores the older default of min(8, cores - 2) workers |
| `LITHOCAM_WORKER_PRIORITY` | `below` | worker process priority. Timing only |
| `LITHOCAM_THREADS` | 0 (all logical CPUs) | thread count of the C++ batch calls. `1` is serial. Results do not depend on it |

## Planning paths (equivalence)

| Switch | Effect when set to the value shown |
|---|---|
| `LITHOCAM_IK=dls` | damped least-squares IK everywhere, the reference and backup, instead of the analytic solvers |
| `LITHOCAM_IK_CXX=0` | numpy IK reference instead of the C++ kernel |
| `LITHOCAM_SPEC=0` | no speculative 3-axis plans |
| `LITHOCAM_LADDER_BATCH=0` | ladder path nodes checked one by one |
| `LITHOCAM_LADDER_FUSED=0` | ladder forward step in numpy instead of one C++ call |
| `LITHOCAM_LADDER_EXHAUSTIVE=1` | collision-check every wrap variant (slow; for diagnosis) |
| `LITHOCAM_SP2_VECTOR=0` | list code instead of the vectorised wrap variants |
| `LITHOCAM_RATE_PRECHECK=0`, `LITHOCAM_RATE_CXX=0` | rate-check shortcuts off, or the Python loop |
| `LITHOCAM_DEFER_CELL=0` | build the collision cell before the CAM jobs |
| `LITHOCAM_POSE_FAST=0`, `LITHOCAM_TREE_FK=0`, `LITHOCAM_CUT_ARRAYS=0` | older pose reads, FK and cut paths |
| `LITHOCAM_STOCK_FK=sample` | per-sample FK in the stock simulation |
| `LITHOCAM_COLLISION_FIELD=0` | no distance-field prefilter: every check on the full Tesseract scene |
| `LITHOCAM_LINKS=mm` | an older link-planning mode. Read `studio/program.py` before using it |

## Data and paths

| Switch | Effect |
|---|---|
| `LITHOCAM_CORE` | folder of the compiled `_lithocam` module |
| `LITHOCAM_DATA` | user cache for fetched examples (statue, motif corpus). Default: the OS cache folder |
| `LITHOCAM_CELLS` | robot cells folder. Default: the repo's `cells/` |
| `LITHOCAM_POSTS` | extra plug-in post folders (`;` on Windows, `:` elsewhere) |
| `LITHOCAM_EXAMPLES` | the examples folder, as named in station files |
| `LITHOCAM_QUIDDITY` | path of the feature-recognition executable (docs/FEATURES.md) |

## GPU facts (docs/GPU.md)

- The GPU kernels use NVIDIA Warp, in float32:
  - batch FK and IK;
  - Z-map stamping;
  - SDF stock cuts;
  - mesh distance;
  - the LSCM solve.
- The CPU code is the reference and the default except for the stock switch.
- Over-removal (a GPU cut deeper than the reference) has the tight bound, because it could hide a gouge.
- `lithocam.gpu.available()` and `why_not()` report the state.
- Long GPU runs go through `python/tools/gpu_guard.py`, which pauses on temperature and refuses to start after disk
  errors.
