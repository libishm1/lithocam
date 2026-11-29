---
name: lithocam-performance
description: >-
  Speed and GPU switches in lithocam: the optional GPU kernels (Warp, float32), LITHOCAM_FORCE_CPU, worker
  processes, threads, the collision prefilter, the speed-path switches, and how to profile a slow plan without
  changing its answer. Use for "it is slow", "use the GPU", "profile", "workers", "threads", "why does planning
  take so long". Not for: wrong results (lithocam-troubleshooting).
license: Apache-2.0
---

# lithocam performance and GPU switches

Switches change speed, never answers. Each fast path has a CPU reference and an equivalence test. A difference in
the posted program between two settings is a defect to report, not a setting to keep.

<!-- shared:safety -->
## Safety (always)

- Collisions on: `simulate(PROGRAM, collisions=True)`.
- Never pass an `allow_*` flag to make a program post. A refusal is a FIX, not an obstacle.
- Post only through `Session.post`. Its read-back must PASS.
- Simulation only. No program goes to a robot until the cell's hardware gate is passed.
- A PASS is not proof of clearance. The owner checks the simulation by eye in the studio.
<!-- /shared -->

## Do this

Run `python skills/lithocam-performance/examples/perf_switches.py`. It reports the GPU state, then runs the
quickstart twice: with the defaults and on the CPU reference. It requires the two posted programs to be equal.

## Decision table

| You want | Set |
|---|---|
| know if the GPU runs | `python -c "from lithocam import gpu; print(gpu.available(), gpu.why_not())"` |
| CPU only, everywhere | `LITHOCAM_FORCE_CPU=1` |
| stock simulation on the CPU | `LITHOCAM_GPU_STOCK=0` |
| serial planning (no worker processes) | `LITHOCAM_WORKERS=1` |
| fewer threads | `LITHOCAM_THREADS=N` (1 = serial, 0 = all cores) |
| faster statue collision checks | station `collision_part {"mode": "pieces"}` |
| a slow plan explained | `python python/tools/bench_speed.py` (counters) before changing anything |

## Rules

- Never time anything while another timed run or heavy job is going. One benchmark at a time. State the machine
  load with every number.
- Never install packages (Warp, CUDA) yourself. The owner approves installs.
- GPU runs follow the owner's thermal policy (docs/GPU.md "Thermal policy"). Do not change power limits.
- A long statue run is planned with the owner first.

## References (large models)

- `references/switches.md`: every `LITHOCAM_*` switch with its default and what it trades.
- `references/profiling.md`: how to profile a plan and report a speed change.
