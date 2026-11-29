# Profiling a plan and reporting a speed change (large models)

## Before measuring

- Make sure no other timed run or heavy job is going. On the owner's machine a benchmark lock file marks a timed
  run in progress. Wait for it to clear, and leave your own process tree out of any wait rule.
- Record the machine load (other processes, GPU in use) with every number.
- Prefer a back-to-back A/B in one process, or two runs in a row, over absolute times.

## Where the time goes

1. Counters: `python python/tools/bench_speed.py`. It prints:
   - `planner.COUNTS`: ladder calls, rungs, candidate poses, IK calls, nodes, collision queries;
   - `collfield.COUNTS`: proven, fallback, cache hits, certificates;
   - the C++ field counters.
2. `cProfile` on one `Session.simulate` call of a small station. Rank by cumulative time.
3. The program header and `Result.collision` say which collision path ran (prefilter on or off, part model).

## Usual causes

| Symptom | First thing to check |
|---|---|
| statue steps slow | `collision_part {"mode": "pieces"}` set? Stepover and `chord_tol` finer than the tolerance profile needs (docs/TOLERANCE.md)? |
| many fallback checks | the shank sits close to the stone (expected for rest passes); the prefilter cannot prove clearance there |
| planning far slower with collisions | expected: collision checks dominate. Never turn them off to save time |
| stock simulation slow | the GPU stock switch, the cell size `cell_mm`, `LITHOCAM_FINE_STOCK` |

## Reporting a speed change

The owner's rule: no speed change without a before and after number and an equivalence test. Report:

- the station;
- the switch or patch;
- the times before and after, with the load;
- that the posted programs are equal byte for byte (as `perf_switches.py` checks) or that the existing
  equivalence test passes.

A faster run with a different program is a defect.
