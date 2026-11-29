# Workflow: a statue on a turntable (large models)

Source: docs/STATUE_MILLING.md, with `examples/statue_turntable.py` as the full example. Status of the method:
implemented and tested on synthetic shapes. It has run in simulation on one statue. It has not been run on a
robot, a controller simulator or stone. No accuracy claim is made before a measured cut.

## 0. Agree the run

- A full statue run takes hours. The coarse IRB 6700 run of 2026-11-15 took 17,564 s. The next finer run is
  estimated at 6 to 8 hours (docs/STATUE_MILLING.md section 10).
- Agree the run with the owner. Run one job at a time, never during another timed run.
- The part is fetched at run time into the user cache (`LITHOCAM_DATA`), checked by SHA-256, and never committed.
- Small check first: `skills/lithocam-operations/examples/ops_statue_small.py` runs the same steps, coarse, on a
  generated figure.

## 1. Cell

The cell is an IRB 6700 or KR120 with a turntable, or a UR10e for small pieces (STATUE_MILLING "Scope on a
UR10e"):

- table `driven` set to `e1` for 5-axis finishing with the table moving per move;
- or `index` per sector on the finishing steps (`table` = `index`, `table_deg`, `sector_deg`).

For the collision model of the statue use `collision_part {"mode": "pieces"}`; it is far faster.

## 2. Programs, in order

| Program | Step | What it does |
|---|---|---|
| WireBlank | `wire_ruled` on the side and front silhouette faces | a two-view blank; frees pieces (operator stops posted) |
| Rough | `statue_rough` per setup (`setups` "table,tilt; ...", `index`, `blank` = the wire blank STL) | Z-level roughing in each setup frame on the stock the earlier setups left; refuses what the holder cannot reach |
| Finish | `statue_finish5` | ball finishing on the mesh in any direction. The axis lies in the collision-free cone. The table is E1 or indexed |
| Detail | `statue_rest` (the tool ladder from the concave-radius map), `statue_trace` (V tool along the valley lines) | rest, pencil and feature lines |

`statue.plan_setups` proposes setups by greedy cover of the face area. It is an estimate before any toolpath; the
coverage that counts is measured from the posted program (`statue.coverage_from_program`, section 9).

## 3. Tooling

- Tooling options for reach: `examples/data/statue_tooling.csv` and `statue.tooling_options`.
- Extension holders go in `tool_extensions` and the step's `extension`.
- The shank and holder are checked against the standing stock.
- Tools in the example library are example sizes. Real tools need the maker's sizes, mass and wet or dry rule.

## 4. Tolerances

Use the tolerance profile (`references/tolerance-budget.md`) so that `chord_tol` and the path simplification
follow from one stated machining tolerance, and the plan does not compute finer than the cell cuts.

## 5. Check and hand over

Do this per program:

1. Run `lc_check.py station STATION PROGRAM`.
2. Save a result with stock (`save_result(..., stock=True, cell_mm=...)`).
3. Report the coverage, the unreachable share and the freed pieces.
4. `examples/replay_gif.py RUN_DIR` builds a frame-by-frame view of the posted programs without screen capture,
   for the owner's review.
5. The owner checks it by eye before anything else.
