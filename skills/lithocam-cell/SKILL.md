---
name: lithocam-cell
description: >-
  Set up a lithocam robot cell: robot, work frame, stock, work table, floor, fixtures, turntable (operator, E1 or
  PLC), cell I/O, spindle preset, saved station file. Use for "new cell", "move the work frame", "add a
  turntable", "is the block in reach", "which robot", "cell I/O". Triggers: station, work frame, turntable, E1,
  reach, cell_io, fixtures. Not for: tool geometry (lithocam-end-effectors), posting (lithocam-posts).
license: Apache-2.0
---

# lithocam cell and robot setup

Work from the repo root with `PYTHONPATH=python/src`. A cell is data on the station file (`.lcs.json`); the robots
live in `cells/`.

<!-- shared:safety -->
## Safety (always)

- Collisions on: `simulate(PROGRAM, collisions=True)`.
- Never pass an `allow_*` flag to make a program post. A refusal is a FIX, not an obstacle.
- Post only through `Session.post`. Its read-back must PASS.
- Simulation only. No program goes to a robot until the cell's hardware gate is passed.
- A PASS is not proof of clearance. The owner checks the simulation by eye in the studio.
<!-- /shared -->

## Do this

1. Copy `skills/lithocam-cell/examples/cell_setup.py`.
2. Change its `PARAMS`.
3. Run it.
   - It probes reach at the four stock top corners and the centre, with the tool pointing down.
   - It plans the moves with collisions on.
   - It saves `cell.lcs.json`.
4. Run `python skills/lithocam-check/scripts/lc_check.py station OUT/cell.lcs.json`.

## Decision table

| You want | Set |
|---|---|
| robot | `ROBOT`: ur10e (URScript), kr120, kr480_r3330_mt, kr500_r2830_mt (KRL), irb6700 (RAPID) |
| block in reach | `WORK_XYZ_M` (metres, robot base). Move it toward the robot until all 5 probe points are reached |
| block size | `STOCK_MM` x, y, z from the work frame origin |
| part on a rotary table | `TURNTABLE=True`, `TABLE_DRIVEN`: `operator` (program stops), `e1` (KUKA or ABB only), `io` (PLC) |
| table, floor, fixtures as obstacles | `WORK_TABLE`, `FLOOR_Z_MM`; fixtures via `s.station.fixtures` |
| spindle, water, wire outputs | `CELL_IO`: `default` loads `cells/<robot>_io.json` (every port a PLACEHOLDER) |
| KUKA program | `s.set_generation("KR C4")` or `"KR C2"`: ask the owner which controller |

## Rules

- Every size in the examples is an EXAMPLE. Measure the real cell. Placeholder values stay labelled until the owner
  sets them.
- `e1` on a UR10e is refused: a plain UR has no external axis.
- Never edit `cells/*.urdf` by hand. `python cells/make_cells.py` generates them; that is a maintainer job.

## References (large models)

- `references/cell-reference.md`: station fields, the turntable modes and E1 values, cell I/O, spindle presets,
  calibration.
- `references/workflow-new-cell.md`: bringing up a new cell end to end.
