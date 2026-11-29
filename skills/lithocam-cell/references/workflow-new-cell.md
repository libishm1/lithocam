# Workflow: a new robot cell (large models)

Use this when the owner adds a cell: a robot already in `cells/`, placed in a new room with a new table,
turntable, spindle or I/O. A robot that is not in `cells/` is a maintainer task (`cells/make_cells.py`, URDF and
SRDF generation). Propose it as a plan; do not write URDFs.

## 1. Collect the facts (ask; never invent)

- **Robot key.** From `api.robots()`.
- **KUKA controller generation.** KR C4 or KR C2.
- **Work frame.** Measured or calibrated (docs/CALIBRATION.md), in metres in the robot base.
- **Block and table.** Block size and position. Table size and height. Floor height in the robot base.
- **Turntable.** Diameter and height. Who turns it (`operator`, `e1` or `io`). Its E1 limits, speed and largest
  step.
- **Spindle or end effector.** Bodies, mass, centre of gravity and collet frame, as an end-effector file. See
  lithocam-end-effectors.
- **Cell wiring.** Spindle start, stop and speed, water, wire motor, tool change. This goes in a copy of
  `cells/<robot>_io.json`, with the PLACEHOLDER label removed only by the owner.
- **Controller line limit.** See lithocam-posts.

Record each fact with its source. Leave unknown values as `null` or PLACEHOLDER, and say so in the report.

## 2. Build the station

1. Start from `skills/lithocam-cell/examples/cell_setup.py` and set its PARAMS.
2. Add the fixtures (`s.station.fixtures`) and the end-effector file (`s.station.end_effector`).
3. Save.
4. Run the reach probe. All five points must be reached with the tool down at the planned height. For a statue
   on a turntable, also probe the tilted setups.

## 3. Prove the cell model, then the process

1. Plan a short move program with collisions (the example does this).
2. Run `lc_check.py station`.
3. Run one real operation from lithocam-operations on a small part in this cell (`ops_milling.py` with
   `--set ROBOT=...`).
4. Post it. The read-back must PASS.
5. Save a result (`save_result`) for the owner's check by eye.

## 4. Controller side (owner)

- Build the dry-run package: `Session.dry_run(path)`, KRL and RAPID only.
- The owner loads it on the controller's simulator, runs it at reduced speed, and records the outcome with
  `Session.record_dry_run`.
- Until then the profile state stays `suggested` or `edited`.

## 5. Report

Give the owner:

- the station path;
- the facts used, with their sources;
- the open placeholders;
- the reach probe;
- the lc_check line;
- the request for a check by eye.

Ask before any change to `cells/` or to shared presets.
