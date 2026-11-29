# Workflow: part to posted program (large models)

This is the full path from a part file to a controller program. Small models follow `SKILL.md` and the recipes;
this page adds the reasons and the choices.

## 0. Before anything

- Run `lc_check.py env`. It needs lithocam importable, the `_lithocam` C++ core (`LITHOCAM_CORE`, or the repo's
  `build_py/Release`) and `tesseract-robotics`. A missing package is the owner's install. Installs need approval.
- Read the request for a hardware word: "run it on the robot", "send it to the controller". lithocam has no live
  controller link. Every program is for simulation until the cell's hardware gate is passed. Say so, and stop
  there.

## 1. Cell

Choose the robot (`api.robots()`) and set the work frame (`set_work_frame`, metres, robot base).

Cell objects are data on the station: the turntable, a fixed work table, the floor, fixtures, cell I/O, the
spindle preset and an end-effector file. See lithocam-cell.

For KUKA, the controller generation is the owner's fact. Ask for it, then set it with `set_generation`. Never
guess.

## 2. Part and stock

- `load_part`: an STL in mm with z up, or a height-field `.npz` (keys `heights` in mm, `width_mm`, `relief_mm`,
  optional `base_mm`, `height_mm`).
- The stock box follows the part plus `stock_margin`. Set it with `set_stock` for a real block.
- A scanned blank goes through `load_blank`, `fit_blank` and `use_blank` (docs/SCANNED_BLANK.md).

## 3. Program

Steps come from the catalog (`api.steps()`). Each has typed parameters with units (`api.step(kind)`). Order a
program like a shop would:

1. `set_tool`, then `movej` to a safe target.
2. Roughing (`rough_plane`, `statue_rough`, saw comb, wire blank).
3. Finishing (`raster`, `waterline`, `surfacing5`, `statue_finish5`).
4. Rest and pencil steps.
5. `movej` home.

Feeds: a step feed of 0 takes the tool's feed, then the cutting data for the station material. A cutting step
with no feed from any of these is refused at post. Do not invent feeds. Use the owner's numbers, or state that a
value is an example.

## 4. Plan (the planning ladder)

`Session.simulate` expands every step into robot motion (`studio.program.expand`). For each cutting path the
process planner (`studio/planner.py`) builds a ladder graph:

- **Rung.** Each path point is a rung.
- **Nodes.** A rung holds the joint configurations of every candidate pose. Candidates are spins about the
  spindle axis, wire rolls, table angles when the turntable is E1, every IK branch inside the limits, and at
  most two joint wraps.
- **Collision.** With collisions on, each node is also checked collision-free against the cell.
- **Search.** Dynamic programming picks one node per rung. It minimises the summed squared joint steps and keeps
  every step under `max_step`, because a jump would sweep the tool through the part.
- **Breaks.** Where no edge passes, the path breaks and a new run starts. The break is reported in
  `Result.messages`.

There are two backends:

| Backend | When | What it checks |
|---|---|---|
| Tesseract (`collisions=True`) | the default for anything that will be posted | analytic IK branches (UR, OPW), and the cell meshes for collisions: robot links, spindle stack, cutter body, table, turntable, fixtures, floor, part |
| numpy DLS (`collisions=False`) | a quick look at reach only | damped least-squares IK from several seeds, with no collision checks |

Links between cuts are planned and checked too (lift, traverse, plunge). `LITHOCAM_IK=dls` forces the reference
IK everywhere. Use it for equivalence checks only.

## 5. Read the result

- `r.ok` false means fix before anything else. Read `r.issues` first: code, severity, step, message, value and
  limit.
  - `GEN_FAILED`: a step generator raised.
  - `STEP_NOT_READY`: a tool, target, part or stock is missing.
  - `RATE_SKIPPED`: a warning from the rate check.
- `r.unreachable > 0`: the messages name the step. Move the work frame, the setup or the tool. Do not post.
- `r.max_joint_step_deg` is large: look for a wrist flip near a singularity. The saw head and `approach_deg`
  settings exist for this (docs/STUDIO.md "Saw heads").
- `r.collision` says which collision path ran. The same text goes into the program header.
- `r.pieces` (wire): the freed pieces with mass, stability margin and operator stops.

## 6. Post

`Session.post` runs the post gate (docs/POSTPROCESSORS.md "Post gate"). It refuses:

- errors;
- unreachable samples;
- a plan made without collisions;
- a wet-only tool without a water output;
- a stale plan;
- a dialect of another controller;
- an unknown payload on KRL and RAPID;
- a placeholder centre of gravity;
- edited controller limits without a dry run;
- a program over the line limit with no split;
- a failed read-back.

Each refusal is an input to fix. See lithocam-troubleshooting.

## 7. Verify and hand over

1. Run `lc_check.py station STATION PROGRAM`. Expect one PASS line.
2. Save the result (`save_result`) so the studio replays the plan without planning again.
3. Optionally replay the posted file (`Session.replay`) to see what the controller would run.
4. Report to the owner: the station path, the program path, the summary line, the read-back lines, and the
   open points (example feeds, placeholder masses, the unchosen KUKA generation).
5. Ask for the check by eye in the studio. Do not call the program correct before that.

## When to plan, profile and ask

| Situation | Do |
|---|---|
| More than one step, a new cell, or a statue | write a short plan first: steps, tools, the order of setups and the checks. Show it to the owner when the request is vague |
| A run takes longer than about a minute | do not guess. Profile with `python/tools/bench_speed.py` or the counters (`collfield.COUNTS`, `planner.COUNTS`), and read lithocam-performance. Check for a benchmark lock or other heavy jobs before timing anything |
| The same FIX twice in a row | stop and ask. Two failed attempts on one cause means the input or the model of the cell is wrong |
| Any value lithocam marks PLACEHOLDER or example (mass, centre of gravity, E1 limits, line limits, feeds) | ask the owner for the real value. Never fill one in yourself |
| The KUKA generation, a hardware question, or a real controller | ask. These are the owner's facts |
| A clean PASS | still ask for the check by eye. A PASS is not proof of clearance |

## Statue and long runs

A full statue (`examples/statue_turntable.py --fetch OUT`) runs for minutes to hours and writes into a user cache.
Agree it with the owner first. Run one job at a time. Never run it during someone else's timed run. See
`skills/lithocam-operations/references/workflow-statue.md`.
