---
name: lithocam-end-effectors
description: >-
  Tools and end effectors in lithocam: the cutter library (CSV), spindle and saw-head presets, and the JSON
  end-effector file (schema lithocam.end_effector/1) for a custom spindle or wire saw on the flange. Use for "add my
  spindle", "custom end effector", "tool library", "which cutter", "mount a bow saw", "tool collides with the
  wrist". Not for: cutting strategy (lithocam-operations).
license: Apache-2.0
---

# lithocam tools and end effectors

Two different things:

- A **tool** is the cutter: a row in the tool library.
- An **end effector** is what is bolted to the flange: a spindle, a saw head or a wire bow. It is described in a
  JSON file.

<!-- shared:safety -->
## Safety (always)

- Collisions on: `simulate(PROGRAM, collisions=True)`.
- Never pass an `allow_*` flag to make a program post. A refusal is a FIX, not an obstacle.
- Post only through `Session.post`. Its read-back must PASS.
- Simulation only. No program goes to a robot until the cell's hardware gate is passed.
- A PASS is not proof of clearance. The owner checks the simulation by eye in the studio.
<!-- /shared -->

## Custom end effector: do this

1. Copy `skills/lithocam-end-effectors/examples/my_spindle.json`. Change the numbers; keep the keys.
2. Run `python skills/lithocam-check/scripts/lc_check.py ee my_tool.json --robot ur10e`.
3. Run `python skills/lithocam-end-effectors/examples/ee_custom.py --set EE_FILE=my_tool.json`. It validates the
   file, self-tests it against the robot, mounts it on a station and plans with collisions.
4. Mount it on a station: `s.station.end_effector = "my_tool.json"`.

## Decision table

| You want | Do |
|---|---|
| list cutters | `s.tools()` or `s.tools("raster")` (id, kind, diameter, operations) |
| your own cutters | a CSV like `examples/data/statue_tools.csv`, then `s.load_tools(csv)` |
| a saw blade | `examples/data/saw_tools.csv` and `s.station.spindle = "ur10e_saw_head"` (or `kr120_saw_head`) |
| a spindle preset | `s.station.spindle = KEY`, keys from `lithocam.studio.spindles.PRESETS` |
| a wire bow | `kind: "wire_saw"` with a `wire` section (guides, travel, diameter) |
| a mass the post needs | `mass.total_kg` and `cog_mm`: ask the owner. Never guess |

## File rules (schema lithocam.end_effector/1)

- Units are mm, deg and kg.
- Frames are `{"xyz", "rpy"}` in the flange frame (tool0).
- Body `role` is `rigid` (checked against everything) or `cutting` (not checked against the part).
- `null` means not stated. lithocam fills in nothing for it.
- A wet-only diamond tool on stone needs a water output in the cell I/O. The coolant is plain water.

## References (large models)

- `references/ee-format.md`: every field, the collision rules, the self test and the tool library columns.
- `references/workflow-custom-ee.md`: from a maker's drawing to a planned program.
