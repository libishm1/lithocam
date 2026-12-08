---
name: lithocam-quickstart
description: >-
  Plan, check and post a stone relief with lithocam, start to finish, headless. Use when asked to make a robot
  program from a part, mill a relief or slab, "make a toolpath and post it", get started with lithocam, or drive
  lithocam from a prompt. Triggers: quickstart, relief, plan and post, URScript KRL RAPID program, Session.
  Not for: wire, saw or statue details (lithocam-operations), new robot cells (lithocam-cell).
license: Apache-2.0
---

# lithocam quickstart: part to posted program

Work from the repo root. Set `PYTHONPATH=python/src`. First run
`python skills/lithocam-check/scripts/lc_check.py env`.

<!-- shared:safety -->
## Safety (always)

- Collisions on: `simulate(PROGRAM, collisions=True)`.
- Never pass an `allow_*` flag to make a program post. A refusal is a FIX, not an obstacle.
- Post only through `Session.post`. Its read-back must PASS.
- Simulation only. No program goes to a robot until the cell's hardware gate is passed.
- A PASS is not proof of clearance. The owner checks the simulation by eye in the studio.
<!-- /shared -->

## Do this

1. Copy the example: `skills/lithocam-quickstart/examples/relief_quickstart.py`.
2. Change only its `PARAMS`, or pass `--set KEY=VALUE`.
3. Run it. The last line is `PASS ...` or `FIX: ...`.
4. Check the station it wrote:
   `python skills/lithocam-check/scripts/lc_check.py station OUT/relief.lcs.json`
5. Tell the owner the station path. They open it with `python -m lithocam.studio OUT/relief.lcs.json`.

## Decision table

| You want | Change |
|---|---|
| another robot | `ROBOT`: ur10e, kr120, kr480_r3330_mt, kr500_r2830_mt, irb6700 |
| a KUKA program | `KUKA_GENERATION`: ask the owner (KR C4 or KR C2) |
| a finer finish | lower `STEPOVER_MM` |
| your own part | replace `make_relief` with `s.load_part("part.stl")` (mm, z up) |
| out-of-reach samples | set `WORK_XYZ_M` closer to the robot (metres) |
| another tool | an id from `Session.tools("raster")` |

## The API in seven lines

```python
from lithocam.studio import api
s = api.Session("ur10e", material="granite", tool_library="examples/data/temple_relief_tools.csv")
s.load_part("part.stl")
p = s.program("Program1"); p.add("set_tool", tool="B6"); p.add("raster", tool="B6", stepover=4.0, feed=600.0)
r = s.simulate("Program1", collisions=True); print(r.summary())
text = s.post("Program1")            # own dialect, through the gate
s.save("station.lcs.json")
```

Discovery: `python -m lithocam.studio.api steps`, `api.robots()`, `api.dialects()`, `s.tools()`.

## References (large models)

- `references/workflow-part-to-post.md`: the full workflow, with the planning ladder and when to plan, profile or
  ask.
- `references/api-surface.md`: every Session call and CLI command.
- `../RECIPES.md`: every recipe.
