---
name: lithocam-operations
description: >-
  Choose and set lithocam machining steps for stone: milling (face, rough_plane, raster, waterline, rest, pencil,
  holes), disc saw (disc_cut, disc_comb, disc_ruled), diamond wire (wire_ruled), statue steps (statue_rough,
  statue_finish5, statue_rest, statue_trace), polishing. Use for "which operation", "mill this", "saw this slab",
  "wire cut", "statue". Not for: cell setup (lithocam-cell), posting (lithocam-posts).
license: Apache-2.0
---

# lithocam operations

Every step has typed parameters with units. `python -m lithocam.studio.api steps` lists them all. Use only steps
with status `done`. `partial` steps work in part. `planned` steps post as comments only.

<!-- shared:safety -->
## Safety (always)

- Collisions on: `simulate(PROGRAM, collisions=True)`.
- Never pass an `allow_*` flag to make a program post. A refusal is a FIX, not an obstacle.
- Post only through `Session.post`. Its read-back must PASS.
- Simulation only. No program goes to a robot until the cell's hardware gate is passed.
- A PASS is not proof of clearance. The owner checks the simulation by eye in the studio.
<!-- /shared -->

## Pick the example

| Job | Example to copy | Key PARAMS |
|---|---|---|
| relief or slab: rough + finish | `examples/ops_milling.py` | ROUGH_STEPDOWN_MM, FINISH_STEPOVER_MM, tools |
| saw an outline, comb a pocket | `examples/ops_disc_saw.py` | OUTLINE, CUT_DEPTH_MM, COMB_REGION, BLADE |
| wire cut ruled faces | `examples/ops_wire.py` | FACES, PIECE_MASS_LIMIT_KG |
| statue finishing (small, coarse) | `examples/ops_statue_small.py` | FINISH_SECTOR_DEG, DIALECT |

Each example plans with collisions, posts, and prints `PASS` or `FIX:`. Then run
`python skills/lithocam-check/scripts/lc_check.py station OUT/<name>.lcs.json`.

## Step rules

- Feed 0 means the tool's feed, then the cutting data for the material. If neither gives a feed, posting is
  refused. Never invent feeds: use the owner's numbers or label them as examples.
- Polygons are text, `x,y; x,y; ...`, in mm in the work frame. Disc outlines go counter-clockwise.
- A wire cut frees pieces. Read `Result.pieces`. The operator stops (wedges, securing, removal) are posted; keep
  them.
- `piece_mass_limit_kg` comes from the cell's lifting means. Ask the owner.
- A full statue is a long run (minutes to hours). Agree it with the owner first.

## Edge detection and selection

Detected edges and faces drive steps through named selections (`selection="NAME"`). See the skill
`lithocam-model` and `references/edge-detection.md`.

## References (large models)

- `references/step-catalog.md`: every step id with category and status (generated from `api.steps()`).
- `references/workflow-statue.md`: statue from wire blank to detail.
- `references/tolerance-budget.md`: one machining tolerance to every compute tolerance.
- `references/edge-detection.md`: the edge-detection backend.
- `references/part-modelling.md`: where parts come from.
