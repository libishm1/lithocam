# Collision model (large models)

Source: docs/COLLISION.md (sections 1, 1b, 3, 7) and `studio/planner.py`. This page summarises them for an agent.
Read those pages before you change anything in this area.

## Two checks, two precisions

1. **Cutting part against the surface.** This is the CAM kernel's job, at machining tolerance. The drop-cutter
   and path kernels keep the cutter profile on or above the part, and the stock simulation verifies it
   (docs/VERIFICATION.md rows 10 to 14). It is not a collision check.
2. **Bodies that must never touch.** These are checked by Tesseract on the cell meshes (`lithocam.robot.Cell`):
   - the shank above the flutes;
   - the holder, any extension holder, the collet nut and the spindle body;
   - the wrist and arm links;
   - the wire and bow.

   They are checked against the part, the table, the turntable, the fixtures, the floor and the robot itself.

## Bodies attached on tool0

| Link | Bodies | Not checked against |
|---|---|---|
| `spindle` | the spindle stack (`Spindle.solids()`), or the end-effector file's bodies | the mounting links |
| `cutter_body` | the shank from the flute length to the gauge line, the holder, the extension | spindle, mounting links, `cutter_tip` |
| `cutter_tip` | the flutes; a ball at the tip for ball end mills | the part, which the kernel and stock simulation own |

No length is invented. A tool without `flute_length`, `shank_diameter` and its own `stickout` gets no shank body,
and the plan carries a WARNING naming the tool and the missing field. Saws, wires, pads, pens and chisels get no
cutter bodies.

## Coverage rule (owner's rule, docs/COLLISION.md 1b)

No contact, ever, with the table, the turntable, the wire or bow, or the robot itself.
`python/tests/test_collision_coverage.py` tests the pairs.

## Speed without changing answers

- **Distance-field prefilter** (`collfield.py`, `partfield.hpp`). It skips the part pair only where the field
  proves clearance; every other answer is Tesseract's. It is on by default.
  - `LITHOCAM_COLLISION_FIELD=0` turns it off for every station.
  - `Session.set_collision_prefilter(False)` turns it off for one station.

  Use these switches only for equivalence runs.
- **Part models.** A height-field relief becomes convex tiles. An STL with `collision_part {"mode": "pieces"}`
  becomes conservative convex voxel-cell hulls, which is far faster for statues.
- **Pose cache and certificates.** Counters are in `collfield.COUNTS`. `python/tools/bench_speed.py` prints them.

The path that produced a plan is written in four places:

- the program header (`collision check: ...`);
- `Expansion.collision`;
- the result file header;
- `api.Result.collision`.

## Freed pieces (wire)

`lithocam.offcut` cuts each wire face into a voxel model of the stock and labels the components. For each freed
piece it reports:

- volume, and mass when the material has a sourced density;
- centre of mass, support and stability margin;
- tipping direction and fall zone.

The swept samples are checked against the robot capsules and the wire. The wire step posts operator stops:
wedges, securing and removal. None of this replaces the cell's risk assessment (docs/STUDIO.md, "Freed pieces
after a wire cut").

## What a clean collision result does not prove

- That the cell model matches the real cell: positions, sizes, fixtures, cables, hoses and people.
- That the controller follows the same path between targets. Blends and approximation radii cut corners
  (`path_tolerance_mm`).
- Dynamics, deflection and the forces of the cut.

So the owner checks by eye in the studio, and every program stays simulation only until the cell's hardware gate
is passed.
