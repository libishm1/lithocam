# Slab workflow of the bridge saw

Date: 2026-11-28
Status: implemented and tested in Python (stage B of the bridge saw design). Simulation only. No program from this
module ran on a control or a machine. Nothing here claims to match a real machine or the practice of a shop. Every
value in the example job and in the example machine file is an EXAMPLE placeholder (docs/MACHINES.md).

`lithocam.slabplan` takes parts laid on a slab and plans the saw cuts that free them on a 5-axis bridge saw: the
layout and its checks, the cuts, their order, the pieces each cut frees, the posted program and its two read-backs.
The cuts themselves, the head angles, the post and the read-backs are those of `lithocam.bridgesaw`
(docs/BRIDGE_SAW.md). The module needs numpy. Three optional packages are imported on demand and never installed by
the module: manifold3d (the freed pieces), pyclipper (nesting) and PySide6 (the picture).

**The cut order, the shared kerf, the freed-piece rule, the plunge and the overcut are named heuristics.** The
reading of 2026-11-28 looked for public rules on cut order, plunge, overcut at inside corners, stop-short and how
shops keep parts from shifting, and found none (READING A5). The rules in section 10 are the project's own, each
with a name. They are not trade practice. **A fabricator's review is pending.** Until then a plan from this module
is a study object.

## 1. Frames, units and values

Lengths are mm and angles are degrees. The slab and the placed parts are 2D outlines in the work frame of the
machine chain: the slab plane is xy, z is up, the slab top is at z = `Slab.top_z`. Every outline is
counter-clockwise and simple. Edge k of an outline runs from vertex k to vertex k + 1.

No value has a default, and the code holds no physical number of a machine, a blade or a stone. A field that is
missing or `None` is refused with `value_unset`. A value that is NaN, infinite, a bool or a text where a number
belongs is refused with `value_not_finite`. A finite value outside its range is refused with `value_out_of_range`
(the code of `lithocam.bridgesaw`): a thickness that is not positive, a negative bed depth or corner radius, a
quantity below 1 or not whole, an outline with fewer than three points, a clockwise outline, a zero-length edge, a
collinear vertex, two edges that cross, a cutout that is not inside its part, an unknown cutout kind or policy. An
edge bevel above 75 degrees is `tilt_limit`, the cap of `lithocam.discsaw`.

## 2. Data model

| Class | Fields |
|---|---|
| `Slab` | `outline`; `thickness`; `top_z`, the height of the top face; `material`, a name that no rule reads; `defects`, outlines of regions no part may lie on or touch (may be an empty list); `bed_depth`, how deep the bed under the slab may be cut |
| `PartSpec` | `id`; `outline` in the part's own frame; `edge_bevels`, one angle per edge, 0 for a vertical edge; `cutouts` (may be empty); `quantity` |
| `Cutout` | `outline` with sharp corners, in the part's frame; `kind`, only `sink`; `corner_radius` of the convex corners, 0 for sharp |
| `Placement` | `part_id`, `x`, `y`, `rot_deg`: the copy lies at R(rot_deg) p + (x, y) |
| `Layout` | `slab`, `parts`, `placements` (one per copy), `gap` (the spacing of a nest, else `None`) |
| `SlabCut` | `id`; `kind` (`shared`, `edge`, `mitre`, `cutout`); `a`, `b`, the cut line at the slab top; `side`; `bevel`; `serves`, the part edges the cut makes; `passes`, one `discsaw.Cut` per step pass; `ends`, the state and lengths of end `a` and end `b`; `edge_to_edge`; `footprint`; `axis`, the machine values of each pass |
| `Remainder` | from `lithocam.bridgesaw`: `cut_id`, `part_id`, `vertex`, `kind`, `length_mm` at the bottom, `top_mm` at the slab top, `depth_mm`, `end` |
| `SlabPlan` | `layout`, `cuts` in the order they are made, `remainders`, `freed`, `refusals`, `warnings`, and what it was planned with: `blade`, `rules`, `policy`, `machine` |

An edge bevel follows `lithocam.discsaw`: positive leans the cut face to the waste going down, negative undercuts
the part. A copy of a part with quantity 1 is named by the part id. A part with a higher quantity is named `id#1`,
`id#2`, ... in the order of its placements; a part id may not hold a `#`. Rotations by multiples of 90 degrees are
exact.

`SlabCut.footprint` holds two rectangles, the kerf strip at the slab top: `top` over the length where the blade
touches the slab top, `bottom` over the shorter length that is cut through at the underside. The freed pieces use
`bottom`. The test whether a cut runs through a piece uses `top`.

## 3. Layout

```python
from lithocam import slabplan as sp

layout = sp.layout(slab, parts, placements)             # placements given by the caller
layout = sp.layout(slab, parts, gap=10.0, nest=True)    # nested by lithocam.stoneplan.nest.pack; needs pyclipper
refusals = sp.validate_layout(layout, blade.kerf)       # [] when the layout holds
```

Explicit placements name every copy: a part with quantity n appears n times. With `nest=True` the gap must be given;
it is the spacing between the parts and to the slab edge and the defects. The cutouts of a part are not used as
nesting room. **Without pyclipper `nest=True` is refused with `nest_not_available`. Nothing falls back to another
placement.** A part the nest finds no place for is `part_outside_slab`.

`validate_layout` returns a list of typed refusals:

| Code | When |
|---|---|
| `part_outside_slab` | A part leaves the slab outline. A part edge on the slab outline is inside |
| `parts_overlap` | Two parts overlap |
| `part_on_defect` | A part overlaps or touches a defect of the slab. Touching counts: a defect outline is an estimate |
| `kerf_wider_than_gap` | Two facing edges, or two parts that touch, are closer than the kerf needs |

Two edges face each other when their outward normals oppose, one projects onto the other over a positive length and
lies in front of it. The gap is the least distance over that stretch. For two vertical edges the gap must be at
least the kerf. For bevelled edges with the bevels a and b on a slab of thickness t it must be at least

    max(kerf / cos a, kerf / cos b) + t * max(0, tan a + tan b)

which is the widest kerf at the top plus what the two leaning faces take at the underside.

The tests are numpy tests: crossing edges, and vertices, edge midpoints and one interior point of each outline
against the other. With manifold3d the areas of the 2D booleans are tested as well. Without manifold3d a plan is
refused anyway (section 5).

## 4. Cuts

`sp.cuts(layout, blade, rules)` returns the cuts and the remainders, part by part in the order of the placements,
the cutouts of a part before its outline. Cut numbers start at 1.

- **Shared kerf.** Two facing vertical edges exactly one kerf apart (within 1e-6 mm) share one cut on the middle
  line, `side` `centre`. Edges joined this way along one line form one cut over their whole extent. A nested layout
  is spaced by "at least the gap" on a 1e-5 grid, so it shares cuts only where the measured gap is the kerf.
- **Own cut.** Every other edge gets its own cut with the kerf on the waste side, `side` `right`. Every part of the
  layout is a keep-out body of every outline cut, with its bevels.
- **Mitre.** A bevelled edge becomes a `mitre_cut`. A bevelled edge never shares a cut.
- **Slab edge.** A vertical part edge that lies on the slab outline gets no cut. The plan warns
  (`slab_edge_is_part_edge`). A bevelled edge on the slab outline is cut.
- **Sink cutout.** Each side of the cutout gets a straight cut with the kerf inside the cutout, `side` `left`. The
  keep-out body is the stone around the cutout (`solid: "outside"` of `lithocam.bridgesaw`). Every corner stops
  short, so each cut end leaves a `stop_short` remainder: two per corner, one from each side. A corner radius
  cannot be sawn. The cuts then run between the tangent points, and each rounded corner is listed as a
  `corner_radius` remainder whose length is the arc length. The radius applies to the convex corners of the cutout;
  a reflex corner stays sharp. The arc is drawn with chords of at most 7.5 degrees that lie inside the true arc, so
  the stone is never underestimated.

Remainders. Every piece of stone the saw leaves for a follow-up tool is a `Remainder`, and every one is in
`SlabPlan.remainders`, in `SlabPlan.to_dict()` and in `SlabPlan.summary()`. A cut end that stops at a body leaves
(docs/BRIDGE_SAW.md, section 4)

    length = e(d) - e(d - h_b) + corner_clearance

at the bottom. A body one gap g beyond the end of the cut line leaves that length less g. This is why a T-junction
leaves a remainder: a cut that ends one kerf before a neighbour cannot reach the underside at its end without
sawing into the neighbour. Parts that meet at such junctions stay joined by their remainders until a follow-up
tool frees them.

A cut that the blade cannot make is a typed refusal of `lithocam.bridgesaw` with the cut it belongs to in its
detail: `blade_runout_exceeds_edge` (an edge or a cutout side too short for the blade between two bodies),
`blade_depth_limit`, `bed_too_thin`, `blade_overcut`. `rules.bed_depth` above `slab.bed_depth` is `bed_too_thin`.

## 5. Order and freed pieces

`sp.order(cuts, layout, policy)` orders the cuts by a named policy:

- `guillotine_first`: the cuts that run from slab edge to slab edge first, the longest first. Then part by part,
  the cutouts of a part before its outline. The next part is the one with the least travel from where the blade
  stands, then the least head turn, then the order of the placements. The cuts inside a part follow the same rule.
  A shared cut is made with the first of its parts. A cut runs edge to edge when it has no remainder and its
  through-cut length covers the slab along its kerf strip. The planner does not lengthen a cut to make it one.
- `given`: the caller's order (`plan(..., given_order=[...])`, the numbers of the cuts that `cuts` returns), or
  without one the order of the list as built.

Freed pieces. After each cut the slab less the `bottom` footprints of the cuts made so far is split into pieces by
2D booleans (manifold3d `CrossSection`). Once the slab is in two or more pieces:

- a piece that holds parts whose outline cuts are all made is a freed **part**. It may still hang on a remainder
  and carry waste;
- a piece that holds no part is freed **waste**;
- a piece that holds a part with outline cuts still to come is stock and is not listed.

A later cut whose `top` footprint runs through a freed part is refused with `loose_piece_cut`: a loose piece would
be sawn. This is what happens when the outline of a part is cut before its sink. A later cut through freed waste is
a warning (`freed_waste_cut`); `to_records(..., operator_stops=True)` then adds an operator stop before that cut.

**Without manifold3d the freed pieces cannot be checked and the plan is refused with `freed_not_checked`. It is
never passed.**

A known limit of `guillotine_first`: when the edge-to-edge cuts alone free a part that has a cutout, the cutout
comes after them and the plan is refused with `loose_piece_cut`. Use `given` with an order that cuts the sink
first.

## 6. The plan

```python
from lithocam.machine import Chain

chain = Chain.load("examples/gcode_machines/example_bridge_saw_5axis.json")
plan = sp.plan(layout, blade, rules, chain, "guillotine_first")
print(plan.summary())
assert plan.ok, plan.refusals
```

`plan` validates the layout, builds the cuts, orders them, checks the freed pieces and puts the passes on the
machine with `bridgesaw.sequence`. It returns a `SlabPlan` in every case. `refusals` says why the plan may not be
posted; `ok` is true when there is none and every cut has its machine values. The plan numbers its cuts in the
order they are made: `SlabCut.id` is the place in the order, from 1, and the passes carry it as their `edge`.

`SlabPlan.to_dict()` is plain JSON (schema `lithocam.slabplan/1`) and `SlabPlan.from_dict` reads it back: the JSON
round-trips, and the reloaded plan posts the same program. The same input gives the same JSON.

`warnings` are objects with a `code` and a `text`: `slab_edge_is_part_edge`, `cut_through_defect` (the kerf of a
cut crosses a defect of the slab) and `freed_waste_cut`.

## 7. Posting and the two read-backs

```python
posted = sp.post_checked(plan, "examples/gcode_machines/example_bridge_saw_5axis.json")
assert posted.first.ok and posted.second.ok
```

`to_records(plan, chain, work_frame)` gives the record stream of `bridgesaw.records`. A refused plan is not
posted: its first refusal is raised. A plan made for another machine is not posted. `post_checked` writes the
program with `post.write_gcode` and runs both read-backs of stage A: read-back 1 is `post.compare_gcode`, read-back
2 is `bridgesaw.readback`. Both verdicts are in the result.

`operator_stops=True` adds, before every cut that runs through freed waste and after the rise to the safe height:
spindle off, water off, a wait for the operator (a comment and M0 through the post), spindle on, water on. It is off
unless asked for. Both read-backs pass with the stops (a test).

## 8. The picture

`sp.picture(plan, "plan.png")` draws the plan for a check by eye, with PySide6 (QPainter on an image, no window),
as the other pictures of lithocam: the slab, its defects, the parts and cutouts, mitred edges, the kerf strips (pale
where the blade touches the top, dark where the cut goes through), the number of each cut, every remainder (R1,
R2, ... as in the summary) and the freed pieces. The picture shows the plan. It checks nothing.

## 9. The job file

`sp.load_job(path)` reads a slab job (schema `lithocam.slab_job/1`): `slab`, `parts`, `layout` (`placements`, or
`nest` and `gap`), `blade`, `rules`, `policy` and `machine` (a path relative to the file). The slab, every part,
the layout, the blade and the rules carry a `source` text that says where their numbers come from. A block without
it is refused (`value_unset`). Unknown fields are refused. `examples/data/slab_job_example.json` labels every
block EXAMPLE.

## 10. Named heuristics

No public rule was found for any of these (READING A5). Each is the project's own choice. A fabricator's review is
pending.

| Name | Rule | Where |
|---|---|---|
| shared kerf | Two facing vertical edges exactly one kerf apart get one cut on the middle line | `cuts` |
| slab edge is a part edge | A vertical part edge on the slab outline gets no cut | `cuts` |
| cutout corners stop short | Each side of a cutout is a straight cut that stops at both corners | `cuts` |
| guillotine first | Edge-to-edge cuts first, the longest first | `order` |
| part by part | Then the nearest part: least travel, then least head turn; cutouts before the outline | `order` |
| freed piece | Section 5: a piece with only finished parts is a freed part, one without parts is freed waste | `freed_pieces` |
| no cut through a freed part | A later cut through a freed part is refused; through freed waste it is a warning | `plan` |
| operator stop at the safe height | Spindle and water off, wait, on again, after the rise | `to_records` |

The heuristics of the cuts themselves (plunge in the blade plane, equal step passes, overcut by run-out, stand-off
from a body, turn at the safe height, least head turn) are in docs/BRIDGE_SAW.md, section 8.

## 11. Refusals

A refusal is a `lithocam.machine` `Refusal` (`code`, `reason`, `detail` with the value and the limit). Input values
raise it as `MachineRefused`. The refusals of a plan are listed in `SlabPlan.refusals`.

| Code | Raised or listed when |
|---|---|
| `value_unset`, `value_not_finite`, `value_out_of_range` | Section 1 |
| `tilt_limit` | An edge bevel above 75 degrees, or a cut whose tilt lies outside the machine's limits |
| `part_outside_slab`, `parts_overlap`, `part_on_defect`, `kerf_wider_than_gap` | Section 3 |
| `nest_not_available` | `nest=True` without pyclipper. This module's own code (`slabplan.OWN_CODES`) |
| `blade_runout_exceeds_edge`, `blade_depth_limit`, `bed_too_thin`, `blade_overcut` | A cut the blade cannot make (section 4) |
| `freed_not_checked` | manifold3d is not installed |
| `loose_piece_cut` | A cut through a freed part |
| `travel_limit`, `c_windup_limit`, `collision`, `ik_residual` | The machine cannot make a cut (`bridgesaw.sequence`) |

A `MachineError` without a code marks an input that cannot be read as written: an unknown field, an object of the
wrong kind, `placements` together with `nest=True`, a plan for another machine.

## 12. Example: three rectangles, one polygon, one sink cutout

`python examples/bridge_saw_slab.py OUTDIR` plans `examples/data/slab_job_example.json` on the example machine
file, posts it, reads it back twice and writes the plan, the summary, the program and the picture.

| Value | EXAMPLE | From |
|---|---|---|
| Machine | `example_bridge_saw_5axis.json` | READING D1 envelopes; pivots and bodies assumed (docs/MACHINES.md) |
| Slab 3000 x 1600 x 30 mm, 200 mm from the table corner | assumed | inside the EXAMPLE 3500 x 2000 mm table; thickness from `examples/disc_saw_slab.py` |
| One defect region | assumed | no real slab |
| Parts: counter 1500 x 600 with a 500 x 400 sink, radius 15; splash 2960 x 150; side 600 x 600; tread, an L with an undercut 45 degree mitre on one edge | assumed | no real job; the tread after `examples/disc_saw_slab.py` |
| Blade 625 mm, kerf 4 mm, and the rules | EXAMPLE and TEST values | docs/BRIDGE_SAW.md, section 10 |

Result, 2026-11-28, policy `guillotine_first`:

| | |
|---|---|
| Cuts | 18: 2 shared, 11 edge, 1 mitre, 4 cutout; 73 passes |
| Edge-to-edge cuts | 2, made first: the shared cut under the splash strip (it serves four parts) and the strip's top edge |
| Remainders | 18, all listed: 8 at the sink corners (112.72 mm at the bottom, 2 mm at the top), 4 corner radii (arc 23.56 mm), 2 at the reflex corner of the tread (112.72 mm), 4 at T-junctions one kerf before the splash strip (108.72 mm at the bottom, 0 at the top) |
| Freed pieces | 10: the splash strip after cut 4; counter, side and tread as one piece after cut 18, joined by their remainders; 8 waste pieces |
| Warnings | 5 cuts through freed waste |
| Program | 438 lines, one file |
| Read-back 1 | PASS, 342 of 342 records |
| Read-back 2 | PASS, 73 of 73 passes found once and in order, 344 motion blocks inside the limits, 14 turns |

These are results of `python/tests/test_slabplan.py` on the example machine file. They say nothing about a real
machine. Green tests are not acceptance: the owner checks the picture and the program by eye (truth criterion c).

## 13. Differences from the design text of 2026-11-28

- `Cutout` has a third field, `corner_radius`. The design names corner radii but gives the cutout no field for them.
- `SlabCut` also holds `side`, `edge_to_edge` and `footprint`. `SlabPlan` also holds `blade`, `rules`, `policy` and
  `machine`, which the post and the JSON round trip need.
- `plan` takes a keyword `given_order`, so that the policy `given` can carry a caller's order. `to_records` takes a
  keyword `operator_stops`. `post_checked`, `load_job` and `picture` are additions.
- `plan` renumbers the cuts in the order they are made.
- `nest_not_available` is a new refusal code, kept in `slabplan.OWN_CODES`: the code list of the machine layer has
  none for a missing nesting package.
- `kerf_wider_than_gap` asks for more than the kerf between bevelled edges (section 3).
- A part that touches a defect is refused, not only one that overlaps it.

## 14. Not covered

- A fabricator's review of any rule here. Vein direction, vein matching and slab selection.
- Lengthening cuts into guillotine cuts, a bridge left on purpose to hold a part, tabs, vacuum pods and lifters.
  The freed-piece rule knows nothing about weight, friction or clamping.
- The follow-up tool for the remainders (core drill, router, waterjet). The plan lists them and stops there.
- An undercut mitre whose overcut runs along a neighbour one kerf away: the cut primitive of stage A refuses it
  with `blade_overcut` instead of stopping it short (its clip against a body samples seven depths).
- Thin slivers between a part edge and the slab edge, and the state of a slab edge used as a part edge.
- Blind cuts, grooves, drainer flutes, arcs and curved outlines. Cutout kinds other than `sink`.
- Cutting several slabs, remnants, and nesting into cutouts.
- Collision of the head with clamps or loose pieces. `bridgesaw` proves the blade height only.
- A hardware gate. No program was run.
