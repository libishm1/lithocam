# Disc comb roughing (`lithocam.discrough`)

Status: geometric prototype. It plans the cuts and proves the geometric safety rules. It does not plan robot
motion, it is not a studio step and nothing is posted. Not yet checked by eye by the owner.

## What it is

A large diamond blade roughs a block in families of parallel straight cuts from a few fixed orientations. Each
cut stops just outside the part. The thin walls between the cuts (fins) are broken off. A stepped surface is left
for milling. The blade grinds only its kerf; the rest of the stone leaves as fins and slabs.

The process as described for stone saw machines (Garrido Campos, Silva and Saez 2021, 10.3390/machines9120327):
progressive cuts that follow the profile of the final part, a set distance apart, each kerf cut in several passes of
increasing depth, the slices removed by hand with chisels and mallets, and the terraced profile then smoothed. The
paper gives no slice thickness and no depth: those are inputs here.

Where it sits in lithocam: after the diamond-wire blank (docs/STATUE_MILLING.md section 0) or instead of it, and
before `statue_rough`. `lithocam.discsaw` stays the saw for flat slabs; `stoneplan.amrr` stays the planner of
through cuts that touch the convex hull. The comb is the blind-cut case between them: it follows the part inside
each kerf, so it also enters concavities that open toward the blade.

## Geometry

Blade radius R, kerf k, flange radius r_f. An orientation gives the plunge direction g (in the blade plane, into
the stock) and the blade normal n (the spindle axis); t = g x n is the travel direction.
`Orientation.of(table_deg, tilt_deg, roll_deg)` builds one from a turntable angle, a tilt (0 from above, 90
horizontal, as `statue.Setup`) and a roll about the plunge (0: the blade plane holds z; 90: a horizontal blade for
a horizontal plunge).

- A cut removes a slab of thickness k. In the blade plane it removes what the disc sweeps.
- A plunge to depth d leaves a circular bottom and a chord of half-length sqrt(2 R d - d^2) at the face
  (`discsaw.runout`). A run at constant depth leaves a straight bottom between two such arcs.
- The flange is wider than the kerf, so the rim never goes deeper than R - r_f - clearance below the stock
  (`Blade.max_depth`). On a stock that is not flat the rule is applied to the outline of the whole stock seen along
  n, with the flange taken as infinitely wide along n. The blade enters through the outline that faces the plunge,
  never from beside the stock.
- First contact along g is monotone. Every blade position the planner uses can be reached by a pure plunge and
  left by the reverse move, so no cut traps the blade by geometry.

## The comb

Kerf planes `pitch` apart along n. Fin thickness is pitch - k.

Depth of kerf j: the disc grown by c = allowance + break_allowance is lowered along g onto the lower outline of the
model. The outline is taken over the kerf slab and both neighbouring fins, widened by c. A fin is broken at its root
and the break is not controlled, so the model inside a fin limits the kerfs either side of it. The fin root then
lies at least c from the model wherever the fin breaks.

The outline is exact per station bin (`resolution` wide, default the stock diagonal / 1000): triangle edges clipped
to the slab plus the slab's two plane sections. One bin of slack is kept on every distance, and each station takes
the smallest depth of itself and its two neighbours, so the straight move between two stations is clear too.

Passes: levels `stepdown` apart along g. At each level the blade centre runs straight along t over every run of
stations that reach the level and hold stock in that layer, and enters and leaves by a plunge.

Fins and slabs: the area a kerf's passes sweep is extruded over the kerf and cut from the stock (manifold3d). A fin
is the stock in a gap above both neighbouring groove bottoms. A slab is a piece a kerf frees completely. Discs are
inscribed polygons, so the modelled removal lies inside the true sweep.

## Inputs without a default

| Input | Why there is none |
|---|---|
| `allowance` | the roughing allowance is the caller's (`statue_rough` uses 2.0; docs/TOLERANCE.md gives T = 2.0 mm for the rough stage as a machining tolerance, not an allowance) |
| `pitch` | no source gives a slice thickness |
| `stepdown` | the sourced disc feeds in `cutting_data` are stated at 6 mm depth; any other depth needs its own feed |
| blade radius, kerf, flange radius | the tool |

Optional and unset unless given: `break_allowance` (damage below a fin root), `max_fin_height`,
`min_fin_thickness`, `table_z`, `fragment_volume`, `Blade.clearance`, the guard. The plan's `notes` list every
rule that was not applied because its input is missing.

## Safety rules

| Rule | Enforced by | Checked again by |
|---|---|---|
| The blade and every fin root stay `allowance + break_allowance` from the part | the depth rule above | `verify_cuts`: exact distance from samples of the model surface to the swept blade solid; in the tests also manifold3d's mesh distance on everything removed |
| Flange and guard stay outside the stock and the part | flange disc (and guard sector) infinitely wide along n, kept outside the stock outline | `verify_cuts`: samples of the stock against the blade centre path |
| Table | the rim (or guard radius) stays `table_clearance` above `table_z`; a station that cannot is not cut | `verify_cuts` |
| A slab must not pinch the blade | `offcut`: a freed piece that lies above the kerf, rests on the workpiece across a sloping kerf, or tips toward the kerf refuses the cut | test |
| A slab must fall clear | `offcut.fall_zone`: a piece that drops or tips onto the workpiece, or meets a caller obstacle, refuses the cut | test |
| Fins | reported with thickness, height, volume; with `check_fins` each goes through `offcut` once broken; `fin_fall="refuse"` turns a fin that lands on the workpiece into a refusal | |
| No trap | by construction | every cut path is plunge, run, retract |

A refusal is a `CutRefused` error with `orientation` and `cut_index`. `on_refusal="skip"` leaves the kerf uncut and
lists the error in `OrientationResult.refused`.

Not covered: the robot arm, the real shape of the saw head beyond flange and guard, the arbor against the table,
the table edge and fixtures, bending of a fin while it is still attached (a horizontal blade under an overhanging
fin can be pinched by it), stress release in the block, chips smaller than `fragment_volume`.

## API

```python
from lithocam import discrough as D
blade = D.Blade(radius=175.0, kerf=3.2, flange_radius=50.0)
ors = [D.Orientation.of(a, 90.0) for a in (0, 90, 180, 270)]
plan = D.plan_comb((V, F), stock_box, blade, ors, pitch=25.0, allowance=3.0, stepdown=6.0, table_z=0.0)
for o in plan.orientations:
    o.cuts          # Cut: plane_point, normal, direction, plunge, depth, lead_in, plunge_from, start, end, lead_out
    o.fins, o.slabs, o.removed_volume, o.stock_combed, o.stock_after
plan.remaining, plan.balance_error, plan.ground_fraction
D.verify_cuts(plan, (V, F))                              # raises CutRefused(orientation, cut_index)
D.remainder((V, F), plan.remaining, 3.0, cell=4.0)       # shell and excess above the allowance surface
D.choose_orientations(model, stock, blade, candidates, 25.0, 3.0, count=4, stepdown=6.0)
D.time_estimate(plan, feed_mm_min=..., plunge_mm_min=..., rapid_mm_s=...)   # lithocam.estimate, the caller's rates
```

`remainder` splits the remaining stock by distance from the model on voxels (`statue.occupancy`, `mesh_field`):
inside the model, the allowance shell, and the excess that milling roughing must still take. The distance is good to
about 0.3 cell. `exact_left` is the exact volume of remaining minus model.

`choose_orientations` is greedy on removed volume. Each candidate is planned in full on the stock the chosen ones
left. It knows no reach and no robot.

`time_estimate` feeds the blade centre path to `lithocam.estimate` with zero joints, so only the Cartesian law
applies. Fin breaking, table turns and blade changes are not in it.

## Verified properties (python/tests/test_discrough.py)

- No cut enters the model offset by the allowance: a stepped box, a sphere on a cone, and the public statue of
  `examples/statue_turntable.py` when its cache is present. Held to 1e-6 of the stock size by `verify_cuts` and, for
  the two shapes, by `Manifold.min_gap` on the removed solid.
- Removed pieces plus remaining stock equal the stock to 1e-9 of its volume. The pieces are measured one by one.
- The same plan at 0.1 x and 10 x: equal cut and fin counts, volumes to 1e-6 relative.
- Depth never exceeds R - r_f - clearance, and the limit is reached.
- Refusals are errors with the cut index: a cut moved 3 mm into the allowance, a cut past the flange limit, a
  through cut under a horizontal blade that frees the top of the block onto the blade.
- Fin height limit, break allowance, guard and table only reduce the removal and stay safe.

## Measured on 2026-11-21 (geometry and estimated machining time; no robot)

Inputs of these runs, all the caller's: vertical blades only, chosen greedily from table angles every 45 degrees at
tilt 90 and two top-down orientations; marble; disc feed 1000 mm/min (the low end of the `cutting_data` row, stated
at 6 mm depth), plunges at half the feed and rapids at 100 mm/s (the convention of `examples/statue_turntable.py`
`cl_time`); milling as the example cells rough (`statue.rough_setup` from the top and four sides). Times are
`lithocam.estimate` on the cutter path. Fin breaking, table turns and tool changes are not in them.

| Case | Blade D, kerf, flange D | Pitch, allowance, stepdown | Waste | Disc removes | Ground share | Cuts | Smallest distance to the part |
|---|---|---|---|---|---|---|---|
| stepped box in 120 x 100 x 110 | 125, 2.0, 40 | 12, 1.5, 6 | 1.18 dm3 | 0.88 dm3 (75 %) | 17.5 % | 232 | 1.63 |
| sphere on a cone, same stock | 125, 2.0, 40 | 12, 1.5, 6 | 1.18 dm3 | 0.83 dm3 (70 %) | 17.7 % | 221 | 1.83 |
| statue 450 mm tall, 6 orientations | 350, 3.2, 100 | 25, 3, 6 | 34.8 dm3 | 23.3 dm3 (67 %) | 13.5 % | 717 | 3.24 |
| statue 1000 mm tall, 6 orientations | 350, 3.2, 100 | 25, 3, 6 | 372.5 dm3 | 258.7 dm3 (69 %) | 12.8 % | 3267 | 3.15 |

The statue is the public model of `examples/statue_turntable.py`. The volume balance error was at most 5e-16 in
every case. No slab was freed and no cut was refused. Most fins, once broken, tip onto the workpiece (141 of 148
on the 1000 mm statue): they are reported, not refused, unless `fin_fall="refuse"`.

Estimated time, 1000 mm statue: milling from the block 13.1 h at the example cell's 1500 mm/min (27.5 h at the
sourced 610 mm/min row), disc comb 28.7 h for 1511 m of cut at 6 mm stepdown, milling after the disc 6.1 h (11.2 h).
With these inputs the disc route is slower: 2.65 times (1.45 times at the sourced milling feed). The 6 mm stepdown
decides it. The same orientations cut in 30 mm passes need 285 m of run and break even at a disc feed of about
790 mm/min; in one pass to full depth, 56 m and about 270 mm/min. lithocam has no sourced disc feed for those
depths, so the time gain is not shown. What is shown: the disc grinds 13 % of what it removes, the rest leaves as
fins.

`Fin.height` is the fin's extent along the plunge. It equals the height above the root only on a flat stock face;
on stock that earlier orientations stepped it is larger (546 on the statue's top-down orientation).

## Limits of the method

- Passes are straight and parallel to t at levels along g. The surface left is a staircase in both directions:
  `stepdown` along g and `pitch` along n.
- A vertical blade cannot reach the stock next to the table: the rim must stay above it.
- Depth is at most `Blade.max_depth` per orientation. A block much wider than the blade keeps a core that only
  further orientations, a larger blade or milling can reach.
- The greedy choice plans every candidate in full. It is slow on a large mesh; the study ran it at a coarser pitch.
