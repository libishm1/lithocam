# Wire pipeline: from ruled faces to a checked robot wire plan

`lithocam.wireplan` plans the cuts of a robot-held diamond wire saw (a bow frame with two pulleys) on a part whose
faces are ruled. It runs on the ruled-face report lithocam already makes (`python -m lithocam.ruled part.step --json`,
or `lithocam.ruledmesh.wire_ruled_json` for a mesh) and on the cell the caller passes in. Simulation only: nothing here
drives a machine, and nothing is wired into the Studio or the program planner yet (stage W1b). The checks are sound by review, but no example sweep passes all of them yet: the recorded example sweeps are all refused. The stone distance is a lower bound. Wire bow is reported, not compensated.

Method source: Feringa 2022, TU Delft dissertation, doi:10.4233/uuid:657a35f4-01ad-4d62-b498-33b05cc46452. The
pipeline takes its methods (face clustering, reach by the free settings of the wire, rotary angle from comfort poses,
cut order, safety volumes, roughening test, leads). It takes no number from it: every tolerance, step, margin and
clearance below is a parameter the caller sets. The numeric defaults that remain are listed at the end with what they
are; none is a process or physical value.

```
report + adjacency ──► 1 groups ──► 2 order (freed-piece check) ──► 3 leads ──► 4 table angle + roll and slide
                                                                                  │
                                         plan JSON + summary ◄── 6 table check ◄── 5 swept frame volume, rough cut
```

`lithocam.wireplan.pipeline.run(report, adjacency, stock_box, support, cell, params, part_mesh=None)` runs all six
steps and returns a `Plan` (`to_dict()` JSON, `summary()` text). `examples/wire_pipeline.py` runs it headless on the
twisted column and the hypar block (one part per run) and draws a groups picture per part and one figure per cut
(`lithocam.wireplan.figure`), whose title is the plan's own verdict.

## The steps

### 1. Face grouping (`groups.py`)

What it does: builds chains of `wire` faces that one continuous sweep cuts. Two faces chain across a shared edge E when
E is straight, E is a ruling of both faces, the ruling direction is continuous across E, the wire keeps its kerf side
(the part stays on one side of the moving wire), and no ruling of the chain crosses another. A chain may close (a
closed profile). Joints are taken greedily (fixed-direction faces first, then the smaller angle error, then the longer
edge); a refused joint keeps its reason.

Inputs: the report; an adjacency. The report has no adjacency, so it comes from shared mesh edges
(`adjacency_from_mesh(V, F, face_triangles)`), from the B-rep edges (`adjacency_from_step`, needs OCP;
`python -m lithocam.wireplan.groups part.step --json adj.json` writes it), or a JSON document.

Refuses (keeps the face alone, with the reason): edge not straight; edge not a ruling of a face (angle or position);
kerf side change; rulings that cross; a face that already joins two faces or joins at the same end; a planar face that
is not the quadrilateral between its two joint edges, or not convex across its joint edge; no adjacency ("cannot be
derived from the rulings alone").

Exact: straightness, plane membership, the crossing test on the rulings it is given. Sampled: a non-planar face's ruling
direction at the joint (linear extrapolation from its two end rulings, which are samples), and the quadrilateral test
(along lines).

### 2. Cut order (`order.py`)

What it does: orders the groups as profile cuts, then feature surfaces, then the cut that releases the part; top down
where the choice is free. Kinds: `release` (cutting the group alone frees the part), `profile` (all rulings parallel),
`feature` (the rest); the caller may set them. Every candidate order is run through the freed-piece model of
`lithocam.offcut` (`CutSequence`, read-only use) on a voxel grid of the stock; the search is depth first in template
order.

Refuses an order at the first cut that: passes through a piece freed earlier and still in place (`loose_piece_cut`:
every piece stays held by the stock until its own releasing cut); frees the part while cuts remain
(`part_released_early`); frees a piece that falls, tips or slides when `require_stable` is set (`piece_unsupported`).
When no order passes within `max_trials` simulated cuts: `no_safe_order`, with the first reason of each kind.

Exact: none (a voxel model). Sampled: the stock grid (`cell`), the part points (ruling midpoints moved into the part).
Not modelled: wire forces on a piece, adhesion, the held body tipping.

### 3. Leads (`leads.py`)

What it does: the wire comes in from outside as the sweep continues backwards past the first ruling (midpoint along
the last sweep step, direction turned at the face's twist rate; on a plane a translation in the plane of the first
ruling) until it is clear of the stock by `clearance`, and leaves the same way past the last ruling; a closed chain leaves
through its lead-in slot. The construction follows the tangent leads of `lithocam.wiresaw_cnc` (`_extend`,
`_lead_clear`), read and redone in 3D.

Check: the band the wire sweeps along each lead is sampled along the lead and along the wire (within the stock's
extent). A point of the band lies within m = sqrt((step/2 (1 + span |turn|))^2 + (step/2)^2) of a sample, so every
sample must keep wire radius - tol + m from the part (and wire radius + m from a fixture when one is passed). `tol`
must lie in [0, wire radius), else a ValueError. The step is made finer so that m stays below tol (the wire starts at
exactly the wire radius from the cut face); with tol 0 the start cannot pass.

Refuses: `lead_gouges_part`, `lead_hits_fixture`, `lead_not_found`.

Exact: the clearance from a convex stock (a line's distance from a convex body, in the plane normal to the wire); the
part distance when the part mesh is given (`mesh_sdf`, exact). With part points only the check is not proven, and the
result says so.

### 4. Table angle, roll and slide (`table.py`, `reach.py`)

What it does: a wire cut fixes only the wire's line. The bow may roll about the wire and slide along it. The slide must
keep the stone the wire passes through (the cut width) on the usable wire inside the end margins:
`s in [x_a + m0 - c0, x_b - m1 - c1]`. Rolls and slides are sampled; each pose goes through the caller's IK and
collision functions (`Cell.ik`, `Cell.in_collision`), and, in the pipeline, a quick test of the frame points against
the stone and the fixture. A dynamic programme picks one (roll, slide, joint vector) per ruling with the least sum of
joint steps, within the caller's largest roll, slide and joint steps; equal steps keep the slide nearer 0. The result
gives the rulings reachable with slide and with the slide held at 0.

With a turntable: the group's mean ruling direction and mean normal, turned by each candidate table angle, are compared
with each comfort pose (a target wire direction and face direction, cell data the caller gives; lithocam has none). The
best aligned angles seed the search; the angle with the most rulings covered wins, then the most reachable, then the
least wrist travel. `check_table_constant` refuses a table move inside a cut (`table_move_in_cut`): the table turns only
between cuts.

Refuses: `unreachable` (rulings without a continuous choice), `no_comfort_pose`, `table_move_in_cut`, and in the
pipeline `joint_jump`: the choice breaks inside a cut although every ruling has a choice (a joint, roll or slide step
above its limit). The cut must then be split with the wire withdrawn (not planned here) or cut at another table angle;
a break is never bridged by a straight move.

Exact: the slide interval for a box stock. Sampled: rolls, slides, table angles (the caller's grids).

### 5. Swept frame volume and rough cut (`sweep.py`, `hull.py`)

What it does: samples the frame along the whole cut (linear position, shortest rotation, no body point moving more than
`max_step` between samples; between samples a point stays within delta = rho (1 - cos(theta / 2m)) of its chord, and the
tests add delta to the clearance). The poses are split into runs at a ruling without a pose and at a break of the
choice; nothing between two runs is swept. A run of one pose is one sample, tested by its own hull. A sweep with a
missing pose is never clear. Two forms: (a) a cylinder with a half dome about the table axis that contains the
stock, a fast test with an exact distance; (b) the convex hull of each frame body over the whole cut, then over each
pair of neighbouring samples. Hulls are tested against the stone present before the cut (the order's voxel stock), the
table and the pedestal with a proof rule: a grid inside the hull grown by r = h sqrt(3)/2, clear when every sample has
distance > clearance + r. `rough_cut_needed` says whether the frame enters only waste stone (a rough cut first removes
it, with the region) or reaches the part (no rough cut helps).

Refuses: `frame_hits_stone` (rough cut needed), `frame_hits_part`, `frame_hits_fixture`, `frame_near_stone` (within
the clearance plus the proof margin at the finest grid: neither proved clear nor in contact; give a smaller
`min_grid_step`).

Exact: the rotational volume's distance; the hull of the samples (`lithocam.meshsegment.convex_hull`, planes through
the given points; tested: every sample inside). Sampled: the poses (stated rule), curved bodies (pulleys as polygons).

Stone distance (`_common.grid_sdf`): a lower bound of the distance to the stone of the voxel stock, never above it, so a
hull that passes on it passes on the stone. Node values below band x cell come from the exact box distance and the
cuts max(sdf, -tool), each a lower bound. A node at band x cell (the clamp, or a node of a removed piece) takes the
larger of its exact distance to the cells with a solid corner and the trusted values carried over the grid by
f(v) >= f(w) - |v - w|. A query takes max over its cell's 8 corners of f(v) - |q - v|. Error: below the true distance by
at most h sqrt(3)/2 where node values are exact, more next to the clamp and to removed pieces (up to h sqrt(3)). Tested
on the reviewer's two cases: 2 mm above a kept body after a freed piece is removed, and outside a convex edge. The clamp
is the stock's own `band` (no value is assumed when it is missing). That bounds the model; the model is not the stone:
lithocam.offcut cuts its kerfs with max(wire radius, 0.6 cell), so the real stone reaches up to that excess closer to a
kerf. `grid_sdf(stock, kerf_excess=...)` subtracts it (the pipeline passes the order's kerf radius less the bow's wire
radius), which makes the bound a lower bound of the distance to the real stone. Tested: wire 3.5, cell 15, a point
2 mm inside the real part face reads at most -2 (it read +3.5 before).

### 5b. The wire itself (`sweep.chord_sag`, `sweep.wire_band`)

Rulings are samples; between two of them the robot's linear move carries the wire on a chord that can sag into a
convex face. Rule: the usable wire is sampled along the motion (its ends move at most `step`) and along its span every
`step`; a point of the swept band lies within step sqrt(2)/2 of a sample, so every sample must keep
wire radius - sag_tol + step sqrt(2)/2 from the part. The caller's step must keep step sqrt(2)/2 below sag_tol, else a
ValueError. A failing cut is refused (`wire_sags_into_part`, with where); the rulings are not refined here. The same
band is tested against the table and the pedestal with need wire radius + step sqrt(2)/2 (`wire_hits_fixture`), over
the whole cut with its leads. The part's mesh must deviate from the true surface by less than these tolerances (the
example's meshes are tessellated at 0.1 mm).

### 5c. Fixtures

`CellData.fixture_sdf` is the table and the pedestal as one signed distance in the part frame at table angle 0, and
`fixture_frame` says how it moves: `table` (it turns with the table, so it stays fixed in the part frame) or `world`
(fixed in the cell: `pipeline.fixture_at` turns it against each group's table angle). Without a fixture the plan
carries the flag `fixture_not_checked` and is refused (`fixture_not_checked`) unless `allow_no_fixture` is set.
`CellData.table_top` has no default. Without a part mesh the plan carries `sag_not_checked` and is refused. In the
pipeline the leads are checked against the fixture (at table angle 0 for a table fixture, at the group's angle for a
world fixture).

### 5d. No frame bodies

`CellData.bodies` empty: the frame sweep cannot run. The plan carries the flag `frame_not_checked` and every cut is
refused (`frame_not_checked`) unless `allow_no_frame` is set; a cut then never reads "frame clear". The wire-band and
chord-sag checks run with or without frame bodies.

### 6. Plan

`Plan.to_dict()`: grouping with reasons, order with kinds and the release cut, per group the table angle and comfort
pose, leads, roll, slide, joint vector and table angle per ruling (leads included), the slide interval, reach with and
without slide, the swept-volume verdict per body, the rough-cut verdict, the chord-sag result, the group's verdict in
words, refusals with codes; flags (`fixture_not_checked`, `sag_not_checked`); the table check; reach totals.
`Plan.summary()`: the same in lines a user reads. The table check (`pipeline.plan_table_check`) runs on the per-ruling
table angles of the plan; it is tested on a pipeline output and on a plan with one angle changed inside a cut.

## Parameters the user sets (no defaults)

| Where | Parameter | Meaning |
|---|---|---|
| GroupRules | angle_tol_deg, dist_tol, extend | ruling-joint tolerances; ruling extension in the crossing test |
| OrderRules | cell, wire_radius | voxel size of the stock model; kerf half width |
| OrderRules | remove_freed, require_stable | freed waste leaves after its cut; a freed piece must stand |
| OrderRules | max_trials, parallel_tol_deg | search budget; rulings parallel within this make a profile |
| Bow | span, depth, end_margins, wire_radius | usable wire along tool x, wire depth along tool z, wire kept free at each end |
| ReachRules | rolls_deg, slide_step | roll and slide samples |
| ReachRules | max_roll_step_deg, max_slide_step, max_joint_step | largest change between neighbouring rulings |
| ReachRules | lazy_collision | collisions on every IK solution, or on the chosen ones only |
| CellData | ik, in_collision, work, units, bodies, wrist | the robot cell |
| CellData | table_top | base of the rotational volume (required) |
| CellData | table_axis, comfort_poses, table_candidates_deg, table_window_deg | the turntable choice |
| CellData | fixture_sdf, fixture_frame, allow_no_fixture | table and pedestal, how they move, or the explicit choice to go without |
| CellData | allow_no_frame | the explicit choice to plan without frame bodies (flagged) |
| LeadRules | clearance, step, tol | lead clearance from stock and part; check step; allowance on the wire radius, in [0, wire radius) |
| SweepRules | max_step, clearance, grid_step, min_grid_step | sampling of the sweep; frame clearance; hull test grid |
| ChordRules | sag_tol, step | the wire between rulings: tolerance below the wire radius; sampling step (step sqrt(2)/2 < sag_tol) |
| run | stock_box, support, part_mesh, density, friction | stock, how it is held, the part, and offcut's material values |

## From the thesis, changed for stone, new

| Item | From the thesis (method) | Changed for stone and lithocam | New in lithocam |
|---|---|---|---|
| Face clustering | faces clustered so one sweep cuts them | rule stated: shared edge a ruling of both, continuous direction, kerf side, no crossing; reasons kept | adjacency from mesh or B-rep; planar faces direction free |
| Cut order | profiles, feature surface, release cut last; top down (fumes) | top down kept as a tie rule only (no fumes in stone); checked with the freed-piece model | typed refusals; loose-piece and early-release rules |
| Reach | free rotation and slide about the wire | slide bounded by the stone the wire passes through and end margins at the pulleys | dynamic programme for a continuous choice; with and without slide |
| Table angle | rotary value from start and end isocurves, normal, target per comfort pose | reach decides among the seeded angles; wrist travel breaks ties | comfort poses are cell data; none built in |
| Table still in the cut | rotary moves separated from cutting (a synchronised move bent the wire) | applied from lead-in to lead-out | a checker with a typed refusal |
| Safety volume | cylinder with half dome; convex hull for long, uneven pieces (for transitions) | used for the bow frame along a cut, against the stone present, table and pedestal | per-segment hulls; proof rule; delta bound |
| Roughening test | test whether a roughening step is needed (tool frame against workpiece) | waste against part decided with the part's signed distance | offending region returned |
| Leads | lead-in and lead-out computed | clear of stock and part by the caller's distance; closed chains reuse the slot | part-gouge refusal |
| Numbers | speeds, tolerances, sampling steps, aspect ratios of the source cells | none taken | every value a named parameter |

## The example parts (e770619)

Run one part per run (hypar block 22 s, twisted column 136 s on this machine), KR120 cell from the repository, example
values in `EXAMPLE`. Every sweep is refused; before the review fixes three showed "frame clear":

| Sweep | Before the fixes | Now: refused with |
|---|---|---|
| hypar G2 (top) | frame clear | `lead_gouges_part` (3.34 against 3.35 needed); the frame itself clear by the hull proof |
| twisted column G1 | frame clear | `joint_jump` (before ruling 1); frame clear |
| twisted column G2 | frame clear | `joint_jump`, `wire_hits_fixture` (4.2 mm) |
| hypar G1 (side loop) | frame meets the part | `unreachable`, `joint_jump`, `frame_hits_fixture` |
| hypar G0 (bottom) | frame meets the part | `unreachable`, `frame_hits_fixture` |
| twisted column G0 | frame meets the part | `unreachable`, `joint_jump`, `wire_hits_fixture`, `wire_sags_into_part` (7.8 mm), `frame_hits_stone` (rough cut) |

These are results of the example values on this cell, not of the parts. The verification fixes after e28028b (the
stone bound less the kerf excess, 5.5 mm with the example's cell 15 and wire 3.5; the leads against the fixture; the
sign vote) make the frame and lead checks stricter; the example was not rerun after them, so the "frame clear" parts of
the verdicts above are not established until it is.

## Numeric defaults that remain

None is a physical or process value:

- Figure display only (`SweepFigureData`): max_step 25, point_step 10, chart_cap 100 (model units).
- Search and sampling resolution: adjacency 33 samples per B-rep edge; lead search 400 steps and 60 bisections.
- Memory and speed: hull test sample cap 2e6 (it raises, it never passes); mesh distance chunk 4096 rows; first grid
  cap of two median edge lengths (doubled until found).
- Ties and rounding: reach tie-break 1e-6 per slide step; float tolerances 1e-9 and 1e-12; table check 1e-9 degrees.
- Model resolution: part points pushed into the part by 2 wire radii + 2 cells (order check).
- Inherited from lithocam.offcut: kerf radius max(wire radius, 0.6 cell), gap 2 kerf + 2.5 cells, band 3 cells.
- Safe defaults: table_window_deg 0 (only the best aligned angle), comfort_poses empty (refused when a table is
  given), allow_no_fixture False, allow_no_frame False, lazy_collision False.

## Not done here

- Wiring into `studio/program.py`, the planner and the Studio (W1b).
- Motion between cuts (transitions); robot-arm collision with the stone (the cell's own check with the part and stock
  as obstacles).
- The wire's own bow, lag and deflection (`lithocam.interaction` holds the wire force model).
- Splitting a cut at a joint jump with the wire withdrawn; refining rulings where the wire sags (both are refused).
- Choosing the ruling family of a doubly ruled face (the report's family is kept).
