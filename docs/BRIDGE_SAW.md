# Bridge saw cuts on a machine chain

Date: 2026-11-28
Status: implemented and tested in Python (stage A of the bridge saw design). Simulation only. No program from this
module ran on a control or a machine. Nothing here claims to match a real machine. Every machine value in the
example below is an EXAMPLE placeholder (docs/MACHINES.md).

`lithocam.bridgesaw` plans straight and mitre saw cuts for a 5-axis bridge saw that is described by a machine chain
(`lithocam.machine`). It gives the head angles C and A of each cut, posts the cuts through `lithocam.post` and reads
the program back twice. It needs numpy only.

**The cut order, the plunge, the overcut, the stand-off and the turn height are named heuristics.** The reading of
2026-11-28 looked for public rules on step cuts, plunge and rise, overcut at corners and cut order on bridge saws
and found none (READING A5). The rules in section 8 are therefore the project's own, each with a name. They are not
trade practice. **A fabricator's review is pending.** Until then a program from this module is a study object.

Every open bridge saw model the reading found is under the GPL. No code was copied from any of them.

## 1. Frames and units

Lengths are mm, angles are degrees, feeds are mm/min. Cuts are planned in the work frame of the chain. The slab
plane is xy, z is up, the slab top is at z = `slab_top`. A cut is a `lithocam.discsaw.Cut`: `start` and `end` are the
blade centre on the kerf mid-plane, `normal` is the spindle axis, `depth` is measured along the blade.

The tool frame of a bridge saw chain is the blade centre. Its z axis is the spindle axis, the blade normal.

## 2. The blade and the rules

Both take every field from the caller. No field has a default, and the code holds no physical number of a machine, a
blade or a stone. A field that is missing or `None` is refused with `value_unset`. A value that is NaN, infinite, a
bool or a text is refused with `value_not_finite`. A finite value outside its range is refused with
`value_out_of_range`: a size, a clearance, a feed or a speed that is zero or negative, a kerf not below the
diameter, a core wider than the kerf, a flange not below the diameter, a guard radius not above the blade radius, a
guard half angle above 180 degrees, a safe height below the clearance or the lead clearance. `corner_clearance`,
`through_extra` and `bed_depth` may be zero and may not be negative.

| `Blade` field | Meaning |
|---|---|
| `tool_id` | The name of the blade. It is posted in the tool change |
| `diameter` | The cutting diameter |
| `kerf` | The width of the groove, the segment width |
| `core_thickness` | The steel core. Not wider than the kerf. No check uses it yet |
| `flange_diameter` | The clamping flange. It stays above the slab top |
| `guard_radius`, `guard_half_angle_deg` | The guard covers that half angle either side of the blade's top, at that radius |

| `CutRules` field | Meaning |
|---|---|
| `stepdown` | The largest depth of one pass, along the blade |
| `clearance` | The least height of the flange and the guard above the slab top in a cut, and of the blade's lowest point above it in a turn |
| `corner_clearance` | The overcut beyond the run-out at a free end, and the stand-off from a body at a blocked end |
| `lead_clearance` | The height of the blade's lowest point above the slab top where a plunge starts and a rise ends |
| `through_extra` | How far a through cut goes past the slab underside, along the blade |
| `bed_depth` | How deep the blade may cut into the sacrificial bed |
| `safe_height` | The height of the blade's lowest point above the slab top in every turn and traverse |
| `both_directions` | Step passes alternate their direction |
| `feed`, `plunge_feed`, `rpm` | The cut feed, the feed of the plunge and the rise, the spindle speed |

`Blade.from_dict` and `CutRules.from_dict` read an object that names every field.

## 3. The blade on the chain

`attach_blade(chain, blade)` returns a new chain with three bodies on the link that carries the tool frame:

- `blade`: a cylinder of the blade radius, as long as the kerf, on the spindle axis. It is `cutting`.
- `flange`: a cylinder of the flange radius. Never cutting.
- `guard`: a box around the hull of the covered arc at `guard_radius`. Never cutting.

The `Blade` model holds no width of the flange or the guard along the spindle. Both bodies get the kerf width, and
their `source` text says so. Contact of their sides is not checked. The chain must be a bridge saw: three prismatic
joints, two revolute joints that turn the blade (the head, then the tilt), the head about the z axis of the work
frame, and no other moving joint. An endless head joint is not covered.

In the collision cell of stage 0 (`lithocam.machine.collide.MachineCell`) the blade may touch the classes `stock`
and `bed` only while the cut mode is on. The flange and the guard may never touch them.

## 4. Cut primitives

```python
cuts, remainders = bridgesaw.straight_cut(a, b, slab_top=30.0, thickness=30.0, blade=blade, rules=rules,
                                          side="right", keep_out=[part], depth=None)
cuts, remainders = bridgesaw.mitre_cut(a, b, bevel_deg=-45.0, slab_top=30.0, thickness=30.0, blade=blade,
                                       rules=rules, side="right", keep_out=[part])
```

- `a`, `b`: the cut line at the slab top, 2D points in the work frame.
- `side`: where the kerf lies, seen along a to b. `right` and `left` put the kerf face on the line and the blade
  mid-plane kerf/2 to that side, the waste side. `centre` puts the mid-plane on the line. An edge of a
  counter-clockwise part outline has its waste on the right.
- `bevel_deg` (mitre): the blade plane holds the line at the slab top and tilts about it, the `discsaw` convention.
  Positive leans the cut face towards the kerf side going down. Negative undercuts the other side. A bevel above 75
  degrees is refused (`tilt_limit`): the cap of `lithocam.discsaw` stays.
- `depth`: `None` is a through cut, thickness / cos(bevel) + `through_extra`. A number is a blind cut, along the
  blade.
- `keep_out`: a list of the bodies the blade must stay out of. Each body is one of:
  - a counter-clockwise outline: the prism under it;
  - `{"outline": ..., "bevels": [...]}`: a part with bevelled edges, one bevel per edge or one for all;
  - `{"outline": ..., "solid": "outside"}`: everything outside the outline, the stone around a cutout.
  A part whose own edge is cut belongs in the list. Its reflex corners block the cut like any other body.
- `complete=True` (an addition to the designed signature) refuses a cut that must stop short (`blade_overcut`).

The result is one `discsaw.Cut` per pass and the list of `Remainder`. Each cut has `edge` 0. A caller with several
cut lines numbers them (`dataclasses.replace(cut, edge=i)`).

Rules, in order:

1. Bed. `through_extra` above `bed_depth` is `bed_too_thin`. So is a blade whose lowest point goes deeper under
   the slab than `bed_depth` (a blind cut, or the lower kerf face of an undercut mitre).
2. Depth limit. The flange stays `clearance` above the slab top: the depth is at most
   R - r_flange - clearance / cos(bevel). A guard with a half angle above 90 degrees wraps below the blade centre and
   limits the depth to R + guard_radius cos(half angle) - clearance / cos(bevel). Deeper is `blade_depth_limit`.
3. Passes. n = ceil(depth / `stepdown`) passes of equal depth. With `both_directions` they alternate.
4. Ends, per pass. With the run-out e(d) = sqrt(2 R d - d^2) of the pass depth d:
   - a free end is overcut: the blade's lowest point runs e(d) + `corner_clearance` past the end of the line;
   - a blocked end stops short: the lowest point stops e(d) + `corner_clearance` before the body, so the top chord
     of the kerf ends `corner_clearance` before it. The kerf strip is clipped against each body, at seven depths
     when the blade or the body is bevelled.
5. Remainders. Definition: the remainder length of a blocked end is the uncut length at the bottom of the groove,
   measured along the cut line from the wanted end point back to where the rim of the deepest pass reaches the
   bottom. For an end that lies at the body it is

       length = e(d) - e(d - h_b) + corner_clearance

   with h_b the depth at the slab underside, or d for a blind cut. The design text of 2026-11-28 gives
   e(d) - e(d - h_b), without the stand-off; that is the value of `discsaw` and of this module at `corner_clearance`
   0. The code adds the stand-off because the blade stops that much earlier: the longer length is what a follow-up
   tool has to remove, and it is the conservative side. A body further back adds its distance from the end point.
   A `Remainder` holds the end point (`vertex`), `end` (`a` or `b`), `length_mm` at the bottom, `top_mm` at the
   slab top (the stand-off) and `depth_mm`. `cut_id` and `part_id` are the caller's.
6. An edge too short for the two run-outs between its blocked ends is `blade_runout_exceeds_edge`.
7. Lead points. The plunge starts and the rise ends with the lowest point of the blade body `lead_clearance` above
   the slab top. The lower kerf face of a tilted blade counts.
8. Check. The cut list is run through `discsaw.blade_intrudes` against every body. An intrusion above 1e-6 mm is
   `blade_overcut`.

With `corner_clearance` 0 the blade centres on the L-shaped tread equal those of `discsaw.profile_cuts` on every
edge and pass (a test).

## 5. Head angles

In the example chain the spindle axis s0 and the tilt axis are horizontal and perpendicular at the zero pose, and
the blade normal is n(C, A) = Rz(C) R(tilt axis, A) s0. The code does not assume this form. It requires that the
head turns about the z axis of the work frame and solves the angles by the chain's exact inverse kinematics.

- `candidates(chain, cut)` lists every (C, A) inside the limits that puts the blade on the cut's plane. The values
  come from the exact `Chain.rotary_for_axis` for the normal and for its opposite. A vertical cut has two head
  directions, the spindle on either side. A mitre has one, with A the size of the bevel; the sign of the bevel
  turns the head by 180 degrees. Each is repeated by 360 degrees inside the C limits.
- At A = 90 the blade normal lies on the head axis and cannot show C. C then comes from the cut direction.
- `solve_cut(chain, cut, c_deg, a_deg)` gives an `AxisCut`: the joint values at the lead-in, the start, the end and
  the lead-out, by `Chain.solve_linear`, each checked against the limits. C and A are the same at all four points.
  Angles that do not put the blade on the cut's plane are refused (`ik_residual`). Nothing is fitted.
- `sequence(chain, cuts, rules, start=None)` takes the cuts in the caller's order and picks one candidate per cut
  by a shortest-path pass over the whole list. The cost is the total head turn |dC|. A tie goes to the candidate
  nearer the middle of the C travel. `start` is `{head joint: deg}` before the first cut. A candidate outside the
  linear travel is dropped. A cut with no candidate left is refused with the refusal of its first candidate.
  No angle is ever clamped.

Turns. Between two cuts `sequence` plans rapid way points, each a move of few joints:

1. `rise`: straight up from the lead-out, until the blade's lowest point is `safe_height` above the slab top;
2. `set_a`: the tilt alone;
3. `set_c`: the head alone;
4. `traverse`: level, to the point above the next lead-in;
5. the rapid down to the lead-in, then the plunge.

The height is proved by forward kinematics on samples of each turn (every 0.5 degrees of A, every 5 degrees of C).
When the tilt would bring the blade lower than `safe_height`, the rise goes higher by that amount. The level
traverse is proved at the corners of its joint box. A lead point that is already higher than the safe height is not
lowered. The next pass of the same cut line (same `edge`, next `pass_index`, same plane and height) needs no way
points: the blade moves in its own plane at the lead height. The last cut ends with a rise to the safe height.

The lead points of every cut are checked in `sequence`: a lead point with the blade under the slab top is refused
(`collision`), and one lower than `lead_clearance` is refused (`value_out_of_range`). The undercut mitre of
`discsaw.profile_cuts` is refused this way: its lead point puts the lower kerf face under the top (kerf 4 mm at -45
degrees: 1.414 mm under). That is an open defect of `lithocam.discsaw`, not fixed on this branch.

The start of a program is the post's own approach: the ram to `safe_z` of the machine file, then C and A, then X
and Y. The planner does not plan it. Read-back 2 checks the blade height at the first position.

## 6. Posting

```python
from lithocam import bridgesaw, post
from lithocam.machine import Chain

machine = "examples/gcode_machines/example_bridge_saw_5axis.json"
chain = Chain.load(machine)
plan = bridgesaw.sequence(chain, cuts, rules)
recs = bridgesaw.records(chain, plan, blade, rules, None)
texts = post.write_gcode(recs, machine)
first = post.compare_gcode(recs, texts, machine)          # read-back 1
second = bridgesaw.readback(texts, machine, plan)         # read-back 2
assert first.ok and second.ok
```

- Records. Every motion record carries the blade-centre pose and the `rotary` hint `[C, A]`. The post verifies the
  hint and never trusts it. The pose z axis is minus the spindle axis, because the post reads the tool axis as
  minus the pose z. `q` holds the joint values in SI units in the URDF order.
- Per cut: rapids along the way points to the lead-in, then three cutting records. The plunge to the start and the
  rise to the lead-out run at `plunge_feed`, the cut at `feed`. C and A are constant in them. A list whose cutting
  points differ in C or A is refused (`rotary_in_cut`).
- The program starts with a manual tool change that names the blade, the spindle at `rpm` and the water, all
  through the machine's `io`.
- `work_frame` is the work frame in the base frame the poses are written in (4x4, metres), or `None`. The post
  takes the same frame.
- `tcp: false` (the example): the X, Y, Z words are the machine's axis values. `tcp: true` posts the blade centre.
  A control that programs the blade's lowest point is not covered.
- `records` posts only a list that `sequence` returned, in that order, with the same rules and blade.

## 7. The two read-backs

Read-back 1 is `lithocam.post.compare_gcode`: every record reappears in order, the blade centre within two units of
the last decimal, the tool axis within tolerance, the rotary words equal to the hint.

Read-back 2 is `bridgesaw.readback(texts, machine, axis_cuts, work_frame=None)`. It reads the posted words through
`post.gcode_points` (forward kinematics of the chain) and compares with the plan:

| Check | Tolerance |
|---|---|
| Each planned cut appears once and in order: one run of three cutting blocks per cut, after a rapid | exact count |
| C and A of the cut | half a unit of the last rotary decimal |
| C and A do not change inside the cutting blocks (`rotary_in_cut`) | exact |
| The blade plane and the bevel | four times the rotary tolerance |
| The blade centre at the lead-in, the start, the end and the lead-out | two units of the last decimal |
| The cut line: the kerf mid-plane at the slab top, at the start and the end | (linear tolerance + 2 R x rotary tolerance) x (1 + 1 / cos(bevel)) |
| The depth, at the kerf mid-plane | the same |
| Every motion block against the limits of the chain | the limits |
| A block that turns C or A is a rapid, and the blade's lowest point stays `clearance` above the slab top from its start to its end, sampled each degree | linear tolerance |
| No rapid ends with the blade's lowest point lower than `lead_clearance` above the slab top | linear tolerance |

`.ok` is the verdict and `.lines` the report, one line per cut and one per failure. For a horizontal blade the cut
line and the depth are not defined and the blade centres are compared alone. `work_frame` is checked and otherwise
not used: the program holds axis words, which do not depend on it. A program split into subprograms reads back (a
test). A program split into standalone files (`split: "files"`) adds restart blocks; it is not tested and not
covered.

The pole. At A = 90 the tool axis does not change with C, and with TCP on the blade centre does not move either.
The pose cannot show a wrong C word there. Read-back 1 catches it by the hint. Read-back 2 catches it by the plan's
angle. Both are tested with a hand-built horizontal cut and a tampered C word.

## 8. Named heuristics

No public rule was found for any of these (READING A5). Each is the project's own choice. A fabricator's review is
pending.

| Name | Rule | Where |
|---|---|---|
| plunge in the blade plane | Entry and exit are straight moves in the blade plane between the pass depth and `lead_clearance` above the top, at `plunge_feed` | `straight_cut`, `mitre_cut` |
| equal step passes | n = ceil(depth / stepdown) equal passes, alternating with `both_directions` | `straight_cut`, `mitre_cut` |
| overcut by run-out | A free end is overcut by e(d) + `corner_clearance`. The rule of `discsaw.profile_cuts` | `straight_cut`, `mitre_cut` |
| stand-off from a body | A blocked end stops with the top chord `corner_clearance` before the body | `straight_cut`, `mitre_cut` |
| turn at the safe height | Rise, set A, set C, traverse, plunge; the head turns only `safe_height` above the top | `sequence` |
| next pass in the plane | The next pass of the same line is reached in the blade plane at the lead height | `sequence` |
| least head turn | One head direction per cut by a shortest-path pass; cost total \|dC\|, tie to mid travel | `sequence` |
| caller's order | The cut order is not changed here. An order policy belongs to the slab workflow | `sequence` |

## 9. Refusals

Typed refusals are `MachineRefused` with a `refusal` (`code`, `reason`, `detail` with the value and the limit).

| Code | Raised when |
|---|---|
| `value_unset` | A field, a point or a rule is missing or `None` |
| `value_not_finite` | A value is NaN, infinite, a bool or a text |
| `value_out_of_range` | A finite value outside its range (section 2), a thickness or a depth that is not positive, an unknown `side`, a body bevel above 75 degrees, a cut line without length |
| `tilt_limit` | A bevel above 75 degrees, or a cut whose A lies outside the tilt limits |
| `c_windup_limit` | A cut has no head angle inside the C limits. The detail holds the needed angles and the limits |
| `travel_limit` | X, Y or Z of a cut point or a way point lies outside its travel |
| `ik_residual` | The head cannot reach the cut's plane, or the given angles are not on it |
| `rotary_in_cut` | The cutting points of a cut differ in C or A |
| `bed_too_thin`, `blade_depth_limit` | Section 4, rules 1 and 2 |
| `blade_runout_exceeds_edge` | Section 4, rule 6 |
| `blade_overcut` | A complete cut that a body forbids, or a cut list that enters a body |
| `collision` | A lead point with the blade under the slab top |

`value_out_of_range` is this module's own code (`bridgesaw.OWN_CODES`). The code list of the machine layer
(`lithocam.machine.refusal.CODES`) has no code for a finite value outside its range yet; the layer can adopt this
one. Its detail holds `where`, `value`, `rule` and the bound (`lo` or `hi`) when there is one.

A `MachineError` without a code marks an input that cannot be read as written: an unknown field, an object of the
wrong kind, a chain that is not a bridge saw, a list that was not sequenced.

A program with a word that the G-code read-back of the post does not model (an arc on a machine that fits none,
G91) is refused by `post.gcode_points` with `gcode_not_modelled`. Read-back 2 then reports FAIL for the whole
program.

## 10. Example: the L-shaped tread

The tread of `examples/disc_saw_slab.py` on the example machine file. All values are EXAMPLE or test values.

| Value | EXAMPLE | From |
|---|---|---|
| Machine | `example_bridge_saw_5axis.json` | READING D1 envelopes; pivots and bodies assumed (docs/MACHINES.md) |
| Blade 350 mm, kerf 3.2, flange 100 mm | example | `examples/disc_saw_slab.py` (its KR120 blade); 350 mm is also the smallest blade of READING D1 |
| Its core 2.4, guard 180 mm and 100 degrees | assumed | no public source (READING A3) |
| Blade 625 mm | EXAMPLE | READING D1, blade 350 to 625 mm (median of the makers' largest blades 625, range 400 to 825) |
| Its kerf 4, core 3, flange 160, guard 320 mm and 100 degrees | assumed | no public source (READING A3 lists one flange, 213 mm for an 825 mm blade) |
| stepdown 10 mm | example | `examples/disc_saw_slab.py` |
| clearance 1, corner 2, lead 2, through 1 mm | example | the defaults of `discsaw.profile_cuts` |
| bed 30 mm | assumed | the bed of the example machine file |
| safe height 50 mm | assumed | no public rule (READING A5) |
| feed 1500, plunge 300 mm/min, 1500 rev/min | test values | not a cutting recommendation |

A 30 mm slab lies on the bed top. Edge 0 of the tread is an undercut mitre of 45 degrees, the other five edges are
vertical. The part with its bevel is the keep-out body. Two cases:

| | 350 mm blade | 625 mm blade |
|---|---|---|
| Position of the tread | the example's own: a corner on the origin of the work frame | 800 mm and 600 mm from there |
| Cut passes | 25: 5 on the mitre edge, 4 on each other edge | the same |
| Remainders at the reflex corner, one per edge | 82.76 mm at the bottom, 2 mm at the top | 112.72 mm at the bottom, 2 mm at the top |
| Head angles | A 45 on the mitre edge, then C alternates between 0 and -90; total head turn 450 degrees | the same |
| Program | 166 lines | 166 lines |
| Read-back 1 | PASS, 118 of 118 records | PASS, 118 of 118 records |
| Read-back 2 | PASS, 25 of 25 cuts, 120 motion blocks inside the limits, 6 turns | the same |

Results of `test_bridgesaw_post.py`, 2026-11-28, on the example machine file of dev/machine-chain 935fe01 (assumed
ram origin -925 mm).

The 625 mm blade does not reach the mitre at the example's own position: `travel_limit`, the carriage would stand
at -72.92 mm at the lead-in of the first pass. Its vertical cuts post and read back there. This follows from the
assumed pivot offsets and table position of the example file. It says nothing about a real machine.

Green tests are not acceptance. The owner checks the program and the motion by eye (truth criterion c).

## 11. Not covered

- A cut order policy, a slab layout, sink cutouts as a whole and freed pieces: the slab workflow (stage B).
- A fixed side of the spindle for a vertical cut. Both head directions are always candidates.
- The width of the flange and the guard along the spindle, and the motor housing in the depth rules. The collision
  cell checks the bodies of the machine file.
- Collision of the head with clamps, neighbours or the slab on the way. This module proves the blade height only.
- Blade wear, deflection, feed adaptation, and any cutting data. Feeds and speeds are the caller's.
- An endless head joint, a tilting table, a control that programs the blade's lowest point.
- A hardware gate. No program was run.
