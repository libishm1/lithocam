# CNC diamond wire saw export

`lithocam.wiresaw_cnc` writes ISO G-code and DXF for CNC diamond wire saws. One exporter serves four axis layouts. A machine definition (JSON) holds everything that differs between machines. The definitions shipped here are placeholders. No machine manual was used. Every value that matters must be set from the real machine before a program runs on it.

Demo: `python examples/wiresaw_cnc_demo.py OUTDIR`. Tests: `python/tests/test_wiresaw_cnc.py`. The module needs numpy only.

The fourth layout, `xyuvc`, is a 5-axis gantry saw. `lithocam.wiresaw_gantry` plans it: the machine chain, the table angle and the collision checks. Demo: `python examples/wiresaw_gantry_demo.py OUTDIR`. Tests: `python/tests/test_wiresaw_gantry.py`. It needs numpy, and manifold3d for the hull tests. Simulation only.

## Layouts

| Layout | Axes (logical) | Cuts |
|---|---|---|
| `xy` | trolley, height | plane profile in the wire plane |
| `xyc` | trolley, height, table | indexed profiles (table fixed per setup) and coordinated turning (table moves with the cut) |
| `xyuv` | trolley, height, height2, optional trolley2 | ruled surfaces: two wire-end carriages, the wire is the straight line between them |
| `xyuvc` | trolley, height, height2, table, optional trolley2 | ruled surfaces on a gantry saw with a turntable. The table is indexed: it turns between sweeps, never inside a cut |

Frame. The wire is a straight horizontal line. The trolley moves it across the stone, the height axis lifts it, and the wire plane is the trolley-height plane. Profiles are given directly in machine coordinates of that plane (x = trolley, y = height). Part-to-machine placement is the caller's job, except for ruled faces, which take a frame (below).

### xy

`Setup2D(profile, waste="outside")`. The profile is a `Profile` of lines and arcs, open or closed. Build it with `Profile.from_points`, `Profile.from_bulge` (DXF bulge convention) or from `Seg` objects. `waste` is `outside` or `inside` for a closed profile (the part is on the other side) or `left` or `right` of the direction of travel.

### xyc, indexed

`Setup2D(profile, table_deg=a)` per setup. A 4-sided column is the same side profile at 0, 90, 180 and 270. Between setups the wire stops, the table turns, and the wire moves to the next lead-in.

### xyc, coordinated

`CoordSetup(profile_sz, deg_per_mm, waste="+s")` for turned shapes such as balusters.

The wire plane contains the table axis. The axis stands vertical at trolley position `table_axis_trolley` (x0). The profile is given as (s, z): radius from the axis and height. The wire is a horizontal line at distance s from the axis, so over a full turn it removes everything beyond radius s. With s following the profile the envelope is the surface of revolution r(z) = s(z). The motion is X = x0 + s, Z = z, C = theta, interpolated linearly in each block. The table angle follows the path length, theta = theta0 + deg_per_mm times the length from the path start, and no block turns the table more than `max_step_deg`. The wire centre follows the profile offset by the wire radius to the waste side (larger s for outside turning). A large angle step makes the envelope a polygon. Wire tilt, wire bow and wire sag are not modelled.

### xyuv

`ruled_face_setup(face, machine, frame, ...)` turns one face of the ruled-face JSON (`lithocam.wirepath.load_ruled_json`) into a `RuledSetup`, rows of (x0, h0, x1, h1).

- `frame` names the part axes that become the machine trolley, depth (along the wire) and height directions, for example `("z", "y", "-x")`. It must be a rotation, so a mirrored part cannot be cut by mistake.
- Each ruling is moved by the wire radius along its outward normal. Then it is cut by the two carriage planes (fixed depth positions, by default the mid depth of the face plus or minus half `carriage_spacing`). The two intersections are the wire-end positions.
- A ruling must run within `max_depth_angle_deg` (default 60) of the depth axis, so the wire can span it.
- If the machine has no `trolley2` axis, the wire must stand in a plane of constant trolley position. The helper and the planner refuse otherwise.
- Rulings are sorted along the trolley. The planner refuses a sequence that is not monotone in trolley position (no going back, no repeated position), and checks every end position against the travel limits and the wire tilt against `max_wire_tilt_deg`.
- Move lines carry all four words: `G1 X.. Y.. U.. V.. F..`.

The twisted column in the demo has rulings that rotate in plan with height. Its faces need a wire tilt of about 28 degrees at the top. The placeholder limit is therefore 30. A machine limited to 20 degrees refuses this part, with a message.

### xyuvc, the 5-axis gantry saw (`lithocam.wiresaw_gantry`)

The machine. Two columns stand either side of a rail. Each carries a wire-wheel carriage with its own height. The straight wire runs between the two carriages. The block stands on a turntable on a rail trolley. The axes:

| Logical axis | Word in the example | Moves |
|---|---|---|
| `trolley` | X | the block along the rail |
| `height` | Y | the carriage on column 0 |
| `trolley2` | U | column 1 along the rail (wire yaw). Optional: a file without it is a 4-axis machine |
| `height2` | V | the carriage on column 1 |
| `table` | C | the turntable |

No maker names its five axes in public (reading of 2026-11-28). This choice of the fifth axis is an assumption.

Meaning of the words. X, Y are the wire end at column 0 and U, V the wire end at column 1, along the rail and in height, relative to the table axis and the work origin. C is the table angle. These are the xyuv words with a table added. With C = 0 and the same placement the rows equal those of `ruled_face_setup` (a test).

The chain. The machine file holds a `chain` (`lithocam.machine`, docs/MACHINES.md): the trolley, the turntable with the frame `work`, column 0 with its carriage and the frame `wire0`, column 1 with its carriage and the frame `wire1`, and the span `wire` between the two frames. The joints carry the roles `trolley`, `table`, `height`, `trolley2`, `height2`. In the example the word map is trolley = -X, column 1 = U - X, heights = Y and V. The planner checks the chain before it uses it: the rail square to the table axis, the heights along it, the work origin on it, and the meaning of every word at three test poses. A chain that fails is refused. Nothing about the geometry is assumed.

Mapping a sweep, `sweep_axes(group, leads, machine, chain, table_deg, part_on_table)`.

- The input is one group of `lithocam.wireplan` (ordered rulings with their kerf normals) and its leads from `lithocam.wireplan.leads`. `part_on_table` places the part frame on the table. It is required.
- Each ruling is moved by the wire radius along its normal, placed on the table, turned by the row's table angle and cut by the two carriage planes. The joint values follow exactly. The wire ends, the tilt and the yaw are then read from the chain's forward kinematics.
- tilt = atan2(|h1 - h0|, hypot(depth, x1 - x0)). yaw = atan2(|x1 - x0|, depth). Above the limits: `wire_tilt_limit`, `wire_yaw_limit`.
- Every joint is checked against the chain's limits and every word against the definition's `limits` (`travel_limit`).
- The rows must advance one way along the rail (`not_monotone`), as on xyuv.
- A machine without `trolley2` keeps both wire ends in one trolley plane. The trolley takes the mean of the two ends. The difference is reported, and above `x_tol` it is `wire_out_of_plane`.
- Every row carries its own table angle. This layout indexes the table, so rows that differ are refused (`table_move_in_cut`). The rule is a check on the data. The mapping itself takes any angle per row.

Table angle, `choose_table`. The candidates are the caller's `table_candidates_deg` plus the two angles that put the group's mean ruling direction on the wire axis. Each is written as the program will hold it (0 to 360, the definition's decimals) and evaluated in full: the mapping, then the collision checks. The feasible one with the least maximum tilt wins, then the least maximum yaw, then the least turn from the previous angle. None feasible is `no_table_angle` with the reasons of every candidate. The tilt of a line does not change when the table turns about the vertical, so on this machine the yaw decides.

Collision checks, `check_sweep`. The obstacles are the stone present before the cut (the voxel stock of the cut order through `grid_sdf`, a lower bound), the finished part (`mesh_sdf`, exact), the fixtures on the table (a signed distance in the table frame, required) and the trolley deck and turntable of the chain.

| Check | Method | Refusal |
|---|---|---|
| wire against part, between rulings | `chord_sag` | `wire_sags_into_part` |
| wire against fixtures, trolley, table | `wire_band`, wire radius + step sqrt(2)/2 | `wire_hits_fixture` |
| stone inside the end margins of the wire | `wire_band` on the two end zones | `wire_span_short` |
| wheels, carriages, columns against stone, part, fixtures, trolley, table | `hull_vs_sdf` on the hull of each body between two rows | `frame_hits_stone`, `frame_hits_part`, `frame_hits_fixture`, `frame_near_stone` |
| the table turn at the park position | `rotational_volume` of block, table bodies and fixture box against every frame body and the stopped wire | `table_turn_blocked` |
| every rapid between the cuts, wire stopped | `plan_transit`: the wire and every frame body, block by block, with `hull_vs_sdf` | `collision`, naming the move |
| a missing input | | `fixture_not_checked` (no fixture, or a fixture without a `box`), `sag_not_checked` (no part mesh), `collision_not_checked` (no stone) |

The wire is sampled in joint space, as the machine moves it. A wheel or a disc enters as a polygon drawn around its circle, so its hull holds the round body. Every distance from `lithocam.wireplan` is a lower bound. A refusal can be a cut or a rapid that would have been clear. The reverse cannot happen.

Hulls. A body that moves along one of its own edges gives collinear points. The hull routine of `lithocam.wireplan.hull` then sometimes returns a plane that cuts the body (measured: 1 of 400 prisms moved along their axis left an input point 595 mm outside). The gantry planner builds every hull through a routine that leaves such points out and verifies that the hull holds its own points. For that reason it tests the frame bodies with `hull_vs_sdf` row by row and does not use `sweep_check`.

Rapids, `plan_transit`. No move is posted that was not proven clear. Between the cuts the wire is stopped and moves by rapid blocks. The moves are: from the park position to a lead-in, from a lead-out to the next lead-in at the same table angle, from a lead-out to the park position before a table turn, and to the park position at the end of the program.

- A rapid block changes either X and U (travel) or Y and V (heights). Each wire end and each frame body then depends on one changing word. So the check holds for any interpolation of the block by the control: the wire stays inside the hull of its four end points and a body inside the hull of its two positions.
- A control may run the axes of a rapid block out of step. The tilt, the yaw, every joint and every word are therefore checked at every mix of the two end values. A leg is cut into the fewest blocks that keep them. This is why a long travel posts as several blocks.
- The obstacles are the stone present at that moment (the stone before the next cut; after the last cut, the stone before it), the part, the fixtures, the trolley and the table. The clearance is that of `rules.sweep`.
- Three paths are tried in order: travel at the present heights and then change the heights; change the heights and then travel; lift both carriages to the park heights, travel and descend. The first path with every block proven clear is taken.
- With no path proven the plan is refused with `collision`. The refusal names the move and, per path, the body, the obstacle and the distance. There is no unchecked state.
- The stone bound of a voxel stock cannot prove more than about its band of cells (60 mm for a 20 mm cell). A lead must start that far outside the stone, or the rapid to it is refused. The example job uses a lead clearance of 120 mm.

The start. The first block of a program goes to the park position from a position the planner does not know. It is not checked. Every file header states the precondition: `(PRECONDITION: start with the machine at the park position X.. Y.. V.. U.., wire stopped. The first move to it is not checked)`. With the precondition met the block has zero length. The program ends at the park position.

Planning, `plan(groups, order, leads, machine, chain, part_on_table, rules, stock, part_mesh, fixture_sdf, feed)`. Per group in the checked order: the table angle and the checks of the sweep. Then the table turn and every rapid between the cuts. `GantryRules` holds the caller's values: `table_candidates_deg`, `x_tol`, `end_margins` (None for the file's; a job may ask for more, never for less), `park` (None for the chain's), `sweep` (`SweepRules`) and `chord` (`ChordRules`). The feed has no default. Refusals are collected in the plan. An input that is missing or not a finite number raises a typed refusal (`value_unset`, `value_not_finite`).

Posting and read-back, `write_checked(plan)`. The rows post through `gcode_files` as `RuledSetup(samples, table_deg, park, approach, retract)`. `approach` and `retract` are the waypoints of the checked rapids. The table turns at the park words, wire stopped. Then the checked rapids take the wire to the first row and the wire starts:

```text
G0 X-2800.000 Y1800.000 U-2800.000 V1800.000
G0 C330.000
G0 X-2320.452 Y1800.000 U-2320.452 V1800.000
...
G0 X-402.259 Y1800.000 U-402.259 V1800.000
G0 X-402.259 Y946.613 U-402.259 V1121.591
G0 X-402.259 Y93.227 U-402.259 V443.181
M3
G1 X-278.517 Y110.406 U-278.517 V460.360 F60
```

The read-back compares the whole program with the plan. A plan with a refusal is not posted. A program that fails its read-back is not handed out. The tolerance is two units of the last written decimal.

- Every block of every file is the block the plan posts: the same G and M numbers, the same word letters, the axis words within the tolerance, the feed within its rounding, every other word exactly. A changed feed, a wire speed word, a coolant change, a dwell or an operator stop that the plan does not hold fails.
- The motion blocks are the plan's moves, one for one and in order, rapids included. The feed word of every cutting block is the plan's feed.
- For the start row and every cutting block the wire is computed from the words by the chain's forward kinematics (`wire_from_words`). Both wire ends are compared with the planned row. Independently of the mapping, both must lie on the planned ruling moved by the wire radius along its kerf normal. That closes the loop on a mapping error, which would put the same wrong rows into the plan and the program.
- Every block is inside the chain's joint limits. The wire runs in every cutting block and is stopped in every rapid. The table stands still inside every cut and turns only at the park words.

Reported, not compensated. The sag of the wire between rulings (the least distance of the chord check), the wire length and the 4-axis plane difference are in the plan. Wire bow, lag behind the feed and catenary sag are not modelled. Nothing is added to the path for them.

Not checked or not modelled.

- The first block of the program, to the park position. It is the operator's stated precondition (flag `start`).
- The wheels, carriages and columns against each other.
- Wheel swivel, a table tilt axis, and the shift of the wire's tangent point on a wheel with tilt. The wire ends are the fixed frames `wire0` and `wire1`.
- A freed piece that stays in place after its cut is an obstacle only as far as the cut order's stock model holds it.
- Closed interior profiles that need wire threading (`closed_interior`), plane profiles and coordinated turning on xyuvc, feed adaptation to the wire load.
- The table turning inside a cut. That is a second layout and is not built. The data already carries a table angle per row for it.

The example file `examples/wiresaw_machines/example_gantry_xyuvc.json` is a placeholder. It matches no real machine. Only three stone makers gave usable numbers. From the reading: wire tilt 20 degrees, an endless turntable, a trolley deck of 1400 x 2000 mm, a wire of 8.8 mm. Everything else is assumed and labelled so: the column spacing, every travel, the yaw limit, the end margins, the wheel diameter, every body section and the park position. A clean result says nothing about a real machine.

## Machine definition fields

| Field | Meaning |
|---|---|
| `name`, `notes` | free text |
| `layout` | `xy`, `xyc`, `xyuv`, `xyuvc` |
| `axes` | logical axis to letter. Logical names: `trolley`, `height`, `table`, `height2`, optional `trolley2`. Any capital letter except the program words G M F N P D I J K O. Letters must be unique |
| `limits` | logical axis to [lo, hi]. Absent means unchecked. Checked on every planned position |
| `table_unwind` | `continuous` (the written angle is unbounded, limits apply, the next setup uses the equivalent angle nearest the current one), `wrap360` (written angle in 0..360, a coordinated cut that crosses a multiple of 360 is refused), `rewind` (as continuous, then a rapid back into 0..360 at the end) |
| `table_axis_trolley` | trolley position of the table axis, for coordinated turning |
| `feed_mode` | `G94` (mm/min) or `G93` (inverse time, 1/min) |
| `rotary_feed_deg_min` | table speed. Needed for G93 with a moving table, and used in the time estimate |
| `arc_plane` | `G17`, `G18`, `G19`, or null to flatten arcs to lines |
| `arc_first`, `arc_second` | which logical axis is the first and second axis of the arc plane. Counter-clockwise in (trolley, height) is G3 when trolley is first, else G2 |
| `arc_words` | centre-offset word per logical axis, I, J or K |
| `chord_tol` | chord tolerance when arcs are flattened |
| `kerf_mode` | `cam` or `g41` |
| `d_register` | number after D for G41 and G42 |
| `wire_diameter` | the offset is half of it |
| `offset_join`, `mitre_limit` | `round` or `mitre` joins at outside corners. A mitre longer than the limit (in offsets) falls back to a round join |
| `m_wire_start`, `m_wire_stop`, `m_coolant_on`, `m_coolant_off`, `m_program_end` | M numbers. Coolant and end may be null |
| `header`, `footer` | lines copied into every file |
| `line_numbers` | step of N words, 0 for none |
| `max_lines` | split into files of at most this many lines |
| `decimals` | decimal places of every coordinate |
| `corner_dwell_s`, `dwell_in_ms` | `G4 P` at profile corners, in seconds or milliseconds |
| `corner_angle_deg`, `corner_slowdown_factor`, `corner_slowdown_length` | a turn above the angle is a corner. Feed is multiplied by the factor within the length either side of a corner |
| `lead_in`, `lead_out` | lead lengths in mm. A setup can override them |
| `carriage_spacing`, `max_wire_tilt_deg` | xyuv and xyuvc wire geometry |
| `max_wire_yaw_deg` | xyuvc with `trolley2`: largest wire yaw from the depth axis in plan |
| `end_margins` | xyuvc: [mm at carriage 0, mm at carriage 1] of wire next to each wheel that must stay free of stone |
| `sources` | field name to a text that says where the value comes from |
| `placeholder` | true for an example file that matches no real machine |
| `chain` | the machine chain (docs/MACHINES.md). Required by `lithocam.wiresaw_gantry` |

Load and save with `MachineDef.load(path)` and `MachineDef.save(path)`. Unknown fields are refused.

An xyuvc file must state `wire_diameter`, `carriage_spacing`, `max_wire_tilt_deg`, `end_margins`, `limits`, `sources`, `feed_mode`, `decimals` and `table_unwind` itself. None is taken from a default. It needs `max_wire_yaw_deg` when it has `trolley2`, a travel for every linear axis, a travel for the table unless `table_unwind` is `wrap360`, and a `sources` entry for each of these values. A missing one is the typed refusal `value_unset`. One that is not a finite number is `value_not_finite`. `table_unwind` `rewind` is refused for xyuvc.

## Kerf

`cam`. The exporter offsets the profile by the wire radius to the waste side and writes the wire-centre path. Lines offset by their normal, arcs change radius. Outside corners get a round join (an arc about the corner) or a mitre. Inside corners are trimmed at the intersection of the offset segments. The exporter refuses when a segment vanishes, when the offset path crosses itself, and when any point of it comes closer to the profile than the wire radius. The last two cover slots and notches narrower than the wire diameter.

`g41`. The nominal profile is written. The lead-in block carries `G41 D<n>` when the waste is on the left of travel and `G42 D<n>` when it is on the right. The lead-out block carries `G40`. The controller D register must hold the wire radius, and the file header says so. The lead-in and lead-out must be at least one wire radius long. The exporter still computes the offset path, to run the same refusals and checks. Coordinated turning and ruled surfaces use `cam` only.

Offsets are applied in the wire plane normal to the path. For xyuv the offset is along the face normal, perpendicular to the wire.

### Leads

The lead-in is a straight line tangent to the start of the path. An open profile leaves along the end tangent. A closed profile leaves by retracing its lead-in, so rotate the start (`Profile.rotated_start`) to a convex vertex or an edge where the lead-in lies in waste. The exporter checks that the wire-centre lead lines stay at least one wire radius from the profile. It has no stock model, so rapids between setups are not checked against the stone or the fixture.

## Outputs

G-code, `write_gcode(job, machine)` returns one text per file.

- Header: comments, the `header` lines, then `G21 G90 G94|G93` and the arc plane.
- Order per setup: table rapid, rapid to the lead-in start, wire start, cuts, wire stop. Coolant on at the start, off and program end after the last setup.
- Every motion block carries its G word, every cutting block carries F (G94) or the inverse-time F (G93). There is no default feed. A missing or zero feed raises `FeedError`.
- Each file is a full program with wire start before its first cut and wire stop after its last. `check_program` verifies this on every file written.
- File split. A continuation file starts with the same header, coolant on, wire start if the wire was running, and a `G0` to the last position of the previous file. The split never falls inside a G41 or G42 span. If the span does not fit, the exporter refuses.
- `parse_gcode(text)` gives blocks. `gcode_positions(text, machine)` gives the modal position after every motion block in logical axes, with arc centres. The tests compare these with the planned path to the written decimals.

Reading a program back. `gcode_positions` and `check_program` accept the words that `readback_words(machine)` lists and refuse every other one. The refusal is a `ProgramError` with the typed refusal `gcode_not_modelled`, the line and the word. A reader that skipped a word would report positions the machine never takes.

| Accepted | Words |
|---|---|
| G | G0 G1, G4, G21, G40, G80, G90, the file's feed mode (G94 or G93, not the other). With `arc_plane`: G2 G3 and that plane. Without: G17 G18 G19 (no arc is read). With `kerf_mode` `g41`: G41 G42. A work offset G54 to G59 only when it stands in the file's `header` |
| M | the file's wire start and stop, coolant and program end, and M0 M1 M2 M30 |
| Letters | the machine's axis letters, F, S, O, P in a dwell block, D with G41 or G42, the arc centre words in an arc block |

Refused, among others: G91, G20, G92, G52, G28, G53, a canned cycle, an unknown G or M number, an axis letter the machine does not have, an axis word twice in a block, two motion words in a block, an axis word before any G0 or G1 or after the program end, and text that is no word. A `header` or `footer` line with such a word stops the writer, because `gcode_files` reads every file it writes.

DXF, `write_dxf(job, machine, lwpolyline=False)` returns text.

- The wire-centre path in the wire plane, one layer per setup (`S1_NAME`). With G41 the nominal path is added on `S1_NAME_PROG`. xyuv writes the two carriage paths on `_END0` and `_END1` in (trolley, height) coordinates. Coordinated turning writes the path in (trolley, height) and drops the table angle.
- Default is R12 (`AC1009`) with LINE and ARC. `lwpolyline=True` writes one LWPOLYLINE with bulges per path (`AC1015`, R13 or later). Arcs stay arcs even when the G-code flattens them.

Planning. `plan_job(job, machine)` returns a `Plan` of moves and events without text. `Plan.summary()` gives the move count, cut length and an estimated cut time (cut length over feed, or table angle over `rotary_feed_deg_min` when slower, plus dwells).

## What was assumed

There is no machine manual behind this. All of the following are assumptions to confirm on the real machine.

1. Words, order and spelling. Absolute metric positions (`G21 G90`), `G0` rapids, `G1` cuts, `G2` and `G3` arcs, one block per line, comments in parentheses. M numbers are placeholders.
2. Wire start and stop, coolant and program end are M-codes, and the wire must run before the first cut.
3. Cutter compensation (`G41`, `G42`, `G40`, `D`) is accepted for a wire, with D holding a radius, and compensation can start on a straight lead-in block. Unconfirmed for stone wire saws. `cam` mode does not depend on it.
4. Feed. G94 gives the cutting speed in the wire plane. With a moving table in G94, controllers differ on how rotary degrees count, so G93 is the portable choice and G94 with coordinated turning should be checked. In G93 the F word is 1 over the block time. Real machines may adapt the feed themselves (wire tension, motor load) and treat F as a limit.
5. Arc planes and the direction of G2 and G3 for the chosen axis pair. Set `arc_first`, `arc_second` and `arc_words` from the manual. If unsure, set `arc_plane` to null.
6. Table. Degrees, which direction is positive, whether the controller wraps at 360, and whether it accepts moves beyond 360. The three unwinding rules cover the usual choices.
7. Coordinated turning. A straight wire at distance s from the table axis makes a cylinder of radius s. The table axis is vertical and in the wire plane. The table angle per mm and the largest step per block are cut-quality choices, not machine facts.
8. xyuv. The two carriages hold the wire ends at fixed depth positions and `carriage_spacing` apart, heights are absolute, and a block moves both ends together so the wire is straight between them. Whether the controller takes absolute or incremental U and V is a global setting there, and this exporter writes absolute.
9. Lead-in and lead-out lengths must exceed the wire bow. The placeholder is 60 mm. No bow model is used.
10. Dwell `G4 P` at corners and the corner slowdown come from wire EDM practice. For stone they are options, off by default.
11. File limits. Some controllers limit program size. `max_lines` splits files. A real limit may also be in bytes or in a native segment format.
12. DXF scale and units are millimetres, and the target software reads R12 LINE and ARC.
13. Travel limits are rectangular and independent per axis. Wire tilt limit is a single angle. Collisions with the stone, fixture, table and frame are not checked on xy, xyc and xyuv. On xyuvc `lithocam.wiresaw_gantry` checks them inside each sweep and for the table turn, against the placeholder geometry of the machine file.
14. xyuvc. The fifth axis is the offset of column 1 along the rail, and the turntable is indexed. No maker states either in public. The wheel diameter, the column spacing, every travel, the yaw limit and the end margins have no public source.

## Adapting a definition to a real machine

1. Copy the closest `examples/wiresaw_machines/generic_*.json`. Rename it.
2. Set `axes` to the letters of the machine and `limits` to its travel. Add `table_axis_trolley` for turning.
3. From the manual: M numbers, `feed_mode`, whether arcs are interpolated and in which plane, G41 support and the D register. Start with `kerf_mode` `cam` and `arc_plane` null. Change them one at a time.
4. Set the wire diameter to the real wire including the beads.
5. Set `header` and `footer` to the lines the controller requires (program number, safety lines, tool or wire data).
6. Set `max_lines` and `decimals` to what the controller accepts.
7. Export a short profile and read it on the controller simulator or on the machine without wire, stone and spindle power. Check axis directions, the table sense, arc directions and compensation side. Only then cut.
8. Keep the definition under version control next to the programs.

Safety. A generated program is not checked against the stone, the fixture or the machine envelope beyond the travel limits. The xyuvc planner adds collision checks for each sweep, for the table turn and for every rapid between the cuts. It does not check the first move to the park position, and its machine geometry is a placeholder. A person who knows the machine must review the first program of each kind and run it dry.

Freed pieces. This exporter has no stock model, so it does not say which pieces a cut frees or where they go. The studio's `wire_ruled` step does (`lithocam.offcut`, see docs/STUDIO.md, "Freed pieces after a wire cut"): mass, support, tipping direction, fall zone, and operator stops to wedge the kerf, secure the piece and remove it, which post as `M0` with a comment in G-code. Run the same faces through `lithocam.offcut.CutSequence` to check a CNC wire program's pieces before cutting.
