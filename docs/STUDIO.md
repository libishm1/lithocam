# lithocam studio

The studio is a desktop program for stone CAM on industrial robots. It holds a cell (robot, spindle, turntable),
a part and its stock, a tool library and programs. It simulates the programs and writes controller code.
Robots: UR10e (URScript), KUKA KR120 R2500, KUKA KR 480 R3330 MT and KR 500 R2830 MT (KRL), and ABB IRB 6700-200/2.60
(key `irb6700`, RAPID; the turntable can be driven as external axis E1). The robot programs are for simulation
until a cell passes its hardware gate.

Start it with `python -m lithocam.studio [station.lcs.json]` (needs the `studio` extra: PySide6).

## Layout

- Top: the Station toolbar (files, Examples, part, views, teaching, Generate, Post) and the Machining toolbar
  (setup and one menu per operation family, collision checks, turntable, post dialect).
- Left: the work tree (station, robot, spindle, work frame, part, stock, targets, programs and their steps) and the
  Objects tabs (operation palette, tool library). Drag palette items onto a program to insert steps; drag steps to
  reorder them.
- Centre: the 3D cell view and the simulation bar.
- Right: the robot panel (joints, TCP pose, Cartesian jog, targets) and the properties of the selected step.
- Bottom: joint trajectory plot, log and posted program.

## Station page

Click the Station item in the work tree. The settings there change the posted program.

- **Work frame**, **robot feed factor**, **tool length override**, **rapid speed near the stone**.
- **Material.** The list is `lithocam.materials.available()`. A name without cutting data is marked. The tooltip is the
  material's `report()`: which quantities are sourced, snippet only or missing.
- **Table driven by.** `Operator` (the program stops while the operator turns the table), `E1` (the table is a
  coordinated external axis of a KUKA or ABB controller) or `PLC through I/O` (a request output and a done input of the
  cell I/O). `E1` is disabled for the UR10e, with the reason in its tooltip: a plain UR has no external axis. A mode the
  cell cannot run is shown under the fields, in red.
- **E1 travel, speed and largest step per ruling.** Fields marked `[placeholder]` hold the defaults of
  `program.TABLE_E1_DEFAULTS` until you set them. None of them comes from a real table. They are enabled in E1 mode.
- **Cell I/O** and **G-code machine.**
- **Advanced: controller limits.** One group, no program step. It holds the program size limits of the robot's
  controller (`lithocam.controller`): max lines per module, optional max bytes, module naming, a note and the source of
  the numbers, with a badge for the state: `suggested` (the suggestion for this robot and where it comes from),
  `edited` or `dry-run passed` (date and place). The fields are locked. **Edit controller limits** asks first (a limit
  above what the controller takes makes it refuse a module; a limit too low or a wrong naming cuts the program in
  parts at the wrong places or with names the controller rejects). After an edit the badge reads `edited` and a banner
  says to run a dry run before production. **Restore suggested** returns the default. **Dry run** builds the test
  package (three or more parts, no cutting, no tool, spindle or water, reduced speed, DRY RUN in the names), reads it
  back and saves the files to a folder. **Record outcome** stores what happened when you loaded it on the controller or
  its simulator (where, loaded and ran or refused at module N, a note); only a pass sets `dry-run passed`. **Export**
  and **Import** write and read a small JSON file with the profile, its state and history, so one shop profile serves
  several stations; an imported profile is `edited` unless the file records a pass for the same robot model and
  dialect. For the UR10e the group is inactive: URScript is posted as one file. See `docs/POSTPROCESSORS.md`.
  For a KUKA robot (KRL) the group opens with **Controller generation**: `Not chosen`, `KR C4`, `KR C2`, `KR C5`. KR C2 and
  KR C4 take different KRL and have different limits, so lithocam does not assume one: while it reads `Not chosen` (and
  neither the robot nor the cell I/O file states a default) the badge says so, a red line gives the reason, and posting
  KRL, the dry run and a KUKA plug-in post are refused. Choosing a generation loads its suggested limits (KR C4 1400
  lines, KR C2 2500, KR C5 none), records the switch in the history and limits the Post box to the plug-in posts of
  that generation. Switching away from `edited` limits, or from a recorded dry run, asks first: the limits are
  replaced (they stay in the history) and a pass for the other generation no longer counts. The dry run package and
  the posted program name the generation. The choice is a station setting, saved in the station file.

Changing the table mode makes the present simulation stale: the collision backend is built from the station on every
simulation, with a table joint when the table is driven as E1.

The wire step has three E1 parameters: `table_window_deg` (candidate table angles either side of the facing angle),
`table_step_deg` and `table_weight` (cost of a table step against an arm joint step of the same angle).

**E1 in the views.** The 3D view turns the part to the table angle of each simulation sample (`Segment.e1`), not to one
angle per segment, so the part turns while the arm moves. The stock simulation cuts at the same per-sample angle. The post
read-back checks E1 as well as the joints (`post.external_axes`) and reports `E1 read-back PASS` or `FAIL`.

## Steps

The palette lists every step with its status: done (the studio generates a path), partial or planned (kept in the
program, posted as a comment). Steps added with the hole, rest and finishing work:

| Step | Palette | What it does |
|---|---|---|
| `drill` | Holes | Peck drilling at the listed points or at the vertical holes found in the part. Peck, dwell, feed and speed are yours to set |
| `core_drill` | Holes | Stone core drilling: a clearing retract per peck (`peck` is required), optional entry orbit |
| `tap` | Holes | Rigid tapping. In at pitch x rpm, dwell, out with the spindle reversed. `pitch` and `rpm` are required |
| `bore` | Holes | An end mill bores a hole larger than itself on a helix |
| `rest` | 3-axis | Cuts only where the earlier steps left more than the threshold: from the last stock simulation, else a Z-map of the earlier milling steps, else `previous_tool_radius` |
| `engrave` | 2.5-axis | V-bit along polylines `x,y; x,y \| x,y; ...`, depth from the groove `width` or a `depth`; the tip follows the top surface |
| `chamfer` | 2.5-axis | V-bit or chamfer bit along the top outline of the part (or given `paths`) at a chamfer `width` |
| `flat_land` | 2.5-axis | Flat or bull end mill on the horizontal faces of the part, one height at a time |
| `pencil` | 3-axis | Traces the concave creases a ball-end mill touches at two or more points |
| `adaptive_raster` | 3-axis | Raster along x with the cross-feed set from the local curvature so the scallop stays below the limit |
| `polish` | Finishing | One pad pass per grit, a pad change before each, the pad axis along the surface normal |
| `disc_ruled` | Stone | Disc-saw cuts along the rulings of the part's ruled faces |
| `statue_rough` | 5-axis | Z-level roughing of one setup (table angle and tilt) on the stock the setups before it left; refuses what the holder cannot reach |
| `statue_finish5` | 5-axis | Ball finishing on the mesh in any direction, the axis in the collision-free cone, the table as E1 or indexed |
| `statue_rest` | 5-axis | Tapered-ball rest and pencil where the concave-radius map says the previous ball could not reach |
| `statue_trace` | 5-axis | V tool along the valley lines of the mesh, lifted until its flanks clear |

Details of the hole, rest and pencil methods are in `docs/OPERATIONS_HOLES_REST.md`; the statue steps in
`docs/STATUE_MILLING.md`. The Printing family (`print_gcode`, `print_planar`, `print_spiral`, `print_nonplanar`:
pellet, clay, earth and concrete extrusion with an extruder preset) is described in `docs/PRINTING.md`.

**Statue on a turntable.** `python examples/statue_turntable.py --fetch OUT` downloads the statue once into the user
cache (`${LITHOCAM_DATA}`: `%LOCALAPPDATA%/lithocam/data` on Windows, else `$XDG_CACHE_HOME/lithocam` or
`~/.cache/lithocam`; the `LITHOCAM_DATA` variable overrides it), checks its SHA-256, writes the decimated part there
and builds the stations. The Examples menu lists `examples/studio/statue_irb6700.lcs.json` and
`statue_ur10e.lcs.json`; their `part_path` is `${LITHOCAM_DATA}/si_washington/statue_<robot>.stl`, which
`Station.load` expands, so they open once the example has run with `--fetch`. Before that the part is missing and the
station opens without it. The finishing steps with `table` = `e1` give every move its own table angle: the simulation
turns the part per sample and RAPID and KRL post E1 per move. With `table` = `index` a step cuts one sector
(`table_deg`, `sector_deg`) after a setup step that indexes the table. Each station has four programs: `WireBlank`
(diamond-wire side and front silhouette cuts, `ruled_path` `${LITHOCAM_DATA}/si_washington/statue_cuts_<robot>.json`),
`Rough` (`statue_rough` per setup from `blank` = the stock the wire left, `statue_<robot>_wire_blank.stl`), `Finish`
and `Detail`. Run them in that order.

**Holes and tapping.** `points` is `x,y[,z_top]; x,y; ...` in mm; empty means the vertical cylindrical holes found in
the part (`diameter_range` limits them). A dwell is a timed stop in the program (`sleep`, `WAIT SEC`, `WaitTime`,
`G4 P`), with no joint motion. A tap feeds at its own feed, pitch x rpm, not at the step feed. The way out needs the
spindle in reverse: a robot post (URScript, KRL, RAPID) refuses with a clear message unless the cell I/O file
defines `spindle.reverse` (`docs/CELL_IO.md`); G-code posts `M4` and `M3`. Posting a program with `tap` on a robot
without that output stays refused until the output is set.

**Rest.** The step takes its material from the first source that applies, and the log says which:

1. `previous_tool_radius` set on the step: "rest: previous tool radius r mm (no stock)".
2. A stock run from the previous simulation (the Stock box): the next Generate gives the step the stock just before it,
   replayed from the run's recorded cuts (`studio/livestock.py`): "rest: leftover from the stock simulation before step
   N". It is used only while the steps before the rest step and the station are unchanged since that run.
3. Otherwise a Z-map of the earlier vertical-axis milling steps of the program, cut from the station stock box at
   `leftover_cell` (default 1 mm): "rest: leftover from a Z-map of steps a..b at 1 mm".
4. With no earlier milling step, the tool of the previous one if any ("previous tool radius r (no stock)"); else the
   step reports what is missing.

A tilted setup skips 2 and 3 (they are height fields). The stock is compared at the tool centre, so the fillet a larger
round tool leaves in an inside corner would be missed; the previous tool's reach is added to sources 2 and 3 for that.
`expand(..., leftover=...)` takes an `SdfStock`, an `(xs, ys, Z)` height field, or a function of the step index. An empty
region (the same tool twice) is a message, not an error.

**Entry moves.** `face`, `rough_plane` and `flat_land` take `entry`: `plunge` (vertical, at the plunge feed), `ramp`
(descends at `ramp_angle` along the pass itself, bouncing along a short pass, then returns at depth to the pass start)
or `helix` (a circle of `helix_radius`, 0 = the tool radius, at most `helix_pitch` per turn, kept inside the stock
region and never below the part). The ramp angle (3 deg) and helix pitch (1 mm) are example values.

**Engrave and chamfer.** `engrave` follows polylines given as text, `x,y; x,y | x,y; ...` in mm. With `width` the depth
comes from the V angle (`width = tip flat + 2 depth tan(half angle)`); otherwise `depth` is used with any tool. The tip
rides the part's top surface (the height straight under it), so it follows a curved top. Lettering (`text`) is refused:
lithocam ships no single-stroke font, so give the strokes as paths. `chamfer` runs the cone along the top outline of the
part's highest flat top, or along `paths`; the chamfer `width` may not exceed the tool radius, and the tip sits on the
wall below the edge. A flat tip leaves a ledge of its radius.

**Flat lands.** `flat_land` groups the faces within `max_slope_deg` of +z by height and zig-zags at each, highest first.
The tool stays a radius off any wall that rises above the land and may overhang an open edge; it never gouges.

**Setup sheet.** The toolbar action Setup sheet (after Generate) writes a Markdown sheet: per cutting step the tool, kind,
feed, spindle speed, feed and rapid path lengths, an estimated time and, with the Stock box on, the removed volume. Feeds
and speeds are the ones posted; the time has no acceleration, tool changes or table turns. From code:
`Session.setup_sheet("Program1", stock=False, path=None)`, or
`python -m lithocam.studio.api sheet station.lcs.json Program1 sheet.md`.

**Polish.** The grit sequence comes from the station material (`lithocam.materials`, sourced for granite only). A
material without a sourced sequence needs `grits` on the step; the step reports the module's message and refuses to
post otherwise. `pressure` (MPa) and `feed` (mm/min) are required: there is no sourced polishing pressure or feed.
`water` is required text. The pad axis follows the surface normal like 5-axis surfacing, so the planner chooses the
spin about the axis (`spins` candidates per point). Per grit the program gets a pad change (a forced tool change, also
for the same tool id), the pad speed (`S`) and the feed (`F`) of that grit, and comments with the grit, the pressure and
the force. The force is a simulation attribute; no force command is sent. `grit_tools` names a pad per grit.

**Disc saw on ruled faces.** `disc_ruled` reads the faces of `Station.ruled_path` (`python -m lithocam.ruled part.step
--json`), restricted by `labels` and `faces`. The log lists per face how many rulings can be cut, the depth, the twist
and the tilt, and why a ruling is left out. The cuts run through the same machinery as `disc_cut`: the blade centre is
the TCP, the spindle axis the blade normal, and the planner chooses the blade spin.

**Boundary.** `raster`, `waterline`, `steep_shallow` and `surfacing5` take `boundary`: `xmin,ymin,xmax,ymax` in mm, or a
polygon `x,y; x,y; x,y`. The tool tip (the ball centre for 5-axis) stays inside it, and passes end on the boundary.
Use it to stop relief finishing at the panel border instead of running down the slab sides. The temple relief
examples set it to the 600 x 600 mm panel.

## Materials, feed limits and tool wear

With a stock run (the Stock checkbox), each milling step in the work tree carries a badge: the
step's feed against its limit (`lithocam.materials.feed_limit`), for example `[ok, 40% of the power limit]` or `[over
the tool_deflection limit by 12%]`. The engagement comes from the removed volume of the step over its path length
(`materials.engagement_from_stock`), with the step-down or the stepover as the second dimension. The tooltip names the
binding limit, every candidate, and the checks that were skipped with the constant each needs. A limit that no
constant allows says `no limit` and lists what is missing.

**Process check** (after the stock run) adds the tool wear of the program: per step and per tool
(`materials.tool_life`), and the feed limit of each step in the report. The constants dialog has a field for each
constant, prefilled only where a source row exists, each labelled with its source:

| Field | Used for |
|---|---|
| `specific_energy`, `radial_ratio`, `axial_ratio` | milling force and the power and deflection limits (no granite row: give it or the check skips) |
| `wire_specific_energy`, `wire_speed`, `normal_ratio`, `wire_tension` | wire force and bow; the energy is the NET wire cutting energy (`specific_energy_wire_net`) |
| `wire_machine_energy` | machine power draw of wire steps only (GROSS, `specific_energy_wire_gross`, motor sizing); never a force |
| `tool_E`, `flute_factor` | cutter bending |
| `g_ratio`, `wear_per_area` | wear of milling and drilling tools (mm3 stone per mm3 segment) and of saws and wires (mm per m2) |
| `usable_volume_mm3`, `usable_height_mm` | the life fraction of a tool |
| `tool_deflection_limit_mm`, `robot_deflection_limit_mm` | the deflection limits of the feed limit |

No row exists for the wear constants, the usable amounts and the deflection limits today, so those fields stay empty
and the report says what each check needs. A blank field skips the check.

## Teaching positions

- Press **Move TCP** (key T). A handle appears at the tool tip. Drag an arrow to move along that axis, a ring to
  turn about that axis, the centre square to move in the screen plane. Hold Shift to snap to the jog step.
  The handle axes follow the jog frame (base, tool or work).
- The robot follows by inverse kinematics. A drag that would flip the arm to another configuration is refused, and
  the robot stays at the last reachable pose.
- **Save target** (Ctrl+T) stores the position under a name (T1, T2, ...). Targets are listed in the work tree.
  Double-click one to move the robot there. Its menu adds a joint or linear move to it, updates it from the current
  position, renames or deletes it. Steps that use a target follow a rename. Deleting a target keeps the motion:
  its values are copied into the steps that used it.

## Programs and safety gates

Generate expands the selected program into robot motion in a worker thread. While it runs, the status bar shows
"Generating '<program>' ..." and the button reads "Generating ...": a second Generate (F5, the checklist, the program
menu) and Post are refused with a message, and a result that arrives after a newer plan was loaded is dropped.
Post writes the controller program through the post gate (`docs/POSTPROCESSORS.md`, "Post gate"). Posting refuses
when:

- any error stands. A generator that raises is an error on its step (`GEN_FAILED`), and a step that cannot run (a
  tool not in the library, a missing target, no part, stock or tool) is one too (`STEP_NOT_READY`). The Issues tab
  lists typed issues first: errors in red with their code, warnings in amber, then the other messages that name a
  problem;
- a cutting step has no feed (the step, the tool and the cutting data for the station material give none);
- the station or the program changed since the last Generate (the check includes whether collisions were on);
- the dialect belongs to another controller than the cell's robot (the API refuses this; the neutral CL dialect is
  always allowed);
- a robot program has a tap and the cell I/O defines no spindle reverse output;
- the table is driven as E1 on a cell without an external axis (the UR10e);
- a wire step frees a piece heavier than its `piece_mass_limit_kg`, or of unknown mass while a limit is set;
- the station's material is stone and a mounted tool is wet-only (electroplated or sintered diamond, the `wet_only`
  column of the tool library) while the cell I/O has no water output. The coolant is plain water;
- the read-back fails: the joint targets, the E1 values or a Cartesian target differ from the plan, or a Cartesian
  target is not where the planned joints put the TCP the program has in force.

Post asks before it goes on (default No) when the plan has unreachable samples, when it was generated without
collision checks (the Collisions box off), or, for KRL and RAPID, when a tool's mass is unknown (a PLACEHOLDER load is
then posted), when its centre of gravity is a PLACEHOLDER estimate (check it before posting), or when the controller
limits are `edited` with no dry run recorded. A Yes is written into the program header with the station key. The preview after Generate asks
nothing and saves nothing. Long KRL and RAPID programs are split into a main program and parts (`max_lines`, an
example default to set for your controller); Save writes the parts beside the main file.

The robot panel checks each jogged pose for contact (Tesseract, in a worker thread, at most one check per 80 ms with
the latest pose winning): the arm, the table at the angle the view shows (a joint of the cell when the table is driven
as E1) and the part. The robot turns red on contact and the panel says so. It is a check of the pose, not of the
motion between two poses. "Collision check while jogging" turns it off. Playback clears the colour.

Every joint move between and inside steps is simulated at 2 degree steps and collision-checked when collision
checks are on.

**Freed pieces after a wire cut** (`lithocam.offcut`). A wire cut does not make the waste "fall away": it frees a
piece that stands, tips, slides or falls. Each `wire_ruled` face is cut into a voxel model of the station's stock box
(about 60 cells along its longest side; the kerf in the model is at least 1.2 cells wide). The wire is taken to run
through the whole stock along each ruling and to enter and leave along the sweep from outside. After each face the
components are labelled; the anchored body is the one with the most samples on the table. For every other new
component the log gives its volume, its mass (volume times the station material's density, the high end of the
sourced rows in `lithocam.materials_mechanics`; without a sourced density it says so and reports the volume only), the
centre of mass, what it rests on (within the kerf width plus a cell below it, along gravity in the robot base frame,
so a tilted work frame or the table angle changes it), the stability margin (distance from the projected centre of
mass to the edge of the support polygon; negative: it tips), the tipping direction in the world, and its fall zone.
A tipping piece is turned about its tipping edge in 5 degree steps until it meets the stock or the table; a piece
with nothing under it drops. The swept samples are checked against capsules around the robot's URDF collision
geometry and the wire at the samples from 90% of the cut to its end. The wire is checked only where the piece moved
(it sits in the piece's own kerf). Sliding on an inclined cut face needs a friction coefficient; none is sourced for
sawn stone, so the sliding check is reported as skipped. Freed pieces stay in the model until a removal stop; one
that tipped or fell is kept at its rest pose and the next faces' motion is checked against it (it turns with the table).

The wire step's parameters set the operator stops. They post through the operator-pause record: a URScript popup, a
KRL comment and `HALT`, a RAPID `TPWrite` and `Stop`, or a G-code comment and `M0`. The wire motor and the water stop
before each stop and restart after it.

| Parameter | Default | Effect |
|---|---|---|
| `secure_pieces` | auto | auto: the stops below where needed; always: wedge and securing stops for every freed piece; never: none |
| `wedge_at` | 70 | % of the cut length: "insert wedges in the kerf of cut N" when the piece's weight bears on the kerf (it sits above the cut or leans onto it). 0 = off |
| `piece_mass_limit_kg` | 0 (none) | a heavier freed piece is an error naming the piece, its mass and the number of planar slices across its longest axis that would bring each slice under the limit. lithocam has no sourced default: the limit comes from the station's lifting means |
| `remove_pieces` | true | after the cut, "remove piece N" with its mass |

Before the last 10% of a cut, "secure piece N: mass, centre of mass, tips toward ... (strap or support it)" appears
when the piece tips (margin below one model cell), slides, has nothing under it, leaves the table, or its fall zone
meets the robot, the wire or an obstacle. `Result.pieces` (API) and `Expansion.pieces` hold the numbers per piece;
the 3D view draws freed pieces red (tips or falls), amber (meets something) or green, with an arrow in the tipping
direction.

The practice behind these checks: secure the blocks that will be cut out so they cannot overturn or fall out,
determine the cutting sequence and secure the danger area (WorkSafe Victoria, *Industry standard: Safe concrete
cutting and drilling*, edition 3, 2017); never stand in the fall shadow of a slab (OSHA, *Hazards of transporting,
unloading, storing and handling granite, marble and stone slabs*, SHIB 08-12-2008); robotic wire roughing removes
stone in block-like pieces (Zhang et al. 2024, doi:10.1093/jcde/qwae094). Hazard identification of a robot cell is the
integrator's task (ISO 10218-1:2025, ISO 10218-2:2025); wire saw machines are covered by EN 15163-1:2022 (stationary)
and EN 15163-2:2022 (transportable). None of these sources gives a mass limit, a friction coefficient or a
kerf-closing criterion; the numbers above are geometry and statics, and the stops are prompts for the operator, not a
substitute for the cell's risk assessment.

Disc saw links are linear moves: up until the blade clears the stone by `clearance`, across while the blade axis
turns, down to the next lead-in. A disc step keeps one arm configuration from its approach to its last cut, as a
controller does on linear moves. The blade spin follows the turning axis, the long-range wrists start at the wind
nearest the middle of their range, and comb slots keep the spindle on one side. A point that would need another
configuration is reported as unreachable. A non-cutting point more than 5 mm under the stock bottom is an error.

**Saw heads.** A blade cuts a vertical kerf with its spindle axis level. With the spindle in line with the flange
the wrist then reaches down level with the stone, and on the UR10e it passes close to its wrist singularity. Stone
cells mount the spindle at a right angle to the flange instead (the side-mounted spindles of the Q-LAB cells credited
in the README). The presets `kr120_saw_head` and `ur10e_saw_head` (example sizes) are such heads: a column of
`head_drop` mm along the flange axis, then the spindle turned by `head_angle_deg` (90). A station selects one by
key: `"spindle": "kr120_saw_head"`. The head is drawn and collision-checked as its plate, column, body and nose.
With an angle head the blade spin sets where the arm sits, so the disc steps take `approach_deg` (default 45): the
arm comes in that far from vertical. Of the two sides (tilted forward or back along the cut) the planner takes the
one that keeps the wrist further from its singularity, and the collision planner adds a cost to wrist poses within
30 degrees of it. The log names the angle and the wrist margin. With an in-line spindle the parameter has no
effect and the log says so. On the example stations the head keeps the UR10e wrist at least 45 degrees from
singular (it reached 0.1 degree with the in-line spindle). The KR120 wrist stays at least 24 degrees from singular
with collision checks on and 15 degrees without (the faster planner orders the sides but adds no cost).

Milling posts every point the step tolerance needs. Passes start with a plunge at the plunge feed
from 2 mm above the stone and end with a straight retract. Linear cuts post as linear moves on every controller,
with the verified joints noted on each line for the read-back check.

## Programming from code

`lithocam.studio.api` builds, checks, simulates and posts programs with no window. Bad input raises `ApiError`
with a message that names the valid choices, so a script or a language model can correct itself.

```python
from lithocam.studio import api
s = api.Session("ur10e", material="granite")
s.load_part("dome.stl")                     # mm, z up; the stock box follows the part
s.set_work_frame([0.7, 0.0, 0.0])           # metres, robot base frame
s.add_target("approach", joints=[0, -90, 90, -90, -90, 0])
p = s.program("Program1")
p.add("set_tool", tool="W7")
p.add("movej", target="approach")
p.add("raster", tool="W7", stepover=4.0, feed=600.0)
r = s.simulate("Program1", collisions=True)     # r.ok, r.errors, r.issues, r.messages, r.unreachable
print(r.summary())
text = s.post("Program1")                       # the cell's own dialect; posts r (unchanged station and program)
s.save("station.lcs.json")                  # the studio opens the same file
```

`Session.post` posts `result=` when given, else the last simulation of the unchanged station and program, else it
simulates with `collisions=` (then required). A plan made without collision checks needs `allow_no_collisions=True`;
unreachable samples need `allow_unreachable=True`; a KRL or RAPID tool of unknown mass needs
`allow_unknown_payload=True`. `options=` passes writer options (`blend_mm`, `max_lines`, `cptp_pct` with
`cptp_source`). `s.last_post.readback` lists the read-back checks; with `path=` the parts of a split program are
written beside it.

Discovery: `api.steps()`, `api.step("raster")`, `api.robots()`, `api.dialects()`, `s.tools()`, `s.targets()`.
`api.station_schema()` returns the JSON Schema of the station file. `api.export_wire_cnc(...)` writes CNC wire saw
G-code and DXF for the station's wire faces (docs/WIRESAW_CNC.md).

`api.steps()` lists the new steps with their parameters. The check command prints the summary and the time of each
program:

```text
python -m lithocam.studio.api steps
python -m lithocam.studio.api schema
python -m lithocam.studio.api check station.lcs.json [PROGRAM]
python -m lithocam.studio.api post station.lcs.json PROGRAM DIALECT OUT --collisions|--no-collisions [--allow-unknown-payload]
```

## Scan: register and compare (design, milled, scan)

The **Scan** button on the Station toolbar (`studio/scan_ui.py`, numbers from `lithocam.scanreg`, method in
`docs/SCAN_COMPARE.md`) works in the work frame, in mm.

**Load:**
- **Load scan:** STL, OBJ, PLY, GLB, XYZ, PTS, CSV or TXT. A mesh or a point cloud; clouds get PCA normals.
- **Load milled Z-map run:** a `.npz` from `studio.process.zmap_stock`, the stock after its last step.
- **Use the cut stock as milled:** the final voxel stock of the Stock run.

**Align:**
- **Automatic:** a coarse PCA search over the 24 axis permutations, then trimmed point-to-plane ICP.
- **Pick point pairs:** click a scan point, then the same point on the design, three or more times. Picks are marked with cyan and yellow crosses.
- **Align with picked pairs:** Kabsch on the pairs, then ICP.

The log shows the rotation, the translation and the trimmed RMS before and after.

**Compare:** scan vs design, milled vs design, or scan vs milled.
- The log lists, both ways: Hausdorff, mean, RMS, p95, p99, max above and max below, plus the fraction within tolerance.
- The 3D view shows a deviation map with a legend on the simulation bar: blue below, white within the `tol` field, red above.
- A point-cloud scan is mapped onto the reference mesh. Grey marks where the scan does not cover the reference: holes and unseen faces.

**Save report** writes Markdown and JSON.

The headless equivalents:
- `Session.load_scan(path)`, `Session.load_milled(run.npz)` or `Session.milled_from_stock(program)`;
- `Session.register_scan(method="auto" | "pairs" | "icp", pairs=None)`;
- `Session.compare(a, b, tolerance)`, with `a` and `b` each one of `design`, `milled` or `scan`;
- the CLI:

```text
python -m lithocam.studio.api compare station.lcs.json SCAN [--milled RUN.npz] [--step K] [--tol MM] [--report OUT.md]
```

## Saved results and replayed programs

A result file keeps the solved plan, so the simulation bar and Play replay it later without planning again. The **Results** button on the Station toolbar has three entries:

- **Save result.** Writes `<station>.<program>.lcr.npz` beside the station file. It holds every sample's joints, the
  table angle (E1), the TCP position, the feed and IK flags, the active tool and TCP per segment, the program step of
  each segment, the link moves between steps, the post records (so the program posts again unchanged), the process
  values of each cutting step (feed, spindle speed, time) and the pieces freed by wire cuts. When the stock run is in,
  it is saved too: the snapshot meshes, the record of every cut and the final voxel grid.
- **Open result.** Checks the file against the open station and the program of the saved name, with the per-step
  signature that rest machining uses (`studio.livestock.signature`). When the station or any step differs, the studio
  names what changed and asks. A result opened anyway is marked stale: it replays, but it is never posted.
- **Replay a posted program.** Reads a RAPID (`.mod`), KRL (`.src`, with its `.dat`) or URScript (`.script`) program
  with the post's read-back parsers and plays it on the station's robot. Joint targets are used as written. A linear
  move posted by lithocam carries its verified joints in a comment, and those are used. Any other Cartesian target is
  solved by IK with the TCP of the active tool (RAPID `tooldata`, KRL `$TOOL`, URScript `set_tcp`), nearest to the
  previous joints. The table angle comes from each motion's E1, or from the operator table instruction posted before
  it. A linear move programmed slower than the station's link speed (`rapid_speed`) is a cut; at that speed or faster
  it is a link, which the stock simulation does not cut. Between targets the replay interpolates joints and table
  angle at 2 degrees or less, as the simulation does. That is not the controller's straight line: a linear move with
  a large table step is drawn as a joint move. A replayed program is never posted.

The file is one compressed numpy archive with a JSON header (format `lithocam.result`, version 1). Arrays: `q`,
`feed`, `ok`, `tcp`, `e1` (NaN where a segment has none), `seg_end`, `tcp_offset`, the guard points of wire segments
and the `stock_*` arrays. A `track` array (metres) is written when a segment carries a linear track position; no
shipped cell has a track yet. Units: joints and E1 in radians, positions in metres in the robot base, stock in mm in
the work frame. The station signature holds the station's file paths, so a station moved to another folder makes
its results stale.

Headless, the same calls:

```python
s = api.Session.open("station.lcs.json")
s.simulate("Rough")
path = s.save_result("Rough", stock=True, cell_mm=4.0)   # station.Rough.lcr.npz beside the station
res = s.open_result(path)                                # ApiError when stale; allow_stale=True replays it
res.expansion, res.stock_run, res.stale, res.reasons
r = s.replay("station_Rough.mod")                        # a posted program as a joint and E1 trajectory
from lithocam.studio import replay
player = replay.Player(r.expansion, s.robot)             # the simulation bar without a window
state = player.state(player.frames(100)[50])             # joints, E1, tool, segment, link poses of one sample
```

`examples/replay_gif.py RUN_DIR` builds the README GIF of a statue run this way: it replays the posted programs,
cuts the stock along the replayed poses and draws each frame with a numpy z-buffer, with no screen capture.

## Recording frames for documentation

`python -m lithocam.studio --record DIR N [--five-axis-demo] [--no-collisions] [--timeout S] [station.json]`
generates the program, hides the docks and saves N frames of the 3D view. `docs/media/frames_to_gif.py DIR OUT.gif`
turns them into a GIF (needs Pillow). Batch modes exit on failure and after the timeout; they never wait for input.
With `--stock` the camera centres on the stock and frames it by its size.

`python -m lithocam.studio --teach-record DIR` records the teaching sequence as whole-window frames: it saves a
target, drags the z arrow, the x arrow and the z ring through the same code as the mouse, saves a second target, adds a
joint and a linear move to the two and goes to each target. DIR also gets the log and the resulting station file.

## Progress panel (2026-11-23)

A panel under the 3D view shows what a long operation is doing. It appears when the operation starts and is hidden
when nothing runs. It covers Generate, the stock simulation, the process check, the model evaluation, edge and face
detection, opening a station with a part, and the collision cell of the jog check at start-up.

The panel shows:

- the operation and its state as a mark and a word (Running, Stopping, Cancelled, Finished, "Finished, 3 to
  check", Failed);
- a bar of steps done of steps in all, and the current step's title;
- the stage inside the step, from a fixed list: reading the part, loading the collision cell, generating the
  toolpath, solving arm positions, checking collisions, planning moves between cuts, writing the result, cutting the
  stock, checking forces and deflection, checking the strength of the part;
- a second bar for the stage. When the stage has a count the bar and the text show it, for example "Planning moves
  between cuts: 312 of 1,445 checked; 37 planned again (20 direct, 17 searched), 2 refused". When no count is
  known the bar is a busy bar. A percentage is never invented;
- the elapsed time;
- a time left, only when measured data supports one. The text names the data: "from the last run of these steps"
  (the time each step took on its last complete run with the same parameters, robot, part size and collision
  setting) or "from the rate of this run" (the count of the current stage, after 2 s and 5 items). Without either
  the panel reads "No estimate yet";
- Cancel, for the operations that can stop: Generate, the stock simulation, the process check, the model
  evaluation. It is the same cancel as the toolbar button and Esc, which stop the operation that began last. A
  detection and the loading of the collision cell cannot be stopped: the button is off and its tooltip says why.

At the end one line stays until Dismiss is pressed or the next operation starts. After a finish: the time, the
steps, and, when the result has them, the moves between cuts that were refused and the points out of reach; the
state reads "Finished, n to check" and "Show problems" opens the list. After a cancel: "Stopped after 1 min 4 s.
Nothing changed. The previous result is still shown." After start-up: one Ready line (the robot, the tools, the
part, whether the jog collision check works, the start-up time). The status bar and the Log tab keep their texts.

Start-up shows a small window with a status line at once (loading the core and the interface, building the window,
loading the robot, loading the demo part), then the main window. The collision cell of the jog check loads in its
thread after the window is up; the panel says so.

Step times are stored in `~/.lithocam/progress_durations.json`. `LITHOCAM_PROGRESS_HISTORY` names another file; `0`
turns the store off, and then only the rate estimate appears. The panel is not shown in the batch modes (`--record`,
`--smoke`): recorded frames are unchanged. Reporting reads counters only; it changes no plan, check or output file.

Screen reader and keyboard: the bars and buttons have accessible names, the bar of the stage carries the stage text
as its description, every text can be selected, and the state is written in words, not shown by colour.

For code: `studio/progress_events.py` (events, the `Reporter` callback, no Qt) and `studio/progress_ui.py` (model,
panel, splash). An old callback `progress(i, n, title)` or `progress(text)` works unchanged; `Reporter` adds
`stage(stage_id, done=None, total=None)`. Worker processes send stages as extra keys of their progress frames.

## Operation states (2026-11-23)

What runs, which result counts and what may be done next is decided by one state machine, `studio/states.py`
(docs/STUDIO_STATES.md has the regions, the tables, the invariants and how to add a state). What a user sees of it:

- Generate plans on a snapshot of the station and the program. A step or a station setting edited while Generate
  runs does not reach the plan; the plan arrives marked "changed" and is not posted. Generate again.
- A result is current only while the station, the program, the part and the tools are the ones it was made from.
  An edit marks it (undoing the edit brings it back). A replaced part or tool library makes it outdated: only a new
  Generate helps. A changed robot clears it.
- Post is off while a Generate runs, while the part model is being evaluated, while the stock simulation runs
  (Post reads its leftover check), and for a result that is changed, outdated, a replay, or has errors.
- When Generate or Post is off, the reason is written beside the buttons ("Post is off: ..."). The status bar shows
  the state of the result as a mark and a word (Ready, Check, Blocked) with the way forward.
- Cancel (Esc) leaves the previous result in place and says so. A result that arrives after Cancel was pressed is
  dropped.
- The stock run, the leftover map and the process report belong to the result they were made from. After an edit
  they are marked ("before your edit") and nothing new is made from them. A new result clears them.
- Opening or making a station, or changing the robot, cancels a Generate in flight.
- Closing the window tells every running operation to stop and waits for it (up to 20 s, 10 s for a collision cell
  that is loading).

### The checklist, Post and unsaved changes

- There is one checklist, "Part to program". Collapsed it is a strip: "n of 9 done", nine marks, the next step
  with its shortcut and a button, and the reason of a step that needs a look. "Show all steps" opens the list.
- Rows 8 and 9 show what Post will do, without changing it: Ready (Post goes through), Check (Post asks for a
  recorded Yes: points out of reach, a plan without a collision check, a placeholder tool weight or centre of
  gravity, controller limits that are not verified), Blocked (Post refuses). The conditions are the ones Post
  applies; `Studio.post_gate()` reads them.
- A refused Post is written beside the Post button and stays in the status bar. "Posted" is ticked only after
  the file is written; a cancelled save dialog posts nothing.
- The window title shows "(not saved)" while the station differs from the one last opened, made new or saved.
  New, Open and closing ask before the changes are lost; deleting a step or a program asks first. There is no
  undo.
- While anything runs, a chip in the status bar names it; a click shows the progress panel. Cancel asks first
  once the job has run longer than one minute (`LITHOCAM_CANCEL_CONFIRM_S`, 0 = never ask).
- A step row of the work tree carries its time from the result on screen and a mark and a word when it is not
  Ready: Running, Blocked (an error on the step), Check (a warning, or the program changed since Generate).
- Selecting a node of the work tree by hand sets the tab below: a program or a step shows Operations, the tools
  node Tools, the part Model.
- The Operations tab is one grid: a row of the category badges of the Machining toolbar as the filter, a search
  box over every group, and "Fits this part". An operation that cannot run stays visible with "Off:" and the
  reason; with "Fits this part" on it is hidden and the line under the grid counts it. A click on a toolbar
  group sets the same filter. `studio/left_ui.py` holds the strip and the grid.
- On a screen lower than 860 px (decided at start-up; `LITHOCAM_SMALL_SCREEN=1` or `0` decides instead) the
  Robot panel and Properties share one place as tabs, and the Robot panel and the joint plot may shrink, so the 3D
  view keeps its minimum size (480 x 420 px). The smallest window is then 1248 x 753 px inside its frame (measured offscreen). That fits
  a 1366 x 768 screen only when the task bar hides or the window has no title bar; with both it is about 60 px too
  high (not measured on a real screen). In interactive runs the dock sizes are remembered between sessions.
- The work tree grows or shrinks by a drag on the handles above and below it (the 6 px separators with a dotted
  grip; the cursor turns into a resize arrow). The Objects tabs give way first and scroll below their own height;
  the tree keeps at least five rows, the checklist strip its own height. The sizes are kept with the window state
  (one for small screens, one for large); a double click on a handle returns to the default split.
- Cancel of a process check takes effect within one cut: the tool-wear loop checks the token at every cut
  (`process.tool_wear(..., cancel)`). Measured on the demo dome, CPU path: at most 0.013 s for the process check,
  0.031 s for the stock run.

## Panel modules (2026-11-23)

`studio/panels.py` lists the panel modules of the main window in `PANELS`. Each has `attach(window)`, called once at
the end of the window's construction. A module that fails to import or attach is named in the Log tab and skipped;
the window opens. The module text of `studio/panels.py` lists what a panel may rely on in `window`.

## Model and Select tabs (2026-11-21)

The Objects dock has two more tabs. **Model**: the part as a stack of a source and modifiers, evaluated in a worker
thread (docs/MODEL_STACK.md). **Select**: detect, pick and name edges and faces; every operation that takes a
selection has a Selection row with a Pick button in Properties (docs/SELECTION.md). Generate is refused while a
selection used by the program does not resolve on the part.

## Offscreen on Windows (2026-11-21)

With `QT_QPA_PLATFORM=offscreen` on Windows the process died with an access violation in the Qt main loop a few
seconds after the window was shown. Measured: it dies with the jog collision check off as well, it lives when the 3D
window is hidden, and it lives with the null RHI back end. The cause is Qt3D's renderer on the offscreen platform
plug-in, which has no graphics context there. The jog check thread (Tesseract `Environment.init`) was only the other
thread running at the time. `studio.app.offscreen_guard` now sets `QT3D_RENDERER=rhi` and `QSG_RHI_BACKEND=null`
in that case (variables the user set are kept): nothing is drawn, the window lives, the jog check builds its cell
in 2 s and runs. Consequence: `--smoke` and `--record` produce no 3D image offscreen on Windows; run them on a
display. `python -m lithocam.studio --idle-exit S` starts, idles S seconds and exits 0 (a CI check).
