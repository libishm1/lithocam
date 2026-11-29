# Cell I/O and the G-code milling post

Date: 2026-11-13
Status: implemented, tested in Python against hand-built and studio-expanded programs. Not run on a controller, a
controller simulator or a machine. Every value in the shipped I/O files and machine files is a placeholder.

This page covers two additions to `lithocam.post`:

1. A cell I/O definition (`lithocam.cell_io`) that maps process records (spindle, water, air, wire motor, tool change)
   to controller statements.
2. A G-code dialect for milling on a 3-axis or 5-axis machine, or on a robot controller that reads G-code, driven by a
   machine definition (`post.MillMachine`). Since 2026-11-28 a machine definition may hold a machine chain
   (`kinematics: "chain"`, docs/MACHINES.md): see "Chain kinematics", "Rotary hint" and "Linear travel" in section 3.

## 1. Process records

The studio expansion (`studio.program.expand`) emits these records. The robot writers map them through the cell I/O.

| Record | Data | Emitted |
|---|---|---|
| `tool_change` | `id`, `mode` (`none`, `manual`, `changer`) | when the mounted tool changes, the first tool included; before the `tool` record |
| `spindle` | `rpm`, `on`, `reverse` (optional) | on before the first cut of a milling or disc step; a new record when the speed changes; off before a tool change, a table turn and the program end. `reverse: true` is the way out of a tapped hole: see "Spindle reverse" |
| `wire` | `on` | wire saw motor on before the first cut of a wire step; off as for the spindle |
| `water` | `on` | on with the spindle or wire motor; off with them |
| `air` | `on` | available to programs; the expansion does not emit it yet |
| `dwell` | `seconds` | a timed stop with no motion: the dwell at the bottom of a hole (drill, core drill, tap). The spin-up dwell comes from the cell I/O at post time |
| `io_map` | `path`, `io` | right after `start` when the station names a cell I/O file |

The mode on a `tool_change` record is the cell's mode at expansion time (`manual` without a cell I/O).

## 2. The cell I/O file

One JSON file per cell, schema `lithocam.cell_io/1`. The loader validates it and raises `CellIOError` on a fault.
Full key list: the module docstring of `python/src/lithocam/cell_io.py`.

```json
{"schema": "lithocam.cell_io/1", "controller": "urscript", "placeholder": true,
 "ready_inputs": [{"di": 0, "value": true}],
 "fault_input": {"di": 1, "ok": false},
 "spindle": {"start": [{"do": 0, "value": true}], "stop": [{"do": 0, "value": false}],
             "speed": {"kind": "analog", "port": 0, "volts_per_rpm": null, "full_scale_volts": null},
             "ready": {"di": 2, "value": true}, "dwell_s": null, "max_rpm": null},
 "water": {"on": [{"do": 1, "value": true}], "off": [{"do": 1, "value": false}]},
 "tool_change": {"mode": "manual", "message": "Put tool {tool} in the spindle, then press Continue"}}
```

Actions and their statements:

| Action | URScript | KRL | RAPID | G-code |
|---|---|---|---|---|
| `{"do": p, "value": b}` | `set_standard_digital_out(p, b)` | `$OUT[p] = TRUE` | `SetDO DO_p, 1;` or a named signal | refused |
| `{"ao": p, "value": v}` | `set_standard_analog_out(p, v)` | `$ANOUT[p] = v` | `SetAO AO_p, v;` | refused |
| `{"wait_di": p, "value": b}` | `while not get_standard_digital_in(p): sync() end` | `WAIT FOR $IN[p] == TRUE` | `WaitDI DI_p, 1;` | refused |
| `{"register": r, "value": v}` | `write_output_integer_register(r, v)` | `name = v` | `SetGO name, v;` | refused |
| `{"call": "text"}` | the line | the line | the line with `;` | the line |
| `{"mcode": "M8"}` | refused | refused | refused | the line |
| `{"dwell": s}` | `sleep(s)` | `WAIT SEC s` | `WaitTime s;` | `G4 P s` |

Templates may use `{rpm}`, `{tool}` and `{pocket}`.

### Spindle reverse (tapping)

A tap steps out with the spindle reversed. The spindle section takes an optional `reverse` object:
`"reverse": {"start": [actions], "stop": [actions]}`. `start` runs the spindle in reverse (the forward `stop` actions
run first, the speed output is set as for a forward start); `stop` ends the reverse run (default: the spindle's `stop`
actions). The next forward record stops the reverse run and starts the spindle forward again.

- Robot posts (URScript, KRL, RAPID) refuse a `spindle` record with `reverse` unless the cell I/O defines `reverse.start`.
  The refusal is a `ValueError` whose text names the missing output. No value is shipped: the placeholder files have no
  `reverse` key.
- G-code posts `M4 S<rpm>` for the reverse run and `M3 S<rpm>` for the next forward run, whatever the cell I/O says.
  A controller with rigid tapping can fold the pair into `G84` by hand; the post does not.

Speed outputs:

- `analog`: value = (offset_volts + rpm x volts_per_rpm) / full_scale_volts with `output: fraction` (URScript 0..1,
  KRL -1..1), or the volts with `output: volts` (a RAPID analog signal in volts). A value outside the range is refused.
- `register`: rpm x per_rpm to a fieldbus register.
- `call`: a function line such as `spindle_speed({rpm})`, for a spindle driven by a controller plug-in function.
- `word`: a G-code speed word such as `S{rpm}`.

A null scaling means "not set". The speed then posts as a comment and the loader warns.

Order of a spindle start: wait for the fault input to read its no-fault level, set the speed, run the start
actions, wait for the at-speed input, dwell. A speed change while running posts the speed only. At the program
start the writers wait for every `ready_inputs` entry. A tool change in `manual` mode posts an operator stop with the
message (URScript popup, KRL HALT, RAPID TPWrite and Stop, G-code M0). `changer` mode posts its actions with the
tool's pocket number. `none` posts a comment.

Safety net: a drive or switch still on at the `end` record is turned off there, with a warning comment.

### Extruder (robot printing)

`extruder` records (`on` with `flow` in mm3/s, `off`) map through an `extruder` section: `start`, `stop` and
`retract` actions, a `ready` input, `prime_s` (a dwell after the start), `max_flow_mm3_s`, and a `flow` of kind
`analog` (`volts_per_mm3_s`, `offset_volts`, `full_scale_volts`, `output`), `register` (`per_mm3_s`), `call`
(template with `{flow}`) or `axis` (`per_mm3`: the extruder as a coordinated external axis E2, KRL and RAPID only).
Method and examples: `docs/PRINTING.md`; example files: `examples/data/print_*_io.json`.

### Shipped files

`cells/ur10e_io.json` (URScript), `cells/kr120_io.json`, `cells/kr480_r3330_mt_io.json`,
`cells/kr500_r2830_mt_io.json` (KRL). They are marked `"placeholder": true` and every section carries the note
"set for your cell". Port numbers are slots to fill. Speed scaling, dwell and the drive speed limit are null (not
set). Posting with them prints a PLACEHOLDER warning in the program and in the expansion messages.

### Selecting a file

`Station.cell_io`: `""` loads nothing, `"default"` loads `cells/<robot>_io.json`, any other value is a path
(relative to the station file when loaded with `Station.load`). A file that does not load is an expansion error, so
posting is refused. A file for another controller is ignored by the writer, with a note.

### No cell I/O

The writers post the process records as comments (`spindle 6000.0 rev/min: map to the cell's spindle I/O`) and a
tool change as an operator stop. The expansion adds the message
`WARNING: no cell I/O definition loaded (Station.cell_io) ...` once, at the first process record.

## 3. G-code milling post

```python
from lithocam import post
texts = post.write_gcode(records, machine="examples/gcode_machines/generic_5axis_ac.json",
                         work_frame=station.work_frame(), io=None, tool_length=None, warnings=[])
check = post.compare_gcode(records, texts, machine, work_frame=station.work_frame())
assert check.ok
```

`post.write(records, "gcode", machine=..., work_frame=...)` returns the files joined; `post.write_files` returns one
text per file. Positions are the cutter tip in the work frame, mm, from each record pose; the tool axis is minus the
pose z axis. A robot joint move without a pose becomes a safe approach: Z to `safe_z`, rotary axes, XY, then the
next point.

### Machine definition (`MillMachine`, JSON)

| Field | Meaning |
|---|---|
| `kinematics` | `3axis`, `table` (the rotary axes turn the part), `head` (they turn the spindle), `chain` (the machine chain of the file, see "Chain kinematics") |
| `chain` | with `kinematics: "chain"`: the machine chain, schema `lithocam.machine/1` (docs/MACHINES.md). Refused with any other kinematics |
| `axes` | letters for `x`, `y`, `z`, `primary`, `secondary`. With `chain` they come from the chain |
| `primary_axis`, `secondary_axis` | unit directions at zero rotation; positive turn by the right-hand rule. The secondary is carried by the primary |
| `table_pivots` | a point on each table axis, machine coordinates relative to the program zero |
| `head_pivots` | each head pivot from the spindle gauge point at zero rotation; the tool length adds along +Z |
| `limits` | `{letter: [lo, hi]}`; an absent rotary axis turns without limit. A listed linear limit is checked on every posted block (see "Linear travel"). With `chain` the limits come from the chain and may not be given here |
| `tcp`, `tcp_on`, `length_comp`, `comp_cancel` | TCP mode posts tip and angles after `tcp_on` (default `G43.4 H{pocket}`); without TCP, `length_comp` (`G43 H{pocket}`) and machine coordinates |
| `feed_mode` | `G94` (mm/min) or `G93` (inverse time on every G1; `rotary_feed_deg_min` for rotary-only blocks) |
| `arcs`, `arc_tol`, `arc_min_radius`, `arc_max_radius` | fit G2/G3 (3-axis only) |
| `pole_deg` | half-angle of the pole cone |
| `vertical_tol_deg` | 3-axis: largest tilt accepted as vertical |
| `max_rotary_step_deg` | linearise cutting moves (without TCP) so no block turns more than this |
| `rewind_deg` | a cutting move that needs a larger rotary turn gets a retract, turn and re-entry |
| `safe_z`, `decimals`, `rotary_decimals`, `dwell_in_ms`, `line_numbers`, `header`, `footer` | format |
| `max_lines`, `split`, `program_number`, `sub_number` | program split |
| `io` | a cell I/O definition with controller `gcode` (M-codes) |

Examples: `examples/gcode_machines/generic_3axis.json`, `generic_5axis_ac.json`, `example_bridge_saw_5axis.json`.
All are placeholders.

### 3-axis

The post accepts only records whose tool axis lies within `vertical_tol_deg` of +Z. Any other record raises
`GcodeError` naming the record, the tilt and the last comment before it.

### 5-axis kinematics

Both machine types reduce to R1(a1) R2(a2) p = q with p, q unit vectors (table: p = part tool axis, q = +Z; head:
p = +Z, q = part tool axis). The post solves it in closed form as a rotation about two axes (Paden-Kahan
subproblem 2). It gives zero, one or two solutions.

- Positions. Table: machine point = o1 + R1 [(o2 - o1) + R2 (P - o2)]. Head: X = tip - p1 - R1 [(p2 - p1) - R2 p2].
  At zero rotation the programmed point is the tip. The machine position uses the rounded angles, so the read-back
  error comes from the linear rounding only.
- Choice. Each solution is unwound to the angles nearest the previous point, inside the limits. The solution with
  the smallest largest rotary change wins. The first point starts from zero angles.
- Pole. When the tool axis lies within `pole_deg` of the axis whose angle becomes undefined (on the AC table, the
  C axis), the post holds that angle and solves the other for the nearest reachable tool axis. The deviation is at
  most `pole_deg`. Across a run of such points the held angle turns linearly, by tip path length, from its value
  before the run to the value the first point after the run needs. The axis does not jump at the exit of the cone.
- Unwinding. An axis without limits keeps turning (C passes 360 deg). A limited axis takes the in-travel angle
  nearest the previous one; if that needs more than `rewind_deg` in a cut, the post retracts to `safe_z`, turns and
  re-enters.
- Linearisation. Without TCP, a cutting move whose rotary change exceeds `max_rotary_step_deg` is split. The tip
  stays on the straight line and the angles are interpolated.

Measured on the studio's dome surfacing step (UR10e station, ball cutter, stepover 6 mm): near the apex the surface
normal passes 2 to 4 deg from vertical, and C steps up to 60.8 deg between two cutting points 1.9 mm apart with
`pole_deg` 0.5 (62 steps above 10 deg). With `pole_deg` 5 the largest step is 26.8 deg and the tool axis deviates up
to 3.8 deg. These are real azimuth changes, not solution flips. Linearisation bounds the step per block; the machine
still has to turn C that far.

Scope, in the classification of Bohez (2002, 10.1016/S0890-6955(01)00134-1): `table` is his group with both
rotary axes on the workpiece side, `head` the group with both on the tool side. His third group, one rotary
axis under the part and one on the spindle, has no `kinematics` value here. He notes that on a table machine
the axis values depend on where the part sits on the table, so a program without TCP is posted again when the
part is moved (`table_pivots` hold that position), and that on a head machine they depend on the tool length
(`head_pivots` plus the tool length). His orientation angle index, the product of the two rotary ranges over
360 x 180 degrees times the angle between the axes over 90 degrees, is 1 when the machine can cut a full
sphere.

### Chain kinematics

Added 2026-11-28. `kinematics: "chain"` reads the machine's geometry from the `chain` object of the same file
(`lithocam.machine`, docs/MACHINES.md). It covers what `head` cannot: a spindle that is not along +Z at zero
rotation, pivots with a sideways offset, a tool frame off the last axis. A 5-axis bridge saw is the first user.

- The chain must hold a prismatic joint for each of the roles `x`, `y` and `z` and zero or two revolute joints, each
  with a plain `word`. Both revolute joints turn the tool, or both turn the part. The primary axis is the one nearer
  the world. One revolute joint on each side is refused here (the chain itself can solve it).
- `axes` and `limits` come from the chain. `limits` given in the file as well are refused.
- `safe_z`, `rewind_deg` and `max_rotary_step_deg` must stand in the file. A missing one is a `GcodeError` that
  names it. No default is used. `max_rotary_step_deg: null` is a statement.
- `axis_of`, `solutions`, `to_machine`, `from_machine`, `pole` and `held` delegate to the chain. `write_gcode`,
  `gcode_points` and `compare_gcode` work unchanged.
- The tool axis is the z axis of the chain's `tool` frame. A record pose has its z axis against the tool axis, as
  for every G-code post. Rotation of the pose about that axis is not read.
- Without TCP the X, Y, Z words are the chain's joint values, so the control's work offset must be zero. With TCP
  they are the origin of the tool frame in the work frame. `tool_length` moves the programmed point from the tool
  frame's origin along its -z axis. A saw blade file puts the tool frame at the blade centre and posts no length.
- Exact only. Near a pole (within `pole_deg`) the post holds the undefined angle at its last value when that is
  exact. Otherwise it refuses with a `GcodeError` and asks for a rotary hint or a lower `pole_deg`. It never posts a
  nearest fit for a chain machine.
- A chain without revolute joints posts its own fixed tool axis, which need not be +Z. Arcs are not fitted.

`examples/gcode_machines/example_bridge_saw_5axis.json` is an EXAMPLE placeholder: X 3800, Y 2450, Z 450 mm,
C -185 to 185, A 0 to 90 degrees, table 3500 x 2000 mm, rapids 30 and 8 m/min, each labelled with the range of maker
claims it was taken from. Pivot offsets, the blade centre and every body section are assumed. No real machine is
matched. Its header and notes say so.

### Rotary hint

Added 2026-11-28. A motion record may carry `"rotary": [a1, a2]` (degrees, primary and secondary). The planner uses
it to choose among equal answers: the angle that is undefined at a pole, the two head directions of a vertical saw
cut, a turn of 360 degrees. The post never trusts it. It uses the hint only after `axis_of(a1, a2)` reproduces the
pose axis within 1e-6 degrees and both angles lie inside the limits. Otherwise it raises `GcodeError`. A hint on a
machine without rotary axes is refused. Hints work on `table`, `head` and `chain` machines.

On a `chain` machine the read-back checks the hinted words too. `compare_gcode` accepts a block for a hinted record
only when its rotary words equal the hint within half a unit of the last rotary decimal. `GcodeCheck.rotary_mismatch`
counts the blocks that were at the pose with other words. This closes a gap at a pole: with TCP on, the tip and the
tool axis are the same for every value of the undefined angle, so the pose alone cannot show a wrong word. `table`
and `head` machines are compared by pose only, as before.

### Linear travel

Added 2026-11-28. Until then the post read `limits` only for the rotary fit. Now every posted block is checked
against the limits the machine lists for its linear letters: approach blocks with the `safe_z` word, rapids, cutting
blocks, the blocks of a split rotary move, and arcs with their extreme points. The check reads the machine's axis
values (`MillMachine.axis_values`), also when TCP is on. A value outside raises a `GcodeError` whose `.refusal` is
the typed `travel_limit` refusal with the word, the joint, the value, `lo` and `hi`. Machines that list no linear
limit post as before. A `head` machine with TCP and no tool length cannot be checked: the post says so in a warning.

A cutting record right after an approach (a joint move before it, or a rotary rewind) is now one plunge block. It
used to be split by `max_rotary_step_deg` from the last tip and the last angles, after the approach had already
retracted, turned and moved over the new point.

### Inverse time after an approach (G93)

Fixed 2026-11-28. In `G93` the F word of a block is 1 over its time in minutes: the feed over the tip path of that
block. The plunge that follows an approach runs from `safe_z` down to the point. Its time was computed from the
distance to the last tip before the approach, and from no distance at all when the program had no tip yet. Measured
on `generic_5axis_ac.json`: a plunge of 65.453 mm posted `F20`, the time of 30 mm, so the machine would have plunged
at 2.2 times the programmed feed. A program whose first motion was a cut posted `F1000000`. The time now comes from
the length of the block that is posted. Blocks that mix linear and rotary motion were right and are unchanged: the
tip path over the feed, and the blocks of a split move add up to the time of the move.

Affected: every program posted by `post.write_gcode` with `feed_mode: "G93"` in which a cutting record directly
follows an approach, on any kinematics. Of the shipped milling machine files only `generic_5axis_ac.json` uses `G93`.
A cutting record follows an approach directly when it is the first pose record after a joint move or a tool change,
and after a rotary rewind inside a cut. Programs that reach every cut by a rapid first, and all `G94` programs, were
not affected. The wire saw writer (`lithocam.wiresaw_cnc`, with `generic_xyc.json` and `generic_xyuv.json` in `G93`)
has its own code. It was not changed and not reviewed for this.

### Program split

With `max_lines`, `split: subprograms` writes a main program that calls `M98 P<sub_number + k>` and the subprograms,
each ending in `M99`. `split: files` writes standalone files. Each continuation file restarts the tool length
compensation, the spindle and the water, then approaches the last position from `safe_z`. In `files` mode the split
prefers a point where the tool is out of the cut.

### Read-back gate

`gcode_points` parses the G-code and applies the forward kinematics (rotary angles and XYZ through the pivots, or
TCP) to recover the tip and tool axis after every motion block, arcs included. `compare_gcode` checks that every
pose record reappears in order, within `tol_mm` (default two units of the last decimal) and `tol_deg` (default
`pole_deg` + 0.001 deg on 5-axis). Approach, rewind and linearisation blocks between matches are allowed.
`post.joint_targets(text, "gcode")` returns nothing: G-code carries no robot joints.

#### The words the read-back models

Changed 2026-11-28. The reader used to act on G0 to G3 and G17 to G19 and to ignore every other word. A `G91` line
before the first motion passed the gate, although the machine would then move incrementally. The reader now accepts
the words below and refuses every other one. `post.readback_words(machine, io)` returns the list for one machine
file.

| Word | Accepted | What the reader does with it |
|---|---|---|
| `G0`, `G1` | always | motion mode: rapid, line |
| `G2`, `G3` | when the file has `arcs: true` | arc with `I`, `J`, `K` in the active plane |
| `G17`, `G18`, `G19` | always | arc plane |
| `G4` | always, with `P` | dwell, no motion. An axis word in the block is refused |
| `G90` | always | absolute positions, which is what the reader assumes |
| `G21` | always | millimetres, which is what the reader assumes |
| `G93`, `G94` | always | feed mode. It changes the time of a block, not its end |
| `G40`, `G80` | always | cutter compensation off, canned cycle off: the states the reader assumes |
| `G54` to `G59` | only the ones in the file's `header` | the program zero is that work offset, as the file states |
| the compensation code | the first G number of `tcp_on` (with TCP) or `length_comp` that is not a word above | compensation on |
| the cancel code | the same from `comp_cancel` | compensation off. Motion after it, when compensation was on, is refused |
| `M0`, `M3`, `M4`, `M5` | always | words of the writer: operator stop, spindle |
| `M2`, `M30` | always | program end. Motion after it in the same file is refused |
| `M98 P<n>`, `M99` | in a subprogram split | the calls of the main program must name the files that follow, in order, once each. A repeat count, a call from a subprogram and motion in the main program after a call are refused |
| other M numbers | when they stand in an action of the cell I/O (`mcode`, `call`, `template`) | none: coolant, air, a tool changer |
| letters | the machine's axis letters and `F S T H D P O I J K` | `I J K` only on an arc block |

Refused, each with a `GcodeError` whose `.refusal` is the typed `gcode_not_modelled` with the file, the line and the
word: `G91`, `G20`, `G92`, `G52`, `G53`, a work offset the header does not state, `G54.1`, `G68`, `G51`, `G41`,
`G42`, `G43` and its family unless it is the file's compensation code, `G28`, `G30`, `G10`, `G65`, canned cycles
`G73` to `G89`, path modes `G61` and `G64`, any G or M number not in the table, an axis letter the machine does not
have, `R` and `L` words, and axis words before any `G0` or `G1`.

The writer scans its own output with the same rules before it returns it. A machine file whose `header`, `footer`,
compensation line or cell I/O action holds a word the reader does not model is therefore not posted: `write_gcode`
raises the same refusal. The three shipped machine files hold no such word.

Limits of the read-back. It does not check that a compensation line is present when a tool needs one. On a file
with `arcs: true` it checks the end of an arc and the points the writer merged into it, not that an arc stands
where the writer put one. A compensation line that switches with an M word is not modelled and is refused unless
the M number stands in the cell I/O. `compare_gcode` reads the cell I/O from its `io` argument, else from the
machine file, else from the `io_map` record. The wire saw has its own reader (`wiresaw_cnc.gcode_positions`), which
this change does not touch.

## 4. What the studio still needs

- A dialect entry `gcode` in the post box and a machine-file selector for it; the post call passes
  `machine=` and `work_frame=station.work_frame()`; the read-back check uses `compare_gcode`, not `joint_targets`.
- A cell I/O file selector that sets `Station.cell_io` (`""`, `"default"` or a path) and shows the expansion's
  warnings.

## 5. Limits

- No program in this page ran on a controller, a controller simulator or a machine.
- The URScript port ranges checked (digital 0..7, analog 0..1) are the standard I/O only; tool and configurable I/O
  are not modelled.
- Input waits have no timeout.
- The G-code dialect is plain ISO words. Arc direction follows the right-hand rule about +Z (G17), +Y (G18) and
  +X (G19); check it against the control.
- The turntable yaw of a robot station is not carried into the G-code post: the work frame is the part frame.
