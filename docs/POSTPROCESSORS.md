# CAM post-processors: a light reading for lithocam

Date: 2026-11-12
Scope: a small reading of about 25 pages and search result sets, from standard web searches only. No PDFs were downloaded and no paywalled text was read. ISO standards were seen only through their public catalogue pages.

Status: reading notes, not validated. The section "What lithocam implements today" at the end maps the notes onto the code.

## Summary

- A post-processor turns machine-neutral cutter-location (CL) data into code for one controller. ISO 3592 defines the CLDATA file format. ISO 4343 defines the post-processor commands carried in CLDATA. G-code (ISO 6983 / RS-274) is the usual output. STEP-NC (ISO 14649) aims to replace that model with feature-based programs.
- Open posts (FreeCAD CAM) and commercial posts share one shape. They read a stream of motion and state records, keep modal state, and write a block only when a value changes. They add header, tool-change and footer blocks from a machine profile.
- 5-axis posts solve tool axis vector to rotary angles per machine type. Most tool axes have two rotary solutions. Near the pole (tool axis parallel to a rotary axis) the angle becomes undefined and small vector changes ask for large rotary moves. Posts must pick a solution, guard travel limits, and linearise between points.
- Controllers with tool centre point control (Fanuc G43.4, Heidenhain M128 / FUNCTION TCPM, Siemens TRAORI) take tool tip plus orientation and do the kinematics themselves. Without TCP the post must emit machine joint coordinates, which ties the program to one machine and one tool length.
- Robot posts receive a pose, the joint solution and a configuration triple per target. They write frame, tool, speed and blending instructions, and split long programs. Configuration data (KUKA Status/Turn, ABB robconf) pins the joint solution so the controller does not choose a different one.
- Post systems keep the machine description out of the post logic. A typical split is a machine definition, a control definition and a post file.
- Verification means running the posted code on a simulator of the same dialect: CAMotics or LinuxCNC for G-code, URSim for URScript, a virtual controller for KRL and RAPID. Reported faults include missing tool length offset, wrong arc plane, and rotary moves that oscillate or flip.

## 1. What a post-processor is and where it sits

A CAM system computes toolpaths in part coordinates. It does not know the target controller. A post-processor converts that neutral output into the program a specific machine accepts.

**Standards in the chain.**

- **APT and CLDATA (ISO 3592).** ISO 3592:2000 specifies the CLDATA reference language and its file layout. Its record types cover post-processor commands, tool position data and part contour description. The name comes from cutter location data. ISO lists the 2000 edition as current, last confirmed in 2021. Source: [ISO 3592:2000 catalogue](https://www.iso.org/standard/33798.html).
- **Post-processor commands (ISO 4343).** ISO 4343:2000 defines the post-processor statements (tool change, spindle, coolant and similar) that a CAM processor writes and a post reads. They are encoded on the 2000-class and 20000-class CLDATA records. The standard requires every ISO NC language processor to produce these records and every post to accept them. Sources: [ISO 4343:2000 catalogue](https://www.iso.org/standard/33799.html), [iTeh preview](https://standards.iteh.ai/catalog/standards/iso/848b5e4b-62f6-4bec-bace-d18b9ddfae7a/iso-4343-2000).
- **G-code (ISO 6983 / RS-274).** The output language for most mills. The NIST RS274/NGC Interpreter Version 3 report (NISTIR 6556, Kramer, Proctor, Messina, 2000) is the public reference. It describes an interpreter that reads NC code and calls a set of canonical machining functions. LinuxCNC descends from this work. Source: [NIST publication page](https://www.nist.gov/publications/nist-rs274ngc-interpreter-version-3?pub_id=823374).
- **STEP-NC (ISO 14649).** A feature- and workingstep-based data model. ISO 14649-17 states that the older language programs the tool centre path relative to machine axes, not the machining process relative to the part, and that vendors extend it beyond its scope. Source: [ISO 14649-17:2020 catalogue](https://standards.iteh.ai/catalog/standards/iso/0eb9e578-4c89-4e13-8983-b85379e189f4/iso-14649-17-2020).

**Where lithocam sits.** lithocam already produces CL data (tip position, tool axis, feed, tool id, operation boundaries). In the ISO model that is the CAM processor side. The new work is the post side.

## 2. Pipeline stages inside a post

**Reference architecture (FreeCAD CAM).** The FreeCAD developer wiki describes the post pipeline in stages. Configuration merges machine, user, job and run settings. Ordering groups operations per fixture and drops repeated tool changes when two operations share a tool. Expansion turns canned drilling cycles into plain moves where needed and splits arcs if the machine requires it. Conversion applies units and precision, formats lines and comments, and suppresses unchanged axis and feed words (modal filtering). It also inserts preamble, postamble, operation and tool-change blocks. A final pass removes redundant moves and adds line numbers. The post returns text and the caller writes the file. Source: [FreeCAD Postprocessing developer wiki (sliptonic mirror)](https://github-wiki-see.page/m/sliptonic/FreeCAD/wiki/Postprocessing). The official FreeCAD wiki page ([CAM Post](https://wiki.freecad.org/CAM_Post)) refused the automated fetch, so this reading relies on the mirror.

**Event model.** A common post design is a script that the kernel calls with one NC record at a time. Entry functions cover the header, each operation section, rapid, linear and circular moves, canned cycles, spindle speed, radius compensation, commands such as spindle stop, and the footer. 5-axis moves arrive with position plus direction components.

**Stage notes with the G-code facts a post must respect.** All items below come from the [LinuxCNC G-code reference](https://linuxcnc.org/docs/stable/html/gcode/g-code.html) unless marked.

- *Parsing CL records.* Read motion, tool, feed, spindle, coolant and cycle records in order. Keep a modal state object.
- *Units.* G20 selects inches and G21 millimetres. Convert once, at the boundary.
- *Work offsets.* G54 to G59.3 select coordinate systems 1 to 9. Offsets are stored on the controller and set with G10 L2. The post names the offset; it does not bake it into coordinates.
- *Tool change and length offset.* G43 applies the tool table length offset (H word or loaded tool). G43.1 and G43.2 apply given or added offsets.
- *Radius compensation.* G41 / G42 offset left / right of the path with an optional D word. LinuxCNC requires a lead-in at least as long as the tool radius and forbids compensation in the YZ plane.
- *Spindle and coolant.* M3/M4/M5 and coolant M codes. A post that leaves out coolant codes forces hand edits.
- *Rapid vs feed.* G0 vs G1 with F. A post should avoid dog-leg rapids that cut across the part.
- *Arcs and arc fitting.* G17/G18/G19 select the XY, ZX or YZ plane, and arcs lie in the active plane. G2 is clockwise viewed from the positive end of the normal axis. Centre format is preferred. LinuxCNC rejects an arc when start and end radii differ by more than 0.05 in / 0.5 mm, or by more than 0.0005 in / 0.005 mm and 0.1% of radius. A post that fits arcs to CL points must stay inside this check.
- *Canned cycles.* G81 to G89 cover drilling, boring and tapping with an R retract plane and optional L repeats. G83 pecks by increment Q and retracts to R between pecks. G84 is right-hand tapping with feed equal to spindle speed times pitch.
- *Line numbers, block format, modal suppression.* Optional N words, fixed decimal precision per address, and change-only output (FreeCAD above).
- *Safe start and end.* A start block that sets plane, units, absolute mode and cancels compensation; an end block that retracts, stops spindle and coolant, and ends the program. A FreeCAD forum thread discusses adding G49 (cancel tool length) to the LinuxCNC post's init block ([FreeCAD forum](https://devtalk.freecad.org/t/linuxcnc-processor-cancel-tool-length-compensation-g49-in-init-g-code/50230)).
- *Program size.* Robot posts split programs by a maximum line count (section 4). This reading found no public numeric limit for CNC controllers; the value belongs in the machine file.

## 3. Multi-axis posts

**Inverse kinematics per machine type.** Lee and She (1997) built a post on homogeneous transformation matrices for three configurations: table-tilting, spindle-tilting, and table/spindle-tilting. They checked it with a trial cut measured on a CMM. Source: Lee R.-S., She C.-H., Int. J. Adv. Manuf. Technol. 13(9):658-665, 1997, [doi:10.1007/BF01350824](https://www.doi.org/10.1007/BF01350824) (abstract only). The LinuxCNC 5-axis kinematics page derives the forward and inverse transforms for table rotary/tilting machines (xyzac-trt, xyzbc-trt) with pivot offsets. It solves one angle from the third row of the orientation equation and the other from a ratio of rows, and states that CAM post-processors usually do this conversion. Tool length enters as an extra Z offset through a HAL pin. Source: [LinuxCNC 5-axis kinematics](https://linuxcnc.org/docs/stable/html/motion/5-axis-kinematics.html). The page does not discuss head-head machines, multiple solutions or singularities.

**Two solutions and the pole.** A 5-axis machine usually has two rotary poses for one tool axis. Picking the pose with the least tool-axis change between points can fall outside travel limits. When the tool axis is parallel to a rotary axis, that axis is singular and small orientation changes demand large rotary moves. A post can limit the singular axis by moving the other rotary axis slightly and accepting a small, bounded tool-axis deviation. It can also add intermediate points so the tool tip stays within a set deviation from the straight line during rotary moves (linearisation). A 2023 paper in *Machines* treats the two-solution case and the infinite-solution case at the singularity ("Rotation-Angle Solution and Singularity Handling of Five-Axis Machine Tools for Dual NURBS Interpolation", *Machines* 11(2):281; seen only as a search snippet, full text not read).

**Rotary wrap and rewinds.** A rewind retracts to a safe position, rotates the axes above the re-entry point, and returns. The post must track the unwrapped angle, choose the shortest path where the axis is continuous, and retract before unwinding where it is not.

**TCP vs machine coordinates.**

- *Fanuc G43.4 / G43.5.* Fanuc America describes tool centre point control as the program stating where the tool should be, with the control computing axis motion and removing kinematic math from the post. Source: [Fanuc America 5-axis](https://www.fanucamerica.com/cnc-applications/5-axis).
- *Heidenhain M128 / FUNCTION TCPM.* Holds the tool tip position while tilt axes move. Heidenhain sells TCPM as a control option. Source: [Heidenhain options and accessories brochure](https://www.heidenhain.de/fileadmin/pdf/en/01_Products/Prospekte/PR_Options_and_Accessories_for_TNC_ID827222_en.pdf).
- *Siemens TRAORI.* Activates orientation transformation. Orientation can be given as machine axis angles (A, B, C), Euler or RPY angles (A2, B2, C2), or a direction vector (A3, B3, C3) pointing from tool tip to tool holder. ORIWKS and ORIVECT select interpolation modes. Source: Siemens 840D sl programming manual, tool orientation section, as hosted on [ManualsLib](https://manualslib.com/manual/1670082/Siemens-Sinumerik-840d-Sl.html?page=333) (third-party host, 2011 edition).
- *LinuxCNC.* The kinematics module does the transform once configured. Forum users describe switching it with custom M codes. This reading did not find a G43.4 equivalent in the official docs.

With TCP the post emits tip position plus orientation and the program survives a tool length change. Without TCP the post emits joint coordinates and must include the tool length and pivot offsets.

**Inverse-time feed.** In G93 mode an F word means the move takes 1/F minutes. Every G1, G2 and G3 line then needs its own F. G0 is unaffected. Source: [LinuxCNC G-code reference](https://linuxcnc.org/docs/stable/html/gcode/g-code.html). Posts use it for simultaneous rotary moves, where a linear feed per minute does not describe the tip speed.

## 4. Robot posts

**Robot post model.** A typical robot post is one class with methods called in program order: program start, set frame, set tool, set speed, set zone (blend radius), joint move, linear move, circular move, set digital output, wait for digital input, message, program finish and program save. The linear move receives the target pose, the joint solution and a configuration triple (rear, lower arm, flip). A maximum line count splits long programs into subprograms called in sequence.

**Per controller.**

- *UR URScript.* `movel` takes a blend radius `r`, where 0 means stop at the point. `servoj` streams joint setpoints at a fixed period; the e-Series manual gives a default `t` of 0.002 s and a `lookahead_time` range of 0.03 to 0.2 s. Sources: [UR script directory](https://www.universal-robots.com/manuals/latest/en/pdf/ps5/script-directory/), [UR servoj article](https://universal-robots.com/articles/ur/programming/servoj-command). lithocam already writes this dialect.
- *KUKA KRL.* PTP, LIN, CIRC and spline motions, approximated with C_DIS and related `$APO` settings. Status and Turn select one axis solution among several; Beckhoff's KUKA-compatible reference points to the KUKA system software manual for detail ([Beckhoff TF5120 structures](https://infosys.beckhoff.com/content/1033/tf5120/13081351563.html)). This reading found no official KUKA manual page; the KRL details here are indicative.
- *ABB RAPID.* A robtarget holds position, quaternion orientation, `robconf` (cf1, cf4, cf6, cfx) and external axes. Each cf value names the 90 degree quadrant of an axis. Zone data sets corner blending for fly-by points. Source: [FZI robot interface notes on ABB](https://fzi-robot-interface-proposal.readthedocs.io/en/latest/industry/ABB.html). An official ABB RAPID reference was not reached in this reading.
- *Fanuc TP.* This reading did not cover TP syntax.

**Robot machining specifics.** For a spindle on a robot, rotation about the tool Z axis is free, so the CL tool axis gives only 5 of 6 pose degrees of freedom. The post or the planner must choose the sixth, and can use it to avoid singularities and joint limits. A 6-axis robot cannot cross a singularity on a linear move.

## 5. What the post must know about the machine

- **FreeCAD CAM.** Machine, user, job and run settings merge into one configuration before the post runs (section 2).
- **Robot posts.** The robot model holds kinematics and limits. The post holds only the dialect. Each robot links to one post.

Common content: axis names and order, kinematic chain with offsets, travel and rate limits, controller dialect, supported functions (TCP, G93, canned cycles, arc planes), header and footer templates, and number formats.

## 6. Verification

- **G-code.** CAMotics simulates 3-axis G-code, shows the toolpath and the cut stock, and exports the result as STL. It is GPL-2.0+. Source: [CAMotics overview (LinuxLinks)](https://www.linuxlinks.com/camotics-3-axis-cnc-gcode-simulator/). LinuxCNC can run with simulated hardware and Vismach models, which its 5-axis page uses to show the kinematics ([LinuxCNC 5-axis kinematics, section 6.1](https://linuxcnc.org/docs/stable/html/motion/5-axis-kinematics.html)). Running the posted file through the target interpreter catches syntax and arc-radius errors.
- **Robots.** URSim emulates a UR controller for offline program tests and runs on Linux or a Linux VM ([MathWorks URSim setup](https://mathworks.com/help/robotics/urseries/ug/setup-ursim-offline-simulator.html)). KUKA OfficeLite and ABB RobotStudio provide virtual controllers for KRL and RAPID. This reading did not reach vendor pages for those two; confirm licensing before planning on them.
- **Reported faults.**
  - Tool length and diameter offsets wrong or generic, needing hand edits; coolant codes missing; head-table machines oscillating around zero on a rotary axis.
  - Rotary travel limits hit when the chosen solution is out of range.
  - Wrong arc plane and wrong units appear in practitioner forums. This reading found no primary source with a measured frequency. The defensive checks are cheap: emit G17/G18/G19 and G20/G21 explicitly in every safe-start block.

## Design for lithocam

*Suggestion only. Not validated. It reflects this reading, not a tested design.*

**Layer 1: CL-data model.** One neutral, ordered record stream, close to ISO 3592/4343 in meaning but stored as plain data (JSON or a typed in-memory list). Record kinds: `ToolChange(id, length, radius)`, `Spindle(rpm, dir)`, `Coolant(mode)`, `Feed(value, mode)`, `Rapid(p)`, `Linear(p, axis?)`, `Arc(p, centre, normal, cw)`, `Cycle(kind, params, points)`, `OpStart(name)` / `OpEnd`, `Comment`, `Dwell`. Positions are tool tip in a named part frame, always millimetres. The tool axis is a unit vector on each 5-axis record. No machine, controller or offset values live here. An APT/CL text writer becomes one more dialect on this stream, which gives a cheap round-trip test.

**Layer 2: machine-definition file.** One file per physical cell, separate from code. Contents: machine kind (3-axis, table-table, head-head, head-table, 6-axis robot, robot plus track or turntable); kinematic chain with pivot offsets; axis names and order; travel, velocity and rate limits; which rotary axes are continuous; supported functions (TCP mode, G93, canned cycles, arc planes, splines); work offset register; robot tool and base frame indices; configuration policy (fixed robconf or S/T, or nearest); maximum program lines; number formats; header and footer templates. Keep the dialect name here so one machine file selects one writer.

**Layer 3: kinematic solver (shared, between layers 1 and 4).** For CNC without TCP: tool axis to rotary angles, both solutions, choose by continuity then limits, detect the pole cone and hold the near-singular axis, unwrap angles, insert retract-rotate-return when a limit forces a rewind, and add intermediate points so the tip deviation stays under a tolerance from the machine file. For CNC with TCP: pass tip and vector through. For robots: reuse the existing lithocam robot path code to pick the free rotation about the tool axis and the joint solution, then attach configuration flags. Every choice is logged per point so the verification layer can show it.

**Layer 4: dialect writers.** One small writer per controller. Each writer only formats; it does no geometry.

- *ISO / Fanuc*: G17-G19, G20/G21, G54-G59, G43 H, G41/G42 optional, G2/G3 centre form, G81-G89, G93 for simultaneous rotary moves, G43.4 when TCP is on.
- *LinuxCNC*: as ISO, with its arc-radius check enforced in the writer, and no G43.4 unless the machine file says the kinematics module handles it.
- *Heidenhain*: conversational blocks, M128 or FUNCTION TCPM for 5-axis.
- *Siemens*: TRAORI with A3/B3/C3 vectors for 5-axis.
- *URScript* (exists), *KRL* (exists), *RAPID* (new): frame and tool setup, move with blend or zone, configuration data per target, split by line limit.
- *APT/CL*: neutral text dump of layer 1 for exchange and debugging.

Each writer keeps a modal state and writes only changed words. Each writer has fixed safe-start and safe-end blocks that set plane, units, absolute mode and cancel compensation explicitly.

**Layer 5: verification.** Three gates, cheapest first. (a) Static: re-parse the posted file and replay it into a CL stream; compare with layer 1 within tolerance. Check limits, arc radii, F present in G93 lines, tool length active before the first feed move. (b) Simulator: CAMotics or LinuxCNC sim for G-code, URSim for URScript, a virtual controller for KRL and RAPID where licensed. (c) Visual: render the replayed path in Rhino coloured by rotary jump size and configuration change, for a person to accept. No code reaches hardware until a hardware gate is opened.

## What lithocam implements today

- **Layer 1 (records):** `lithocam.post.Rec`. Kinds: start, end, comment, tool, speed, movej, movel, pause, io_set, io_wait, spindle, gripper and call. Robot targets carry joint values from lithocam's own verified IK. Machine-tool records (rapid, linear, arc, cycle with a tool axis) are not built yet.
- **Layer 3 (kinematics):** `lithocam.studio.kinematics` provides URDF forward kinematics, the Jacobian and damped least-squares IK. Tests check them against the published UR10e DH parameters and finite differences. `lithocam.robot` (Tesseract) adds collision checks.
- **Layer 4 (writers):**
  - `urscript`: `movej`, `movel` with joint targets (linear, ends in the verified configuration) and `movep` to a Cartesian target along cuts, `set_tcp`, `set_payload`.
  - `krl`: `PTP {AXIS}`, `LIN {X..C}`, `$TOOL`, `$LOAD`, `$VEL`, `$APO`.
  - `rapid`: `MoveAbsJ`, `MoveL` to a robtarget, `tooldata` with the tool load, `speeddata`, `zonedata`.
  - `cl`: neutral text that round-trips.
  - 65 plug-in posts for other controllers, see "Plug-in posts" below.
- **Layer 5 (verification), gate (a):** `post.joint_targets` reads the joint targets back from every dialect; `post.read_motions` reads every Cartesian target and the TCP in force. The post gate below checks both.
- **Not yet:**
  - the machine-definition file (layer 2) for robots (the G-code post has its own, `docs/CELL_IO.md`);
  - ABB `cfx` and KUKA Status and Turn on linear moves (`ConfL \Off`; the PTP before a LIN sets the configuration);
  - a work-object or base frame option (targets are in the robot base);
  - simulator gates (b) in OfficeLite and RobotStudio (URSim runs exist for the UR10e).

## Post gate (lithocam studio and `api.Session.post`)

The before-push gate (rulings D9, D10, D11 of 2026-11-15; coolant ruling of 2026-11-16) runs in
`studio.program.gate_records` and `studio.program.write_checked`, shared by the studio's Post and `Session.post`.

**Refused before writing.**
- Any error of the plan. A generator that raises is an error on its step (`GEN_FAILED`); a step that cannot run (tool
  not in the library, missing target, no part or stock) is an error (`STEP_NOT_READY`). Each issue is a typed record
  (`program.Issue`: code, severity, step, message, value, limit); `Result.issues` and the studio's Issues list show them.
- Unreachable or colliding samples, unless `allow_unreachable` (the studio asks first).
- A plan made without collision checks, unless `allow_no_collisions` (the studio asks first). `Session.post` posts a
  given `result=`, else the last simulation of the unchanged station and program, else it simulates with
  `collisions=`, which is then a required argument. The stale-result key (`program.station_key`) includes the
  collision flag.
- A wet-only tool (electroplated or sintered diamond; the `wet_only` column of the tool library CSV, or a tool's
  `wet_only` attribute) on a stone material when the cell I/O has no water output for the robot's controller. The
  medium is plain water. Wood, boards, foam and dry tools are unaffected.

**Written into the program.** A header after the program start: the station key, whether collisions were checked
(or that the plan was posted with `allow_no_collisions`), an `allow_unreachable` acknowledgement, and for wet-only
tools "coolant: plain water".

**Units and approximation (D9).** `blend_mm` is millimetres in every dialect: the UR blend radius (posted in metres),
KUKA `$APO.CDIS` with `C_DIS` on LIN, the ABB zone (a predefined `zN` when one has that size, else a declared
`zonedata`). It applies to moves without their own radius (records from `post.approximate` carry their own). The old
option `blend` (metres for URScript, millimetres otherwise) is read for one release with a `DeprecationWarning`.
KUKA `$APO.CPTP` is a percentage, not a distance: it is written only from `cptp_pct` with `cptp_source` (the KUKA
document or cell setting it comes from), and only then do PTP moves get `C_PTP`. lithocam has no KUKA system software
manual on disk to take a value from.

**Payload (D10).** A tool record's `mass` of None or 0 is unknown. KRL and RAPID refuse it unless
`allow_unknown_payload`; then the program carries a PLACEHOLDER line and the warnings a line. A known mass posts
`$LOAD = {M, CM, J}` (KRL) and the tooldata load (RAPID) from the record's `mass` (kg), `cog` (mm, flange frame) and
`inertia` (kg m2); an unknown centre of gravity or inertia gets its own PLACEHOLDER line. URScript writes
`set_payload` when the mass is known (with the centre of gravity when known), else a comment. Spindle presets that
state no mass (`mass_kg` 0) post an unknown payload; a wire tool's load (the bow saw) is not modelled.

**Centre of gravity (H2).** When the mass is known, `studio.cog` computes the centre of gravity in the flange frame
as the mass-weighted centroid of the mounted bodies, each a cylinder: the spindle's plate, body and nose
(`Spindle.solids`), an extension holder (`Station.tool_extensions`, a cylinder of the nose diameter) and the cutter's
shank and flutes. The record's `cog_case` says which case applied and the header says it:

| case | when | what is posted |
|---|---|---|
| per-body masses | every body has a mass of its own (`Spindle.body_masses_kg`, the tool library columns `holder_mass_kg` and `mass_kg` for the cutter) | the centroid of those masses; inertia as the sum of solid-cylinder inertias about it (parallel axis theorem), diagonal terms in the flange axes, products of inertia named and dropped |
| volume share | a body has no mass: the stated total (`Spindle.mass_kg`), less the masses given, is shared over the bodies without one by cylinder volume, uniform density | the centroid; inertia stays the controller-neutral default (a point mass, marked PLACEHOLDER) |
| stated | the preset states `Spindle.cog_mm` | that point, combined with a holder or cutter that has a mass |
| placeholder | the geometry is not enough (a side-mounted spindle without body sizes, masses that do not add up) | a point on the tool axis at half the stack length from the flange (the stack runs from the flange origin to the TCP, so for a coaxial stack (0, 0, TCP z / 2)), with a PLACEHOLDER line in the program and the warnings |

A cutter or holder without a mass of its own is left out of the load, and the header line says so. `Spindle.cog_mm`
and `Spindle.body_masses_kg` are empty in every preset: lithocam invents no mass. A placeholder centre of gravity is
refused until `allow_placeholder_cog=True` (the studio asks first, default No; CLI `--allow-placeholder-cog`).

**Read-back.** The joint targets and E1 values must equal the plan. Every Cartesian target (URScript `movep`, KRL
`LIN`, RAPID `MoveL`) must equal the planned pose within the posts' rounding (0.002 mm, 0.001 deg) and must be where
forward kinematics of the planned joints puts the TCP the program has in force (0.01 mm, 0.01 deg; adds the TCP
rounding and the IK acceptance). Rotations are compared as matrices, so the KUKA B = +-90 deg case reads back. This
second check found the wire-blank defect: the statue `WireBlank` RAPID posted tool0 targets under `t_WIRE7` with a
440 mm TCP, because `set_tool` gave the wire the spindle TCP and the wire step wrote no tool record. Wire tools now
mount tool0.

**Program size.** KRL and RAPID programs longer than `max_lines` are split into a main program that calls its parts
in order (`<name>_p1`, `<name>_p2`, ...): KRL one `DEF` per file, RAPID one module per part with its procedure, the
data declared once in the main module. A cut falls only right after a line where the robot stands still (an
exact-stop PTP or LIN, a `fine` MoveL or MoveAbsJ, HALT, Stop). `MAX_LINES_DEFAULT` (KRL 1400, RAPID 5000) copies the
vendored robodk posts' own defaults (KUKA_KRC4.py, ABB_RAPID_IRC5.py); they are not controller specifications, and the
program says so: set `max_lines` for your controller (0 = no split). `post.write` refuses a split program;
`post.write_files` returns every file, and `Session.post(path=...)` and the studio write the parts beside the main
file. The read-back runs across the parts. `max_bytes` (optional) limits the size of each file the same way, and
`part_name` (default `{name}_p{k}`) names the parts.

**Controller profile (H1).** The real limits of a controller are not known, so they are data on the station
(`Station.controller`, `lithocam.controller`): max_lines per module, optional max_bytes, module naming, a note and a
source. Each robot has a suggestion in `python/src/lithocam/controller_profiles.json`: the line limit of the vendored
open post for its controller family (IRB 6700: `ABB_RAPID_IRC5.py` line 101, 5000), labelled "suggested, from the open
post for this controller family, not verified on a controller". A KUKA robot has no single suggestion: the limit
depends on the controller generation, `KR C4` (`KUKA_KRC4.py` line 113, 1400) or `KR C2` (`KUKA_KRC2.py` line 108,
2500), see "KUKA controller generations" below; `KR C5` is in the table with no suggestion until a source is added. The UR10e has no suggestion (the
URScript post does not split; the open UR posts state 250, 1000 and 5000); a robot with no source says "no
suggestion: set for your controller", posts one file and asks for a value (or `allow_unsplit`) when the program is
longer than `post.MAX_LINES_DEFAULT`. A test compares every number with its vendored file.

The profile has a state, stored in the profile, the station file and an exported file:

- `suggested`: untouched.
- `edited`: a value changed. The history keeps field, old and new value, date and an optional note.
- `dry-run passed`: the dry run package for the current values was loaded on a controller or simulator and the pass was
  recorded (date, where, program). Any later change returns the state to `edited`.

Changing a limit needs an explicit act (`allow_change_limits=True`, the studio's Edit controller limits button).
`Session.set_controller`, `restore_controller`, `export_controller`, `import_controller(path, max_lines=)`,
`dry_run(path)` and `record_dry_run(outcome, where, module=)` do this headless. The CLI takes
`--controller-profile=FILE` and `--max-lines=N` on `post`. An imported profile is `edited` unless the file records a
passed dry run for the same robot model, dialect and limits. A post option `max_lines`, `max_bytes` or `part_name`
overrides the profile for that post and the header says so.

The dry run (`studio.dryrun`) is a small program for the limits under test: at least three parts at the current limit,
joint and linear moves of at most 8 degrees around the cell's home pose, no tool, spindle or water, 10 percent joint
speed and 50 mm/s, DRY RUN in its header and in every file name (`DRY_RUN_<robot>`, parts `DRY_RUN_<robot>_p1` ...),
the main program calling the parts in order. It is read back like any program (joint targets and every Cartesian target
across the parts). Load it on the controller simulator or the controller and run it in T1 (manual reduced velocity) at
reduced override with the cell clear, then record the outcome: "loaded and ran" sets `dry-run passed`; "refused at
module N" does not. On KUKA controllers T1 limits the programmed velocity to 250 mm/s, and new or modified programs
must be tested first in T1 (KUKA System Software 5.5 Operating and Programming Instructions for System Integrators,
sections 3.5.3 and 3.8.1; Controller KR C2 edition2005 Operating Instructions, sections 5.5.3 and 5.8.1; KUKA
training documentation Robot Programming 1, KUKA System Software 8, section 3.3). A KRL dry run name that would break
the 24-character KRL name rule with its part suffix is shortened: `DRY_<robot>_KRC2`, then `DRY_<robot>_C2`, then a cut
robot name.

What a production post writes into the header (KRL and RAPID), and what it needs:

| state | header line | needs |
|---|---|---|
| `suggested` | `controller limits: suggested default, not verified on this controller` (with the limits and source) | nothing |
| `edited` | `controller limits edited on <date>, dry run not recorded` (with what changed) | an acknowledgement: `allow_unverified_controller=True`, `--allow-unverified-controller`, the studio's Yes |
| `dry-run passed` | `controller limits: dry run passed on <date> at <where> (program <name>)` | nothing |

```python
s.simulate("Program1", collisions=True)
text = s.post("Program1", "rapid", options={"max_lines": 4000})                # posts the cached, checked plan
text = s.post("Program1", "krl", collisions=False, allow_no_collisions=True,  # explicit, recorded in the header
              allow_unknown_payload=True, allow_unverified_controller=True)
s.set_controller(max_lines=900, allow_change_limits=True, change_note="shop limit")    # state: edited
d = s.dry_run("dry/DRY_RUN.src")                    # build, read back and write the dry run package
s.record_dry_run("loaded and ran", "KUKA OfficeLite")                                  # state: dry-run passed
```

### KUKA controller generations (KR C2 and KR C4)

KR C2 and KR C4 take different KRL and have different program size limits, so lithocam does not assume one. The
generation is a field of the KRL controller profile (`Station.controller["generation"]`, saved in the station file).

- **Choosing.** `Session.set_generation("KR C2")` (or `"KR C4"`, `"KR C5"`; the spellings `KRC2` and `kr_c2` work), the
  studio's Controller generation box in the controller group, or `--generation=KR_C2` on the CLI `post`. Choosing
  loads the suggestion of that generation (state `suggested`) and writes a `generation` line into the history with the
  limits it replaced. If a dry run had passed for the other generation, the pass is cleared (a `dry-run cleared` line
  in the history) and the state is `suggested` for the new one; the dry run package must be built again, and its
  signature and file names carry the generation (`DRY_RUN_<robot>_KRC2`, `DRY_RUN_<robot>_KRC4`). Restore suggested
  keeps the generation.
- **A default.** A robot row (`default_generation` in `controller_profiles.json`) or the cell I/O file
  (`"controller_generation": "KR C2"`, krl cells only) may state one, and the robot library descriptor has an
  optional `controller.generation`. The cell file wins over the robot row; the user's choice wins over both. Today no
  robot row and no shipped cell file states one.
- **Forced choice.** Without a generation (none chosen, none stated) a KRL post, the dry run and a plug-in KRL post are
  refused with the reason: KR C2 and KR C4 take different KRL, the limits differ (KR C4 1400, KR C2 2500, KR C5 no
  suggestion), lithocam does not assume one, and where to give it. `krl_generation` is not accepted as a post option
  on a station (`write_checked`): the station setting is the only source, so the header and the dry run agree.
- **Plug-in posts.** `posts_compat.registry.GENERATION_POSTS` maps a generation to its vendored posts (`kuka_krc2`,
  `kuka_krc2_dat`, `kuka_krc2_dat_arc` and `kuka_krc4`, `kuka_krc4_dat`, `kuka_krc4_config`; `post_for_generation`,
  `generation_of`, `for_generation`). The studio offers the posts of the chosen generation (and `kuka_custom`, which
  names none); a plug-in post of the other generation is refused. Their validation level is unchanged: a read-back
  parser exists (`parsed`), no simulator or controller check does.
- **Header.** Every KRL program states the generation it was posted for (`; KUKA controller generation: KR C2 (posted
  for KR C2 ...)`, every part too), or `not stated` for a direct `post.write` without `krl_generation`. A KR C2
  program also lists, as comments, what no source settles for KR C2 (the paragraph after the table).

**What differs, and what lithocam writes.** Sources: the two vendored open posts (`KUKA_KRC2.py`, `KUKA_KRC4.py`
and their `_DAT` variants, Apache-2.0, robodk_postprocessors) and, from H6 (2026-11-16), KUKA documents that the owner
holds. The KUKA documents are not in the repo and may not be reproduced; they are cited by title and section only:

- **SI 5.5** (KR C2): KUKA System Software 5.5, Operating and Programming Instructions for System Integrators.
- **BA KR C2** (KR C2 hardware): Controller KR C2 edition2005, Operating Instructions (V5, 2010; the 2007 edition V3.3
  agrees where cited).
- **RP2 8.5** (KR C4): KUKA training documentation Robot Programming 2, KUKA System Software 8.5.
- **RP1 8** (KR C4): KUKA training documentation Robot Programming 1, KUKA System Software 8.

RP1 and RP2 are training documents, not the KSS 8 system integrator manual: where they are silent, KR C4 stays
unverified. "Before" is the native `krl` writer before H5. A difference is implemented where both open posts state it
for a construct lithocam writes (H5) or where a KUKA document states a rule (H6); the rest is listed as unverified, and
a KR C2 program says so in its header.

| construct | KR C4 open post | KR C2 open post | KUKA documents | lithocam before | lithocam now |
|---|---|---|---|---|---|
| axis target of a PTP | `PTP {AXIS: A1 ..}` | `PTP {A1 ..}` | the type tag of an aggregate is optional (SI 5.5 10.4.4); PTP takes AXIS, E6AXIS, POS, E6POS, FRAME, with an untagged axis example (SI 5.5 10.5.1); untagged SPTP axis example (RP2 8.5 11.3) | `PTP {AXIS: A1 ..}` | KR C2 `PTP {A1 ..}`, KR C4 `PTP {AXIS: A1 ..}`. Both valid KRL. Established |
| KRL names (program, parts, called routines) | not checked | not checked | at most 24 characters, letters, digits, `_` and `$`, not starting with a digit (SI 5.5 10.3.3; RP2 8.5 8.2.1) | not checked | checked for KR C2 and KR C4: a longer name is refused with the source; the dry run name is shortened to fit. Established |
| first motion of the main program | | | a complete PTP (POS, E6POS, AXIS or E6AXIS with all components) unless HOME (SI 5.5 7.3); BCO run (SI 5.5 7.5.5; RP1 8 5.4) | any | KR C2: a LIN as the first motion is refused. A first `E6AXIS` move lists only the external axes lithocam drives: unverified for KR C2 |
| `C_PTP` before a LIN | | | PTP-PTP needs only `C_PTP`; PTP-CP also needs `C_DIS`, `C_ORI` or `C_VEL` (SI 5.5 10.5.1); RP2 8.5 states no such rule | `C_PTP` | KR C2: `C_PTP C_DIS` when a LIN follows; KR C4 unchanged. Established for KR C2 |
| `$APO.CPTP` | the mm zone | the mm zone | percent for `C_PTP` (RP2 8.5 11.4.1); PTP approximation distance in percent by default, mm when so configured, variable not named (SI 5.5 9.2.8, 6.14.2) | percent, only with a sourced `cptp_pct` | unchanged. Established for KR C4; the open posts' mm feed is contradicted for KR C4. KR C2: unverified |
| `$APO.CDIS`, `C_DIS` on LIN | zone mm | identical | `$APO.CDIS` in mm (RP2 8.5 11.4.1); `C_DIS` uses `$APO.CDIS` (SI 5.5 10.5.3) | as now | unchanged. Established |
| `$ANOUT[n] =` value | | | values -1.0 to +1.0 for -10 V to +10 V (SI 5.5 10.8.2) | any value | KR C2: a value outside -1..1 is refused (a cell I/O output in volts); KR C4 unchanged (no source) |
| `EXT BAS (BAS_COMMAND :IN,REAL :IN )` | not written | written after `DEF` | EXT is a keyword (SI 5.5 10.3.3); when it is needed is not stated | not written | KR C2 writes it (open post). Unverified for KR C2 by the KUKA documents |
| declaration of called routines | none | `EXT name()` for every routine called | KR C2: global subprograms are reached by a branch, no EXT described (SI 5.5 10.3.2); KR C4: called by name and brackets, no EXT (RP2 8.5 9.2.2) | none | KR C2 writes `EXT` (open post), KR C4 none. KR C4 established; KR C2 unverified |
| split program | a `<name>Main` that calls the parts | cascade | a main program calls global subprograms with their own SRC file (SI 5.5 10.3.2; RP2 8.5 9.2.2); nesting depth 20 (RP2 8.5 9.2.1) | a main that calls the parts | unchanged. Established for both |
| program line limit | 1400 (`MAX_LINES_X_PROG`, line 113) | 2500 (line 108) | none stated in any of the documents | 1400 | the profile of the generation (the open posts' defaults). Not a KUKA limit |
| `&ACCESS`, `&REL`, `&PARAM` | `&ACCESS RVP`, `&REL`, `&PARAM`, `&COMMENT` | the same without `&COMMENT` | file properties shown above `DEF` in a text editor: `&ACCESS RV` or `R`, `&REL` version, `&COMMENT`, `&USER`, `&PARAM` (SI 5.5 7.1.2) | `&ACCESS RVP` only | unchanged. `&REL` and `&PARAM` are optional properties (established); `RVP` is not documented in SI 5.5: unverified for KR C2 |
| STARTPOS and default speed folds | `PDAT_ACT = {VEL 50,ACC 100,APO_DIST 10}`, `BAS (#VEL_PTP,50)` | `PDAT_ACT = PDEFAULT`, `BAS(#VEL_PTP,100)` | not described | not written | unchanged. Unverified for KR C2 |
| `$ADVANCE` | `= 5` | `= 5` | default 3, maximum 5 (SI 5.5 7.5.2) | not written | unchanged (the controller default applies). Established |
| `BAS(#INITMOV, 0)` INI fold | with more `BAS` calls | with more `BAS` calls | the INI line holds initializations and runs first (SI 5.5 7.3; RP1 8 5.3); its content is not shown | `BAS(#INITMOV, 0)` only | unchanged. Unverified for both |
| `$TOOL`, `$BASE` | `{FRAME: X ..}` | identical | `$TOOL = TOOL_DATA[1..16]`, `$BASE = BASE_DATA[1..32]` (SI 5.5 5.7.1, 5.7.3; RP2 8.5 11.4.1); aggregate tag optional (SI 5.5 10.4.4) | `{X ..}` | unchanged. Established |
| external axes in the base | `$BASE = EK (MACHINE_DEF[2].ROOT, ..)` | `$BASE=EK(EX_AX_DATA[1].ROOT, ..)` | a turntable needs machine data, root point calibration and a base calibrated on the table's flange, BASE_DATA[17..22] (SI 5.5 5.7.4); the KRL coupling is in KUKA's External axes documentation, not held | a PLACEHOLDER comment | unchanged. Unverified for both |
| external axis fields `E1 .. E6` | `,E%i %.5f` | identical | E6AXIS and E6POS carry E1..E6, angles or distances of axes 7 to 12 (SI 5.5 10.3.4; RP2 8.5 8.7) | `, E1 %.4f` on LIN, `PTP {E6AXIS: ..}` | unchanged. The syntax is established; the turntable set-up is not |
| `$LOAD` | not written | not written | `$LOAD = LOAD_DATA[1..16]` (RP2 8.5 11.3, 11.4.1); `$LOAD` exists in KSS 5.5 (SI 5.5 10.6.1); fields mass, centre of gravity X Y Z, principal axes A B C, inertia JX JY JZ (SI 5.5 5.8.3; RP1 8 4.5.1) | `$LOAD = {M, CM {X..C}, J {X, Y, Z}}` | unchanged. The variable and the fields are established; the component names M, CM, J are in neither document: unverified for both |
| joint speed | `$VEL.ORI1`, `$VEL.ORI2` | identical | PTP: `$VEL_AXIS[1..12]` per axis, unit not stated; CP: `$VEL.CP` m/s, `$VEL.ORI1` and `ORI2` deg/s (RP2 8.5 11.4.1); `$VEL_AXIS` is not in SI 5.5 | `$VEL_AXIS[n]` percent | unchanged. `$VEL_AXIS` established for KR C4 (percent not stated); unverified for KR C2 |
| `$VEL.CP` | m/s | identical | m/s (RP2 8.5 11.4.1) | m/s | unchanged. Established for KR C4 |
| number formats | `%.3f`, `%.5f` | identical | REAL is single precision, 1.1E-38 to 3.4E+38 (SI 5.5 10.3.4; RP2 8.5 8.2.3) | `%.3f`, `%.4f` | no difference |
| line length | no limit stated | no limit stated | none stated; long lines wrap in the editor (SI 5.5 7.4.3) | none | no difference |
| `.dat` file | `DECL E6AXIS`, `FDAT`, `PDAT`, `LDAT`, `%R 8.3.42` | `EXT` lines in `DEFDAT`, `APO_MODE #CPTP`, `%R 5.5.31` | an SRC and a DAT of the same name form a module (SI 5.5 10.3.1; RP1 8 6.2) | no `.dat`: targets inline | not implemented; use the `_DAT` plug-in post of the generation |
| `$OUT[n]=`, `WAIT FOR (cond)`, `WAIT SEC` | identical | identical | `WAIT FOR`, `WAIT SEC` (SI 5.5 10.7.10, 10.7.11); an `OUT` statement stops the advance run, so the move before it is not approximated (SI 5.5 7.5.2, 8.5); `TRIGGER WHEN PATH` switches on the path without that stop (SI 5.5 10.11.2) | same statements | no difference. TRIGGER is not written yet |

Other limits the documents state (none is a program size limit): spline block segments limited by memory, at least
1,000 as a rule (SI 5.5 9.3.2); up to 255 local subprograms per SRC file (RP2 8.5 9.2.1); 32 declared and 16 active
interrupts (SI 5.5 10.10.2, 10.10.3); `WAIT SEC` resolution 12 ms (SI 5.5 10.7.11); `PULSE` 0.1 to 3.0 s on at most 16
outputs (SI 5.5 10.8.3). No document states a limit on program or module size, number of lines, line length or
memory per program, so the profile line limits stay the open posts' defaults. The KR C2 hardware manual gives the
controller PC (main memory, a hard drive with two partitions, USB, Ethernet, a floppy drive as an option in the 2007
edition) and at most 8 axes per controller (BA KR C2 3.3, 4.1), and no program size.

Unverified for KR C2, as written into a KR C2 program header: the `$LOAD` component names; `$VEL_AXIS[n]` in percent;
the external axis set-up for the turntable (`$ACT_EX_AX`, `EX_AX_DATA`, `$BASE` coupling); a first `E6AXIS` move that
lists only the external axes lithocam drives; the STARTPOS and default speed folds; `$APO.CPTP` as a percentage; the
`EXT` declarations; `&ACCESS RVP`. Settled for KR C2 by SI 5.5 and so removed from that list: the main program calling
the parts (10.3.2), `$ADVANCE` (7.5.2), `&REL` and `&PARAM` (7.1.2) and the `E6AXIS` target syntax (10.3.4, 10.5.1).
For KR C4 the `$LOAD` component names, the turntable set-up, the INI fold content and the PTP-CP rule remain
unverified; the KR C4 header states only the generation. The test `tests/test_krl_generation.py` holds the open-post
table as data (`CONFORMANCE`), checks every row against the writer for both generations, checks the open-post rows
against the vendored posts, and has one test per KUKA-document rule (names, first motion, `C_PTP C_DIS`, `$ANOUT`,
header list). Nothing here was run on a KR C2 or KR C4 controller or on OfficeLite: load a program of each generation
there before production use.

`lithocam.export` (joint-path exporters) is a deprecated wrapper over `post.write` (D27).

## Plug-in posts

lithocam drives post files that implement the `RobotPost` class interface as plug-in posts (`lithocam.posts_compat`).
The decision record is the extensibility ADR (Decisions 3, 4 and 6): one neutral record stream, posts as plug-ins,
one conformance suite for all of them.

**Vendored set.** `python/src/lithocam/posts_compat/vendor/` holds the 65 posts of ROS-Industrial
[robodk_postprocessors](https://github.com/ros-industrial-attic/robodk_postprocessors), Apache-2.0, commit
d7e6c1c07758d67d2906cfd638049bdff88cca72, with their toolbox `robodk.py`, the licence text and a `NOTICE`. Six files
carry a "Modified by lithocam" line: five `setSpeedJoints` methods used undefined names (Motoman, CLOOS, Panasonic,
KUKA_KRC2_CamRob, KUKA_KRC2_CamRob_AvgSpeed) and one called the number `pi` (KUKA_IIWA). Nothing else changed.

**How lithocam drives a post.** `posts_compat.adapter.run_post` walks the records and calls the post:
`ProgStart`, `setFrame` (identity: targets are in the robot base, or in the controller base with the `base_frame`
option), `setTool` (TCP in mm), `setSpeed` (mm/s), `setSpeedJoints` (deg/s from the joint-speed fraction and
`joint_speed_max`), `setZoneData` (exact stops unless `blend_mm` or `zone_mm` is given, as lithocam's own writers),
`MoveJ` / `MoveL` (pose as a 4x4 matrix in mm, joints in degrees, E1 as a seventh joint), `setDO`, `waitDI`, `Pause`
(dwell in ms; an operator stop is a comment, the message and `Pause(-1)`), `RunMessage`, `RunCode`, `ProgFinish` and
`ProgSave` into a temporary folder. Process records (spindle, water, air, wire, tool change) go through the cell I/O
definition when the post belongs to the same controller family as the definition (`native`: urscript, krl or
rapid), else they post as comments, the same rule as the native writers. Every run loads the post afresh in a
sandbox: no dialogs, no network, no programs started (editor and compiler calls are recorded in
`PostResult.blocked`), files written only inside the run's folder as UTF-8 with LF line ends, a fixed clock for dates
in headers. The sandbox prevents accidents. It is not a security boundary: a plug-in post is user code. At exactly
180 degrees the rotation-vector conversion of `robodk.py` and the UR and AUBO posts divides by zero; the adapter
wraps those functions and uses `lithocam.post.rotvec` in that case only.

```python
from lithocam import post, posts_compat
r = posts_compat.post_program(records, "fanuc_r30ia")   # files, main, warnings, blocked, readback
text = post.write(records, "kuka_krc4")                  # main program text; post.write_files gives every file
posts_compat.by_maker()                                  # {"Fanuc": ["fanuc_r30ia", "fanuc_rj3"], ...}
posts_compat.info("motoman").to_dict()                   # source, licence, capabilities, validation level
```

Options: `base_frame`, `blend_mm` (mm in every family; `blend` is deprecated) or `zone_mm`, `joint_speed_max`,
`joint_accel`, `linear_accel`, `io`, `fk` (joints to TCP pose, for posts that need a pose on joint moves, such as
`toshiba`), `pulses_per_deg` (required by the posts that write joint targets in encoder pulses: `motoman`, `cloos`,
`panasonic`, `gsk`; lithocam never assumes a value), `post_kwargs`, `stamp`, `calibration` (URScript family).

**Validation levels.** "parsed": lithocam reads the post's output back (`posts_compat/parsers.py`) and the round
trip of the conformance fixture passes: every joint target, Cartesian pose (position and orientation), E1 value and
digital output or input wait, in order, within the number format of the dialect. Speeds and zones are not compared.
`post_program` runs the same check on every program it posts and reports it in `PostResult.readback`. "generated
only": no parser, or the round trip fails.

| Maker | parsed | generated only |
|---|---|---|
| ABB | abb_rapid_irc5, abb_rapid_irc5_simplified, abb_rapid_custom_prg, abb_rapid_s4c (RAPID) | abb_rapid_irc5_clad |
| Fanuc | fanuc_r30ia, fanuc_rj3 (LS) | - |
| KUKA | kuka_krc2, kuka_krc2_dat, kuka_krc2_dat_arc, kuka_krc4, kuka_krc4_config, kuka_krc4_dat (KRL, .src and .dat) | kuka_custom, kuka_cnc, kuka_iiwa, kuka_krc2_camrob, kuka_krc2_camrob_avgspeed |
| Staubli | staubli_val3 (VAL3 .pgx and .dtx) | staubli_s6, staubli_val3_inlinemove, staubli_val3_simplified, staubli_val3_xmove |
| Universal Robots | universal_robots, universal_robots_joints, universal_robots_robotiq, universal_robots_script (URScript) | universal_robots_3d_printing, universal_robots_sync, universal_robots_urp |
| Yaskawa | motoman (INFORM JBI, with pulses_per_deg) | - |
| Others | - | adept_vplus, adept_staubli_vplus_custom, allen_bradley_logix5000, aubo, cloos, comau_c5g, comau_c5g_joints, cpr, denso_pac, denso_rc8, dobot, epson_rc, gcode_a3200, gcode_bnr, gcode_ncp, gsk, hiwin_hrss, kairo, kawasaki, mars, mecademic, mitsubishi, mitsubishi_movemaster_ex, nachi_ax_fd, nachi_ax_fd_smooth, otc, panasonic, precise, rsi, siemens_840d_pkm, siemens_sinumerik, siemens_sinumerik_inch, toshiba, yamaha |

**Safety rule.** A "generated only" program must be checked on the controller's simulator (or the vendor's offline
programming software) before it runs on a robot. "parsed" means the targets and I/O read back equal; it does not
mean the program runs on the controller, so a parsed program also goes through the simulator first, like every
program lithocam writes until a hardware gate is passed. Each program starts with a comment that names the post and
its validation level. The studio lists the plug-in posts of the robot's own controller family under "Plug-in:" and
reports the read-back; `api.Session.post` refuses a generated-only post unless `allow_generated_only=True`.

**Findings from the conformance run.**
- `kuka_custom` writes LIN orientations with A and C swapped (an older KUKA convention in its `pose_2_str`): its
  Cartesian targets are wrong by up to 180 degrees. It stays generated only. The other KRL posts read back equal.
- The UR posts post `Pause(-1)` as `halt()`, which ends a URScript program. lithocam posts an operator stop on these
  posts as the blocking popup alone.
- `allen_bradley_logix5000`, `epson_rc`, `mars` and `precise` have no program stop: an operator stop becomes a
  message only, with a warning. The robot does not wait.
- `motoman`, `cloos`, `panasonic` and `gsk` default to 1 pulse per degree, which is wrong on any real robot (the
  first three also round the targets to whole pulses, here whole degrees); lithocam refuses to post with them
  without `pulses_per_deg`.
- The Fanuc posts write a turntable as group 2 (`GP2`) but leave `DEFAULT_GROUP = 1,*,...`: set the group mask on the
  controller. Configuration flags (Fanuc CONFIG, Yaskawa RCONF, Staubli shoulder/elbow/wrist) are the posts'
  defaults, because lithocam passes no configuration unless the `conf` option is given.
- `rsi` writes no joint-list file (`.control`): that needs a RoboDK station. `universal_robots_3d_printing` (digital
  output 5 with the moves) and `abb_rapid_irc5_clad` (laser cladding signals) add their own process outputs.

**Adding a post.** A file with a `RobotPost` class and the calls above works as a post:
1. Drop it into a folder named in the `LITHOCAM_POSTS` environment variable (several folders separated by `;` on
   Windows, `:` elsewhere). The dialect name is the file name in lower case.
2. Or ship it in a Python package with an entry point in the group `lithocam.posts` whose value names the module:
   `[project.entry-points."lithocam.posts"] my_ctrl = "my_package.my_ctrl"`. lithocam loads the file in the sandbox;
   it does not import it.
3. Optional metadata, read with `ast.literal_eval` and never executed:
   `LITHOCAM_POST_INFO = {"maker": "...", "controller": "...", "licence": "...", "native": "krl", "capabilities": {...}}`.
4. A new post is "generated only" until it has a parser in `posts_compat/parsers.py`, an entry in
   `registry.PARSERS` and a passing round trip in `tests/test_posts_compat.py`.

## Limits of this reading

- ISO 3592, 4343, 6983 and 14649 were read only through catalogue pages. No clause-level claims are made.
- No official KUKA or ABB manual page was reached. KRL and RAPID details rest on Beckhoff and FZI pages.
- The official FreeCAD wiki blocked the automated fetch. FreeCAD content comes from a mirror of the developer wiki.
- Paper content (Lee and She 1997; the 2023 *Machines* paper) is from abstracts and search snippets, not full text.
- No numbers on fault frequency were found; none are given.
