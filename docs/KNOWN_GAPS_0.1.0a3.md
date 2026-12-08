# Known gaps in lithocam 0.1.0a3

0.1.0a3 is a simulation and dry-run alpha. It is not verified on hardware.
Check every program in the robot maker's simulator. Dry-run with the spindle off before any cut.

This list holds every S1 and S2 finding from the project's audits that is not fixed in 0.1.0a3.
S1: a wrong or unsafe program can post without a warning. S2: a required refusal can be bypassed.
Each entry says what can go wrong, what you must do, and the plan for 0.1.0a4 (a4).
Details are withheld on purpose. Report new gaps under SECURITY.md.

These checks were audited and fixed before release, so they are not listed: cell certificates and scene refusals,
the UR read-back bypasses, and the two-axis positioner checks that section 4 does not name.

## 1. Independent checker (experimental, off by default)

Turn it on with LITHOCAM_VERIFY=1. Do not treat a pass as proof of safety.

- S1. The checker can pass a program that has real hazards: the robot arm hitting itself, the robot base, or a fixture.
  Do: ignore its verdict; use the maker's simulator. a4: check arm self-collision and base contacts.
- S1. When it cannot build a part, fixture, spindle or tool body, it notes the fact and still passes.
  Do: confirm every body is loaded in your simulator. a4: refuse instead of passing.
- S1. It models a single turntable axis only. Two-axis tilt, rails and the second external axis are not checked.
  Do: do not rely on it for positioner or rail cells. a4: refuse unsupported axes.
- S1. Some rule violations pass: an invalid enclosure, an unset cable allowance, a coasting spindle, an unset unwind pose.
  Do: enter these values on the Cell setup page and check in the simulator. a4: refuse on each.
- S1. It can pass an empty program or a program with non-finite numbers in table, dwell or axis values.
  Do: read the program header and the move count. a4: refuse empty and non-finite input.
- S1. Its text read-back can miss tampered or injected motion, tool and I/O lines in URScript, KRL and RAPID,
  and it skips unsupported dialects.
  Do: read posted files before loading them. a4: strict full-line parsing and refusal on unknown dialects.
- S2. It does not follow wrist or elbow swing along a straight move.
  Do: watch the wrist and elbow on long straight moves in the simulator. a4: add a bound.
- S2. It reuses some planner code (spindle and obstacle building, cell limits), so a planner error can hide in both.
  Do: do not count a checker pass as a second check. a4: independent builders.
- S2. Most of its own tests do not catch a broken check. Do: do not rely on its verdict.
  a4: add tests that fail on each planted fault.

## 2. Post writers and read-back (KRL, RAPID, G-code, plug-ins)

- S1. KRL: a per-move speed override can stay in force for later moves. A later move then runs faster than planned
  (up to 5x joint, 6x linear in the audit).
  Do: compare speeds in the maker's simulator; dry-run at low override. a4: reset speed after each override.
- S1. KRL and RAPID: the E2 external axis value can be dropped or altered in the file with the read-back still passing.
  Do: if you use E2, check its value in the simulator. a4: read back E2 against the plan.
- S1. KRL and RAPID: the read-back does not compare the TCP, and a commented-out line can be read as code.
  A wrong tool offset can post. Do: check the tool data in the file and in the simulator.
  a4: read code only and compare the TCP.
- S2. RAPID: joint moves ignore the planned joint speed and use a fixed speed value. A warning is raised but it is not
  written into the .mod file. Do: set and check speeddata yourself. a4: derive a safe speeddata or refuse.
- S2. RAPID: a later duplicate speed, zone or tool data declaration can shadow an earlier one in read-back.
  Do: look for duplicate speeddata, zonedata and tooldata names in the .mod file. a4: refuse duplicates.
- S2. URScript: tool-length block numbers and a few built-in calls (tool contact and conveyor calls) are not checked.
  Do: read the file for calls you did not plan. a4: check or ban them.
- S2. The planned values and the written values share some helper code (blend radius and payload rounding),
  so a fault there reaches both sides. Do: check blend and payload in the simulator. a4: independent plan rules.
- S2. KRL: a tool record after the first move can lose the PLACEHOLDER warning on the wrapper and later pages.
  G-code: with a machine header containing a move, the alpha banners can be missing from files.
  Do: look for the banner at the top of every file. a4: banners on every file.
- S2. Multi-file plug-in posts (Staubli VAL3) can leave entry wrapper files without banners. They post SIMULATION ONLY.
  Do: look for the banner at the top of every file. a4: banner every executable file.
- S2. Plug-in parser gaps remain: interleaved I/O, a dropped circular move, PTP_REL, two VAL3 start files,
  and code-check gaps. Plug-ins post SIMULATION ONLY and are never machine-verified.
  Do: never load a plug-in post on a machine. a4: close each parser gap.
- S2. The Python printing helper (save_run) writes URScript without the pre-post gate. It can write a program that
  Studio would refuse, with no SIMULATION ONLY banner. Do: use Studio or Session posts only.
  a4: route it through the gate.

## 3. Cached plans and reuse

- S2. Editing the part or tool library after a session is loaded can post the old toolpath under the new file's hash.
  Do: reload the session after any file edit and re-plan. a4: reload or refuse on mismatch.
- S2. Some caches key on file size and time, or omit scale and touches-part. A same-size edit can serve a stale
  collision hull. Do: re-plan after any file change. a4: key on content.
- S2. Some saved-result and setup-reuse checks can accept an old roughing record. The cases: no part hash on an
  in-memory part, part modifier files not hashed, two different missing files treated as equal.
  Do: re-run roughing after any part or modifier change. a4: refuse these cases and freeze the model data.
- S2. A station file can drop nested file references from the station key. This happens when it links to a looping
  set of files, or to a JSON file with a byte order mark. Do: avoid link loops. a4: canonical paths and fail closed.
- S2. Studio Post can write a file from a state the state table refuses. Two cases: (1) while a Post confirmation or
  save dialog is open, a background event (a part replaced, an undo, a close) is not checked again before the file is
  written; (2) after Undo restores a deleted program, Post skips the state check when the station key still matches.
  The program is still checked by the post gate before the dialog, so it is a program that passed the checks, but it can
  be a stale one. Do: do not edit, undo or close anything while a Post dialog is open, and generate again after an Undo
  before you post. a4: re-check the state and the gate right before the write, and remove the duplicate posted flag.

## 4. Two-axis positioners (tilt and turn)

Fixes are in progress; until this list says otherwise, treat two-axis positioner programs as simulation files only.
A job that tilts the part between setups can be refused: when the first rough needs a 180 degree wrist unwind, the
return to HOME is refused as an arm-configuration change. The refusal is correct. a4: the planner picks the home's
wrist branch for the cuts (tracked by a strict expected-failure test).

- S3. In a tilted setup job, the turn of the table between setups is refused: its moves carry no link speed. Split
  the job into one program per setup. a4: these moves go through the link-speed check.
- S3. On a DKP750-type positioner, a move from HOME into a tilted setup can turn axis 1 more than the link limit with
  the spindle running, and is refused. Stop the spindle before that setup, or split the job. a4: the planner stops the
  spindle and waits for run-down on such moves.
- S1. A job split into parts can contain a tilt (E1) change between parts that the link check does not see.
  A link can also be checked at one tilt and posted at another. Do: check every part change in the maker's
  simulator with the real positioner model. a4: carry and check both axes on every link.
- S1. A circular move at the start of a later part can slip past the refusal. Do: avoid circular moves at part
  starts. a4: refuse them always.
- S2. The link between parts uses the robot's own tool point, not the mounted cutter, so the floor and table guard
  can miss the cutter. Do: dry-run part changes slowly. a4: use the mounted cutter.
- S2. Some angle inputs (true/false values, a missing backend) are not validated on every path.
  Do: enter positioner angles as numbers and check them in the simulator. a4: validate all.

## 5. Other known issues (S3 and S4, not blocking)

These fail safe or concern tests and wording. They are listed in the 0.1.0a4 list.

- Plug-ins aubo, cpr (linear moves) and universal_robots_sync are refused. They write malformed XML.
- Plans can differ between computers. In one GitHub CI run, one roughing setup (tilt 60 degrees, with a plane distance) planned slightly different cutting moves on one runner than on others; the removed stock was identical. CPU maths decides some tie breaks. Compare posted programs from two computers before you rely on bit-for-bit equality.
- The green "Ready" in the Studio status bar means "the result is current". It does not mean Post will go through.
  Read the Post reason beside the Post button and the Problems tab. a4: a clearer word.
- At 1366x768 some Studio panels are tight: the second toolbar overflows, and the Problems and Cell setup panels show
  few lines until you enlarge the window or the dock. Use a window at least 1500 px wide if you can. a4: layout.
- IRB 6700 statue roughing: a setup with the tool horizontal after a top-down setup needs the other wrist
  configuration. A program runs in one arm configuration, so the job is refused; split it into two programs, one home
  per configuration.
- 5-axis statue finishing with a table turning per move, without a collision backend: the solver can enter a step in
  the opposite wrist configuration from HOME. lithocam refuses the program; nothing is posted. Split the job, or use a
  collision backend. a4: the first move is pinned to HOME's arm configuration inside the wrist window.
- Indexed 5-axis statue finishing on undercut bands without a collision backend: the arm changes wrist configuration,
  winds the wrist past 180 degrees, and a rapid would tilt the tool above horizontal. lithocam refuses the program;
  nothing is posted. a4: keep one arm configuration through the indexed bands.
- The KR120 disc-saw example is not in the 0.1.0a3 Examples menu. Its profile cut turns the wrist past the example
  wrist window. a4: the saw planner unwinds between profile edges, or you enter measured cable data.
- Mesh slicing on the KR120 without a collision backend: one move between passes would go 18 mm below the stock
  bottom. lithocam refuses the program; nothing is posted. a4: that move is planned by the link planner.
- UR20 and UR30: the built-in collision shapes are simple and larger than the real arm (9 mm or more). Some folded
  wrist poses count as contacts, so a few valid moves are refused. Fetch UR's meshes for the 3D view (see
  docs/ROBOT_DATA.md).
  Joint ranges follow the upstream model; check them on your controller.
- ABB RAPID: plunge steps shorter than about 0.1 mm (28 to 58 µm in the dome example) are skipped by the controller
  with a "Short movements" warning. The tool ends within a few µm of the step. a4: merge or refuse very short steps,
  as the UR writer already does.
- Wood choices exist; data is partial; verify feeds with your tool maker. Stone is the tested pipeline. Foam is not
  supported yet (0.1.0a4).
- Some checks crash on huge numbers instead of refusing. No program is posted.
- Studio checklist row 8 can say Ready on a plan without a collision check. Post still asks or refuses.
- Several tests do not yet fail when their check is removed.

## What this means for you

- Treat every post as a simulation file. Look for the alpha banner at the top of each file. Treat a file without it as unchecked.
- Run the maker's simulator, then a dry run with the spindle off, before any cut.
- Do not rely on the independent checker. It is experimental.
- Report a gap that is worse than described here under SECURITY.md.
