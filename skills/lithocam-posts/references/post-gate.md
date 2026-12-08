# The post gate (large models)

Source: docs/POSTPROCESSORS.md, "Post gate". The gate runs in `studio.program.gate_records` and
`studio.program.write_checked`. The studio's Post and `api.Session.post` share it.

## Which plan is posted

`Session.post` posts the first of these that applies:

1. `result=`;
2. the last simulation of the unchanged station and program;
3. a new simulation with `collisions=`, which is then a required argument.

The stale key (`program.station_key`) includes the collision flag. A replayed program or a stale result is never
posted.

## Refused before writing

| Refusal | Cause | The fix an agent makes |
|---|---|---|
| errors stand | `GEN_FAILED`, `STEP_NOT_READY`, link refusals | fix the step that `Result.issues` names |
| N samples unreachable or colliding | the plan | change the work frame, setup or tool |
| plan made without collision checks | `collisions=False` | simulate with `collisions=True` |
| wet-only tool, no water output | stone, plus an electroplated or sintered diamond tool | add the water output to the cell I/O, or use a dry tool |
| dialect of another controller | e.g. KRL on the UR10e | own dialect or `cl` |
| KUKA generation not stated | KRL post | ask the owner, then `set_generation` |
| unknown payload (KRL, RAPID) | tool or spindle mass `None` or 0 | ask the owner for the mass |
| placeholder centre of gravity | geometry not enough (`studio.cog`) | ask the owner for the cog or body masses |
| controller limits edited, no dry run | profile state `edited` | dry run on the controller simulator, recorded by the owner |
| no line limit and the program is long | profile without a limit | the owner gives `max_lines` |
| no cable allowance entered | `Station.cable_allowance` empty, or a turntable or a torsion rating missing | enter the measured limit or the dressing measurements with the cable's torsion rating (`Session.set_cable_allowance`) |
| no body clearance entered | a body class (shank, holder, spindle, arm) without a value in `Station.body_clearance` | ask the owner for the gaps, then `Session.set_body_clearance`; 0 mm is a value |
| turntable E1 data not entered | a table driven `e1` without `e1_limits_deg`, `e1_speed_deg_s` or `e1_max_step_deg` | ask the owner for the table's travel, speed and step |
| motion record outside a limit | a joint outside its limits or E1 outside its travel (e.g. a `movej` step with joints beyond a limit) | change the step or the setup; nothing is clamped |
| an input file changed since the plan | the part, ruled faces, tool library, cell I/O, end effector or robot model file changed | simulate again |
| paged plug-in program | the plug-in post split the program into pages (e.g. KUKA_KRC4 over 1400 lines) | use the robot's own dialect |

The first three are planned for simulation (placeholders, 0 mm). A post with `cable_sim_only=True` (the studio's "Post
SIMULATION ONLY") is written with a SIMULATION ONLY banner and `_SIMONLY` in the name; `PostRefused.sim_only` marks
such a refusal.
| `CABLE_ALLOWANCE` | posted samples beyond the wrist rule, a measured axis 4, axis 6 or sum limit, or the table limit | change the setup or the table angles; a disc saw step is not planned inside the wrist window (known gap, docs/STATUE_MILLING.md) |
| generated-only plug-in post | no read-back parser | use a parsed post |
| tap without spindle reverse | cell I/O | define `spindle.reverse` |
| freed piece over its mass limit | wire step `piece_mass_limit_kg` | slice the piece as the message says |
| read-back FAIL | a defect | stop and report it |

Every acknowledgement flag (`allow_*`) is the owner's decision. It is written into the program header. An agent
does not set one.

## Written into the program

The header holds:

- the station key (the plan key, in full);
- the lithocam version;
- the inputs digest (sha256 of the input files the plan read, `program.inputs_digest`);
- the collision path;
- any `allow_*` acknowledgements;
- "coolant: plain water" for wet tools;
- the KUKA controller generation;
- the controller-limits state;
- PLACEHOLDER lines for unknown loads.

Plug-in posts add their name and validation level.

## Read-back tolerances

- Joint targets and E1 must equal the plan.
- Cartesian targets (URScript `movep`, KRL `LIN`, RAPID `MoveL`) must equal the planned pose within the post
  rounding: 0.002 mm and 0.001 deg.
- They must also sit where forward kinematics of the planned joints puts the TCP in force: 0.01 mm and 0.01 deg.
  Rotations are compared as matrices.

`s.last_post.readback` lists the lines, for example `joint targets: PASS (1047 motions)`.

## Units and approximation (ruling D9)

- `blend_mm` is millimetres in every dialect. It becomes the UR blend radius, KUKA `$APO.CDIS` with `C_DIS`, or
  the ABB zone.
- KUKA `$APO.CPTP` is a percentage. It is written only from `cptp_pct` with `cptp_source`.

## Payload (ruling D10)

- KRL: `$LOAD = {M, CM, J}`.
- RAPID: the tooldata load.
- URScript: `set_payload` when the mass is known.

The centre of gravity comes from `studio.cog`, by the cases "per-body masses", "volume share", "stated" or
"placeholder". lithocam invents no mass.
