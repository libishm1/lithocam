# Refusals, causes and fixes (large models)

Messages captured from this branch on 2026-11-21 with the headless API. They are abbreviated to their first line.
`lc_check.fix_for` maps each one to the fix shown. `refusals_demo.py` triggers the first seven on every checker
run, so this table cannot silently go stale for those.

## Input errors (ApiError at the call)

| Message (first line) | Cause | Fix |
|---|---|---|
| `unknown robot 'ur5'. Valid robots: ur10e, kr120, ...` | wrong key | a listed key |
| `unknown step 'rastr'. Valid steps: ...` | typo | a listed id (`python -m lithocam.studio.api steps`) |
| `step 'raster' has no parameter 'stepovr'. Parameters: stepover (float, mm), ...` | typo | a listed parameter |
| `joints [...] are outside the limits [...] .. [...] deg` | joint target | values inside the printed limits |
| `pose of target 'x' is out of reach` | Cartesian target | a reachable pose, or joints |
| `program 'Program1' has machining steps; load a part first (load_part)` | no part | `load_part` |
| `part file not found` / `part file must be .stl or a height-field .npz` | path or format | a valid file |
| `no tool 'ZZ9' in the library. Use Session.tools() to list them` | tool id | a listed id |
| `collisions=True needs tesseract-robotics` | environment | the owner installs it |

## Post gate (ApiError from `Session.post`, wrapping `PostRefused`)

| Message (first line) | Cause | Fix |
|---|---|---|
| `collisions is a required choice: post(..., collisions=True) plans with Tesseract; ...` | nothing cached and no choice given | simulate with collisions first |
| `not posted: the plan was made without collision checks. ...` | `collisions=False` plan | simulate with `collisions=True` |
| `not posted: N samples are unreachable or colliding (see the messages)` | reach or contact | work frame, setup or tool; read `Result.messages` |
| `not posted, fix first:` followed by the errors | errors stand | fix each step named |
| `not posted: <plan> is replayed only (a posted program or a stale result)` | replay or stale result | simulate again |
| `the UR10e runs 'urscript' programs; 'krl' is for another controller.` | dialect | own dialect or `cl` |
| `unknown dialect 'x'. Valid: ...` | name | a listed dialect |
| `not posted: the KUKA controller generation is not stated for robot kr120. ...` | KRL without a generation | ask, then `set_generation` |
| `plug-in post 'x' is generated only (no read-back parser): ...` | no parser | a parsed post |
| `not posted: tool(s) ... run wet only (electroplated or sintered diamond) and ...` | wet tool, no water output | water output in the cell I/O, or a dry tool |
| unknown payload / PLACEHOLDER centre of gravity (KRL, RAPID) | mass or cog unknown | the owner gives them |
| controller limits `edited`, dry run not recorded | profile edited | dry run, recorded by the owner |
| `not posted: the program has N lines in one file and this robot's controller profile has no line limit` | no limit | the owner gives `max_lines` |
| `not posted: the posted joint targets do not read back equal to the plan` | defect | stop and report |
| `not posted: N Cartesian target(s) differ from the planned poses` / `... are not where the planned joints put the TCP` | defect, or a wrong tool or frame record | stop and report |
| tap without `spindle.reverse` | cell I/O | define it, or drop the tap |
| freed piece heavier than `piece_mass_limit_kg` | wire step | slice the piece as the message says |

## Plan problems that are not refusals

| Symptom | Cause | Fix |
|---|---|---|
| WARNING "no flute length and no stickout: the cutter is not collision geometry" | built-in survey tools lack these fields | a tool library with `flute_length` and `stickout` (e.g. `examples/data/temple_relief_tools.csv`) |
| WARNING "table modelled as the stock footprint" | no work table stated | `s.station.table` |
| WARNING "no cell I/O definition loaded" | `cell_io` empty | `cell_io="default"` (placeholders) or the cell's file |
| a large `max_joint_step_deg` | wrist flip near a singularity | a saw head or `approach_deg` on disc steps; a different setup |
| step reports "planned" | step not built | use a `done` step |
| a shipped example station is NOT OK | the station on this head, e.g. `examples/studio/wire_turntable_ur10e.lcs.json` (5 errors on 2026-11-21) | report it; do not post it |

## Stop conditions

- Two FIX lines in a row for the same cause.
- Any read-back failure.
- Any request to switch a gate off, raise a limit or assume a mass.
- Any request to run on hardware.

Ask the owner in each case.
