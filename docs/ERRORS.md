| `STATION_KEY_MISMATCH` | `station_set`, `station_reopen` | The call's `expected_station_key` is not the open station's key: the station changed since the caller read it. Nothing was written (fail closed). | `station_summary` for the current key, check what changed, repeat the call. |
| `BAD_CHANGES` | `station_set` | `changes` is empty or not an object. | Pass an object with fields from the settable list. |
| `BAD_FIELD` | `station_set` | A field is not settable by `station_set` (typed fields only: `work_frame`, `material`, `stock_mm`, `turntable`, `cable_allowance`, `body_clearance`, `close_rounds`, `machine_until`). | Use a listed field; edit anything else in the studio. |
| `BAD_VALUE` | `station_set` | A value has the wrong type or shape (every value is explicit; nothing is defaulted). The Session API's own refusals read `API_REFUSED`. | Correct the value from the message. |
| `NO_VERSION` | `station_reopen` | No numbered station file with that number; the message lists the numbers. | `station_versions`. |
| `VERSION_EXISTS` | `station_set` | No free `station_vNNN.lcs.json` number could be created (another writer is using the workspace). Nothing is overwritten. | Retry; stop the other writer. |
| `SHA_NOT_PREVIEWED` | `post_write` | No `post_preview` of this program, dialect, collisions choice and plan returned that sha256 in this server start. | `post_preview`, read it, then `post_write` with its `sha256` and `plan_key`. |
| `SHA_MISMATCH` | `post_write` | The program text made now is not the previewed text (sha256 differs). Nothing was written. | Preview again and review the new text. |
| `STALE_PLAN_KEY` | `post_write` | `plan_key` is not the key of the current plan of this program: the station or the plan changed, or no plan was made for this `collisions` choice. | Plan in prove mode, preview, post again. |
| `POST_WRITE_FAILED` | `post_write` | The files could not be written under `posted/`. | Read the message (disk, permissions); nothing partial is reported as posted. |
| `DIAGNOSTICS_UNAVAILABLE` | `plan_run`, `plan_start` | The plan finished but its diagnostic records could not be read; `diagnostic_counts` carries this name. The plan result itself stands. | Run `diagnostics_explain`; report it with the `request_id`. |
# Errors and refusal codes

Every typed refusal, cause and flag the planner has today, with the stable diagnostic code that
`python -m lithocam.diagnostics` writes for it (`lithocam.diagnostics.codes`). Records follow
[diagnostics.schema.json](diagnostics.schema.json). `python/tests/test_diagnostics_catalogue.py` fails when a name
exists in the code and is missing here.

Every record carries `code`, `severity`, `step`, `setup`, `sample`, `pair`, `depth_mm`, `clearance_mm`, `gap_mm`,
`tried`, `message` and `versions` (null when not known). `step` and `setup` are 1-based, as the messages print them.

Debugging, in short: `python -m lithocam.diagnostics explain <result.lcr.npz | diag.jsonl | bundle.zip>` gives the
counts per code and the worst cases. `python -m lithocam.diagnostics bundle <run_dir> -o bundle.zip` packs one
failure for an agent without this machine's files. `skills/lithocam-check/scripts/lc_check.py fix "MESSAGE"`
names the fix of an error message.

## 1. Link refusals (`LINK_*`)

Source: `linkplan.LinkStatus` and the `FAIL_*` strings (`linkplan.LinkResult.failure`, `.status`, `.typed()`).
Producer: `linkplan.plan_link` and `linkplan.solve`; the studio's link planner (`studio.program`, `_Links.refuse`)
puts each refused link in `Expansion.stats["link_refusals"]`, in the result file header (`link_refusals`, files of
2026-12-02 and later) and in the roughing record (`rough_record.link_refusals`). The diagnostics read these typed
rows first; for an older result file they type a refusal from its error text (failure, step, setup; no pair or
depth).
A refused link is an error: nothing of the link is posted.

Fields: `failure` (the FAIL string), `what` (the move, e.g. `step 3: transition to ...`), `step`, `setup` (parsed from
`what`), `pair` (a, b of the end in collision), `depth_mm` (inside the clearance), `gap_mm` (under 0 =
penetration), `clearance_mm`, `contact_source` (the backend layer that named the pair, section 7), `tried` (the
other end postures tried: `end`, `label`, `ok`, `why`).

| Code | LinkStatus | FAIL string | Meaning | Next step |
|---|---|---|---|---|
| `LINK_INVALID_START` | `INVALID_START` | `start invalid` | The start configuration is in collision, outside the joint or table limits, or puts the TCP under the stock bottom. | Read `pair` and `depth_mm`; read `tried` for the postures already tried; a stone pair is a clearance or posture question (spin, other IK branch, table nudge). |
| `LINK_INVALID_GOAL` | `INVALID_GOAL` | `goal invalid` | The goal configuration is not valid, or the goal pose is out of reach. | As for the start, at the goal end. |
| `LINK_TIMEOUT` | `TIMEOUT` | `timeout` | The search stopped at its time budget. | Read the tier-3 `stop` counts (`Expansion.stats["tier3"]`, section 8); a `deadline` stop with few extends is a budget question. |
| `LINK_ITERS_LIMIT` | `ITERS_LIMIT` | `iteration limit` | The search stopped at its extend or node limit. | Tier-3 `stop` is `extends` or `nodes`; raise the budget once, then look for a narrow passage. |
| `LINK_CANCELED` | `CANCELED` | `canceled` | Reserved for the cancel token (phase 2); no tier produces it yet. | None. |
| `LINK_OTHER` | `OTHER` | `other` | Every tier failed for another reason (contact on the motion, limits, verification). | Read `message` (the reason text) and the clearance tier fallbacks (`Expansion.stats["clearance"]["fallback"]`). |

`EXACT_SOLUTION` (`exact solution`) is the success status; it writes no record.

## 2. First causes of left-out cut samples (`CAUSE_*`)

Source: `studio.causes.CAUSES`, asked in this order; the first that holds is the sample's cause. Producer:
`studio.causes.first_causes` and `ledger`; the expansion's `left_out_causes` ({total, causes}) and, per roughing
setup, `rough_record.cuts[setup].left` ([x, y, z, cause] per sample). Fields: `count`, `setup`, `sample` (index of
the first sample in the setup's left list), `xyz_mm` (that sample, part frame). Severity warning (the step posts
without these cuts), except `CAUSE_ROUGH_RECORD` (error: the step is not posted).

The unreachable roughing samples carry the same codes (2026-12-02): the cut samples the O71 check
(`studio.statue_ops.rough_end_check`, `cut_rows`) marks not reached against the stone after the setup are kept, per
setup, in `rough_record.unreachable_causes` (`studio.causes.unreachable_ledger`: {total, causes, not_classified,
setups: {causes, gap_mm [min, median, max], clearance_mm, bodies, rows [x, y, z, cause, body, gap, clearance]}}).
One record per setup and cause (source `rough_record.unreachable_causes`) with `count`, `gap_mm` (the least gap),
`clearance_mm` and the gap spread and bodies in the message. `not_classified` counts the unreachable samples with no
O71 cause (IK, cell, joint step); the `ROUGH_UNREACHABLE` message carries the split. A result file written before
has no such key and gives no such records.

| Code | Cause | Meaning | Next step |
|---|---|---|---|
| `CAUSE_ROUGH_RECORD` | `rough_record` | The roughing record refuses the step (its roughing left cuts out or was not planned here). | Plan the roughing program until its `ROUGH_*` counts are 0; see `CELL_ROUGH_*`. |
| `CAUSE_TABLE_ALLOWANCE` | `table_allowance` | The sample's table angle is outside the table's cable allowance. | Cable data of the turntable; another table window. |
| `CAUSE_TOOL_BODY_STONE_SHANK` | `tool_body_stone_shank` | The shank is within its clearance of the stone present; only the tool pose decides. | A longer tool or another tool axis; no posture helps. |
| `CAUSE_TOOL_BODY_STONE_HOLDER` | `tool_body_stone_holder` | As above, the holder. | As above. |
| `CAUSE_TOOL_BODY_STONE_SPINDLE` | `tool_body_stone_spindle` | As above, the spindle. | As above. |
| `CAUSE_JOINT_LIMIT` | `joint_limit` | No joint solution inside the robot's limits (reach included) over the spin candidates. | Table angle, setup or robot placement. |
| `CAUSE_AXIS5_CAP` | `axis5_cap` | Solutions exist, none inside the wrist turn limit; all refused by the axis 5 term. | Cable allowance (axis 5 window or cap); a cable cause. |
| `CAUSE_WRIST_TWIST` | `wrist_twist` | At least one passes axis 5; the turn of axis 4, axis 6 or their sum is over the allowance. | Cable allowance at that bend; spin candidates. |
| `CAUSE_ARM_STONE` | `arm_stone` | Every solution inside the limit puts a robot link within its clearance of the stone present. | Other IK branch, table nudge, retreat; the arm capsule cover. |
| `CAUSE_CELL_CONTACT` | `cell_contact` | Some clear the stone; every one of those is in contact in the cell (table, part, fixture, self). | Read the cell pair with `contact_detail`; fixture or table placement. |
| `CAUSE_LINK` | `link` | A node with no contact exists; the cut was not reached along the path (joint step over the limit, no entry solved, the ladder's path). | Read the step's `LINK_*` records. |
| `CAUSE_STONE_ENGAGEMENT` | `stone_engagement` | A finishing cut sample was refused: stone that may lie more than the tool's engagement limit above the finished part meets the cutting part, counted along the full flute length (`StockModel.excess_meets`, rule O69). A tool with no limit in the job data has every cut sample refused. | Set `Station.stone_engagement_mm` for the tool (allowance plus tolerance, mm; no default), or rough or rest-rough that stone first. |
| `CAUSE_TRIMMED_NEAR_MISS` | `trimmed_near_miss` | A roughing step end could not clear its link by spin, posture or tilt (up to `end_tilt_max_deg`), so the fewest end samples were dropped and not posted; the record's `trimmed` row gives samples, cut samples and `stone_left_mm3` (voxel estimate). | Read the step message (body, gap against clearance, tilt tried); the left stone goes to rest machining; a larger `end_tilt_max_deg` only with cell evidence. |
| `CAUSE_BEYOND_TOOL_REACH` | `beyond_tool_reach` | A roughing cut sample whose shank, holder or spindle would be under its body clearance from the stone after the setup (the O71 body check, run on the generated moves before the ladder, to a fixed point with the stone kept): not planned, its stone kept by the stone model (no credit). Not counted in `unreachable` or `left_out`; the record's `beyond_tool_reach` gives per setup samples, limiting bodies, least margin, depth reached and wanted, `stone_left_mm3` (voxel estimate). | Rest machining, another setup or a longer tool for that stone (stage 2); the step message names the limiting body and depth. |
| `CAUSE_JOINT_JUMP` | `joint_jump` | A roughing cut sample the planner reached, but by a joint step over `ROUGH_CUT_JUMP_DEG` (10 deg) from the sample before: the roughing record does not post it (`statue_ops.rough_posted`). Written as a `left` row of the record (beyond the rows the planner left out) so the closure's floor file names the cause. | Read the step's joint path at that sample (another IK branch, spin or table angle); the stone stays for another setup or rest machining. |
| `CAUSE_REST_DESCENT_IN_STONE` | `rest_descent_in_stone` | A rest roughing run (`statue_rest_rough`) whose first sample the long tool reaches only by a rapid down its axis that the cutting part (the flute, from the tip up) would make through stone of the stone before the setup, at every height under the safe plane (`statue_ops.rest_moves`): the run is not in the moves. A run whose entry has stone only below some height starts its plunge at the first clear height instead (reported as `descent_raised_runs`). Written as a `left` row of the record's `rest_cuts`, so the rest closure floors it under this cause. | Look at the stone over the run (the stone before the setup is read, not what earlier runs cut); another rest setup axis, or the stone away first. |

## 3. Cell flags and post gate refusals (`CELL_*`)

Source: `studio.cell_limits.WARNINGS` (the texts of `Expansion.cell_warnings` and errors). The cable post gate is
`studio.cell_limits.post_refusal` (`Session.post` refuses while a cable flag stands); the roughing gate is
`studio.stock_guard.rough_refusal` (flags `rough_left_out`, `rough_not_checked`, `rough_unchecked_allowed`). Fields:
`step` when the text names one, `message` (the filled template).

| Code | Flag | Severity | Meaning | Next step |
|---|---|---|---|---|
| `CELL_CABLE_NOT_ENTERED` | `cable_not_entered` | error | No wrist cable allowance; planned with the simulation placeholder; posting refused. | Enter a measured limit or the dressing measurements (`Session.set_cable_allowance`, docs/STATUE_MILLING.md). |
| `CELL_TABLE_TURN_NOT_CHECKED` | `table_turn_not_checked` | error | No turntable cable allowance; posting refused. | Enter the table limit or state that it carries no cable. |
| `CELL_TORSION_NOT_ENTERED` | `torsion_not_entered` | error | No torsion rating for the dressing's cable; posting refused. | Enter `cable_allowance.geometry.torsion_deg_per_m` from the data sheet. |
| `CELL_AXIS5_NOT_COUNTED` | `axis5_not_counted` | warning | A flat limit ignores the axis 5 bend. | Check the dressing at the largest axis 5 bend. |
| `CELL_NO_BODY_CLEARANCE` | `no_body_clearance` | warning | No clearance set for the named body classes: contact only. | Set the clearance per body class in the cell data. |
| `CELL_STOCK_NOT_MODELLED` | `stock_not_modelled` | warning | The stone present before the step is not modelled; bodies are checked against the finished part only. | Plan the roughing in this session or load its result. |
| `CELL_ARM_NOT_COVERED` | `arm_not_covered` | warning | The robot links have no capsule cover; checked against the finished part only. | Add the robot's capsule cover. |
| `CELL_ROUGH_NOT_CHECKED` | `rough_not_checked` | error | No record of the roughing as planned; the finishing step is not posted. | Plan the roughing program or load its result file. |
| `CELL_ROUGH_UNCHECKED_ALLOWED` | `rough_unchecked_allowed` | warning | Posted against the roughing as generated (`rough_unchecked_ok`). | Plan the roughing to remove the flag. |
| `CELL_ROUGH_LEFT_OUT` | `rough_left_out` | error | The roughing left samples or moves out, or had errors; the step is not posted. | Read the `ROUGH_*` and `CAUSE_*` records of the roughing setups. |
| `CELL_GAPS_NOT_MEASURED` | `gaps_not_measured` | warning | The body gaps are not measured (the text says why). | Collision backend and stone model present. |
| `CELL_NO_POSITIONER_CLEARANCE` | `no_positioner_clearance` | warning | No positioner clearance (`body_clearance.positioner`): the robot, its tool and the wire bow keep 0 mm from the positioner (contact only). | Enter the gap to keep, in mm. |
| `CELL_CABLE_STARTER` | `cable_starter` | warning | The cable allowance in use is a starter value the user accepted, not measured (STARTER VALUES in the header). | Measure the dressing's limit on the cell and enter it. |
| `CELL_NO_WIRE_CLEARANCE` | `no_wire_clearance` | warning | No wire clearance (`body_clearance.wire`): the wire and the bow keep only a gap above 0 mm from the stock box. | Enter the wire-and-bow to stock clearance in mm. |
| `CELL_WIRE_DIAMETER_NOT_SET` | `wire_diameter_not_set` | error | The wire tool of the step states no diameter: the wire step is refused (no default wire size). | Enter the wire diameter in mm in the tool library. |
| `CELL_WIRE_GUARD_OFF` | `wire_guard_off` | warning | Collision checks are off, so the wire-and-bow to stock guard is off on every move. | Plan with collision checks on. |

## 4. Typed issues (codes as they are)

Source: `studio.program.Issue` (`Expansion.typed_issues`, result header `issues`), statue and leftover checks, the
stock fit. Fields: `step`, `value` (the measured number), `limit` (the bound it broke), `message`.

| Code | Producer | Meaning | Next step |
|---|---|---|---|
| `GEN_FAILED` | `studio.program` (a generator raised) | The path of the step could not be made. | Rerun the step alone; the message holds the exception. |
| `STEP_NOT_READY` | `studio.program` | The step cannot run (unknown kind, missing target or tool, no pose, no roughing state). | Fix the named input. |
| `RATE_SKIPPED` | `studio.program._rate_check` | The joint-rate check was skipped (warning). | Robot velocity limits (URDF). |
| `BODY_CLEARANCE` | `studio.stock_guard.measure` | A posted sample is under the clearance in use from the stone. | Read the result's `gap_stock_mm` per sample. |
| `CABLE_ALLOWANCE` | `studio.program` with `studio.cell_limits` | Posted samples turn the wrist or table beyond the cable allowance; `value` is the count. | Cable data; the `CAUSE_AXIS5_CAP` / `CAUSE_WRIST_TWIST` records. |
| `CHORD_GOUGE` | `studio.statue_ops.posted_chord_check` | A posted statue move cuts into the part. | Read `value` against `limit`; sample density. |
| `CUT_GOUGE` | `studio.statue_ops` (V-tool trace) | Posted V-tool samples enter the part beyond the tolerance. | Lift the trace (`gouge_lift`). |
| `LEFTOVER_GOUGE` | `lithocam.leftovermap` | The leftover map reads a gouge beyond the stage tolerance. | Stock cell and the gouging step. |
| `LEFTOVER_CELL_COARSE` | `lithocam.leftovermap` | The stock cell is coarser than the tolerance: the map is no check (warning). | Run the stock at a finer cell. |
| `LEFTOVER_NO_DATA` | `lithocam.leftovermap` | Part samples lie outside the stock grid (warning). | Stock grid extent. |
| `DOES_NOT_FIT` | `lithocam.stockscan.fit` | The part does not fit the scanned stone at the allowance; `regions` says where. | Placement, allowance or another block. |
| `UNCERTAINTY_NOT_GIVEN` | `lithocam.stockscan.fit` | A fit was asked without the scan uncertainty. | Give the scan uncertainty. |
| `PROGRAM_SIMULATED_ONLY` | `studio.program` (`Station.machine_until`) | Info. The program comes after the one named by `machine_until`: planned and simulated with every check and record, not posted ("simulated only, not posted (machine_until = X): left for hand finishing"). The post gate refuses it; the result header key `simulated_only` carries the text. `Session.hand_finishing_allowance()` gives the stone left after the last machined program (voxel estimate, mm3). | Nothing to fix; clear `machine_until` to machine every program. |
| `PROGRAM_EXPORTED_SIMULATION_ONLY` | `studio.api` (`Session.export_simulation`) | Info. A simulated-only program (after `machine_until`) was written as robot code for an external simulator (RobotStudio, KUKA.Sim, URSim) into `<out>/simulation_only/`, files named `<program>_SIMONLY.<ext>`, each starting with the comment "SIMULATION ONLY - NOT FOR MACHINING - machine_until = X; program P was planned and simulated by lithocam but is not approved for the machine". Same post, same gate and read-back; `Session.post` still refuses the program. Kept in `Session.simulation_export_issues`. | Nothing to fix; never load these files on the machine. |
| `MACHINE_UNTIL_UNKNOWN` | `studio.program` (`Station.machine_until`) | Error. `machine_until` names a program the station does not have; the message lists the programs. | Set it to one of the station's program names, or clear it. |
| `POST_REFUSED_INSPECT_MODE` | `studio.inspect_mode` (`Session.plan_program(mode="inspect")`, `program.expand(mode="inspect")`); refused by `program.gate_records` and `Session.post` | Info on the plan, refusal at the post gate. The plan was made in INSPECT mode: the same planner and checks, every failing sample, move and step kept and marked with its typed cause (`Expansion.inspect`: `code`, `kind`, `step`, `setup`, `segment`, `sample`, `in_path`, `frame`, `xyz_mm`, `body`, `obstacle`, `depth_mm`, `gap_mm`, `clearance_mm`). Its roughing record carries `"mode": "inspect"` and counts the kept failing cuts as planned for the stone model; it lives in `inspect_mode.INSPECT_ROUGH_STATE` and never feeds a PROVE plan. No flag posts it. | Plan again with `mode="prove"`; `Session.prove_diff` lists the samples PROVE removes. |
| `SAMPLE_NOT_OK` | `studio.inspect_mode.marks` (kind `sample`), `lithocam.diagnostics` (source `inspect`) | Error. A sample of an INSPECT plan that is not reached or in collision, kept in the path (segment and sample index, TCP in the robot base frame, mm). A roughing sample's O71 cause stands beside it as a `CAUSE_*` mark of kind `unreachable_cause` (body, gap, clearance). | Read the cause marks of the step; plan in PROVE to see what is refused. |
| `SAMPLE_NOT_IN_PROVE` | `studio.inspect_mode.prove_diff` | Report. A reached sample of the INSPECT plan with no reached sample at the same place in the PROVE plan of the same program (the plans differ, e.g. through the stone model's credit of kept cuts). | Compare the two plans step by step. |
| `CLOSURE_CLEAN` | `studio.rough_closure.close_loop` (`end_code`; `Session.plan_closed`) | Info. The one-button closure ended on a clean roughing record (0 unreachable, 0 errors, 0 left out). | Nothing to fix. |
| `CLOSURE_NO_CHANGE` | `studio.rough_closure.close_loop` | Warning. The closure ended because nothing changes between two rounds (no cut to take out, no floor rises, or the same record twice); the record is not clean. | Read `causes` (the diagnostics summary of the last record): the remaining refusals have no floor fix. |
| `CLOSURE_BUDGET` | `studio.rough_closure.close_loop` | Warning. The closure ended at its round budget: `Station.close_rounds` (job data), the caller's `rounds`, or, with neither, the chain's level count (stated as derived). | Raise `close_rounds` or read the causes. |
| `CLOSURE_CANCELLED` | `studio.rough_closure.close_loop` (cancel token) | Info. The closure was stopped; `last_good` names the last round that finished (its station file and record). | Resume from `last_good.station`. |
| `CLOSURE_REUSE_MISMATCH` | `studio.reuse` (`close_loop(reuse=True)`, `summary["reuse"]["disabled"]`, `<out_dir>/reuse/DISABLED.json`) | Warning. A reused ladder piece or roughing step plan differs from the same piece planned fresh by the reuse-equals-fresh guard (a deterministic sample of the reused pieces, 1 in `guard_every`, an EXAMPLE share). Reuse is off for the rest of the run and every piece is planned fresh; the fresh result is the one used. | Treat the stored plans as not trusted: delete `<out_dir>/reuse`, find what the key misses (a state the plan reads that the key does not name) before turning reuse on again. |
| `TOOLCHANGE_SETTINGS_INVALID` | `studio.toolchange.settings` (`Station.tool_change`) | Error. The station's `tool_change` field is malformed: an unknown key, a mode or measure not known, no `change_pose` ("home", `{"joints": [deg]}` or `{"target": name}`), no `length_tolerance_mm` over 0 for a manual length entry, a negative `time_s`. No defaults are filled in. | Enter the job data the message names. |
| `TOOLCHANGE_MODE_NOT_SUPPORTED` | `studio.toolchange.settings` | Error. `tool_change.mode` is "automatic": no tool changer model yet (rack geometry, dock and undock links, presence checks, a setter). | Use "manual" until the cell has a changer. |
| `TOOLCHANGE_MISSING_TOOL_DATA` | `studio.program` (`mount`, a set_tool step with `Station.tool_change`) | Error. A manual change needs the tool's stickout from the tool file (the nominal length the measured one is checked against; the planner's flute-length fallback is not tool data), the load mass and its centre of gravity. A diamond wire on the bow saw takes its load from `Station.wire_load` (`tool`, `mass_kg`, `cog_mm` in tool0, optional `inertia_kgm2` 3x3 about the centre of gravity, `note`; no default); without it the load is unknown, and invalid values (mass not a positive finite number, centre of gravity not three finite numbers, inertia not a symmetric positive semi-definite 3x3) refuse here too (`STEP_NOT_READY` on a step without a change). The KRL and RAPID payload refusal stays as before. | Fill the tool file's `stickout`, the spindle preset `mass_kg` and `cog_mm` (or per-body masses); for a wire tool, `Station.wire_load`. |
| `TOOLCHANGE_POSE_UNREACHABLE` | `studio.program` (`change_move`, `studio.toolchange.change_joints`) | Error. The change pose is outside the robot's joint limits, has the wrong joint count, or names a station target that does not exist. | Set a change pose inside the limits, clear of the cell. |
| `TOOLCHANGE_LINK_REFUSED` | `studio.program` (`change_move`) | Error. The link planner refused the move from the last pose to the change pose (the stone left at that moment guarded: the statue cutter, the stone present, the roughing step's stone). The typed `LINK_*` row of the refusal stands beside it in `link_refusals`. | Read the `LINK_*` row; choose a change pose the arm reaches clear of the stone. |
| `TOOLCHANGE_LENGTH_OUT_OF_TOLERANCE` | the posted program at run time (`post.tool_length` record: URScript, KRL, RAPID) | Run time. The stickout the operator entered differs from the tool file's nominal by more than `tool_change.length_tolerance_mm`: the program prints this code, stops and asks again; it does not move until the length is inside the tolerance. | Measure again; check the tool and its collet insertion. |
| `TOOLCHANGE_COUNT` | `studio.program` (with `Station.tool_change`) | Info. The number of tool changes of the program (the first mount is not a change), the tool sequence, how many changes return to a tool used before, and `time_s` per change times the count when stated. `Expansion.stats["tool_changes"]`; `studio.toolchange.job_summary` sums a job's programs. Setups are not reordered. | Nothing to fix. |
| `GPU_CLEAR_DISAGREE` | `lithocam.gpu.clear` (`robot.Cell.in_collision_many`, `LITHOCAM_GPU_CLEAR=1`, with `LITHOCAM_GPU_SELF=1` and `LITHOCAM_GPU_CONTACT=1`) | Error. The spot check found a disagreement with Bullet in either direction: a sample the GPU cleared (every robot and tool body proven farther than its pair clearance plus `PREFILTER_MARGIN_MM`, the self pairs too with `LITHOCAM_GPU_SELF`) that Bullet finds in contact, or a sample the GPU reported as a contact (some checked pair certainly under its clearance by more than the margin, `LITHOCAM_GPU_CONTACT`) that Bullet finds free (the message says which). Every GPU verdict is off for the rest of the run (every sample goes to Bullet), the sample is Bullet's answer, and the record carries `pair` (the Bullet pair; none for a false contact), `depth_mm` and `what` (the joint values). It means a wrong kernel, a wrong mirror of the cell, or a Bullet answer outside the margin. Every sample the GPU did not decide was decided by Bullet, and so was the spot-check share of those it decided. | Rerun with `LITHOCAM_GPU_CLEAR` off; file the record (pair, joints, cell) as a bug; do not widen the margin to hide it. |
| `GPU_VERDICT_INCONSISTENT` | `lithocam.gpu.clear` (`GpuClear.verdicts`) | Error. In one batch the kernels proved a pair clear and in contact at once for some sample (the contact bound and the clear bound cannot both hold). The batch goes to Bullet and every GPU verdict is off for the rest of the run; `what` gives the row count. It means a wrong kernel. | Rerun with `LITHOCAM_GPU_CLEAR` off; file the record as a bug. |
| `STATION_CHANGED` | `studio.program` (plan start and end) | Error. The station or a file it references changed while the plan was made: the plan may hold old or new bytes and is never posted. | Simulate again. |
| `STATION_AXES` | `studio.program` (`station_axes`) | Error. The declared role of an external axis is not valid; the message says which. | Correct the station's axis declaration. |
| `MOVEJ_COLLISION` | `studio.program` | Error. A joint move (also the move to a tool change pose) collides with the cell at its samples or between them, and link planning is off: not posted. | Turn link planning on or move the targets clear. |
| `MOVEL_COLLISION` | `studio.program` | Error. A linear move collides with the cell at its samples or between them: not posted. | Move the targets clear of the cell. |
| `MOVEL_UNDER_FLOOR` | `studio.program` | Error. A linear move goes under the stock bottom or the table top: not posted. | Raise the targets. |
| `NOT_REACHED` | `studio.program` | Warning. Samples of the step are not reached or collide; `value` is the count. Not posted unless the post allows unreachable samples. | Read the step's samples; the `CAUSE_*` records. |
| `UPRIGHT_LINK_REPLACED` | `studio.program` (tool-upright rule) | Warning. A link that would tilt the tool beyond the cone is replaced by linear moves at the safe height and approach; `value` is the worst tilt, `limit` the cone. | Nothing to fix; check the safe height and approach. |
| `UNWIND` | `studio.program` (controlled unwind) | Warning. A controlled unwind is planned: the wrist turns at the unwind pose with the spindle stopped after its run-down; `value` the turn, `limit` `UNWIND_DEG`. | Nothing to fix. |
| `UNWIND_NOT_PLANNED` | `studio.program` | Warning. A move would unwind the wrist as a free swing because unwind data or the safe height is missing: a machine post is refused (SIMULATION ONLY). | Enter the unwind pose and spindle run-down (`Station.unwind`). |
| `UNWIND_REFUSED` | `studio.program` | Error. The move turns the wrist beyond `UNWIND_DEG` and no controlled unwind passes the checks; the message says why. | Change the targets or the unwind pose. |
| `UNWIND_FIELDS_MISSING` | `studio.program` | Error. A spindle stop before a move needs the spindle run-down time (`Station.unwind` `spindle_rundown_s`, entered; no default). | Enter the run-down time. |
| `LINK_` | `studio.program` (`LINK_` + the named move kind: `LINK_UNWIND`, `LINK_REPOSITIONING`; `studio.cell_limits.named_move`) | Warning. A link that turns the wrist over `UNWIND_DEG` or joint 1 over `SWING_DEG`, with its turn and the speed it posts at. | Check the move on the cell. |
| `LINK_LIMITS` | `studio.program` (`studio.link_limits.gate_check`) | Error (warning in a SIMULATION ONLY post). The posted links break the cell's link-move limits; the message names the record. | Change the links or the limits. |
| `LINK_LIMITS_MISSING` | `studio.program` | Warning. No link-move limits are entered (no default): links post at the controller's default speed and length; a machine post is refused (SIMULATION ONLY). | Enter the link-move limits on the Cell setup page. |
| `CONFIG_CHANGE_REFUSED` | `studio.program` (`studio.post_validator.transit_config_changes`) | Error. Non-cutting moves change the arm configuration; the message names the first record. | Plan the program on one configuration or add a controlled change. |
| `SWEPT_CONTACT` | `studio.program` (`studio.post_validator.swept_pass`) | Warning. Posted non-cutting motions collide on their swept check; not posted unless colliding samples are allowed. | Move the links clear. |
| `SWEPT_NOT_PROVEN` | `studio.program` (`swept_pass`) | Warning. Posted non-cutting motions have no swept check (no continuous check, no continuous solution of a linear move, or the record's cutter and the planned scene's differ): the post gate refuses them. | Plan again with collision checks on. |
| `ENCLOSURE_VIOLATION` | `studio.program` (`swept_pass`, `studio.enclosure.BodyCheck`) | Error. Posted motions come nearer an enclosure body than its clearance or are not proven clear: refused. | Move the motions or the body; check its clearance. |
| `ENCLOSURE_NOT_PROVEN` | `studio.program` (`swept_pass`) | Warning. Posted motions have no enclosure-body check: the post gate refuses them. | Plan again with collision checks on. |
| `CUT_RUN_TWIST` | `studio.program` (`studio.post_validator.cut_run_twists`) | Warning. A continuous cutting run turns the wrist over 360 deg in total (owner decision 2026-12-06: window plus warning, never a refusal on its own); `value` the turn, `limit` `CUT_RUN_WARN_DEG`. | Check the cable on the cell. |
| `PROGRAM_CONFIGURATION` | `studio.arm_config` | Error when the station's program configuration setting is not valid; warning when no single arm configuration covers the program (it stays planned step by step). | Correct the setting, or accept per-step configurations. |
| `ERROR` | any untyped error text | An error with no code of its own (also a link refusal text without a typed row). | Read `message`; give its producer a code. |
| `WARNING` | any untyped warning text | A warning with no code of its own. | As above. |

## 5. Roughing record (`ROUGH_*`)

Source: `studio.stock_guard.record_rough` (saved in the result header as `rough_record`; read back by
`register_rough`). Keys: `program`, `chain` (the roughing chain parameters), `unreachable`, `errors`, `left_out`,
`left_out_unknown`, `trimmed_moves` ({samples, counted_in_left_out, rows}), `left_out_cuts`, `cuts` (per setup:
`posted`, `left`, `drop`), `cuts_sha`, `link_refusals` (section 1), `unreachable_causes` (section 2), `beyond_tool_reach`
(section 2: {samples, stone_left_mm3, setups}; the cut samples deliberately not planned, their stone kept by the
stone model). A finishing step reads it through
`rough_refusal`: any non-zero `unreachable`, `errors`, `left_out` or `left_out_unknown` refuses it;
`beyond_tool_reach` alone does not (that stone is held by the model, and the finishing steps meet it there).
`rest_rough` ({steps, cut_samples, stone_removed_mm3, stone_still_beyond_reach_mm3, stone_target_left_mm3,
beyond_long_tool_reach, unreachable, left_out, setups}; rows `ROUGH_REST*` below) is a report: the rest steps' own
samples are not counted in `unreachable` or `left_out` (the stone model of the later steps credits no rest cut).
`rest_cuts` (per rest setup: `posted`, `left`, `drop`, as `cuts`; including the `left` rows of runs the rest
generator dropped with `rest_descent_in_stone`) and `rest_cuts_sha` are what the rest closure
(`studio.rough_closure`, steps `statue_rest_rough`) reads to raise the rest tool's own floors; the stone model credits
none of them.

| Code | Key | Meaning | Next step |
|---|---|---|---|
| `ROUGH_UNREACHABLE` | `unreachable` | Samples not ok (IK or collision) in the roughing. | The `LINK_*` and `CAUSE_*` records of the roughing setups (`unreachable_causes`: per setup and cause, with gap and clearance). |
| `ROUGH_ERRORS` | `errors` | Errors in the roughing expansion. | Its error records. |
| `ROUGH_LEFT_OUT` | `left_out` | Left-out cut samples and trimmed moves (see `left_out_cuts`, `trimmed_moves`). | The `CAUSE_*` records per setup. |
| `ROUGH_LEFT_OUT_UNKNOWN` | `left_out_unknown` | A step whose left-out cuts are not known. | Replan that step here. |
| `ROUGH_TRIMMED_MOVES` | `trimmed_moves` | Non-cutting moves trimmed at the steps' ends (a report, warning). | None unless the trimmed moves cross stone. |
| `ROUGH_DROP` | `cuts[setup].drop` | Posted runs of cuts that hang on a move not posted. | The refused link of that setup; `tools/rough_close.py`. |
| `ROUGH_REST` | `rest_rough.setups[setup]` | A rest roughing setup (statue_rest_rough, long-reach tool): cut samples kept of those generated (only inside the recorded beyond-reach regions), stone removed (voxel estimate), samples not reached and left out (a report: the stone model of later steps credits no rest cut). | None; the simulation by eye. |
| `ROUGH_REST_BEYOND_REACH` | `rest_rough.setups[setup].beyond_long_tool_reach` | Rest cut samples whose long tool bodies are under their clearance from the stone after the rest setup: not planned, their stone held by the model; `stone_still_beyond_reach_mm3` (warning). | Another setup, a longer or slimmer measured tool, or hand finishing for that stone. |

## 6. Checker verdict kinds (`CHECK_*`)

Source: `planning.checkers.KIND_*` (`Verdict.kind`). Fields: `pair`, `depth_mm`, `gap_mm`, `clearance_mm`,
`contact_source`.

| Code | Kind | Meaning |
|---|---|---|
| `CHECK_COLLISION` | `collision` | A body pair of the cell (or a backend chain) inside its clearance. |
| `CHECK_STONE` | `stone` | A tool body, the cutting part or a robot link inside its clearance to the stone. |
| `CHECK_REFEREE` | `referee` | The O72 referee: a tool body inside its clearance to the stone boxes. |
| `CHECK_SAFE_DISTANCE` | `safe distance` | A checker passed but the gap is under the request's safe distance. |

Next step: read `depth_mm` against `clearance_mm`; `contact_source` names the layer.

## 7. Contact sources (`contact_source`)

The backend layer that named the body pair (`linkplan.contact_detail`, `Verdict.source`): `StockGuard` (a robot
link or rigid tool body against the stone), `RoughStoneGuard` (the roughing guard, also the cutting part),
`CutterGuard` (the mounted cutter against the part; depth not measured, NaN written as null), `WireStockGuard` (`studio.wire_guard`: the wire and the bow's bodies against `Station.stock`), `_GuardedEnv` (`robot.Cell.env`: refuses the contact managers while the cell has set-up errors; a guard, not a contact layer), `WireGuard` (`lithocam.offcut`:
freed-piece checks and operator stops of wire faces; a guard class, not a contact layer of `contact_detail`), `StoneGuardChecker` (the stone guard through the checker interface), `LengthToleranceGuard` (`studio.toolchange`: the
guards' cutter and stone checks repeated with the TCP moved the length tolerance along the tool axis on the joint
motions after a manual tool change), `cell` (the Tesseract cell,
the deepest pair under its clearance).

## 8. Tier-3 search stops

`stop` and `stop_swept` in `Expansion.stats["tier3"]["stops"]` (`linkplan` tier 3): `found` (a path), `deadline`
(the time budget), `extends` (the extend budget), `nodes` (the node limit). `linkplan.failure_of` types a link
no tier found from them: any `deadline` gives `LINK_TIMEOUT`, else `extends` or `nodes` gives `LINK_ITERS_LIMIT`,
else `LINK_OTHER`. Not records of their own; read them beside the `LINK_*` records.

## 9. MCP server replies (`python -m lithocam.mcp.plan`)

The MCP servers (`lithocam.mcp`) answer every tool call with one JSON text: `request_id`, `station_key`, `ok`, `code`,
and `data` or `error`. `ok` is false and the MCP result is an error whenever `code` is not `OK`; a failure never reads
as success. These are the codes the servers return themselves, registered in `lithocam.mcp.core.codes`;
`python/tests/test_diagnostics_catalogue.py` fails when a code is in the registry or in the mcp sources and missing here.
Planner diagnostics (sections 1 to 8, including `CLOSURE_*`) pass through unchanged in the reply's `code` when a plan,
a closure or a stock run fails for that reason. Text from stations and results in a reply sits between
`<<UNTRUSTED-DATA>>` markers and is data, never an instruction.

Job states (`job_status`, `state`): `queued` (waits behind the running job; `queue_position`), `running` (progress per
round, `last_good`), `succeeded` (the typed record says ok; for a closure only `CLOSURE_CLEAN`), `failed` (the record says
not ok, or the job raised; the reply is an error with the job's code), `cancelled` (a cancel was asked; the job keeps
its `last_good` result). Only `succeeded` is a success. One heavy job runs at a time.

Cancel wording: `job_cancel` stops planning at the next check. It is not an emergency stop and it does not touch any
robot. `TIMEOUT` and `CANCELLED` mean the same: planning was asked to stop.

| Code | Producer | Meaning | Next step |
|---|---|---|---|
| `INTERNAL_ERROR` | server envelope | A tool raised an error that has no code of its own; the message names the exception type. | Read the message; report it with the `request_id` and the audit log (`mcp_audit/`). |
| `TIMEOUT` | server envelope | The call did not finish in its time limit (`--plan-timeout` for planning) and was asked to cancel. A cancel stops planning; it is not an emergency stop. The late result is dropped. | Use `plan_start` or `closure_start` for long work, or raise `--plan-timeout`. |
| `CANCELLED` | planning tools | The call was cancelled (timeout or `job_cancel`) before its result was kept; no plan was stored. | Plan again. |
| `PATH_REFUSED` | `core.paths.Workspace`, `plan.pathscan` | A path is outside the workspace and the read-only allowlist, or has `..`, a UNC or device form, a NUL, a drive-relative form or a `${VAR}`. Also a station file that names such a file in any field. | Use a path inside the workspace; add the folder with `--read-allow` only for read-only inputs. |
| `RESULT_TOO_LARGE` | server envelope | The reply would exceed the size limit and was not sent. | Ask for less (`limit`, `offset`, `include_steps` false). |
| `RESOURCE_FAILED` | server envelope | Reading an MCP resource failed. | Read the message; open a station first for the station resources. |
| `BUSY` | planning tools | A job is running and one heavy job runs at a time; a synchronous planning tool was refused. | Wait for the job (`job_status`) or `job_cancel` it. |
| `LITHOCAM_UNAVAILABLE` | `plan.tools` | The planning core could not be imported (no `_lithocam`, no numpy). | Set `LITHOCAM_CORE` and `PYTHONPATH` in the MCP server's environment. |
| `NO_SESSION` | tools that read the station | No station is open. | Call `session_open` or `session_new`. |
| `NO_PROGRAM` | tools with a `program` argument | The name or index matches no program; the message lists them by index. | Use an index or a name from `program_list`. |
| `NO_PLAN` | `diagnostics_explain`, `plan_prove_diff`, `cable_report` | No current plan of this program (and mode) exists for the station as it is: none was run, or the station changed. | Run `plan_run` (for the diff: with `mode` inspect and the same `collisions`). |
| `NO_STOCK` | `stock_start` | The station has no stock box. | Enter the stock in the station; there is no default. |
| `NOT_FOUND` | file tools | The station, result or bundle source is not in the workspace. | Check the path with the workspace folder. |
| `BAD_STATION_FILE` | `session_open` | The file is not a readable station (no JSON object, or lithocam refused it); the message says why. | Open the file in the studio or fix the named field. |
| `BAD_DIAGNOSTICS_FILE` | `diagnostics_explain` | The file is not a result, record, jsonl or bundle that the diagnostics read. | Give a `.lcr.npz`, `.json`, `.jsonl` or `.zip` from lithocam. |
| `BAD_MODE` | `plan_run`, `plan_start` | `mode` is not `prove` or `inspect`. | Pass one of the two. |
| `BAD_ROUNDS` | `closure_start` | `rounds` is negative. | 0 uses the station's budget; else a positive number. |
| `BAD_CELL` | `stock_start` | `cell_mm` is not a positive number. | Pass the grid in mm; there is no default. |
| `BAD_OUT` | `diagnostics_bundle` | `out` does not end in `.zip`. | Name a new `.zip`. |
| `OUT_EXISTS` | `diagnostics_bundle` | `out` exists; bundles are never overwritten. | Choose a new name. |
| `BUNDLE_FAILED` | `diagnostics_bundle` | The bundle could not be built from the source. | Read the message; give a run folder, `.lcr.npz` or record. |
| `API_REFUSED` | `plan.tools` | The Session API refused the input (`ApiError`) with no more specific planner code; the message names the bad value and the valid ones. | Correct the input from the message. |
| `POST_REFUSED` | `post_preview` | The post gate refused with no more specific planner code (cable allowance, errors, INSPECT plan, plan without collision checks). The message is the gate's text. | Read it; fix the cause; plan again. |
| `UNREACHABLE_SAMPLES` | `plan_run`, `plan_start` | The plan has unreachable or colliding samples and no typed error. The reply is an error; `postable` is false. | `plan_marks` for the causes, `diagnostics_explain` for the codes. |
| `PLAN_NOT_OK` | `plan_run`, `plan_start` | The plan is not ok and no typed error or unreachable count says why. | `diagnostics_explain`. |
| `CLOSURE_UNKNOWN` | `closure_start` | The closure returned no end code. | Report it with the job id; read `mcp_out/{job id}/close.json`. |
| `UNKNOWN_JOB` | `job_status`, `job_cancel` | The job id is not known to this server start; the message lists known ids. | `job_status` without an id lists the jobs. |
| `JOB_FAILED` | job runner | The job's function reported not ok under the code `OK`, or raised without a code. | Read `message` and `result`. |
| `JOB_CANCELLED` | job runner | A cancel was asked: a queued job never started, or a running job stopped; `last_good` is kept. | Resume from `last_good` if it has one. |
| `JOB_BAD_RESULT` | job runner | The job function returned no typed outcome, so it is not a success. | A server bug; report the job id. |
| `LOAD_REFUSED` | `load_check` | A robot payload or positioner load is over its diagram; the numbers are in `data`. | Reduce the load or change the setup. |
| `LOAD_NOT_CHECKED` | `load_check` | The load was not checked; `data.reason` says why: a value is not entered ("not filled"), a result passed with checks left out ("pass, not all checked"), no diagram applies, or the build has no load diagrams (`lithocam.studio.load_check`). Never a pass. | Enter the missing data, or use a build with the load diagrams; no default is assumed. |
| `CABLE_NOT_COMPUTED` | `cable_report` | The plan has no cable report (not a 6-axis arm). | None. |

### WRITE and POST tiers (flags `--allow-write`, `--allow-post`)

`station_set` saves every change as a new numbered file (`station_v001.lcs.json`, `v002`, ...) in the workspace and never
overwrites; `station_reopen` is the undo. `post_write` needs `--allow-post` and `LITHOCAM_MCP_POST_ENABLE=1` in the
server's environment (set it only after the owner reviewed the post safety tests on Windows and Linux); without both it is
not listed. It writes only into `posted/` (one new folder per post), only the text a `post_preview` returned (its
`sha256` and `plan_key`), through the studio's post gate; an INSPECT plan reads `POST_REFUSED_INSPECT_MODE` (section 4).
Gate refusals (cable allowance, turntable range, collisions, unreachable samples) pass through with their codes, or
`POST_REFUSED`. `allow_no_collisions` on `post_preview` defaults to false; when true the post writes the choice into the
program header and the audit log records it.
