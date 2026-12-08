# Headless API surface (`lithocam.studio.api`)

This reference is for large models. It lists the public calls of `python/src/lithocam/studio/api.py` on this
branch, grouped by job. Units follow lithocam's conventions:

- work frame and robot-base poses: metres;
- part, stock and tool sizes: millimetres;
- joints in the API: degrees;
- joints in result files: radians.

Bad input raises `ApiError`. The message names the valid choices. Read it, then change the input.

## Module functions

| Call | Returns |
|---|---|
| `api.robots()` | `{key: name}`: ur10e, kr120, kr480_r3330_mt, kr500_r2830_mt, irb6700 |
| `api.dialects(plugins=False)` | native writers urscript, krl, rapid, cl, gcode; with `plugins=True`, the plug-in posts too |
| `api.steps(category=None)` | every step: id, label, category, status (done, partial, planned), tool_family, doc, params |
| `api.step(kind)` | one step spec. Each param has key, label, type, default and unit |
| `api.station_schema()` | the JSON Schema of the `.lcs.json` station file |
| `api.export_wire_cnc(session, machine_path, out_dir, feed, faces="all", ...)` | CNC wire-saw G-code and DXF (docs/WIRESAW_CNC.md) |

A `planned` step only posts as a comment. Do not build a program on one.

## Session: station and cell

| Call | Notes |
|---|---|
| `api.Session(robot="ur10e", material="granite", tool_library="")` | new station; the default work frame depends on the robot |
| `api.Session.open(path)`, `s.save(path)`, `s.to_dict()` | station file. Paths are saved relative to it |
| `s.set_work_frame(xyz_m, rpy_deg=(0,0,0))` | work frame in the robot base |
| `s.set_stock(xmin, xmax, ymin, ymax, zmin, zmax)` | mm, work frame |
| `s.load_part(path, stock_margin=5.0, keep_stock=False, stride=1)` | `.stl` (mm, z up) or height-field `.npz` |
| `s.set_turntable(diameter=0.8, height=0.04, enabled=True)` | metres. Set `s.station.turntable["driven"]` to `operator`, `e1` or `io` |
| `s.set_material(name)` | `lithocam.materials.available()` |
| `s.set_collision_prefilter(enabled=True)` | distance-field prefilter (docs/COLLISION.md section 7) |
| `s.load_tools(csv)`, `s.tools(family="")` | tool library. A family filters by operation (`raster`, `disc_cut`, ...) |
| `s.add_target(name, joints=deg or pose=4x4 m)`, `s.targets()` | named positions. A pose is solved by IK; out of reach raises |
| `s.station` | the `program.Station` dataclass. Fields: `spindle`, `cell_io`, `table`, `floor_z_mm`, `fixtures`, `end_effector`, `tool_extensions`, `path_tolerance_mm`, `rapid_speed`, `collision_part`, ... |

## Session: programs, plans and results

| Call | Notes |
|---|---|
| `s.program(name)` | a `ProgramBuilder`, created when missing |
| `ProgramBuilder.add(kind, label="", at=None, **params)`, `.set(i, **params)`, `.move(i, to)`, `.remove(i)`, `.list()` | edit steps. Unknown kinds or parameters raise with the valid list |
| `s.programs()` | program names |
| `s.simulate(name, collisions=True)` | `Result`: `ok`, `errors`, `issues`, `messages`, `unreachable`, `samples`, `max_joint_step_deg`, `collision`, `pieces`, `summary()` |
| `s.save_result(name, path=None, stock=False, cell_mm=2.0)` | `.lcr.npz` beside the station. With `stock=True` it also runs the stock simulation |
| `s.open_result(path, allow_stale=False)` | replay only when stale |
| `s.replay(program_file, dialect="")` | a posted `.mod`, `.src` or `.script` read back into a trajectory. It is never posted |
| `s.setup_sheet(name, stock=False, path=None)` | Markdown setup sheet |

## Session: posting

`s.post(name="Program1", dialect="", path=None, ..., result=None, collisions=None, options=None)` takes the plan from
one of three places, in this order:

1. `result=` when given;
2. the cached simulation of the unchanged station;
3. a new simulation with `collisions=`. This argument is then required.

`dialect` is empty (the robot's own), `cl`, or a plug-in post of the same controller family. `options` carries
`blend_mm`, `max_lines`, `cptp_pct` with `cptp_source`, and `zone_mm`. `s.last_post.readback` holds the read-back
lines (native writers).

The `allow_*` keywords are the owner's acknowledgements. An agent never sets them:

- `allow_unreachable`
- `allow_no_collisions`
- `allow_generated_only`
- `allow_unknown_payload`
- `allow_placeholder_cog`
- `allow_unverified_controller`
- `allow_unsplit`

Each one writes a line into the program header.

Controller profile calls:

- `s.controller`
- `s.set_generation("KR C4" | "KR C2", note=)`
- `s.set_controller(allow_change_limits=True, change_note=..., max_lines=...)`. This edits limits; ask the owner
  first.
- `s.restore_controller()`
- `s.export_controller(path)`
- `s.import_controller(path, ...)`
- `s.dry_run(path)`
- `s.record_dry_run(outcome, where, module=None, note="")`. The owner records this.

## Session: scan, calibration, stone planning

- `s.load_scan`, `s.load_milled`, `s.milled_from_stock`, `s.register_scan(method)`, `s.compare(a, b, tolerance)`:
  docs/SCAN_COMPARE.md.
- `s.set_calibration(path)`, `s.calibrate_tcp(flange_poses)`, `s.calibrate_work_frame(nominal, probed)`,
  `s.scan_poses(...)`: docs/CALIBRATION.md.
- `s.load_blank`, `s.fit_blank`, `s.use_blank`, `s.estimate`, `api.compare_routes`: docs/SCANNED_BLANK.md and
  docs/ESTIMATE.md.
- `s.plan(step, **params)`, `s.joint_sets`, `s.kinematic_screen`, `s.piece_equilibrium`: docs/STONE_PLANNING.md.

## CLI (`python -m lithocam.studio.api ...`)

```text
steps | schema
check STATION [PROGRAM]                     # simulate (no collisions) and print the summary and time
post STATION PROGRAM DIALECT OUT --collisions|--no-collisions [--generation=KR_C4] [--max-lines=N]
sheet STATION PROGRAM OUT.md
compare STATION SCAN [--milled RUN.npz] [--step K] [--tol MM] [--report OUT.md]
gcode FILE [FEATURE] | print STATION PROGRAM
```

The CLI `check` plans without collisions, so it is a quick look only. For the agent check, use
`skills/lithocam-check/scripts/lc_check.py station`. That check plans with collisions and runs the post gate.

`post --no-collisions` posts a plan without collision checks and records that choice in the header. Agents use
`--collisions`.

## Other modules agents use

- `lithocam.endeffector`: `load`, `validate`, `self_test`. See lithocam-end-effectors.
- `lithocam.posts_compat`: `by_maker`, `for_native`, `info`, `post_program`. See lithocam-posts.
- `lithocam.gpu`: `available`, `why_not`. See lithocam-performance.
- `lithocam.studio.tolerance`: `ToleranceProfile`, `apply_to_station`, `report`. See docs/TOLERANCE.md and
  lithocam-operations.
- Studio: `python -m lithocam.studio [station.lcs.json]`. It needs PySide6, and the owner runs it. Agents do not
  launch the GUI.
