# Verification ladder (large models)

Each rung proves one thing. None of them proves that a real cut is safe; see the last rung.

| Rung | Call | Proves | Does not prove |
|---|---|---|---|
| 1. Plan with collisions | `Session.simulate(name, collisions=True)` | every sample has a collision-free IK solution in the cell model; joint steps stay bounded; links are checked | that the cell model matches the room |
| 2. Issues | `Result.issues`, `Result.errors`, `Result.messages` | typed findings: `GEN_FAILED`, `STEP_NOT_READY`, `RATE_SKIPPED`, `ERROR` and `WARNING`, each with step, value and limit | anything about warnings left unread: report each one |
| 3. Post gate and read-back | `Session.post` | joint targets, E1 and every Cartesian target read back equal to the plan; Cartesian targets are where forward kinematics puts the TCP in force (0.01 mm, 0.01 deg) | that the controller loads or runs the program |
| 4. Replay | `Session.replay(file)` | the posted file, parsed back, drives the robot model through the same targets | the controller's own interpolation between targets |
| 5. Result file | `save_result`, `open_result` | the plan replays in the studio without planning again; a stale result is never posted | anything new |
| 6. Stock simulation | `save_result(stock=True)`, the studio's Stock box | material removed by the posted cuts; the rest machining source | the stone's behaviour (chipping, grain) |
| 7. Scan comparison | `Session.compare("scan", "design", tolerance)` | the deviation of a measured part | anything before a cut exists |
| 8. Controller simulator | dry-run package (`Session.dry_run`), then the owner loads it on the controller's simulator | the controller accepts the module sizes and the syntax | the cut |
| 9. Owner's check by eye | the studio: open the station or result, Play | that the motion looks right in the cell: the truth criterion of this project | hardware behaviour. Hardware stays dormant until the gate |

## Formal and test evidence

docs/VERIFICATION.md lists each kernel statement with its Lean theorem, where one exists, and its executable
check. Examples:

- the scallop bound;
- kerf no-gouge;
- the wire tube;
- drop-cutter no-gouge;
- the prefilter bounds;
- the equivalence of the parallel and speed paths.

Cite those rows when the owner asks what is proven. Do not extend a claim past its row.

## Reporting template

```text
station: PATH   program: NAME   robot: KEY
lc_check: PASS ... (paste the line)
read-back: (paste Session.last_post.readback)
warnings: (each warning, or "none")
open values: (placeholders, example feeds, unknown masses)
needs: the owner's check by eye in the studio before any further step
```
