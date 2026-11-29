---
name: lithocam-collision
description: >-
  Collision checking and verification in lithocam: what the planner checks (robot, spindle, cutter shank, table,
  turntable, fixtures, floor, part), unreachable or colliding samples, warnings, freed wire pieces, read-back,
  replay of a posted program, saved results, and the owner's visual check. Use for "does it collide", "is it
  safe", "verify the program", "replay", "unreachable samples". Not for: refusal fixes (lithocam-troubleshooting).
license: Apache-2.0
---

# lithocam collision and verification

<!-- shared:safety -->
## Safety (always)

- Collisions on: `simulate(PROGRAM, collisions=True)`.
- Never pass an `allow_*` flag to make a program post. A refusal is a FIX, not an obstacle.
- Post only through `Session.post`. Its read-back must PASS.
- Simulation only. No program goes to a robot until the cell's hardware gate is passed.
- A PASS is not proof of clearance. The owner checks the simulation by eye in the studio.
<!-- /shared -->

## Do this

1. Run `python skills/lithocam-collision/examples/verify_replay.py`. It plans, posts, reads back, replays and
   saves a result.
2. For your station, run `python skills/lithocam-check/scripts/lc_check.py station STATION.lcs.json`.
3. Report the PASS line and every warning. Ask the owner to open the station in the studio and watch the
   simulation.

## Read the result

| You see | Means | Do |
|---|---|---|
| `r.unreachable > 0` | samples out of reach or in contact | move the work frame, setup or tool, then simulate again |
| warning "cutter is not collision geometry" | the tool has no flute length or stickout, so its shank is not checked | use a tool library row with `flute_length` and `stickout` (lithocam-end-effectors) |
| warning "table modelled as the stock footprint" | no work table was stated | state `s.station.table` (lithocam-cell) |
| `r.collision` empty | the plan ran without collision checks | simulate with `collisions=True` |
| `r.pieces` with state tips, falls or meets | a wire cut frees an unstable piece | keep the posted operator stops; ask the owner about lifting |
| read-back FAIL | the posted targets do not match the plan | stop: it is a lithocam defect, so report it |

## What is checked

Robot links, spindle stack, cutter shank and holder, table, turntable, fixtures, floor, wire or bow, and the
part. Joint moves are checked every 2 degrees. The cutting edge on the part is the CAM kernel's job.

## Never

- Switch collisions off to get a plan (`collisions=False` is for a reach look only).
- Change `LITHOCAM_COLLISION_FIELD` or the prefilter to get a different answer. They change speed, not answers;
  a difference is a defect.

## References (large models)

- `references/collision-model.md`: bodies, allowed pairs, prefilter, switches, counters.
- `references/verification.md`: read-back, replay, results, stock simulation, scan comparison and what each proves.
