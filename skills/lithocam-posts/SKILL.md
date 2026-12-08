---
name: lithocam-posts
description: >-
  Post lithocam programs to robot controllers: native URScript, KRL and RAPID writers, neutral CL text, G-code,
  65 plug-in posts (parsed or generated only), the post gate and read-back, KUKA controller generation, controller
  profiles (line limits, split programs) and the dry-run package. Use for "post to KUKA/ABB/UR", "which
  dialect", "program too long", "controller limits", "dry run". Not for: robot setup (lithocam-cell).
license: Apache-2.0
---

# lithocam posts and controller profiles

<!-- shared:safety -->
## Safety (always)

- Collisions on: `simulate(PROGRAM, collisions=True)`.
- Never pass an `allow_*` flag to make a program post. A refusal is a FIX, not an obstacle.
- Post only through `Session.post`. Its read-back must PASS.
- Simulation only. No program goes to a robot until the cell's hardware gate is passed.
- A PASS is not proof of clearance. The owner checks the simulation by eye in the studio.
<!-- /shared -->

## Do this

1. Run `python skills/lithocam-posts/examples/post_dialects.py --set ROBOT=kr120`. It posts one plan to the native
   dialect, to `cl` and to a parsed plug-in post, prints the controller profile and writes a dry-run package.
2. In your code: `s.simulate(name, collisions=True)`, then `s.post(name, path="Program1.src")`.
3. Check: `python skills/lithocam-check/scripts/lc_check.py station STATION.lcs.json`.

## Decision table

| You want | Do |
|---|---|
| the robot's own language | `s.post(name)`: ur10e URScript, KUKA KRL, irb6700 RAPID |
| a neutral text for review | `s.post(name, "cl")` |
| another controller family | `posts_compat.by_maker()`; use a **parsed** post of the robot's family |
| KUKA | `s.set_generation("KR C4")` or `"KR C2"`: ask the owner which controller |
| a long program | the profile splits it at `max_lines` (KRL and RAPID); the line limit comes from the owner |
| controller acceptance | `s.dry_run(path)`; the owner loads it on the controller's simulator and records the outcome |
| your own post file | put it in a folder named by `LITHOCAM_POSTS`; it stays generated only until it has a parser |

## Rules

- "Parsed" means the targets read back equal. It does not mean the controller runs the program.
- A generated-only post is refused unless the owner decides otherwise.
- Never edit a posted program by hand. Change the station and post again.
- A posted program names its post, validation level, station key and collision path in its header. Keep them.
- Never send a program to a controller. lithocam has no live link, and the hardware gate is dormant.

## References (large models)

- `references/post-gate.md`: every refusal of the gate, the header lines and the read-back tolerances.
- `references/controller-profiles.md`: line limits, generations, the dry run, plug-in posts and adding a post.
