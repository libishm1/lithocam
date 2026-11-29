---
name: lithocam-troubleshooting
description: >-
  Fix lithocam refusals and errors: ApiError messages, post gate refusals, unreachable samples, KUKA generation,
  unknown payload, generated-only posts, missing core or Tesseract, stale plans. Use for "it refuses to post",
  "not posted", "ApiError", "unreachable", "why does it fail", "how do I make it post". Never by switching a gate
  off. Not for: speed (lithocam-performance).
license: Apache-2.0
---

# lithocam troubleshooting: refusal to fix

First run `python skills/lithocam-check/scripts/lc_check.py fix "THE MESSAGE"` or `lc_check.py station FILE`. It
prints one fix.

<!-- shared:safety -->
## Safety (always)

- Collisions on: `simulate(PROGRAM, collisions=True)`.
- Never pass an `allow_*` flag to make a program post. A refusal is a FIX, not an obstacle.
- Post only through `Session.post`. Its read-back must PASS.
- Simulation only. No program goes to a robot until the cell's hardware gate is passed.
- A PASS is not proof of clearance. The owner checks the simulation by eye in the studio.
<!-- /shared -->

## Message to fix

| Message contains | Fix |
|---|---|
| `_lithocam not found` | set `LITHOCAM_CORE` to the built core folder |
| `needs tesseract-robotics` | ask the owner to install it |
| `unknown robot` / `unknown step` / `has no parameter` | use a name the message lists |
| `no tool` | pick an id from `s.tools()` |
| `load a part first` | `s.load_part("part.stl")` |
| `collisions is a required choice` | `s.simulate(name, collisions=True)`, then post |
| `without collision checks` | simulate again with `collisions=True` |
| `unreachable or colliding` | move the work frame toward the robot, or shrink the region |
| `controller generation` | ask the owner, then `s.set_generation("KR C4")` |
| `generated only` | use a parsed post or the native dialect |
| mass, payload, `PLACEHOLDER` | ask the owner for the real mass or centre of gravity |
| `run wet only` | add a water output to the cell I/O, or choose a dry tool |
| `for another controller` | post in the robot's own dialect or `cl` |
| `do not read back` | stop: a lithocam defect; report it |

## Rules

- One change at a time, then lc_check again.
- The same FIX twice: stop and ask the owner.
- Facts only the owner has (mass, controller, line limit, lifting limit): ask. Never fill them in.

Example of every common refusal and its fix:
`python skills/lithocam-troubleshooting/examples/refusals_demo.py`.

## References (large models)

- `references/refusals.md`: the full list with causes, from both the API and the post gate.
