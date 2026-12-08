---
name: lithocam-check
description: >-
  One-line validation for lithocam work: prints PASS or the exact FIX. Use after every step an agent takes on a
  lithocam station, end-effector file or posted program, and whenever asked "is this program OK", "check the
  station", "validate", "why does it not post". Triggers: check, validate, verify station, lc_check.
  Not for: explaining collision geometry (lithocam-collision) or controller limits (lithocam-posts).
license: Apache-2.0
---

# lithocam-check: run after every step

The script is `skills/lithocam-check/scripts/lc_check.py`. It prints exactly one line and exits 0 on PASS, 1 on
FIX.

<!-- shared:safety -->
## Safety (always)

- Collisions on: `simulate(PROGRAM, collisions=True)`.
- Never pass an `allow_*` flag to make a program post. A refusal is a FIX, not an obstacle.
- Post only through `Session.post`. Its read-back must PASS.
- Simulation only. No program goes to a robot until the cell's hardware gate is passed.
- A PASS is not proof of clearance. The owner checks the simulation by eye in the studio.
<!-- /shared -->

## Commands

| Check | Command |
|---|---|
| environment | `python skills/lithocam-check/scripts/lc_check.py env` |
| station and program | `python skills/lithocam-check/scripts/lc_check.py station STATION.lcs.json [PROGRAM]` |
| another dialect | add `--dialect cl` (or a plug-in post name) |
| end-effector file | `python skills/lithocam-check/scripts/lc_check.py ee TOOL.json --robot ur10e` |
| posted program | `python skills/lithocam-check/scripts/lc_check.py posted STATION.lcs.json Program1.src` |
| a message you got | `python skills/lithocam-check/scripts/lc_check.py fix "MESSAGE"` |

## What `station` does

1. Load the station file.
2. Refuse planned (not built) steps.
3. Simulate WITH collisions.
4. Stop at the first error issue or unreachable sample.
5. Run the post gate without writing a file.
6. Require every read-back line to PASS.

## Loop

1. Make one change.
2. Run lc_check.
3. On `FIX:`, do exactly what it says, then run it again.
4. Two FIX lines in a row for the same cause: stop and ask the owner.
5. On `PASS`, report the line, including its warnings, and ask the owner to check the simulation by eye.

The FIX text never tells you to use an `allow_*` flag. If a fix needs a fact you do not have (a mass, a KUKA
generation, a line limit), ask the owner.

## References (large models)

- `references/fix-rules.md`: how the FIX table works and how to add a rule.
- `../lithocam-troubleshooting/SKILL.md`: every refusal with its cause.
