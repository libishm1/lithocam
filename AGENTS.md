# AGENTS.md

lithocam is open robot and CNC CAM for stone: a C++20 core, a Python backend and a PySide6 studio. It has posts for
several robot controllers, and every post passes a read-back gate. Robot programs are for **simulation only**
until a cell passes its hardware gate.

## Agent skills

The skills are in `skills/`, one folder per skill. Each folder holds a `SKILL.md` with YAML front matter (`name`,
`description`), a short core, `references/` for long material and `examples/` with runnable scripts. Agents that
load skills read the front matter themselves. Other agents read the `SKILL.md` named below.

| Skill | Use for |
|---|---|
| [lithocam-quickstart](skills/lithocam-quickstart/SKILL.md) | plan, check and post a relief: start here |
| [lithocam-check](skills/lithocam-check/SKILL.md) | the one-line validator; run it after every step |
| [lithocam-cell](skills/lithocam-cell/SKILL.md) | robot, work frame, turntable, table, cell I/O |
| [lithocam-end-effectors](skills/lithocam-end-effectors/SKILL.md) | tool library, JSON end-effector files |
| [lithocam-model](skills/lithocam-model/SKILL.md) | model a part as a stack, select edges and faces by name |
| [lithocam-operations](skills/lithocam-operations/SKILL.md) | milling, disc saw, diamond wire, statue steps |
| [lithocam-collision](skills/lithocam-collision/SKILL.md) | collision model, verification, replay |
| [lithocam-posts](skills/lithocam-posts/SKILL.md) | dialects, plug-in posts, controller profiles, dry run |
| [lithocam-performance](skills/lithocam-performance/SKILL.md) | GPU and CPU switches, profiling |
| [lithocam-troubleshooting](skills/lithocam-troubleshooting/SKILL.md) | refusal to fix |

Small or local models: paste [skills/CONTEXT_SMALL.md](skills/CONTEXT_SMALL.md) as the system prompt and follow
[skills/RECIPES.md](skills/RECIPES.md). The full guide is [docs/AGENTS_SKILLS.md](docs/AGENTS_SKILLS.md).

## Rules for every agent

1. Collisions stay on. Never pass an `allow_*` flag to make a program post. A refusal is an input to fix.
2. Post only through `Session.post` (the studio's Post uses the same gate). The read-back must PASS.
3. Simulation only. Never send a program to a controller or a robot.
4. A clean result is not proof of clearance. The owner checks the simulation by eye in the studio.
5. Ask for facts only the owner has: masses, the KUKA controller generation, controller line limits, cell sizes.
   Never fill them in.
6. Run one timed or heavy job at a time.

Humans and agents follow the same contribution rules: `CONTRIBUTING.md` (safety rules, the planted-fault proof for
every fix, commit rules).

## Build and test

```text
# Python, from the repo root
set PYTHONPATH=python/src            (PowerShell: $env:PYTHONPATH="python/src"; bash: export PYTHONPATH=python/src)
python skills/lithocam-check/scripts/lc_check.py env
python skills/tools/check_skills.py               # every skill and every example
python -m pytest python/tests -q                  # the test suite
```

The C++ core is built from `bindings/` (see bindings/README.md). `LITHOCAM_CORE` names its folder when it is not
in `build_py/Release`.
