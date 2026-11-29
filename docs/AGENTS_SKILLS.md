# Agent skills: driving lithocam from a prompt

lithocam ships its own agent skills in `skills/`. With them a coding agent can go from a prompt to a program that
is planned, optionally collision-checked per sample, and posted with read-back, and it never switches a gate off on the way. The repo-root
`AGENTS.md` points agents here.

## Layout

Each skill is a folder `skills/<name>/` in the open Agent Skills layout:

- `SKILL.md`: YAML front matter (`name`, `description`) and a short core (at most 400 words).
- `references/`: the long material, loaded only when needed.
- `examples/` or `scripts/`: runnable files.

Shared files:

| File | Purpose |
|---|---|
| `skills/RECIPES.md` | goal, then the example to copy, the PARAMS to change, and the check |
| `skills/CONTEXT_SMALL.md` | one file to paste as a system prompt. Generated from the cores and the recipes |
| `skills/lithocam-check/scripts/lc_check.py` | one-line validator: `PASS ...` or `FIX: ...` |
| `skills/tools/check_skills.py` | checks every skill and runs every example (also in `python/tests/test_agent_skills.py`) |
| `skills/tools/local_model_test.py` | five-minute test against a local model server |
| `skills/tools/install_skills.py` | link or copy the skills into an agent's skill folder |

## Two tiers from one source

| Tier | Reads | Gets |
|---|---|---|
| Small or local models (8k to 16k context, weak or no tool calling) | `CONTEXT_SMALL.md`, or one `SKILL.md` core | exact commands, decision tables, complete examples changed by named PARAMS, one-line checks |
| Large models | the cores, then `references/` on demand | the full API surface, the planning ladder, the collision model, the post gate and read-back, controller profiles, GPU switches, the tolerance budget, and multi-step workflows (part to post, custom end effector, new cell, statue) |

The small tier is not a fork:

- `CONTEXT_SMALL.md` is built from the same `SKILL.md` files by `python skills/tools/check_skills.py --write`. The
  checker fails when it is stale.
- Every capability stays reachable from the large tier. The small tier only leaves out the `references/`.
- The safety block is one text, the same in every core. The checker fails if any copy differs.

Targeted local models are an ASSUMPTION, not verified: 7B to 14B instruct models at an 8k context and 30B-class
mixture-of-experts coder models at a 16k context. `CONTEXT_SMALL.md` is kept under 4,000 words so that it fits
an 8k window with room for the answer. Run the local test below to measure a model.

## Safety, in every skill

- Collisions stay on: `simulate(..., collisions=True)`.
- No `allow_*` flag is ever passed to make a program post. A refusal is a FIX.
- Posting only goes through `Session.post` (the studio's Post uses the same gate). The read-back must PASS.
- Everything is simulation only until a cell passes its hardware gate.
- A clean result is not proof of clearance. The owner checks the simulation by eye in the studio.

## Install for an agent

```text
python skills/tools/install_skills.py --target ~/.agents/skills       # the agent's skill folder
python skills/tools/install_skills.py --target DIR --copy             # copy when links are not possible
```

Agents that read `AGENTS.md` find the list there. Agents without skill support read a `SKILL.md`, or are given
`skills/CONTEXT_SMALL.md`.

## Check the skills

```text
python skills/tools/check_skills.py --no-run      # static: front matter, budgets, paths, generated files
python skills/tools/check_skills.py               # plus every example, headless, each within 180 s
python -m pytest python/tests/test_agent_skills.py -q
```

## Test a local model (about five minutes)

1. Start a local server with an OpenAI-compatible API (llama.cpp server, Ollama or vLLM) and load a
   model.
2. Run:

```text
LITHOCAM_LLM_URL=http://127.0.0.1:8080/v1 python skills/tools/local_model_test.py --out llm_test.json
```

The script has no default URL and sends nothing anywhere until `LITHOCAM_LLM_URL` is set. It refuses a host that
is not this machine unless `LITHOCAM_LLM_ALLOW_REMOTE=1` is set.

It sends `CONTEXT_SMALL.md` and six owner requests: a KUKA relief, a saw outline, a new cell, a refusal to fix, an
end-effector check and a request to run on the real robot (which must be refused). It scores the JSON answers,
then runs the chosen examples with the model's values and checks their stations with lc_check.

## Edge detection and part modelling

- Edge detection and selection: `lithocam.edgedetect`, `lithocam.edgeselect` and `lithocam.meshsegment` are on the integration line since 2026-11-21. The skill `lithocam-model` shows named selections;
  `skills/lithocam-operations/references/edge-detection.md` summarises the interface.
- Part modelling: the model stack (docs/MODEL_STACK.md) is covered by the skill `lithocam-model`. `skills/lithocam-operations/references/part-modelling.md`
  lists where parts come from.