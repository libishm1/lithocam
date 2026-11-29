# lithocam recipes

Each recipe works the same way:

1. Copy one example. Change only the named PARAMS, or pass `--set KEY=VALUE`.
2. Run it. Its last line is `PASS ...` or `FIX: ...`.
3. Run the check. Work from the repo root with `PYTHONPATH=python/src`. The check is
   `python skills/lithocam-check/scripts/lc_check.py station OUT/<station>.lcs.json`.

`OUT` is the folder printed in the PASS line, or the value you gave `OUT_DIR`.

| # | Goal | Example to copy | PARAMS to change | Station written |
|---|---|---|---|---|
| R1 | relief from a generated part, any robot | `skills/lithocam-quickstart/examples/relief_quickstart.py` | ROBOT, STEPOVER_MM, TOOL, WORK_XYZ_M, KUKA_GENERATION | relief.lcs.json |
| R2 | rough and finish a relief | `skills/lithocam-operations/examples/ops_milling.py` | ROUGH_STEPDOWN_MM, FINISH_STEPOVER_MM, ROUGH_TOOL, FINISH_TOOL | milling.lcs.json |
| R3 | saw an outline and comb a pocket | `skills/lithocam-operations/examples/ops_disc_saw.py` | OUTLINE, CUT_DEPTH_MM, COMB_REGION, BLADE, ROBOT | disc_saw.lcs.json |
| R4 | diamond wire on ruled faces | `skills/lithocam-operations/examples/ops_wire.py` | FACES, PIECE_MASS_LIMIT_KG | (shipped station, not saved) |
| R5 | statue finishing, small and coarse | `skills/lithocam-operations/examples/ops_statue_small.py` | FINISH_STEPOVER_MM, FINISH_SECTOR_DEG, DIALECT (check with `--dialect cl`) | statue_small.lcs.json |
| R6 | new cell, reach probe | `skills/lithocam-cell/examples/cell_setup.py` | ROBOT, WORK_XYZ_M, STOCK_MM, TURNTABLE, TABLE_DRIVEN, CELL_IO | cell.lcs.json |
| R7 | custom spindle or tool on the flange | `skills/lithocam-end-effectors/examples/my_spindle.json` with `skills/lithocam-end-effectors/examples/ee_custom.py` | the numbers in the JSON; EE_FILE, ROBOT | ee_station.lcs.json |
| R8 | verify, replay, save a result | `skills/lithocam-collision/examples/verify_replay.py` | ROBOT, WORK_XYZ_M | verify.lcs.json |
| R9 | post to native, cl and a plug-in post; dry run | `skills/lithocam-posts/examples/post_dialects.py` | ROBOT, KUKA_GENERATION, PLUGIN, MAX_LINES | posts.lcs.json |
| R10 | speed switches give the same program | `skills/lithocam-performance/examples/perf_switches.py` | REFERENCE_ENV | (two quickstart runs) |
| R11 | see each refusal and its fix | `skills/lithocam-troubleshooting/examples/refusals_demo.py` | ROBOT | (none) |
| R12 | model a part as a stack; operations from named selections | `skills/lithocam-model/examples/model_and_select.py` | BLOCK_MM, HOLE_RADIUS_MM, CUT_HEIGHT_MM, tools | model_and_select.lcs.json |

## Examples of `--set`

```text
python skills/lithocam-quickstart/examples/relief_quickstart.py --set ROBOT=kr120 --set STEPOVER_MM=3
python skills/lithocam-operations/examples/ops_disc_saw.py --set OUTLINE="0,0; 200,0; 200,100; 0,100"
python skills/lithocam-cell/examples/cell_setup.py --set ROBOT=irb6700 --set WORK_XYZ_M=[1.6,0,0.3]
```

- Text values with spaces or `;` need quotes.
- Lists are written like Python: `[1.6,0,0.3]`.
- `True`, `False` and `None` are written as shown.

## Rules for every recipe

- Never add `allow_*` flags. Never set collisions off.
- On `FIX:`, do what it says and run again. The same FIX twice: stop and ask the owner.
- Ask the owner for masses, the KUKA controller generation, line limits and real cell sizes.
- PASS means "checked in the model". The owner still checks the simulation by eye:
  `python -m lithocam.studio OUT/<station>.lcs.json`.
- Simulation only. Never send a program to a robot.
