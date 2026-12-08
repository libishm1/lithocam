# 5-axis gantry wire saw (hypar_block)

Script: `examples/wiresaw_hypar_column_gantry.py --part hypar_block`
Machine: `examples/wiresaw_machines/example_gantry_xyuvc.json` (`PLACEHOLDER`, layout `xyuvc`, `4000 mm` carriage spacing, `+-20 deg` tilt, `+-8 deg` yaw)
Media files in this folder (pending owner visual check): `overview.png`, `cut.gif`

## Summary numbers

- Part: `hypar_block` (`examples/data/wire_pipeline/hypar_block.stl` and `hypar_block_ruled.json`)
- Wireplan face groups in B-rep adjacency: `2` (G0 faces [1, 0, 3], G1 faces [4, 2, 5])
- Planned gantry sweeps: `1` (faces `[2]`, `0` refusals on the planned sweep)
- Table angle: `0 deg`
- Wire length per cut between wheels: `4000.0 to 4256.4 mm`
- Max wire tilt / yaw in cut: `19.99 deg` (limit `20 deg`) / `0.00 deg` (limit `8 deg`)
- Chord-sag clearance to finished part between rulings: `4.102 mm` (reported, not compensated)
- Estimated cutting time at `60 mm/min` (EXAMPLE feed): `433.8 s` over `433.8 mm` cut travel
- Posted G-code (`35` lines) read-back: `PASS every block is the plan's; 25 motion blocks; 11 rows of 1 sweeps read back through the chain: wire ends within 0.000535 mm of the plan and 0.000516 mm of the planned rulings (tolerance 0.002 mm)`

## Swept-volume and rapid verdicts

- Cut sweep hull check (wire band + wheel carriages + fixture + stone): `PASS`
- Approach and retract rapids to park (`plan_transit`): `PASS` (proven clear for any axis interpolation in each block)

## Refusals and reasons on other faces

The hyperbolic paraboloid saddle cut (face 2) passes every check (`0` refusals). The vertical-ruling side faces of the B-rep report exceed this horizontal-wire gantry's `20 deg` wire-tilt limit and are pre-sawn on the `400 x 300 x 250 mm` EXAMPLE block:

- Face 1: `wire_tilt_limit` (row 0 of group 0 runs square to the wire depth at table angle 0: the wire cannot span it)
- Face 3: `wire_tilt_limit` (row 0 of group 0 runs square to the wire depth at table angle 0: the wire cannot span it)
- Face 4: `wire_tilt_limit` (group 0 at table angle 0: wire tilt 72.69 degrees at row 5 exceeds the machine limit 20)
- Face 5: `wire_tilt_limit` (group 0 at table angle 0: wire tilt 71.57 degrees at row 6 exceeds the machine limit 20)
