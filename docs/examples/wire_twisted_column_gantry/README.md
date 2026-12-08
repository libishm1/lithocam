# 5-axis gantry wire saw (twisted_column)

Script: `examples/wiresaw_hypar_column_gantry.py --part twisted_column`
Machine: `examples/wiresaw_machines/example_gantry_xyuvc.json` (`PLACEHOLDER`, EXAMPLE values, layout `xyuvc`, `4000 mm` carriage spacing, `+-20 deg` tilt, `+-8 deg` yaw)
Media files in this folder (pending owner visual check): `overview.png`, `cut.gif`

## Summary numbers

- Part: `twisted_column` (`examples/data/wire_pipeline/twisted_column.stl` and `twisted_column_ruled.json`)
- Wireplan face groups in B-rep adjacency: `3` (G0 faces [0, 5, 2, 4], G1 faces [1], G2 faces [3])
- Planned gantry sweeps: `1` (faces `[5]`, `0` refusals on the planned sweep)
- Table angle: `150 deg`
- Wire length per cut between wheels: `4000.0 to 4000.0 mm`
- Max wire tilt / yaw in cut: `0.00 deg` (limit `20 deg`) / `0.00 deg` (limit `8 deg`)
- Chord-sag clearance to finished part between rulings: `4.400 mm` (reported, not compensated)
- Estimated cutting time at `60 mm/min` (EXAMPLE feed): `917.9 s` over `917.9 mm` cut travel
- Posted G-code (`31` lines) read-back: `PASS every block is the plan's; 21 motion blocks; 7 rows of 1 sweeps read back through the chain: wire ends within 0.000333 mm of the plan and 0.000333 mm of the planned rulings (tolerance 0.002 mm)`

## Swept-volume and rapid verdicts

- Cut sweep hull check (wire band + wheel carriages + fixture + stone): `PASS`
- Approach and retract rapids to park (`plan_transit`): `PASS` (proven clear for any axis interpolation in each block)

## Refusals and reasons on other faces

The planar top trim cut (face 5 at `z = 900 mm`) passes every check (`0` refusals). The `30 deg` twisted side faces (faces 0..3) exceed the EXAMPLE gantry's `8 deg` wire-yaw limit when standing upright and its `20 deg` wire-tilt limit when laid along the rail (the 6-axis robot stations cut all four twisted side faces cleanly):

- Face 0 (`upright_on_table`, best C = `345 deg`): `wire_yaw_limit` (group 0 at table angle 345: wire yaw 13.40 degrees at row 0 exceeds the machine limit 8)
- Face 0 (`horizontal_along_rail`, best C = `30 deg`): `wire_tilt_limit` (group 0 at table angle 30: wire tilt 28.40 degrees at row 8 exceeds the machine limit 20)
- Face 1 (`upright_on_table`, best C = `75 deg`): `wire_yaw_limit` (group 0 at table angle 75: wire yaw 13.40 degrees at row 0 exceeds the machine limit 8)
- Face 1 (`horizontal_along_rail`, best C = `0 deg`): `wire_tilt_limit` (group 0 at table angle 0: wire tilt 88.40 degrees at row 0 exceeds the machine limit 20)
- Face 2 (`upright_on_table`, best C = `345 deg`): `wire_yaw_limit` (group 0 at table angle 345: wire yaw 13.40 degrees at row 0 exceeds the machine limit 8)
- Face 2 (`horizontal_along_rail`, best C = `0 deg`): `wire_tilt_limit` (group 0 at table angle 0: wire tilt 28.40 degrees at row 8 exceeds the machine limit 20)
- Face 3 (`upright_on_table`, best C = `255 deg`): `wire_yaw_limit` (group 0 at table angle 255: wire yaw 13.40 degrees at row 8 exceeds the machine limit 8)
- Face 3 (`horizontal_along_rail`, best C = `30 deg`): `wire_tilt_limit` (group 0 at table angle 30: wire tilt 88.40 degrees at row 0 exceeds the machine limit 20)

## The same part on the EXAMPLE wide-tilt machine (all faces cut)

Machine: `examples/wiresaw_machines/example_gantry_xyuvc_wide.json`: an EXAMPLE machine, not a product (every value
EXAMPLE; `+-35 deg` wire tilt, `+-8 deg` yaw, columns `2500 mm` apart). The 20 deg machine above stays
unchanged and keeps refusing the twisted faces. Here the column lies along the rail on an EXAMPLE cradle (axis
`700 mm` above the table top), turned about its own axis so each twisted face faces up in its own setup (an
operator re-clamps between setups); the top face is cut upright. Face 4 is the bottom the column stands on.
Media: `overview_wide.png`, `cut_wide.gif`.

| Face | Setup | Table C (deg) | Rows | Max tilt (deg) | Max yaw (deg) | G-code lines | Read-back |
|---|---|---|---|---|---|---|---|
| 0 | lying along the rail, face 0 up | 0 | 11 | 33.42 | 0.00 | 41 | PASS every block is the plan's; 31 motion blocks; 11 rows of 1 sweeps read back through the chain: wire ends within 0.000659 mm of the plan and 0.000652 mm of the planned rulings (tolerance 0.002 mm) |
| 1 | lying along the rail, face 1 up | 0 | 11 | 33.42 | 0.00 | 41 | PASS every block is the plan's; 31 motion blocks; 11 rows of 1 sweeps read back through the chain: wire ends within 0.000659 mm of the plan and 0.000652 mm of the planned rulings (tolerance 0.002 mm) |
| 2 | lying along the rail, face 2 up | 0 | 11 | 33.42 | 0.00 | 41 | PASS every block is the plan's; 31 motion blocks; 11 rows of 1 sweeps read back through the chain: wire ends within 0.000659 mm of the plan and 0.000652 mm of the planned rulings (tolerance 0.002 mm) |
| 3 | lying along the rail, face 3 up | 0 | 11 | 33.42 | 0.00 | 41 | PASS every block is the plan's; 31 motion blocks; 11 rows of 1 sweeps read back through the chain: wire ends within 0.000659 mm of the plan and 0.000652 mm of the planned rulings (tolerance 0.002 mm) |
| 5 | upright on the table, C 150 deg | 150 | 7 | 0.00 | 0.00 | 37 | PASS every block is the plan's; 27 motion blocks; 7 rows of 1 sweeps read back through the chain: wire ends within 0.000333 mm of the plan and 0.000333 mm of the planned rulings (tolerance 0.002 mm) |
