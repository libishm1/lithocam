# Twisted column on a turntable, ABB IRB 6700 + v3 truss bow (wire saw)

Station file: `examples/studio/wire_twisted_column_irb6700.lcs.json`
Media files in this folder (pending owner visual check): `overview.png`, `cut.gif`

## Summary numbers

- Part: `twisted_column` (`examples/data/wire_pipeline/twisted_column.stl` and `twisted_column_ruled.json`)
- Wireplan face groups in B-rep adjacency: `3` (G0 faces [0, 5, 2, 4], G1 faces [1], G2 faces [3])
- Planned robot wire cuts: `5` (`0` planning errors, `0` unreachable or colliding samples, Tesseract checked)
- End effector: `bow_saw_truss_v3` (`1210.3 mm` wire span, `98.11 kg` CAD mass including `24.0 kg` EXAMPLE motor; CAD model of the v3 aluminium-truss diamond-wire bow saw, variant w120_t20 (all geometry and motor values EXAMPLE; 1210.)
- Load check on `ABB IRB 6700-200/2.60` (ABB 3HAC044265-001 Rev Z (Product specification IRB 6700, IRC5), pp. 14, 48, 55, 73, 75, 78, 81): direct PASS (`98.11 kg` at `Lz 426.3 mm`, `Lxy 112.6 mm`; diagram allows `130.0` kg; worst use `75.5%`, margin `24.5%`); with the `40 kg` EXAMPLE changer PASS. Curves read off the maker's figure: +/-5 % reading uncertainty, not subtracted. Inertia: checked against the maker's Ja5/Ja6 limits
- Estimated total cutting time at `60 mm/min` (EXAMPLE feed): `5382.9 s` (`89.71 min`) over `5382.9 mm` TCP cut travel
- Simulation-only post (`RAPID`, `477` lines): `joint targets: PASS (331 motions); Cartesian targets: PASS (303 checked against the plan and forward kinematics)`

## Per-cut table

| Cut | Segment | Table angle (deg) | Bow wire span (mm) | Stone contact (mm) | Cut travel (mm) | Time at 60 mm/min EXAMPLE (s) |
|---|---|---|---|---|---|---|
| 1 | Wire: twisted side faces 0 to 3 (EXAMPLE feed) face 0 | 333.7 | 1210.3 | 0 to 502 | 1191.0 | 1191.0 |
| 2 | Wire: twisted side faces 0 to 3 (EXAMPLE feed) face 1 | 243.7 | 1210.3 | 0 to 510 | 1150.6 | 1150.6 |
| 3 | Wire: twisted side faces 0 to 3 (EXAMPLE feed) face 2 | 153.7 | 1210.3 | 0 to 510 | 1150.6 | 1150.6 |
| 4 | Wire: twisted side faces 0 to 3 (EXAMPLE feed) face 3 | 63.7 | 1210.3 | 0 to 510 | 1150.6 | 1150.6 |
| 5 | Wire: top face 5 (EXAMPLE feed) face 5 | 0.0 | 1210.3 | 0 to 557 | 740.1 | 740.1 |

## Swept and collision verdicts

- Collision checks (Tesseract: arm, bow, turntable and part; discrete and swept): PASS (`0` samples not solved or colliding, `0` errors)
- Park pose (`[0.0, -45.0, 20.0, 0.0, 25.0, 0.0]` deg): untwisted dress pack (`J4 = 0 deg, J6 = 0 deg`) and retracted clear of stock
- Wire-and-bow to stock box clearance (station setting `25 mm` EXAMPLE): PASS: least `28.13 mm` at the samples (wire on non-cutting moves `30.0 mm`, bow on non-cutting moves `28.13 mm`, bow while cutting `111.51 mm`); every move between two samples is proven at or above the setting by the swept check (studio.wire_guard); `29` linear approach/retract `movel` blocks with the wire motor off
- Voxel stock simulation (`16 mm` grid): removed `15.40 dm3` of stone cleanly along the rulings

## Refusals and reasons

- Machine post (`Session.post` without `cable_sim_only`): refused because `cable_allowance` is intentionally left empty (`null`); `Session.post(..., cable_sim_only=True)` writes `SIMULATION ONLY - NOT FOR MACHINING`.
- Face 4 (bottom at `z = 0 mm`): skipped on the turntable (`wire face 4 faces down onto the table; cut it before the part is set down`).
