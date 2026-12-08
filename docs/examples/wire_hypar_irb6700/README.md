# Hypar saddle on a turntable, ABB IRB 6700 + v3 truss bow (wire saw)

Station file: `examples/studio/wire_hypar_irb6700.lcs.json`
Media files in this folder (pending owner visual check): `overview.png`, `cut.gif`

## Summary numbers

- Part: `hypar_block` (`examples/data/wire_pipeline/hypar_block.stl` and `hypar_block_ruled.json`)
- Wireplan face groups in B-rep adjacency: `2` (G0 faces [1, 0, 3], G1 faces [4, 2, 5])
- Planned robot wire cuts: `1` (`0` planning errors, `0` unreachable or colliding samples, Tesseract checked)
- End effector: `bow_saw_truss_v3` (`1210.3 mm` wire span, `98.11 kg` CAD mass including `24.0 kg` EXAMPLE motor; CAD model of the v3 aluminium-truss diamond-wire bow saw, variant w120_t20 (all geometry and motor values EXAMPLE; 1210.)
- Load check on `ABB IRB 6700-200/2.60` (ABB 3HAC044265-001 Rev Z (Product specification IRB 6700, IRC5), pp. 14, 48, 55, 73, 75, 78, 81): direct PASS (`98.11 kg` at `Lz 426.3 mm`, `Lxy 112.6 mm`; diagram allows `130.0` kg; worst use `75.5%`, margin `24.5%`); with the `40 kg` EXAMPLE changer PASS. Curves read off the maker's figure: +/-5 % reading uncertainty, not subtracted. Inertia: checked against the maker's Ja5/Ja6 limits
- Estimated total cutting time at `60 mm/min` (EXAMPLE feed): `850.1 s` (`14.17 min`) over `850.1 mm` TCP cut travel
- Simulation-only post (`RAPID`, `106` lines): `joint targets: PASS (42 motions); Cartesian targets: PASS (39 checked against the plan and forward kinematics)`

## Per-cut table

| Cut | Segment | Table angle (deg) | Bow wire span (mm) | Stone contact (mm) | Cut travel (mm) | Time at 60 mm/min EXAMPLE (s) |
|---|---|---|---|---|---|---|
| 1 | Wire: hypar saddle (face 2, EXAMPLE feed) face 2 | 0.0 | 1210.3 | 0 to 304 | 850.1 | 850.1 |

## Swept and collision verdicts

- Collision checks (Tesseract: arm, bow, turntable and part; discrete and swept): PASS (`0` samples not solved or colliding, `0` errors)
- Park pose (`[0.0, -50.0, 25.0, 0.0, 25.0, 0.0]` deg): untwisted dress pack (`J4 = 0 deg, J6 = 0 deg`) and retracted clear of stock
- Wire-and-bow to stock box clearance (station setting `25 mm` EXAMPLE): PASS: least `29.1 mm` at the samples (wire on non-cutting moves `29.1 mm`, bow on non-cutting moves `299.66 mm`, bow while cutting `287.86 mm`); every move between two samples is proven at or above the setting by the swept check (studio.wire_guard); `10` linear approach/retract `movel` blocks with the wire motor off
- Voxel stock simulation (`10 mm` grid): removed `0.85 dm3` of stone cleanly along the rulings

## Refusals and reasons

- Machine post (`Session.post` without `cable_sim_only`): refused because `cable_allowance` is intentionally left empty (`null`); `Session.post(..., cable_sim_only=True)` writes `SIMULATION ONLY - NOT FOR MACHINING`.
- Face 0 (bottom at `z = 0 mm`): faces onto the turntable; pre-sawn before mounting.
- Faces 1, 3, 4, 5 (planar vertical walls of the `400 x 300 mm` block): pre-sawn EXAMPLE blank; vertical rulings down to `z = 0 mm` would put the lower bow pulley below the table plane (`z < 0 mm`).
