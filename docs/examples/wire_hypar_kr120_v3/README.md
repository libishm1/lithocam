# Hypar saddle on a turntable, KUKA KR 120 + bow v3 truss (wire saw, payload check variant)

Station file: `examples/studio/wire_hypar_kr120_v3.lcs.json`
Media files in this folder (pending owner visual check): `overview.png`, `cut.gif`

## Summary numbers

- Part: `hypar_block` (`examples/data/wire_pipeline/hypar_block.stl` and `hypar_block_ruled.json`)
- Wireplan face groups in B-rep adjacency: `2` (G0 faces [1, 0, 3], G1 faces [4, 2, 5])
- Planned robot wire cuts: `1` (`0` planning errors, `0` unreachable or colliding samples, Tesseract checked)
- End effector: `bow_saw_truss_v3` (`1210.3 mm` wire span, `98.11 kg` CAD mass including `24.0 kg` EXAMPLE motor; CAD model of the v3 aluminium-truss diamond-wire bow saw, variant w120_t20 (all geometry and motor values EXAMPLE; 1210.)
- Load check on `KUKA KR 120 R2500 pro` (KUKA Spez KR QUANTEC pro V13 (31.03.2026), pp. 41-48; datasheet 0000-182-735 V12.1 (23.09.2022)): direct PASS (`98.11 kg` at `Lz 426.3 mm`, `Lxy 112.6 mm`; diagram allows `100.0` kg; worst use `98.1%`, margin `1.9%`); with the `40 kg` EXAMPLE changer REFUSED (KUKA KR 120 R2500 pro: payload 138.11 kg exceeds rated payload 120.00 kg (rated 120.0 kg)). Curves read off the maker's figure: +/-5 % reading uncertainty, not subtracted. Inertia: not checked: verify with KUKA Load
- The other KR120 bow `bow_saw_truss_kr120` (`81.96 kg`): direct PASS (margin `25.5%`).
- Estimated total cutting time at `60 mm/min` (EXAMPLE feed): `854.1 s` (`14.24 min`) over `854.1 mm` TCP cut travel
- Simulation-only post (`KRL`, `121` lines): `joint targets: PASS (39 motions); Cartesian targets: PASS (36 checked against the plan and forward kinematics)`

## Per-cut table

| Cut | Segment | Table angle (deg) | Bow wire span (mm) | Stone contact (mm) | Cut travel (mm) | Time at 60 mm/min EXAMPLE (s) |
|---|---|---|---|---|---|---|
| 1 | Wire: hypar saddle (face 2, EXAMPLE feed) face 2 | 0.0 | 1210.3 | 0 to 304 | 854.1 | 854.1 |

## Swept and collision verdicts

- Collision checks (Tesseract: arm, bow, turntable and part; discrete and swept): PASS (`0` samples not solved or colliding, `0` errors)
- Park pose (`[0.0, -130.0, 80.0, 0.0, 50.0, 0.0]` deg): untwisted dress pack (`J4 = 0 deg, J6 = 0 deg`) and retracted clear of stock
- Wire-and-bow to stock box clearance (station setting `25 mm` EXAMPLE): PASS: least `29.83 mm` at the samples (wire on non-cutting moves `29.83 mm`, bow on non-cutting moves `297.77 mm`, bow while cutting `289.37 mm`); every move between two samples is proven at or above the setting by the swept check (studio.wire_guard); `8` linear approach/retract `movel` blocks with the wire motor off
- Voxel stock simulation (`10 mm` grid): removed `0.85 dm3` of stone cleanly along the rulings

## Refusals and reasons

- Machine post (`Session.post` without `cable_sim_only`): refused because `cable_allowance` is intentionally left empty (`null`); `Session.post(..., cable_sim_only=True)` writes `SIMULATION ONLY - NOT FOR MACHINING`.
- Face 0 (bottom at `z = 0 mm`): faces onto the turntable; pre-sawn before mounting.
- Faces 1, 3, 4, 5 (planar vertical walls of the `400 x 300 mm` block): pre-sawn EXAMPLE blank; vertical rulings down to `z = 0 mm` would put the lower bow pulley below the table plane (`z < 0 mm`).
