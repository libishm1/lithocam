# Hypar saddle on a turntable, KUKA KR 120 + lighter truss bow (wire saw)

Station file: `examples/studio/wire_hypar_kr120.lcs.json`
Media files in this folder (pending owner visual check): `overview.png`, `cut.gif`

## Summary numbers

- Part: `hypar_block` (`examples/data/wire_pipeline/hypar_block.stl` and `hypar_block_ruled.json`)
- Wireplan face groups in B-rep adjacency: `2` (G0 faces [1, 0, 3], G1 faces [4, 2, 5])
- Planned robot wire cuts: `1` (`0` planning errors, `0` unreachable or colliding samples, Tesseract checked)
- End effector: `bow_saw_truss_kr120` (`846.0 mm` wire span, `81.96 kg` CAD mass including `24.0 kg` EXAMPLE motor; the bow built with its stiffness check: see the file's mass.source)
- Load check on `KUKA KR 120 R2500 pro` (KUKA Spez KR QUANTEC pro V13 (31.03.2026), pp. 41-48; datasheet 0000-182-735 V12.1 (23.09.2022)): direct PASS (`81.96 kg` at `Lz 355.9 mm`, `Lxy 109.0 mm`; diagram allows `110.0` kg; worst use `74.5%`, margin `25.5%`); with the `40 kg` EXAMPLE changer REFUSED (KUKA KR 120 R2500 pro: payload 121.96 kg exceeds rated payload 120.00 kg (rated 120.0 kg)). Curves read off the maker's figure: +/-5 % reading uncertainty, not subtracted. Inertia: not checked: verify with KUKA Load
- The other KR120 bow `bow_saw_truss_v3` (`98.11 kg`): direct PASS (margin `1.9%`).
- Estimated total cutting time at `60 mm/min` (EXAMPLE feed): `725.8 s` (`12.10 min`) over `725.8 mm` TCP cut travel
- Simulation-only post (`KRL`, `122` lines): `joint targets: PASS (40 motions); Cartesian targets: PASS (37 checked against the plan and forward kinematics)`

## Per-cut table

| Cut | Segment | Table angle (deg) | Bow wire span (mm) | Stone contact (mm) | Cut travel (mm) | Time at 60 mm/min EXAMPLE (s) |
|---|---|---|---|---|---|---|
| 1 | Wire: hypar saddle (face 2, EXAMPLE feed) face 2 | 0.0 | 846.0 | 0 to 304 | 725.8 | 725.8 |

## Swept and collision verdicts

- Collision checks (Tesseract: arm, bow, turntable and part; discrete and swept): PASS (`0` samples not solved or colliding, `0` errors)
- Park pose (`[0.0, -130.0, 80.0, 0.0, 50.0, 0.0]` deg): untwisted dress pack (`J4 = 0 deg, J6 = 0 deg`) and retracted clear of stock
- Wire-and-bow to stock box clearance (station setting `25 mm` EXAMPLE): PASS: least `30.0 mm` at the samples (wire on non-cutting moves `30.0 mm`, bow on non-cutting moves `126.52 mm`, bow while cutting `112.75 mm`); every move between two samples is proven at or above the setting by the swept check (studio.wire_guard); `11` linear approach/retract `movel` blocks with the wire motor off
- Voxel stock simulation (`10 mm` grid): removed `0.84 dm3` of stone cleanly along the rulings

## Refusals and reasons

- Machine post (`Session.post` without `cable_sim_only`): refused because `cable_allowance` is intentionally left empty (`null`); `Session.post(..., cable_sim_only=True)` writes `SIMULATION ONLY - NOT FOR MACHINING`.
- Face 0 (bottom at `z = 0 mm`): faces onto the turntable; pre-sawn before mounting.
- Faces 1, 3, 4, 5 (planar vertical walls of the `400 x 300 mm` block): pre-sawn EXAMPLE blank; vertical rulings down to `z = 0 mm` would put the lower bow pulley below the table plane (`z < 0 mm`).
