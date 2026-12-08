# Twisted column on a turntable, KUKA KR 120 + lighter truss bow (wire saw)

Station file: `examples/studio/wire_twisted_column_kr120.lcs.json`
Media files in this folder (pending owner visual check): `overview.png`, `cut.gif`

## Summary numbers

- Part: `twisted_column` (`examples/data/wire_pipeline/twisted_column.stl` and `twisted_column_ruled.json`)
- Wireplan face groups in B-rep adjacency: `3` (G0 faces [0, 5, 2, 4], G1 faces [1], G2 faces [3])
- Planned robot wire cuts: `5` (`0` planning errors, `0` unreachable or colliding samples, Tesseract checked)
- End effector: `bow_saw_truss_kr120` (`846.0 mm` wire span, `81.96 kg` CAD mass including `24.0 kg` EXAMPLE motor; the bow built with its stiffness check: see the file's mass.source)
- Load check on `KUKA KR 120 R2500 pro` (KUKA Spez KR QUANTEC pro V13 (31.03.2026), pp. 41-48; datasheet 0000-182-735 V12.1 (23.09.2022)): direct PASS (`81.96 kg` at `Lz 355.9 mm`, `Lxy 109.0 mm`; diagram allows `110.0` kg; worst use `74.5%`, margin `25.5%`); with the `40 kg` EXAMPLE changer REFUSED (KUKA KR 120 R2500 pro: payload 121.96 kg exceeds rated payload 120.00 kg (rated 120.0 kg)). Curves read off the maker's figure: +/-5 % reading uncertainty, not subtracted. Inertia: not checked: verify with KUKA Load
- The other KR120 bow `bow_saw_truss_v3` (`98.11 kg`): direct PASS (margin `1.9%`).
- Estimated total cutting time at `60 mm/min` (EXAMPLE feed): `3833.6 s` (`63.89 min`) over `3833.6 mm` TCP cut travel
- Simulation-only post (`KRL`, `501` lines): `joint targets: PASS (310 motions); Cartesian targets: PASS (286 checked against the plan and forward kinematics)`

## Per-cut table

| Cut | Segment | Table angle (deg) | Bow wire span (mm) | Stone contact (mm) | Cut travel (mm) | Time at 60 mm/min EXAMPLE (s) |
|---|---|---|---|---|---|---|
| 1 | Wire: twisted side face 0 (EXAMPLE feed) face 0 | -10.0 | 846.0 | 0 to 431 | 911.4 | 911.4 |
| 2 | Wire: twisted side faces 1 to 3 (EXAMPLE feed) face 1 | 241.0 | 846.0 | 0 to 431 | 782.4 | 782.4 |
| 3 | Wire: twisted side faces 1 to 3 (EXAMPLE feed) face 2 | 151.0 | 846.0 | 0 to 431 | 782.4 | 782.4 |
| 4 | Wire: twisted side faces 1 to 3 (EXAMPLE feed) face 3 | 61.0 | 846.0 | 0 to 431 | 782.4 | 782.4 |
| 5 | Wire: top face 5 (EXAMPLE feed) face 5 | 0.0 | 846.0 | 0 to 471 | 575.0 | 575.0 |

## Swept and collision verdicts

- Collision checks (Tesseract: arm, bow, turntable and part; discrete and swept): PASS (`0` samples not solved or colliding, `0` errors)
- Park pose (`[0.0, -130.0, 80.0, 0.0, 50.0, 0.0]` deg): untwisted dress pack (`J4 = 0 deg, J6 = 0 deg`) and retracted clear of stock
- Wire-and-bow to stock box clearance (station setting `25 mm` EXAMPLE): PASS: least `25.59 mm` at the samples (wire on non-cutting moves `30.0 mm`, bow on non-cutting moves `27.05 mm`, bow while cutting `25.59 mm`); every move between two samples is proven at or above the setting by the swept check (studio.wire_guard); `50` linear approach/retract `movel` blocks with the wire motor off
- Voxel stock simulation (`16 mm` grid): removed `11.80 dm3` of stone cleanly along the rulings

## Refusals and reasons

- Machine post (`Session.post` without `cable_sim_only`): refused because `cable_allowance` is intentionally left empty (`null`); `Session.post(..., cable_sim_only=True)` writes `SIMULATION ONLY - NOT FOR MACHINING`.
- Face 4 (bottom at `z = 0 mm`): skipped on the turntable (`wire face 4 faces down onto the table; cut it before the part is set down`).
