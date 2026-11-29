# Pneumatic chiselling

A pneumatic chisel on the robot dresses stone the way a mason does by hand: a point (punch), a tooth (claw) or a
flat chisel struck at an angle to the surface. lithocam plans the strokes over a surface, posts them for the robot,
and removes the swept chisel from the voxel stock stroke by stroke. Robotic carving with pneumatic chisels has been
shown by Shaked, Bar-Sinai and Sprecher 2021 (Automation in Construction 129, doi 10.1016/j.autcon.2021.103809) and
by the AROSU project (Steinhagen et al. 2016, doi 10.1007/978-3-319-26378-6_9).

| Piece | Where |
|---|---|
| Chisel shapes, strokes, layout, moves, removal | `python/src/lithocam/chisel.py` |
| Removal of one chisel move on the SDF stock | `SdfStock.cut_chisel` (`lithocam/sdfstock.py`) |
| Studio step `chisel`, tool helper `chisel_tool` | `studio/draw_ops.py`, catalogue in `studio/draw_steps.py` |
| Stock simulation of a program | `studio/process.py` (`tool_model` for a chisel, `cut_step` kind `chisel`) |
| End effectors | `ur10e_chisel_example`, `kr120_chisel_example` (`studio/spindles.py`), example sizes |
| Example | `examples/chisel_texture.py` |
| Tests | `python/tests/test_chisel.py`, `python/tests/test_draw_studio.py` |

## Chisels

The tool library already has the kind `chisel` (operations carve, texture). Its fields carry the shape:
`profile` point / tooth / flat, `kerf` = edge width, `flutes` = teeth, `tip_angle` = included wedge or point angle,
`flute_length` = cutting length. Missing values take the `EXAMPLE_*` values of `lithocam.chisel` and the source
says "example".

| Kind | Solid (axis from the tip to the holder) |
|---|---|
| point | cone of half angle `half_angle_deg` about the axis |
| flat | wedge: edge `width` mm along the blade direction, faces at +-`half_angle_deg` from the axis |
| tooth | the flat wedge cut into `teeth` teeth, tooth and gap of equal width, a tooth at each end |

Distances in the solid are plane-distance bounds (exact on the faces, conservative off them), enough for the
narrow-band stock.

## A stroke

The chisel leans toward the stroke direction t at the attack angle between its axis and the surface:
axis = -cos(attack) t + sin(attack) n. The tip enters at the stroke start, goes down at the attack angle until it is
`depth` below the surface (a ramp of depth / tan(attack) along the surface), follows the surface at that depth to
the stroke end, and backs out along its axis until it is `lift` mm clear. The blade lies across the stroke
(n x t). Moves: rapid to the approach point on the axis, plunge to the contact point, feeds along the tip path,
rapid out along the axis; links rise over the surface (height grid) or to the clearance plane.

Strokes over a region: rows `spacing` mm apart across the stroke direction, strokes `length` mm long with `gap`
between them, every second row shifted by half a pitch, laid out in the plane of the surface's conformal map
(docs/DRAWING.md) and mapped back, so the pattern follows a curved surface.

Blade direction on the robot. The posted pose fixes the spin about the tool axis; spin 0 puts the tool x axis
along the work x axis (projected). The stock simulation takes the blade along the tool x axis of the solved pose,
so it cuts what the robot would do. The `chisel` step tries one spin (spin 0) by default, and strokes along the
work y axis (direction 90 deg) then keep a flat or tooth blade across the stroke; the step warns when a flat or
tooth chisel runs in another direction. A point chisel is round and needs no care.

## Removal and forces

Removal: the chisel solid is swept along each feed move (poses sampled at spacing <= cell / 2) and subtracted from
the SDF stock; the removed volume is recorded per move (`process.simulate_stock`). This is a geometric bound of
a chip. In stone the chip breaks out along fractures the sweep does not predict (Steinhagen and Kuhlenkoetter 2015,
doi 10.13154/icscm.3.2015.61-71, study the removal mechanism).

Checks (`tests/test_chisel.py`, 0.5 mm voxels): a flat stroke removes width x depth x (length - ramp / 2) within
5 %; a tooth chisel removes its tooth fraction n / (2n - 1) of the flat within 0.08; a point removes less than a
tooth; a deeper stroke removes more. In the studio test the robot-pose simulation of a flat chisel program matches
the per-stroke formula within 25 %.

Forces and energies are not computed: no sourced impact force, blow energy or specific energy for chiselling is in
lithocam. The process check (`studio/process.py`) skips the chisel cuts for forces; the air valve is posted as a
comment (no cell I/O output is defined for it yet); there is no water.

## Studio step `chisel`

Parameters: chisel (tool / point / tooth / flat), blade width, teeth, half wedge angle, stroke length, row
spacing, gap, stroke direction, stagger, attack angle, depth, retract, sample spacing, margin, region, faces up
within, links, feed (required; no sourced chiselling feed), spins (1). `draw_ops.REPORTS["chisel"]` gives the
strokes laid out, mapped and off the surface, the chisel used and its source, the map summary and the warning.

## Example

`python examples/chisel_texture.py` lays point-chisel strokes over a 400 x 300 mm slab (rows 10 mm, strokes 20 mm,
gaps 6 mm, attack 30 deg, depth 2 mm; all example values), expands and posts for the UR10e and the KR120 with the
joint read-back, cuts the voxel stock (1 mm) along the solved robot poses and compares the removed volume with the
planned geometry. Renders of the stock at four moments go to the output folder.

Run of 2026-11-14: 278 strokes laid out, 278 on the surface; UR10e 4567 samples and KR120 4542 samples, 0
unreachable, largest joint step 2.0 deg; URScript and KRL posted with the read-back equal. The voxel stock (1 mm)
cut along the solved robot poses lost 22 849 mm3 (UR10e) and 22 853 mm3 (KR120); the planned strokes cut directly
remove 22 837 mm3 (82.1 mm3 per stroke), a difference of 0.1 %.

## Limits

- Geometric removal only; no fracture, chip size or surface roughness model.
- No forces, blow energy or hammer frequency (no sourced constants).
- The attack angle and depth are constant along a stroke; a mason's varying angle is not modelled.
