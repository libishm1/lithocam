# Robot printing: pellet plastic, clay, earth and concrete

lithocam prints with an extruder on the robot flange by two routes:

1. **Slicer G-code to robot motion** (`print_gcode`): the `.gcode` or `.gcode.3mf` of a desktop slicer, or a
   concrete printer's `.ngc` with the extrusion on the A axis, read and posted as robot motion.
2. **lithocam's own robot slicer**: planar layers (`print_planar`), a spiral vase with no seam (`print_spiral`),
   and curved top layers with a tilted nozzle (`print_nonplanar`).

Robots: UR10e (URScript), KUKA KR120 R2500 PRO (KRL), ABB IRB 6700-200/2.60 (RAPID). Like every lithocam robot
program, the posts are for simulation (URSim, KUKA.OfficeLite, RobotStudio) until a cell passes its hardware gate.

Code: `python/src/lithocam/printing/` (gcode, geom, slicer, extrusion, deposit, buildability, materials, render)
and `python/src/lithocam/studio/print_ops.py` (the studio steps). Tests: `python/tests/test_printing.py`.

## Extruders and the cell

The printing end effectors are spindle presets (`studio/spindles.py`) whose TCP is the nozzle tip and whose
nose is the nozzle. Every size and mass is an **example** to replace with the extruder's datasheet:

| Preset | Nozzle | Mass | Use |
|---|---|---|---|
| `ur10e_pellet_extruder` | 4 mm | 6 kg | pellet screw extruder on the UR10e |
| `ur10e_concrete_nozzle` | 50 mm bore | 4 kg + the mortar in the head | concrete; pump and hose off the robot |
| `kr120_clay_extruder` | 10 mm | 35 kg | clay ram/screw extruder on the KR120 |
| `irb6700_clay_extruder` | 10 mm | 35 kg | the same on the IRB 6700 |

The extruder is drawn and collision-checked like a spindle. The payload check adds the mortar in a concrete head
(bore area x head length x the mix density) and refuses a total above the robot's rated payload (UR10e 12.5 kg;
KR120 and IRB 6700-200 by their model names). The hose drag on the flange is not modelled.

The print bed is the work frame (z = 0). A station with a turntable puts the bed on the table top; the print steps
keep the table at the angle of the last setup step (no E1 motion while printing).

## The extruder command (cell I/O)

The expansion emits `extruder` records (`on` with a `flow` in mm3/s, flow changes, `off`); the writers map them
through the `extruder` section of the cell I/O file (`docs/CELL_IO.md`, `lithocam.cell_io`):

| flow kind | URScript | KRL | RAPID |
|---|---|---|---|
| `analog` | `set_standard_analog_out` | `$ANOUT[n]` | `SetAO` (volts or a fraction) |
| `register` | `write_output_*_register` | a KRL variable | `SetGO` |
| `call` | a routine call with `{flow}` | the same | the same |
| `axis` | refused (no external axis) | `E2` in every LIN target | `eax_b` in every robtarget |

`start`, `stop` and `retract` actions, a `ready` input and `prime_s` (a dwell after the start: pressure build-up
for clay and concrete) come from the same section. The examples ship four EXAMPLE files in `examples/data/`
(`print_*_io.json`): every port and scaling there is a slot to fill for a real cell. Without a cell I/O the
extruder posts as comments with a warning. With the `axis` kind, `post.external_axes(text, dialect, "E2")` reads
the axis back and the examples check it against the plan.

## Extrusion model

A bead of width w and height h has the area `(w - h) h + pi h^2 / 4` ("stadium", the usual slicer model) or `w h`
("rectangle", the rectangular-equivalent bead of the concrete printing literature). The flow at a TCP speed v is
`Q = A v`. The width and height default to the nozzle diameter times a ratio (1.0 and 0.5); the ratios are
geometric choices, not material data. Print moves post as linear moves at the print speed with a blend radius (a
quarter of the bead width unless set): `movep` on the UR10e, `LIN ... C_DIS` with `$VEL.CP` on the KRC,
`MoveL` with a zone and a speeddata on the IRC5. A constant TCP speed keeps the bead at a constant flow command.
The flow command changes when the flow moves by more than `flow_tol` (5 %): on curved layers the bead height,
and with it the flow, varies along the path.

From G-code: the slicer's bead area is E per mm times the filament area (the file's `filament_diameter`, or the
step's `filament`), the bead width is the step's and the height follows from the area. An A-axis `.ngc` carries
cumulative path length on the A axis, so its bead comes from the step (width x height).

**No invented material data.** Flow limits, temperatures, water contents and wall stability constants come from a
sourced row (`lithocam.printing.materials`) or are required inputs:

- plastic: the barrel temperature is required (`temperature`; an imported file's `nozzle_temperature` is used and
  named as the source). The post stops the program until the operator confirms the barrel temperature.
- concrete: the mix `default` (an EXAMPLE mix, not from any paper) runs on the Eindhoven
  printable mortar (Weber 3D 145-2): E(t) = 39.5 + 1.705 t kPa (Wolfs & Suiker 2019, doi
  10.1007/s00170-019-03844-6), fc(t) = 4.414 + 0.172 t kPa (Chen, Barbat & Cervera 2025, doi
  10.1016/j.engstruct.2025.120675), 2100 kg/m3 (Wolfs, Bos & Salet 2019, doi 10.1016/j.cemconcomp.2019.103344),
  phi 20 deg (Wolfs, Bos & Salet 2018, doi 10.1016/j.cemconres.2018.02.001). No mix is measured;
  the report says so.
- earth/cob: Wu et al. 2024 (doi 10.1016/j.conbuildmat.2024.139082): fresh yield stress 3891 Pa, density 1700
  kg/m3, measured buildable height 0.375 m (25 x 15 mm layers, 300 x 300 mm column); Gomaa et al. 2021 (doi
  10.1016/j.autcon.2021.103577): 45 mm nozzle, 50-80 mm/s.
- clay (ceramic): no row. The wall check needs `yield_stress` and `density` with their `material_source`, else it
  is reported as skipped.

## The G-code reader

`lithocam.printing.gcode.parse` reads G0/G1, **G2/G3 with I/J/K or R** (R < 0 for the arc over 180 degrees), P
turns, helical arcs, G17/G18/G19, G20/G21, G90/G91, M82/M83, G92 (any axis), feature comments (`; FEATURE:`,
`;TYPE:`), layer comments, retractions, M104/M109/M140/M190 temperatures and M106/M107 fans (process records).
Arcs are sampled within a chord tolerance (0.05 mm for robot posting, 0.01 mm by default) and measured exactly.

Arcs matter. In a gyroid sparse infill most extruding moves are arcs; a reader that skips them loses the path. On
a 15 % gyroid test coupon sliced with arc fitting (0.4 mm nozzle) the sparse infill measures 55.79 m with arcs,
13.55 m when the arcs are dropped (76 % lost), 53.87 m as chords (-3.4 %), and 48.08 m when arcs are skipped and the
position is left at the arc start (`arcs="stale"`, a reader defect met in practice). `gcode.arc_loss(file,
feature)` reports the four readings; `python -m lithocam.studio.api gcode FILE [FEATURE]` prints them.

A-axis `.ngc` (a concrete printer's format): `#5 = k` sets the extrusion multiplier and `A[#5*s]` the cumulative
extrusion (s = path length / 10). The reader reports two defects met in such files and reads on:
`A[#53.5]` without `*` (a LinuxCNC-type controller reads a parameter number; an example file has it on many moves) and
a missing `#5` header.

## The robot slicer

- **planar**: the section of the mesh in the middle of each bead, `perimeters` loops inset by half a bead and then
  a bead each (Manifold's Clipper2 offsets when `manifold3d` is installed, a miter offset otherwise), infill
  `lines` (turned 90 degrees per layer), `grid`, `honeycomb` or `none` at `infill_spacing` (0 = solid), solid
  bottom and top layers, and the seam of each loop at the back, at an angle, nearest the last point or random.
- **spiral**: one planar loop at z = h, then one continuous rising path along the outer wall: the section at each
  layer resampled from a common start angle and blended into the next one while z rises by one layer per turn. No
  seam, no travel, one extruder start.
- **nonplanar** (a part that is a height field over the bed: a dome, a relief, a vault): planar layers below
  `curved_layers` shells parallel to the top surface, z = top(x, y) - j h, so the last layer follows the surface
  (the approach of Ahlers et al. 2019, doi 10.1109/coase.2019.8843116, written from the description). The bead
  under a shell point is the distance to the layer below it, from h to 2h in the lowest shell; the flow follows.
  The nozzle axis leans toward the surface normal, at most `max_tilt_deg`; the nozzle body (a cone to
  `nozzle_body_d` over `nozzle_cone`, then a cylinder to `nozzle_length`) is checked against a height map of the
  layers already printed, and the tilt is reduced in steps until it clears. Points that collide even vertical are
  counted in the log. The lean is smoothed along the path (the least lean of the neighbours), and the step then
  leans the nozzle back toward vertical where the robot's wrist would come within 15 degrees of its singularity
  (`print_ops.WRIST_MIN_DEG`; a tilt toward the robot base lines the flange up with the forearm), as a ramp along
  the path. Between paths the nozzle turns to the next axis on the way across, at the travel height.

## Simulation and checks

After the motion each print step runs (`lithocam.printing.deposit`, `lithocam.printing.buildability`):

- **Deposition**: every bead segment swept into a voxel print stock (the bead section centred h/2 under the tip),
  each voxel with the time it was filled. The log compares the deposited volume with the bead volume sum(A L): a
  single wall (spiral) agrees within about 1 %; where beads overlap (infill touching perimeters, crossing infill)
  the voxels count the overlap once, so the deposited volume reads lower.
- **Layer times** from the robot timing (print moves at their speed, travels at the station's rapid speed, dwells
  included). `min_layer_time` (a user value; none is built in) adds a dwell after a faster layer.
- **Overhang** per point: the horizontal distance to the bead centres of the layer below, as an angle
  `atan(max(d - w/2, 0) / h)`; flagged above `max_overhang_deg` when given, else reported.
- **Nozzle and arm against the printed part**: at `check_samples` robot samples the extruder body (minus the
  nozzle end that lays the bead) and capsules around the robot's URDF collision geometry (the wire-saw links of the
  stone cells left out) are checked against the voxels printed before that sample's time. With Tesseract installed
  the studio's collision backend also checks every sample against the cell.
- **Buildability** (concrete, earth, clay with given constants), ported from the author's earlier 3DCP kit:
  plastic collapse `U = rho g H / f_c(age of the bottom layer)`, Greenhill self-weight buckling of the layer section
  `H_cr = (7.837 E I / q)^(1/3)` and local axial shell buckling of a near-circular wall
  `sigma_cr = E t / (R sqrt(3 (1 - nu^2)))`, per layer over the robot's own schedule. The build-up law is linear
  (Roussel 2006, doi 10.1016/j.cemconres.2006.05.025), exponential (Perrot, Rangeard & Pierre 2016, doi
  10.1617/s11527-015-0571-0) or re-flocculation then structuration (Colyn et al. 2024, doi
  10.1016/j.conbuildmat.2024.135474; parameter sets also from Guenzel et al. 2024, doi 10.1007/s41062-024-01788-9).
  The section (area, least second moment, mean radius) comes from the layer's bead centre lines. These are
  indicators; the kit's FE model (scikit-fem) is the reference and is not ported
  (`buildability.fe_out_of_process` runs the kit's own check in another Python when scikit-fem and the kit exist).
  Earth: sqrt(3) x the sourced fresh yield stress held constant (no sourced build-up law, no fresh stiffness: no
  buckling check). Thermoplastics: no wall model; the log says so.
- **Pumping** (concrete, `hose_bore` given): Buckingham-Reiner pressure in the hose for the bead flow with the
  Bingham mortar of Spangenberg et al. 2021 (doi 10.21809/rilemtechlett.2021.142); no lubrication layer, so an
  upper bound.

## Trimming after printing

`print_trim` (studio/trim_ops.py, lithocam.printing.trimming) cuts the part of the previous print step after a cure
time, in the green (fresh) state: a taut **wire** pulled through the part at a height (a level cut, for example to
square the top layer), or a **ball-end** tool run along the outer face of the chosen layers (a skim of `depth` mm
that removes the layer ridges). A ball-end at `rpm = 0` is a scraper. Simulation only: the wire bow and the
ball-end are not cell presets; the TCP is the wire's midpoint or the ball centre at `tcp_z` mm along the flange axis.

Before it cuts, the step rebuilds the print stock of the previous step (the deposition voxels with their deposit
times), reads the age of the material the tool meets at the cut time (print end + `cure_min`) and checks the
**green-state window**: strong enough to keep its shape while it is cut, soft enough that the cut stays a plastic
cut with a small tool load. Outside the window it refuses the program (`window = refuse`, posting is blocked) or
warns (`window = warn`). It then posts a pause for the tool change, a dwell for the cure time and the cutting moves,
and clears the cut material from the stock.

| Bound | Check | Constants and sources |
|---|---|---|
| lower: self-weight | rho g H / f_c(age of the bottom layer) <= 1/SF | the kit's plastic-collapse criterion (above); SF your margin while the tool works (default 1.5) |
| lower: plastic cut | Bingham number Bn = tau_y L / (mu_p v) >= Bn_min, L the wire diameter or the chip thickness, v the wire or edge speed | regimes of a translating wire in a yield-stress paste: Yang 2026, doi 10.54254/2753-8818/2026.38143, Sect. 4.2 (an analysis, no measurements); mu_p of the mortar prior (Spangenberg et al. 2021) |
| upper: wire sag | P = N_p tau_y d L_c over the contact length L_c; sag P S / (4 T) <= tolerance | N_p = 9.14 (smooth) to 11.94 (rough), plastic limit load of a cylinder moved sideways through a cohesive material (Randolph & Houlsby 1984, doi 10.1680/geot.1984.34.4.613); the wire tension T is a required input |
| upper: tool force | (2 + pi) tau_y A <= F_max, A the projected contact area of the ball at the depth of cut | Prandtl punch factor; F_max your tool and robot limit (none built in) |
| upper: data range | age <= the range of the strength data | concrete prior: 90 min (Wolfs, Bos & Salet 2018, doi 10.1016/j.cemconres.2018.02.001, Sect. 3.3.3) |
| upper: initial set | age < the initial setting time of your mix | ASTM C403/C403M (penetration resistance) or EN 196-3 (Vicat). None built in: a warning while it is missing |

tau_y = k_phi f_c, the Mohr-Coulomb cohesion at zero normal stress, as the kit's FE model uses it. f_c(age): for
concrete the mix's active prior with the step's build-up law; for earth/cob linear between the fresh and the 24 h
yield stress of Wu et al. 2024 (3891 and 5868 Pa, Sect. 3.5.1; drying at 12-18 C and 30-40 % RH); for clay or any
other material your values only. Every constant is **configurable from your mix data**: `fc0` and `dfc` (the strength
line), `valid_max`, `set_time`, `mu_p`, `density` and `data_source` replace the sourced values, and the step's
comments name the source of each. The lower bounds are judged on the youngest material the tool meets, the upper
bounds on the oldest. The step also reports the window as cure times after the print ends and the bound that opens
and closes it.

```python
s.program("Program1").add("print_spiral", material="concrete", mix="default", nozzle=50.0, width=55.0, height=20.0,
                      bead_shape="rectangle", speed=40.0)
s.program("Program1").add("print_trim", tool="wire", cure_min=10.0, wire_tension=1500.0, wire_sag_tol=1.0, tcp_z=250.0)
r = s.simulate("Program1")
from lithocam.studio import trim_ops
t = trim_ops.results(r.expansion)[0]   # status, window, passes (ages, tau_y, load, failed bounds), removed volume
```

What the literature reports for cutting printed cement mortar (the sources of docs/PRINTING.md and their reach):
green-state milling combined with 3D concrete printing has been built and benchmarked (Buswell et al. 2022, doi
10.1016/j.cemconres.2022.106773; Kinnell et al. 2021, a hybrid robotic printing and milling cell with
in-process structured-light metrology, conference paper on figshare), shotcrete-printed elements have been milled and trowelled in the green state with the
timing as the main variable (Doerrie et al. 2024, RILEM DC 2024, doi 10.1007/978-3-031-70031-6_37 and _46), and
hardened printed concrete has been milled with diamond tools after a two-day cure (Zivkovic & Battaglia 2018). Slow
penetration measures yield stresses of 1-200 kPa, the range of the green state (Reiter et al. 2022, doi
10.1016/j.cemconres.2022.106802), so the window can be measured on your mix with a penetrometer. lithocam found no
open, measured cutting forces of fresh printed mortar; the force models above are plasticity estimates.

## Studio, API and CLI

The palette has a Printing family with the five steps (four print steps and print_trim). From code:

```python
from lithocam.studio import api, print_ops
s = api.Session("ur10e")
s.station.spindle = "ur10e_concrete_nozzle"
s.station.cell_io = "examples/data/print_ur10e_concrete_io.json"
s.set_work_frame([0.55, 0.0, -0.35])
s.program("Program1").add("print_gcode", path="cylinder_example.ngc", material="concrete", mix="default",
                      nozzle=50.0, width=55.0, height=20.0, bead_shape="rectangle")
r = s.simulate("Program1", collisions=True)       # collisions are a required, recorded choice (docs/POSTPROCESSORS.md)
res = print_ops.results(r.expansion)[0]      # layers, lengths, times, flow, deposit, build (per-layer table)
text = s.post("Program1")                         # the post gate and the read-back run inside
```

```text
python -m lithocam.studio.api gcode FILE [FEATURE]       # G-code summary and the arc check
python -m lithocam.studio.api print STATION PROGRAM      # print results of a station file
```

## Examples

Run with `--out DIR`; each writes the posted program, a JSON with every number, per-step frames and a GIF, a
layer plot (utilisation per layer, or layer times) and a close-up plot of the printed paths.

- `examples/print_pellet_ur10e.py [--gcode FILE --layers 0,4] [--temperature C --source TEXT]`: a slicer file on
  the UR10e, a 120 mm tower in planar layers with honeycomb infill, a twisted vase in spiral mode.
- `examples/print_clay_kr120.py`: a 400 mm earth/cob vessel in spiral mode on the KR120 (extruder axis E2, the
  bed on the turntable) and a 300 mm clay dome with curved layers on the IRB 6700 (analog flow in volts).
- `examples/print_concrete_ur10e.py [--ngc cylinder_example.ngc.txt]`: an EXAMPLE cylinder at scale 1:1 on a
  UR10e (work frame 0.55 m in front of the base, 0.35 m below it), imported and re-sliced (planar, spiral), with
  the per-layer buildability of the `default` mix on its prior. The run reports the predicted collapse layer
  for the EXAMPLE constants (not from any paper, not measured). It ends with a trimming pass on a 12-layer wall:
  a wire level cut of the top layer and a ball-end skim of the outer face (print_trim), with their window status.

Numbers of one run (2026-11-14; collision checks by the deposition model only, no Tesseract):

| Station | Route | Layers | Print | Time | Unreachable | Post, read-back | Checks |
|---|---|---|---|---|---|---|---|
| UR10e concrete | cylinder_example.ngc | per run | per run | per run | 0 | URScript, joints PASS | layer time, collapse layer and buckling indicators reported per run (EXAMPLE constants); head mass against payload reported per run |
| UR10e concrete | planar / spiral | per run | per run | per run | 0 / 0 | URScript PASS | as above; spiral: one extruder start |
| UR10e pellet | gyroid test coupon .gcode.3mf, layers 0-4 | 5 | 4.19 m | 2.2 min | 0 | URScript PASS | arcs: 88.6 m extruded with arcs vs 46.4 m lines-only (whole file); 220 C from the file's profile |
| UR10e pellet | planar tower, honeycomb | 30 | 68.3 m | 39.0 min | 0 | URScript PASS | overlaps: voxels -19.8 % of the bead sum |
| UR10e pellet | spiral vase | 60 | 19.1 m | 10.6 min | 0 | URScript PASS | voxels -0.9 % |
| KR120 earth/cob | spiral vessel, E2 | 100 | 106.9 m | 35.6 min | 0 | KRL, joints and E2 PASS | collapse at layer 81 (0.405 m; Wu 2024 measured 0.375 m on its column) |
| IRB 6700 clay | curved dome | 15 + 4 | 42.0 m | 18.0 min | 0 | RAPID PASS | tilt up to 30 deg, reduced near the wrist singularity; wall check skipped (no sourced constants) |

## Limits

- The robot follows the G-code points; it does not re-plan corners. Very short segments at a high feed are posted
  as they are: lower `speed_factor` or the print speed for a robot.
- Spin about the nozzle axis is fixed (an axisymmetric nozzle); tilted nozzles use the same IK as straight ones.
- Curved layers need a height-field part; undersides above the first layer are not followed (the log says so).
- The turntable does not rotate while printing (no E1 printing).
- Infill paths are linked nearest-first with short links inside the layer; there is no travel optimisation
  beyond that and no support generation.
- Deposition is geometric: no bead spreading, sag, shrinkage or cooling. Buildability numbers are analytical
  indicators on literature priors, not measurements of the mixes.
- Pellet flow vs screw speed, pump flow vs command and every cell I/O value are example values to calibrate.
- Trimming: the window bounds are plasticity estimates on literature strength laws, not measured cutting forces;
  the stock removal is geometric (no smearing, tearing or chip adhesion); the wire is cut as a straight line and
  its sag is a check, not a deformed path; the initial set of a mix is never predicted. Measure your mix.
