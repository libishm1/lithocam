# lithocam

An open CAM layer for stone with a property-tested core and Lean proofs on idealised geometry. lithocam generates the parts of stone toolpaths that general CAM libraries don't:
- wire and disc-saw paths with kerf compensation;
- stone stepover, feed and wear rules;
- engagement maps.

Its output is 5-axis cutter-location data with a tool-spin tolerance and per-point process attributes. Robot motion planners consume that output, for example Tesseract, including arms on a linear track or turntable.

Status: **0.1.0a2, alpha.** Results come from simulation, tests and review. The CAM layer is under test with partner factories in India and the Middle East; no measured cut or controller run is published yet (see Known limits below). Main pieces so far:
- stepover and kerf with Lean proofs on idealised geometry, and a Lean-proved wire against a planar face;
- a milling kernel (drop-cutter for flat, ball, bull, cone, profile and disc cutters, adaptive zig-zag, Z-map stock simulation), checked by property tests and against OpenCAMLib over the tested ranges;
- ruled-surface extraction for wire saw and flank milling, and a diamond-wire cutting simulation;
- UR10e, KUKA KR120, KUKA KR 480 and KR 500 MT, and ABB IRB 6700-200/2.60 cells in Tesseract, with a track and turntable, diamond-wire bow saws (the wire bow is reported, not compensated) and per-sample collision checks against the official meshes, switched on per run (`cells/README.md`);
- 5-axis flank milling with stepped roughing, and stock removal simulated on meshes (Manifold);
- a tool library of 38 kinds and 63 stone and wood tools, from a sourced survey (`docs/TOOLING.md`);
- post-processing to URScript, KRL, RAPID and a neutral CL text, with a read-back check (`docs/POSTPROCESSORS.md`);
- **lithocam studio**, a Qt program for laying out, simulating and posting stone CAM programs on a robot (below);
- studio operations: drill, core drill, tap and helical bore with dwell and spindle reverse; rest machining, pencil and curvature-adaptive raster; boundary-limited relief finishing; polishing by grit sequence; disc-saw cuts on ruled faces (`docs/STUDIO.md`, `docs/OPERATIONS_HOLES_REST.md`, `docs/POLISHING.md`);
- a turntable driven by the operator, as a coordinated external axis (E1) on KUKA and ABB, or by a PLC over I/O, with the part turning per simulation sample;
- material, feed-limit and tool-wear checks in the studio, each stating which sourced constant it used or lacked (`docs/MATERIALS.md`);
- CNC saws on one machine layer: a 5-axis bridge saw (straight, mitre and stepped cuts, slab layout with listed
  remainders) and a 5-axis gantry wire saw layout, posted as G-code and read back (`docs/MACHINES.md`, `docs/BRIDGE_SAW.md`,
  `docs/SLAB_WORKFLOW.md`);
- Python bindings generated with C++26 reflection.

Planned and partial operations are listed in `docs/OPERATIONS.md`. The stock-simulation libraries are compared in `docs/STOCK_SIMULATION.md`.

A wire cut frees pieces; it does not make the waste vanish. `lithocam.offcut` reports what each wire cut frees (mass, support, tipping direction, fall zone against the robot and the wire) and the studio's wire step stops the program to wedge the kerf, secure a piece and remove it, and refuses pieces over a mass limit you set (`docs/STUDIO.md`, "Freed pieces after a wire cut").

| | |
|---|---|
| ![ruled labels](docs/media/ruled_labels.gif) | ![wire cuts](docs/media/wire_cuts.gif) |
| Faces labelled wire, flank or point, with their rulings (`lithocam.ruled`) | Squaring a blank with diamond-wire cuts: kerf, waste and what is left for milling (`lithocam.wiresim`) |
| ![milling simulation](docs/media/milling_sim.gif) | ![robot wire sweep](docs/media/robot_wire_sweep.gif) |
| Finishing in the Z-map simulation at a stepover chosen from the scallop bound | UR10e wire sweep along a joint path checked against forward kinematics (`lithocam.robot`) |
| ![flank roughing](docs/media/flank_roughing.gif) | ![KR120 wire sweep](docs/media/robot_wire_sweep_kr120.gif) |
| 5-axis flank milling: stepped roughing layers, then the finishing pass (`lithocam.flank`, `examples/flank_5axis.py`) | KUKA KR120 with a diamond-wire bow saw on a turntable, simulated |

## lithocam studio

![lithocam studio](docs/media/studio.jpg)

One window for stone CAM and robot programming. The layout has the work tree and objects browser on the left, machining operation toolbars on top, the 3D cell view in the centre, the robot panel and step properties on the right, and log and posted-program tabs at the bottom:

- **Work tree.** Station, then robot and tools, then work frame, part and stock, then programs and their steps. Drag steps to reorder them, or drop operations from the palette to insert them.
- **Objects.** An operations palette with stone operations first, then 2.5-axis, 3-axis, 5-axis, holes and finishing. Each icon shows whether the operation is done, partial or planned. Next to it, the tool library, filtered by domain, kind and operation.
- **Robot panel.** Joint sliders, TCP pose entry, Cartesian jog in the base, tool or work frame with a collision check of each jogged pose, the manipulability measure, and buttons to teach MoveJ and MoveL.
- **Properties.** Parameters of the selected step. Its tool drop-down lists only the tools that fit the operation. The Station item holds the material, the table mode (operator, E1 or PLC I/O) and the E1 fields.
- **Simulate and post.** The program expands to joint solutions checked against forward kinematics in the background, plays on a simulation bar, and posts to URScript, KRL, RAPID or CL through a post gate: a failed step blocks posting, a plan without collision checks or with unreachable samples posts only after an acknowledgement written into the program header, an unknown tool load blocks KRL and RAPID unless you accept a PLACEHOLDER, and a wet-only tool on stone needs a water output. Each post is read back: the joint targets and every Cartesian target against the plan and forward kinematics (`docs/POSTPROCESSORS.md`, "Post gate").

### Download the app

No Python needed. Each release page has a Windows zip and a Linux AppImage of the studio, built from the release
wheels and gated after unpacking in a fresh folder (`packaging/`); the CI gate is untested until the first
release run (the apps were gated locally on Windows and in WSL). The builds are unsigned.

- **Windows 10/11 x64:** download `lithocam-studio-<version>-win64.zip`, unpack it to a folder you can write to
  (not into Program Files), and run `lithocam-studio.exe`. Windows SmartScreen shows "Windows protected your PC" the
  first time, because the file is not signed: choose "More info", then "Run anyway". It has the OpenCascade parts
  (`ruled`, `brep`) and Tesseract robot planning.
- **Linux x64 (Ubuntu 22.04 or newer):** download `lithocam-studio-<version>-x86_64.AppImage`, then
  `chmod +x lithocam-studio-*.AppImage` and run it. If your system lacks FUSE, run it with
  `--appimage-extract-and-run`. A tarball of the same program is on the release page too. It has the OpenCascade parts
  but **no robot planning**: Tesseract is left out of the Linux build because its Linux wheel needs glibc 2.39
  (`docs/PLATFORMS.md`), so the studio shows collision-checked planning as unavailable there.
- Both folders hold a `THIRD_PARTY` folder with the licences of Qt (LGPL-3.0, the Qt libraries stay separate files
  that you may replace), OpenCascade, Tesseract and its libraries (Windows), and the robot meshes.
- `lithocam-studio --selfcheck` imports the optional parts inside the app and prints one line each.

### Install from a wheel

Wheels with the compiled core (Windows x64 and Linux x64, Python 3.11, 3.12 and 3.13) are attached to each release
on the GitHub releases page. Download the file for your system and Python version and install it:

```sh
pip install lithocam-0.1.0a2-cp312-cp312-win_amd64.whl            # the file you downloaded
pip install "lithocam-0.1.0a2-cp312-cp312-win_amd64.whl[studio]"  # with PySide6 and numpy for the studio
lithocam-studio                                                  # starts the studio; `lithocam-studio --check` says what is missing
```

The wheel holds the `_lithocam` core, the cutter-guard query module and the robot cells. Optional extras
(`features`, `ruled`, `brep`, `robot`, `mesh`, `gpu`) work as in the source install. Set `LITHOCAM_CORE` to use a core
you built yourself instead (docs/PLATFORMS.md).

### From source

```sh
pip install PySide6 numpy manifold3d
./lithocam-studio.sh                 # Linux, macOS; lithocam-studio.cmd on Windows. Finds the core, says what is missing (docs/PLATFORMS.md)
python -m lithocam.studio            # needs the _lithocam module from bindings/
python -m lithocam.studio --smoke out.png   # simulate the demo, capture the window, exit (used for these docs)
```

Toolpaths the studio generates today: face, plane (z-level) roughing, raster, waterline, steep and shallow and 5-axis surfacing, rest machining, pencil and adaptive raster on tools with a drop-cutter model; drill, core drill, tap and bore; polishing; saw cuts on outlines, combs and ruled faces; wire cuts on ruled faces. Flank and pocket run from their own modules and examples.

### Studio showcases

Recorded from the studio itself (`python -m lithocam.studio --record DIR N --stock station.lcs.json`, see `docs/STUDIO.md`). The stations are in `examples/studio/` and on the Examples menu.

![teaching with the handle](docs/media/teach_handle.gif)

Teaching by mouse: save a target, drag the move handle along z and x and turn it about z, save a second target, add a joint and a linear move, and go to each target (`--teach-record`).

| | |
|---|---|
| ![disc saw on the KR120](docs/media/disc_saw_kr120.gif) | ![disc comb on the UR10e](docs/media/disc_comb_ur10e.gif) |
| KR120 with a 350 mm blade: profile cuts with kerf compensation on a slab. Links rise above the stone, turn the blade and come down as linear moves (`disc_saw_kr120`) | UR10e with a 125 mm blade: comb roughing, parallel slots then a cross set, in one arm configuration (`disc_comb_ur10e`) |
| ![five-axis dome](docs/media/five_axis_stock.gif) | ![temple relief](docs/media/temple_relief_kr120.gif) |
| UR10e on the built-in dome: roughing, raster, then 5-axis ball finishing with the tool tilted along the surface normal, in the stock simulation | KR120 on the 600 mm padma relief panel: face, plane roughing, steep and shallow, 5-axis surfacing. Recorded with a coarse plan (8 mm stepovers) to keep the recording short; the example uses 2 mm and 1.5 mm (`temple_relief_kr120`) |

![temple relief finish](docs/media/relief_finish_zmap.gif)

The temple relief finished on the KR120, step by step, in a 0.5 mm Z-map cut along the robot's own joint samples (left: the cut surface; right: stone left over the part, white 0 to red 0.3 mm). Inside the panel the stone left after the B6 5-axis finish is at most 0.62 mm (mean 0.032 mm); the B3 rest and pencil passes bring it to 0.16 mm (mean 0.029 mm), nothing more than 0.05 mm below the part (`process.zmap_stock`, `docs/media/render_zmap.py`).

![statue wire blank and roughing](docs/media/statue_wire_rough_irb6700.gif)

Work in progress, not ready to mill: a 1 m statue on an ABB IRB 6700 with a turntable, replayed from the posted RAPID programs. A robot-held diamond wire cuts the blank out of the block from two silhouette profiles, then indexed roughing follows on the turntable. This is a coarse planning run in a 6 mm voxel stock. Finishing is not shown: the coarse run finishes about 25% of the surface to 1 mm, and the finishing strategy is being reworked. The plan has no cable limit and the tool body is in uncut stone at 45 samples, so it is not a program to run. The statue code is in this repository (`lithocam.statue`, `examples/statue_turntable.py`, `docs/STATUE_MILLING.md`). The mesh is the CC0 Smithsonian scan of Greenough's George Washington, fetched at run time.

Studio jogging checks each jogged pose for contact with the cell, the table (at its angle, E1 included) and the part: one Tesseract check per joint, slider or jog change, throttled and off the UI thread, and the robot turns red on contact. It checks the pose, not the motion between poses. `lithocam.robot` (Tesseract) checks programs against the cell meshes, sample by sample, when the check is switched on; it is off by default, so a posted program is not shown to be free of collisions. Robot programs are for simulators (URSim, KUKA.OfficeLite, RobotStudio) until a hardware gate is passed; none has been run there yet.

## Scan registration and comparison

The Scan menu of the studio, `lithocam.scanreg` and the C++ core (`registration.hpp`) register a scan on the design and compare three surfaces: the design, the milled result as simulated (a Z-map run or the voxel stock) and the scan.
- **Registration.** A coarse PCA search over 24 axis permutations, or 3+ picked point pairs (Kabsch), then trimmed point-to-plane ICP.
- **Comparison.** Distances both ways, Hausdorff, RMS, p95, p99, and the largest excursions above and below.
- **Output.** Blue / white / red deviation maps with a tolerance band, and a Markdown + JSON report.
- **Readers.** STL, OBJ, PLY, GLB, XYZ, PTS and CSV, with no new dependencies.

The registration is ported from Frahan StonePack (same author, relicensed under Apache-2.0 by the author). See `docs/SCAN_COMPARE.md`.

```sh
python -m lithocam.studio.api compare station.lcs.json scan.ply --milled run.npz --tol 0.1 --report report.md
```

## Examples

| Example | What it shows |
|---|---|
| `examples/pocket_2p5d.py` | 2.5D pocket with an island: z-level roughing, raster and contour finish, checked in the Z-map |
| `examples/flank_5axis.py` | 5-axis flank milling of a twisted column on the KR120 with a turntable |
| `examples/stone_finial.py OUT` | A procedural finial (Apache-2.0, generated at run time): two-view diamond-wire blank, 3+2 roughing and 5-setup ball surfacing, studio stations for the UR10e and KR120 |
| `examples/statue_turntable.py --fetch OUT` | A statue with undercuts on a turntable, roughing to V-tool detail, planned in simulation only; the plan is not ready to mill (`docs/STATUE_MILLING.md`): ABB IRB 6700 with the table as E1 (RAPID) and a UR10e with an indexed table (URScript). `--fetch` downloads the model once into the user cache and checks its SHA-256. Credit: George Washington, Horatio Greenough, 1840, marble. Smithsonian American Art Museum. 3D model: Smithsonian Open Access, CC0 |
| `examples/print_pellet_ur10e.py`, `print_clay_kr120.py`, `print_concrete_ur10e.py` | Robot printing (`docs/PRINTING.md`): slicer G-code (arcs read exactly) or lithocam's own planar, spiral and curved-layer slicer to URScript, KRL and RAPID, with the extruder through the cell I/O (analog flow or an external axis E2), a voxel deposition check, and the per-layer buildability of concrete and earth from sourced constants |
| `examples/bunny_wire_and_mill.py --fetch OUT` | The same pipeline on the Stanford bunny. `--fetch` downloads it once into the user cache, never into the repo. Credit: Stanford University Computer Graphics Laboratory (Turk and Levoy 1994). The Stanford terms do not allow commercial use without permission. `lithocam.meshfix` closes the scan's holes at load |
| `examples/draw_on_relief.py` | Pen drawing on the padma relief through lithocam's conformal map (`docs/DRAWING.md`): 1500 stipple dots of the relief's slope image, Hershey lettering and dots evenly spaced in 3D, posted for the UR10e and the KR120 |
| `examples/chisel_texture.py` | Point-chisel texture on a slab with a pneumatic chisel (`docs/CHISEL.md`): staggered strokes at a 30 deg attack angle, posted for the UR10e and the KR120, cut stroke by stroke in the voxel stock |

## Pen drawing and chiselling

A pen and a pneumatic chisel are end effectors like a spindle (`studio/spindles.py`, example sizes). Drawings go onto
flat or curved stone through a least squares conformal map (Levy et al. 2002) that lithocam computes itself: C++ in
`include/lithocam/lscm.hpp` with its own CSR matrix and conjugate-gradient solver, a numpy mirror in
`lithocam.conformal` used until the Python module is rebuilt with it. `lithocam.drawing` reads SVG and DXF, turns
images into stipple dots (weighted Voronoi, Secord 2002) or hatching, writes single-stroke text in the Hershey fonts
(data and acknowledgements in `python/src/lithocam/drawing/data`), and spreads dots evenly in 3D by dividing out the
map's area change. Pen moves keep the pen on the surface normal with a press depth for a spring-loaded pen. The
`chisel` step lays point, tooth or flat chisel strokes at an attack angle and the stock simulation sweeps the chisel
stroke by stroke; chisel sizes, angles and feeds are example values and no forces are computed. Studio steps:
`draw_svg`, `draw_image`, `draw_text`, `dots_conformal`, `chisel`. See `docs/DRAWING.md` and `docs/CHISEL.md`.

## Proofs and tests

| Module | C++ | Lean 4 (Mathlib) | Property test |
|---|---|---|---|
| Scallop height and stepover bound | `scallop.hpp` | `Lithocam/Scallop.lean`: `scallop_le_of_stepover_le`, `scallop_maxStepover`, `scallop_mono`, `scallop_eq_stable` | `tests/test_scallop.cpp` |
| Kerf offset of a wire or blade | `kerf.hpp` | `Lithocam/Kerf.lean`: `kerf_strip_outside_part`, `kerf_touches_boundary` | `tests/test_kerf.cpp` (convex parts, circumscribed corners, inscribed-chord negative control) |
| Scan registration and comparison | `registration.hpp` | none; cited statements (Chen and Medioni 1992, Besl and McKay 1992, Chetverikov et al. 2002, Kabsch 1976, Cignoni et al. 1998) | `tests/test_registration.cpp` (exact NN against brute force, recovered motions, KB-14 outliers, offset spheres, bump); `python/tests/test_scanreg.py` (C++ against numpy) |

Eight theorems are proved in Lean on idealised geometry (scallop height, kerf strip, wire tube against a planar face). The other modules have property tests, mutation tests and, for the drop-cutter, a differential test against OpenCAMLib, with no Lean proof. The tests cover the ranges they name in `docs/VERIFICATION.md`.

**How the proofs relate to the code:**
- The Lean statements are over the real numbers. The C++ is checked against the same statements by seeded property tests, with tolerances relative to part size.
- A Lean statement is either proved or listed as a cited axiom. `sorry` is never allowed, and CI checks for it.
- See `docs/VERIFICATION.md` for the theorem-to-test matrix and the planned modules.

## Stone feature input (`python/`)

`lithocam.features` reads a part as a STEP B-rep and lists the stone operations it needs. Recognition is done by [quiddity](https://github.com/pzfreo/quiddity) (Apache-2.0). lithocam adds the stone layer on top:
- **Stone names and routes.** For example, quiddity's `pockets` record becomes a `kerf_slot` cut by saw disc, `channels` becomes a `drip_groove`, and a through `slot` becomes a `cutout` by contour cut, with the corner radius as the tool radius limit.
- **A priority rule.** Plates, risers, section recesses, the corner fillets of a cutout and the bosses of a turned body do not become extra operations.
- **Pattern grouping.** Equal parallel grooves at a constant pitch are grouped into one set.
- **A revision diff in file coordinates.** It handles symmetric panels, which quiddity's own `correspond` reports as ambiguous.
- **A straight-edge canonicalising pass for Rhino STEP** (`lithocam.step_canon`). Rhino 8 writes every straight edge as a degree-1 B-spline, and without the pass quiddity misses grooves, rebates and cutouts.

```sh
pip install -e "python[features,test]"      # quiddity needs Python 3.11+
python -m lithocam.features part.step --diff part_revB.step
```

### Ruled surfaces: wire, flank or point (`lithocam.ruled`)

`lithocam.ruled` finds, for each face, whether it is swept by straight lines (a ruled surface) and along which direction. Those lines are where a diamond wire or the side of a flank-milling tool can lie. It then checks access along each line with exact line-solid intersection and labels the face:
- `wire`: the wire passes through waste only;
- `flank`: the tool can enter from one side;
- `point`: point milling.

Inside corners keep the wire or tool radius, as on a real machine. The extractor needs OpenCascade (`pip install -e "python[ruled]"`).

```sh
python -m lithocam.ruled part.step --wire-diameter 7 --tool-radius 5 --json faces.json
```

Rhino 8: run `rhino/lithocam_features.py` with RunPythonScript. It marks each operation with a dot coloured by route. Rhino's Python 3.9 calls the `quiddity` executable through `LITHOCAM_QUIDDITY`. See `docs/FEATURES.md` for the rule table, the Rhino findings and the known limits.

## Known limits

- **No published hardware results.** Trials with partner factories are under way. No measured cut, controller run or maker-simulator run (URSim, KUKA.OfficeLite, RobotStudio) is published with this release.
- **Collisions.** Per-sample checks run only when switched on. A posted program is not shown to be free of collisions. Tool-body clearance from the stone is shown for the Finish step of one example only.
- **Statue example.** Planning only. The plan has no cable limit and the tool body is in uncut stone at 45 samples. It cannot be milled as it stands.
- **Cable twist.** A rule exists. The statue does not plan under it and there is no hardware data.
- **Adaptive paths.** The tolerance is asserted on smooth terrain and on terrain with 3-unit steps, for four cutter shapes. Other terrains and cutters are not covered.
- **Wire planning.** The sweep, order, reach and frame checks cover designed parts. No example sweep passes all checks yet. The stone distance is a lower bound.
- **Wire bow.** Reported only. It is not compensated.
- **Robot data.** 41 robots were checked against the makers' documents and 89 values corrected. Four ranges are unsettled and three robots are not verified.
- **Test suite.** The Python suite passes on one machine with all extras and the compiled core. It fails without them.
- **Platforms.** Linux was run once under WSL with one GUI-label failure. B-rep results hold for one kernel version on one platform.
- **Speed.** No speed claim is made. Statue planning took 17 to 115 minutes in the recorded runs.
- **Interface.** The studio interface has had no usability check by a second person.

## Build

```sh
cmake -S . -B build && cmake --build build --config Release && ctest --test-dir build -C Release
cd lean && lake exe cache get && lake build
cd python && pytest
```

What CI runs and what it does not: `docs/PLATFORMS.md`, section Continuous integration.

## Bindings

The C++ core is written once. Python bindings are generated with [rosetta](https://github.com/rosetta-bindings/rosetta), using C++26 reflection on a clang-p2996 host. The generated sources are then compiled with ordinary compilers, including MSVC for Blender's Python. This is in progress.

## Data and cells credited

Quarra Stone published ROBOmove backups of their KUKA KR 480 MT and KR 500 stone-milling cells in the public repository [Q-LAB](https://github.com/brnmsmith/Q-LAB): tool tables, end effectors, work-table frames, parameter ranges, program fragments and meshes. lithocam reads those files from a local clone at run time (`LITHOCAM_QLAB`, default `external/Q-LAB` beside the checkout) and does not redistribute them. The repository has no licence file, so none of its files or contents is in this repository. Imported tools and spindle presets carry the source "Quarra Stone Q-LAB (ROBOmove backup)". The KR 480 R3330 MT and KR 500 R2830 MT cells (`cells/`) use dimensions from KUKA's public KR 500 FORTEC manual. See `docs/ROBOMOVE_IMPORT.md`.

ABB IRB 6700 model from ROS-Industrial abb_irb6700_support, Apache-2.0 ([ros-industrial/abb](https://github.com/ros-industrial/abb), branch noetic-devel, package version 1.5.0). The `irb6700` cell (`cells/irb6700.urdf`) takes its joint origins, axes and limits from `urdf/irb6700_200_260_macro.xacro`, expanded by hand into a plain URDF, and `cells/meshes/irb6700/` holds the package's visual and collision STL meshes unchanged, with the licence text (`LICENSE`) and the credit (`NOTICE`). The two balancer mimic joints of the xacro are left out.

Plug-in posts from ROS-Industrial robodk_postprocessors, Apache-2.0 ([ros-industrial-attic/robodk_postprocessors](https://github.com/ros-industrial-attic/robodk_postprocessors), commit d7e6c1c, copyright 2017 RoboDK Software S.L.). `python/src/lithocam/posts_compat/vendor/` holds its 65 post files and their toolbox `robodk.py` with every original header, the licence text (`LICENSE`) and the credit (`NOTICE`, which lists the six files lithocam modified). See `docs/POSTPROCESSORS.md`, "Plug-in posts".

## How to cite

Cite the software with the data in `CITATION.cff` (on GitHub: "Cite this repository"):

> Murugesan, L. (2026). lithocam: an open CAM layer for stone (0.1.0a1). Zenodo. https://doi.org/10.5281/zenodo.24643213

DOI of this version: [10.5281/zenodo.24643213](https://doi.org/10.5281/zenodo.24643213). DOI of all versions (resolves to the latest): [10.5281/zenodo.24643212](https://doi.org/10.5281/zenodo.24643212). Results in this version come from simulation, tests and review (see Known
limits).

## Licence

Apache-2.0. GPL code (for example BlenderCAM or animaquina) is never copied into lithocam. Those projects can use lithocam.
