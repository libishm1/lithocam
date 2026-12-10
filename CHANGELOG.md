# Changelog

All notable changes are listed here. The format follows Keep a Changelog. The project is pre-release. Its results come
from simulation, tests and review. No measured cut or controller run is published with this release. Read
`docs/RELEASE_NOTES_0.1.0a3.md` and `docs/KNOWN_GAPS_0.1.0a3.md` before you use a result.

## [0.1.0a3.post1] - 2026-12-10

Tag `v0.1.0a3.post1`. A packaging fix for 0.1.0a3; no change to planning, checking or posting.

### Fixed

- manifold3d 4.0.0 (released after 0.1.0a3) removed `FillRule` and `Manifold.compose` and reports meshes differently,
  which broke the mesh features (3D printing geometry, trimming, statue mesh, mesh simplification, SDF segmentation) for
  anyone installing `lithocam[mesh]`. The `mesh` extra now asks for `manifold3d>=3.0,<4`. Support for manifold3d 4
  is planned for 0.1.0a4.

## [0.1.0a3] - 2026-12-08

Tag `v0.1.0a3`. A normal GitHub release titled "lithocam 0.1.0a3 (alpha)". Release notes:
`docs/RELEASE_NOTES_0.1.0a3.md`. Known S1 and S2 gaps: `docs/KNOWN_GAPS_0.1.0a3.md`. Simulation and dry-run alpha; not
verified on hardware.

### Added

- Strict wrist, link and tool-upright rules: 180 degree default wrist window (axes 4 plus 6, `EXAMPLE` until measured),
  no arm-configuration change inside a link, large axis turns with the spindle running refused, tool never above
  horizontal on milling moves, touch counts as a hit (clearance plus 0.26 mm), and controlled unwind at a set pose with
  the spindle off.
- Cell setup page and `.lcc.json` cell reuse, driving the Problems panel and the post gate. `EXAMPLE` values never
  satisfy a machine post from Studio or `Session.post`.
- Enclosure bodies, Open cell (no enclosure) switch with a required reason, and the per-cell tool-direction cone checked
  at plan and post time and drawn in 3D.
- Paged KRL and RAPID posts (folder of pages with wrapper, inputs digest, version, per-page SHA-256 and read-back in
  call order) and a native FANUC TP writer (joint targets, `FINE` moves, strict line-by-line read-back).
- UR20 and UR30 cells with kinematics and built-in collision shapes (`tools/fetch_ur_meshes.py --accept-ur-terms`
  fetches UR meshes; Studio shows UR's copyright line when drawn).
- Opt-in GPU clearance, contact and swept kernels (`LITHOCAM_GPU_CLEAR=1`, OFF by default; identical verdicts to CPU,
  0.7 to 0.9 times CPU speed on the benchmark cases) and an experimental independent checker (`LITHOCAM_VERIFY=1`, OFF
  by default, known gaps in `docs/KNOWN_GAPS_0.1.0a3.md`).
- Load diagram checks at post time, spindle template (`examples/spindles/my_spindle.json`, `docs/SPINDLE_TEMPLATE.md`),
  real-Tesseract swept-cache tests, arm-configuration early-stop regression tests, and governance docs (`VERIFY.md`,
  `SECURITY.md`, `CONTRIBUTING.md`, `BUG_BOUNTY.md`).

### Changed

- Every move is swept for collisions when collision checking is on, and every program is read back and gated; coarse
  CPU planning is slower on 4 of 5 benchmark cases (up to 2.1 times) and strict wrist/link rules refuse more samples as
  unreachable than in 0.1.0a2.
- 21 vendored plug-in posts are `SIMULATION ONLY`; plug-ins `aubo`, `cpr` (linear) and `universal_robots_sync` are
  refused. Default program name changed to `Program1` for RAPID compatibility. The KR120 disc-saw example is removed
  from the Examples menu (known gap).
- Studio UI pass: 3D view at least half the window width, `Fit part` and `Fit cell`, one primary action
  (`Generate program (F5)`), refusal reason beside `Post`, and an always-visible alpha notice in the status bar.

### Fixed

- Spinning disc saw wrongly counted as covered by the tool-upright rule (S2).
- Pose ladder repeated 3x during arm-configuration re-plans (identical verdicts across all 5 benchmark cases).
- Wire planner wrist-window sample outside the limit (S3).
- Linux Studio freeze when drawing the tool cone on PySide6 6.12.1.

## [0.1.0a2] - 2026-11-30

Tag `v0.1.0a2`. A normal GitHub release titled "lithocam 0.1.0a2 (alpha)". Release notes: `docs/RELEASE_NOTES_0.1.0a2.md`.

### Added

- Stone model of the statue planner: the roughing is credited per posted cut, joined across cuts. The joined credit
  shrinks by `path_accuracy_mm` plus a stated corner tolerance, and there is no default path tolerance.
- Blank clip: the stone model holds no stone outside the blank the roughing starts from.
- Independent stone check `python/tools/stone_check.py`: posted Finish and Detail samples against the blank minus the posted
  roughing sweeps, numpy only, no lithocam import.
- The part field outside its grid is a 1-Lipschitz lower bound, not clear (O60).
- Finishing engagement rule `stone_engagement_mm` (O69), with no default value: a cut sample with stone above the
  part by more than the stated limit in the cutting part of the flute is left out (cause `stone_engagement`). The
  rule is never skipped on a finishing step. The statue example reports its named refusal when there is no roughing
  chain and no stone model.
- Review fixes of the stone guard: sound without parity flags, with open blanks and with unplaced drops; a
  non-finite coordinate in the statue field reads NaN.
- Statue roughing: exits checked before planning, a shorter retract on a bad exit, an optional floor per setup, a
  cause ledger in the plan, and `python/tools/rough_close.py` to close a roughing program on the cuts it posts.

- Binary wheels (Windows x64, Linux x64; Python 3.11, 3.12, 3.13) with the compiled core inside the package.
  The build backend is scikit-build-core (`python/pyproject.toml`, `python/CMakeLists.txt`); the CI is
  `.github/workflows/wheels.yml`. The version is 0.1.0a2 in `python/pyproject.toml` and
  `python/src/lithocam/__init__.py`. `lithocam-studio` finds the bundled core; `LITHOCAM_CORE` still overrides it.
  The Linux CI wheel (`manylinux_2_28`) is unverified until the first CI run; a local Ubuntu 22.04 wheel passed.
- An editable or source install (`pip install -e python`) now needs a C++ compiler, CMake and nanobind.
- Standalone studio apps: a Windows zip, a Linux AppImage and a Linux tarball, built with PyInstaller from the
  wheels, with a release gate, verified third-party licences and an apps CI (`packaging/`,
  `.github/workflows/apps.yml`). The apps are unsigned. The Linux app has no robot planning (no Tesseract), because
  its wheel needs glibc 2.39.
- DOI 10.5281/zenodo.24689356 (all versions: 10.5281/zenodo.24643212). `CITATION.cff` and the README citation name 0.1.0a2.

### Fixed

- `linkplan` OMPL tier: a use-after-free on a Tesseract waypoint (the cast result was a temporary) crashed the process on Linux and Windows; the cast result is held now. The Linux planner works on glibc 2.39+ and is back in CI.

## [0.1.0a1] - 2026-11-29

The first pre-release after the public commit 9898f5f. The version is 0.1.0a1 in `python/pyproject.toml` and
`python/src/lithocam/__init__.py`. `CMakeLists.txt` and `cells/package.xml` carry 0.1.0, because they take numbers only.
Tag `v0.1.0a1`. DOI 10.5281/zenodo.24643213 (all versions: 10.5281/zenodo.24643212).

### Added

- B-rep worker: a separate process that reads and writes STEP with exact faces and applies modelling operations
  (modifiers, a body record, a corpus of hard cases). Ruled-surface analysis through the worker equals the direct
  analysis on six STEP files (`docs/BREP_WORKER.md`).
- Model stack and named selections in the studio, with Model and Select tabs, scan contours, selection repair,
  ruled-path clearing and a leftover colour map (`docs/MODEL_STACK.md`, `docs/SELECTION.md`, `docs/LEFTOVER_MAP.md`).
- Scanned stock import, hole and opening repair, registration from picked points, and a fit check of a part inside
  the scan (`docs/STOCK_SCAN.md`).
- Wire planning for designed parts: sweeps, cut order, reach and a swept-frame check (`docs/WIRE_PIPELINE.md`).
- Silhouette wire roughing of scanned shapes with an allowance check (`docs/WIRE_ROUGHING.md`).
- Disc comb roughing planner and verifier, geometry only (`docs/DISC_ROUGHING.md`).
- Stone guard: a finishing step on the statue is checked against the stone left by the roughing before it, with a
  per-sample gap in the result (`docs/COLLISION.md`, section 5).
- Body clearance per class (shank, holder, spindle, arm) against each obstacle class (stock, table, pedestal), set as
  Tesseract pair margins. `Session.set_body_clearance` and `Station.body_clearance` carry the values.
- Cable allowance: `Session.set_cable_allowance` and `Station.cable_allowance` take measured limits or a geometry
  rule, with a cable report on every program and the typed issue `CABLE_ALLOWANCE` at the Post gate.
- Robot data: maker values for the library robots, `KNOWN_UNVERIFIED` and `UNSETTLED_RANGES` lists, and a
  `RobotDataWarning` when a listed robot loads (`docs/ROBOT_DATA.md`).
- Statue planning: one arm configuration per step, regions, a wrist limit, named moves, a wrist branch option, a
  fallback chain for refused links, and link tiers (reuse, retreat) on by default.
- Mesh simplification, mesh segmentation, rulings on meshes, a tolerance profile and a motif corpus.
- Cutter shank, holder and extension as collision bodies, with a prefilter setting (`docs/COLLISION.md`).
- Optional float32 GPU kernels for kinematics, Z-map, SDF stock and mesh distance. The CPU code stays the reference
  (`docs/GPU.md`).
- Linux build, a cross-platform launcher (`lithocam-studio`, `lithocam-studio.sh`) and platform fallbacks
  (`docs/PLATFORMS.md`).
- Agent skills and recipes for cells, models, operations, collision, end effectors and checks (`skills/`).
- CI: tiered workflow with package-only, compiled-core, C++, sanitizer, Lean and studio-picture jobs
  (`.github/workflows/ci.yml`).
- Studio panels for progress, cost, states and choices (`docs/STUDIO_COST.md`, `docs/STUDIO_STATES.md`,
  `docs/STUDIO_CHOOSE.md`).

- CNC machine layer (`lithocam.machine`): a kinematic chain of prismatic and revolute axes read from one JSON
  machine file, with travel limits, exact inverse kinematics, typed refusals and generated URDF and collision
  files (`docs/MACHINES.md`). The G-code post takes it as `kinematics: "chain"`.
- 5-axis bridge saw (`lithocam.bridgesaw`): straight, mitre and stepped cuts, head rotation planned across the
  job, and a second read-back of the posted program (`docs/BRIDGE_SAW.md`). The example machine file carries
  labelled example dimensions and matches no real machine.
- Slab workflow (`lithocam.slabplan`): parts on a slab, shared kerf between neighbours, sink cutouts, a cutting
  order, freed pieces, and every remainder listed (`docs/SLAB_WORKFLOW.md`).
- 5-axis gantry wire saw layout `xyuvc` (`lithocam.wiresaw_gantry`): two column carriages, a turntable
  indexed between sweeps, every posted move checked against stone, part and fixtures (`docs/WIRESAW_CNC.md`).
- Calibration steps choose their joints inside the cable allowance; bad inputs and a turned table are typed
  refusals (`docs/CALIBRATION.md`).
- `CITATION.cff` and a "How to cite" section in the README.

### Changed

- Robot limits corrected against the makers' documents: values across 41 robots. Programs planned on the old
  values differ. Plan again.
- Stone guard keeps the motion-check growth on every check, uses the stone present on link moves before the links
  are planned, and leaves out moves that lead to no posted cut.
- Planner: one arm configuration per step, a compiled guard query, a V-tool gouge lift, a depth-inside rule, a
  one-sided planning mesh and shared plan files.
- Defaults: GPU stock simulation on where a GPU exists, workers at half the physical cores (capped at 8 and by
  memory), roughness segmentation by the tensor measure, retreat and reuse link tiers on.
- Speed: batch drop-cutter, exact Z-map cutter cases, nearest-first wraps, faster fine-stock setup and edge
  detection. Results are bit-identical where the commit notes say so.
- Scan stock: `ok` is decided on the lower bound of the margin, not on the lattice minimum.
- Wire planning: the stone distance is a lower bound of the model, not the stone itself. Every example sweep is
  refused today (joint jump, fixture, lead gouge or sag).
- README and `docs/VERIFICATION.md` no longer state that every algorithm has a proof and a test.
- Tests that need the compiled core or an extra skip with the reason when it is missing.

### Fixed

- A statue step whose every cut is left out now posts nothing and keeps its guard (no held non-cutting moves).
- Scanned stock: the closed underside and every closed opening are no longer counted as certain stone; a negative
  allowance, non-finite input, clustered picks and coplanar picks are refused; the output grid is on the safe side.
- Wire planning: a single-pose sweep, a joint jump inside a cut and a missing frame body are refused and no longer
  read as clear; the wire is checked against the table over the whole cut; leads are checked against the fixture;
  chord sag is checked near the part.
- Wire roughing: seed cuts are checked for enclosure, minimum radius and the fixture; zero spline speed reads as
  infinite curvature; input errors are typed.
- A one millimetre stone fin on a coarse stock grid is now seen by the stone guard.
- Measured axis 4, axis 6 and axis 4 plus 6 cable limits are checked at post. A NaN neutral angle or joint row is
  never within a limit. The smaller of a measured and a derived limit applies.
- A worker without the compiled core answers `WorkerCoreMissing` and no longer crashes.
- Linux: tests close studio windows (a graphics driver crash), local checks write no crash dumps, GCC builds without
  floating-point contraction, the sanitizer job runs on two processes.
- The reasons beside Post show again after the toolbar hid them.

- G-code, inverse-time feed: a plunge directly after an approach on a table-type machine posted 2.2 times the
  programmed feed. The time now comes from the block that is posted.
- Disc saw: on an undercut mitre the lead points put the lower face of the blade under the slab top (0.85 mm at
  -45 degrees with a 3.2 mm kerf). The whole blade is now above the top at every bevel.
- Tests: the unseeded OMPL test accepts a refusal by the verification and retries; two Linux-only failures.

### Safety

- No cable data, no post. A simulation placeholder never posts. There is no default torsion rating, and unknown
  cable keys raise `CableInputError`.
- A body class without a clearance keeps 0 mm and every result and posted header carries the warning
  `no_body_clearance`. There is no built-in physical value.
- `TriMesh` refuses a NaN or infinite cell in C++ (`invalid_argument` naming the cell) and no longer picks a size
  for it.
- A finishing step with no roughing record refuses unless the caller allows it. A missing split report is unknown
  and refuses. A NaN reads as not clear.
- `recess_mm` is required when repair closed any opening of a scanned stock.
- Every post is read back and compared with the plan.
- Loading a robot on `KNOWN_UNVERIFIED` or `UNSETTLED_RANGES` warns.
- The step robot's numeric solver refuses a solution beyond the cable rule.

- The G-code read-back refuses every word it does not model (for example G91, G20, G92, work offsets the
  machine file does not state, cutter compensation, canned cycles, unknown G or M numbers). The writer scans its
  own output.
- The machine layer refuses non-finite axis values everywhere; they never read as inside a limit or as clear.

### Removed

- The `accept_for_current_part` keyword of `restore_ruled_path`. The method stays and has no override.
- The cable test shortcut. Tests enter labelled EXAMPLE cable data from `python/tests/cable_example.py`.
- Built-in physical defaults for body clearance and torsion rating.
- The README claim that every algorithm has a proof and a test.
