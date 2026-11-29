# lithocam 0.1.0a1 release notes

Status: alpha, simulation only. The version is a proposal until the release is cut. No tag exists.

lithocam is an open CAM layer for stone. This release adds scanned stock, wire planning, a B-rep worker, body and
cable checks, and corrected robot data. It follows the public commit 9898f5f. The full list is in `CHANGELOG.md`.

## What is new

- **B-rep worker.** STEP files are read and written with exact faces in a separate process. Modelling operations and
  a body record run there. Ruled-surface analysis through the worker equals the direct analysis on six STEP files.
  Verified on one kernel version and one platform.
- **Scanned stock.** Import a scan, repair holes and openings, register it from picked points, and test whether a
  part fits inside. The fit is decided on a lower bound of the margin.
- **Wire planning for designed parts.** Sweeps, cut order, reach and a swept-frame check. The checks are sound by
  independent review. Every example sweep is refused today, and the planner is not wired into the studio.
- **Wire roughing of scans.** Silhouette wire cuts that keep the allowance. In simulation with example values, the
  statue keeps stone close to the hand-made profiles and holds the stated allowance.
- **Stone guard.** A finishing step is checked against the stone the roughing left, sample by sample.
- **Body clearance and cable allowance.** You enter both. Without cable data nothing posts.
- **Disc comb roughing.** Geometry planner and verifier. No robot motion.
- **Studio.** Model stack, named selections, scan contours, leftover colour map, progress and cost views, a
  launcher for Windows and Linux.
- **Robot data.** Maker values checked for 41 robots, with corrections.
- **Optional GPU kernels.** The CPU code is the reference.
- **Agent skills.** Prompts and recipes to drive lithocam.
- **Posts read back.** Every post is read back and compared with the plan (code read, not rerun in this review).
- **Cutter kernel.** The C++ core is correct for flat, ball, bull-nose, cone, profile and disc cutters over the
  tested ranges: property cases, mutation tests and a differential test against an independent library, sanitizer
  clean.

- **CNC saws.** A machine layer for gantry machines, a 5-axis bridge saw with straight, mitre and stepped cuts,
  and a slab workflow with shared kerf, sink cutouts and listed remainders. A 5-axis gantry wire saw layout
  with a turntable indexed between sweeps.
- **Calibration inside the cable allowance.** The calibration steps plan their poses inside it or refuse.

## Known limits

Read these before you use a result.

- **No published cuts.** The CAM layer is under test with partner factories in India and the Middle East. No
  measured cut is published with this release.
- **No published controller or vendor-simulator runs.** No controller run or maker-simulator run is published
  with this release.
  Posts are for simulators until a cell passes its own hardware gate.
- **Collision checks are sampled and optional.** The discrete per-sample check runs when you switch it on. The
  default is off. A posted program is not shown to be free of collisions.
- **Tool bodies against the stone present.** The clearance check holds for the Finish step only, with an example
  clearance. The Detail step is not covered to the same level.
- **The statue example is not ready to mill.** The roughing plan leaves stone out of reach, and finishing is then
  refused. A step whose cuts are all left out posts nothing.
- **Wire bow is reported, not compensated.** The lag model is wrong off-centre.
- **Cable data is required to post.** Cable twist is limited by a rule that exists. There is no hardware data. The
  statue does not plan under the rule.
- **Disc saw steps are not planned within the cable allowance.** The example prints NOT POSTED with the reason.
- **Four library robots are unverified:** `fanuc_m6ib`, `motoman_mh5`, `staubli_tx90`, `cpr_mover6`. No maker
  document was found.
- **Six ranges are unsettled** on four robots: `nachi_mz07` (J2, J3), `comau_nj220_foundry` (Joint_2, Joint_3),
  `comau_ns16hand` (Joint_2), `fanuc_lrmate200id` (joint_3). Loading one warns.
- **Adaptive paths.** The test accepts twice the stated tolerance. A review measured 34 and 53 percent over on
  stepped terrain. Do not rely on the tolerance there.
- **Planning is slow.** Statue planning took 17 to 115 minutes in recorded rounds. No speed claim is made.
- **Tests depend on the setup.** The Python suite passed on one Windows machine with all extras and the compiled
  core on the release head: 3,137 passed, 269 skipped, 150 expected failures (2026-11-29). Without the extras it reports skips with reasons.
- **Linux.** A full run in WSL (Ubuntu 22.04) on the release head on 2026-11-29 had 2,724 tests with 0 failures, 0 errors and 172 skipped. The planner on Tesseract does not run on Linux.
- **CNC saws use example machines.** The bridge saw and gantry wire saw files carry labelled example dimensions from
  makers' published ranges and assumed values where none is public. They match no real machine. Cut order,
  plunge and overcut rules are named heuristics; a fabricator's review is pending. The studio does not show CNC
  machines yet. Wire bow, lag and sag are reported, not compensated.
- **Known gaps in older checks, found in review and not yet fixed.** (1) The part distance field of the statue
  planner reads fully clear outside its grid, so its early check can pass a large tool body just outside the
  grid; the collision check at posting still applies. (2) Roughing links are checked against the part and
  table, not against the stone still present. (3) A roughing rapid to 2 mm over a level can overlap stone at the
  first point of a run. (4) Inverse-time blocks on a table-type machine are not checked against the machine's
  axis rates. (5) Some API calls still carry default physical values (work frame, stock margin, turntable size).
- **Feature recognition is pinned.** The stone feature layer is recorded against quiddity 0.4.9 and the extra pins
  that version. quiddity 0.6.0 reports a new family (fillet_chains), which lithocam keeps as `unmapped`.
- **Interface.** Usability is not established. A user check is pending.
- **Proofs.** 75 theorem and lemma statements are in `lean/`, proved in Lean on idealised geometry. Other modules rest on tests.
- Values marked "example" or "PLACEHOLDER" are not maker data. Enter your own.

## Breaking changes for users of 9898f5f

- **Cable data is required to post.** Call `Session.set_cable_allowance` (or set `Station.cable_allowance`) with a
  measured limit or the geometry rule. A simulation placeholder never posts. A turntable needs its own entry or the
  statement that no cable turns with it. Unknown keys raise `CableInputError`. There is no default torsion rating.
- **Body clearance per class.** Set `Session.set_body_clearance` for shank, holder, spindle and arm against stock,
  table and pedestal. An unset class is 0 mm and every result carries `no_body_clearance`.
- **`recess_mm` is required** on `ScannedStock` when repair closed any opening. It alone bounds the unseen recess.
- **Finishing needs a roughing record.** A statue finishing step with no record of the roughing before it refuses.
- **No physical defaults.** No built-in clearance, torsion rating or recess value remains.
- **Robot limits changed.** Values were corrected. Replan programs made on the old limits.
- **Stricter inputs.** `TriMesh` refuses a NaN or infinite cell. Scan stock refuses a negative allowance and
  non-finite input. Wire planning refuses sweeps it once passed.
- **Removed.** The `accept_for_current_part` keyword of `restore_ruled_path` (the method stays) and the cable test shortcut.
- **Defaults changed.** GPU stock where available, worker count at half the physical cores, link tiers on.

## Install

Python package without the compiled core. The pure-Python parts run. Tests that need the core skip with the reason.

```sh
pip install -e "python[test]"
```

Extras: `features` (Python 3.11 or newer), `ruled` and `brep` (OpenCascade bindings), `robot` (Tesseract; the
planner does not run on Linux), `mesh`, `studio`, `gpu`.

With the compiled core:

```sh
pip install -e "python[test,studio,mesh,ruled]" nanobind
cmake -S bindings -B build_py -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$(which python)"
cmake --build build_py --config Release
cmake -S . -B build && cmake --build build --config Release && ctest --test-dir build -C Release
```

Set `LITHOCAM_CORE` to the folder holding the built module, or run `lithocam-studio --check` to find it. On Windows use
a Visual Studio 2022 prompt. On Linux use Python 3.11 or newer. `LITHOCAM_FORCE_CPU=1` keeps every kernel on the CPU.
See `docs/PLATFORMS.md`.

## Tests and CI

- Local: `cd python && pytest -m "not slow"` for tier 1, `pytest` for every test, `ctest` for the C++ properties.
- CI (`.github/workflows/ci.yml`) runs on pull requests, on pushes to main and integrate branches, nightly and by
  hand. Tier 1 leaves out the slow files. Tier 2 (nightly) runs every test. A commit message with `[skip ci]` skips
  push and pull request runs.
- Jobs: `nocore` (package alone on Linux and Windows, Python 3.9 and 3.12), `core` (compiled core, three shards per
  system, Linux and Windows), `cpp` (CMake and ctest), `sanitize` (sanitizer ctest), and on request `lean` (no
  `sorry`) and `studio_pictures`.
- Passing tests do not show that a toolpath or simulation looks right. Check results by eye.
