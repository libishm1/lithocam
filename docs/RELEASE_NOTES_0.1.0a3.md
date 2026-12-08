# lithocam 0.1.0a3 release notes

Status: simulation and dry-run alpha. Date: 2026-12-08. Tag `v0.1.0a3`. GitHub release "lithocam 0.1.0a3 (alpha)".

> **READ FIRST**
> This is a simulation and dry-run alpha. It is not verified on hardware.
> Posts carry this banner: "not verified on hardware; check in the robot maker's simulator and dry-run with the
> spindle off before any cut". Some files can lack it (`docs/KNOWN_GAPS_0.1.0a3.md`, section 2). Treat a file without it
> as unchecked.
> Use the posts to simulate. Run them in the robot maker's simulator. Dry-run with the spindle off.
> Do not cut stone with a program you have not checked yourself.
> The independent checker is experimental and off by default. Turn it on with `LITHOCAM_VERIFY=1`. A pass is not proof.
> Known S1 and S2 gaps not fixed in this release: `docs/KNOWN_GAPS_0.1.0a3.md` (also attached on the release page) and
> `SECURITY.md`. Read them before you post anything.

lithocam is free, open stone CAM for robots under Apache-2.0. This is an alpha, not a beta. Beta waits for real test
cuts in marble and granite. No measured cut and no run on a real controller is published. It follows 0.1.0a2
(`docs/RELEASE_NOTES_0.1.0a2.md`). The full list of changes is in `CHANGELOG.md`.

## Highlights

- **Strict wrist and link rules.** The wrist window (axes 4 plus 6) defaults to 180 degrees as an `EXAMPLE` value until
  measured. Arm-configuration changes inside a link are refused. Large axis turns with the spindle running are refused.
  Milling moves never tilt the tool above horizontal. Touch counts as a hit (clearance plus 0.26 mm). Long wrist turns
  use a controlled unwind at a set pose with the spindle off.
- **Swept collision checks and enclosure bodies.** Every move is swept for collisions when collision checking is on.
  Enclosure bodies and the per-cell tool-direction cone are checked at plan and post time and drawn in 3D. An Open cell
  (no enclosure) switch requires a written reason.
- **Cell setup page.** One checklist drives the Cell setup page, the Problems panel and the post gate. Values marked
  `EXAMPLE` never satisfy a machine post from Studio or `Session.post`. Examples post `SIMULATION ONLY`. The `save_run`
  helper skips this gate (`docs/KNOWN_GAPS_0.1.0a3.md`, section 2).
- **Paged KRL and RAPID posts, plus native FANUC TP.** Long KRL and RAPID programs post as a folder of pages with a
  wrapper, inputs digest, version and per-page SHA-256, read back in call order. A native FANUC TP writer posts joint
  positions with `FINE` moves and strict line-by-line read-back.
- **Simulator runs.** URScript posts for UR10e, UR20 and UR30 passed URSim 5.26 (UR10e 483 of 483 dome points, UR20 and
  UR30 484 of 484 each). RAPID posts ran on an ABB IRC5 virtual controller (IRB 6700, RobotWare 6.16): wire saw 42 of
  42, joints 11 of 11, I/O waits 3 of 3, spindle dome 475 of 489. KUKA and FANUC are read-back only.
- **UR20 and UR30 cells.** Kinematics and lithocam's own collision shapes ship in the repo. UR's meshes are never in the
  repo; fetch them with `tools/fetch_ur_meshes.py --accept-ur-terms`. Studio shows UR's copyright line when fetched
  meshes are drawn.
- **Studio UI pass and Linux fix.** The 3D view takes at least half the window width, with `Fit part` and `Fit cell`,
  one primary action (`Generate program (F5)`), a refusal reason beside `Post`, and an always-visible alpha notice in
  the status bar. The Linux Studio freeze when drawing the tool cone on PySide6 6.12.1 is fixed.
- **Governance and verification docs.** The repo adds `VERIFY.md`, `SECURITY.md`, `CONTRIBUTING.md`, `BUG_BOUNTY.md`,
  `docs/SPINDLE_TEMPLATE.md` and `examples/spindles/my_spindle.json`.

## What is new

### Strict wrist, link and tool-upright rules

- The planner checks every non-cutting milling move so the tool axis never points above horizontal. A joint move that
  breaks the rule is replaced by linear moves or refused.
- The wrist window (axes 4 plus 6) defaults to 180 degrees as an `EXAMPLE` value until measured for your cell.
- Arm-configuration changes inside a link are refused. A large axis turn with the spindle running is refused.
- Touch counts as a hit (stated clearance plus 0.26 mm).
- Controlled unwind runs at a set unwind pose with the spindle off.
- Home can be taken in the work configuration, and a plan can be split where the configuration changes.

Because the new rules refuse wrist moves that 0.1.0a2 allowed, more samples are refused as unreachable on the benchmark
reliefs (see the table below).

### Enclosure bodies, cone and Cell setup page

- Enclosure bodies and the per-cell tool-direction cone are checked at plan time and post time and drawn in the 3D view.
- An Open cell (no enclosure) switch is available when a cell has no physical enclosure; it requires a written reason.
- The Cell setup page groups robot and controller, cables, clearances, axes, link limits and unwind pose, enclosure and
  cone, cell routines, FANUC frame numbers and spindle/end effector in one place. A `.lcc.json` cell file can be reused
  across stations.
- Data-sheet values carry a source, accepted starter values carry a reason and banner, and entered values are typed or
  taught. `EXAMPLE` values never pass a machine post from Studio or `Session.post`.
- A spindle template ships at `examples/spindles/my_spindle.json` with a guide in `docs/SPINDLE_TEMPLATE.md`.
- Station keys hash referenced file contents rather than paths and timestamps. Saved plans and roughing records from
  0.1.0a2 are not reused.

### Post writers, paging, plug-ins and load diagrams

- **Paged KRL and RAPID.** Programs above a controller's sourced line limit post as a folder containing a wrapper and
  numbered pages. Every file carries page count, plan key, inputs digest, version and per-page SHA-256. The folder is
  written to a temporary location, read back in call order and renamed atomically.
- **Native FANUC TP.** Joint-only targets, `FINE` moves only, no `CONFIG`, no `PAYLOAD` line, no paging and no external
  axes (E1/E2). Read-back checks every line against the plan. Set the payload on the controller before any run.
- **Plug-in posts (`SIMULATION ONLY`).** 21 vendored posts are `SIMULATION ONLY` (marked by `_SIMONLY` file or folder
  name and warning file). Plug-ins `aubo`, `cpr` (linear) and `universal_robots_sync` are refused because they write
  malformed XML.
- **Load diagram checks.** Wire-saw and tool loads are checked against the robot's load diagram at post time. Negative
  Lz and corrupt inertia are refused, and load lines are kept on every page.
- **Default program name.** The default program name is `Program1`, because RAPID refuses `Main`.

### Independent checker and opt-in GPU kernels

- **Independent checker (`LITHOCAM_VERIFY=1`).** Experimental and OFF by default. It re-checks posted programs with
  separate sampling and collision code. It has open S1 and S2 gaps in `docs/KNOWN_GAPS_0.1.0a3.md` section 1; do not
  rely on a pass.
- **Opt-in GPU clearance and swept kernels (`LITHOCAM_GPU_CLEAR=1`).** GPU code first shipped in 0.1.0a2 for inverse
  kinematics, distance fields and height maps. 0.1.0a3 adds clearance, contact and swept kernels. It is OFF by default.
  In quiet-window benchmarks it produced identical results to the CPU (0 sample differences), at 0.7 to 0.9 times the
  CPU speed (not faster on these cases).

### Studio UI pass

- The 3D view occupies at least half of the window width.
- Added `Fit part` and `Fit cell` camera actions, one primary workflow action (`Generate program (F5)`), an inline
  refusal reason beside `Post`, and an always-visible alpha notice in the status bar.
- Fixed a Linux Studio freeze when drawing the tool cone on PySide6 6.12.1.

## Verification, simulators and speed

### Full test suites (release candidate `39e85cb` plus later fixes)

- **Windows (before the last fixes):** 6,132 tests, 2 failures, 0 stalls. The 2 failures were a pinned dome digest (fixed, now
  platform-independent) and a Studio post-gate display cache that missed a case (a real S4 bug, fixed with a test).
- **Linux (WSL Ubuntu 24.04, root):** 6,148 tests, 7 failures, 0 stalls. Five failures are root-only `DID NOT RAISE`
  checks (root ignores read-only file permissions) and the other two are the same two as on Windows.
- **GitHub CI (Windows and Linux, tier 1: the slow test files run nightly):** the first runs found a Linux bug that only a normal
  user can see. The cleanup of written and sandbox folders removed the search bit of folders, so temporary folders stayed behind and
  the plug-in posts failed with "Permission denied". Our own runs were as root and could not see it. It is fixed (folders keep read,
  write and search). CI also found Studio layout tests that depend on fonts, fixed in the Studio (dock minimums, a narrow-window
  header) and in the tests. The release commit passes every CI job.
- Strict expected failures (`xfail`) track known gaps in `docs/KNOWN_GAPS_0.1.0a3.md`.
- Real-Tesseract swept-cache regression tests and arm-configuration early-stop planted-fault tests ship in the repo.

### Simulator runs

- **URSim 5.26 (UR10e, UR20, UR30):** All four programs (joints, linear, I/O waits, dome) passed on each robot with no
  protective stop. Dome waypoints reached: UR10e 483 of 483, UR20 484 of 484, UR30 484 of 484.
- **ABB IRC5 virtual controller (IRB 6700, RobotWare 6.16):** Wire saw 42 of 42, joints 11 of 11, I/O waits 3 of 3
  passed. Spindle dome reached 475 of 489 points, with the controller skipping very short steps (known gap); fine points
  were judged within 0.3 mm. No OmniCore run yet.
- **KUKA (KRL) and FANUC (TP):** Verified by read-back and strict line checks only. No simulator or robot run yet.

### Planning speed and unreachable counts (quiet machine, CPU, coarse cases)

Planning time is slower on 4 of 5 cases (up to 2.1 times) than 0.1.0a2, because every move is now swept for collisions
and every program is read back and gated. Verdicts of the pose-ladder fix are identical to the version before it in all
5 cases. More samples are refused as unreachable than in 0.1.0a2 because the strict wrist and link rules refuse wrist
moves that the old code allowed.

| Case | CPU collisions on: 0.1.0a2 -> 0.1.0a3 | Unreachable (collisions on): 0.1.0a2 -> 0.1.0a3 | Unreachable (collisions off): 0.1.0a2 -> 0.1.0a3 |
|---|---|---|---|
| `relief_kr120` | 81.1 -> 164.4 s | 21 -> 55 | 2 -> 2,755 |
| `relief_irb6700` | 55.8 -> 101.6 s | 175 -> 208 | 170 -> 3,918 |
| `relief_ur10e` | 248.8 -> 232.4 s | 60 -> 3,883 (of about 92,600) | 19 -> 424 |
| `disc_saw_kr120` | 4.3 -> 9.1 s | 0 -> 0 | 0 -> 0 |
| `disc_comb_ur10e` | 4.0 -> 7.2 s | 0 -> 0 | 0 -> 0 |

Opt-in GPU (`LITHOCAM_GPU_CLEAR=1`) on the same 5 cases: 0 sample differences from CPU, 0.7 to 0.9 times CPU speed (not
faster on these cases).

### Bugs found and fixed during release gate work

- **Spinning disc saw and upright rule (S2, fixed):** A spinning disc saw was wrongly counted as covered by the
  tool-upright rule.
- **Pose ladder repeated 3x (speed, fixed):** The arm-configuration re-plan ran the 5-axis pose ladder three times when
  doomed candidates failed. Early stop reduces this to one ladder run with identical verdicts across all 5 benchmark
  cases.
- **Wire planner wrist-window sample (S3, fixed):** A wire planner sample outside the wrist window was fixed.
- **Linux Studio cone freeze (fixed):** Drawing the tool cone froze Studio on Linux under PySide6 6.12.1.

## Install

Download the assets for your system from the GitHub release page. The wheels and the apps are built and gated by CI when the tag is pushed, so the assets appear on the release page after those builds finish.

**App (no Python).**

- Windows 10/11 x64: `lithocam-studio-0.1.0a3-win64.zip`. Unpack to a writable folder and run `lithocam-studio.exe`.
  SmartScreen warns because the file is unsigned: choose "More info", then "Run anyway".
- Linux x64 (Ubuntu 22.04 or newer): `lithocam-studio-0.1.0a3-x86_64.AppImage`, or the tarball. Run `chmod +x` on the
  AppImage, then start it. Without FUSE, use `--appimage-extract-and-run`.

**Wheel (Windows x64 and Linux x64, Python 3.11, 3.12, 3.13).**

```sh
pip install lithocam-0.1.0a3-<tags>.whl
lithocam-studio --check
```

Extras (`studio`, `mesh`, `ruled`, `brep`, `robot`, `features`, `gpu`) are listed in `README.md`.

**Source.**

```sh
pip install -e "python[test,studio,mesh,ruled]"
```

A source install needs a C++ compiler, CMake and nanobind. See `docs/PLATFORMS.md`.

## Upgrading from 0.1.0a2

- Re-plan every station. Station keys changed, so cached plans and saved roughing records from 0.1.0a2 are not reused.
- Open each cell on the Cell setup page and enter or teach walls (or enable Open cell with a reason), unwind pose, link
  limits, safe height, axis roles, body clearance and controller generation.
- Rename saved RAPID programs from `Main` to `Program1`.
- For FANUC TP, enter the user frame and tool frame numbers on the Cell setup page, and set `PAYLOAD` on the controller.
- Treat every native and plug-in post as a simulation file until you check it in the maker's simulator and dry-run with
  the spindle off.

## Known limits

Read `docs/KNOWN_GAPS_0.1.0a3.md` before posting anything. It lists every open S1 and S2 gap, what to do, and the
0.1.0a4 plan. Key limits:

- **Simulation and dry-run alpha only.** Not verified on hardware. No measured cut and no real-controller run is
  published.
- **Known S1 and S2 gaps remain open** in the experimental independent checker, post writers and read-back (KRL, RAPID,
  G-code, plug-ins, `save_run`), cached plans and Studio post-dialog state checks, and two-axis positioners. See
  `docs/KNOWN_GAPS_0.1.0a3.md`.
- **Two-axis positioners.** Treat two-axis positioner programs as simulation files only.
- **KUKA and FANUC simulators.** No `KUKA.OfficeLite` or `FANUC ROBOGUIDE` run yet; read-back and line checks only. No
  ABB OmniCore run yet.
- **Examples menu.** The KR120 disc-saw example is not in the Examples menu (known gap).
- **Materials.** Stone is the tested pipeline. Wood choices exist with partial data; verify feeds with your tool maker.
  Foam is not supported yet.
- **Plug-in posts.** 21 vendored posts are `SIMULATION ONLY`. Plug-ins `aubo`, `cpr` (linear) and
  `universal_robots_sync` are refused.
- **Unsigned apps and Linux AppImage.** Standalone apps are unsigned. The Linux app omits Tesseract robot planning
  because the Tesseract wheel requires glibc 2.39.

## Words used here

- **Read-back:** lithocam parses the written program file again and compares it against the plan before handing it out.
- **Station key:** a content hash of the station and its referenced files. A changed key triggers a re-plan.
- **E1, E2:** external axes (E1 turntable or positioner axis, E2 second external axis).
- **FINE, CONFIG:** FANUC motion terms (`FINE` stops at the target; `CONFIG` is arm configuration).
- **Inputs digest:** a hash of the plan inputs written into every page of a paged program.
- **SIMULATION ONLY:** a post that must not be loaded on a machine; its file or folder carries that marker.

## Citation

DOI of this version: [10.5281/zenodo.24981217](https://doi.org/10.5281/zenodo.24981217). The all-versions DOI
`10.5281/zenodo.24643212` always points to the latest release. See `CITATION.cff`.
