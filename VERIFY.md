# Verify lithocam yourself

lithocam makes safety claims about the robot programs it posts. This file tells you how to check those claims on
your own machine, for one frozen release: 0.1.0a3 (alpha). You need no account and no contact with the project.
Values marked **TO FILL AT RELEASE** are written when the release is frozen. Until then they are empty on purpose.

lithocam is alpha software. Its robot programs are for simulators only. Nothing here asks you to run a program on a
real machine, and you should not (see `SECURITY.md`, "Rules").

## 1. The claims and the tests behind them

| Claim | What it says | Tested by |
|---|---|---|
| C1 | No posted move collides at the stated clearances | B1, B2, B10, independent checker |
| C2 | Every posted sample is inside joint, external-axis and cable limits | B4, independent checker |
| C3 | The posted program equals the plan (read-back) | B5, B10, independent checker |
| C4 | Payload is inside the load diagrams; an unknown limit is "not checked", never "pass" | B6 |
| C5 | No physical defaults: missing cell data blocks a machine post | B7 |
| C6 | Stone left after roughing is reported with a cause | B8 |
| C7 | Speed-ups never change results | B9, equality tests in the suite |
| C8 | Same results on Windows and Linux | B9 (`compare`) |
| C9 | Posted programs are traceable to plan, inputs and version | B5 (program header) |
| C10 | Cobot speed values are advisory only | test suite |
| C11 | lithocam never writes safety-controller settings | B4 |
| C12 | Release supply chain (SBOM, signatures) | B12 |
| C13 | Planning is offline and collects no personal data | B12 (network check) |

B11 is the speed benchmark (section 8). B13 (studio journeys with screenshots) and B14 (pose accuracy and test cuts
on a real cell) are not part of this release's reproduction kit. B14 waits for a hardware gate.

## 2. Environment

1. Check out the release tag: **TO FILL AT RELEASE** (tag and commit).
2. Use Windows 10/11 x64 or Linux x64 with Python 3.11, 3.12 or 3.13.
3. Create a virtual environment and install the Python package with the extras the benchmarks use:

   ```sh
   python -m venv .venv
   .venv/Scripts/activate            # Linux: source .venv/bin/activate
   pip install -e "python[test,studio,robot,mesh,gpu]"
   ```

4. Get the compiled core. Either install the release wheel for your system, or build the core from `bindings/`
   (`bindings/README.md`) and set `LITHOCAM_CORE` to its folder. Core build id: **TO FILL AT RELEASE**.
5. Robot planning needs `tesseract-robotics`. Its Linux wheel needs glibc 2.39 or newer (`docs/PLATFORMS.md`).
6. Check the setup:

   ```sh
   cd python
   export PYTHONPATH=src             # PowerShell: $env:PYTHONPATH="src"
   python ../skills/lithocam-check/scripts/lc_check.py env
   ```

Set these for every run below, so runs on different machines compare:

| Variable | Value | Why |
|---|---|---|
| `PYTHONPATH` | `src` (from `python/`) | uses the checked-out code |
| `LITHOCAM_CORE` | your core folder | uses the core you name |
| `LITHOCAM_WORKERS` | `1` | one process; B9 varies this on its own |
| `LITHOCAM_PLAN_CACHE` | `0` | no cached plans |
| `QT_QPA_PLATFORM` | `offscreen` | no window needed |
| `LITHOCAM_VERIFY` | `1` | runs the independent checker on every post (section 7) |

For a CPU-only run also set `CUDA_VISIBLE_DEVICES=""` and `LITHOCAM_FORCE_CPU=1`.

Write down your environment with the results: OS and build, CPU, RAM, GPU and driver, Python version and the output
of `pip freeze`.

## 3. The qualification suite (BQS)

The benchmark runner ships in this release at `python/tools/bqs/`. Run it from `python/`.

```sh
# quick mode: small subsets, minutes; EXAMPLE values, not a qualification run
python -m tools.bqs run --release 0.1.0a3 --out records/quick --quick

# full mode: the qualification run
python -m tools.bqs run --release 0.1.0a3 --out records/full --config my_config.json

# only some benchmarks
python -m tools.bqs run --release 0.1.0a3 --out records/full --config my_config.json --only B1,B4

# compare the plan digests of two runs (for example Windows and Linux)
python -m tools.bqs compare records/full_windows records/full_linux
```

**The full-mode config.** Copy `tools/bqs/config_full_template.json` and fill every `null`. The runner refuses a
benchmark whose required value is `null`. The required values are the KUKA controller generation, the B4 pose
tolerances, and the B5 tolerances with their source. Values marked EXAMPLE come from the examples and tests. They
are not qualification values. Keep your filled config with your records.

**The GPU.** Set `"gpu_lock_held": true` only when no other process uses the GPU. Otherwise B1 runs the float32
kernels on the CPU device and B3 skips the GPU mutations.

**What each benchmark checks.**

| B | Check | Pass |
|---|---|---|
| B1 | Every collision engine is scored against exact-distance verdicts on a published corpus (sha256 checked) | 0 false clears |
| B2 | Every clear sample pair of the planned examples is resampled at 10x and 50x and checked by a swept cast | 0 contacts |
| B3 | Planted faults in each safety module; the named tests must fail | every safety fault caught |
| B4 | Targets at and beyond every joint, table and external-axis limit; no safety-controller file written | refused with a reason, never clamped |
| B5 | Each post is read back and re-checked with an own kinematic model; the header carries plan key, inputs digest and version | error within the stated tolerance |
| B6 | Load cases at and beyond the load diagram points | refused beyond; "not checked" where no data |
| B7 | Each required cell field is emptied in turn | red field, SIMULATION ONLY banner, machine post refused |
| B8 | Every left roughing sample has a typed cause | no sample without a cause |
| B9 | Plan digests over runs, worker counts, threads and the plan cache | one digest |
| B12 | SBOM, network refusal during planning and posting, OpenSSF checklist | SBOM written, 0 network attempts |

Each benchmark writes a dated record with its status: PASS, FAIL, NOT_AVAILABLE, INCOMPLETE or ERROR. A planted
fault whose text is not found in the code is an ERROR, never a pass. B3 restores every file it changes with
`git checkout` and refuses to touch a file with uncommitted changes.

Published records for 0.1.0a3: **TO FILL AT RELEASE** (location).

## 4. Expected digests

Compare your values with these. All are **TO FILL AT RELEASE**.

| Item | Expected |
|---|---|
| B1 corpus file (`tools/bqs/corpora/b1_corpus.json`) sha256 | TO FILL AT RELEASE |
| B9 plan digest, kr120 | TO FILL AT RELEASE |
| B9 plan digest, irb6700 | TO FILL AT RELEASE |
| B9 plan digest, ur10e | TO FILL AT RELEASE |
| SBOM sha256 | TO FILL AT RELEASE |
| Release wheels and apps sha256 | TO FILL AT RELEASE |

A different digest is a finding. Report it as a bug. If a safety verdict differs, report it privately
(`SECURITY.md`).

## 5. The unwind scan

The scan plans each example station with collisions on. For each stretch without cutting (before the first cut,
between cuts, after the last cut) it reports the joint travel. It flags:
- J1 travel over 90 deg (a repositioning swing);
- a wrist turn over 180 deg, measured as the largest of |dJ4|, |dJ6| and |dJ4 + dJ6| (an unwind);
- any joint travel over 180 deg.

Run it on the previous release and on 0.1.0a3, and compare the flagged stretches per example. This shows the gain
from the cable and transit rules of this release. The full statue stations are left out because they take long;
they belong in the benchmark protocol (section 8).

- Command and script path: **TO FILL AT RELEASE**.
- Before and after table: **TO FILL AT RELEASE**.

## 6. The dome before and after

The studio's built-in example "Dome: raster and 5-axis finishing" (UR10e, 120 x 25 mm dome) shows the end of a
program: the moves from the last cut to the end. Capture it in a visible studio window at 1366 x 768, as PNG frames
and a GIF, on the previous release and on 0.1.0a3.

Look for: no large J1 swing, no wrist unwind, the tool kept upright on transits, and no contact (the robot does not
turn red). This is a check by eye. A clean number is not proof of clearance.

- Command and script path: **TO FILL AT RELEASE**.
- Published captures: **TO FILL AT RELEASE**.

## 7. The independent checker

The independent checker ships in this release. Turn it on with `LITHOCAM_VERIFY=1`. It is off by default in
release builds. A posted program's header states which checks ran.

It is separate from the planner and shares no collision code with it. It uses exact distances and its own sampling,
and it checks:
- every posted sample and the motion between samples (dense resampling plus a displacement bound);
- all cell bodies at their clearances;
- joint, external-axis, rail and cable limits;
- the tool-upright rule on transits, the cone and the link limits;
- the unwind procedure;
- read-back equality.

If it disagrees with the planner on any verdict, the post is refused and the case is saved as a reproducer. A
disagreement is a bug by definition. Please report it with the reproducer.

Run it over the test suite, the examples and the BQS:

```sh
export LITHOCAM_VERIFY=1           # PowerShell: $env:LITHOCAM_VERIFY="1"
python -m pytest tests -q
python ../skills/tools/check_skills.py
python -m tools.bqs run --release 0.1.0a3 --out records/verify --config my_config.json
```

- Reproducer folder: **TO FILL AT RELEASE**.
- Measured cost on the dome, a relief and the statue Rough: **TO FILL AT RELEASE**.

## 8. Benchmark protocol (B11, speed)

B11 has no pass or fail. It publishes times so anyone can compare.

**Cases.** The statue Rough, the full statue plan, the dome, both temple reliefs, the wire-saw stations, and a
re-plan with nothing changed and with one change.

**Quiet window rule.** Nothing else runs on the machine during a timed run: no other benchmark, test run, build,
indexing, video or background agent. Run one timed job at a time. Start each run with a fresh plan cache. Check that
the sample count and the unreachable count equal the reference run; if they differ, the times do not compare.

**Hardware statement.** Publish with every time: CPU model and core count, RAM, GPU model and driver, OS and build,
Python version, core build id, power plan, worker and thread settings, and whether the GPU was on.

**What to report.** Wall time, the stage timers, and the counts. Compare like with like only: same machine, same
load, same workers, threads and GPU switches. Mark any other row "not like-for-like".

Published times for 0.1.0a3: **TO FILL AT RELEASE**.

## 9. Report what you find

- A difference in a digest, a status or a time: open an issue with the bug template.
- A false clear, a post that differs from the plan, a limit or refusal bypass, or an unsafe default: report it
  privately as `SECURITY.md` describes. Valid findings are credited (`BUG_BOUNTY.md`).
