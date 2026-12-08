# Contributing to lithocam

lithocam is open CAM for stone on robots and CNC machines: a C++ core, a Python backend and a PySide6 studio. It
plans toolpaths, checks them for collisions and limits, and posts robot programs through a read-back gate. Its
programs are for simulators only until a cell passes a hardware gate.

Bug fixes, tests, documentation, examples and Linux work are all welcome. This file says how to set up, how to test,
and which rules every change follows. AI agents follow the same rules; their notes are in `AGENTS.md`.

Found a safety problem? Do not open a public issue. Follow `SECURITY.md`.

## Set up

Windows (PowerShell) or Linux (bash), Python 3.11 to 3.13:

```sh
git clone <your fork of this repository>
cd lithocam
python -m venv .venv
.venv/Scripts/activate                    # Linux: source .venv/bin/activate
pip install -e "python[test,studio]"      # add robot, mesh, ruled, brep, gpu, features as your area needs
```

The compiled core (`_lithocam`) comes from a release wheel or from `bindings/` (`bindings/README.md`). Set
`LITHOCAM_CORE` to its folder when it is not in `build_py/Release`. Platform notes are in `docs/PLATFORMS.md`.

Check the setup:

```sh
export PYTHONPATH=python/src              # PowerShell: $env:PYTHONPATH="python/src"
python skills/lithocam-check/scripts/lc_check.py env
```

## Run the tests

Run the tests of the area you touch first, then the full suite:

```sh
python -m pytest python/tests/test_<area>.py -q     # the area you changed
python -m pytest python/tests -q                    # the full Python suite
python skills/tools/check_skills.py                 # every skill and every example
cmake -S . -B build && cmake --build build --config Release && ctest --test-dir build -C Release   # C++
cd lean && lake exe cache get && lake build         # Lean proofs; `sorry` is never allowed
```

Set `LITHOCAM_VERIFY=1` to run the independent post checker on every post during tests. Some tests need optional
extras or the compiled core and skip or fail without them. Say in your pull request which extras you had.

To reproduce the qualification evidence (benchmarks, digests, speed), see `VERIFY.md`.

## Pick a task

- Look at the open issues. Comment on one before you start, so two people do not do the same work.
- Small fixes, tests and docs need no plan. Open the pull request.
- A new feature needs a short plan first: open a feature issue with the goal, the reason and the files involved, and
  wait for a maintainer's yes.

## Safety rules

lithocam writes programs that move heavy machines. These rules hold for every change, from people and from agents.

1. **Never loosen, skip, mark as expected to fail, or delete a check or a test** to make something pass. A refusal
   is an input to fix. If a check is wrong, show it with a failing case and fix the check in its own commit, with
   proof.
2. **Collisions stay on.** Never pass an `allow_*` flag to make a program post.
3. **No hidden physical defaults.** Masses, limits, cable allowances, clearances, cell sizes and controller data
   come from the user. A missing value shows the red not-filled state, refuses the machine post and allows only a
   SIMULATION ONLY post.
4. **EXAMPLE values only.** A value in an example or a test that stands for real cell data carries the label
   EXAMPLE. Never turn a number from a paper or a datasheet into a default; take the method, not the number.
5. **Posted program = plan.** Every post goes through the post gate and its read-back must pass. Nothing changes a
   program after the read-back.
6. **Speed-ups keep results.** A faster path gives the same results bit for bit. Prove it with an equality test
   against the old path, and keep the old path behind a switch.
7. **Simulation only.** Tests and examples never send a program to a controller or a robot.
8. **New error codes** go into `docs/ERRORS.md` with the fix a user should make.

## The audit loop: prove every fix

A test that passes is not yet proof. It must also fail when the fix is missing.

1. Write the test with the fix.
2. **Plant the fault.** Undo the fix, or change the line it guards (for example `<` to `<=`). Run the test. It must
   fail.
3. Restore the fix. Run the test. It must pass.
4. Put both runs (command and the failing and passing lines) in the pull request.

Safety modules have lists of planted faults that the benchmark runner applies and scores (B3 in `VERIFY.md`). If you
change a safety module, run its list. If a planted fault survives, the tests are too weak; strengthen them in the
same pull request.

## Commits

- One concern per commit. At most 5 files per commit; ask a maintainer before a larger one.
- Plain messages: what changed, why, and which test proves it. No marketing words.
- No tool or AI attribution lines in commits, pull requests or docs.
- Tests go in the same commit as the code they test.
- Pictures (screenshots or GIFs) for any change you can see in the studio.

## Reviews and independent audits

- A maintainer reviews every pull request. The checklist in the pull request template is what the review checks.
- CI runs on Windows and Linux. Both must be green.
- Safety-critical changes get an independent test audit before merge. This covers collision, posts, limits,
  unwinds, the positioner, the wire saw, certificates and the independent checker. The auditor gets the code and the
  task, not the author's conclusions, and plants faults to find weak tests.
- Each audit finding becomes a fix with its own proof. Audit rounds repeat until no live safety bug is left.
- Lower-risk changes (UI layout, wording, docs, test hygiene) get a normal review.
- The visual result is checked by eye in the studio. A green test run alone is not proof that a program is clear.

## AI-assisted contributions

Welcome. They are held to the same proofs: the tests, the planted-fault runs and the safety rules above. You are
responsible for every line you submit. Run the tests yourself and paste the real output. Tick the AI-assistance box
in the pull request template. Agents read `AGENTS.md` and the skills in `skills/`.

## Licence

lithocam is Apache-2.0. By contributing you agree that your contribution is licensed under Apache-2.0 too (section 5
of the licence). Do not copy GPL code or files without a licence into lithocam. Credit third-party data and code in
`NOTICE` and the README.
