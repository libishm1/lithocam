# lithocam 0.1.0a2 release notes

Status: alpha, simulation only. Date: 2026-11-30. Tag `v0.1.0a2`. GitHub release "lithocam 0.1.0a2 (alpha)".

This release adds a stone model for the statue planner, binary wheels, standalone apps and a fix for a crash in the
OMPL link tier. It follows 0.1.0a1 (`docs/RELEASE_NOTES_0.1.0a1.md`). The full list is in `CHANGELOG.md`.

## What is new

- **Stone model of the statue planner.** The roughing is credited per posted cut, joined across cuts. The joined
  credit shrinks by `path_accuracy_mm` plus a stated corner tolerance. There is no default path tolerance, so you
  enter both.
- **Blank clip.** The stone model holds no stone outside the blank the roughing starts from.
- **Independent stone check.** `python/tools/stone_check.py` tests the posted Finish and Detail samples against the
  blank minus the posted roughing sweeps. It uses numpy only and imports no lithocam code.
- **Part field bound (O60).** Outside its grid the statue part field is a lower bound of the distance (1-Lipschitz),
  not clear. The early check no longer reads a large tool body just outside the grid as free. This closes known gap
  (1) of the 0.1.0a1 notes.
- **Finishing engagement rule (O69).** `stone_engagement_mm` has no default. A cut sample with stone above the part
  by more than the stated limit in the cutting part of the flute is left out, with the cause `stone_engagement`. The
  rule is never skipped on a finishing step.
- **Review fixes of the stone guard.** Sound without parity flags, with open blanks and with unplaced drops. A
  non-finite coordinate in the field reads NaN.
- **Binary wheels.** Windows x64 and Linux x64, Python 3.11, 3.12 and 3.13, with the compiled core and the cells
  inside the package.
- **Standalone apps.** The studio as a Windows zip, a Linux AppImage and a Linux tarball. No Python needed.
- **Fix: use-after-free in the OMPL link tier.** A Tesseract waypoint was read after its temporary cast result was
  freed. This crashed the process on Linux. The cast result is held now, a regression test covers it, and the Linux
  planner is back in CI.

## Install

**App (no Python).** Download the file for your system from the release page.

- Windows 10/11 x64: `lithocam-studio-<version>-win64.zip`. Unpack to a writable folder and run
  `lithocam-studio.exe`. SmartScreen warns because the file is unsigned: choose "More info", then "Run anyway".
- Linux x64 (Ubuntu 22.04 or newer): `lithocam-studio-<version>-x86_64.AppImage`, or the tarball. Run
  `chmod +x` on the AppImage, then start it. Without FUSE, use `--appimage-extract-and-run`.

**Wheel.** Download the wheel for your system and Python version from the release page, then:

```sh
pip install lithocam-0.1.0a2-<tags>.whl
lithocam-studio --check
```

Extras (`studio`, `mesh`, `ruled`, `brep`, `robot`, `features`, `gpu`) are listed in the README.

**Source.**

```sh
pip install -e "python[test,studio,mesh,ruled]"
```

A source install needs a C++ compiler, CMake and nanobind. See `docs/PLATFORMS.md`.

## Known limits

Read these before you use a result. The limits of 0.1.0a1 that this list does not change still apply
(`docs/RELEASE_NOTES_0.1.0a1.md`).

- **No measured cut.** Results come from simulation, tests and review. No measured cut or controller run is
  published.
- **The statue example does not pass.** The roughing record is not clean. Finishing is refused without a stone
  model, by design.
- **Feeds and limits in the examples are EXAMPLE values.** They are not maker data. Enter your own.
- **First CI run.** The wheels and apps workflows run for the first time with this tag. The Linux CI wheel and the
  apps release gate in CI are unverified until that run finishes.
- **The apps are unsigned.** Windows shows a SmartScreen warning.
- **The Linux app has no robot planning.** Tesseract is left out because its Linux wheel needs glibc 2.39.
- **Licence inventory.** The SWIG version and the MSVC runtime are listed as UNRESOLVED in the Tesseract licence
  inventory (`packaging/third_party/tesseract_libs/INVENTORY.csv`).

## Citation

`CITATION.cff` and the README citation stay at 0.1.0a1 (DOI 10.5281/zenodo.24643213). The a2 DOI will be added after
Zenodo issues it. The all-versions DOI 10.5281/zenodo.24643212 always points to the latest release.
