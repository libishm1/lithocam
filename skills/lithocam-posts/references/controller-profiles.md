# Controller profiles, generations, plug-in posts (large models)

Sources: docs/POSTPROCESSORS.md ("Controller profile (H1)", "KUKA controller generations", "Plug-in posts") and
docs/STUDIO.md ("Station page").

## Controller profile (`lithocam.controller`, `Station.controller`)

A controller's real limits are not known to lithocam, so they are data on the station. The profile holds:

- max lines per module;
- optional max bytes;
- module naming;
- a note and a source.

Suggestions come from `python/src/lithocam/controller_profiles.json`. They are labelled "suggested, not verified
on a controller".

| State | Header line | Needs |
|---|---|---|
| `suggested` | "controller limits: suggested default, not verified on this controller" | nothing |
| `edited` | "controller limits edited on DATE, dry run not recorded" | the owner's acknowledgement |
| `dry-run passed` | "dry run passed on DATE at WHERE" | nothing |

Calls:

- `s.controller`
- `s.set_controller(max_lines=N, allow_change_limits=True, change_note=...)`: an explicit act; ask first
- `s.restore_controller()`
- `s.export_controller(path)`
- `s.import_controller(path, allow_change_limits=True)`
- `s.dry_run(path)`
- `s.record_dry_run(outcome, where, module=None, note="")`: the owner's record

The CLI takes `--controller-profile=FILE`, `--max-lines=N` and `--generation=KR_C4`.

**Program split.** KRL and RAPID programs longer than `max_lines` become a main program that calls parts
`<name>_p1`, `<name>_p2`, and so on. A cut falls only where the robot stands still. `Session.post(path=...)`
writes the parts beside the main file.

**Dry run.** The package has at least three parts at the current limit. Its moves stay within 8 degrees of home,
with no tool, spindle or water. It runs at 10 percent joint speed and 50 mm/s, with DRY RUN in every name. The owner
runs it in T1 at reduced override with the cell clear, then records "loaded and ran" or "refused at module N".

## KUKA generations

KR C2 and KR C4 take different KRL and have different limits (suggested: KR C4 1400 lines, KR C2 2500). KR C5 has
no suggestion yet. lithocam does not assume a generation. Until one is chosen, posting KRL, the dry run and the
KUKA plug-in posts are refused. The choice is a station setting:

- `Session.set_generation`;
- the studio's Controller generation;
- or a robot or cell I/O default.

## Plug-in posts (`lithocam.posts_compat`)

- 65 vendored open posts (Apache-2.0, see `python/src/lithocam/posts_compat/vendor/NOTICE`).
- Each run loads the post afresh in a sandbox: no dialogs, no network, files only in the run folder. The sandbox
  prevents accidents. It is not a security boundary.
- Validation levels:
  - **parsed**: a read-back parser and a passing conformance round trip;
  - **generated only**: anything else.
- `posts_compat.by_maker()`, `for_native("krl")`, `info(name).validation` and `info(name).generation` list them.
- Posts that write joint targets in encoder pulses (`motoman`, `cloos`, `panasonic`, `gsk`) need `pulses_per_deg`.
  lithocam never assumes a value.

**Adding a post.** Put a file with a `RobotPost` class into a folder named in `LITHOCAM_POSTS`, or ship it through
the entry-point group `lithocam.posts`. It is generated only until it has a parser in `posts_compat/parsers.py`, a
`registry.PARSERS` entry and a round trip in `tests/test_posts_compat.py`. Writing a parser for a new dialect is
maintainer work. Plan it with the owner.

## G-code and wire-saw CNC

- The `gcode` dialect needs a machine definition (`post.MillMachine` JSON, docs/CELL_IO.md section 3).
- CNC wire saws: `api.export_wire_cnc(...)` and docs/WIRESAW_CNC.md. The machine files in `examples/wiresaw_machines`
  are placeholders.
