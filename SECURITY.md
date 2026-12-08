# Security and safety policy

lithocam plans and posts programs for robots and CNC machines. For lithocam, a security bug is anything that can make
a posted program unsafe on a real machine without a clear warning. A way around a safety check is a security bug too.

lithocam is alpha software. Its robot programs are for simulators until a cell passes a hardware gate. Bugs still
matter now, because users and simulator runs rely on the checks.

## Supported versions

| Version | Supported |
|---|---|
| 0.1.0a3 (latest release) | yes |
| main branch | yes |
| older releases | no; check whether the finding still holds on the latest release |

## Post processors are code

A post processor is code. lithocam runs a plug-in post in its own process. It then checks everything the post
produces:

- it works out for itself what it gave the post;
- it lists the output folder and reads every file;
- it checks the bytes;
- it reads the program back against the plan.

Any mismatch that these checks find refuses the program. The read-back has known gaps (see "Known limits in 0.1.0a3"
below). Vendored posts are pinned by SHA-256.

lithocam cannot contain a malicious post. The in-process guard and the child process are not a security boundary,
and a post runs with your user's rights. Install only posts you trust.

- In bounty scope: any way that a program which does not read back equal to the plan is still handed out (a read-back
  bypass).
- Out of scope: a malicious post that reads or writes files outside its folder.

## Known limits in 0.1.0a3

lithocam 0.1.0a3 is a simulation and dry-run alpha. It is not verified on hardware.
Posts carry this banner: "not verified on hardware; check in the robot maker's simulator and dry-run with the
spindle off before any cut". Some files can lack it (a known gap in post writers). Treat a file without it as unchecked.

Do not run a program from this release on a machine without that check.

### Known gaps

The S1 and S2 gaps we know about and have not fixed are listed in `docs/KNOWN_GAPS_0.1.0a3.md` and on the release page.
The list is grouped by area:

- the independent post checker (experimental, off by default, LITHOCAM_VERIFY=1);
- post writers and read-back (KRL, RAPID, G-code, plug-in posts, the printing helper);
- cached plans and setup reuse;
- two-axis positioners (tilt and turn).

Each entry says what can go wrong, which robots or features it touches, what you must do, and the plan for 0.1.0a4.
We keep exploit detail out of the list.

### Bounty scope

A report of a gap that is on the list is out of bounty scope. It gets no hall-of-fame entry for that gap.
A report counts if it shows a worse effect than the list entry states. Examples:
- a wrong program that posts with the alpha banner removed;
- a gap that reaches a robot or feature the entry does not name;
- a bypass that needs no unusual input.

A new gap that is not on the list stays in scope as before.

### Other notes

- Plug-in posts are SIMULATION ONLY. They are a bug-catcher, not a security boundary.
- The checker is experimental. A checker pass is not a safety claim.
- We will remove each entry from the list when its fix ships and has a test that fails on the planted fault.

## In scope

- **False clears.** A move the planner or the post gate reports as clear collides at the stated clearances, at a
  sample or between samples.
- **Posted program differs from the plan.** Joint targets, external axes, speeds, tool or I/O in the posted file
  differ from the plan, and the read-back does not catch it.
- **Refusal or limit bypasses.** A program posts for a machine although a joint, external-axis, rail, cable, load or
  tool limit is exceeded, or although a required refusal should have stopped it, without the acknowledgement the
  gate demands.
- **Unsafe defaults.** A machine post uses a physical value (mass, limit, clearance, cable allowance, controller
  data) that the user did not enter, without the red not-filled state and the SIMULATION ONLY banner.
- **Crashes or partial files in posts.** A post that crashes, or writes a truncated or partial program that could be
  loaded on a controller.
- **Controller encoding issues.** Number format, decimal separator, line length, character set, line endings, name
  rules or similar, where a controller would read the program differently from the plan.
- **Safety-controller settings.** Any path where lithocam writes safety-controller configuration. It must never do
  so.
- **Network or personal data.** Planning or posting that opens a network connection or collects personal data.

## Out of scope

- Findings that need a modified lithocam. Findings that use a documented override (for example an acknowledgement
  written into the program header), unless the override is missing its warning.
- Items in the known gaps list ("Known limits in 0.1.0a3" above), under "Known limits" in `README.md`, or in the
  release notes, unless you show a worse effect than the one listed.
- Bugs in third-party libraries, robot controllers or firmware. Report those to their makers. Tell us if lithocam
  makes the effect worse.
- Unrealistic EXAMPLE values in examples and tests, unless one reaches a machine post.
- Attacks on project infrastructure, social engineering, and denial of service.

## How to report

Report privately. Do not open a public issue, pull request or discussion for an in-scope finding.

- Email: **libish.1234@gmail.com**

Include:
- the lithocam version or commit, your OS and Python version;
- the station file (`.lcs.json`) or the smallest script that shows the problem;
- the steps, what you expected and what you saw;
- the posted program and the debug bundle if there is one;
- the severity you think applies (below);
- whether and how you want to be credited.

Do not include personal data, factory names or customer files that you may not share. Reduce the case to public or
synthetic geometry when you can.

Response times: lithocam is a one-person alpha project. Expect a reply within 14 days. Fixes are made on a best-effort basis, starting with S1 and S2 findings. No fix date is promised.

## Severity classes

| Class | Meaning | Examples |
|---|---|---|
| S1 critical | With default settings and valid input, lithocam posts a program for a machine that would collide, exceed a limit, or differ from the plan, with no warning | false clear on an example station; read-back passes a wrong joint target; a limit refusal is skipped; a safety-controller file is written |
| S2 high | The same effect, but it needs unusual valid input; or a refusal can be bypassed without the required acknowledgement; or a machine post uses a hidden physical default | a partial program written and not flagged; an empty required field that still allows a machine post; an encoding issue a controller misreads |
| S3 medium | A safety check fails safe but wrongly: a crash with no output, a refusal without a reason, a check that refuses valid programs | a post crashes on a long program; the checker and the planner disagree and the post is refused |
| S4 low | Wrong or missing information about safety behaviour | a refusal names the wrong field; a doc states a check that does not run |

The maintainers set the final class after they reproduce the finding.

## What happens next

1. We confirm we received the report.
2. We reproduce it and set the class.
3. We fix it with a test that fails without the fix (`CONTRIBUTING.md`, "The audit loop"). S1 and S2 fixes also get
   an independent audit.
4. We release the fix and publish an advisory. You are credited unless you ask not to be (`BUG_BOUNTY.md`).

Please keep the finding private until the fixed release is out, or until we agree on a date with you.

## Rules

- **No tests on real machines without consent.** Never run a lithocam program on a robot or machine without the
  consent of that machine's owner. Use a simulator (URSim, KUKA.OfficeLite, RobotStudio) or lithocam's own
  simulation. Never test near people.
- **No personal data.** Do not collect, use or send personal data, including scans of people.
- **No harm to others.** Do not access other people's systems, files or machines.
- Follow the law where you are.

Good-faith research: research that follows the rules above and is reported privately is welcome, and the author will not pursue it. This is a statement of intent. It is not legal advice and it gives no legal protection.
