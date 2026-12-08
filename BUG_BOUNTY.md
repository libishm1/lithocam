# Bug bounty: credit for safety findings

lithocam pays for safety findings with credit, not money. Valid findings earn a place in the hall of fame below,
an acknowledgement in the release notes of the fixed release, and credit for any fix you contribute. There are no
cash rewards for now.

## Scope

The scope, the reporting channel and the severity classes are in `SECURITY.md`. In short: false clears, posted
programs that differ from the plan, refusal or limit bypasses, unsafe defaults, crashes or partial files in posts,
and controller-encoding issues.

Report privately to **libish.1234@gmail.com**. Public issues do not count for credit while the finding is open.

## What makes a finding valid

- It is in scope (`SECURITY.md`).
- It reproduces on the latest release (0.1.0a3) or on the main branch.
- It comes with a station file or the smallest script that shows it, and the steps.
- It is new: the first report of a root cause counts. Later reports of the same cause are thanked, not listed
  again.
- It is not a known limit listed in `README.md` or the release notes, unless it shows a worse effect.
- It was found under the rules in `SECURITY.md`: no tests on real machines without their owner's consent, and no
  personal data.

AI-assisted findings are welcome. You must reproduce the finding yourself and send the real output.

## What you get

| Class | Credit |
|---|---|
| S1, S2, S3 | hall of fame entry, acknowledgement in the release notes |
| S4 | acknowledgement in the release notes |
| a fix you contribute that is merged | credit for the contribution in the release notes, in addition to the above |

## Hall of fame

### Rules for being listed

1. The finding is valid (above) and its class is S1, S2 or S3.
2. The fix is released.
3. You agree to be listed. You choose the name or handle shown, or stay anonymous.
4. The entry gives the name, the class, the release that fixed it, and one line on the finding. It gives no
   details that would help an attack on an unfixed version.
5. An entry is removed only on your request, or if the finding turns out to be invalid.

### Listed

| Name or handle | Class | Fixed in | Finding |
|---|---|---|---|
| (none yet) | | | |

## Other contributions

Contributions that are not safety findings (code, tests, docs, examples) are credited in the release notes of the
release that ships them. See `CONTRIBUTING.md`.
