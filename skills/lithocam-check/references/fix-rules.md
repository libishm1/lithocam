# lc_check fix rules (large models and maintainers)

`lc_check.FIXES` is an ordered list of `(regex, fix)` pairs. `fix_for(message)` returns the fix of the first rule
whose regex matches a lithocam message. If no rule matches, it returns "read the message and change the named
input: ...", followed by the message's first line.

## Rules for rules

- A fix names one change to the input: a value, a call, or a question for the owner.
- A fix never recommends an `allow_*` flag. When the lithocam message mentions one, the fix says "do not pass
  allow_...". The troubleshooting example `refusals_demo.py` fails when a fix breaks this.
- A fact only the owner has is a question for the owner. This covers mass, centre of gravity, controller
  generation, line limits, lifting limits and E1 limits.
- A read-back failure is a lithocam defect, not a setting. The fix says to stop and report it.

## Adding a rule

1. Trigger the refusal in a few lines of the headless API and copy the message's first line.
2. Add `(regex, fix)` above any broader rule that would also match.
3. Add the case to `skills/lithocam-troubleshooting/examples/refusals_demo.py` when it can be triggered in
   seconds.
4. Run `python skills/tools/check_skills.py`. It runs every example.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | PASS |
| 1 | FIX |
| 2 | usage |

The `fix` subcommand always exits 1 because it prints a FIX line.

## Why one line

A small model with no tool calling can still copy the line back into its next prompt. A large model can parse it.
The station check runs the same calls the studio's Post runs (`Session.simulate` with collisions, then
`Session.post`), so a PASS here and the studio's Post agree on the same station file.
