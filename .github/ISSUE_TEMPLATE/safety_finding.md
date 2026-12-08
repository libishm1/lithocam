---
name: Safety finding (low severity or already fixed)
about: A weak test or an S4 safety-information problem. Report S1 to S3 findings privately (SECURITY.md).
labels: safety
---

<!-- STOP. If a program could collide, exceed a limit, differ from the plan, or post with a hidden default, report it
privately as SECURITY.md says. Use this form only for:
- S4 findings (wrong or missing information about safety behaviour);
- weak tests (a planted fault that the tests do not catch);
- a finding the maintainers asked you to move here after the fix was released. -->

## Kind

- [ ] S4: wrong or missing information about safety behaviour
- [ ] Weak test: a planted fault survives
- [ ] Moved here by a maintainer after the fix

## Version

- lithocam version or commit:

## For a weak test

- Test name:
- File and line of the planted fault:
- Original text:
- Planted text:
- Command you ran and its output (the test still passes):
- Suggested assertion:

## For an S4 finding

- Where the information is (message, field, doc):
- What it says:
- What the code does:

## Station or script

Attach the smallest station file or script, with public or synthetic geometry. No personal data.

## Credit

- How you want to be credited (name, handle, or anonymous):
