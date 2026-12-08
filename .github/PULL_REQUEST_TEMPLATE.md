## What and why

<!-- One concern. What changed, why, and which issue it closes. -->

## Proof

Tests run (paste the commands and the summary lines):

```text
```

Planted-fault proof for each fix (CONTRIBUTING.md, "The audit loop"): with the fix undone or the guarded line
changed, the test fails; with the fix restored, it passes. Paste both runs:

```text
```

## Checklist

- [ ] Tests for the area I touched pass, and I ran the full Python suite (or I list what I could not run and why).
- [ ] Every fix has a planted-fault proof above.
- [ ] I ran the planted-fault list of any safety module I changed, and no safety fault survives.
- [ ] No check or test was loosened, skipped, marked as expected to fail, or deleted.
- [ ] Collisions stay on. No `allow_*` flag is used to make a program post.
- [ ] No new physical default. New required values show the red not-filled state and refuse the machine post.
- [ ] Example values that stand for cell data are labelled EXAMPLE.
- [ ] Posts go through the post gate and the read-back passes.
- [ ] A speed-up has an equality test against the old path (same results bit for bit).
- [ ] New error codes are in `docs/ERRORS.md`.
- [ ] Docs are updated where behaviour changed.
- [ ] Screenshots or a GIF are attached for any change visible in the studio.
- [ ] Commits are small (at most 5 files each) with plain messages and no tool or AI attribution lines.
- [ ] No personal data, private files or files without a licence are added.

## AI assistance

- [ ] An AI tool helped with this change. I reviewed every line and ran the tests myself.

## Safety-critical?

- [ ] This touches collision, posts, limits, unwinds, the positioner, the wire saw, certificates or the independent
      checker. It needs an independent audit before merge.
