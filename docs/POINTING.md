# Pointing and plunge roughing

A sculptor's pointing machine transfers a model into a block point by point: a needle runs along a fixed direction
until it meets the model, and the block is drilled to that depth. The carver then removes the stone between the
drilled points. lithocam turns the method into a studio step. The method and its ray-to-surface depth come from the
author's Digital Pointing Machine (github.com/libishm1/Digital_pointing_machine, `src/App.tsx`, `updateSnapping`),
ported under Apache-2.0 by the author.

| Piece | Where |
|---|---|
| Grid, targets, stages, moves, needle ray | `python/src/lithocam/pointing.py` |
| Studio step `pointing` | generator `studio/stone_ops.py`, catalogue `studio/stone_steps.py` |
| Tests | `python/tests/test_pointing.py` |

## What the step does

1. A square grid of hole centres at `pitch` mm over the stock (or over `boundary`), centred, rows in serpentine
   order; `stagger` shifts every second row by half a pitch.
2. The target of each hole is the lowest tip height that does not cut the part: the drop-cutter height of the tool
   on the part (the C++ kernel), plus `allowance`. A tool without a drop-cutter model (a drill) takes the highest part
   point under its footprint (centre and two rings of 8 samples): an approximation stated in the code. Off the part the
   target is the part's lowest point plus the allowance, never below the stock bottom.
3. The drill depth from the stock top is reported per hole (`stone_ops.REPORTS["pointing"]["table"]`), as the
   pointing machine reads it.
4. Mode `points`: one hole per grid point to its target (the pointing holes). Mode `plunge`: stages at most `stepdown`
   below the stock top; each stage plunges every hole to `max(stage bottom, target)`, so the stone between the holes
   comes out stage by stage and no plunge passes its target.
5. Moves: a rapid to the clearance plane over the first hole, then per hole a rapid at the R plane (stock top +
   `retract_height`), a plunge (in pecks with full retracts when `peck` > 0), an optional dwell and a rapid back up.

With a square pitch p and tool radius R the holes overlap at the square centres only when p <= R sqrt(2); otherwise
pillars stay between the holes, and the report says so (`pillars_between_holes`).

## Parameters

Pitch, stage depth and stock to leave default to EXAMPLE values; feed and spindle are 0 (= the tool or the sourced
cutting data). The tool family is `any`: drills, core drills and end mills all fit.

## Checks

`test_pointing.py`: grid layout; targets equal the part height plus the allowance, depths are top minus target;
stages never pass the target and the last stage reaches it; plunges are vertical; the needle ray; the studio step's
plunges stay at or above the drop-cutter height plus the allowance; a program with the step simulates and posts
(URScript, CL). Visual sign-off in the studio is still open.
