# Edge detection and selection

Status on 2026-11-21: `lithocam.edgedetect`, `lithocam.edgeselect` and `lithocam.meshsegment` are on this branch.
The page docs/EDGE_DETECT.md is the authority for detection, docs/SELECTION.md for named selections.

## What it provides

- `lithocam.edgedetect.detect(V, F | tris | "part.stl" | "part.step", ...)` returns an `EdgeSet`.
  - It holds ordered, oriented `EdgeChain`s with a stable `id`, a `kind`, `points`, the crease angle and a
    suggested `op`.
  - Kinds: `convex`, `concave`, `boundary`, `silhouette`, `ridge`, `valley`, `tangent` (STEP only).
- `lithocam.edgeselect` is the selection backend: face groups and ray picking, growing a pick along a tangent or
  a loop, selection records that resolve against a changed part, and the operation table.
- Through a session: `s.detect()`, `s.select(NAME, where=..., grow=...)`, `p.add(STEP, selection=NAME)`. The
  skill `lithocam-model` has the example.
- `p.add("chamfer", paths="auto", width=...)` chamfers every detected top edge.

## Rules for an agent

- Detection suggests. The owner confirms which chains to cut. Report the selection names, kinds and ids you used
  (`s.selections()`).
- A selection that no longer resolves raises an error at `simulate`. Select again. Never copy a candidate id from
  the message without the owner's yes.
- Its defaults are user defaults, not material numbers. Angles are degrees; lengths are fractions of the bounding
  box or mm.
- Simulate with collisions and run lc_check, as for any step.
