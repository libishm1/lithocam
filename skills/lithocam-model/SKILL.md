---
name: lithocam-model
description: >-
  Model a part in lithocam as a stack (source plus modifiers: box, cylinder, extrude, boolean, cut by plane,
  array, offset, shell, closing, scan sources) and select its edges and faces by name for operations. Use for
  "model a part", "make a block with a hole", "offset this scan", "select the top edges", "pick the sawn face".
  Not for: fillet, chamfer geometry, loft, sweep (need a B-rep modeller; see docs/PART_MODELLING.md).
license: Apache-2.0
---

# lithocam model and selection

The part is `Station.part_model` (source, then ordered modifiers), in mm. Named selections are in
`Station.selections`. Both save with the station.

<!-- shared:safety -->
## Safety (always)

- Collisions on: `simulate(PROGRAM, collisions=True)`.
- Never pass an `allow_*` flag to make a program post. A refusal is a FIX, not an obstacle.
- Post only through `Session.post`. Its read-back must PASS.
- Simulation only. No program goes to a robot until the cell's hardware gate is passed.
- A PASS is not proof of clearance. The owner checks the simulation by eye in the studio.
<!-- /shared -->

## Model a part

```python
m = s.model("box", size="400,300,200")              # sources: api.model_tools("source")
m.add("boolean", op="difference",
      operand=api.model("cylinder", radius=60, height=220, origin="200,150,-10"))
m.add("cut_plane", normal="0,0,1", offset=180.0)    # keeps the side against the normal
rep = m.evaluate()                                  # sets the part; rep["steps"] has one row per step
```

- Mesh modifiers keep planes and edges exact: transform, mirror, array_linear, array_polar, boolean, cut_plane,
  crop_box, subdivide, fill_holes.
- Field modifiers need `cell=` (mm) or `stage=` (rough, semi, finish, detail); no default. They round creases
  by about a cell. Read `cell_mm` and `deviation` in their row: offset, shell, closing, opening, smooth_union,
  machinable.
- Scans: `s.model("scan_mesh", path=...)` or `s.model("scan_cloud", path=..., method="pat", cell=...)`. Fill
  holes before cropping. `segment` lists sawn and rough faces.
- A model error names the step and the bad value. Fix it. Never guess a size.

## Select edges and faces

```python
es = s.detect()                                     # chains and face groups; s.detect("roughness") for scans
s.select("top_rim", where={"kind": "convex", "top_edge": True, "closed": False}, grow="loop")
s.select("top", where={"planar": True, "normal": [0, 0, 1]}, kind="face_group")
p.add("chamfer", tool="W19", width=2.0, selection="top_rim")
p.add("raster", tool="S1", stepover=4.0, selection="top")
```

- `simulate` resolves every named selection again and refills the step.
- A selection that no longer resolves is an error. Select again, or show the owner
  `s.resolve_selection(NAME)["nearest"]`; only on the owner's yes `s.repair_selection(NAME, candidate=ID)`.
- Scan sections: `s.scan_contours(normal=, origin=, spacing=, cell=, coverage=, scan=)`. No default cell or
  coverage. Open scans give open contours.
- A stack that changes the part clears `ruled_path`: remake the ruled faces.
- Report what you selected (`s.selections()`).

## Example

`examples/model_and_select.py`: chamfer and raster from named selections.
`examples/scan_contours.py`: level sections of a scan, one saved as a selection.
Each prints `PASS` or `FIX:`.

## References (large models)

- `references/model-tools.md`: every source and modifier, its kernel and what happens to face identity.
- `references/contours-repair-ruled.md`: scan contours, selection repair, the ruled-face file.
- docs/MODEL_STACK.md, docs/SELECTION.md.
