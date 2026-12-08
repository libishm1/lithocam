# Selection tool: named edges and faces for operations

Date: 2026-11-21. Status: implemented, tested offscreen, not yet visually validated by the owner. The pick radius
on screen (6 px) is a first value to be tuned by eye.

The selection backends (`lithocam.edgedetect`, `lithocam.edgeselect`, `lithocam.meshsegment`; docs/EDGE_DETECT.md,
docs/MESH_SEGMENT.md) are now wired into the station, the headless API and the studio.

| Piece | Where |
|---|---|
| Named selections in the station, resolve and refill | `python/src/lithocam/studio/model_api.py` |
| Studio "Select" tab, picking, overlay | `python/src/lithocam/studio/model_ui.py` |
| The `selection` parameter on steps | `python/src/lithocam/studio/catalog.py` (`_with_selection`) |
| Tests | `python/tests/test_model_selection.py`, `python/tests/test_studio_model_ui.py` |

## Model

- A **selection** is an `edgeselect.Selection` record: kind (`edge_chain`, `closed_loop`, `face_group`), the
  geometric ids, the detection parameters and a fingerprint of the part.
- The station stores selections **by name**: `Station.selections = {"top_rim": {...}, ...}`.
- A step refers to one through its parameter `selection` (every `done` step in `edgeselect.OP_TABLE` that takes a
  selection has it). Several steps may name the same selection.
- **Edge or face is chosen by the operation.** `OP_TABLE` says what each step takes and which of its parameters
  the selection fills:

| Step | Takes | Fills |
|---|---|---|
| `chamfer` | top convex chains, closed loops | `paths` |
| `engrave` | chains, closed loops | `paths` |
| `disc_cut` | one closed loop, one planar face group | `outline` |
| `disc_comb` | one closed loop, one planar face group | `region` |
| `raster`, `waterline`, `steep_shallow`, `surfacing5`, `pointing` | one closed loop, one face group | `boundary` |
| `statue_finish5`, `slice_passes`, `statue_trace`, `statue_rest` | face groups | `region` (box) |
| `drill`, `core_drill`, `tap`, `bore` | closed loops (hole rims) | `points` |

  Chains saved as `edge_chain` also serve a step that wants a loop when they join into one closed loop.

## What happens when the part changes

Before **every** simulation (`Session.simulate`, the studio's Generate) each named selection a step uses is
resolved on the current part: the detection is repeated with the selection's own parameters and the ids are looked
up. Ids hash geometry normalised by the bounding box, so they survive a move or a uniform scale of the part, and a
re-evaluation of the model stack that leaves the feature in place.

- It resolves: the step's parameter is refilled from the current geometry. `part_changed` is reported as
  information.
- **It does not resolve: an error.** Headless: `ApiError` naming the step, the selection, the lost ids and the
  nearest candidates. Studio: Generate is refused, the Issues tab lists it, the selection is red in the Select
  tab. The step's parameters are left untouched. A candidate is never applied by lithocam. Nothing is skipped.
  The user may accept a candidate: see "Repairing a selection" below.
- The name is unknown, or the operation does not take that selection (a wall for a saw outline): the same error.

`Session.resolve_selection(name)` gives the state without simulating.

Not covered: `program.expand` called directly on a station (not through `Session.simulate` or the studio) does
not resolve selections; it uses the parameters as last filled.

## Headless

```python
es = s.detect()                                   # edgedetect: chains + face groups (cached per part)
es = s.detect("roughness")                        # meshsegment: sawn against rough faces; also "crease", "vsa"
s.select("top_rim", where={"kind": "convex", "top_edge": True, "closed": False}, grow="loop")
s.select("top", where={"planar": True, "normal": [0, 0, 1]}, kind="face_group")
s.select("rough", where={"kind": "rough"}, kind="face_group", method="roughness")
s.select("picked", ids=[hit.id])                  # ids from edgeselect.pick_chain / pick_group
p.add("chamfer", tool="W19", width=2.0, selection="top_rim")
s.apply_selections("Program1")                        # what simulate does first; returns what was filled
s.selections(); s.resolve_selection("top"); s.remove_selection("picked")
```

`where` keys: `kind`, `closed`, `planar`, `primitive`, `min_length`, `min_area`, `normal` (within 5 degrees), and
any key of a chain's `extra` (`top_edge`). `grow`: `tangent` or `loop`.

## Studio

**Select tab** (Objects dock):

1. Choose Edges or Faces and the detector: creases (edgedetect), faces by crease, planar proxies (VSA), sawn /
   rough (roughness), Scan contours. Press Detect. Detection runs in a worker thread.
2. Chains are drawn on the part, coloured by kind: convex orange, concave blue, boundary magenta, ridge yellow,
   valley teal. Chains the filters do not offer are drawn darker.
3. Filters: tick the chain kinds; "planar faces only"; and **For**: an operation. With an operation chosen only
   what it takes can be picked (a chamfer offers top edges only).
4. Pick in view: a click picks, Shift+click adds, a double click grows (the loop when the operation takes loops
   only, else the tangent run). Grow tangent, Grow loop and Clear are buttons too. The item under the cursor is
   cyan, picked items are yellow; a picked face is filled yellow.
5. Name it and Save selection. Saved selections are listed with their state (`ok` or `DOES NOT RESOLVE` in red,
   the reason in the tooltip). Double click shows one in the view. Delete is refused while a step uses it.

**From an operation.** Every step that takes a selection has a Selection row in Properties: a list of the saved
names and a **Pick ...** button. The button opens the Select tab filtered to that operation; saving gives the
selection to the step and fills its parameter.

Picking uses the eye ray through the pixel in part coordinates: `pick_chain(tol=0.002, tol_deg=atan(6 px /
focal length))`, edges behind the first surface are skipped; `pick_group` takes the first triangle hit.

## Limits

- Statue trace and rest steps take feature lines from chains only in a script (`edgeselect.fill` returns them);
  from a station they take a face group as their region. The step code is owned by the planner line.
- A face group outline is its largest border loop in plan; holes in the group are not passed on.
- Detection for resolve runs in a worker in the studio. Headless it runs in the caller's thread.
- Roughness groups include a band of the neighbouring sawn faces (the neighbourhood radius): on the test block
  the rough group measured 1.45 times the area of the split face.
- The 3D overlay draws lines one pixel wide.
- Offscreen on Windows the 3D view does not render (null renderer, see docs/STUDIO.md), so the highlight colours
  were checked as data and in rendered figures, not on screen.

## Repairing a selection (added 2026-11-21)

A selection that no longer resolves stays an error. The nearest candidates are offered. The user decides.
lithocam never applies one, not even when a single candidate is very close.

`edgeselect.resolve` lists, per lost id, the nearest items of the same kind that the selection does not already
hold, nearest first: `(id, mismatch, moved mm)`. The mismatch is the module's own measure (length, start, end and
mid point for chains; area and centroid for face groups, as fractions of the diagonal). `moved mm` is the
distance between the mid points (chains) or the centroids (face groups). Two candidates whose mismatches differ
by at most `TIE` (1e-6, the id quantum) are **equally near**: the lost id is listed in `ambiguous`.

Headless:

```python
res = s.resolve_selection("rim")          # ok False; res["nearest"][LOST] = [[id, mismatch, moved_mm], ...]
s.repair_selection("rim", candidate=res["nearest"][LOST][0][0])     # the caller's explicit choice
s.repair_selection("outline", candidate={LOST1: ID1, LOST2: ID2})   # several lost ids: one choice each
```

- `repair_selection(name)` without `candidate` raises and applies nothing. The message lists the candidates.
- A tie needs a choice like any other case; the message says so.
- The chosen items must fit what the selection was: the same item kind, closed loops still closed, accepted by
  the selection's operation, no item twice. Otherwise `ApiError` and the record is unchanged.
- The record gets a `repairs` entry: `old_ids`, `new_ids`, per replaced id `mismatch` and `moved_mm`, the part
  fingerprint before and after, and whether the choice was between equally near candidates. A selection that was
  never repaired has no `repairs` key, so old station files are unchanged.
- `simulate` and Generate stay refused until every selection a step uses resolves.

Studio, Select tab: an unresolved selection gets a repair row under the saved list.

- Per lost item a list of its nearest candidates. The entry shown is drawn magenta in the view. Where the lost
  chain was is drawn red (start, mid and end of its record).
- **Use this** replaces the lost items by the candidates shown and records the repair. **Pick again** opens the
  selection for a fresh pick; saving under the same name replaces it.
- Nothing is applied until the click. Choosing another entry in the list only changes the highlight.
- Two equally near candidates: the list starts on "(choose)", nothing is highlighted and Use this is disabled
  until the user chooses.
- The Issues tab lists the selection as an error on each step that uses it.

Tests: `python/tests/test_model_round2.py`, `python/tests/test_studio_model2_ui.py`.

## Scan contours as a detector (added 2026-11-21)

`Session.detect("contours", normal=, origin=, spacing=, cell= or stage=, coverage=, scan=)` returns the sections
of a scan as chains of kind `section` (docs/EDGE_DETECT.md, "Scan contours"). `Session.scan_contours(...)`
returns the report: per plane the traced and the masked length, per contour its deviation from the zero set.

- `scan="part"` (default): the part mesh, sliced exactly. No cell needed.
- `scan="source"`: the model stack's scan file. Refused when the stack's modifiers change the part, because the
  file is then not the part.
- `scan=PATH`: a scan file. A mesh is sliced. A point cloud goes through its signed distance and needs `cell`
  (or `stage`) and `coverage`; neither has a default.
- A selection of sections stores these parameters and is detected again from them when it is resolved.
- `where` filters take the section's `extra` keys: `{"kind": "section", "offset_mm": 40.0, "closed": True}`.

Studio: detector "Scan contours" in the Select tab with the fields Plane normal, through (a point), Spacing,
Cell (mm or a stage name), Coverage (mm or `support`) and Scan (`part`, `source` or a file). Nothing is
prefilled. Sections are drawn green. The studio needs a part loaded to run a detection.
