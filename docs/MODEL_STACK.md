# Model stack: a part as a source and modifiers

Date: 2026-11-21. Status: implemented, tested, not yet visually validated by the owner.

lithocam can now model simple parts and clean scans without leaving the studio. The part is a **stack**: one
source and an ordered list of modifiers. The stack is data. It is saved in the station file
(`Station.part_model`) and evaluated to the triangle pair every other module already takes. Nothing is installed
for it: the mesh kernel is manifold3d (Apache-2.0, already a dependency), the field kernel is lithocam's own.

| Piece | Where |
|---|---|
| Data model, tool table, evaluation | `python/src/lithocam/modelstack.py` |
| Headless API (`Session.model`, `api.model`, `api.model_tools`) | `python/src/lithocam/studio/model_api.py` |
| Studio "Model" tab, worker evaluation | `python/src/lithocam/studio/model_ui.py` |
| Tests | `python/tests/test_modelstack.py`, `test_model_selection.py`, `test_studio_model_ui.py` |
| Agent skill | `skills/lithocam-model/` |

Fillet, chamfer (as geometry), loft, sweep and draft are **not** here. They need a B-rep kernel
(docs/PART_MODELLING.md keeps that route: recipes in a separate interpreter).

A STEP file can be the base of a stack (source `step`, kernel **brep**, optional): it runs in the B-rep worker with
exact faces, two exact B-rep modifiers (`brep_transform`, `brep_cut_plane`) may follow, and each triangle keeps its
B-rep face id. The rule is B-rep steps first, then mesh, then field. See docs/BREP_WORKER.md.

## Data

```json
"part_model": {
  "version": 1, "units": "mm",
  "source": {"kind": "box", "params": {"size": "400,300,200", "origin": "0,0,0"}},
  "modifiers": [
    {"kind": "boolean", "enabled": true, "label": "",
     "params": {"op": "difference",
                "operand": {"source": {"kind": "cylinder", "params": {"radius": 60, "height": 220,
                                                                      "origin": "200,150,-10"}}, "modifiers": []}}},
    {"kind": "cut_plane", "enabled": true, "label": "", "params": {"normal": "0,0,1", "offset": 180.0}}
  ]
}
```

- Units are mm. Any other `units` value is refused.
- A second body (boolean, smooth union) is a nested model, so the whole stack is one JSON tree.
- `part_model: null` means the part is the file `part_path`, as before. A station file without the field keeps
  its plan key (`program.station_key`).
- Loading a file part (`Session.load_part`, the studio's Load part) clears the stack.

## Headless use

```python
from lithocam.studio import api
s = api.Session("ur10e")
m = s.model("box", size="400,300,200")
m.add("boolean", op="difference", operand=api.model("cylinder", radius=60, height=220, origin="200,150,-10"))
m.add("offset", distance=3.0, stage="rough", enabled=False, label="roughing allowance")
rep = m.evaluate()                 # sets Session.part and the stock box; returns the report
m.set(0, op="union"); m.move(1, 0); m.enable(1, True); m.remove(0); m.list()
s.save("station.lcs.json")         # the stack is in the file; Session.open evaluates it when first needed
```

`lithocam.modelstack` works without a session: `MS.evaluate(model_dict)`, `MS.Model.primitive(...)`,
`MS.Evaluator` (keeps the result of every prefix of the last stack, so a change to a late modifier does not redo
the early ones).

## Tools

Kernel **mesh**: manifold3d and numpy. Planar faces stay planar, edges stay edges. Kernel **field**: a signed
distance grid of the closed part, meshed by surface nets (`SdfStock.mesh`). Kernel **scan** / **file**: existing
readers.

### Sources

| id | Kernel behind it | Faces and edges |
|---|---|---|
| `box`, `wedge` | manifold3d `cube`, `extrude` | exact planes, every arris detected |
| `cylinder`, `cone`, `sphere` | manifold3d | faceted within `chord_tol` (default 0.05 mm, the chord deflection `lithocam.mesh` uses for STEP); the row states `segments` and `facet_sag_mm`; rims are edges |
| `extrude`, `revolve` | manifold3d `CrossSection` | outline as `x,y; x,y; ...` (loops separated by `|`, even-odd holes) or an SVG / DXF file; a prism is exact, a revolve is faceted |
| `file` | `studio.cam.load_part` (STL, height-field npz) | as the file; a part under 5 mm across gets a "metres?" warning |
| `scan_mesh` | `scanreg.load_surface` (STL, OBJ, PLY, GLB) | as the scan; may be open |
| `scan_cloud` | `scanblank.load_blank` (PLY, E57, LAS, XYZ, PTS, CSV): `method` `pat` (`lithocam.pointsdf`) or `closing`, then surface nets at the cell | none: a mesh at the cell |

### B-rep kernel (optional, docs/BREP_WORKER.md)

| id | What | Identity |
|---|---|---|
| `step` (source) | a STEP or IGES file read with exact faces in the B-rep worker; tessellated at `chord_tol` | `ModelResult.face_id`: the B-rep face of every triangle |
| `brep_transform` | move, rotate, one scale factor, drop to the table (exact lowest point) | exact; face ids kept |
| `brep_cut_plane` | keep the side against the normal | exact; the cut face is a B-rep plane; face ids numbered again |
| `brep_revolve`, `brep_extrude`, `brep_sweep`, `brep_loft` (sources) | bodies from 2D profiles (lines, arcs, splines) | exact; each face's parent is its profile segment |
| `brep_fillet`, `brep_chamfer` | constant radius or distance on selected edges (ids, convex, concave, face:F:convex) | exact; new faces are generated from their edges |
| `brep_draft` | taper selected faces about a neutral plane | exact; drafted faces are modified |
| `brep_shell`, `brep_thicken` | a wall from a solid, a solid from a sheet | exact offset faces |
| `brep_boolean` | union, difference, intersection with a B-rep model | exact; refused when the result is not valid |

While every enabled step is B-rep, the report says `brep_exact: true` and the model API offers `face_ids()`,
`ruled(path)` (the ruled-face JSON, made in the worker) and `write_step(path)`. A B-rep modifier after a mesh or field
step is an error. A mesh or field step drops the face ids and the exact faces, and clears a ruled-face file that
`ruled()` made. While the stack stays pure B-rep, a change to its B-rep steps recomputes that file with the same
rules (`ruled_recomputed` in the report). `write_record(path)` writes the plain-data body record. Details:
docs/BREP_WORKER.md.

### Mesh modifiers (exact)

| id | What | Identity |
|---|---|---|
| `transform` | move, rotate (roll, pitch, yaw), scale, drop to the table | exact |
| `mirror` | across a plane; `keep` unions both halves | exact |
| `array_linear`, `array_polar` | copies, united | exact; overlapping copies merge |
| `boolean` | union, difference, intersection with a second model | untouched faces keep their planes; new edges are exact |
| `cut_plane` | keep the side against the normal | the cut face is one exact plane |
| `crop_box` | keep what is inside a box | cut faces are exact planes |
| `subdivide` | more triangles on the same surface | exact |
| `fill_holes` | `meshfix.fill_holes` | adds cap faces; reports each rim's distance from its plane and warns when a rim is bent |

On an **open** mesh (a scan) `cut_plane` and `crop_box` clip triangles and add no cap; `boolean`, `subdivide`,
`smooth` and every field modifier refuse it. Fill the holes first.

### Lossy mesh modifiers (measured)

| id | What | Report |
|---|---|---|
| `simplify` | `meshsimplify.simplify` to `max_dev` mm, creases above `crease_deg` locked | backend, measured two-sided deviation; refused when the measurement does not meet the target |
| `smooth` | manifold3d `smooth_out` + `refine` | measured deviation from its input |
| `relief` | displaces the flat top by a height image (PNG / JPG / npy), white = `depth` mm | image size, pixel size, mesh edge; the rim of the top stays so the walls stay planar |

### Field modifiers (at a stated cell)

| id | What |
|---|---|
| `offset` | grow or shrink by a distance |
| `shell` | hollow to a wall thickness (an inner cavity) |
| `closing` | fill what a ball of the radius cannot enter |
| `opening` | remove what is sharper or thinner than the radius |
| `smooth_union` | union with a second model, blended over a distance |
| `machinable` | `statue.machinable`: closing by the tool radius, united with the original mesh |

Rules for every field modifier:

- **No default cell.** Give `cell` (mm), or `stage` (rough, semi, finish, detail): the cell is then that stage's
  machining tolerance T of the tolerance profile (docs/TOLERANCE.md; suggested profile: 2.0, 1.0, 0.3, 0.15 mm).
  With neither the step is an error.
- The row states `cell_mm`, where it came from, and the **measured two-sided deviation** of the result from the
  step's input (`meshsimplify.measure`). `offset` also states how far its vertices are from the exact offset
  surface (`offset_error_max_mm`).
- The sign is the ray-parity inside test (`statue.occupancy`). Within 2.5 cells of the wanted level the distance is
  the exact point-to-triangle distance when that band holds at most 3 million voxels (400,000 without the
  compiled distance kernel, where the numpy path does a few thousand points per second); else it is the distance
  between voxel centres (about half a cell). The row says which (`distance`).
- A grid above the voxel cap of `lithocam.finestock` (300 million) is refused with the number.
- **Manifold result.** Surface nets give an edge with four faces wherever a grid face alternates in sign
  (inside, outside, inside, outside), which a rough scan does often. Before meshing, the two outside corners of
  every such face are set just inside (`modelstack.fill_checkerboards`; a fill of less than one cell). The row
  states `ambiguous_corners_filled`. The same is done for the `scan_cloud` source. A result that is still not a
  closed manifold gets a warning with the edge counts (`boundary_edges`, `nonmanifold_edges`).
- Surface nets round every crease by about a cell. After a field modifier the result is marked
  `exact_faces: false`; `edgedetect` may find a rounded arris as two weak creases or none.

## What every result states

`ModelResult.report()`: `units` (mm), triangles, bounding box, diagonal, `closed`, volume (closed meshes),
`exact_faces`, warnings, and one row per step: kernel, lossy flag, the identity note, triangles, closed, volume,
bounding box, seconds, and the step's own numbers.

**Scale check.** A result that is empty, not finite, or whose bounding-box diagonal is outside 0.001 mm to
100 m is an error. lithocam reads every file in mm.

**Errors, not warnings.** A step that cannot be evaluated raises `ModelError` (headless: `ApiError`) with the
step number and the bad value. In the studio the part is left as it was and the Model tab shows the error in red.
There is no fallback kernel: when the `pat` point route cannot build a solid, nothing is substituted.

## Studio

The Objects dock has a **Model** tab beside Operations and Tools.

- Choose a source and press New stack. The list shows the source and the modifiers, each with a tick (enabled),
  its kernel and whether it is lossy.
- Add modifier (menus by kernel), Remove, Up, Down. The chosen row's parameters are in the Properties dock, built
  by the same code as an operation's.
- Every change evaluates the stack in a worker thread after 0.35 s without edits. The window stays live. The
  status line names the step in work. Cancel stops at the next step; a step in work finishes first. A change made
  while an evaluation runs cancels it and starts again.
- On success the part, the stock box (5 mm margin) and the scene are updated and the report is shown. Saved
  selections are resolved again (docs/SELECTION.md).

## Engraved text

`Session.engrave_text("TEXT", height_mm, origin=(x, y))` returns the `paths` of an `engrave` step from the
Hershey single-stroke fonts shipped in `lithocam/drawing/data` (`futural`, `rowmans`). Engraving is a toolpath on
the part, not a change of the model. Raised text needs outline fonts and is not built.

## Measured on the test parts

Numbers from `python/tests/test_modelstack.py` (numpy distance kernel, the compiled one was not in the test
environment).

- Box 40 x 30 x 20 mm, `offset` +3 mm at a 1.5 mm cell: volume within 3 % of the rounded-box formula; vertices
  within 1.5 mm (one cell) of the exact offset surface, RMS below 0.3 mm.
- Same box, `offset` -3 mm: volume within 4 % of 34 x 24 x 14 mm. The sharp corners of an inward offset are
  rounded by the mesher.
- `shell` 4 mm at a 1 mm cell: volume within 5 % of the analytic shell.
- `closing` 3 mm at a 1 mm cell closes a 4 mm slot: volume within 2 % of the solid box.
- Sphere point cloud (6,000 points, radius 40 mm), `scan_cloud` with `pat` at a 4 mm cell: volume within 3 %.

## Limits

- Field results have rounded creases. Use them for roughing allowances, machinable closings, shells and scan
  repair, not as the finish target of a part with exact faces.
- A heavy step cannot be interrupted inside itself; Cancel takes effect at the next step.
- Without the compiled distance kernel (`_lithocam_meshopt`) the deviation measure samples 3,000 points per
  direction and `simplify` falls back to manifold3d with a warning.
- `fill_holes` caps a bent rim with a fan or ear-clipped surface. Crop after filling, not before.
- `relief` samples the image at the mesh vertices; detail finer than `max_edge` is lost.
- When a station has a ruled-face JSON (`ruled_path`) and the stack changes the part, the path is cleared and
  the ruled steps are errors: see "The ruled-face file and the stack". (Before 2026-11-21 round 2 it only warned.)
- The second body of a boolean is edited as JSON text in the studio.
- Not built: fillet, chamfer geometry, loft, sweep, draft, sketching, sharp-feature meshing of fields.

## The ruled-face file and the stack (added 2026-11-21)

`Station.ruled_path` holds faces computed for one geometry. When the stack gives another, cutting from that file
would cut the old faces. So:

**How "differs" is decided.** By a hash of the evaluated triangles, `modelstack.geometry_hash(V, F)`: corner
coordinates quantised at 1e-6 of the bounding-box diagonal (absolute, so a moved part differs), each triangle
started at its smallest corner with its winding kept, the triangles sorted, sha1. It does not depend on vertex or
face order. It is compared with the geometry the file was made for:

- `Station.ruled_for`, when the file was bound to a part with `Session.set_ruled_path(path)` (the hash of the
  part at that moment);
- else the stack's source alone, without modifiers. A file that came with the station belongs to the part before
  any modifier.

Not decided by modifier flags: a stack whose modifiers change no triangle (a zero transform, `segment`) gives the
same hash and keeps the path.

**When it differs.**

- `Station.ruled_path` is emptied. The old value goes to `Station.ruled_cleared`: `path`, `ruled_for`,
  `part_hash`, `reference_hash`, `basis`, `reason`. It is saved with the station.
- The evaluation report has `ruled_path_cleared` and a warning line.
- `wire_ruled` and `disc_ruled` steps are errors: "ruled faces must be recomputed for the modelled part". Nothing
  is cut from the old faces. The studio lists it in Issues on each such step.

**Getting it back.**

```python
s.set_ruled_path("new_ruled.json")                  # faces made again for the modelled part; binds them to it
s.restore_ruled_path()                              # only when the part is again the geometry the file was for
```

A station without a model stack is not touched. Tests: `python/tests/test_model_round2.py`,
`python/tests/test_studio_model2_ui.py`.

`restore_ruled_path` has no override (the keyword `accept_for_current_part` was removed on 2026-11-22). It
restores only when the evaluated part's geometry hash equals the hash the file belongs to. Any other part is an
error: make the faces again and bind them with `set_ruled_path`.
