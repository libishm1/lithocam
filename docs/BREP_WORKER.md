# B-rep worker: exact faces from STEP

Date: 2026-11-24. Status: stages B1 and B3 built and tested. Not yet visually validated by the owner (pictures of
three example parts: `outputs/2026-11-24/brep_worker/examples/` in the workspace).

lithocam can read a STEP part with its exact faces: planes, cylinders, cones, spheres, tori, extrusions, surfaces of
revolution and B-spline patches. The geometry kernel runs in its own process, the **B-rep worker**. The studio never
loads the kernel itself, so the studio installs and runs without it, and a kernel crash never closes the studio.

| Piece | Where |
|---|---|
| Interface (calls, results, failures) | `python/src/lithocam/brep/api.py`, `results.py` |
| Backend 1: OpenCASCADE through OCP | `python/src/lithocam/brep/occ.py`; B3 calls in `occ_curves.py` (curves, profiles, sheets), `occ_shapes.py` (bodies, assemblies, health, split, booleans, selectors, files), `occ_model.py` (modelling), `occ_record.py` (body record) |
| Body record: schema and check | `python/src/lithocam/brep/record.schema.json`, `record.py` |
| Worker process and its client | `python/src/lithocam/brep/worker.py`, `client.py` |
| Ruled-face analysis through the interface | `python/src/lithocam/brep/ruled.py`, `rules.py` |
| Model stack kernel "brep" | `python/src/lithocam/brep/stack.py`; hooks in `modelstack.py`, `studio/model_api.py` |
| Tests | `python/tests/test_brep_interface.py`, `test_brep_worker.py`, `test_brep_ruled.py`, `test_brep_stack.py`, `test_brep_b3.py`, `test_brep_corpus.py`, `test_brep_stack_b3.py` |
| Corpus of hard cases | `python/tests/data/brep_corpus/` (`cases.json`, STEP files written by `make_files.py`) |
| Example: three stone parts | `examples/parts/brep_stone_parts.py` |

## Set up

The worker needs OCP, the Python bindings of the OpenCASCADE kernel. Keep it out of the studio environment:

```text
python -m venv model_env
model_env/Scripts/python -m pip install cadquery-ocp      # Windows; model_env/bin/python elsewhere
set LITHOCAM_MODEL_PYTHON=C:\path\to\model_env\Scripts\python.exe
```

The worker starts with the first B-rep call. It uses, in this order: an interpreter given in code
(`WorkerBRep(python=...)`); the studio's own Python when OCP imports there; the Python named by
`LITHOCAM_MODEL_PYTHON`. With none of them every call answers `FAIL no Python with the 'occ' backend's package ...`
and the rest of lithocam works as before. The same environment runs the part recipes of `docs/PART_MODELLING.md`.

The development machine used an existing environment: Python 3.12.7, cadquery-ocp-novtk 8.0.1.1.0, numpy 2.5.4.
The worker started in 1.7 s there.

## Use it from the studio's model API

```python
from lithocam.studio import api
s = api.Session("ur10e")
m = s.model("step", path="part.step")              # the STEP file is the base of the stack
m.add("brep_transform", rotate="0,0,90", to_table=True)
m.add("brep_cut_plane", normal="0,0,1", offset=180.0)
rep = m.evaluate()                                 # rep["brep_exact"] is True; triangles keep face ids
ids = m.face_ids()                                 # the B-rep face id of every triangle
m.ruled("part_ruled.json")                         # the ruled-face JSON, made in the worker, bound to the part
m.write_step("part_out.step")                      # the exact result as STEP
```

The stack rule is **B-rep steps first, then mesh, then field**:

- `brep_transform` and `brep_cut_plane` work only directly after the `step` source or another B-rep step. Elsewhere
  the evaluation stops with "B-rep modifiers come first".
- Once a mesh or field step is enabled, the exact faces are gone: `face_ids()` is None, `write_step` and `ruled`
  refuse, and a ruled-face file that `ruled()` made is cleared (kept in `Station.ruled_cleared`). Switch the step
  off again and `restore_ruled_path()` puts it back.
- `brep_transform` takes one scale factor. A non-uniform scale turns circles into ellipses; use the mesh
  `transform` after the B-rep steps for that.

## Use it directly

```python
from lithocam import brep
b = brep.connect()                     # "worker" (default) or "direct" (OCP in this process)
d = b.open("part.step")                # DocInfo, or Fail
if not d:
    print(d)                           # FAIL <reason>
f = b.face(d.doc, 3)                   # FaceInfo: kind, data, area, uv bounds, orientation
t = b.tessellate(d.doc, chord_tol=0.05)
b.shutdown()
```

Every call returns a result object from `lithocam.brep.results` or a `Fail`. No exception crosses the interface. A
`Fail` is false in an `if`, prints as `FAIL <reason>`, and has a `kind`:

| kind | Meaning |
|---|---|
| `input` | a bad argument: unknown file, face id out of range, wrong array shape, an option the call does not take |
| `kernel` | the kernel refused or raised |
| `unavailable` | no backend: no Python with OCP, or the worker could not start |
| `timeout` | the request took longer than allowed; the worker was stopped |
| `crash` | the worker process died; the caller goes on |
| `protocol` | a malformed message (a bug, not a user error) |
| `refused` | the kernel declined the operation, or finished it with a body that fails its own validity check; the reason names which, with the kernel's own status where it gives one |

## The calls

Ids are 0-based integers. The same file gives the same ids every time: they are the order in which the kernel's
indexed map first meets each solid, shell, face, edge and vertex while walking the shape. Lengths are mm: the STEP
reader converts the file's units to its target unit, which is mm (`xstep.cascade.unit`, read on the development
machine).

| Call | Gives | Exact or sampled |
|---|---|---|
| `info()` | backend, kernel version, formats, call list | |
| `open(path)` | a document from STEP (`.step`, `.stp`) or IGES (`.iges`, `.igs`); counts, boxes | exact |
| `document(doc)`, `close(doc)` | the document's counts and boxes; drop it | |
| `make(kind, ...)` | `box`, `cylinder`, `cone`, `sphere`, `torus`, `bspline_face` (poles, degrees, weights) | exact |
| `transform(doc, matrix)` | a moved copy; rotation, translation, uniform scale | exact |
| `cut_plane(doc, normal, offset)` | the part on the side against the normal | exact |
| `topology(doc)` | solids, shells, faces, edges, vertices; face edges and neighbours, edge faces | exact |
| `face(doc, i)` | kind, kind data, area, uv bounds, orientation, periodicity, box | exact |
| `evaluate(doc, i, uv)` | point, first and second derivatives, outward normal, k1, k2, directions, Gaussian, mean | exact |
| `iso_curve(doc, i, "u" or "v", value, n)` | the curve kind, n points across the uv box, a trim flag per point | points sampled |
| `closest_point(doc, i, points)` | nearest point on the trimmed face, its uv, the distance | exact |
| `edge(doc, i)`, `edge_eval(doc, i, t)` | curve kind and data, range, length; point, first and second derivative | exact |
| `classify_uv`, `classify_point` | inside (1), outside (0), on (2) the face trim or the solid | exact within `tol` |
| `intersect_line(doc, origin, direction, t0, t1)` | hits: line parameter, point, face id | exact within `tol` |
| `section(doc, origin, normal)` | polylines with a face id per segment, and the exact section curves | see below |
| `offset_boundary(doc, i, d, mode)` | the face boundary moved for a kerf | see below |
| `tessellate(doc, chord_tol, angle_tol)` | vertices, triangles, a face id per triangle | sampled |
| `mass(doc, solid)` | volume, area, centroid, inertia about the centroid (density 1) | exact |
| `write_step(doc, path)` | the document as STEP (AP214, the kernel's default schema) | exact |
| `ruled(doc, **rules)` | `lithocam.ruled`'s RuledReport JSON (next section) | as `lithocam.ruled` |

Kind data in `face()`: plane `origin, axis, x_dir`; cylinder `origin, axis, radius`; cone `origin, axis, apex,
half_angle, ref_radius` (the half angle is negative when the cone narrows along its axis); sphere `centre, radius`;
torus `centre, axis, major_radius, minor_radius`; extrusion `direction, basis_curve`; revolution `axis_origin, axis,
basis_curve`; bspline and bezier `u_degree, v_degree, nb_u_poles, nb_v_poles, rational, poles` (plus `weights`,
knots and multiplicities where they exist); offset `offset, basis_surface`.

**Curvature sign.** `normal` is the outward normal (the face orientation applied). k1 >= k2 and the mean curvature
are measured against that normal, with the second fundamental form L = S_uu . n: a convex face has negative
curvatures (a sphere of radius 10 gives k1 = k2 = -0.1). The Gaussian curvature does not depend on the sign.
Derivatives are of the surface as parameterised.

**Section.** The kernel cuts the solid with the plane and returns exact section edges. Each edge's curve kind and
data (a line, a circle, an ellipse or a B-spline) is in `curves`, with the face it lies on. The polyline points are
samples of those curves within `deflection` (chord); a line gives its two ends.

**Offset for kerf.**

- `mode="normal"`: every boundary point moves by `d` along the outward face normal (the wire centre at the kerf
  offset). On a **plane** this is a translation: exact, and each curve carries its `translation` vector. On a
  **ruled or curved** face the normal turns along the edge: the loop is **sampled** point by point
  (`exact: false`).
- `mode="in_plane"`: a 2D offset of a **planar** face inside its plane, `d > 0` outward, convex corners rounded by
  arcs. Exact: lines and arcs from the kernel. Other faces answer `FAIL ... needs a planar face`.

**Tessellation.** Each face is meshed alone, so vertices are not shared between faces; the model stack welds them
(quantum 1e-9 of the diagonal, as `modelstack.weld`) and keeps the face id of every triangle. Triangles wind
counter-clockwise seen from outside. Older triangulations are cleared first, so the same input gives the same mesh.

## The ruled-face JSON through the interface

`lithocam.brep.ruled` is `lithocam.ruled`'s algorithm written against the interface: the exact ruled test by surface
kind and degree, iso-curve straightness, rulings clipped to the trim by classification and bisection, access by
line-solid intersection, the labels and the wire metrics. It uses `document`, `topology`, `face`, `evaluate`,
`classify_uv`, `classify_point` and `intersect_line` only. In the worker it runs as one request.

`lithocam.ruled` itself is unchanged. On the six example STEP files (`python/tests/data/step/`) at the default rules
the two JSON reports are **exactly equal**: no number differs, not in the last digit (record:
`outputs/2026-11-24/brep_worker/ruled_equality_full_rules.jsonl` in the workspace). The test allows 1e-9 relative
or 1e-9 of the part diagonal. The analysis took 3 to 40 s per part on the development machine (the same as
`lithocam.ruled`), which is why the default test run uses reduced sampling on all six files and the default rules on
one (`LITHOCAM_BREP_FULL=1` runs all six at the default rules).

## Tolerances and where they come from

| Value | Where it comes from |
|---|---|
| chord 0.05 mm, angle 0.2 rad (tessellation, sampled curves, when the caller gives none) | the defaults of `lithocam.mesh` for STEP; `modelstack.CHORD_TOL_MM` |
| classification and intersection `tol` = 1e-7 x the document diagonal | `lithocam.ruled` |
| curvature tolerance 1e-7 x the face diagonal | `lithocam.ruled` |
| document box (`bbox_min`, `bbox_max`, `diagonal`) | the kernel's quick box, as `lithocam.ruled`'s `scale`; it can exceed the shape |
| `tight_min`, `tight_max` | the box of the exact geometry; `brep_transform` drops to the table with it |
| request timeout 120 s; start timeout 120 s | the client's defaults; set per client or `with b.deadline(s):` |
| ruled timeout 600 s from the model API | ten times the longest example analysis (43 s) |

None of these is a physical constant. The chord is a modelling choice and it adds to any toolpath tolerance.

## The protocol

JSON lines over the worker's standard input and output, UTF-8, one request at a time.

1. The worker writes a hello line: `{"hello": "lithocam.brep", "protocol": 1, "ok": true, "type": "BackendInfo",
   "data": {...}}`, or `{"hello": ..., "ok": false, "kind": "unavailable", "fail": "..."}` and exits with status 2.
2. Request: `{"id": 7, "op": "face", "args": {"doc": "d1", "face": 3}}`.
3. Response: `{"id": 7, "ok": true, "type": "FaceInfo", "data": {...}}` or
   `{"id": 7, "ok": false, "kind": "input", "fail": "face id 99 is not in 0 .. 8", "op": "face"}`.
4. numpy arrays travel as `{"__nd__": "<f8", "shape": [n, 3], "b64": "..."}` (raw bytes, base64).
5. `{"id": 9, "op": "shutdown"}` answers `{"id": 9, "ok": true, "type": "shutdown"}`; the worker exits 0. End of input
   exits 0 as well.

The kernel prints to standard output. The worker moves descriptor 1 onto standard error before it loads the backend
and writes the protocol on a private copy of the original descriptor, so prints never corrupt a message.

The client (`WorkerBRep`) gives each worker a generation number and writes document handles as `w2:d1`. After a
crash or a timeout the next call starts a new worker; an old handle then answers `FAIL ... open it again` instead
of naming another document. The model stack keeps the recipe of each B-rep step and replays it when its handle is
stale. `shutdown()` asks the worker to exit and stops it if it does not; it also runs when Python exits.

## Stage B3: what more the worker does

Every result now carries `exactness`: `"exact"` (the kernel's own geometry, rounding only), `"sampled"` (points or
curves sampled; `tolerance` is the sampling tolerance in mm) or `"estimated"` (a numerical estimate; `tolerance` is
the error bound the kernel states, or None). Mass properties are `estimated`: the volume's tolerance is the relative
error of the kernel's adaptive integration times the volume.

### Curves as plain data

A curve crosses the interface as a **curve record**. In: `{"kind": "line", "points": [p0, p1]}`, `{"kind": "arc",
"points": [p0, p_mid, p1]}`, `{"kind": "spline", "points": [...]}` (interpolated), `{"kind": "edge", "doc": D,
"edge": i}`. In and out: `line` (origin, direction), `circle` and `ellipse` (centre, axis, x_dir, radii),
`bspline` (degree, poles, weights, knots, mults, periodic), `bezier`, each with `t_range`. A **profile** is a list
of curve records joined end to end.

| Call | Gives | Exact or sampled |
|---|---|---|
| `fit_curve(points, tol)` | a B-spline within tol; the achieved deviation (max, rms) and `within_tolerance` | the curve is exact; its distance from the points is measured |
| `interpolate(points)` | the B-spline through every point | exact |
| `curve_length(curve)`, `resample(curve, n or spacing)` | length; points equally spaced by arc length | exact |
| `curve_crossings(a, b, tol, plane)` | 3D: the closest pairs within tol; with a plane: crossings of the projections, and the gap along the normal | exact within tol |
| `offset_profile(curves, d)` | a closed planar profile offset in its plane, `d > 0` outward, corners as arcs, self-intersections trimmed by the kernel; deviation measured at stations | the kernel keeps lines and arcs as lines and arcs; a spline's offset is the kernel's curve; the measured deviation is in `deviation` |
| `ruled_surface(a, b)` | the ruled sheet between two curves | exact |
| `extrude_curve(curves, vector, solid)` | a sheet, or a solid from a closed profile | exact |
| `extend_sheet(doc, edge, d)` | the sheet grown past a boundary edge | analytic surfaces: the same surface; B-spline: the kernel's tangent (C1) continuation; `measured_extension` states what was reached |

`extend_sheet` refuses an edge that is not a whole side of the face's parameter box, a face with holes, and a face
trimmed inside its box: the kernel rebuilds the face over its enlarged parameter box and would drop them (found on
the corpus case "sheet with a hole"). It also refuses when the kernel returns the face unchanged.

### Bodies, assemblies and health

| Call | Gives |
|---|---|
| `bodies(doc)` | every solid, closed shell and sheet (open shell or free face) with its face ids |
| `open_assembly(path)` | a STEP file read with its product structure: each leaf part at its placement in one document; `bodies` adds name, path, matrix and `mirrored` |
| `write_assembly(path, parts)` | a STEP assembly; each part `{doc, name, matrix}` is a named instance |
| `open(path)` | as before, with `report.health`: validity, bodies, open edges of closed bodies, largest tolerance (self-intersections: `health`) |
| `health(doc, tol_limit)` | per body: valid (the kernel's checker), open edges, free vertices, tolerance outliers above `tol_limit` (default the tessellation chord, 0.05 mm: a looser entity is less precise than the mesh made from it), self-intersections (the kernel's argument check with self-interference on); what could not be checked is listed, never left out |
| `heal(doc, tol)` | a healed copy: the kernel's shape fixer, then sewing of open shells within tol; closed shells become solids; `report`: before, after, actions, refused, still_wrong |
| `extract_faces(doc, faces)` | a sheet of copies of the selected faces |

A **mirrored instance** (a placement with a negative determinant) is copied through its transformation, so its
solid is not inside out. Without that the kernel's placement gave a volume of -6000 mm3 for a 6000 mm3 block.

### Split and booleans

| Call | Gives |
|---|---|
| `split_plane(doc, normal, offset)` | both halves in one document; `report.below` and `report.above` name the solids; the two halves share the one cut face |
| `cut_plane(doc, normal, offset)` | unchanged: the part against the normal |
| `boolean(op, a, b)` | union, difference (a minus b), intersection; the result passes the kernel's validity check or the call is refused; `report` has the three volumes |
| `union_all(docs)` | the union of many |
| `select_edges(doc, sel)` | ids, `all`, `convex`, `concave`, `face:F`, `face:F:convex` (the kernel's concavity test per edge) |
| `select_faces(doc, sel)` | ids, `all`, `kind:K`, `normal:x,y,z[:deg]`, `side:x,y,z[:deg]` (planar faces; default 1 degree) |

**Parents.** Every operation that makes a new body from others sets `parents`: one entry per new face, `{"face",
"from": [[input, "face" or "edge", id], ...], "how": "kept" | "modified" | "generated" | "new"}`, from the kernel's
history. Inputs are `"a"`, `"b"` (booleans), `"0"`, `"1"`, ... (union_all), `"profile"` and `"sections"` (curves).

### Modelling

| Call | Notes |
|---|---|
| `revolve(profile, axis_origin, axis_dir, angle)` | closed planar profile: a solid; open: a sheet |
| `sweep(profile, path, frenet)` | the profile sits where the path starts, across it |
| `loft(sections, solid, ruled)` | two or more profiles |
| `fillet(doc, radius, edges)`, `chamfer(doc, distance, edges)` | constant radius or symmetric distance on selected edges; fillet faces are `generated` from their edges |
| `draft(doc, faces, angle, pull, neutral_origin)` | the faces turn about the neutral plane; a positive angle narrows the body along the pull |
| `shell(doc, thickness, open_faces, outward)` | a wall inward (or outward), open where the selected faces were |
| `thicken(doc, thickness)` | a sheet made a solid; an inside-out kernel result is turned and the report says so |
| `intersect(doc_a, fa, doc_b, fb, trimmed)` | intersection curves of two faces, or of their surfaces over the faces' parameter boxes; exact curves, sampled points |
| `geodesic_offset(doc, face, curve, d)` | a curve moved along the face by d: fourth-order Runge-Kutta on the geodesic equations, from the surface's first and second derivatives; `tolerance` is the change when the step is halved; points that leave the trim are flagged |

A failure returns `Fail(kind="refused")` with the kernel's reason, for example `fillet: the kernel could not fillet
radius 25.0 mm on 12 edge(s); 8 faulty contour(s): ChFiDS_StartsolFailure`.

### The body record

`record(doc)` gives the body as plain data and `from_record(record)` builds it again. Schema:
`lithocam/brep/record.schema.json`; `lithocam.brep.record.check(rec)` tests a record against it without a schema
library (the schema uses only type, required, properties, items and enum). Contents: vertices (point, tolerance);
edges (curve record, range, end vertices and the order the kernel stores them, tolerance); faces (surface record
with its frame, orientation, tolerance, loops of edge uses with their 2D parameter curves); shells; solids; free
shells and faces; bodies; notes. Surface records keep the exact kind (plane, cylinder, cone, sphere, torus with
origin, axis, x_dir, y_dir; extrusion and revolution with their basis curve; offset; B-spline and Bezier with
degrees, poles, weights, knots and multiplicities). A kind outside these is converted to a B-spline by the kernel,
listed in `notes`, and the record is then `estimated`.

Round trip record, kernel, record: identical records for a box, a cylinder, a cone, a sphere, a torus, a degree-1
hyperbolic paraboloid, a rational dome, a filleted cube and the baluster STEP; the same face kinds, areas (1e-12
relative) and volume.

### Files and units

`write_step(doc, path, unit)` writes mm, inch or m; `write_iges(doc, path, unit)` writes IGES (B-rep entities; a
few lines on the kernel's IGES writer). The STEP reader converts every length to mm. The corpus holds a 10 x 20 x
30 mm box written in inches and in metres; both read back as 10 x 20 x 30 mm. The unit setting is applied after the
STEP translator is initialised; before that the kernel ignores it without a message (found while writing the
corpus files: the "inch" file came out in mm).

### Corpus of hard cases

`tests/data/brep_corpus/cases.json` lists cases with an expected outcome; `tests/test_brep_corpus.py` runs them all
in both modes. A refusal is an accepted outcome where the case declares it. Outcomes on the development machine:

| Case | Outcome |
|---|---|
| two boxes touching face to face, union | body, 2000 mm3 |
| a cylinder touching a box along a line, union | body |
| a box minus a box sharing four faces | body, 500 mm3 |
| a box intersected with itself | body, 1000 mm3 |
| a sliver 1e-5 mm thick | body, 0.001 mm3 |
| fillet 4.999 mm on every edge of a 10 mm cube | body |
| fillet 5 mm on every edge of a 10 mm cube | refused: faulty contour, no reason from the kernel |
| fillet 6 mm on every edge of a 10 mm cube | refused: the kernel finished, its body fails its validity check |
| a sheet with a hole, from STEP | a sheet with 5 open edges, no problem |
| extend that sheet | refused: it would drop the hole |
| thicken that sheet by 5 mm | solid, 43,716.8 mm3 |
| an assembly with a mirrored instance | 3 solids, 1 mirrored, valid |
| split a box by the plane of its top face | body (nothing above) |
| an inward offset wider than the profile | refused: nothing is left |

### In the model stack

B-rep sources: `step`, `brep_revolve` (profile in the xz plane, x = radius), `brep_extrude` (profile in xy, xz or
yz, extruded along +z, -y or +x), `brep_sweep` (profile across the path start), `brep_loft` (sections at heights).
Profiles in stack parameters: 2D segments `[{"line": [[a, b], [a, b]]}, {"arc": [...3 points]}, {"spline": [...]}]`
or the outline text `"a,b; a,b; ..."`. B-rep modifiers: `brep_transform`, `brep_cut_plane`, `brep_fillet`,
`brep_chamfer`, `brep_draft`, `brep_shell`, `brep_thicken`, `brep_boolean` (the second body a B-rep model). Each
row reports `face_parents` (counts by kind) and `brep_valid`; `ModelResult.brep["parents"]` holds the full map of
the last step. Switching a step off gives the earlier body back (the stack is evaluated again from its data).

Studio model API: `ruled(path, **rules)`, `write_step(path)`, `write_record(path)`, `face_ids()`, `brep_doc()`
(the interface and the handle of the current body, for any call above). A ruled-face file made by `ruled()` is
**recomputed** with the same rules when the B-rep steps change and the stack stays pure B-rep; the report says
`ruled_recomputed`. After a mesh or field step it is cleared, as before.

Example: `examples/parts/brep_stone_parts.py OUT_DIR` builds a baluster (revolve of lines, an arc and a spline), a
moulding (a cove profile swept along a run and a bend, its top arrises filleted) and a voussoir (an arch block
extruded, its joint faces drafted 2 degrees) and writes STEP, the body record, the ruled JSON and a picture coloured
by surface kind for each.

## A second backend

1. Write a module with a class `Backend` whose methods have the names and arguments of `lithocam.brep.occ.Backend`
   and return the classes of `lithocam.brep.results`. Raise on bad input (`InputError` for the caller's mistakes);
   `DirectBRep` turns every exception into a `Fail`.
2. Add it to `lithocam.brep.api.BACKENDS` and its kernel package to `lithocam.brep.client.BACKEND_MODULE`.
3. The ruled analysis needs nothing more: `lithocam.brep.ruled` uses the interface calls only.
4. Run the interface tests against it (add its name to the `iface` fixture in `tests/brep_support.py`) and the ruled
   equality test; a backend is adopted only when the ruled JSON agrees with backend 1 within the test's tolerance
   and nothing is refused on the example parts.

No kernel type crosses the interface. A backend in another language can sit behind the same JSON-lines protocol as
its own executable.

## Known limits

- IGES is read, not written. STEP is written as one shape; assemblies are read as one compound.
- `offset_boundary` on a curved face is sampled (see above); the in-plane offset is planar faces only.
- `extend_sheet` extends whole sides of untrimmed faces only. `geodesic_offset` is lithocam's own integration, not
  a kernel call.
- Assembly paths start at the root's children; the root product's own name is not in the path.
- `split_plane` returns both halves sharing one cut face; to handle them apart, use `bodies` or `cut_plane` twice.
- No STEP writer for assemblies with colours or layers; no IGES assembly structure.
- `section` chains section edges end to end; where more than two edges meet, a polyline ends there.
- `closest_point` on a seam or a pole returns one of the equal parameter values.
- `transform` has no mirror and no non-uniform scale.
- One request at a time per worker. A timeout or a crash loses the worker's open documents.
- `topology` reports a face's orientation as the kernel first meets it; a face shared by two solids is listed once.
- The record's schema check covers the keywords the schema uses; it is not a full JSON Schema validator (none is
  installed, and nothing new was installed).
- Nothing here is visually validated by the owner yet.

## Licence

OCP is Apache-2.0. The OpenCASCADE kernel is LGPL-2.1 with an exception. It is an optional install, loaded only in
the worker process and never bundled with lithocam.
