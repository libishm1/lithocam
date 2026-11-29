# Automatic edge detection for machining

`lithocam.edgedetect` finds the edges a machinist would pick by hand on a part and returns them as ordered, oriented
polylines. Each chain carries a suggested operation. `to_operation` turns selected chains into the exact input an
existing step already takes, so a detected edge is machined without hand picking.

| Piece | Where |
|---|---|
| Detection, classification, chaining, conversion | `python/src/lithocam/edgedetect.py` |
| Tests | `python/tests/test_edgedetect.py` |
| Smooth ridge and valley lines (reused) | `lithocam.statue.feature_lines` |
| Consumers | `studio.ops.chamfer`, `studio.ops.engrave`, `discsaw.profile_cuts` (`disc_cut`), `statue.trace_passes`, `statue.pencil_passes` |

## API

```python
from lithocam import edgedetect as ED

es = ED.detect(V, F)                         # triangle mesh; or ED.detect(tris), ED.detect("part.stl"), ED.detect("part.step")
es = ED.detect(V, F, denoise=5)              # scanned mesh: bilateral normal filter first
es = ED.detect(V, F, tool_radius=3.0)        # machining lengths: chains >= 2 tool radii, smooth lines below the tool radius
es.counts()                                  # {"convex": 12, ...}
top = es.select(kind="convex", op="chamfer")
inp = ED.to_operation(top, "chamfer", width=2.0)      # {"step": "chamfer", "params": {"paths": "x,y; ...", "width": 2.0}}
moves = studio.ops.chamfer(tris, mesh, tool, stock, **inp["params"])
val = ED.to_operation(es.select(kind="concave"), "statue_trace")   # {"lines": [statue.FeatureLine]}
res = statue.trace_passes(model, cutter, val["lines"])
```

`EdgeChain` fields: `id` (stable), `kind`, `points (n, 3)`, `tangents`, `normal_left`, `normal_right`, `closed`,
`length`, `angle_deg` (mean crease angle; also min and max), `vertices` (mesh ids, -1 for STEP), `op`,
`alternatives`, `note`, `extra` (`top_edge`, `planar_normal_to_axis`, `opening_deg`, `radius_min`, `brep`).
`EdgeSet.to_json()` writes everything. CLI: `python -m lithocam.edgedetect part.stl [--json out.json] [--denoise 5]`.

## Classes and suggested operations

| kind | Rule | Suggested op | Alternatives |
|---|---|---|---|
| `convex` | the normal turns by at least `angle_hi` across the edge; the other face lies below the first face's plane | top edge (one face within `top_deg` of the axis): `chamfer`; else `edge_profile` (catalog step without a generator) | `edge_profile`, `chamfer`, `disc_cut` (closed, planar) |
| `concave` | same, the other face above | `statue_trace` (V tool along the valley) | `statue_rest` (ball pencil), `engrave` |
| `boundary` | an edge with one face (open scans, B-rep free edges) | closed and planar normal to the axis: `disc_cut`; else none | |
| `silhouette` | `silhouette=True`: between a face with n.a > sin(`silhouette_deg`) and one without | closed and planar: `disc_cut` | `chamfer` |
| `ridge` | smooth line, convex curvature radius below `radius_max` | none (reported; `trace_passes` does not cut ridges) | |
| `valley` | smooth line, concave curvature radius below `radius_max` | `statue_trace` | `statue_rest`, `engrave` |
| `tangent` | STEP only, `include_tangent=True`: G1 edge, crease below `angle_lo` everywhere | none | |

`to_operation(chains, op)`:

- `chamfer`, `engrave`: `paths` text `x,y; x,y | ...` from the chains joined end to end. Chamfer refuses chains that
  are not top edges (the step reads the top height under each point) unless `force=True`.
- `disc_cut`: the chains joined into one closed outline, collinear vertices removed with the disc saw's own threshold,
  counter-clockwise in xy.
- `statue_trace`, `statue_rest`: `statue.FeatureLine` objects. The normals are the face bisectors (the trace tool axis).

## Selection backend for the studio (`lithocam.edgeselect`)

The studio will pick edges and faces with a selection tool. The backend for it has no GUI dependency.

- **Face groups.** `EdgeSet.groups` are planar or smooth regions bounded by the detected convex, concave and
  boundary chains (mesh), or the B-rep faces (STEP, `brep_face` is the file's face index). Each group has `area`,
  `centroid`, `normal`, `planar`, `flatness` and the ids of its chains. Each chain's `extra["groups"]` names its one
  or two groups. `EdgeSet.V`, `F` and `face_group` keep the triangles for picking (STEP: its tessellation).
- **Stable ids.** Chain and group ids hash geometry normalised by the bounding box. Re-detection with the same
  parameters gives the same ids. So does a shuffled vertex or face order, a translation or a scale.
- **Picking.** `pick_chain(es, origin, direction, tol, tol_deg, kinds, ids, visible_only)` returns the nearest chain
  to the ray. It accepts a chain within `tol` x diagonal + t tan(`tol_deg`). A pixel radius r at focal length f
  (pixels) is `tol_deg = atan(r / f)`. With `visible_only`, edges behind the first surface hit are skipped.
  `pick_group(es, origin, direction, ids)` returns the group of the first triangle hit. `ray_hit` gives the
  triangle, t and point.
- **Growing.**
  - `grow_tangent(es, seed, max_turn_deg=15)` gives the tangent-continuous run across junctions.
  - `grow_loop(es, seed, group=None)` gives the closed loop along an adjacent group's border. By default it uses the
    group whose normal faces the axis most, so a top edge gives the top outline.
  - `group_edges(es, gid)` gives a group's border chains. `chain_groups(es, cid)` gives the groups beside a chain.
- **Selection records.** `make_selection(es, ids, kind, op)` builds a `Selection` with `kind` (`edge_chain`,
  `closed_loop` or `face_group`), `ids`, the detection `params`, a part fingerprint and per-item geometry.
  - The fingerprint holds the bounding box, counts, area and a hash of the sorted quantised vertices, so it does not
    depend on vertex order.
  - `to_json` / `Selection.from_json` store the record in a station file.
  - `resolve(sel, es)` and `resolve_part(sel, V, F)` (re-detect with the stored parameters) return `ok`,
    `missing`, `part_changed`, `params_changed` and a message. For each lost id the message names the nearest item
    of the same kind as a candidate. A candidate is never applied silently.
- **Operation table.** `OP_TABLE` / `selection_table()` give, per studio step, the selection kinds it takes and the
  parameter each fills. `pickable(op, es)` lists the ids to offer. `accepts(op, kind, item)` says why an item is
  refused. `fill(op, selection, es, **params)` builds the step input. One selection can fill several operations.

| Step | Takes | Fills |
|---|---|---|
| `chamfer` | top convex edge chains, closed loops | `paths` |
| `engrave` | edge chains, closed loops | `paths` |
| `disc_cut` | one closed loop, one planar face group (outer border in plan) | `outline` |
| `disc_comb` | one closed loop, one planar face group | `region` (polygon) |
| `raster`, `waterline`, `steep_shallow`, `surfacing5`, `pointing` | one closed loop, one face group | `boundary` (polygon) |
| `statue_trace`, `statue_rest` | concave or valley chains; face groups | `lines` (`statue.FeatureLine`); `region` (box) |
| `statue_finish5`, `slice_passes` | face groups | `region` (box) |
| `drill`, `core_drill`, `tap`, `bore` | closed loops (hole rims) | `points` (centre and top per loop) |
| `face`, `rough_plane`, `flat_land`, `rest`, `pencil`, `adaptive_raster`, `polish`, `wire_ruled`, `disc_ruled`, `statue_rough` | none | |

Limits: the hole centre is the mean of the rim points, which is exact for an evenly sampled circle only. A face
group outline is its largest border loop in plan, so holes in the group are not passed on. The planarity test uses
1e-3 of the diagonal: on the noisy test box (sigma 0.06 mm) the six faces come out as six groups, all `smooth`
(flatness about 0.4 mm against a 0.12 mm limit). Tests: `python/tests/test_edgeselect.py`.

## Method

1. **Mesh.** Weld a soup with a quantum of `weld` x diagonal. Check that every interior edge is used in opposite
   directions; otherwise orient with `meshfix.orient_faces`. Flip a closed mesh with negative volume.
2. **Normals.** Face normals, optionally smoothed by bilateral normal filtering over edge-adjacent faces (Zheng, Fu,
   Au and Tai 2011, IEEE TVCG 17(10) 1521-1530). `sigma_s` is the mean centroid distance; `sigma_r` is a parameter.
3. **Crease angle and sign.** The angle between the two face normals. The edge is convex when
   (c2 - c1).(n2 - n1) > 0 for face centroids c and normals n. An angle above `fold_deg` is a fold of the tessellation
   (a defect) and is skipped; the count is in `stats["folds"]`.
4. **Hysteresis.** Edges of at least `angle_lo` form runs by class through shared vertices. A run is kept when it
   holds an edge of at least `angle_hi`.
5. **Chaining.** Edges of one class join through vertices of degree 2. A chain splits at junctions and at turns
   above `corner_deg`. A spur shorter than the minimum length with one free end at a junction is pruned, and the
   chains are rebuilt. Chains shorter than the minimum length are dropped.
6. **Smooth lines.** `statue.feature_lines` with `min_curvature = 1 / radius_max` and `min_length` from the same
   rule. Only vertices at least two rings away from sharp creases and borders are used.
7. **STEP.** The edge-to-face map is built by hashing (orientation-free). Each edge is sampled with
   `GCPnts_TangentialDeflection` (chord `chord` x diagonal, turn `sample_deg`). Both face normals come from
   `BRepGProp_Face.Normal`, which accounts for orientation. The face material lies left of the edge as oriented in
   the face, seen from the normal, so the edge is convex when the other normal points away from that side. Seam and
   degenerated edges are skipped. Classes, hysteresis and chaining follow the mesh path; tangent pieces join.
8. **Order and ids.** Each chain runs with the material on its right seen from `axis`. That is the climb direction
   of a clockwise spindle, as in `studio.ops.top_outline`. An edge along the axis runs towards +axis. A closed chain
   starts at its lexicographically smallest point. Chains are sorted by class, start, end and length. The id is the
   class plus a hash of start, end, arc-length midpoint and length, normalised by the bounding box. Ids are
   therefore the same after translation or scaling, and the same for a STEP edge and its tessellation when the
   geometry matches.

## Parameters

Angles are in degrees. Fractions are of the bounding-box diagonal. mm values are model units. No physical constant
is built in; the defaults are user defaults, not material numbers.

| Parameter | Default | Meaning |
|---|---|---|
| `angle_hi` | 30 | crease angle that seeds a chain |
| `angle_lo` | 15 | hysteresis floor |
| `corner_deg` | 50 | turn that splits a chain |
| `fold_deg` | 175 | mesh crease above this is a tessellation fold |
| `min_length` / `min_length_mm` | 0.01 / 0 | shortest chain (fraction, or mm when > 0) |
| `tool_radius` | 0 | mm; when > 0 the shortest chain is 2 tool radii and `radius_max` is the tool radius |
| `radius_max` / `radius_max_mm` | 0.02 / 0 | smooth lines: curvature radius below this |
| `denoise`, `sigma_r` | 0, 0.35 | bilateral filter iterations and range width on the normal difference |
| `axis` | (0, 0, 1) | tool axis: silhouettes, top edges, orientation |
| `silhouette`, `silhouette_deg` | False, 1 | report silhouettes for the axis |
| `smooth_lines` | True | report ridge and valley lines |
| `include_tangent` | False | STEP: report G1 edges |
| `top_deg` | 1 | a top edge has one face within this of the axis |
| `chord`, `sample_deg` | 1e-4, 5 | STEP edge sampling |
| `weld` | 1e-9 | soup welding quantum |

## Checks (`test_edgedetect.py`)

- Box: 12 arrises, 90 degrees. The 4 top ones go to `chamfer` with the top face on the right and the travel climbing.
- Cylinder: 2 closed circles.
- Chamfered block: 20 edges (8 at 45, 4 mitres at 60, 8 at 90).
- U groove: 22 convex and 2 concave at 90 degrees.
- V groove: 1 valley. Its `FeatureLine` drives `statue.trace_passes`; a 60 degree cone reaches the 90 degree bottom.
- Noisy box (sigma 0.06 mm on 2 mm triangles): 12 edges with `denoise=5`, lengths within 3 %. Without the filter the
  noise splits and adds chains.
- Smooth Gaussian valley: one valley line, no ridge, radius 2.25 mm measured between 2.0 and 2.6.
- Sphere seen from +z: the silhouette is the equator, op `disc_cut`.
- Deterministic output. Shuffled vertices and faces give the same chains and ids. Scale 0.1x and 10x gives the same
  ids and scaled points, also with a scaled `tool_radius`.
- Repo parts: `twisted_column.stl` gives 12 arrises. Five STEP parts (B-rep path) agree with their tessellations in
  class counts, with equal ids on straight edges and lengths within 1 %. Window sill: drip groove and rebate valleys,
  the chamfer's two rims at 45 degrees.
- Conversion: the top edges join into one CCW outline that `discsaw.profile_cuts` accepts. Detected top edges drive
  `studio.ops.chamfer` to the same edge points as its own top outline, at the 45 degree depth.

## Timings

numpy only, one core:

- Height-field mesh of the Padma relief, 1.05 M triangles: 14.4 s before face groups were added. Sharp edges take
  1.2 s; the smooth ridge and valley stage takes 13.2 s.
- 0.52 M triangles: 6.6 s.
- STEP parts in `tests/data/step`: under 0.1 s each.

A later cProfile run on the 1.05 M mesh, with face groups, ran with the machine at 100 % CPU from other jobs: 86 s
in total (topology 3.4, classify 1.3, chain 0.6, smooth 76, groups 4.8). Those numbers are inflated by the load.
They show where the time goes. `statue.mesh_edges` (`np.unique(axis=0)` on 3.1 M edge rows, called twice) took
46 s, and `statue.curvature` 34 s including one of those calls. Both are numpy-level, so no C++ kernel was written.

Since dev/speed4 (2026-11-21) the result is the same bit for bit and the time is lower. `statue.mesh_edges` uniques
a 1-D int64 key with a sort (numpy 2.5 routes `np.unique` of integers through a hash table that took 3.2 s on 4.6 M
keys against 0.19 s for a sort), `feature_lines` computes the edge table once and passes it to `curvature` (detect
passes its own table), and the per-vertex sums use ordered `np.bincount` instead of `np.add.at`. Back to back in one
process on the 1.05 M mesh (three runs each, interleaved, system CPU load 10 to 13 % of 16 logical CPUs): 12.2 s
before, 4.5 s after (2.7x; the smooth stage 10.3 s to 2.7 s), the same chains, ids and face groups. Equality and
speed guards: `tests/test_speed4_host.py`.

`smooth_lines=False` skips the smooth stage.

## Limits

- **Fillets are not arrises.** A rounded edge (a stair nosing, a bullnose) has no crease, so it gives no chain. On a
  mesh it can show as a ridge line when its radius is below `radius_max`. On STEP its boundaries are G1 (`tangent`).
  `lithocam.features` (quiddity `fillets`) names it `edge_round`.
- **Weak creases are dropped** when no strong edge joins them. Two 27 degree cone-cylinder joints on the baluster are
  dropped at the defaults. Lower `angle_hi` to keep them.
- **Scans need the filter.** Without `denoise`, noise splits chains and adds short ones. With it, the test box
  lengths came within 3 %. The filter was tested on synthetic noise only, not on a real scan.
- **Non-top edges.** The chamfer step takes top edges only. Other arrises are suggested `edge_profile`, a catalog
  step without a generator.
- **Orientation** is defined from the axis. An edge along the axis runs upward. A climb choice for a tilted tool
  needs that tool's axis.
- **Silhouettes** depend on the axis and include every face-to-non-face change. On a sphere tessellation the line
  zigzags by one triangle.
- **The B-rep path needs OCP.** The mesh path does not. A Rhino B-spline tessellation can fold triangles; folds are
  skipped (`fold_deg`). Use the STEP file when there is one.
- Not yet visually validated by the owner.

## Scan contours (`lithocam.scancontour`)

Added 2026-11-21. Implemented and tested on synthetic shapes. Not yet visually validated by the owner. Not run on
a real scan.

Sections of a scan on a plane, or on a family of parallel planes, as chains of kind `section`. This is the
"point cloud to contours" tool. It is built on lithocam's own numpy port of the torus-blend point-cloud distance
(`lithocam.pointsdf.PointSdf`; the MIT notice of the ported code is in that file). The upstream package is not
used, not cloned and not a dependency. No CGAL.

```python
from lithocam import pointsdf, scancontour as SC
field = pointsdf.PointSdf(points, normals)               # mm; normals=None estimates them
es = SC.contours_cloud(field, normal=(0, 0, 1), origin=(0, 0, 0), spacing=20.0, cell=1.0, coverage="support")
es = SC.contours_mesh(V, F, normal=(0, 0, 1), origin=(0, 0, 0), spacing=20.0)     # a mesh scan: exact slicing
rep = SC.report(es)                                      # totals and one row per contour
```

### Method, point cloud

1. Plane frame from the origin and the normal. A family is `origin + k * spacing * normal` for every integer `k`
   whose plane lies inside the extent of the samples along the normal. Without a spacing: the one plane. Explicit
   `offsets` are taken as given.
2. A grid of the caller's `cell` on each plane. A node is evaluated only when a sample lies within
   `coverage + sqrt(2) * cell` of it. Every other node is masked.
3. Marching squares on the cells whose four nodes were evaluated. A crossing is keyed by its grid edge, so the
   segments chain exactly. A saddle cell is decided by the mean of its four nodes.
4. Every vertex is moved onto the zero set by three Newton steps along the field gradient projected into the
   plane. A step is at most one cell long.
5. A vertex whose nearest sample is farther than `coverage` is masked. The polyline is cut there.

### Open scans

Where the cloud has no data the contour is masked and ends. It is never closed by a guess. `grow_loop` on an
open section raises. The tori of the distance field bridge a hole smoothly; that bridge is not data, so it is
dropped.

- **Masked length**: the length of traced contour that step 5 dropped. Reported per plane, in total, and on each
  chain for the polyline it was cut from.
- Contour farther than `coverage + sqrt(2) * cell` from every sample is never traced. It is in no length. Each
  open end reports `end_gap_mm`, the straight distance to the nearest other open end of its plane.
- A contour may run up to `coverage` past the last sample. Give a smaller coverage to end it nearer the data.

### No defaults

- `cell` (mm): the caller's, or a tolerance stage (`Session.detect("contours", stage="finish")` uses that stage's
  T through `modelstack.resolve_cell`). Missing: an error.
- `coverage`: a radius in mm, or the word `support`. `support` is measured from the cloud: the median distance
  from a sample to its `k_eval`-th nearest sample (32 by default in the port), the neighbourhood the blend reads
  at a surface point. The result states the value and where it came from. Missing: an error.
- The grid is refused above `finestock.max_voxels()` nodes.

### Mesh scans

`contours_mesh` reuses `lithocam.meshslice.slice_plane`: the exact intersection of the triangles with the plane.
No cell. An open mesh gives open polylines that end on its border. Nothing is masked.

### Output

`edgedetect.EdgeSet` of `edgedetect.EdgeChain`:

| Field | Value |
|---|---|
| `kind` | `section` (a kind of this module; `edgedetect.KINDS` is unchanged) |
| `closed` | true for a loop; closed chains run counter-clockwise seen against the plane normal |
| `tangents` | unit, in the plane |
| `normal_left` | the slice plane normal |
| `normal_right` | the surface normal: the unit field gradient, or the mesh's interpolated vertex normal |
| `extra` | `level`, `offset_mm`, `plane_normal`, `plane_origin`, `zero_dev_max_mm`, `zero_dev_mean_mm`, `masked_length_mm`, `open_ends`, `end_gap_mm`, `plan_section` |
| `id` | `SE-` plus the geometric hash of edgedetect, so a saved selection resolves when the same section is found again |

`edgeselect` picking, growth, named selections, `edgeselect.fill` and `edgedetect.to_operation` take these
chains. A section drives a plan operation (`disc_cut` outline, `engrave` paths, a `raster` boundary) only when
its plane is normal to z (within `top_deg`, 1 degree). A section on a tilted or vertical plane is refused by
those steps with that reason. `chamfer`, the statue traces and the drilling steps do not take sections.

### Measured

Synthetic shapes, `python/tests/test_scancontour.py`. Deviation from the zero set is the largest |field| at the
vertices after projection. Deviation from the exact curve is measured against the analytic shape.

| Shape | Samples | Cell | Coverage | From the zero set | From the exact curve |
|---|---|---|---|---|---|
| Sphere R 50 mm, 5 levels | 6,000 | 2 mm | support, 7.33 mm | below 1e-9 mm | 0.0009 mm |
| Cylinder side R 30 mm, section normal to the axis | 3,800 | 1 mm | 4 mm | below 1e-9 mm | 0.0006 mm |
| Same, section through the axis | 3,800 | 1 mm | 4 mm | below 1e-9 mm | 0.0018 mm, two open lines |
| Box 100 x 60 x 40 mm, 0.05 mm noise | 6,200 | 1 mm | support, 6.27 mm | below 1e-6 mm | 0.021 mm on the sides, 0.94 mm at the corners |
| Half shell R 50 mm, vertical section | 3,000 | 2 mm | support, 7.33 mm | below 1e-9 mm | 0.0010 mm above the rim, 0.0070 mm in the run past it; open; 6.05 mm masked of 173.14 mm traced |

Corners of a box are rounded: the distance field rounds an edge over about one fit neighbourhood. The corner
number above is that rounding, not noise.

### Limits

- Synthetic clouds only. Noise above 0.05 mm, outliers, uneven density and flipped normals were not tested here.
  The limits of the distance field itself are in `pointsdf.py`.
- A hole smaller than about twice the coverage radius is not masked: the bridge across it is kept. With
  `support` that is about six sample spacings.
- No timing was taken (the benchmark lock was held). The field is the numpy port.
- Sharp features: a section of a sharp edge is rounded as above. Use `edgedetect` on a mesh for arrises.
