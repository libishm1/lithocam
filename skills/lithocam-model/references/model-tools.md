# Model tools (from `lithocam.modelstack.TOOLS`)

Every source and modifier of the model stack. Kernel: mesh (manifold3d, exact planes), field (a signed distance grid at a stated cell, surface nets), scan and file (existing readers). `lossy`: the result deviates from its input; its row in the report states the measured deviation. Lengths are mm, angles degrees. Vectors are text `x,y,z`.

| id | role | kernel | lossy | parameters | face and edge identity |
|---|---|---|---|---|---|
| `box` | source | mesh | no | size, origin | yes: planar faces stay planar, arrises stay detectable (6 planes, 12 arrises) |
| `cylinder` | source | mesh | no | radius, height, chord_tol, origin | rims are edges; the side is facets within the chord tolerance (one smooth group) |
| `cone` | source | mesh | no | radius_low, radius_high, height, chord_tol, origin | rims are edges; the side is facets within the chord tolerance |
| `sphere` | source | mesh | no | radius, chord_tol, origin | no edges; facets within the chord tolerance |
| `wedge` | source | mesh | no | size, x_top, origin | yes: planar faces stay planar, arrises stay detectable |
| `extrude` | source | mesh | no | outline, height, origin | yes: planar faces stay planar, arrises stay detectable; a curved outline is its polyline |
| `revolve` | source | mesh | no | outline, angle, chord_tol, origin | end rims are edges; the swept faces are facets within the chord tolerance |
| `file` | source | file | no | path, stride | as the file |
| `scan_mesh` | source | scan | no | path | as the scan (may be open) |
| `scan_cloud` | source | scan | yes | path, method, voxel, floor_z, clean, cell, stage | no: a surface-nets mesh at the cell |
| `transform` | modifier | mesh | no | translate, rotate, scale, to_table | yes, exact (a non-uniform scale changes angles) |
| `mirror` | modifier | mesh | no | normal, offset, keep | yes, exact |
| `array_linear` | modifier | mesh | no | count, step | yes; copies that overlap are merged |
| `array_polar` | modifier | mesh | no | count, angle, axis, centre | yes; copies that overlap are merged |
| `boolean` | modifier | mesh | no | op, operand | untouched faces keep their planes; the intersection edges are new exact edges |
| `cut_plane` | modifier | mesh | no | normal, offset | yes; the cut face of a closed part is one exact plane (an open mesh is clipped, not capped) |
| `crop_box` | modifier | mesh | no | lo, hi | yes; cut faces of a closed part are exact planes (an open mesh is clipped, not capped) |
| `simplify` | modifier | mesh | yes | max_dev, crease_deg | creases above the angle stay; smooth areas are re-triangulated |
| `fill_holes` | modifier | mesh | no | planar_tol | yes; each hole gets cap faces (a new face group) |
| `subdivide` | modifier | mesh | no | n, max_edge | yes: the same surface with more triangles |
| `smooth` | modifier | mesh | yes | sharp_deg, smoothness, n | no: faces between kept creases become curved; kept creases stay |
| `offset` | modifier | field | yes | distance, cell, stage | no: creases are rounded by about a cell (outward offsets round convex edges by the distance) |
| `shell` | modifier | field | yes | thickness, cell, stage | outer surface re-meshed at the cell; an inner cavity is added |
| `closing` | modifier | field | yes | radius, cell, stage | no: re-meshed at the cell |
| `opening` | modifier | field | yes | radius, cell, stage | no: re-meshed at the cell |
| `smooth_union` | modifier | field | yes | operand, radius, cell, stage | no: re-meshed at the cell |
| `machinable` | modifier | field | yes | radius, smooth, cell, stage | keeps the original triangles wherever nothing was added (statue.machinable) |
| `relief` | modifier | mesh | yes | image, depth, region, max_edge, top_deg | no on the top face (displaced); the other faces keep theirs |
| `segment` | modifier | scan | no | method, k, min_area_frac, min_rough_frac | no geometry change; the report lists the groups (sawn / rough faces of a block) |

## Rules

- A field modifier and the point-cloud source need `cell` (mm) or `stage` (rough, semi, finish, detail). There is no default.
- `boolean`, `subdivide`, `smooth` and field modifiers need a closed mesh. Use `fill_holes` first on a scan.
- On an open mesh `cut_plane` and `crop_box` clip without a cap. Fill holes before cropping.
- The second body of `boolean` and `smooth_union` is a model: `api.model("cylinder", radius=...)`.
- The report (`m.evaluate()`) states units mm, bounding box, closed, volume and one row per step.
- Not available: fillet, chamfer geometry, loft, sweep, draft.
