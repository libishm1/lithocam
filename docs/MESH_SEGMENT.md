# Mesh segmentation, ruled patches, cut planes and blocks

Four modules turn a mesh into things a stone operation can take:

| Piece | Where | Tests |
|---|---|---|
| Face groups by crease, planar proxies, roughness, shape diameter; primitive labels; outer loop and holes; block frame; resting faces | `python/src/lithocam/meshsegment.py` | `python/tests/test_meshsegment.py` |
| Rulings on a mesh face group, wire metrics, hand-off to the `wire_ruled` step | `python/src/lithocam/ruledmesh.py` | `python/tests/test_ruledmesh.py` |
| Wire metrics on B-rep faces (twist, developable, kerf offset, coverage) | `python/src/lithocam/ruled.py` (needs OCP) | `python/tests/test_ruled_wire_metrics.py` |
| Plane sequence from a block toward the part's convex hull | `python/src/lithocam/stoneplan/amrr.py` | `python/tests/test_stoneplan_amrr.py` |
| Form to blocks on a grid or in running bond | `python/src/lithocam/stoneplan/formblocks.py` | `python/tests/test_stoneplan_formblocks.py` |

The core of each module is numpy. manifold3d (Apache-2.0, the `mesh` extra) gives the convex hull, ray casts for the
shape diameter, and the boundary-block boolean.

## Face groups (`meshsegment`)

```python
from lithocam import meshsegment as MS, edgeselect as SEL
seg = MS.segment(V, F)                                   # crease groups (edgedetect) + primitive labels
seg = MS.segment(V, F, method="vsa", k=6)                # planar proxies
seg = MS.segment(V, F, method="roughness", measure="tensor", min_rough_frac=0.01, min_area_frac=0.005)
seg = MS.segment(V, F, method="sdf")                     # thick and thin parts (closed mesh)
seg.groups[0].kind, .primitive, .residual, .score        # plane / cylinder / cone / sphere, or the method kind
hit = SEL.pick_group(seg.es, eye, ray)                    # seg.es is an edgedetect.EdgeSet
sel = SEL.make_selection(seg.es, [hit.id], op="disc_cut")
res, seg2 = MS.resolve_part(sel, V2, F2)                 # re-segment with the stored parameters
poly = MS.group_polygons(seg, hit.id)                    # outer loop CCW + holes CW in the group's plane
frame = MS.block_frame(seg)                              # cut-plane normals of a roughly cuboid blank
rest = MS.rest_faces(V, F); rest.best()                  # stable resting faces
```

Groups are `edgedetect.FaceGroup` objects (subclass `SegmentGroup`) inside an `edgedetect.EdgeSet`, with seam
chains between groups as `EdgeChain` objects (convex, concave or boundary; `extra["soft"]` for a seam inside a
smooth surface). `edgeselect` picking, `grow_loop`, saved selections, `fill` and the operation table work on them.
`edgeselect.resolve_part` re-runs edgedetect; use `meshsegment.resolve_part` for these selections (a patch in the
port report makes `edgeselect.resolve_part` dispatch on `params["segment"]`).

| Parameter | Default | Meaning |
|---|---|---|
| `fit_tol` | 1e-3 | largest RMS vertex distance of a primitive label, fraction of the part diagonal |
| `vsa: k` | None | number of proxies; None: add proxies until every plane distance is at most `tol` |
| `vsa: tol` | 1e-3 | largest vertex distance from a proxy plane, fraction of the diagonal (edgedetect's planar test) |
| `vsa: max_k`, `iters` | 64, 12 | proxy cap; Lloyd iterations of the final pass |
| `roughness: radius_factor` | 0.02 | neighbourhood radius = factor x sqrt(total area). MEASURED on fracture fragments (Frahan FB 00002 sweep, chip fracture region Jaccard 0.65), not on quarry blocks |
| `roughness: measure` | `tensor` | sqrt of the smallest eigenvalue of the normal tensor (addition, default since 2026-11-21: it finds the split face of a sawn block); `dispersion`: Frahan's 1 - mean normal length |
| `roughness: min_rough_frac`, `min_area_frac` | 0, 0 | rough components below this area share are demoted; groups below are absorbed (additions) |
| `roughness: crease_deg` | 30 | smooth faces split at this crease (addition: Frahan kept only rough components) |
| `sdf: n_rays`, `cone_deg` | 30, 120 | rays per sampled face and cone aperture |
| `sdf: max_samples` | 1000 | faces sampled (by area along a spatial order); the rest filled from neighbours |
| `sdf: k`, `max_k`, `min_sep` | None, 5, 0.1 | mixture size (BIC when None); mixtures with means closer than min_sep (normalised) are skipped |
| `sdf: smoothness`, `min_area_frac` | 1.0, 0.005 | boundary cost weight in the label smoothing; small groups absorbed |

### Methods and sources

- **Planar proxies**: clean-room from Cohen-Steiner, Alliez, Desbrun 2004, "Variational shape approximation", ACM
  TOG 23(3) 905-914. L2,1 metric; flooding E-step with a global priority queue; area-weighted M-step; one proxy per
  round at the worst face of the worst region when `k` is given, one per region over tolerance otherwise; adjacent
  proxies merged when their union keeps the tolerance. Each group's `residual` holds `l21`, `l21_per_area`,
  `plane_dist_mm`, `plane_dist_rel`. Error comparisons are quantised relative to the part area so ties fall the
  same way at any scale.
- **Roughness**: port of Frahan `Frahan.StonePack.GH/Kintsugi/FacetMatchComponent.cs` lines 1096-1342 (relicensed
  Apache-2.0 by the author). One fix: Frahan's Otsu returns the centre of the best bin, so the upper half of that bin
  falls in the rough class; the port uses the bin's upper edge.
- **Shape diameter**: clean-room from Shapira, Shamir, Cohen-Or 2008, "Consistent mesh partitioning and
  skeletonisation using the shape diameter function", The Visual Computer 24(4) 249-259. Simplified: iterated
  conditional modes replace the paper's graph cut; SDF is sampled and spread.
- **Primitive labels**: new. Least squares, Gauss-Newton refinement; the model with the fewest parameters within
  `fit_tol` wins (plane, sphere, cylinder, cone); fits with a radius above 100 group sizes or a cone half angle
  outside 0.5 to 89.5 degrees are rejected.
- **Outer loop and holes**: port of `Masonry/Geometry/MeshPlanarPolygonExtractor.cs` 45-204. Open chains are
  reported as warnings (Frahan dropped them silently). The plane defaults to the group's best fit.
- **Block frame**: port of `Discontinuity/CuboidFrameFit.cs` 60-292 with the Horn (1987) quaternion solver of
  `RigidTransformRecovery.cs`. Group normals are first clustered into families (10 degrees, area weights). The 15
  degree gate was tuned for joint sets in rock, not for sawn blanks.
- **Resting faces**: port of the idea of `Masonry/Nbo/StoneShape.cs` (hull facets grown within acos 0.94 of the
  seed normal, at least 4 % of the hull area; Goldberg and Mirtich 1999 as cited there), with the support margin from
  `lithocam.offcut._stability`. The centre of mass is the part's own volume centroid when it is closed (Frahan used
  the hull's).

## Ruled patches (`ruledmesh`)

```python
from lithocam import ruledmesh as RM
rp = RM.ruled_patch(seg.V, seg.F, seg.group(gid).faces, bound_mm=0.2, wire_diameter_mm=7.0, deviation_mm=0.0)
rp.ruled, rp.coverage, rp.face_covered, rp.max_deviation_mm, rp.families, rp.twist_deg, rp.developable
doc = RM.wire_ruled_json(seg.V, seg.F, [rp], path="part_ruled.json")   # Station.ruled_path
```

A ruling is a straight line that lies within `bound_mm` of the group from border to border. Candidates come from
the zero-curvature (asymptotic) directions of a per-face shape operator; each is refined (a 13-angle scan, a
golden-section search, three least-squares refits to the surface) and verified. A line that leaves the surface over
an interior vertex or edge along its own direction (a cone apex) ends there. Coverage is per face, by the best family;
the group is `ruled` only when every face is covered. The bound is the caller's, in mm, with no default; with
`wire_diameter_mm` it is compared with the kerf offset (D + delta) / 2.

Wire metrics are ported from Frahan `Fabrication/WireSawFeasibility.cs` 67-216, which cites do Carmo (Differential
Geometry of Curves and Surfaces), Steuben, Michopoulos et al., and "Robotic diamond-wire cutting of natural stone"
(J. Computational Design and Engineering, 2024); the citation text is as in the Frahan file and was not re-checked.
Developable: |K| L^2 <= 1e-2 (Frahan's bound) on the 95th percentile of the angle-defect curvature of the group's
interior vertices. `lithocam.ruled` faces get the same fields from the B-rep curvature (`Rules.vibration`,
`Rules.developable_tol`) and a `coverage` (share of parameter lines across the face that gave a ruling).

`wire_ruled_json` writes the `RuledReport` JSON that `wirepath.load_ruled_json` reads, with the access test of
`lithocam.ruled` done on the mesh (line and triangle intersection; the inside check needs a closed mesh) and the same
labels. A group that is not ruled on every face is labelled `point`, with `coverage` and `uncovered_faces`.

## Plane sequence (`stoneplan.amrr`)

```python
from lithocam.stoneplan import amrr, polyhedron
hull = amrr.HullTarget.of_points(V)
plan = amrr.plan_cuts(polyhedron.ConvexPolyhedron.box(*lo, *hi), hull, feed_mm_per_min=feed)
```

Port of Frahan `Masonry/Quarry/BlockCutOpt/AmrrPlanner.cs` 107-271 (Shao, Liu, Gao 2022) on `ConvexPolyhedron`.
The target is extended from a sphere (`SphereTarget`, kept) to the part's convex hull: each cut is the hull facet
plane that the farthest outside vertex violates most, so no cut enters the hull. Stop rules and constants are
Frahan's (convergence 1e-3 of the blank volume, 100 cuts). Time per cut = section diameter / feed; the feed has no
default (Frahan's 50 mm/min is a placeholder). Each step also reports the section area.

## Form to blocks (`stoneplan.formblocks`)

```python
from lithocam.stoneplan import formblocks as FB
lay = FB.form_to_blocks(V, F, layout="grid", size=(500, 500, 500))
lay = FB.form_to_blocks(V, F, layout="running_bond", course_height=300, block_length=600, depth_length=None)
lay.counts, lay.relative_error
```

Running bond: port of Frahan `Fabrication/StaggeredBlockLayout.cs` 38-111 (`depth_length` tiles the depth: an
addition). Decomposition: Frahan example 15 with manifold3d in place of the CGAL boolean. A cell is interior when no
triangle meets it (exact separating-axis test) and its centre is inside; it is emitted as its box without a boolean.
Boundary cells are intersected with the form. Kerf is not applied.

## Licence route per item

| Item | Route |
|---|---|
| Roughness, outer loop and holes, block frame, resting faces, wire metrics, AMRR, running bond, interior skip | own code (Frahan StonePack, same author), relicensed Apache-2.0 by the author |
| Planar proxies (VSA), shape diameter | clean-room from the papers; no GPL source read; Frahan's VSA file was not opened |
| Boundary-block boolean, convex hull, ray casts | manifold3d (Apache-2.0) in place of CGAL |
| Primitive labels, mesh rulings, hand-off | new |
| Non-planar hole filling | not built: the PyPI `geogram` 0.0.7 wheel (BSD) exposes Voronoi only by its README; `lithocam.meshfix.fill_holes` stays the hole filler (planar ear clipping, fan otherwise) |

## Limits

- Roughness, port measure: on a sawn block the arris bands (two planes, score 1 - cos(angle/2)) rank above a split
  face; measured IoU 0.13 with the split face on the noisy test box. The `tensor` measure with demotion gives IoU
  0.82 at a relief of 1.5 mm and separates 0.8 mm, not 0.3 mm (mesh spacing 4.2 mm). Curvature alone (a smooth
  sphere) also scores; Otsu always splits, so check `stats["separation"]`.
- VSA uses normals only (L2,1): parallel offset planes join one proxy until the step between them is split off.
- SDF: groups follow the SDF classes, not part boundaries the paper's graph cut would place; needs a closed mesh;
  thin long triangles lower the SDF sampling quality.
- Primitive labels use vertex distances only; a faceted surface's own sag does not count.
- Rulings: the twist reading has a floor from the facets (lines within one facet strip all fit: about 3 degrees on
  the test cylinder); a group with a fold inside it ends rulings at the fold; noisy scans need a bound above the
  noise. On a plane the family directions are arbitrary.
- AMRR: a hull with many facets needs more than 100 cuts to converge (sphere of 1280 facets: 0.9 % of the blank left
  outside after 100 cuts).
- Blocks: interior cells must not touch the surface; on a box-shaped form every cell touches it and becomes a
  boolean.
- Visual validation by the owner is pending for all of the above.
